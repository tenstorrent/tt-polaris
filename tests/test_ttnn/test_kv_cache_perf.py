# SPDX-FileCopyrightText: (C) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Tests for the KV-cache perf model: PagedFusedUpdateCache, PagedFillCache and decode SDPA are sized by the
cache region they touch (decode SDPA needs the device's ``kv_cache_pos``).

Shapes and dtypes mirror the llama3-8B dual-mode decode instance ``llama3_8b_dualmode_decode_b1``
(bs=1, max_seq_len=1024), as the workload emits them:

    k/v caches      [1024, 8, 32, 128]  BFLOAT8_B   TILE       (num_blocks, kv_heads, block_size, head_dim)
    new K / V       [1, 1, 8, 128]      BFLOAT16    TILE       (stored as [1, 1, 32, 128]: 8 heads pad to 32 rows)
    Q               [1, 1, 32, 128]     BFLOAT16    TILE
    update_idxs     [1, users]          INT32       ROW_MAJOR  (cur_pos: one entry per user)
    page_table      [users, 1024]       INT32       ROW_MAJOR  (one row per user)

Every expected value is derived by hand, NOT by calling the helpers under test. Bytes are whole tiles:
bfp8 1088 B, bfp4 576 B, bf16 2048 B per 32x32 tile; TILE tensors are padded to whole tiles;
ROW_MAJOR int32 is 4 B per element.

    update : tiles per cache = users * kv_heads * ceil(head_dim / 32)
    fill   : tiles = prod(lead dims) * ceil(rows / 32) * ceil(cols / 32)
    sdpa   : positions = min(round_up(POS + 1, k_chunk), per-user capacity); tiles = users * kv_heads * positions / 32
             * ceil(head_dim / 32) for K and * ceil(v_head_dim / 32) for V
    every region is capped at the whole cache

tt-metal references (sdpa_decode.cpp, sdpa_decode_device_operation.cpp, rt_args_common.hpp,
paged_fused_update_cache_device_operation.cpp): users = update_idxs entries / page_table rows (update),
page_table rows (paged SDPA) or the cache batch (non-paged SDPA); k_chunk = the program config's k_chunk_size
when > 0, else 32 for a paged call with no program config, the largest power-of-2 divisor of the cache length
(at most 512) for a non-paged one, and for k_chunk_size 0 the next power of 2 of ceil((POS + 1) / 32) tiles, at
most 8 tiles (4 with fp32 accumulation).
"""

from types import SimpleNamespace

import pytest

import ttsim.front.ttnn as ttnn
from ttsim.front.ttnn.device import ARCH, Device
from ttsim.front.ttnn.tensor import DataType, Layout, Tensor
from ttsim.front.ttnn.ttnn_shim import (
    paged_fill_cache_op,
    paged_fused_update_cache_op,
    scaled_dot_product_attention_op,
)

# ---- workload constants (llama3-8B, bs=1, max_seq_len=1024) -----------------------------------
NUM_BLOCKS, KV_HEADS, BLOCK_SIZE, HEAD_DIM = 1024, 8, 32, 128
Q_HEADS = 32
TILE = 32 * 32
HD_TILES = HEAD_DIM // 32                         # 4 tiles across head_dim

TILE_BYTES = {DataType.BFLOAT8_B: 1088, DataType.BFLOAT4_B: 576, DataType.BFLOAT16: 2048}
KV_IN_BYTES = 32 * HEAD_DIM * 2                   # new K or V [1,1,8,128] bf16, stored as 32 rows: 8192
KV_IN_ELEMS = 32 * HEAD_DIM                       # 4096
Q_BYTES = Q_HEADS * HEAD_DIM * 2                  # Q [1,1,32,128] bf16: 8192 (tile-aligned)
Q_ELEMS = Q_HEADS * HEAD_DIM                      # 4096
INT32 = 4


# ---- helpers ----------------------------------------------------------------------------------
def _device(pos=1023):
    """Device as the llama3 decode workload leaves it: kv_cache_pos = max_seq_len - 1 = 1023
    (pass ``pos=None`` for a workload that declares no decode position)."""
    device = Device(device_id=0)
    device.architecture = ARCH.BLACKHOLE
    device.kv_cache_pos = pos
    return device


def _t(device, shape, name, dtype=DataType.BFLOAT16, layout=Layout.TILE_LAYOUT):
    return Tensor(name=name, shape=shape, dtype=dtype, layout=layout, device=device)


def _idx(device, shape, name):
    return _t(device, shape, name, dtype=DataType.INT32, layout=Layout.ROW_MAJOR_LAYOUT)


def _caches(device, tag, dtype=DataType.BFLOAT8_B, num_blocks=NUM_BLOCKS):
    shape = [num_blocks, KV_HEADS, BLOCK_SIZE, HEAD_DIM]
    return _t(device, shape, f"{tag}_kc", dtype=dtype), _t(device, shape, f"{tag}_vc", dtype=dtype)


def _op(device, optype):
    ops = [o for o in device.ops.values() if o.optype == optype]
    assert len(ops) == 1
    return ops[0]


def _update(device, users=1, tag="u", dtype=DataType.BFLOAT8_B, num_blocks=NUM_BLOCKS,
            with_idxs=True, with_pt=True, k_batch=1):
    """Decode PagedFusedUpdateCache as the workload emits it (new K/V carry no batch); returns perf_stats."""
    kc, vc = _caches(device, tag, dtype, num_blocks)
    k = _t(device, [1, k_batch, KV_HEADS, HEAD_DIM], f"{tag}_k")
    v = _t(device, [1, k_batch, KV_HEADS, HEAD_DIM], f"{tag}_v")
    upd = _idx(device, [1, users], f"{tag}_upd") if with_idxs else None
    pt = _idx(device, [users, NUM_BLOCKS], f"{tag}_pt") if with_pt else None
    paged_fused_update_cache_op(kc, k, vc, v, update_idxs_tensor=upd, page_table=pt)
    return _op(device, "PagedFusedUpdateCache").perf_stats


def _sdpa_paged(device, users=1, tag="s", dtype=DataType.BFLOAT8_B, blocks_per_user=NUM_BLOCKS, **kwargs):
    """Paged decode SDPA through ttnn.transformer (the builder the workload calls); returns perf_stats.
    ``kwargs`` go to the builder (program_config, compute_kernel_config, sliding_window_size)."""
    kc, vc = _caches(device, tag, dtype)
    q = _t(device, [1, 1, Q_HEADS, HEAD_DIM], f"{tag}_q")
    cp = _idx(device, [1, users], f"{tag}_cp")
    pt = _idx(device, [users, blocks_per_user], f"{tag}_pt")
    ttnn.transformer.paged_scaled_dot_product_attention_decode(q, kc, vc, page_table_tensor=pt, cur_pos_tensor=cp,
                                                               **kwargs)
    return _op(device, "ScaledDotProductAttention").perf_stats


def _sdpa_non_paged(device, users=1, seq_len=1024, tag="np", cur_pos=True, **kwargs):
    """Non-paged decode SDPA: cache [users, kv_heads, seq_len, head_dim]; returns perf_stats."""
    shape = [users, KV_HEADS, seq_len, HEAD_DIM]
    kc, vc = _t(device, shape, f"{tag}_kc", DataType.BFLOAT8_B), _t(device, shape, f"{tag}_vc", DataType.BFLOAT8_B)
    q = _t(device, [1, 1, Q_HEADS, HEAD_DIM], f"{tag}_q")
    cp = _idx(device, [1, users], f"{tag}_cp") if cur_pos else None
    ttnn.transformer.scaled_dot_product_attention_decode(q, kc, vc, cur_pos_tensor=cp, **kwargs)
    return _op(device, "ScaledDotProductAttention").perf_stats


def _sdpa_bytes(users, positions, idx_bytes):
    """inBytes of a bfp8 decode SDPA: K and V tiles for ``positions``, Q, and the index tensors."""
    return 2 * _region_tiles(users, positions) * 1088 + Q_BYTES + idx_bytes


def _fill(device, prompt_len, tag="f", cache_dtype=DataType.BFLOAT8_B, inp_dtype=DataType.BFLOAT8_B,
          num_blocks=NUM_BLOCKS):
    """Prefill PagedFillCache for one cache; returns perf_stats."""
    cache = _t(device, [num_blocks, KV_HEADS, BLOCK_SIZE, HEAD_DIM], f"{tag}_c", dtype=cache_dtype)
    inp = _t(device, [1, KV_HEADS, prompt_len, HEAD_DIM], f"{tag}_in", dtype=inp_dtype)
    pt = _idx(device, [1, -(-prompt_len // BLOCK_SIZE)], f"{tag}_pt")
    paged_fill_cache_op(cache, inp, page_table=pt, batch_idx=0)
    return _op(device, "PagedFillCache").perf_stats


MODEL_KEYS = ("inElems", "outElems", "inBytes", "outBytes", "instrs")


def _model(p):
    """The traffic and work the KV-cache model sets (perf_stats also carries whole-tensor activation counts)."""
    return {k: p[k] for k in MODEL_KEYS}


def _region_tiles(users, positions=BLOCK_SIZE):
    """Tiles of one cache read or written for ``users`` users over ``positions`` positions."""
    return users * KV_HEADS * (positions // 32) * HD_TILES


# =========================================================================
# PagedFusedUpdateCache (decode)
# =========================================================================

@pytest.mark.unit
def test_update_cache_perf_exact():
    p = _update(_device())
    tiles = _region_tiles(1)                                          # 1*8*1*4 = 32 per cache
    assert tiles == 32
    side_elems = 2 * KV_IN_ELEMS + 1 + NUM_BLOCKS                     # k, v, update_idxs, page_table
    side_bytes = 2 * KV_IN_BYTES + 1 * INT32 + NUM_BLOCKS * INT32

    assert p["inElems"] == 2 * tiles * TILE + side_elems == 74753
    assert p["outElems"] == 2 * tiles * TILE == 65536
    assert p["inBytes"] == 2 * tiles * 1088 + side_bytes == 90116
    assert p["outBytes"] == 2 * tiles * 1088 == 69632
    assert p["instrs"] == {"mov": 2 * tiles * TILE}


@pytest.mark.unit
def test_update_cache_users_from_update_idxs():
    """32 users: the new K/V carry no batch ([1, 1, 8, 128]); update_idxs [1, 32] holds one entry per user."""
    p = _update(_device(), users=32)
    tiles = _region_tiles(32)                                         # 32*8*4 = 1024 per cache
    assert p["outElems"] == 2 * tiles * TILE == 2097152
    assert p["outBytes"] == 2 * tiles * 1088 == 2228224
    assert p["inBytes"] == 2 * tiles * 1088 + 2 * KV_IN_BYTES + 32 * INT32 + 32 * NUM_BLOCKS * INT32


@pytest.mark.unit
def test_update_cache_users_from_page_table_without_update_idxs():
    p = _update(_device(), users=4, with_idxs=False)
    assert p["outElems"] == 2 * _region_tiles(4) * TILE


@pytest.mark.unit
def test_update_cache_users_from_input_without_index_tensors():
    """No index tensors: the users fall back to the new K/V's dim -3."""
    p = _update(_device(), with_idxs=False, with_pt=False, k_batch=2)
    assert p["outElems"] == 2 * _region_tiles(2) * TILE
    assert p["inBytes"] == 2 * _region_tiles(2) * 1088 + 2 * (2 * KV_IN_BYTES)


@pytest.mark.unit
def test_update_cache_does_not_scale_with_num_blocks():
    small = _update(_device(), num_blocks=64, tag="s64")
    large = _update(_device(), num_blocks=1024, tag="s1024")
    assert _model(small) == _model(large)


@pytest.mark.unit
def test_update_cache_capped_at_whole_cache():
    """64 users on a 4-block cache: the touched tiles cannot exceed the cache (4*8*1*4 = 128 tiles per cache)."""
    p = _update(_device(), users=64, num_blocks=4)
    assert p["outElems"] == 2 * 4 * KV_HEADS * BLOCK_SIZE * HEAD_DIM == 262144
    assert p["outBytes"] == 2 * 128 * 1088


@pytest.mark.unit
@pytest.mark.parametrize("dtype", [DataType.BFLOAT16, DataType.BFLOAT4_B])
def test_update_cache_bytes_in_cache_dtype(dtype):
    p = _update(_device(), dtype=dtype, tag=f"d{dtype.name}")
    assert p["outBytes"] == 2 * _region_tiles(1) * TILE_BYTES[dtype]


# =========================================================================
# ScaledDotProductAttention (decode)
# =========================================================================

@pytest.mark.unit
def test_sdpa_decode_perf_exact_last_slot():
    """max_seq_len=1024: the decode token sits at POS=1023, so K/V are read for 1024 positions."""
    p = _sdpa_paged(_device())
    tiles = _region_tiles(1, 1024)                                    # 8*32*4 = 1024 per cache
    side_elems = Q_ELEMS + 1 + NUM_BLOCKS                             # q, cur_pos, page_table
    side_bytes = Q_BYTES + 1 * INT32 + NUM_BLOCKS * INT32

    assert p["inElems"] == 2 * tiles * TILE + side_elems == 2102273
    assert p["inBytes"] == 2 * tiles * 1088 + side_bytes == 2240516
    assert p["outElems"] == Q_ELEMS == 4096
    assert p["outBytes"] == Q_BYTES == 8192
    assert p["instrs"]["mac"] == 2 * 1 * Q_HEADS * 1024 * HEAD_DIM == 8388608
    assert p["instrs"]["exp"] == 1 * Q_HEADS * 1024 == 32768


@pytest.mark.unit
@pytest.mark.parametrize("pos, positions", [
    (0, 32),        # first token: one 32-position k chunk read (paged default config: k_chunk_size 32)
    (31, 32),       # last position inside chunk 0
    (32, 64),       # crosses a chunk boundary
    (100, 128),
    (1023, 1024),   # last slot of max_seq_len=1024
    (1024, 1056),   # one past 1024 -> one more chunk
])
def test_sdpa_decode_positions_default_paged_chunk(pos, positions):
    p = _sdpa_paged(_device(pos), tag=f"s{pos}")
    tiles = _region_tiles(1, positions)
    assert p["inBytes"] == 2 * tiles * 1088 + Q_BYTES + INT32 + NUM_BLOCKS * INT32
    assert p["instrs"]["mac"] == 2 * Q_HEADS * positions * HEAD_DIM
    assert p["instrs"]["exp"] == Q_HEADS * positions


@pytest.mark.unit
@pytest.mark.parametrize("pos, fp32, positions", [
    (64, False, 128),     # 3 tiles -> next power of 2 = 4 tiles = 128-position chunk (tile rounding would give 96)
    (300, False, 512),    # 10 tiles -> 16, capped at 8 tiles = 256 -> round_up(301, 256)
    (300, True, 384),     # fp32 accumulation: capped at 4 tiles = 128 -> round_up(301, 128)
    (1023, False, 1024),
])
def test_sdpa_decode_dynamic_k_chunk(pos, fp32, positions):
    """Program config k_chunk_size 0 (the llama3 decode capture's): the kernels size the chunk from pos."""
    p = _sdpa_paged(_device(pos), tag=f"dyn{pos}{fp32}", program_config=SimpleNamespace(k_chunk_size=0),
                    compute_kernel_config=SimpleNamespace(fp32_dest_acc_en=fp32))
    assert p["inBytes"] == _sdpa_bytes(1, positions, INT32 + NUM_BLOCKS * INT32)
    assert p["instrs"]["exp"] == Q_HEADS * positions


@pytest.mark.unit
def test_sdpa_decode_explicit_k_chunk():
    p = _sdpa_paged(_device(100), tag="k256", program_config=SimpleNamespace(k_chunk_size=256))
    assert p["instrs"]["exp"] == Q_HEADS * 256


@pytest.mark.unit
def test_sdpa_decode_sliding_window():
    """Window 128 ending at POS=1023: positions 896..1023, chunk-aligned at 32 -> 128 positions, not 1024."""
    p = _sdpa_paged(_device(1023), tag="sw", sliding_window_size=128)
    assert p["instrs"]["exp"] == Q_HEADS * 128
    p = _sdpa_paged(_device(1023), tag="sw100", sliding_window_size=100)   # 924..1023 -> aligned 896..1023
    assert p["instrs"]["exp"] == Q_HEADS * 128


@pytest.mark.unit
def test_sdpa_decode_users_from_page_table():
    """32 users: Q carries no batch ([1, 1, 32, 128]); tt-metal takes B from the page_table rows."""
    p = _sdpa_paged(_device(), users=32, tag="u32")
    tiles = _region_tiles(32, 1024)                                   # 32*8*32*4 = 32768 per cache
    assert p["inBytes"] == 2 * tiles * 1088 + Q_BYTES + 32 * INT32 + 32 * NUM_BLOCKS * INT32
    assert p["instrs"]["mac"] == 2 * 32 * Q_HEADS * 1024 * HEAD_DIM
    assert p["instrs"]["exp"] == 32 * Q_HEADS * 1024


@pytest.mark.unit
def test_sdpa_decode_q_and_output_on_padded_tiles():
    """8 query heads: Q [1, 1, 8, 128] and the output are stored as 32 rows (8192 B each); MACs use the 8 heads."""
    device = _device()
    kc, vc = _caches(device, "q8")
    q = _t(device, [1, 1, 8, HEAD_DIM], "q8_q")
    ttnn.transformer.paged_scaled_dot_product_attention_decode(
        q, kc, vc, page_table_tensor=_idx(device, [1, NUM_BLOCKS], "q8_pt"),
        cur_pos_tensor=_idx(device, [1, 1], "q8_cp"))
    p = _op(device, "ScaledDotProductAttention").perf_stats
    assert p["inBytes"] == 2 * _region_tiles(1, 1024) * 1088 + 32 * HEAD_DIM * 2 + INT32 + NUM_BLOCKS * INT32
    assert (p["outElems"], p["outBytes"]) == (32 * HEAD_DIM, 32 * HEAD_DIM * 2)
    assert p["instrs"]["mac"] == 2 * 8 * 1024 * HEAD_DIM


@pytest.mark.unit
def test_sdpa_decode_v_head_dim_differs_from_k():
    """K head dim 128, V head dim 64 (tt-metal DH / vDH, e.g. MLA): V tiles and the PV MACs use V's own head dim."""
    device = _device()
    kc = _t(device, [NUM_BLOCKS, KV_HEADS, BLOCK_SIZE, HEAD_DIM], "vd_kc", dtype=DataType.BFLOAT8_B)
    vc = _t(device, [NUM_BLOCKS, KV_HEADS, BLOCK_SIZE, 64], "vd_vc", dtype=DataType.BFLOAT8_B)
    q = _t(device, [1, 1, Q_HEADS, HEAD_DIM], "vd_q")
    ttnn.transformer.paged_scaled_dot_product_attention_decode(
        q, kc, vc, page_table_tensor=_idx(device, [1, NUM_BLOCKS], "vd_pt"),
        cur_pos_tensor=_idx(device, [1, 1], "vd_cp"))
    p = _op(device, "ScaledDotProductAttention").perf_stats
    k_tiles = KV_HEADS * (1024 // 32) * (HEAD_DIM // 32)               # 1024
    v_tiles = KV_HEADS * (1024 // 32) * (64 // 32)                     # 512
    assert p["inBytes"] == (k_tiles + v_tiles) * 1088 + Q_BYTES + INT32 + NUM_BLOCKS * INT32
    assert p["instrs"]["mac"] == Q_HEADS * 1024 * (HEAD_DIM + 64)
    assert p["instrs"]["exp"] == Q_HEADS * 1024


@pytest.mark.unit
def test_sdpa_decode_rejects_k_v_block_size_mismatch():
    """tt-metal rejects K and V caches with different block sizes; the model fails fast instead of guessing."""
    device = _device()
    kc = _t(device, [NUM_BLOCKS, KV_HEADS, 32, HEAD_DIM], "bs_kc", dtype=DataType.BFLOAT8_B)
    vc = _t(device, [NUM_BLOCKS // 2, KV_HEADS, 64, HEAD_DIM], "bs_vc", dtype=DataType.BFLOAT8_B)
    with pytest.raises(ValueError, match="same block size"):
        ttnn.transformer.paged_scaled_dot_product_attention_decode(
            _t(device, [1, 1, Q_HEADS, HEAD_DIM], "bs_q"), kc, vc,
            page_table_tensor=_idx(device, [1, NUM_BLOCKS], "bs_pt"), cur_pos_tensor=_idx(device, [1, 1], "bs_cp"))


@pytest.mark.unit
def test_sdpa_decode_positions_capped_at_user_capacity():
    """A user with 4 pages (4 * 32 = 128 positions) reads at most 128 positions, whatever kv_cache_pos says."""
    p = _sdpa_paged(_device(1023), blocks_per_user=4, tag="cap")
    assert p["inBytes"] == 2 * _region_tiles(1, 128) * 1088 + Q_BYTES + INT32 + 4 * INT32
    assert p["instrs"]["exp"] == Q_HEADS * 128


@pytest.mark.unit
@pytest.mark.parametrize("dtype", [DataType.BFLOAT16, DataType.BFLOAT4_B])
def test_sdpa_decode_bytes_in_cache_dtype(dtype):
    p = _sdpa_paged(_device(), dtype=dtype, tag=f"d{dtype.name}")
    assert p["inBytes"] == 2 * _region_tiles(1, 1024) * TILE_BYTES[dtype] + Q_BYTES + INT32 + NUM_BLOCKS * INT32


@pytest.mark.unit
def test_sdpa_decode_non_paged_default_chunk_and_capacity():
    """Non-paged, cache length 1024: default k chunk = largest power-of-2 divisor of 1024, at most 512."""
    p = _sdpa_non_paged(_device(100))
    assert p["instrs"]["exp"] == Q_HEADS * 512                         # round_up(101, 512)
    p = _sdpa_non_paged(_device(2000), tag="np2000")
    assert p["inBytes"] == _sdpa_bytes(1, 1024, INT32)                 # POS 2000 capped at the cache length
    assert p["instrs"]["exp"] == Q_HEADS * 1024


@pytest.mark.unit
@pytest.mark.parametrize("k_chunk_size, positions", [(0, 512), (64, 128)])
def test_sdpa_decode_non_paged_program_config_chunk(k_chunk_size, positions):
    """Non-paged: k_chunk_size 0 keeps the default chunk (512 for a 1024-long cache), not the kernels' dynamic chunk;
    only a paged call sizes it in the kernels."""
    p = _sdpa_non_paged(_device(100), tag=f"npk{k_chunk_size}",
                        program_config=SimpleNamespace(k_chunk_size=k_chunk_size),
                        compute_kernel_config=SimpleNamespace(fp32_dest_acc_en=True))
    assert p["instrs"]["exp"] == Q_HEADS * positions


@pytest.mark.unit
def test_sdpa_decode_non_paged_users():
    """Non-paged: B is the cache batch (tt-metal asserts K batch == Q batch == cur_pos entries)."""
    with_cp = _sdpa_non_paged(_device(1023), users=4, tag="np4")
    without_cp = _sdpa_non_paged(_device(1023), users=4, tag="np4n", cur_pos=False)
    assert with_cp["instrs"]["exp"] == without_cp["instrs"]["exp"] == 4 * Q_HEADS * 1024
    assert without_cp["inBytes"] == _sdpa_bytes(4, 1024, 0)


@pytest.mark.unit
def test_sdpa_decode_host_cur_pos_list_is_not_an_input():
    """A non-Tensor cur_pos is dropped by the shim; the role attrs must agree, so the op builds."""
    device = _device(1023)
    shape = [1, KV_HEADS, 1024, HEAD_DIM]
    kc, vc = _t(device, shape, "hl_kc", DataType.BFLOAT8_B), _t(device, shape, "hl_vc", DataType.BFLOAT8_B)
    ttnn.transformer.scaled_dot_product_attention_decode(_t(device, [1, 1, Q_HEADS, HEAD_DIM], "hl_q"), kc, vc,
                                                         cur_pos_tensor=[1023])
    assert _op(device, "ScaledDotProductAttention").perf_stats["instrs"]["exp"] == Q_HEADS * 1024


@pytest.mark.unit
def test_sdpa_decode_without_declared_pos_keeps_whole_cache():
    """No kv_cache_pos on the device (a workload that declares none): whole-cache accounting."""
    p = _sdpa_paged(_device(pos=None))
    cache_tiles = NUM_BLOCKS * KV_HEADS * HD_TILES                    # 32768 per cache
    assert p["inBytes"] == 2 * cache_tiles * 1088 + Q_BYTES + INT32 + NUM_BLOCKS * INT32
    assert "exp" not in p["instrs"]


@pytest.mark.unit
def test_sdpa_without_decode_attr_keeps_whole_cache():
    """Five inputs and a declared position, but not built as decode: the inputs are counted whole."""
    device = _device()
    kc, vc = _caches(device, "nd")
    q = _t(device, [1, 1, Q_HEADS, HEAD_DIM], "nd_q")
    scaled_dot_product_attention_op(q, kc, vc, _idx(device, [1, 1], "nd_cp"), _idx(device, [1, NUM_BLOCKS], "nd_pt"))
    p = _op(device, "ScaledDotProductAttention").perf_stats
    assert p["inBytes"] == 2 * NUM_BLOCKS * KV_HEADS * HD_TILES * 1088 + Q_BYTES + INT32 + NUM_BLOCKS * INT32
    assert "exp" not in p["instrs"]


@pytest.mark.unit
def test_sdpa_prefill_unchanged_with_declared_pos():
    """Prefill SDPA (q, k, v) is counted on its tensors' storage even when a decode position is declared."""
    device = _device()
    q = _t(device, [1, Q_HEADS, 128, HEAD_DIM], "pf_q")
    k = _t(device, [1, KV_HEADS, 128, HEAD_DIM], "pf_k", dtype=DataType.BFLOAT8_B)
    v = _t(device, [1, KV_HEADS, 128, HEAD_DIM], "pf_v", dtype=DataType.BFLOAT8_B)
    ttnn.transformer.scaled_dot_product_attention(q, k, v)
    p = _op(device, "ScaledDotProductAttention").perf_stats
    q_bytes = Q_HEADS * 128 * HEAD_DIM * 2                            # 1,048,576
    kv_tiles = KV_HEADS * (128 // 32) * HD_TILES                      # 128 per tensor
    assert p["inBytes"] == q_bytes + 2 * kv_tiles * 1088 == 1327104
    assert p["outBytes"] == q_bytes
    assert "exp" not in p["instrs"]


@pytest.mark.unit
def test_sdpa_decode_index_roles_must_match_inputs():
    """A decode op whose attrs do not record its index inputs is rejected rather than guessed."""
    device = _device()
    kc, vc = _caches(device, "bad")
    q = _t(device, [1, 1, Q_HEADS, HEAD_DIM], "bad_q")
    with pytest.raises(ValueError, match="index input"):
        scaled_dot_product_attention_op(q, kc, vc, _idx(device, [1, 1], "bad_cp"), decode=True)


@pytest.mark.unit
@pytest.mark.parametrize("pos", [-1, 1.5, True])
def test_kv_cache_pos_must_be_non_negative_integer(pos):
    with pytest.raises(ValueError, match="kv_cache_pos"):
        _sdpa_paged(_device(pos), tag="neg")


# =========================================================================
# PagedFillCache (prefill)
# =========================================================================

@pytest.mark.unit
def test_fill_cache_perf_exact():
    prompt_len = 1024
    p = _fill(_device(), prompt_len)
    tiles = KV_HEADS * (prompt_len // 32) * HD_TILES                  # 8*32*4 = 1024
    pt_entries = prompt_len // BLOCK_SIZE                             # 32

    assert p["outElems"] == tiles * TILE == 1048576
    assert p["outBytes"] == tiles * 1088 == 1114112
    assert p["inElems"] == tiles * TILE + pt_entries                  # input + page_table; no cache read
    assert p["inBytes"] == tiles * 1088 + pt_entries * INT32 == 1114240
    assert p["instrs"] == {"mov": tiles * TILE}


@pytest.mark.unit
def test_fill_cache_pads_prompt_to_whole_tiles():
    """A 1023-token prompt is stored and written as ceil(1023 / 32) = 32 tile rows, the same as 1024."""
    p1023 = _fill(_device(), 1023, tag="f1023")
    p1024 = _fill(_device(), 1024, tag="f1024")
    assert _model(p1023) == _model(p1024)


@pytest.mark.unit
def test_fill_cache_does_not_read_cache():
    """seq_len 128: only the input [1, 8, 128, 128] and the page_table are read, not the 1024-block cache."""
    p = _fill(_device(), 128)
    tiles = KV_HEADS * 4 * HD_TILES                                   # 128
    assert p["inElems"] == tiles * TILE + 4 == 131076
    assert p["inBytes"] == tiles * 1088 + 4 * INT32 == 139280


@pytest.mark.unit
def test_fill_cache_bf16_input_into_bfp8_cache():
    """Each side in its own dtype: bf16 input read, bfp8 cache tiles written."""
    p = _fill(_device(), 128, inp_dtype=DataType.BFLOAT16)
    tiles = KV_HEADS * 4 * HD_TILES
    assert p["inBytes"] == tiles * 2048 + 4 * INT32
    assert p["outBytes"] == tiles * 1088


@pytest.mark.unit
@pytest.mark.parametrize("dtype", [DataType.BFLOAT16, DataType.BFLOAT4_B])
def test_fill_cache_bytes_in_cache_dtype(dtype):
    p = _fill(_device(), 128, cache_dtype=dtype, tag=f"d{dtype.name}")
    assert p["outBytes"] == KV_HEADS * 4 * HD_TILES * TILE_BYTES[dtype]


@pytest.mark.unit
def test_fill_cache_capped_at_whole_cache():
    """A 128-token prompt into a 1-block cache writes at most the cache's 8*1*4 = 32 tiles."""
    p = _fill(_device(), 128, num_blocks=1)
    assert p["outElems"] == KV_HEADS * BLOCK_SIZE * HEAD_DIM == 32768
    assert p["outBytes"] == 32 * 1088
