# SPDX-FileCopyrightText: (C) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Padded, dtype-exact byte counting for the layout ops and the LLM ops.

Layout ops: Tilize, TilizeWithValPadding, Untilize, UntilizeWithUnpadding (bfp8 untilizes to bf16, bfp4 raises),
Typecast and Concat. LLM ops: ConcatHeads, CreateQKVHeads, RotaryEmbeddingLlama(+FusedQK),
NLP{Create,Concat}HeadsDecode, SDPA, PagedFusedUpdateCache, PagedFillCache, PlusOne, ManualSeed and
Sampling. Also the order in which the builders and their public wrappers resolve the output dtype.

TILE tensors are counted on whole 32x32 tiles (last two dims rounded up) on both the input and the
output side; ROW_MAJOR tensors are counted on their logical shape. Expected values are derived by hand.
"""

import numpy as np
import pytest

from ttsim.front.ttnn.buffer import BufferType, TensorMemoryLayout
from ttsim.front.ttnn.device import ARCH, Device
from ttsim.front.ttnn.memory import MemoryConfig
from ttsim.front.ttnn.tensor import DataType, Layout, Tensor, typecast
from ttsim.front.ttnn.op import plus_one
from ttsim.front.ttnn.ttnn_shim import (
    copy_op,
    interleaved_to_sharded,
    interleaved_to_sharded_op,
    manual_seed_op,
    nlp_concat_heads_decode_op,
    nlp_concat_heads_op,
    nlp_create_qkv_heads_decode_op,
    nlp_create_qkv_heads_op,
    paged_fill_cache_op,
    paged_fused_update_cache_op,
    reshard_op,
    rotary_embedding_llama_fused_qk_op,
    rotary_embedding_llama_op,
    sampling_op,
    scaled_dot_product_attention_op,
    sharded_to_interleaved,
    sharded_to_interleaved_op,
    tilize_op,
    to_layout,
    tilize_with_val_padding_op,
    untilize_op,
    untilize_with_unpadding_op,
)
from ttsim.ops.desc.ttsim_layout import _tensor_traffic
from ttsim.ops.op import SimOp

BFP8_TILE = 1088
TILE = 1024


def _dev():
    d = Device(device_id=0)
    d.architecture = ARCH.BLACKHOLE
    return d


def _t(d, shape, name, dtype=DataType.BFLOAT16, layout=Layout.TILE_LAYOUT):
    return Tensor(name=name, shape=shape, dtype=dtype, layout=layout, device=d)


def _perf(d, optype):
    return [o for o in d.ops.values() if o.optype == optype][0].perf_stats


def _b8(d, shape, name, layout=Layout.TILE_LAYOUT):
    return _t(d, shape, name, DataType.BFLOAT8_B, layout)


def _idx(d, shape, name):
    return _t(d, shape, name, DataType.UINT32, Layout.ROW_MAJOR_LAYOUT)


# ---- ConcatHeads: vit [8, 12, 197, 64] -> [8, 197, 768] ----------------------------------------
@pytest.mark.unit
def test_concat_heads_pads_seq_both_sides():
    d = _dev()
    nlp_concat_heads_op(_t(d, [8, 12, 197, 64], "x"))
    p = _perf(d, "ConcatHeads")
    assert p["inElems"] == 8 * 12 * 224 * 64          # 197 -> 224 rows
    assert p["outElems"] == 8 * 224 * 768             # same tiles, regrouped
    assert p["inBytes"] == p["inElems"] * 2 and p["outBytes"] == p["outElems"] * 2


@pytest.mark.unit
def test_concat_heads_bfp8_tile_bytes():
    d = _dev()
    nlp_concat_heads_op(_t(d, [8, 12, 197, 64], "x", DataType.BFLOAT8_B))
    p = _perf(d, "ConcatHeads")
    assert p["inBytes"] == 8 * 12 * 7 * 2 * BFP8_TILE == 1344 * BFP8_TILE
    assert p["outBytes"] == 8 * 7 * 24 * BFP8_TILE == 1344 * BFP8_TILE


# ---- CreateQKVHeads: [8, 197, 2304] -> Q,K,V [8,12,197,64] (K transposed [8,12,64,197]) --------
@pytest.mark.unit
@pytest.mark.parametrize("transpose_k", [False, True])
def test_create_qkv_heads_pads_each_output(transpose_k):
    d = _dev()
    nlp_create_qkv_heads_op(_t(d, [8, 197, 2304], "x"), num_heads=12, transpose_k_heads=transpose_k)
    p = _perf(d, "CreateQKVHeads")
    assert p["inElems"] == 8 * 224 * 2304
    q = v = 8 * 12 * 224 * 64
    k = 8 * 12 * 64 * 224 if transpose_k else q      # K^T [.., 64, 197] pads the 197 columns to 224
    assert p["outElems"] == q + k + v
    assert p["outBytes"] == p["outElems"] * 2


# ---- Tilize / TilizeWithValPadding -------------------------------------------------------------
@pytest.mark.unit
def test_tilize_with_val_padding_bytes():
    """vit patch embedding: row-major bf16 [8, 197, 768] -> TILE [8, 224, 768]."""
    d = _dev()
    tilize_with_val_padding_op(_t(d, [1, 8, 197, 768], "x", layout=Layout.ROW_MAJOR_LAYOUT),
                               [1, 8, 224, 768], 0.0, output_logical_shape=[1, 8, 197, 768])
    p = _perf(d, "TilizeWithValPadding")
    assert p["inElems"] == 8 * 197 * 768 and p["outElems"] == 8 * 224 * 768
    assert p["inBytes"] == p["inElems"] * 2 and p["outBytes"] == p["outElems"] * 2


@pytest.mark.unit
def test_tilize_with_val_padding_bfp8_bytes():
    """Block-float exists only as TILE on device, so a bfp8 tilize starts from bf16 row-major with a bfp8
    output dtype: bf16 [8, 197, 768] in (2 B / element) -> bfp8 TILE [8, 224, 768] = 8 * 7 * 24 tiles out."""
    d = _dev()
    out = tilize_with_val_padding_op(_t(d, [1, 8, 197, 768], "x", layout=Layout.ROW_MAJOR_LAYOUT),
                                     [1, 8, 224, 768], 0.0, output_logical_shape=[1, 8, 197, 768],
                                     output_dtype=DataType.BFLOAT8_B)
    p = _perf(d, "TilizeWithValPadding")
    assert out._ttnn_dtype == DataType.BFLOAT8_B
    assert p["inBytes"] == 8 * 197 * 768 * 2 == 2420736
    assert p["outBytes"] == 8 * 7 * 24 * BFP8_TILE == 1462272


@pytest.mark.unit
def test_tilize_output_bfp8_uses_tile_bytes():
    """bf16 row-major [1,1,1,33] tilized to bfp8: reads 33 x 2 B, writes [1,1,32,64] = 2 bfp8 tiles."""
    d = _dev()
    x = _t(d, [1, 1, 1, 33], "x", layout=Layout.ROW_MAJOR_LAYOUT)
    out = tilize_op(x, output_dtype=DataType.BFLOAT8_B)
    p = _perf(d, "Tilize")
    assert out._ttnn_dtype == DataType.BFLOAT8_B
    assert p["outBytes"] == 2 * BFP8_TILE
    assert p["inBytes"] == 33 * 2


@pytest.mark.unit
def test_tilize_bfp4_uses_tile_bytes():
    """bf16 row-major [1,1,32,64] tilized to bfp4: in 2048 x 2 B; out 2 tiles x 576 B."""
    d = _dev()
    out = tilize_op(_t(d, [1, 1, 32, 64], "x", layout=Layout.ROW_MAJOR_LAYOUT), output_dtype=DataType.BFLOAT4_B)
    p = _perf(d, "Tilize")
    assert out._ttnn_dtype == DataType.BFLOAT4_B
    assert p["inBytes"] == 32 * 64 * 2 == 4096
    assert p["outBytes"] == 2 * 576 == 1152


@pytest.mark.unit
def test_tilize_with_val_padding_bfp4_bytes():
    """bf16 row-major [1,1,30,64] padded to bfp4 TILE [1,1,32,64]: in 1920 x 2 B, out 2 x 576 B."""
    d = _dev()
    tilize_with_val_padding_op(_t(d, [1, 1, 30, 64], "x", layout=Layout.ROW_MAJOR_LAYOUT),
                               [1, 1, 32, 64], 0.0, output_dtype=DataType.BFLOAT4_B)
    p = _perf(d, "TilizeWithValPadding")
    assert p["inBytes"] == 30 * 64 * 2 == 3840
    assert p["outBytes"] == 2 * 576 == 1152


# ---- Untilize / UntilizeWithUnpadding: the inverse of Tilize, counted the same way -------------
@pytest.mark.unit
def test_untilize_bfp8_outputs_bf16():
    """A bfp8 TILE [1,1,32,64] (2 tiles) untilizes to bf16, as tt-metal untilize_output_dtype does and the
    captures record (BFLOAT8_B TILE -> BFLOAT16 ROW_MAJOR). In: 2 bfp8 tiles; out: 2048 x 2 B."""
    d = _dev()
    out = untilize_op(_b8(d, [1, 1, 32, 64], "x"))
    p = _perf(d, "Untilize")
    assert out._ttnn_dtype == DataType.BFLOAT16 and out.dtype == DataType.BFLOAT16.to_numpy
    assert p["inBytes"] == 2 * BFP8_TILE
    assert p["outBytes"] == 32 * 64 * 2 == 4096


@pytest.mark.unit
@pytest.mark.parametrize("build", [
    lambda d, x: untilize_op(x),
    lambda d, x: untilize_with_unpadding_op(x, [1, 1, 30, 64]),
], ids=["untilize_op", "untilize_with_unpadding_op"])
def test_untilize_bfp4_raises(build):
    """tt-metal keeps BFLOAT4_B on untilize and then rejects the BFLOAT4_B ROW_MAJOR output (block-float is
    TILE only), so the builders raise, before any op is registered."""
    d = _dev()
    x = _t(d, [1, 1, 32, 64], "x", DataType.BFLOAT4_B)
    with pytest.raises(RuntimeError, match="BFLOAT4_B"):
        build(d, x)
    assert not d.ops and not x.op_in


@pytest.mark.unit
def test_untilize_with_unpadding_resnet50_classifier_head():
    """ResNet-50 classifier head: bfp8 TILE [1,1,16,1000] (padded [1,1,32,1024] = 32 tiles) -> bf16 row-major
    [1,1,16,1000]. In 32 x 1088 = 34,816 B; out 16,000 x 2 = 32,000 B."""
    d = _dev()
    out = untilize_with_unpadding_op(_b8(d, [1, 1, 16, 1000], "x"), [1, 1, 16, 1000])
    p = _perf(d, "UntilizeWithUnpadding")
    assert out._ttnn_dtype == DataType.BFLOAT16
    assert p["inBytes"] == 32 * BFP8_TILE == 34816
    assert p["outBytes"] == 16 * 1000 * 2 == 32000


@pytest.mark.unit
def test_untilize_keeps_non_block_float_dtype():
    """A uint32 TILE input (the Llama3 decode sampling path) stays uint32 on the row-major side."""
    d = _dev()
    out = untilize_op(_t(d, [1, 1, 32, 64], "x", DataType.UINT32))
    p = _perf(d, "Untilize")
    assert out._ttnn_dtype == DataType.UINT32
    assert p["inBytes"] == 2 * 4096 and p["outBytes"] == 32 * 64 * 4


@pytest.mark.unit
def test_untilize_counts_padded_input():
    """bf16 TILE [1,1,1,33] (2 tiles): reads 4096 B, writes the 33 row-major values (66 B)."""
    d = _dev()
    untilize_op(_t(d, [1, 1, 1, 33], "x"))
    p = _perf(d, "Untilize")
    assert (p["inElems"], p["inBytes"]) == (32 * 64, 4096)
    assert (p["outElems"], p["outBytes"]) == (33, 66)


@pytest.mark.unit
def test_untilize_ignores_stale_padded_shape():
    """Input padded [1,1,64,64] for [1,1,32,32], then its shape reassigned to [1,1,1,33]: the stale padding is not
    used; the input is read as tile rounding of [1,1,1,33] (2 tiles), not 4 tiles."""
    d = _dev()
    x = Tensor(name="x", shape=[1, 1, 32, 32], padded_shape=[1, 1, 64, 64], dtype=DataType.BFLOAT16,
               layout=Layout.TILE_LAYOUT, device=d)
    from ttsim.ops.tensor import Shape
    x.shape = Shape([1, 1, 1, 33])
    untilize_op(x)
    assert _perf(d, "Untilize")["inBytes"] == 4096


@pytest.mark.unit
def test_untilize_with_unpadding_bfp8_bytes():
    """bfp8 TILE [1,1,32,64] (2 tiles) cropped to bf16 row-major [1,1,31,63]: in 2176 B, out 1953 x 2 B."""
    d = _dev()
    untilize_with_unpadding_op(_b8(d, [1, 1, 32, 64], "x"), [1, 1, 31, 63])
    p = _perf(d, "UntilizeWithUnpadding")
    assert p["inBytes"] == 2 * BFP8_TILE == 2176
    assert p["outElems"] == 31 * 63
    assert p["outBytes"] == 31 * 63 * 2 == 3906


# ---- Typecast ----------------------------------------------------------------------------------
@pytest.mark.unit
def test_typecast_counts_each_side_with_its_own_dtype():
    d = _dev()
    typecast(_t(d, [1, 1, 1, 33], "x", DataType.BFLOAT16), DataType.FLOAT32)
    p = _perf(d, "Typecast")
    assert p["inElems"] == p["outElems"] == 32 * 64
    assert p["inBytes"] == 2 * TILE * 2 == 4096        # 2 bf16 tiles
    assert p["outBytes"] == 2 * TILE * 4 == 8192       # 2 fp32 tiles


@pytest.mark.unit
def test_typecast_keeps_explicit_padding():
    """bf16 [1,1,32,32] padded [1,1,64,32] cast to fp32: the output keeps the padded storage (2 fp32 tiles)."""
    d = _dev()
    x = Tensor(name="x", shape=[1, 1, 32, 32], padded_shape=[1, 1, 64, 32], dtype=DataType.BFLOAT16,
               layout=Layout.TILE_LAYOUT, device=d)
    out = typecast(x, DataType.FLOAT32)
    p = _perf(d, "Typecast")
    assert p["inElems"] == p["outElems"] == 64 * 32
    assert p["inBytes"] == 64 * 32 * 2 and p["outBytes"] == 64 * 32 * 4
    assert list(out.padded_shape()) == [1, 1, 64, 32]


# ---- Rotary / decode head ops (decode batch 32, 8 kv heads, 32 q heads, head_dim 128) ----------
@pytest.mark.unit
def test_rotary_fused_qk_pads_heads_to_tile():
    d = _dev()
    q = _t(d, [1, 32, 8, 128], "q")                    # 8 head rows pad to 32
    k = _t(d, [1, 32, 8, 128], "k")
    cos = _t(d, [1, 32, 1, 128], "cos")
    sin = _t(d, [1, 32, 1, 128], "sin")
    tm = _t(d, [1, 1, 32, 32], "tm")
    rotary_embedding_llama_fused_qk_op(q, k, cos, sin, tm)
    p = _perf(d, "RotaryEmbeddingLlamaFusedQK")
    qk = 32 * 32 * 128
    assert p["outElems"] == 2 * qk
    assert p["inElems"] == 2 * qk + 2 * (32 * 32 * 128) + 32 * 32


@pytest.mark.unit
def test_nlp_create_qkv_heads_decode_pads_outputs():
    d = _dev()
    nlp_create_qkv_heads_decode_op(_t(d, [1, 1, 32, 6144], "x"), num_heads=32, num_kv_heads=8, head_dim=128)
    p = _perf(d, "NLPCreateQKVHeadsDecode")
    assert p["inElems"] == 32 * 6144
    assert p["outElems"] == 32 * 128 + 2 * (32 * 128)  # Q [..,32,128]; K,V [..,8,128] pad 8 -> 32 rows


@pytest.mark.unit
def test_nlp_concat_heads_decode_pads():
    d = _dev()
    nlp_concat_heads_decode_op(_t(d, [1, 32, 8, 128], "x"), num_heads=8)
    p = _perf(d, "NLPConcatHeadsDecode")
    assert p["inElems"] == 32 * 32 * 128               # 8 rows -> 32
    assert p["outElems"] == 32 * 32 * 1024


@pytest.mark.unit
def test_sdpa_prefill_counts_padded():
    d = _dev()
    q = _t(d, [1, 12, 197, 64], "q")
    scaled_dot_product_attention_op(q, _t(d, [1, 12, 197, 64], "k"), _t(d, [1, 12, 197, 64], "v"))
    p = _perf(d, "ScaledDotProductAttention")
    assert p["inElems"] == 3 * 12 * 224 * 64 and p["outElems"] == 12 * 224 * 64


# ---- Decode bookkeeping and KV cache ------------------------------------------------------------
@pytest.mark.unit
def test_paged_fused_update_cache_bfp8_tiles():
    """bfp8 caches [4,8,32,128] = 4*8*1*4 = 128 tiles each; k, v [1,1,32,128] = 4 tiles each; int32
    row-major update index (1 element) and page table (4 elements). Both caches are written."""
    d = _dev()
    rm = Layout.ROW_MAJOR_LAYOUT
    paged_fused_update_cache_op(
        _b8(d, [4, 8, 32, 128], "kc"), _b8(d, [1, 1, 32, 128], "k"),
        _b8(d, [4, 8, 32, 128], "vc"), _b8(d, [1, 1, 32, 128], "v"),
        update_idxs_tensor=_t(d, [1, 1, 1, 1], "upd", DataType.INT32, rm),
        page_table=_t(d, [1, 1, 1, 4], "pt", DataType.INT32, rm))
    p = _perf(d, "PagedFusedUpdateCache")
    assert p["inElems"] == 2 * 4 * 8 * 32 * 128 + 2 * 32 * 128 + 1 + 4
    assert p["inBytes"] == 2 * 128 * BFP8_TILE + 2 * 4 * BFP8_TILE + 1 * 4 + 4 * 4 == 287252
    assert p["outElems"] == 2 * 4 * 8 * 32 * 128
    assert p["outBytes"] == 2 * 128 * BFP8_TILE == 278528


@pytest.mark.unit
def test_paged_fill_cache_bfp8_tiles():
    """bfp8 cache [4,8,32,128] = 128 tiles; bfp8 input [1,8,20,128]: 20 rows pad to 32, 8 x 4 = 32 tiles."""
    d = _dev()
    paged_fill_cache_op(_b8(d, [4, 8, 32, 128], "cache"), _b8(d, [1, 8, 20, 128], "x"))
    p = _perf(d, "PagedFillCache")
    assert p["inElems"] == 4 * 8 * 32 * 128 + 8 * 32 * 128
    assert p["inBytes"] == 128 * BFP8_TILE + 32 * BFP8_TILE == 174080
    assert p["outBytes"] == 128 * BFP8_TILE == 139264


@pytest.mark.unit
def test_manual_seed_counts_row_major_uint32():
    d = _dev()
    manual_seed_op(_idx(d, [1, 32], "seeds"), _idx(d, [1, 32], "ids"))
    p = _perf(d, "ManualSeed")
    assert (p["inElems"], p["inBytes"]) == (2 * 32, 2 * 32 * 4)
    assert (p["outElems"], p["outBytes"]) == (32, 32 * 4)


@pytest.mark.unit
def test_sampling_counts_values_indices_and_tokens():
    """bf16 TILE values [1,1,32,32] (1 tile) + uint32 row-major indices [1,1,32,32]; one uint32 token per user."""
    d = _dev()
    sampling_op(_t(d, [1, 1, 32, 32], "vals"), _idx(d, [1, 1, 32, 32], "idxs"))
    p = _perf(d, "Sampling")
    assert (p["inElems"], p["inBytes"]) == (2 * 1024, 1024 * 2 + 1024 * 4)
    assert (p["outElems"], p["outBytes"]) == (32, 32 * 4)


@pytest.mark.unit
def test_plus_one_counts_row_major_int32():
    d = _dev()
    plus_one(_t(d, [1, 32], "pos", DataType.INT32, Layout.ROW_MAJOR_LAYOUT))
    p = _perf(d, "PlusOne")
    assert p["inElems"] == p["outElems"] == 32
    assert p["inBytes"] == p["outBytes"] == 32 * 4


@pytest.mark.unit
def test_rotary_embedding_llama_counts_all_inputs():
    """x [1,8,197,64] + cos, sin [1,1,197,64] + trans_mat [1,1,32,32], bf16 TILE: 197 rows pad to 224."""
    d = _dev()
    rotary_embedding_llama_op(_t(d, [1, 8, 197, 64], "x"), _t(d, [1, 1, 197, 64], "cos"),
                              _t(d, [1, 1, 197, 64], "sin"), _t(d, [1, 1, 32, 32], "tm"))
    p = _perf(d, "RotaryEmbeddingLlama")
    assert p["inElems"] == 8 * 224 * 64 + 2 * 224 * 64 + 32 * 32
    assert p["outElems"] == 8 * 224 * 64
    assert p["inBytes"] == p["inElems"] * 2 and p["outBytes"] == p["outElems"] * 2


# ---- Public wrappers that change the output dtype: the bytes follow the requested dtype ----------
@pytest.mark.unit
@pytest.mark.parametrize("logical, optype", [([1, 1, 32, 64], "Tilize"), ([1, 1, 30, 64], "TilizeWithValPadding")])
def test_to_layout_dtype_sizes_tilize_output(logical, optype):
    """bf16 row-major -> bfp8 TILE [1,1,32,64]: the output is 2 bfp8 tiles (2176 B), not 2 bf16 tiles."""
    d = _dev()
    out = to_layout(_t(d, logical, "x", layout=Layout.ROW_MAJOR_LAYOUT), Layout.TILE_LAYOUT,
                    dtype=DataType.BFLOAT8_B)
    p = _perf(d, optype)
    assert p["inBytes"] == logical[-2] * 64 * 2       # row-major bf16 input
    assert p["outBytes"] == 2 * BFP8_TILE == 2176
    assert out._ttnn_dtype == DataType.BFLOAT8_B and out.dtype == DataType.BFLOAT8_B.to_numpy


@pytest.mark.unit
def test_to_layout_dtype_sizes_height_sharded_tilize_output():
    """Height-sharded bf16 row-major [1,1,30,64] -> bfp8 TILE takes to_layout's height-sharded branch: the
    output is 2 bfp8 tiles (2176 B), not 2 bf16 tiles."""
    d = _dev()
    x = _t(d, [1, 1, 30, 64], "x", layout=Layout.ROW_MAJOR_LAYOUT)
    x._memory_config = MemoryConfig(TensorMemoryLayout.HEIGHT_SHARDED, BufferType.L1)
    out = to_layout(x, Layout.TILE_LAYOUT, dtype=DataType.BFLOAT8_B)
    p = _perf(d, "TilizeWithValPadding")
    assert p["inBytes"] == 30 * 64 * 2
    assert p["outBytes"] == 2 * BFP8_TILE == 2176
    assert out._ttnn_dtype == DataType.BFLOAT8_B


@pytest.mark.unit
@pytest.mark.parametrize("wrapper, optype", [(interleaved_to_sharded, "InterleavedToSharded"),
                                             (sharded_to_interleaved, "ShardedToInterleaved")])
def test_sharding_wrapper_output_dtype_sizes_output(wrapper, optype):
    """bf16 TILE [1,1,32,64] in (4096 B), output_dtype=bfp8 out (2176 B)."""
    d = _dev()
    out = wrapper(_t(d, [1, 1, 32, 64], "x"), None, DataType.BFLOAT8_B)
    p = _perf(d, optype)
    assert p["inBytes"] == 2 * 2048 == 4096
    assert p["outBytes"] == 2 * BFP8_TILE == 2176
    assert out._ttnn_dtype == DataType.BFLOAT8_B and out.dtype == DataType.BFLOAT8_B.to_numpy


# ---- Concat: inputs keep their TT dtype and TILE layout through concat_sinf's normalising copy ----
# concat_sinf counts inBytes on a detached copy of each input. Before #563 the copy dropped _ttnn_dtype and
# the layout, so TILE inputs were counted on their logical shape at the op precision. #563 fixed that on
# main, and this PR changes nothing for Concat: these tests guard it against the new storage helpers.
@pytest.mark.unit
def test_concat_inputs_count_padded_tiles():
    # two bf16 TILE [1,1,1,33] -> each padded to [32,64] = 2 tiles = 4096 B (logical was 66 B)
    from ttsim.front.ttnn.op import concat

    d = _dev()
    concat(_t(d, [1, 1, 1, 33], "ca"), _t(d, [1, 1, 1, 33], "cb"), axis=2)
    p = _perf(d, "Concat")
    assert p["inBytes"] == 2 * 2 * 2048                # 8192 B (already so on main, #563: a regression guard)
    assert p["outBytes"] == 2 * 2048                   # [1,1,2,33] -> one tile row x 2 tiles


@pytest.mark.unit
@pytest.mark.parametrize("dtype, tile_bytes", [
    (DataType.BFLOAT16, 2048),
    (DataType.BFLOAT8_B, BFP8_TILE),
    (DataType.BFLOAT4_B, 576),
])
def test_concat_inputs_use_their_tt_dtype(dtype, tile_bytes):
    # two TILE [1,1,32,64] (2 tiles each) concatenated on dim 2 -> [1,1,64,64] (4 tiles)
    from ttsim.front.ttnn.op import concat

    d = _dev()
    concat(_t(d, [1, 1, 32, 64], "ca", dtype), _t(d, [1, 1, 32, 64], "cb", dtype), axis=2)
    p = _perf(d, "Concat")
    assert p["inBytes"] == 2 * 2 * tile_bytes          # bfp8 4352 B (already so on main, #563: a regression guard)
    assert p["outBytes"] == 4 * tile_bytes


# ---- Output TT dtype is resolved before get_perf_counts, in every builder that sizes bytes by it ----
class _MC:
    memory_layout = None
    buffer_type = None


DTYPE_BEFORE_PERF_BUILDERS = [
    ("Untilize", lambda d: untilize_op(_b8(d, [1, 1, 32, 64], "x"))),
    ("UntilizeWithUnpadding", lambda d: untilize_with_unpadding_op(_b8(d, [1, 1, 32, 64], "x"), [1, 1, 31, 63])),
    ("PagedFillCache", lambda d: paged_fill_cache_op(_b8(d, [4, 8, 32, 128], "c"), _b8(d, [1, 8, 20, 128], "x"))),
    # block-float exists only as TILE on device: tilize a bf16 row-major input to a bfp8 output
    ("Tilize", lambda d: tilize_op(_t(d, [1, 1, 32, 64], "x", layout=Layout.ROW_MAJOR_LAYOUT),
                                   output_dtype=DataType.BFLOAT8_B)),
    ("TilizeWithValPadding", lambda d: tilize_with_val_padding_op(
        _t(d, [1, 1, 30, 64], "x", layout=Layout.ROW_MAJOR_LAYOUT), [1, 1, 32, 64], 0.0,
        output_dtype=DataType.BFLOAT8_B)),
    ("InterleavedToSharded", lambda d: interleaved_to_sharded_op(_b8(d, [1, 1, 32, 64], "x"))),
    ("ShardedToInterleaved", lambda d: sharded_to_interleaved_op(_b8(d, [1, 1, 32, 64], "x"))),
    ("Copy", lambda d: copy_op(_b8(d, [1, 1, 32, 64], "x"), _MC())),
    ("Reshard", lambda d: reshard_op(_b8(d, [1, 1, 32, 64], "x"))),
    ("ConcatHeads", lambda d: nlp_concat_heads_op(_b8(d, [1, 2, 32, 64], "x"))),
    ("CreateQKVHeads", lambda d: nlp_create_qkv_heads_op(_b8(d, [1, 32, 384], "x"), num_heads=2)),
    ("RotaryEmbeddingLlama", lambda d: rotary_embedding_llama_op(
        _b8(d, [1, 8, 32, 128], "x"), _b8(d, [1, 1, 32, 128], "cos"), _b8(d, [1, 1, 32, 128], "sin"),
        _b8(d, [1, 1, 32, 32], "tm"))),
    ("RotaryEmbeddingLlamaFusedQK", lambda d: rotary_embedding_llama_fused_qk_op(
        _b8(d, [1, 32, 8, 128], "q"), _b8(d, [1, 32, 8, 128], "k"), _b8(d, [1, 32, 1, 128], "cos"),
        _b8(d, [1, 32, 1, 128], "sin"), _b8(d, [1, 1, 32, 32], "tm"))),
    ("ManualSeed", lambda d: manual_seed_op(_idx(d, [1, 32], "seeds"), _idx(d, [1, 32], "ids"))),
    ("Sampling", lambda d: sampling_op(_b8(d, [1, 1, 32, 32], "vals"), _idx(d, [1, 1, 32, 32], "idxs"))),
    ("PagedFusedUpdateCache", lambda d: paged_fused_update_cache_op(
        _b8(d, [4, 8, 32, 128], "kc"), _b8(d, [1, 1, 32, 128], "k"), _b8(d, [4, 8, 32, 128], "vc"),
        _b8(d, [1, 1, 32, 128], "v"))),
    ("NLPCreateQKVHeadsDecode", lambda d: nlp_create_qkv_heads_decode_op(
        _b8(d, [1, 1, 32, 6144], "x"), num_heads=32, num_kv_heads=8, head_dim=128)),
    ("NLPConcatHeadsDecode", lambda d: nlp_concat_heads_decode_op(_b8(d, [1, 32, 8, 128], "x"), num_heads=8)),
    ("ScaledDotProductAttention", lambda d: scaled_dot_product_attention_op(
        _b8(d, [1, 2, 64, 64], "q"), _b8(d, [1, 2, 64, 64], "k"), _b8(d, [1, 2, 64, 64], "v"))),
]


@pytest.mark.unit
@pytest.mark.parametrize("optype, build", DTYPE_BEFORE_PERF_BUILDERS, ids=[b[0] for b in DTYPE_BEFORE_PERF_BUILDERS])
def test_output_dtype_resolved_before_perf_counts(optype, build, monkeypatch):
    """The descriptors size output bytes from the output's TT dtype, so each output must carry its final
    dtype when get_perf_counts runs, not only after it."""
    seen: dict[str, tuple] = {}
    orig = SimOp.get_perf_counts

    def recording(self, inList, outList, *args, **kwargs):
        if self.optype == optype:
            seen.update({t.name: (t, getattr(t, "_ttnn_dtype", None)) for t in outList})
        return orig(self, inList, outList, *args, **kwargs)

    monkeypatch.setattr(SimOp, "get_perf_counts", recording)
    d = _dev()
    build(d)
    op = next(o for o in d.ops.values() if o.optype == optype)
    assert set(seen) == set(op.outList)
    for name, (tensor, dtype_at_perf) in seen.items():
        assert dtype_at_perf is not None, f"{name}: no TT dtype when get_perf_counts ran"
        assert dtype_at_perf == tensor._ttnn_dtype, f"{name}: TT dtype changed after get_perf_counts"


@pytest.mark.unit
def test_sharding_wrapper_numpy_output_dtype_keeps_tt_dtype():
    """A numpy output_dtype (no TT dtype) sets the output's numpy dtype only; the TT dtype and the bytes
    still follow the bf16 input (2 bf16 tiles = 4096 B)."""
    d = _dev()
    out = sharded_to_interleaved(_t(d, [1, 1, 32, 64], "x"), None, np.dtype("float32"))
    p = _perf(d, "ShardedToInterleaved")
    assert out.dtype == np.dtype("float32")
    assert out._ttnn_dtype == DataType.BFLOAT16
    assert p["inBytes"] == p["outBytes"] == 4096


@pytest.mark.unit
def test_tensor_traffic_skips_shapeless_tensor():
    """A tensor with no shape (shape Shape([])) adds no elements or bytes to an op's traffic."""
    d = _dev()
    shapeless = Tensor(name="s", device=d, layout=Layout.TILE_LAYOUT)
    full = _t(d, [1, 1, 32, 64], "x")
    assert _tensor_traffic([shapeless], 2) == (0, 0)
    assert _tensor_traffic([shapeless, full], 2) == (2048, 4096)
