# SPDX-FileCopyrightText: (C) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the TTNN shim ops the Qwen3.5 dual-mode workload needs.

Shapes follow the Qwen3.5-9B single-device path of tt-metal models/demos/blackhole/qwen36 (hidden 4096, 32 value
heads of 128, 16 key heads of 128, full-attention KV heads 4 x 256).
"""

import pytest
import yaml

import ttsim.front.ttnn as ttnn
from ttsim.front.ttnn.device import ARCH, Device
from ttsim.front.ttnn.tensor import DataType, Layout, Tensor


def _make_device():
    device = Device(device_id=0)
    device.architecture = ARCH.BLACKHOLE
    return device


def _t(device, shape, name, dtype=DataType.BFLOAT16, layout=Layout.TILE_LAYOUT):
    return Tensor(name=name, shape=shape, dtype=dtype, layout=layout, device=device)


def _ops(device, optype):
    return [op for op in device.ops.values() if op.optype == optype]


@pytest.mark.unit
def test_mul_is_multiply():
    assert ttnn.mul is ttnn.multiply


@pytest.mark.unit
def test_clip_takes_positional_bounds_and_emits_one_clip():
    device = _make_device()
    x = _t(device, [1, 128, 4096], 'clip_x')
    out = ttnn.clip(x, -1e4, 1e4)
    assert out.logical_shape().as_list() == [1, 128, 4096]
    ops = _ops(device, 'Clip')
    assert len(ops) == 1
    assert ops[0].attrs['min'] == -1e4 and ops[0].attrs['max'] == 1e4


@pytest.mark.unit
@pytest.mark.parametrize('fn, optype', [('softplus', 'Softplus'), ('reciprocal', 'Reciprocal')])
def test_new_unary_ops_emit_one_op(fn, optype):
    device = _make_device()
    x = _t(device, [1, 128, 32], f'{fn}_x')
    out = getattr(ttnn, fn)(x)
    assert out.logical_shape().as_list() == [1, 128, 32]
    assert len(_ops(device, optype)) == 1


@pytest.mark.unit
def test_addcmul_broadcasts_and_counts_two_muls_one_add_per_element():
    device = _make_device()
    acc = _t(device, [1, 128, 8192], 'acc')
    xs = _t(device, [1, 128, 8192], 'xs')
    tap = _t(device, [1, 1, 8192], 'tap')
    out = ttnn.addcmul(acc, xs, tap)
    assert out.logical_shape().as_list() == [1, 128, 8192]
    ops = _ops(device, 'Addcmul')
    assert len(ops) == 1
    n = 128 * 8192
    assert ops[0].perf_stats['instrs'] == {'mul': 2 * n, 'add': n}


@pytest.mark.unit
def test_chunk_emits_one_slice_per_chunk_with_ceil_sizes():
    device = _make_device()
    x = _t(device, [1, 128, 16, 512], 'chunk_x')
    parts = ttnn.chunk(x, 2, dim=-1)
    assert [p.logical_shape().as_list() for p in parts] == [[1, 128, 16, 256], [1, 128, 16, 256]]
    assert len(_ops(device, 'Slice')) == 2
    device2 = _make_device()
    y = _t(device2, [1, 10, 64], 'chunk_y')
    parts = ttnn.chunk(y, 3, dim=1)
    assert [p.logical_shape().as_list()[1] for p in parts] == [4, 4, 2]


@pytest.mark.unit
def test_slice_list_form_matches_slice_spec_form():
    device = _make_device()
    x = _t(device, [1, 131, 8192], 'slice_x')
    a = ttnn.slice(x, [0, 1, 0], [1, 129, 8192])
    b = ttnn.slice(x, slice=(slice(0, 1), slice(1, 129), slice(0, 8192)))
    assert a.logical_shape().as_list() == b.logical_shape().as_list() == [1, 128, 8192]


@pytest.mark.unit
def test_repeat_interleave_second_to_last_dim_follows_native_path():
    device = _make_device()
    q = _t(device, [1, 128, 16, 128], 'ri_q')
    out = ttnn.repeat_interleave(q, 2, dim=2)
    assert out.logical_shape().as_list() == [1, 128, 32, 128]
    assert out.get_layout() == Layout.TILE_LAYOUT
    optypes = [op.optype for op in device.ops.values()]
    assert 'Concat' in optypes
    # ROW_MAJOR round trip around the concat: the tilize comes after the untilize.
    untilize = next(i for i, o in enumerate(optypes) if o.startswith('Untilize'))
    tilize = next(i for i, o in enumerate(optypes) if o.startswith('Tilize'))
    assert untilize < optypes.index('Concat') < tilize
    assert 'Typecast' not in optypes


@pytest.mark.unit
def test_repeat_interleave_block_float_round_trips_through_bf16():
    device = _make_device()
    q = _t(device, [1, 128, 16, 128], 'ri_bf8', dtype=DataType.BFLOAT8_B)
    out = ttnn.repeat_interleave(q, 2, dim=2)
    assert out._ttnn_dtype == DataType.BFLOAT8_B
    assert len(_ops(device, 'Typecast')) == 2


@pytest.mark.unit
def test_repeat_interleave_unmodelled_branch_raises():
    device = _make_device()
    q = _t(device, [1, 128, 16, 128], 'ri_last')
    with pytest.raises(NotImplementedError):
        ttnn.repeat_interleave(q, 2, dim=-1)


@pytest.mark.unit
def test_copy_emits_one_copy_and_rejects_shape_mismatch():
    device = _make_device()
    src = _t(device, [1, 32, 128, 128], 'copy_src')
    dst = _t(device, [1, 32, 128, 128], 'copy_dst')
    out = ttnn.copy(src, dst)
    assert out.logical_shape().as_list() == [1, 32, 128, 128]
    assert len(_ops(device, 'Copy')) == 1
    with pytest.raises(ValueError):
        ttnn.copy(src, _t(device, [1, 32, 128, 64], 'copy_bad'))


@pytest.mark.unit
def test_paged_update_cache_touches_one_token_per_user_not_the_whole_cache():
    device = _make_device()
    cache = _t(device, [64, 4, 64, 256], 'puc_cache')
    kv = _t(device, [1, 1, 4, 256], 'puc_kv')
    idx = _t(device, [1], 'puc_idx', dtype=DataType.INT32, layout=Layout.ROW_MAJOR_LAYOUT)
    pt = _t(device, [1, 64], 'puc_pt', dtype=DataType.INT32, layout=Layout.ROW_MAJOR_LAYOUT)
    out = ttnn.experimental.paged_update_cache(cache, kv, update_idxs_tensor=idx, page_table=pt)
    assert out.logical_shape().as_list() == [64, 4, 64, 256]
    (op,) = _ops(device, 'PagedUpdateCache')
    cache_bytes = 64 * 4 * 64 * 256 * 2
    assert 0 < op.perf_stats['outBytes'] < cache_bytes


@pytest.mark.unit
def test_chunked_sdpa_reads_the_causal_prefix_only():
    def run(chunk_start):
        device = _make_device()
        q = _t(device, [1, 16, 128, 256], 'csdpa_q')
        kc = _t(device, [64, 4, 64, 256], 'csdpa_k')
        vc = _t(device, [64, 4, 64, 256], 'csdpa_v')
        pt = _t(device, [1, 64], 'csdpa_pt', dtype=DataType.INT32, layout=Layout.ROW_MAJOR_LAYOUT)
        out = ttnn.transformer.chunked_scaled_dot_product_attention(q, kc, vc, pt, chunk_start, scale=1 / 16)
        assert out.logical_shape().as_list() == [1, 16, 128, 256]
        (op,) = _ops(device, 'ScaledDotProductAttention')
        return op.perf_stats
    first, later = run(0), run(1024)
    assert first['inBytes'] < later['inBytes']
    assert first['instrs']['mac'] < later['instrs']['mac']


def _gdas_inputs(device, nc, bh=32, c=128, d=128):
    f32 = DataType.FLOAT32
    return [
        _t(device, [bh, nc, c, c], 'L_unit', f32), _t(device, [bh, nc, c, d], 'v_beta_sc', f32),
        _t(device, [bh, nc, c, d], 'k_bd_sc', f32), _t(device, [bh, nc, c, c], 'intra', f32),
        _t(device, [bh, nc, c, d], 'q_decay', f32), _t(device, [bh, nc, d, c], 'k_decay_t', f32),
        _t(device, [bh, nc, 1, 1], 'dl_exp', f32), _t(device, [bh, nc, c, 32], 'L_inv', f32),
    ]


@pytest.mark.unit
def test_gated_delta_attn_seq_shapes_and_cost_scale_with_chunks():
    def run(nc):
        device = _make_device()
        ins = _gdas_inputs(device, nc)
        s0 = _t(device, [32, 128, 128], 's0', DataType.FLOAT32)
        out, state = ttnn.transformer.gated_delta_attn_seq(*ins, initial_state=s0)
        assert out.logical_shape().as_list() == [32, nc, 128, 128]
        assert state.logical_shape().as_list() == [32, 128, 128]
        (op,) = _ops(device, 'GatedDeltaAttnSeq')
        assert len(op.inList) == 9
        return op.perf_stats['instrs']['mac']
    assert run(4) == 4 * run(1)


@pytest.mark.unit
def test_chunk_gated_delta_rule_flat_inputs():
    device = _make_device()
    q = _t(device, [1, 256, 4096], 'cg_q')
    k = _t(device, [1, 256, 4096], 'cg_k')
    v = _t(device, [1, 256, 4096], 'cg_v')
    g = _t(device, [1, 256, 32], 'cg_g', DataType.FLOAT32)
    beta = _t(device, [1, 256, 32], 'cg_b', DataType.FLOAT32)
    s0 = _t(device, [1, 32, 128, 128], 'cg_s0', DataType.FLOAT32)
    o, state = ttnn.transformer.chunk_gated_delta_rule(q, k, v, g, beta, scale=128 ** -0.5, initial_state=s0,
                                                       output_final_state=True, chunk_size=32)
    assert o.logical_shape().as_list() == [1, 256, 32, 128]
    assert o.get_layout() == Layout.ROW_MAJOR_LAYOUT
    assert state.logical_shape().as_list() == [1, 32, 128, 128]
    (op,) = _ops(device, 'ChunkGatedDeltaRule')
    assert op.attrs['key_dim'] == 128 and op.attrs['value_heads'] == 32


@pytest.mark.unit
def test_chunk_gated_delta_rule_head_major_and_no_state():
    device = _make_device()
    q = _t(device, [1, 64, 32, 128], 'cgh_q')
    k = _t(device, [1, 64, 32, 128], 'cgh_k')
    v = _t(device, [1, 64, 32, 128], 'cgh_v')
    g = _t(device, [1, 64, 32], 'cgh_g', DataType.FLOAT32)
    beta = _t(device, [1, 64, 32], 'cgh_b', DataType.FLOAT32)
    o, state = ttnn.transformer.chunk_gated_delta_rule(q, k, v, g, beta, output_head_major=True)
    assert o.logical_shape().as_list() == [32, 64, 128]
    assert state is None
    (op,) = _ops(device, 'ChunkGatedDeltaRule')
    assert len(op.outList) == 1


@pytest.mark.unit
def test_new_optypes_have_a_compute_pipe():
    with open('config/wl2archmapping.yaml') as f:
        compute = yaml.safe_load(f)['op_rsrc_spec']['compute']
    assert {'GatedDeltaAttnSeq', 'ChunkGatedDeltaRule'} <= set(compute['matrix'])
    assert {'Addcmul', 'PagedUpdateCache', 'Softplus', 'Reciprocal'} <= set(compute['vector'])
