#!/usr/bin/env python
# SPDX-FileCopyrightText: (C) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for the dual-mode llama3 workloads (workloads/ttnn/llama3_dualmode, built on
workloads/ttnn/tt_transformers_dualmode).

Prefill is pinned to the tt-metal 63a26a7 silicon captures of models/ttt_compat/demo/simple_text_demo.py
(bs=1, 1 layer, seq_len 128, max_seq_len 1024, the demo's default token count; each merged to the first
replay session plus its eager tail, so the token count does not change the prefill step):

  BH p100a  llama3-prefill-b1-63a26a7-blackhole-p100a-261202        1 layer   50 ops   4.0399 ms
  WH n150   llama3-prefill-b1-63a26a7-wormhole_b0-n150_L-261203     1 layer   40 ops   6.3036 ms

Each capture has its own instance (llama3_8b_dualmode_prefill_bh, _wh) with the same settings: the 25-op
traced forward (rope tables padded to 2048 rows; every RMSNorm block-sharded, so InterleavedToSharded ->
LayerNorm -> ShardedToInterleaved), then the eager tail -- runtime-bound slice, norm, lm_head split by the
backend (BH 8 x 16032, WH 3 x 42752), Copy and the greedy force-argmax sampler (Untilize -> ArgMax).

Decode is pinned to its current front-end op counts, so a change in the shared
tt_transformers_dualmode components that alters the decode graph fails here instead of silently.
"""

import pytest

import ttsim.front.ttnn as ttnn
from ttsim.front.ttnn.tensor import DataType
from workloads.ttnn.llama3_dualmode.test_llama3_decode import run_llama3_dualmode_decode
from workloads.ttnn.llama3_dualmode.test_llama3_prefill import run_llama3_dualmode


# Instances llama3_8b_dualmode_prefill_bh / _wh: Llama-3.1-8B's traced prefill lengths on N150 and P100.
TRACE_LENS = {'rope_trace_prefill_seq_lens': [128, 1024]}
# The traced forward alone (lm_head: false): the runner config for the 25-op forward graph.
PREFILL_CFG = {'bs': 1, 'model_name': 'llama3-8B', 'n_layers': 1,
               'max_seq_len': 1024, 'lm_head': False, **TRACE_LENS}
STEP_CFG = dict(PREFILL_CFG, lm_head=True, prompt_len=80)

# Capture op order, as Polaris optypes. A short prefill norm is block-sharded (tt-metal models/common/rmsnorm.py
# _short_prefill_block_config): InterleavedToSharded -> LayerNorm -> ShardedToInterleaved.
NORM_OPS = ['InterleavedToSharded', 'LayerNormalization', 'ShardedToInterleaved']
PREFILL_OPS = [
    'Embedding', *NORM_OPS, 'MatMul', 'CreateQKVHeads',
    'RotaryEmbeddingLlama', 'RotaryEmbeddingLlama', 'Typecast', 'Typecast',
    'PagedFillCache', 'PagedFillCache', 'Typecast', 'ScaledDotProductAttention',
    'ConcatHeads', 'MatMul', 'Add', *NORM_OPS,
    'MatMul', 'MatMul', 'Mul', 'MatMul', 'Add',
]
TAIL_OPS = [  # front-end graph, before the backend splits the lm_head MatMul per arch
    'Slice', *NORM_OPS, 'InterleavedToSharded', 'MatMul', 'Copy', 'Untilize', 'ArgMax',
]


def _build(runner, cfg):
    """Run a dual-mode runner on the Polaris shim; return (ops in emission order, tensors)."""
    dev = ttnn.open_device(device_id=0)
    try:
        runner('llama3_dualmode', dev, cfg)
        return list(dev.ops.values()), dict(dev.tensors)
    finally:
        ttnn.close_device(dev)


def _ttnn_dtype(t):
    return getattr(t, '_ttnn_dtype', None)


@pytest.mark.unit
def test_prefill_graph_matches_capture():
    ops, tensors = _build(run_llama3_dualmode, PREFILL_CFG)
    assert [o.optype for o in ops] == PREFILL_OPS

    def inp(op, i):
        return tensors[op.inList[i]]

    def out(op):
        return tensors[op.outList[0]]

    # Matmul fidelity: QKV / WO / FF2 HiFi2, FF1 / FF3 LoFi (capture MATH FIDELITY column).
    matmuls = [o for o in ops if o.optype == 'MatMul']
    assert [m.attrs.get('math_fidelity') for m in matmuls] == ['HiFi2', 'HiFi2', 'LoFi', 'LoFi', 'HiFi2']

    # Every norm runs block-sharded in L1 and returns to DRAM interleaved (captures: LayerNorm in0/out
    # L1_BLOCK_SHARDED, 32 cores for the 128-row norms).
    for i, op in enumerate(ops):
        if op.optype == 'LayerNormalization':
            i2s, s2i = ops[i - 1], ops[i + 1]
            assert inp(op, 0)._memory_config.memory_layout.name == 'BLOCK_SHARDED'
            assert out(op)._memory_config.memory_layout.name == 'BLOCK_SHARDED'
            assert out(i2s)._memory_config.memory_layout.name == 'BLOCK_SHARDED'
            assert out(s2i)._memory_config.buffer_type.name == 'DRAM' and not out(s2i)._memory_config.is_sharded()
            assert out(op)._memory_config.shard_spec.shape == (32, 512)

    # Rope reads the whole padded cos/sin tables, not seq_len-sized slices: tt-metal pads them for the
    # traced prefill lengths, [128, 1024] -> 2048 rows (both captures: [1,1,2048,128]).
    for rope in (o for o in ops if o.optype == 'RotaryEmbeddingLlama'):
        assert list(inp(rope, 1).shape) == [1, 1, 2048, 128]
        assert list(inp(rope, 2).shape) == [1, 1, 2048, 128]

    # Paged KV fill takes the page table as a third, INT32 operand.
    for fill in (o for o in ops if o.optype == 'PagedFillCache'):
        assert len(fill.inList) == 3
        assert _ttnn_dtype(inp(fill, 2)) == DataType.INT32

    # Q is cast to bf8 before SDPA (activation_dtype or bfloat8_b), and all SDPA inputs are bf8.
    q_cast = ops[PREFILL_OPS.index('ScaledDotProductAttention') - 1]
    assert q_cast.optype == 'Typecast' and _ttnn_dtype(out(q_cast)) == DataType.BFLOAT8_B
    sdpa = ops[PREFILL_OPS.index('ScaledDotProductAttention')]
    assert all(_ttnn_dtype(inp(sdpa, i)) == DataType.BFLOAT8_B for i in range(3))

    # WO output is bf8; both residual adds stay bf16 (a bf8 add output leaks into the ff_norm/MLP keys).
    assert _ttnn_dtype(out(matmuls[1])) == DataType.BFLOAT8_B
    for add in (o for o in ops if o.optype == 'Add'):
        assert _ttnn_dtype(out(add)) == DataType.BFLOAT16


@pytest.mark.unit
def test_prefill_step_graph():
    ops, tensors = _build(run_llama3_dualmode, STEP_CFG)
    assert [o.optype for o in ops] == PREFILL_OPS + TAIL_OPS

    tail = ops[len(PREFILL_OPS):]
    # Runtime-bound slice of the last token's 32-row tile: the start/end int32 tensors are inputs 1-2.
    tail_slice = tail[0]
    assert len(tail_slice.inList) == 3
    assert list(tensors[tail_slice.outList[0]].shape) == [1, 1, 32, 4096]
    assert all(_ttnn_dtype(tensors[t]) == DataType.INT32 for t in tail_slice.inList[1:])
    # lm_head: width-sharded L1 bf16 input (the DRAM-sharded matmul), bf8 vocab-wide output.
    # The final norm runs on 8 cores (1 x 8 block grid): one tile row.
    assert tensors[tail[2].outList[0]]._memory_config.shard_spec.shape == (32, 512)
    lm_head = tail[5]
    lm_in = tensors[lm_head.inList[0]]
    assert lm_in._memory_config.is_sharded() and _ttnn_dtype(lm_in) == DataType.BFLOAT16
    assert list(tensors[lm_head.outList[0]].shape) == [1, 1, 32, 128256]
    assert _ttnn_dtype(tensors[lm_head.outList[0]]) == DataType.BFLOAT8_B
    # Copy moves the logits to DRAM (capture: Untilize in0 DRAM bf8).
    copy_out = tensors[tail[6].outList[0]]
    assert copy_out._memory_config.buffer_type.name == 'DRAM' and _ttnn_dtype(copy_out) == DataType.BFLOAT8_B
    # Untilize turns the bf8 logits into bf16 (row-major cannot hold bf8), which ArgMax reads.
    untilize, argmax = tail[7], tail[8]
    assert _ttnn_dtype(tensors[untilize.outList[0]]) == DataType.BFLOAT16
    assert list(tensors[argmax.outList[0]].shape) == [1, 1, 32]


@pytest.mark.unit
@pytest.mark.parametrize('overrides,match', [
    ({'prompt_len': 0}, 'prompt_len'),
    ({'prompt_len': 129}, 'prompt_len'),
    ({'seq_len': 100}, 'divisible by 128'),
    ({'lm_head': False, 'sampling': True}, 'sampling needs the lm_head'),
], ids=['prompt_len_0', 'prompt_len_gt_seq_len', 'seq_len_not_128_multiple', 'sampling_without_lm_head'])
def test_prefill_rejects_bad_config(overrides, match):
    with pytest.raises(ValueError, match=match):
        _build(run_llama3_dualmode, dict(STEP_CFG, **overrides))


@pytest.mark.unit
def test_prefill_rejects_long_seq_len():
    # tt-metal runs QKV / FF2 as minimal_matmul above 128 tokens (not ported): the simulated graph must
    # refuse it too, not project MatMul ops that hardware would not run.
    with pytest.raises(NotImplementedError, match='minimal_matmul'):
        _build(run_llama3_dualmode, dict(PREFILL_CFG, seq_len=256))


@pytest.mark.unit
@pytest.mark.parametrize('layout,n_layers,expected_ops', [
    (None, 1, 51), (None, None, 733),   # default = BH placement
    ('wh', 1, 49), ('wh', None, 669),   # WH n150: 2 fewer reshards per decode block
], ids=['bh_1layer', 'bh_all_layers', 'wh_1layer', 'wh_all_layers'])
def test_decode_graph_op_count(layout, n_layers, expected_ops):
    # Front-end graph counts. The opstats show 16 more (BH 67 / 749, WH 65 / 685): the backend splits
    # lm_head into 8 column-tile matmuls + 8 ShardedToInterleaved + Concat (device._split_column_ops, #477).
    cfg = {'bs': 1, 'model_name': 'llama3-8B', 'max_seq_len': 1024}
    if n_layers is not None:
        cfg['n_layers'] = n_layers
    if layout is not None:
        cfg['decode_reshard_layout'] = layout
    ops, _ = _build(run_llama3_dualmode_decode, cfg)
    assert len(ops) == expected_ops


@pytest.mark.unit
@pytest.mark.parametrize('bs,blocks_per_user', [(1, 1024), (32, 32)], ids=['bs1', 'bs32'])
def test_decode_page_table_splits_blocks_per_user(bs, blocks_per_user):
    # tt-metal's demo splits the 1024 cache blocks over the users: page_table [batch, max_num_blocks // batch].
    cfg = {'bs': bs, 'model_name': 'llama3-8B', 'max_seq_len': 1024, 'n_layers': 1}
    ops, tensors = _build(run_llama3_dualmode_decode, cfg)
    sdpa = [op for op in ops if op.optype == 'ScaledDotProductAttention'][0]
    assert list(tensors[sdpa.inList[-1]].shape) == [bs, blocks_per_user]


@pytest.mark.unit
def test_decode_rejects_max_seq_len_beyond_user_blocks():
    # 32 users x 4096 positions need 4096 blocks; the cache has 1024 (32 per user = 1024 positions).
    with pytest.raises(ValueError, match='does not fit'):
        _build(run_llama3_dualmode_decode, {'bs': 32, 'model_name': 'llama3-8B', 'max_seq_len': 4096,
                                            'n_layers': 1})


def _decode_sdpa(cfg):
    ops, _ = _build(run_llama3_dualmode_decode, cfg)
    return [op for op in ops if op.optype == 'ScaledDotProductAttention'][0]


@pytest.mark.unit
def test_decode_default_max_seq_len_fits_user_blocks():
    # bs=32 without max_seq_len: the default 4096 is capped at a user's 32 blocks of 32 = 1024 positions, so the
    # runner builds instead of raising; the decode position is the last slot, 1023, for each of the 32 users.
    sdpa = _decode_sdpa({'bs': 32, 'model_name': 'llama3-8B', 'n_layers': 1})
    assert sdpa.perf_stats['instrs']['exp'] == 32 * 32 * 1024


@pytest.mark.unit
@pytest.mark.parametrize('kv_cache_pos,positions', [(None, 1024), (127, 128), (0, 32)], ids=['default', '127', '0'])
def test_decode_kv_cache_pos_from_cfg(kv_cache_pos, positions):
    # Default: the last slot (max_seq_len - 1). A cfg kv_cache_pos (e.g. a capture's position) overrides it.
    cfg = {'bs': 1, 'model_name': 'llama3-8B', 'max_seq_len': 1024, 'n_layers': 1}
    if kv_cache_pos is not None:
        cfg['kv_cache_pos'] = kv_cache_pos
    assert _decode_sdpa(cfg).perf_stats['instrs']['exp'] == 32 * positions


@pytest.mark.unit
@pytest.mark.parametrize('kv_cache_pos', [-1, 1024, 1.5, True], ids=['negative', 'max_seq_len', 'float', 'bool'])
def test_decode_rejects_bad_kv_cache_pos(kv_cache_pos):
    with pytest.raises(ValueError, match='kv_cache_pos'):
        _build(run_llama3_dualmode_decode, {'bs': 1, 'model_name': 'llama3-8B', 'max_seq_len': 1024,
                                            'n_layers': 1, 'kv_cache_pos': kv_cache_pos})


@pytest.mark.unit
def test_decode_rejects_blocks_not_divisible_by_batch():
    # The page table splits the cache's 1024 blocks over the users; 1024 does not divide by 3.
    with pytest.raises(ValueError, match='must divide by the batch'):
        _build(run_llama3_dualmode_decode, {'bs': 3, 'model_name': 'llama3-8B', 'max_seq_len': 256,
                                            'n_layers': 1})


@pytest.mark.unit
@pytest.mark.parametrize('layout,expected_reshards', [(None, 161), ('wh', 97)], ids=['bh', 'wh'])
def test_decode_reshard_count_matches_capture(layout, expected_reshards):
    # Reshard rows in the 32-layer batch-1 captures: BH p100a 260703 = 161 (5 per block + 1 before the
    # final norm), WH n150 261005 = 97 (3 per block + 1). The default must stay the BH placement:
    # polaris.py opens the device with no arch, so the BH run cannot rely on get_arch_name().
    cfg = {'bs': 1, 'model_name': 'llama3-8B', 'max_seq_len': 1024}
    if layout is not None:
        cfg['decode_reshard_layout'] = layout
    ops, _ = _build(run_llama3_dualmode_decode, cfg)
    assert sum(1 for o in ops if o.optype == 'Reshard') == expected_reshards
