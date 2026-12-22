#!/usr/bin/env python
# SPDX-FileCopyrightText: (C) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Graph-build tests for the dual-mode Qwen3.5-9B text model (workloads/ttnn/qwen35_dualmode) on the TT-Polaris shim:
gated full attention (prefill T=128 / 2048, decode), the MLP, a 4-layer model (3 Gated DeltaNet + 1 full attention)
and both runners. The Gated DeltaNet is a stub in the model tests; the runner tests use the real gdn.GatedDeltaNet
when it imports, else the stub."""
from collections import Counter

import pytest

import ttsim.front.ttnn as ttnn
from workloads.ttnn.qwen35_dualmode import decoder as decoder_mod
from workloads.ttnn.qwen35_dualmode.attention import GatedAttention
from workloads.ttnn.qwen35_dualmode.mlp import MLP
from workloads.ttnn.qwen35_dualmode.model import Qwen35Model
from workloads.ttnn.qwen35_dualmode.model_config import KV_BLOCK_SIZE, Qwen35Args
from workloads.ttnn.qwen35_dualmode.test_qwen35_decode import run_qwen35_dualmode_decode
from workloads.ttnn.qwen35_dualmode.test_qwen35_prefill import run_qwen35_dualmode_prefill

MAX_SEQ = 4096
NUM_BLOCKS = MAX_SEQ // KV_BLOCK_SIZE


class StubGatedDeltaNet:
    """Shape-preserving stand-in for gdn.GatedDeltaNet: one Mul per call."""

    def __init__(self, args, device, layer_num):
        self.layer_num = layer_num

    def forward_prefill(self, x, valid_len=None):
        return ttnn.multiply(x, x)

    def forward_decode(self, x):
        return ttnn.multiply(x, x)


def _real_gdn_available():
    try:
        decoder_mod.gdn_class()
        return True
    except Exception:  # noqa: BLE001 - any import failure means the stub is used
        return False


@pytest.fixture
def dev():
    d = ttnn.open_device(device_id=0)
    yield d
    ttnn.close_device(d)


@pytest.fixture
def stub_gdn(monkeypatch):
    monkeypatch.setattr(decoder_mod, 'gdn_class', lambda: StubGatedDeltaNet)


def _zeros(shape, dtype, dev, layout=ttnn.TILE_LAYOUT):
    return ttnn.zeros(list(shape), dtype=dtype, layout=layout, device=dev)


def _attention(dev, args):
    attn = GatedAttention(args, dev, 3)
    shape = [NUM_BLOCKS, args.n_kv_heads, KV_BLOCK_SIZE, args.head_dim]
    attn.set_paged_kv_cache(_zeros(shape, ttnn.bfloat16, dev), _zeros(shape, ttnn.bfloat16, dev))
    return attn


def _optypes(dev, start=0):
    return [o.optype for o in list(dev.ops.values())[start:]]


@pytest.mark.unit
@pytest.mark.parametrize('T', [128, 2048])
def test_attention_prefill_shapes(dev, T):
    args = Qwen35Args()
    attn = _attention(dev, args)
    x = _zeros([1, T, args.dim], ttnn.bfloat16, dev)
    cos = _zeros([1, T, args.rope_head_dim], ttnn.bfloat16, dev)
    sin = _zeros([1, T, args.rope_head_dim], ttnn.bfloat16, dev)
    pt = _zeros([1, NUM_BLOCKS], ttnn.int32, dev, ttnn.ROW_MAJOR_LAYOUT)
    chunk_pt = _zeros([1, T // KV_BLOCK_SIZE], ttnn.int32, dev, ttnn.ROW_MAJOR_LAYOUT)
    csi = _zeros([1], ttnn.int32, dev, ttnn.ROW_MAJOR_LAYOUT)
    n0 = len(dev.ops)
    out = attn.forward_prefill(x, cos, sin, pt, chunk_pt, csi)
    assert list(out.shape) == [1, T, args.dim]
    ops = list(dev.ops.values())[n0:]
    counts = Counter(o.optype for o in ops)
    assert counts['MatMul'] == 4
    assert counts['PagedFillCache'] == 2
    assert counts['ScaledDotProductAttention'] == 1
    assert counts['LayerNormalization'] == 2
    sdpa = next(o for o in ops if o.optype == 'ScaledDotProductAttention')
    assert list(dev.tensors[sdpa.inList[0]].shape) == [1, args.n_heads, T, args.head_dim]
    fill = next(o for o in ops if o.optype == 'PagedFillCache')
    assert list(dev.tensors[fill.inList[1]].shape) == [1, args.n_kv_heads, T, args.head_dim]


@pytest.mark.unit
def test_attention_decode_shapes(dev):
    args = Qwen35Args()
    attn = _attention(dev, args)
    dev.kv_cache_pos = 128
    x = _zeros([1, 1, args.dim], ttnn.bfloat16, dev)
    cos = _zeros([1, 1, args.rope_head_dim], ttnn.bfloat16, dev)
    sin = _zeros([1, 1, args.rope_head_dim], ttnn.bfloat16, dev)
    cur_pos = _zeros([1], ttnn.int32, dev, ttnn.ROW_MAJOR_LAYOUT)
    pt = _zeros([1, NUM_BLOCKS], ttnn.int32, dev, ttnn.ROW_MAJOR_LAYOUT)
    n0 = len(dev.ops)
    out = attn.forward_decode(x, cos, sin, cur_pos, pt)
    assert list(out.shape) == [1, 1, args.dim]
    ops = list(dev.ops.values())[n0:]
    counts = Counter(o.optype for o in ops)
    assert counts['MatMul'] == 4
    assert counts['PagedUpdateCache'] == 2
    assert counts['InterleavedToSharded'] == 2
    assert counts['ScaledDotProductAttention'] == 1
    sdpa = next(o for o in ops if o.optype == 'ScaledDotProductAttention')
    assert list(dev.tensors[sdpa.inList[0]].shape) == [1, 1, args.n_heads, args.head_dim]
    assert sdpa.attrs.get('decode') and sdpa.attrs.get('has_page_table')


@pytest.mark.unit
@pytest.mark.parametrize('T', [1, 128, 1024])
def test_mlp_shapes(dev, T):
    args = Qwen35Args()
    mlp = MLP(args, dev)
    x = _zeros([1, T, args.dim], ttnn.bfloat16, dev)
    n0 = len(dev.ops)
    out = mlp.forward(x)
    assert list(out.shape) == [1, T, args.dim]
    ops = list(dev.ops.values())[n0:]
    assert [o.optype for o in ops] == ['MatMul', 'MatMul', 'Mul', 'MatMul']
    assert ops[0].attrs.get('fused_activation') == 'silu'
    mc = dev.tensors[ops[-1].outList[0]].memory_config()
    assert mc.buffer_type.name == ('L1' if T <= 512 else 'DRAM')


def _model(dev):
    args = Qwen35Args(n_layers=4, max_seq_len=MAX_SEQ)
    model = Qwen35Model(args, dev)
    model.allocate_kv_caches(NUM_BLOCKS)
    return args, model


@pytest.mark.unit
def test_model_4_layer_prefill(dev, stub_gdn):
    args, model = _model(dev)
    assert [layer.is_full_attention for layer in model.layers] == [False, False, False, True]
    T = 128
    tokens = _zeros([1, T], ttnn.uint32, dev, ttnn.ROW_MAJOR_LAYOUT)
    cos, sin = model.prefill_rot_mats(0, T)
    pt = _zeros([1, NUM_BLOCKS], ttnn.int32, dev, ttnn.ROW_MAJOR_LAYOUT)
    chunk_pt = _zeros([1, T // KV_BLOCK_SIZE], ttnn.int32, dev, ttnn.ROW_MAJOR_LAYOUT)
    csi = _zeros([1], ttnn.int32, dev, ttnn.ROW_MAJOR_LAYOUT)
    hidden = model.forward_prefill_chunk(tokens, cos, sin, csi, pt, chunk_pt, valid_len=100)
    assert list(hidden.shape) == [1, T, args.dim]
    logits = model.masked_bucket_logits(hidden, 100)
    assert list(logits.shape) == [1, 1, args.vocab_size]
    types = _optypes(dev)
    assert types[:4] == ['Embedding', 'Slice', 'Slice', 'Where']
    assert types.count('PagedFillCache') == 2
    assert types[-1] == 'MatMul'


@pytest.mark.unit
def test_model_4_layer_decode(dev, stub_gdn):
    args, model = _model(dev)
    dev.kv_cache_pos = 200
    tokens = _zeros([1, 1], ttnn.uint32, dev, ttnn.ROW_MAJOR_LAYOUT)
    cur_pos = _zeros([1], ttnn.int32, dev, ttnn.ROW_MAJOR_LAYOUT)
    pt = _zeros([1, NUM_BLOCKS], ttnn.int32, dev, ttnn.ROW_MAJOR_LAYOUT)
    logits = model.forward_decode(tokens, model.decode_rope_packed(200), cur_pos, pt)
    assert list(logits.shape) == [1, 1, args.vocab_size]
    types = _optypes(dev)
    assert types[:3] == ['Slice', 'Slice', 'Embedding']
    assert types.count('PagedUpdateCache') == 2
    assert types.count('ScaledDotProductAttention') == 1


@pytest.fixture(params=['real_gdn', 'stub_gdn'])
def gdn_mode(request, monkeypatch):
    if request.param == 'real_gdn':
        if not _real_gdn_available():
            pytest.skip('gdn.py is missing or does not import')
    else:
        monkeypatch.setattr(decoder_mod, 'gdn_class', lambda: StubGatedDeltaNet)
    return request.param


def _logits_shape(dev):
    lm = [o for o in dev.ops.values() if o.optype == 'MatMul'][-1]
    return list(dev.tensors[lm.outList[0]].shape)


@pytest.mark.unit
@pytest.mark.parametrize('seq_len', [128, 4096 + 300], ids=['masked_bucket', 'chunked'])
def test_prefill_runner_builds(dev, gdn_mode, seq_len):
    run_qwen35_dualmode_prefill('qwen35_dualmode', dev, {'bs': 1, 'n_layers': 4, 'seq_len': seq_len,
                                                         'max_seq_len': 8192})
    assert _logits_shape(dev) == [1, 1, 248320]
    n_chunks = seq_len // 2048 + 1
    assert _optypes(dev).count('PagedFillCache') == 2 * n_chunks


@pytest.mark.unit
def test_prefill_runner_chunk_boundary(dev, stub_gdn):
    run_qwen35_dualmode_prefill('qwen35_dualmode', dev, {'n_layers': 4, 'seq_len': 2048, 'max_seq_len': 4096})
    assert _logits_shape(dev) == [1, 1, 248320]


@pytest.mark.unit
def test_decode_runner_builds(dev, gdn_mode):
    run_qwen35_dualmode_decode('qwen35_dualmode', dev, {'bs': 1, 'n_layers': 4, 'cur_pos': 300,
                                                        'max_seq_len': 4096})
    assert dev.kv_cache_pos == 300
    assert _logits_shape(dev) == [1, 1, 248320]


@pytest.mark.unit
@pytest.mark.parametrize('runner,overrides,match', [
    (run_qwen35_dualmode_prefill, {'bs': 2}, 'batch 1'),
    (run_qwen35_dualmode_prefill, {'seq_len': 5000}, 'seq_len'),
    (run_qwen35_dualmode_prefill, {'max_seq_len': 100}, 'max_seq_len'),
    (run_qwen35_dualmode_decode, {'cur_pos': 4096}, 'cur_pos'),
])
def test_runner_rejects_bad_config(dev, stub_gdn, runner, overrides, match):
    with pytest.raises(ValueError, match=match):
        runner('qwen35_dualmode', dev, dict({'n_layers': 4, 'max_seq_len': 4096}, **overrides))

