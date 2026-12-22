# SPDX-FileCopyrightText: (C) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Smoke test of the dual-mode Qwen3.5-9B Gated DeltaNet layer (workloads/ttnn/qwen35_dualmode/gdn.py) on the shim.

One layer is built on a Blackhole shim device and run through the default prefill (gated_delta_attn_seq), the
opt-in fused prefill (chunk_gated_delta_rule) and the recurrent decode step.
"""
from collections import Counter

import pytest

from ttsim.front.ttnn.device import ARCH, Device
from ttsim.front.ttnn.tensor import DataType, Layout, Tensor
from workloads.ttnn.qwen35_dualmode.gdn import GatedDeltaNet
from workloads.ttnn.qwen35_dualmode.model_config import GDN_FUSED_PREFILL_ENV, Qwen35Args

DIM = 4096


def _make_device():
    device = Device(device_id=0)
    device.architecture = ARCH.BLACKHOLE
    return device


def _x(device, T):
    return Tensor(name=f'gdn_x_{T}', shape=[1, T, DIM], dtype=DataType.BFLOAT16, layout=Layout.TILE_LAYOUT,
                  device=device)


def _run(fn, device, T):
    """Run one forward; return its output and the op-type counts it emitted."""
    x = _x(device, T)
    before = set(device.ops)
    out = fn(x)
    return out, Counter(op.optype for name, op in device.ops.items() if name not in before)


@pytest.fixture
def gdn_default(monkeypatch):
    monkeypatch.delenv(GDN_FUSED_PREFILL_ENV, raising=False)
    device = _make_device()
    return GatedDeltaNet(Qwen35Args(), device, layer_num=0), device


@pytest.mark.unit
@pytest.mark.parametrize('T, valid_len', [(128, 100), (2048, None)])
def test_default_prefill_runs_one_gated_delta_attn_seq(gdn_default, T, valid_len):
    gdn, device = gdn_default
    out, ops = _run(lambda x: gdn.forward_prefill(x, valid_len=valid_len), device, T)
    assert out.logical_shape().as_list() == [1, T, DIM]
    assert ops['GatedDeltaAttnSeq'] == 1
    assert ops['ChunkGatedDeltaRule'] == 0
    assert ops['Copy'] == 2  # recurrent state and conv state written back


@pytest.mark.unit
def test_fused_prefill_runs_one_chunk_gated_delta_rule(monkeypatch):
    monkeypatch.setenv(GDN_FUSED_PREFILL_ENV, '1')
    device = _make_device()
    gdn = GatedDeltaNet(Qwen35Args(), device, layer_num=0)
    out, ops = _run(lambda x: gdn.forward_prefill(x, valid_len=100), device, 128)
    assert out.logical_shape().as_list() == [1, 128, DIM]
    assert ops['ChunkGatedDeltaRule'] == 1
    assert ops['GatedDeltaAttnSeq'] == 0


@pytest.mark.unit
def test_decode_runs_the_recurrent_step(gdn_default):
    gdn, device = gdn_default
    out, ops = _run(gdn.forward_decode, device, 1)
    assert out.logical_shape().as_list() == [1, 1, DIM]
    assert ops['GatedDeltaAttnSeq'] == 0
    assert ops['ChunkGatedDeltaRule'] == 0
    # conv window copied in place, state staged DRAM -> L1 (to_memory_config), new state copied back
    assert ops['Copy'] == 3
