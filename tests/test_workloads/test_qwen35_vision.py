#!/usr/bin/env python
# SPDX-FileCopyrightText: (C) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Tests for the dual-mode Qwen3.5-9B vision tower (workloads/ttnn/qwen35_dualmode/vision.py), shim path."""

from typing import Any

import pytest

import ttsim.front.ttnn as ttnn
from ttsim.front.ttnn.tensor import DataType
from workloads.ttnn.qwen35_dualmode.model_config import Qwen35VisionArgs
from workloads.ttnn.qwen35_dualmode.test_qwen35_vision import run_qwen35_dualmode_vision
from workloads.ttnn.qwen35_dualmode.vision import (
    PatchMerger,
    VisionBlock,
    make_transformation_mats,
    padded_seq_len,
)

ARGS = Qwen35VisionArgs()

# One vision block on the shim, in emission order. HW also runs a bf16 -> bf16 K typecast and two FillPad ops
# (cos/sin padding) that the shim does not record.
BLOCK_OPS = [
    'LayerNormalization', 'MatMul', 'Add', 'CreateQKVHeads',
    'RotaryEmbeddingLlama', 'RotaryEmbeddingLlama', 'Typecast', 'Typecast',
    'ScaledDotProductAttention', 'ConcatHeads', 'MatMul', 'Add', 'Add',
    'LayerNormalization', 'MatMul', 'MatMul', 'Add', 'Add',
]
MERGER_OPS = ['LayerNormalization', 'Untilize', 'Reshape', 'Tilize', 'MatMul', 'MatMul', 'Add']


def _dram_input(dev: Any, shape: list[int]) -> Any:
    t = ttnn.zeros(shape, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    t._memory_config = ttnn.DRAM_MEMORY_CONFIG
    return t


@pytest.fixture
def dev():
    d = ttnn.open_device(device_id=0)
    yield d
    ttnn.close_device(d)


@pytest.mark.unit
@pytest.mark.parametrize('patches,expected', [(1, 2048), (1024, 2048), (2047, 2048), (2048, 4096)])
def test_padded_seq_len(patches, expected):
    assert padded_seq_len(patches) == expected


@pytest.mark.unit
def test_vision_block_shapes(dev):
    seq_len = 2048
    block = VisionBlock(ARGS, dev, make_transformation_mats(dev))
    x = _dram_input(dev, [1, 1, seq_len, ARGS.hidden_size])
    rot = [_dram_input(dev, [1, 1, seq_len, ARGS.head_dim]) for _ in range(2)]
    out = block.forward(x, rot)
    assert [int(d) for d in out.shape] == [1, 1, seq_len, ARGS.hidden_size]
    assert out._ttnn_dtype == DataType.BFLOAT16

    ops = list(dev.ops.values())
    tensors = dict(dev.tensors)
    assert [o.optype for o in ops] == BLOCK_OPS
    # QKV width: 16 heads of head_dim 72 padded to 96, times q/k/v.
    assert list(tensors[ops[1].outList[0]].shape) == [1, 1, seq_len, 3 * 16 * 96]
    for i in range(3):
        assert list(tensors[ops[3].outList[i]].shape) == [1, 16, seq_len, 96]
    # Rope reads cos/sin padded to the 96-wide head.
    for rope in (o for o in ops if o.optype == 'RotaryEmbeddingLlama'):
        assert list(tensors[rope.inList[1]].shape) == [1, 1, seq_len, 96]
    # SDPA: q and v are bf8; k stays bf16 (KV_CACHE dtype bf16 under the accuracy preset).
    sdpa = ops[BLOCK_OPS.index('ScaledDotProductAttention')]
    assert [tensors[t]._ttnn_dtype for t in sdpa.inList] == [DataType.BFLOAT8_B, DataType.BFLOAT16,
                                                              DataType.BFLOAT8_B]
    # Matmul fidelity: QKV / WO HiFi4, MLP FC1 / FC2 HiFi2.
    assert [o.attrs.get('math_fidelity') for o in ops if o.optype == 'MatMul'] == ['HiFi4', 'HiFi4', 'HiFi2',
                                                                                    'HiFi2']
    # FC1 carries the bias and the fused GELU; its width is intermediate 4304 padded to 4320.
    fc1 = [o for o in ops if o.optype == 'MatMul'][2]
    assert fc1.attrs.get('fused_activation') == 'gelu' and len(fc1.inList) == 3
    assert int(tensors[fc1.inList[1]].shape[-1]) == 4320
    # Both residual adds stay bf16 (HW binary output dtype follows input_a).
    assert tensors[ops[12].outList[0]]._ttnn_dtype == DataType.BFLOAT16
    assert tensors[ops[17].outList[0]]._ttnn_dtype == DataType.BFLOAT16


@pytest.mark.unit
@pytest.mark.parametrize('seq_len', [2048, 4096])
def test_patch_merger_output(dev, seq_len):
    merger = PatchMerger(ARGS, dev, ttnn.bfloat8_b)
    out = merger.forward(_dram_input(dev, [1, 1, seq_len, ARGS.hidden_size]))
    assert [int(d) for d in out.shape][-2:] == [seq_len // 4, ARGS.out_hidden_size]
    ops = list(dev.ops.values())
    assert [o.optype for o in ops] == MERGER_OPS
    reshape = ops[MERGER_OPS.index('Reshape')]
    assert list(dev.tensors[reshape.outList[0]].shape) == [1, 1, seq_len // 4, 4 * ARGS.hidden_size]


@pytest.mark.unit
def test_runner_builds_graph(dev):
    out = run_qwen35_dualmode_vision('qwen35_dualmode_vision', dev, {'image_patches': 1024, 'n_layers': 2})
    assert [int(d) for d in out.shape] == [1, 1, 2048 // 4, ARGS.out_hidden_size]
    ops = list(dev.ops.values())
    assert [o.optype for o in ops] == BLOCK_OPS * 2 + MERGER_OPS
    graph = dev.get_graph()
    assert graph is not None


@pytest.mark.unit
@pytest.mark.parametrize('cfg,match', [
    ({'image_patches': 0}, 'image_patches'),
    ({'n_layers': 0}, 'n_layers'),
    ({'n_layers': 28}, 'n_layers'),
], ids=['zero_patches', 'zero_layers', 'too_many_layers'])
def test_runner_rejects_bad_config(dev, cfg, match):
    with pytest.raises(ValueError, match=match):
        run_qwen35_dualmode_vision('qwen35_dualmode_vision', dev, cfg)
