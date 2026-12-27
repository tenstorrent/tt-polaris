# SPDX-FileCopyrightText: (C) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Tests for the DRAM / L1 split of op bytes and the --exclude-l1-from-dram switch."""

import pytest

import ttsim.front.ttnn as ttnn
from ttsim.back.device import Device as BackendDevice
from ttsim.config import get_arspec_from_yaml
from ttsim.front.ttnn.device import Device
from ttsim.front.ttnn.tensor import DataType, Layout, Tensor
from ttsim.ops.op import _split_bytes_by_placement
from ttsim.utils.shim_gates import set_tilize_before_matmul

L1 = ttnn.L1_MEMORY_CONFIG
DRAM = ttnn.DRAM_MEMORY_CONFIG
BYTES = 64 * 64 * 2     # one [1, 1, 64, 64] bf16 tensor


def _t(device, name, memory_config, shape=(1, 1, 64, 64)):
    return Tensor(name=name, shape=list(shape), dtype=DataType.BFLOAT16, layout=Layout.TILE_LAYOUT,
                  device=device, memory_config=memory_config)


def _last_op(device):
    return list(device.ops.values())[-1]


def _split(op):
    return op.inDramBytes, op.inL1Bytes, op.outDramBytes, op.outL1Bytes


def _binary(name, a_config, b_config, out_config):
    device = Device(device_id=0)
    out = getattr(ttnn, name)(_t(device, 'a', a_config), _t(device, 'b', b_config), memory_config=out_config)
    return _last_op(device), out


@pytest.mark.unit
@pytest.mark.parametrize('name', ['add', 'matmul', 'linear'])
@pytest.mark.parametrize('a, b, out, expected', [
    (L1, L1, L1, (0, 2 * BYTES, 0, BYTES)),
    (DRAM, DRAM, DRAM, (2 * BYTES, 0, BYTES, 0)),
    (L1, DRAM, L1, (BYTES, BYTES, 0, BYTES)),
    (L1, L1, DRAM, (0, 2 * BYTES, BYTES, 0)),
], ids=['all_l1', 'all_dram', 'mixed_inputs', 'l1_to_dram'])
def test_split_follows_each_tensors_placement(name, a, b, out, expected):
    op, _ = _binary(name, a, b, out)
    assert _split(op) == expected
    # inBytes / outBytes are totals: they do not depend on placement
    assert (op.perf_stats['inBytes'], op.perf_stats['outBytes']) == (2 * BYTES, BYTES)
    assert (op.perf_stats['inElems'], op.perf_stats['outElems']) == (2 * 64 * 64, 64 * 64)


@pytest.mark.unit
def test_tensor_without_memory_config_counts_as_dram():
    op, out = _binary('add', None, None, None)
    assert out.memory_config() is None
    assert _split(op) == (2 * BYTES, 0, BYTES, 0)


@pytest.mark.unit
def test_later_in_place_retag_does_not_change_a_recorded_op():
    op, out = _binary('add', L1, L1, L1)
    out._memory_config = DRAM       # what to_memory_config does on its in-place path
    assert _split(op) == (0, 2 * BYTES, 0, BYTES)


@pytest.mark.unit
def test_per_tensor_bytes_win_over_tensor_size():
    """A KV-cache op touches a small part of a large DRAM cache; its L1 input must not be scaled down."""
    device = Device(device_id=0)
    cache, new = _t(device, 'cache', DRAM, (1, 1, 1024, 64)), _t(device, 'new', L1)
    assert _split_bytes_by_placement(300, [cache, new], [100, 200]) == (100, 200)
    dram, l1 = _split_bytes_by_placement(300, [cache, new])
    assert dram + l1 == 300 and l1 < 200


def _wormhole(exclude):
    _, devices = get_arspec_from_yaml('config/tt_wh.yaml')
    config = devices['n150'].model_copy(deep=True)
    config.ignore_lut = True
    config.exclude_l1_from_dram = exclude
    return BackendDevice(config)


def _execute(op, exclude):
    op.uses_compute_pipe, op.precision = 'matrix', 'bf16'
    _wormhole(exclude).execute_op(op)
    return op.mem_rd_cycles, op.mem_wr_cycles


@pytest.mark.unit
def test_switch_decides_whether_l1_bytes_cost_dram_time():
    off = _execute(_binary('add', L1, L1, L1)[0], exclude=False)
    assert off == _execute(_binary('add', DRAM, DRAM, DRAM)[0], exclude=False)
    assert min(off) > 0
    assert _execute(_binary('add', L1, L1, L1)[0], exclude=True) == (0, 0)
    assert _execute(_binary('add', DRAM, DRAM, DRAM)[0], exclude=True) == off


@pytest.mark.unit
def test_op_without_recorded_placement_is_all_dram():
    """ONNX and TTSIM graphs never record placement: the switch must not change them."""
    op, _ = _binary('add', DRAM, DRAM, DRAM)
    op.inDramBytes = op.outDramBytes = None
    off = _execute(op, exclude=False)
    assert _split(op) == (2 * BYTES, 0, BYTES, 0)
    op.inDramBytes = op.outDramBytes = None
    assert _execute(op, exclude=True) == off


@pytest.mark.unit
def test_op_with_a_tensor_from_another_device_is_left_unrecorded():
    a, b = _t(Device(device_id=0), 'a', L1), _t(Device(device_id=0), 'b', L1)
    out = ttnn.matmul(a, b, memory_config=L1)
    op = _last_op(out.device)
    assert (op.inDramBytes, op.outDramBytes) == (None, None)


@pytest.mark.unit
def test_switch_defaults_to_off():
    assert BackendDevice(_wormhole(False).simconfig_obj).exclude_l1_from_dram is False
    _, devices = get_arspec_from_yaml('config/tt_wh.yaml')
    assert devices['n150'].exclude_l1_from_dram is False


@pytest.mark.unit
@pytest.mark.parametrize('exclude', [False, True])
def test_graph_run_passes_bandwidth_validation(exclude):
    """get_exec_stats cross-checks total cycles against total bytes; it must use the bytes that were charged."""
    device = Device(device_id=0)
    x = ttnn.add(_t(device, 'a', L1), _t(device, 'b', DRAM), memory_config=L1)
    ttnn.add(x, _t(device, 'c', L1), memory_config=DRAM)
    graph = device.get_graph()
    for op in graph._ops.values():
        op.uses_compute_pipe, op.precision = 'matrix', 'bf16'
    backend = _wormhole(exclude)
    for op in graph._ops.values():
        backend.execute_op(op)
    stats = backend.get_exec_stats(graph, bs=1)
    assert (stats['inBytes'], stats['outBytes']) == (4 * BYTES, 2 * BYTES)
    assert [stats[k] for k in ('inDramBytes', 'inL1Bytes', 'outDramBytes', 'outL1Bytes')] \
        == [BYTES, 3 * BYTES, BYTES, BYTES]


@pytest.mark.unit
def test_tilize_emitted_before_a_1x1_conv_matmul_is_recorded_in_l1():
    """The auto-emitted Tilize keeps its input's placement, and must have it when the op is recorded."""
    device = Device(device_id=0)
    set_tilize_before_matmul(True, device)
    act = Tensor(name='act', shape=[1, 64, 32, 32], dtype=DataType.BFLOAT16, layout=Layout.ROW_MAJOR_LAYOUT,
                 device=device, memory_config=L1)
    ttnn.conv2d(input_tensor=act, weight_tensor=_t(device, 'w', DRAM, (64, 64, 1, 1)),
                bias_tensor=_t(device, 'b', DRAM, (1, 1, 1, 64)), device=device,
                in_channels=64, out_channels=64, batch_size=1, input_height=32, input_width=32,
                kernel_size=(1, 1), stride=(1, 1), padding=(0, 0))
    tilize, = [o for o in device.ops.values() if o.optype == 'Tilize']
    assert tilize.outDramBytes == 0 and tilize.outL1Bytes > 0


@pytest.mark.unit
def test_1x1_conv_matmul_counts_the_stored_weight_and_bias():
    """The weight and bias are bfp8 tiles on the device, so the bias is padded to whole 32x32 tiles."""
    device = Device(device_id=0)
    weight = Tensor(name='w', shape=[64, 64, 1, 1], dtype=DataType.BFLOAT8_B, layout=Layout.ROW_MAJOR_LAYOUT,
                    device=device, memory_config=DRAM)
    bias = Tensor(name='b', shape=[1, 1, 1, 64], dtype=DataType.BFLOAT8_B, layout=Layout.ROW_MAJOR_LAYOUT,
                  device=device, memory_config=DRAM)
    act = _t(device, 'act', L1, (1, 64, 32, 32))
    ttnn.conv2d(input_tensor=act, weight_tensor=weight, bias_tensor=bias, device=device,
                in_channels=64, out_channels=64, batch_size=1, input_height=32, input_width=32,
                kernel_size=(1, 1), stride=(1, 1), padding=(0, 0))
    matmul, = [o for o in device.ops.values() if o.optype == 'MatMul']
    assert matmul.inDramBytes == (4 + 2) * 1088     # 4 weight tiles, 2 bias tiles
    assert matmul.inDramBytes + matmul.inL1Bytes == matmul.perf_stats['inBytes']
