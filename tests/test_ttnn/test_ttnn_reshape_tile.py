#!/usr/bin/env python
# SPDX-FileCopyrightText: (C) 2025 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Device TILE reshape records Untilize* + TilizeWithValPadding (not Reshape)."""

import pytest

import ttsim.front.ttnn as ttnn
from ttsim.front.ttnn.device import ARCH, Device
from ttsim.front.ttnn.tensor import DataType, Layout, Tensor
from ttsim.front.ttnn.ttnn_shim import ExecutionMode, set_execution_mode


@pytest.mark.unit
def test_ttnn_reshape_tile_device_track_is_untilize_then_tilize_with_val_padding():
    set_execution_mode(ExecutionMode.TRACK_ONLY)
    try:
        device = Device(device_id=0)
        device.architecture = ARCH.WORMHOLE_B0
        # 3*10*10 == 300 == 30*10
        inp = Tensor(
            name="tile_reshape_in",
            shape=[3, 10, 10],
            dtype=DataType.BFLOAT16,
            layout=Layout.TILE_LAYOUT,
            padded_shape=[3, 16, 16],
            device=device,
        )
        out = ttnn.reshape(inp, (30, 10))
        assert out.logical_shape().as_list() == [30, 10]
        assert out.layout == Layout.TILE_LAYOUT
        seq = [op.optype for op in device.ops.values()]
        assert seq == ["UntilizeWithUnpadding", "TilizeWithValPadding"]
        assert "Reshape" not in seq
        ops_list = list(device.ops.values())
        uwu = ops_list[0]
        assert uwu.optype == "UntilizeWithUnpadding"
        ps = uwu.perf_stats
        assert ps is not None
        # The TILE input is read as whole 32x32 tiles of its padded shape [3,16,16]: [3,32,32], as every
        # data-movement op counts a TILE tensor's storage.
        assert ps["inElems"] == 3 * 32 * 32
        assert ps["outElems"] == 30 * 10
        assert ps["instrs"]["mov"] == 30 * 10
    finally:
        set_execution_mode(ExecutionMode.TRACK_ONLY)


@pytest.mark.unit
def test_ttnn_reshape_tile_aligned_uses_untilize_then_tilize():
    set_execution_mode(ExecutionMode.TRACK_ONLY)
    try:
        device = Device(device_id=0)
        device.architecture = ARCH.WORMHOLE_B0
        inp = Tensor(
            name="tile_aligned",
            shape=[1, 32, 32],
            dtype=DataType.BFLOAT16,
            layout=Layout.TILE_LAYOUT,
            padded_shape=[1, 32, 32],
            device=device,
        )
        out = ttnn.reshape(inp, (32, 32))
        assert out.logical_shape().as_list() == [32, 32]
        seq = [op.optype for op in device.ops.values()]
        assert seq == ["Untilize", "TilizeWithValPadding"]
        uop = list(device.ops.values())[0]
        assert uop.optype == "Untilize"
        ps = uop.perf_stats
        assert ps is not None
        assert ps["inElems"] == 1 * 32 * 32
        assert ps["outElems"] == 1 * 32 * 32
        assert ps["instrs"]["mov"] == 1 * 32 * 32
    finally:
        set_execution_mode(ExecutionMode.TRACK_ONLY)


@pytest.mark.unit
@pytest.mark.parametrize("dtype, tile_bytes", [(DataType.BFLOAT8_B, 1088), (DataType.BFLOAT4_B, 576)])
@pytest.mark.parametrize("shape", [[1, 1, 64, 64], [1, 1, 40, 64]], ids=["aligned", "padded"])
def test_ttnn_reshape_tile_keeps_block_float_dtype(dtype, tile_bytes, shape):
    """A reshape keeps the tensor's dtype. tt-metal's reshape typecasts a block-float tensor (bfp8 and bfp4) to
    bf16 before it moves data and back afterwards (reshape.cpp); the shim folds the first typecast into the
    internal untilize, so bfp4 is valid here although a direct bfp4 untilize is not. The re-tilize converts
    back, so the output is the input's dtype and its TilizeWithValPadding writes block-float tiles:
    [1,64,H] -> 2 x ceil(H/32) tiles."""
    set_execution_mode(ExecutionMode.TRACK_ONLY)
    try:
        device = Device(device_id=0)
        device.architecture = ARCH.WORMHOLE_B0
        inp = Tensor(name="reshape_bf_in", shape=shape, dtype=dtype, layout=Layout.TILE_LAYOUT, device=device)
        out = ttnn.reshape(inp, (1, 64, shape[2]))
        assert out._ttnn_dtype == dtype
        ops = list(device.ops.values())
        untilize, twvp = ops[0], ops[1]
        assert untilize.optype in ("Untilize", "UntilizeWithUnpadding")
        assert twvp.optype == "TilizeWithValPadding"
        assert twvp.perf_stats["outBytes"] == 2 * ((shape[2] + 31) // 32) * tile_bytes
    finally:
        set_execution_mode(ExecutionMode.TRACK_ONLY)
