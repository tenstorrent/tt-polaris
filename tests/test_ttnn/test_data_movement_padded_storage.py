# SPDX-FileCopyrightText: (C) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Data-movement ops keep the input's padded shape and count traffic on padded storage.

Covers Copy, InterleavedToSharded, ShardedToInterleaved, Reshard, Move and Halo with a TILE-layout input
that is not tile-aligned (and, for the builders that keep the input's storage, whose padded shape exceeds
tile rounding).

    BF16 TILE, logical [1, 1, 1, 33], padded [1, 1, 32, 64]:
        logical bytes = 33 * 2 = 66        (what was recorded before)
        padded bytes  = 32 * 64 * 2 = 4096 (what the hardware moves)

Copy is covered through ``copy_op``.
Every expected value is derived by hand.
"""

import numpy as np
import pytest

from ttsim.front.ttnn.device import ARCH, Device
from ttsim.front.ttnn.op import _interleaved_to_sharded, _move, halo
from ttsim.ops.tensor import Shape
from ttsim.front.ttnn.tensor import DataType, Layout, Tensor
from ttsim.front.ttnn.ttnn_shim import copy_op, interleaved_to_sharded_op, reshard_op, sharded_to_interleaved_op

BFP8_TILE = 1088


class _MC:
    memory_layout = None
    buffer_type = None


SHIM_OPS = [
    ("Copy", lambda x: copy_op(x, _MC())),
    ("InterleavedToSharded", interleaved_to_sharded_op),
    ("ShardedToInterleaved", sharded_to_interleaved_op),
    ("Reshard", reshard_op),
]
# Every builder whose output keeps the input's storage, and so its padded shape.
KEEPING_OPS = SHIM_OPS + [("Move", _move), ("InterleavedToSharded", _interleaved_to_sharded)]
ALL_OPS = SHIM_OPS + [("Move", _move), ("Halo", halo)]


def _ids(ops):
    """Test ids: the optype, with the generic (op.py) builder marked where the shim has one too."""
    return [f"{o}-generic" if fn is _interleaved_to_sharded else o for o, fn in ops]


def _device():
    device = Device(device_id=0)
    device.architecture = ARCH.BLACKHOLE
    return device


def _tile_tensor(logical, padded=None, dtype=DataType.BFLOAT16, name="x"):
    return Tensor(name=name, shape=logical, dtype=dtype, layout=Layout.TILE_LAYOUT,
                  padded_shape=padded, device=_device())


def _perf(out, optype):
    return [o for o in out.device.ops.values() if o.optype == optype][0].perf_stats


# =========================================================================
# defect 1: the builders that keep the input's storage keep its padded shape on the output
# =========================================================================

@pytest.mark.unit
@pytest.mark.parametrize("optype, builder", KEEPING_OPS, ids=_ids(KEEPING_OPS))
def test_builder_keeps_explicit_padded_shape(optype, builder):
    """logical [1,1,32,32], padded [1,1,64,32] (beyond tile rounding): the output keeps both."""
    x = _tile_tensor([1, 1, 32, 32], padded=[1, 1, 64, 32])
    out = builder(x)
    assert list(out.padded_shape()) == [1, 1, 64, 32]
    assert list(out.logical_shape()) == [1, 1, 32, 32]


@pytest.mark.unit
@pytest.mark.parametrize("optype, builder", KEEPING_OPS, ids=_ids(KEEPING_OPS))
def test_builder_ignores_stale_padded_shape_that_still_covers(optype, builder):
    """Stale padded [1,1,64,64] still covers the new shape [1,1,1,33]: only the basis check rejects it. The
    output keeps tile rounding [1,1,32,64], and traffic is 2 tiles (4096 B), not the stale 4 tiles (8192 B)."""
    x = _tile_tensor([1, 1, 32, 32], padded=[1, 1, 64, 64])
    x.shape = Shape([1, 1, 1, 33])
    out = builder(x)
    assert list(out.padded_shape()) == [1, 1, 32, 64]
    p = _perf(out, optype)
    assert p["inBytes"] == p["outBytes"] == 4096


@pytest.mark.unit
@pytest.mark.parametrize("optype, builder", KEEPING_OPS, ids=_ids(KEEPING_OPS))
def test_builder_never_shrinks_below_tile_rounding(optype, builder):
    """A tensor re-tagged TILE after shape inference (as conv outputs are) keeps its untiled padded shape
    [1,1,1,33]. The output keeps its own tile rounding [1,1,32,64]; traffic is counted on whole tiles."""
    x = Tensor(name="x", shape=[1, 1, 1, 33], dtype=DataType.BFLOAT16, layout=Layout.ROW_MAJOR_LAYOUT,
               device=_device())
    x.layout = Layout.TILE_LAYOUT
    out = builder(x)
    assert list(out.padded_shape()) == [1, 1, 32, 64]
    p = _perf(out, optype)
    assert p["inElems"] == p["outElems"] == 32 * 64
    assert p["inBytes"] == p["outBytes"] == 4096


@pytest.mark.unit
def test_move_to_other_layout_does_not_copy_padding():
    """Move to ROW_MAJOR from a TILE input padded [1,1,64,32]: the row-major output is not given tile padding."""
    x = _tile_tensor([1, 1, 32, 32], padded=[1, 1, 64, 32])
    out = _move(x, layout=Layout.ROW_MAJOR_LAYOUT)
    assert out.layout == Layout.ROW_MAJOR_LAYOUT
    assert list(out.padded_shape()) == [1, 1, 32, 32]
    assert out.storage_nbytes() == 32 * 32 * 2
    p = _perf(out, "Move")
    assert p["inBytes"] == 64 * 32 * 2                # the TILE input's padded storage
    assert p["outElems"] == 32 * 32 and p["outBytes"] == 32 * 32 * 2   # the row-major output, no padding


# keep_padded_shape_of guards, called directly
@pytest.mark.unit
def test_keep_padded_shape_rejects_padding_that_does_not_cover():
    """A current padded shape [1,1,16,64] smaller than the logical [1,1,32,32] in one dim is not copied (the
    per-dimension maximum would otherwise add width padding [1,1,32,64])."""
    src = _tile_tensor([1, 1, 32, 32], padded=[1, 1, 16, 64])
    dst = _tile_tensor([1, 1, 32, 32], name="y")
    assert dst.keep_padded_shape_of(src) is False
    assert list(dst.padded_shape()) == [1, 1, 32, 32]


@pytest.mark.unit
def test_keep_padded_shape_rejects_other_rank():
    """A padded shape of another rank ([32, 64] for a rank-4 tensor) is not copied."""
    src = _tile_tensor([1, 1, 32, 32], padded=[32, 64])
    dst = _tile_tensor([1, 1, 32, 32], name="y")
    assert dst.keep_padded_shape_of(src) is False
    assert list(dst.padded_shape()) == [1, 1, 32, 32]


@pytest.mark.unit
def test_keep_padded_shape_rejects_other_logical_shape():
    """Source [1,1,32,32] padded [1,1,64,32]; destination [1,1,32,64]: shapes differ, nothing is copied (the
    maximum would otherwise give [1,1,64,64])."""
    src = _tile_tensor([1, 1, 32, 32], padded=[1, 1, 64, 32])
    dst = _tile_tensor([1, 1, 32, 64], name="y")
    assert dst.keep_padded_shape_of(src) is False
    assert list(dst.padded_shape()) == [1, 1, 32, 64]


@pytest.mark.unit
def test_keep_padded_shape_leaves_shapeless_tensor():
    """An output created without a shape (shape Shape([])) fails the shape check and is left unchanged."""
    src = _tile_tensor([1, 1, 32, 32], padded=[1, 1, 64, 32])
    dst = Tensor(name="y", device=_device(), layout=Layout.TILE_LAYOUT)
    assert dst.keep_padded_shape_of(src) is False
    assert list(dst.padded_shape()) == []


@pytest.mark.unit
def test_halo_does_not_inherit_padding():
    """Halo is not a storage-keeping op: its output takes tile rounding of its own shape, not the input's
    explicit padding [1,1,64,32]."""
    x = _tile_tensor([1, 1, 32, 32], padded=[1, 1, 64, 32])
    out = halo(x)
    assert list(out.padded_shape()) == [1, 1, 32, 32]


@pytest.mark.unit
def test_rank1_tile_tensor_counts_one_row_of_tiles():
    """TILE [33] is stored as [1, 33] -> 1 x 2 tiles: 2048 elements and 4096 B, the same view on both counts."""
    x = Tensor(name="x", shape=[33], dtype=DataType.BFLOAT16, layout=Layout.TILE_LAYOUT, device=_device())
    p = _perf(copy_op(x, _MC()), "Copy")
    assert p["inElems"] == p["outElems"] == 32 * 64
    assert p["inBytes"] == p["outBytes"] == 2 * 2048


@pytest.mark.unit
def test_keep_padded_shape_records_basis():
    """The copied padded shape is current for the destination, so byte accounting uses it."""
    src = _tile_tensor([1, 1, 32, 32], padded=[1, 1, 64, 32])
    dst = _tile_tensor([1, 1, 32, 32], name="y")
    dst._padded_basis = None
    assert dst.keep_padded_shape_of(src) is True
    assert dst._padded_basis == [1, 1, 32, 32]
    assert dst._storage_shape_list() == [1, 1, 64, 32]


@pytest.mark.unit
@pytest.mark.parametrize("optype, builder", SHIM_OPS, ids=_ids(SHIM_OPS))
def test_builder_default_padding_unchanged(optype, builder):
    """No explicit padding: the padded shape is plain tile rounding, as before."""
    x = _tile_tensor([1, 1, 1, 33])
    out = builder(x)
    assert list(out.padded_shape()) == [1, 1, 32, 64]


# =========================================================================
# defect 2: traffic is counted on the padded storage (bf16: elements x 2 B)
# =========================================================================

@pytest.mark.unit
@pytest.mark.parametrize("optype, op_fn", ALL_OPS, ids=_ids(ALL_OPS))
def test_traffic_counts_padded_storage(optype, op_fn):
    x = _tile_tensor([1, 1, 1, 33])           # padded [1, 1, 32, 64]
    out = op_fn(x)
    p = _perf(out, optype)
    assert p["inElems"] == p["outElems"] == 32 * 64
    assert p["inBytes"] == p["outBytes"] == 32 * 64 * 2 == 4096     # not 33 * 2 = 66
    assert p["instrs"] == {"mov": 32 * 64}
    assert list(out.logical_shape()) == [1, 1, 1, 33]               # output logical shape unchanged


@pytest.mark.unit
@pytest.mark.parametrize("optype, op_fn", ALL_OPS, ids=_ids(ALL_OPS))
def test_traffic_counts_explicit_padding(optype, op_fn):
    """Explicit padded shape [1,1,64,32] beyond tile rounding of [1,1,32,32]. The storage-keeping ops write
    the same padded buffer; Halo writes a new buffer on its own shape (1 tile)."""
    x = _tile_tensor([1, 1, 32, 32], padded=[1, 1, 64, 32])
    p = _perf(op_fn(x), optype)
    assert p["inBytes"] == 64 * 32 * 2 == 4096
    assert p["outBytes"] == (32 * 32 * 2 if optype == "Halo" else 4096)


@pytest.mark.unit
@pytest.mark.parametrize("optype, op_fn", ALL_OPS, ids=_ids(ALL_OPS))
def test_aligned_tile_input_unchanged(optype, op_fn):
    x = _tile_tensor([1, 1, 64, 64])
    p = _perf(op_fn(x), optype)
    assert p["inElems"] == p["outElems"] == 64 * 64
    assert p["inBytes"] == p["outBytes"] == 64 * 64 * 2


# =========================================================================
# defect 2: dtype- and tile-aware bytes
# =========================================================================

@pytest.mark.unit
@pytest.mark.parametrize("optype, op_fn", ALL_OPS, ids=_ids(ALL_OPS))
def test_poc_bytes_bf16_padded_tiles(optype, op_fn):
    p = _perf(op_fn(_tile_tensor([1, 1, 1, 33])), optype)
    assert p["inBytes"] == p["outBytes"] == 1 * 2 * 1024 * 2 == 4096   # 2 bf16 tiles


@pytest.mark.unit
@pytest.mark.parametrize("optype, op_fn", ALL_OPS, ids=_ids(ALL_OPS))
def test_no_tt_dtype_falls_back_to_element_size(optype, op_fn):
    """A tensor with only a numpy dtype has no TT dtype: bytes = padded elements x element_size (2)."""
    x = Tensor(name="x", shape=[1, 1, 1, 33], dtype=np.dtype("float32"), layout=Layout.TILE_LAYOUT,
               device=_device())
    assert x._ttnn_dtype is None
    p = _perf(op_fn(x), optype)
    assert p["inElems"] == p["outElems"] == 32 * 64
    assert p["inBytes"] == p["outBytes"] == 32 * 64 * 2


@pytest.mark.unit
@pytest.mark.parametrize("optype, op_fn", ALL_OPS, ids=_ids(ALL_OPS))
def test_poc_bytes_bfp8_padded_tiles(optype, op_fn):
    """[1,1,1,33] bfp8 pads to 2 tiles = 2176 B (element_size 2 would give 4096)."""
    p = _perf(op_fn(_tile_tensor([1, 1, 1, 33], dtype=DataType.BFLOAT8_B)), optype)
    assert p["inBytes"] == p["outBytes"] == 2 * BFP8_TILE == 2176


@pytest.mark.unit
@pytest.mark.parametrize("optype, op_fn", ALL_OPS, ids=_ids(ALL_OPS))
def test_conv_path_tensor_uses_hw_shape_not_logical(optype, op_fn):
    """Logical NCHW [1,64,56,56], stored [1,1,3136,64] bfp8 TILE: 98 x 2 tiles = 213248 B.

    Padding the logical H x W (56x56 -> 64x64) would count 1 * 64 * 2 * 2 = 256 tiles.
    """
    x = _tile_tensor([1, 64, 56, 56], dtype=DataType.BFLOAT8_B)
    x.hw_shape = [1, 1, 56 * 56, 64]
    p = _perf(op_fn(x), optype)
    assert p["inElems"] == p["outElems"] == 3136 * 64
    assert p["inBytes"] == p["outBytes"] == 98 * 2 * BFP8_TILE == 213248
    assert p["inBytes"] != 256 * BFP8_TILE


@pytest.mark.unit
def test_halo_output_sized_by_its_own_dtype():
    """Halo output is bf16 row-major: bytes follow the OUTPUT dtype and layout, not the bfp8 input's."""
    x = _tile_tensor([1, 64, 56, 56], dtype=DataType.BFLOAT8_B)
    x.hw_shape = [1, 1, 56 * 56, 64]
    out = halo(x, dtype=DataType.BFLOAT16, layout=Layout.ROW_MAJOR_LAYOUT)
    p = _perf(out, "Halo")
    assert p["inBytes"] == 98 * 2 * BFP8_TILE
    assert p["outBytes"] == 3136 * 64 * 2          # row-major bf16, no padding, no tile overhead


@pytest.mark.unit
def test_halo_passthrough_output_sized_on_its_own_layout():
    """No hw_shape (no halo extension): a TILE [1,1,1,33] input is read as 2 tiles; the row-major bf16
    output is written on its own shape, 33 x 2 B, not on the input's tile padding."""
    x = _tile_tensor([1, 1, 1, 33])
    out = halo(x, dtype=DataType.BFLOAT16, layout=Layout.ROW_MAJOR_LAYOUT)
    p = _perf(out, "Halo")
    assert p["inElems"] == 32 * 64 and p["inBytes"] == 4096
    assert p["outElems"] == 33 and p["outBytes"] == 66


@pytest.mark.unit
def test_halo_extension_sizes_output_on_ext_y():
    """3x3 conv, pad 1, NHW 65536, C 64: the halo buffer is [1,1,99072,64] (_HALO_EXT_Y). Input bfp8 TILE stored
    [1,1,65536,64] = 2048 x 2 tiles; output bf16 row-major on the extended buffer, 99072 x 64 x 2 B."""
    x = _tile_tensor([1, 64, 256, 256], dtype=DataType.BFLOAT8_B)
    x.hw_shape = [1, 1, 65536, 64]
    out = halo(x, kernel_size=[3, 3], padding=[1, 1], is_transpose=False,
               dtype=DataType.BFLOAT16, layout=Layout.ROW_MAJOR_LAYOUT)
    assert list(out.hw_shape) == [1, 1, 99072, 64]
    p = _perf(out, "Halo")
    assert p["inElems"] == 65536 * 64
    assert p["inBytes"] == 2048 * 2 * BFP8_TILE == 4456448
    assert p["outElems"] == 99072 * 64
    assert p["outBytes"] == 99072 * 64 * 2 == 12681216


# =========================================================================
# one list of storage-keeping optypes, used by every front-end path
# =========================================================================

def _registered_layout_sinfs(monkeypatch):
    import ttsim.ops.desc.ttsim_layout as tl
    table = {}
    monkeypatch.setattr(tl, "register_ops", lambda _dom, rows: table.update({r[0]: r[10] for r in rows}))
    tl.register_layout_ops()
    return table


@pytest.mark.unit
def test_storage_keeping_optypes_match_their_descriptors(monkeypatch):
    """STORAGE_KEEPING_OPTYPES is exactly the set of registered ops whose descriptor counts traffic with
    _passthrough_movement_perf, so a new storage-keeping descriptor cannot be added without it."""
    import inspect

    from ttsim.ops.desc.ttsim_layout import STORAGE_KEEPING_OPTYPES
    table = _registered_layout_sinfs(monkeypatch)
    uses_passthrough = {op for op, sinf in table.items() if "_passthrough_movement_perf(" in inspect.getsource(sinf)}
    assert uses_passthrough == set(STORAGE_KEEPING_OPTYPES)


@pytest.mark.unit
def test_every_storage_keeping_optype_has_a_builder_test():
    """Every storage-keeping optype is covered by the keep-padding builder tests (KEEPING_OPS) or the Typecast
    test, on each of its front-end paths."""
    from ttsim.ops.desc.ttsim_layout import STORAGE_KEEPING_OPTYPES
    covered = {o for o, _ in KEEPING_OPS} | {"Typecast"}
    assert covered == set(STORAGE_KEEPING_OPTYPES)
