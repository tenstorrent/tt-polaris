#!/usr/bin/env python
# SPDX-FileCopyrightText: (C) 2025 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""
Layout, shard, and transformer head op descriptors:
  Tilize, Untilize, TilizeWithValPadding, UntilizeWithUnpadding,
  InterleavedToSharded, ShardedToInterleaved, Reshard, Halo, Move,
  ConcatHeads, CreateQKVHeads.
Used by the TTNN front-end tracking-only operator APIs (*_op helpers) in ttnn_shim.
"""

from collections.abc import Sequence
from typing import Any

from loguru import logger

import numpy as np

from ttsim.ops.desc.helpers import multidirectional_broadcast_shape_inference
from ttsim.ops.desc.registry import register_ops
from ttsim.ops.tensor import SimTensor, require_shape_list

TILE_HEIGHT = 32
TILE_WIDTH = 32

# SimOp domain for layout ops (TTNN / device kernel names; not standard ONNX opset).
_TTNN_OP_DOMAIN = "com.tenstorrent.ttnn"

# ---------------------------------------------------------------------------
# Halo geometry: physical halo-extended Y dimension lookup table.
#
# Key: (NHW, C, kH, kW, pH, pW, is_transpose)
#   NHW         = N * H * W  (logical spatial volume from NCHW input shape)
#   C           = channel count
#   kH, kW      = kernel height/width
#   pH, pW      = padding height/width
#   is_transpose= True for conv_transpose2d (SlidingWindowConfig is_transpose flag)
#
# Value: halo_ext_y = max_out_nsticks_per_core × num_cores_nhw
#
# Source: VGG UNet WH profiler trace (2026-04-23); shape verified against
# SlidingWindowConfig ATTRIBUTES in HaloDeviceOperation profiler rows.
# MaxPool 2×2 (is_transpose=False, kH=kW=2, pH=pW=0) is intentionally absent:
# no border-pixel exchange is needed for non-overlapping strides, so the halo
# buffer equals the input (pass-through).
# ---------------------------------------------------------------------------
_HALO_EXT_Y: dict[tuple[int, int, int, int, int, int, bool], int] = {
    # --- Regular 3×3 conv, pad=1, stride=1 ---
    # Stage 1 (256×256, NHW=65536)
    (65536, 16,  3, 3, 1, 1, False): 99072,
    (65536, 64,  3, 3, 1, 1, False): 99072,
    (65536, 128, 3, 3, 1, 1, False): 99072,
    # Stage 2 (128×128, NHW=16384)
    (16384, 64,  3, 3, 1, 1, False): 33280,
    (16384, 128, 3, 3, 1, 1, False): 33280,
    (16384, 256, 3, 3, 1, 1, False): 33280,
    # Stage 3 (64×64, NHW=4096)
    (4096,  128, 3, 3, 1, 1, False): 12672,
    (4096,  256, 3, 3, 1, 1, False): 5280,
    (4096,  512, 3, 3, 1, 1, False): 5280,
    # Stage 4 (32×32, NHW=1024)
    (1024,  256,  3, 3, 1, 1, False): 1632,
    (1024,  512,  3, 3, 1, 1, False): 1632,
    (1024,  1024, 3, 3, 1, 1, False): 1632,
    # Bottleneck (16×16, NHW=256)
    (256,   512,  3, 3, 1, 1, False): 576,
    # --- ConvTranspose 2×2, pad=0, stride=2 (decoder upsampling) ---
    (256,   512, 2, 2, 0, 0, True): 1320,
    (1024,  512, 2, 2, 0, 0, True): 4680,
    (4096,  256, 2, 2, 0, 0, True): 24768,
    (16384, 128, 2, 2, 0, 0, True): 82240,
}


# Per-arch overrides to ``_HALO_EXT_Y``. The base table is empirical (WH n150 trace);
# some halo positions emit a different extended-y on other arches because
# ``determine_parallel_config`` picks a workload-specific ``num_cores_nhw``.
# Applied by the annotation pass in ttsim/back/device.py at execute_graph time, when
# the back Device's instance name is known -- see
# ``ttsim/back/device.py::Device._annotate_halo_y_pad_logical``.
_HALO_EXT_Y_OVERRIDES_BY_DEVICE: dict[
    str, dict[tuple[int, int, int, int, int, int, bool], int]
] = {
    # BH p100a (grid 12x10): d2.conv1 (4096 nhw, 512 channels, k=3 p=1 s=1) lands on
    # num_cores_nhw=10 (cores=80, 10x8 grid) per tt-metal's parallel-config picker
    # — different from the base table's WH assumption of num_cores_nhw=8 (cores=64).
    # HW-captured extended y = 5620 (verified against
    # __refrun_cache/vgg_unet/bh/p100a/merged_ops_dualref_260519.csv).
    "p100a": {
        (4096, 512, 3, 3, 1, 1, False): 5620,
        # d4 up convtranspose: WH n150 emits y=82240 (the base table value); BH p100a's
        # parallel-config for the underlying conv2d (post-zero-insert upsample + halo) picks
        # different num_cores → HW captures y=88408 (verified against
        # __refrun_cache/vgg_unet/bh/p100a/merged_ops_dualref_260519.csv convtranspose entry).
        (16384, 128, 2, 2, 0, 0, True): 88408,

        # --- ResNet-50 (batch 16), verified against
        # __refrun_cache/resnet50/bh/p100a/merged_ops_resnet50-02b76a9-blackhole-p100a-260816.csv
        # Each value is that capture's HaloDeviceOperation OUTPUT_0_Y_PAD[LOGICAL],
        # which the capture also shows is exactly the following Conv2dDeviceOperation's
        # INPUT_0_Y_PAD[LOGICAL].  The trailing comment records the halo row's own
        # SlidingWindowConfig num_cores_nhw and how many positions share the key;
        # extended_y == num_cores_nhw * max_out_nsticks_per_core in every row, so
        # these become derivable once sliding_window::get_num_elems_per_core is
        # ported.
        (211600,   16, 4, 4, 0, 0, False): 274204,  # conv1 (post-fold 4x4), 98 cores
        (200704,   64, 3, 3, 1, 1, False): 247450,  # maxpool halo,          98 cores
        ( 50176,   64, 3, 3, 1, 1, False):  76860,  # layer1 3x3 (x3),      105 cores
        ( 50176,  128, 3, 3, 1, 1, False):  82845,  # layer2.0 3x3,         105 cores
        ( 50176,  256, 1, 1, 0, 0, False):  56175,  # layer2.0 downsample,  105 cores
        ( 12544,  128, 3, 3, 1, 1, False):  25480,  # layer2 3x3 (x3),       98 cores
        ( 12544,  256, 3, 3, 1, 1, False):  27538,  # layer3.0 3x3,          98 cores
        ( 12544,  512, 1, 1, 0, 0, False):  12830,  # layer3.0 downsample,   10 cores
        (  3136,  256, 3, 3, 1, 1, False):  10192,  # layer3 3x3 (x5),       98 cores
        (  3136,  512, 3, 3, 1, 1, False):   5410,  # layer4.0 3x3,          10 cores
        (  3136, 1024, 1, 1, 0, 0, False):   3870,  # layer4.0 downsample,   10 cores
        # The two stage-4 keys are the only ones whose capture cell is
        # "800[784]" rather than "N[N]": the profiler column is PADDED[LOGICAL]
        # and 16*7*7 = 784 pads to 800.  The annotation pass keys on N*H*W from
        # the halo's logical input shape, i.e. 784, so these must be 784 — keying
        # them on 800 (as a first pass did) makes both lookups silently miss.
        (   784,  512, 3, 3, 1, 1, False):   1620,  # layer4 3x3 (x2),        9 cores
        (   784, 2048, 7, 7, 0, 0, False):    784,  # avgpool halo,           1 core
    },

    # WH n150 (grid 8x9), ResNet-50 batch 16.  Verified against
    # __refrun_cache/resnet50/wh/n150/merged_ops_resnet50-02b76a9-wormhole_b0-n150_L-260916.csv
    # — same derivation as the p100a block: each value is that capture's
    # HaloDeviceOperation OUTPUT_0_Y_PAD[LOGICAL], keyed on the halo's LOGICAL
    # input (nhw, channels) and window geometry.
    #
    # Nothing transfers from p100a: the grid is 8x9 rather than 12x10, so
    # num_cores_nhw differs at every position and so does every extended y.
    # Compare (50176, 64, 3, 3, 1, 1): 105 cores -> 76860 on p100a,
    # 56 cores -> 64960 here.
    "n150": {
        (211600,   16, 4, 4, 0, 0, False): 228160,  # conv1 (post-fold 4x4), 64 cores
        (200704,   64, 3, 3, 1, 1, False): 211520,  # maxpool halo,          64 cores
        ( 50176,   64, 3, 3, 1, 1, False):  64960,  # layer1 3x3 (x3),       56 cores
        ( 50176,  128, 3, 3, 1, 1, False):  61656,  # layer2.0 3x3,          56 cores
        ( 50176,  256, 1, 1, 0, 0, False):  46984,  # layer2.0 downsample,   56 cores
        ( 12544,  128, 3, 3, 1, 1, False):  20160,  # layer2 3x3 (x3),       56 cores
        ( 12544,  256, 3, 3, 1, 1, False):  15784,  # layer3.0 3x3,           8 cores
        ( 12544,  512, 1, 1, 0, 0, False):  13368,  # layer3.0 downsample,    8 cores
        (  3136,  256, 3, 3, 1, 1, False):   4592,  # layer3 3x3 (x5),        8 cores
        (  3136,  512, 3, 3, 1, 1, False):   5089,  # layer4.0 3x3,           7 cores
        (  3136, 1024, 1, 1, 0, 0, False):   3647,  # layer4.0 downsample,    7 cores
        (   784,  512, 3, 3, 1, 1, False):   1680,  # layer4 3x3 (x2),        7 cores
        (   784, 2048, 7, 7, 0, 0, False):    784,  # avgpool halo,           1 core
    },
}


# ---------------------------------------------------------------------------
# Capture-derived Move suppression
# ---------------------------------------------------------------------------
#
# WHY THIS IS NEEDED
#
# tt-metal calls ``ttnn::move`` after a halo whenever ``reallocate_halo_output``
# is set (``tt-metal/ttnn/cpp/ttnn/operations/conv/conv2d/conv2d.cpp:297-299``; it defaults True and ResNet-50's stem
# conv1
# leaves it unset, so the call happens).  But ``tt-metal/ttnn/cpp/ttnn/operations/data_movement/move/move.cpp:69-76``
# only DISPATCHES
# a MoveDeviceOperation when the reallocation lands at a different address::
#
#     if (move_within_same_mem_space and input_address == output_tensor.buffer()->address()) {
#         log_debug(..., "WARNING: No space to move the tensor. ...");
#         return output_tensor;              // no op dispatched
#     }
#
# That is an L1 free-list decision taken at runtime.  Polaris has no allocator,
# so it models the call site and emits a Move wherever tt-metal would *call*
# ``ttnn::move``; silicon emits one only where the address actually changes.
#
# On ResNet-50 p100a b16 that is one extra Move, at the stem conv1 — the capture
# goes straight from Halo (row 7) to Conv2d (row 8).  It is the most expensive
# single error left in that workload: ~0.047 ms, because no LUT entry exists to
# hit (hardware never runs the op) so it takes an analytical estimate.
#
# Re-gating the shim's Move on ``reallocate_halo_output`` instead of
# ``deallocate_activation`` does NOT fix it — measured independently on the
# p100a and n150 lines.  The stem's flag is True either way.  The suppression is
# an allocator fact, not a config fact, so a capture-derived list is the only
# mechanism that closes it.
#
# SCOPE AND LIMITS
#
# Keyed by SKU — the arch-spec device instance name, the same key
# ``_HALO_EXT_Y_OVERRIDES_BY_DEVICE`` above uses.  An earlier version keyed on
# ``device.architecture`` instead, because the consumer (``_with_halo`` in the
# front-end shim) could reach the arch but not the instance name, which only the
# backend has.  That was too coarse to be safe: config/tt_bh.yaml declares
# ``p150a`` and ``p150b`` next to ``p100a``, and an arch key handed all three the
# allocator outcome measured on exactly one of them.  Since the entries encode an
# L1 free-list result, and the p150 cards have a different DRAM size and memory
# bandwidth (tt_bh.yaml:9-11), that is precisely the assumption the table must not
# make.
#
# The front-end now gets the SKU from ``Device.capture_sku``, which the workload
# declares (``device.set_capture_sku('p100a')``).  A device that declares nothing
# misses the table entirely and emits the Move, which is the un-suppressed,
# tt-metal-call-site behaviour — wrong by one op against a capture that shows
# none, but wrong in the direction that does not silently import another card's
# measurements.
#
# Unlike the halo extended-Y table, this one has no derivation waiting behind
# it.  Those values are a deterministic function of the sliding-window config
# and retire once ``sliding_window::get_num_elems_per_core`` is ported.  These
# encode an allocator outcome observed in ONE capture: a different batch size,
# L1 budget or upstream op order can change the address and make the same
# position dispatch a Move.  Entries are therefore per-shape and deliberately
# narrow, and neither line has yet been checked against a silicon run — treat
# every entry as provisional.
#
# Key: (nhw, channels) of the halo output AS SEEN AT EMISSION TIME.
#
# That is the PRE-annotation value.  `_annotate_halo_y_pad_logical` runs in the
# backend, after the graph is built, and writes the halo-extended y onto the
# tensor as `y_pad_logical`; `_shape_wzyx` then prefers it when building the LUT
# key.  So the stem conv1's Move reads (274204, 16) in a key dump but the guard
# in `_with_halo` — which runs at emission — sees (211600, 16).  Key on the
# latter.  It is also the more stable identity: 211600 is the halo INPUT nhw and
# is exactly the key this same position uses in
# _HALO_EXT_Y_OVERRIDES_BY_DEVICE above.
_HALO_MOVE_SUPPRESSED_BY_SKU: dict[str, set[tuple[int, int]]] = {
    "p100a": {
        # ResNet-50 b16 stem conv1.  Capture rows 7 -> 8 are Halo -> Conv2d with
        # no Move between them; polaris emitted one whose LUT key reads
        # (1, 1, 274204, 16) post-annotation.
        (211600, 16),
    },
    "n150": {
        # Same position, same geometry (the fold and conv1 are arch-independent
        # at 115x115x16, batch 16 -> 211600).  The n150 capture records NO Move
        # anywhere in the network at all — 108 rows, move class absent — so the
        # stem's ttnn::move no-ops there too.  Evidence: the n150 compare-layers
        # report for merged_ops_resnet50-02b76a9-wormhole_b0-n150_L-260803.csv,
        # whose By-Layer-Type census is
        #   conv2d 20 | matmul 34 | halo 22 | transpose 4 | pool2d 2 | add 16
        #   reshard 5 | pad 2 | slice 1 | tilize 1 | untilizewithunpadding 1
        (211600, 16),
    },
}


def _round_up(value, multiple):
    return ((value + multiple - 1) // multiple) * multiple


def _pad_to_tile_shape(shape):
    """Return list with last two dims rounded up to tile boundaries."""
    if len(shape) < 2:
        return list(shape)
    s = list(shape)
    s[-2] = _round_up(s[-2], TILE_HEIGHT)
    s[-1] = _round_up(s[-1], TILE_WIDTH)
    return s


def _nelems(shape):
    if not shape:
        return 1
    n = 1
    for d in shape:
        n *= int(d)
    return n


# Optypes whose output keeps the input's storage. Their descriptors count traffic with
# _passthrough_movement_perf, and every front-end builder for them gives the output the input's padded
# shape (Tensor.keep_padded_shape_of): the ttnn_shim Copy / I2S / S2I / Reshard builders, ttnn.typecast,
# and single_output_immediate_op in ttsim/front/ttnn/op.py, which reads this set.
STORAGE_KEEPING_OPTYPES: frozenset[str] = frozenset(
    {'Copy', 'InterleavedToSharded', 'ShardedToInterleaved', 'Reshard', 'Move', 'Typecast'})


def _tensor_storage_shape(T: SimTensor) -> list[int]:
    """Stored shape of one tensor: hw_shape > consistent padded_shape() > logical, then last two dims
    rounded to whole tiles when the tensor is TILE layout (so a directly-assigned logical shape, e.g. an
    op output, is still counted as the tiles the hardware allocates). A TILE tensor of rank < 2 is a single
    row of tiles: [N] is stored as [1, N] before rounding, the same view the byte count takes."""
    shape = T._storage_shape_list()
    if getattr(getattr(T, 'layout', None), 'name', '') == 'TILE_LAYOUT':
        if len(shape) < 2:
            logger.debug("SimTensor({}): rank-{} TILE tensor {} counted as one row of tiles {}", T.name,
                         len(shape), shape, _pad_to_tile_shape([1] * (2 - len(shape)) + shape))
            shape = [1] * (2 - len(shape)) + shape
        shape = _pad_to_tile_shape(shape)
    return shape


def _movement_bytes(T: SimTensor, storage_shape: Sequence[int], elem_size: int) -> int:
    """Bytes for tensor ``T`` stored as ``storage_shape``: dtype- and tile-aware when the tensor has a TT dtype,
    otherwise ``elements * element_size`` (elements counted on the padded storage shape)."""
    nb = T.storage_nbytes(storage_shape)
    return nb if nb is not None else _nelems(storage_shape) * elem_size


def _passthrough_movement_perf(X: SimTensor, Y: SimTensor, op: Any) -> dict[str, Any]:
    """perf_stats for a 1->1 op that keeps the input's storage (Copy, InterleavedToSharded,
    ShardedToInterleaved, Reshard, Move, Typecast). Both sides are counted on the input's stored shape,
    each with its own dtype; an output in a different layout is counted on its own stored shape.
    Output logical shape is unchanged."""
    elem_size = op.attrs.get('element_size', 2)
    in_storage = _tensor_storage_shape(X)
    same_layout = getattr(X, 'layout', None) == getattr(Y, 'layout', None)
    out_storage = in_storage if same_layout else _tensor_storage_shape(Y)
    out_elems = _nelems(out_storage)
    return {
        'inElems': _nelems(in_storage),
        'outElems': out_elems,
        'inBytes': _movement_bytes(X, in_storage, elem_size),
        'outBytes': _movement_bytes(Y, out_storage, elem_size),
        'instrs': {'mov': out_elems},
    }


def _tensor_traffic(tensors: Sequence[SimTensor], elem_size: int) -> tuple[int, int]:
    """(elements, bytes) over ``tensors`` counted on their padded storage (tile-aware for TILE tensors;
    dtype-aware bytes when the tensor has a TT dtype, else elements * element_size)."""
    elems = 0
    nbytes = 0
    for T in tensors:
        if not T.shape:
            continue
        storage = _tensor_storage_shape(T)
        elems += _nelems(storage)
        nbytes += _movement_bytes(T, storage, elem_size)
    return elems, nbytes


def _storage_perf(iTList: Sequence[SimTensor], oTList: Sequence[SimTensor], op: Any) -> dict[str, Any]:
    """perf_stats for an op that reads ``iTList`` and writes ``oTList``, counted on padded storage.
    The movement-instruction count is the elements written."""
    elem_size = op.attrs.get('element_size', 2)
    in_elems, in_bytes = _tensor_traffic(iTList, elem_size)
    out_elems, out_bytes = _tensor_traffic(oTList, elem_size)
    return {
        'inElems': in_elems,
        'outElems': out_elems,
        'inBytes': in_bytes,
        'outBytes': out_bytes,
        'instrs': {'mov': out_elems},
    }


def tilize_sinf(iTList, oTList, op, **kwargs):
    """Shape inference for Tilize: 1 input (ROW_MAJOR), output same logical shape, padded to tile."""
    assert len(iTList) == 1 and len(oTList) == 1
    X = iTList[0]
    in_shape = require_shape_list(
        X.shape,
        "Tilize shape inference: input tensor shape must be known for element/byte accounting",
    )

    # Output logical shape is unchanged: tilize only reorders data within tile boundaries.
    out_logical = in_shape
    # Padded shape rounds the last two dims up to TILE_HEIGHT/TILE_WIDTH so the data
    # fits in whole tiles -- computed on the HARDWARE view when the tensor carries
    # one, because that is the buffer silicon tilizes.  ResNet-50's post-maxpool
    # activation is logical [16, 64, 56, 56], which pads to [16, 64, 64, 64] =
    # 4,194,304 elements on the NCHW view, against [1, 1, 50176, 64] = 3,211,264 on
    # its hw_shape -- already tile-aligned, and what the p100a capture's rows 12/19
    # record.  Padding the NCHW view inflated outBytes and the movement instruction
    # count by 30.6%, and also contradicted ``requires_padding_change``
    # (ttsim/front/ttnn/ttnn_shim.py:675-678), which selects plain Tilize off
    # hw_shape.  inElems is unaffected: the two views hold the same element count.
    _hw = getattr(X, 'hw_shape', None)
    _pad_src = [int(d) for d in _hw] if _hw is not None else in_shape
    out_padded = _pad_to_tile_shape(_pad_src) if len(_pad_src) >= 2 else _pad_src

    oTList[0].shape = out_logical
    oTList[0].dtype = X.dtype

    # perf_stats: element counts and bytes for input (row-major) and output (tiled); instrs model data movement.
    elem_size = op.attrs.get('element_size', 2)
    in_elems = _nelems(in_shape)
    out_elems = _nelems(out_padded)
    in_bytes = _movement_bytes(X, in_shape, elem_size)
    out_bytes = _movement_bytes(oTList[0], out_padded, elem_size)

    op.perf_stats = {
        'inElems': in_elems,
        'outElems': out_elems,
        'inBytes': in_bytes,
        'outBytes': out_bytes,
        'instrs': {'mov': out_elems},
    }
    return


def untilize_sinf(iTList, oTList, op, **kwargs):
    """Shape inference for Untilize: 1 input (TILE), output same logical shape (ROW_MAJOR)."""
    assert len(iTList) == 1 and len(oTList) == 1
    X = iTList[0]
    in_shape = require_shape_list(
        X.shape,
        "Untilize shape inference: input tensor shape must be known for element/byte accounting",
    )

    # Untilize preserves logical shape; output is row-major with same dimensions (no padding change in logical view).
    out_shape = in_shape

    oTList[0].shape = out_shape
    oTList[0].dtype = X.dtype

    # perf_stats: input on its stored TILE shape, output on its logical row-major shape, each with its own
    # dtype (the inverse of Tilize); mov = elements written out.
    elem_size = op.attrs.get('element_size', 2)
    in_storage = _tensor_storage_shape(X)
    out_elems = _nelems(out_shape)
    op.perf_stats = {
        'inElems': _nelems(in_storage),
        'outElems': out_elems,
        'inBytes': _movement_bytes(X, in_storage, elem_size),
        'outBytes': _movement_bytes(oTList[0], out_shape, elem_size),
        'instrs': {'mov': out_elems},
    }
    return


def typecast_sinf(iTList, oTList, op, **kwargs):
    """Shape inference for Typecast: elementwise dtype cast — output logical shape = input,
    layout preserved (unlike Untilize). Output dtype is set on the tensor at emit time; don't
    overwrite it here. Perf: one elementwise pass over the input's storage, each side with its own
    dtype (mov = elements)."""
    assert len(iTList) == 1 and len(oTList) == 1
    X = iTList[0]
    in_shape = require_shape_list(
        X.shape,
        "Typecast shape inference: input tensor shape must be known for element/byte accounting",
    )
    oTList[0].shape = in_shape
    op.perf_stats = _passthrough_movement_perf(X, oTList[0], op)
    return


def tilize_with_val_padding_sinf(iTList, oTList, op, **kwargs):
    """Shape inference for TilizeWithValPadding: 1 input, output padded from attrs."""
    assert len(iTList) == 1 and len(oTList) == 1
    X = iTList[0]
    in_shape = require_shape_list(
        X.shape,
        "TilizeWithValPadding shape inference: input tensor shape must be known for element/byte accounting",
    )

    # Output padded shape comes from op attrs (caller may request larger tile-aligned shape); fallback = tile-round input.
    output_padded_shape = op.attrs.get('output_padded_shape', _pad_to_tile_shape(in_shape))
    out_padded = list(output_padded_shape)
    # Logical shape defaults to input; tile reshape may set output_logical_shape (row-major view before tilize).
    out_logical = list(op.attrs.get('output_logical_shape', in_shape))

    oTList[0].shape = out_logical
    oTList[0].dtype = X.dtype

    # perf_stats: in_elems from input shape, out_elems from padded shape (includes padding); mov = elements written out.
    elem_size = op.attrs.get('element_size', 2)
    in_elems = _nelems(in_shape)
    out_elems = _nelems(out_padded)
    op.perf_stats = {
        'inElems': in_elems,
        'outElems': out_elems,
        'inBytes': _movement_bytes(X, in_shape, elem_size),
        'outBytes': _movement_bytes(oTList[0], out_padded, elem_size),
        'instrs': {'mov': out_elems},
    }
    return


def untilize_with_unpadding_sinf(iTList, oTList, op, **kwargs):
    """Shape inference for UntilizeWithUnpadding: 1 input, output shape from attrs."""
    assert len(iTList) == 1 and len(oTList) == 1
    X = iTList[0]
    in_shape = require_shape_list(
        X.shape,
        "UntilizeWithUnpadding shape inference: input tensor shape must be known for element/byte accounting",
    )

    # Output logical shape is given in attrs (unpadded/cropped size); input may be tile-padded, output is smaller.
    output_shape = op.attrs.get('output_shape', in_shape)
    out_shape = list(output_shape)

    oTList[0].shape = out_shape
    oTList[0].dtype = X.dtype

    # perf_stats: input on its stored TILE shape, output on the requested (cropped) row-major shape, each
    # with its own dtype; mov = elements written out.
    elem_size = op.attrs.get('element_size', 2)
    in_storage = _tensor_storage_shape(X)
    out_elems = _nelems(out_shape)
    op.perf_stats = {
        'inElems': _nelems(in_storage),
        'outElems': out_elems,
        'inBytes': _movement_bytes(X, in_storage, elem_size),
        'outBytes': _movement_bytes(oTList[0], out_shape, elem_size),
        'instrs': {'mov': out_elems},
    }
    return


def _propagate_hw_shape(X: SimTensor, Y: SimTensor) -> None:
    """Copy ``hw_shape`` from ``X`` to ``Y`` together with the halo marker (``_hw_shape_halo``).

    A halo output's ``hw_shape`` may hold fewer elements than its logical shape (strided halo); the marker
    tells byte accounting that this is real, not stale, wherever the shape is passed on."""
    Y.hw_shape = getattr(X, 'hw_shape', None)
    Y._hw_shape_halo = bool(getattr(X, '_hw_shape_halo', False))


def interleaved_to_sharded_sinf(iTList, oTList, op, **kwargs):
    """Shape inference for InterleavedToSharded: 1->1, same logical shape (memory layout change only)."""
    assert len(iTList) == 1 and len(oTList) == 1
    X = iTList[0]
    in_shape = require_shape_list(
        X.shape,
        "InterleavedToSharded shape inference: input tensor shape must be known",
    )
    oTList[0].shape = list(in_shape)
    oTList[0].dtype = X.dtype
    _propagate_hw_shape(X, oTList[0])  # propagate NHWC-flattened hw shape (and its halo marker)

    op.perf_stats = _passthrough_movement_perf(X, oTList[0], op)
    return


def sharded_to_interleaved_sinf(iTList, oTList, op, **kwargs):
    """Shape inference for ShardedToInterleaved: 1->1, same logical shape (memory layout change only)."""
    assert len(iTList) == 1 and len(oTList) == 1
    X = iTList[0]
    in_shape = require_shape_list(
        X.shape,
        "ShardedToInterleaved shape inference: input tensor shape must be known",
    )
    oTList[0].shape = list(in_shape)
    oTList[0].dtype = X.dtype
    _propagate_hw_shape(X, oTList[0])  # propagate NHWC-flattened hw shape (and its halo marker)

    op.perf_stats = _passthrough_movement_perf(X, oTList[0], op)
    return


def reshard_sinf(iTList, oTList, op, **kwargs):
    """Shape inference for Reshard: 1->1, same logical shape (shard-to-shard re-layout)."""
    assert len(iTList) == 1 and len(oTList) == 1
    X = iTList[0]
    in_shape = require_shape_list(
        X.shape,
        "Reshard shape inference: input tensor shape must be known",
    )
    oTList[0].shape = list(in_shape)
    oTList[0].dtype = X.dtype
    _propagate_hw_shape(X, oTList[0])  # propagate NHWC-flattened hw shape (and its halo marker)

    op.perf_stats = _passthrough_movement_perf(X, oTList[0], op)
    return


def nlp_concat_heads_sinf(iTList, oTList, op, **kwargs):
    """Shape inference for ConcatHeads: [B, num_heads, S, head_dim] -> [B, S, num_heads*head_dim]."""
    assert len(iTList) == 1 and len(oTList) == 1
    X = iTList[0]
    in_shape = require_shape_list(
        X.shape,
        "ConcatHeads shape inference: input tensor shape must be known",
    )
    assert len(in_shape) == 4, f"ConcatHeads expects rank-4 input, got rank {len(in_shape)}"
    B, num_heads, S, head_dim = in_shape
    out_shape = [B, S, num_heads * head_dim]

    oTList[0].shape = out_shape
    oTList[0].dtype = X.dtype

    op.perf_stats = _storage_perf(iTList, oTList, op)
    return


def nlp_create_qkv_heads_sinf(iTList, oTList, op, **kwargs):
    """Shape inference for CreateQKVHeads: 1-2 inputs -> 3 outputs (Q, K, V).

    Input: [B, S, (num_heads + 2*num_kv_heads) * head_dim] (fused QKV)
    Optional second input: [B, S, 2*num_kv_heads * head_dim] (separate KV)
    Outputs: Q=[B, num_heads, S, head_dim],
             K=[B, num_kv_heads, head_dim, S] if transpose_k_heads else [B, num_kv_heads, S, head_dim],
             V=[B, num_kv_heads, S, head_dim]
    """
    assert 1 <= len(iTList) <= 2 and len(oTList) == 3
    X = iTList[0]
    in_shape = require_shape_list(
        X.shape,
        "CreateQKVHeads shape inference: input tensor shape must be known",
    )

    num_heads = op.attrs.get('num_heads', 1)
    num_kv_heads = op.attrs.get('num_kv_heads', num_heads)
    head_dim = op.attrs.get('head_dim', None)
    # HW returns K pre-transposed when this attr is set; propagate to shape.
    transpose_k = op.attrs.get('transpose_k_heads', False)

    if len(iTList) == 2:
        B = in_shape[0] if len(in_shape) >= 3 else 1
        S = in_shape[-2] if len(in_shape) >= 2 else in_shape[0]
        if head_dim is None:
            head_dim = in_shape[-1] // num_heads
    else:
        B = in_shape[0] if len(in_shape) >= 3 else 1
        S = in_shape[-2] if len(in_shape) >= 2 else in_shape[0]
        if head_dim is None:
            head_dim = in_shape[-1] // (num_heads + 2 * num_kv_heads)

    q_shape = [B, num_heads, S, head_dim]
    k_shape = [B, num_kv_heads, head_dim, S] if transpose_k else [B, num_kv_heads, S, head_dim]
    v_shape = [B, num_kv_heads, S, head_dim]

    oTList[0].shape = q_shape
    oTList[0].dtype = X.dtype
    oTList[1].shape = k_shape
    oTList[1].dtype = X.dtype
    oTList[2].shape = v_shape
    oTList[2].dtype = X.dtype

    op.perf_stats = _storage_perf(iTList, oTList, op)
    return


def _halo_ext_y(in_shape: list[int], attrs: dict, sku: 'str | None' = None) -> 'int | None':
    """Look up the halo-extended Y dimension from _HALO_EXT_Y.

    ``in_shape`` is the NCHW logical shape [N, C, H, W] of the Halo input.
    ``attrs`` contains 'kernel_size', 'padding', and 'is_transpose' set by
    ``_with_halo`` in ``ttsim/front/ttnn/op.py``.

    Returns the extended Y (= max_out_nsticks_per_core × num_cores_nhw) or
    None when the combination is in neither table (e.g. MaxPool 2×2).

    Lookup order is ``_HALO_EXT_Y`` first, then this device's block of
    ``_HALO_EXT_Y_OVERRIDES_BY_DEVICE``.  Base-first is deliberate and is NOT
    the precedence the name "overrides" implies: that table was added for the
    back-end LUT-key pass, where it genuinely overrides, and two of its p100a
    rows disagree with the base table.  Reading it first here would silently
    move those two vgg_unet positions.  Consulting it second is purely
    additive -- it can only turn a None into a value.

    Why it is consulted at all: the base table carries no ResNet-50 row (13 of
    p100a's 15 and all 13 of n150's live only in the per-device block), so
    without this fallback every ResNet-50 halo took the passthrough branch in
    ``halo_sinf`` and was costed at its logical size.  That understates the
    analytical projection by ~6% on the LUT_OFF path while leaving LUT_ON
    correlation untouched, because ``y_pad_logical`` from the back-end pass
    overwrites Y in the key either way -- i.e. the error is invisible exactly
    where this port is measured.

    This is a narrowing of the gap, not a fix for it.  A SKU outside the
    per-device table still gets None here AND no back-end annotation, so its
    halos miss; closing that needs the derivation from
    ``sliding_window::get_num_elems_per_core`` that retires both tables.
    """
    if len(in_shape) < 4:
        return None
    N, C, H, W = in_shape[0], in_shape[1], in_shape[2], in_shape[3]
    nhw = N * H * W

    ks = attrs.get('kernel_size')
    pad = attrs.get('padding')
    is_tp = bool(attrs.get('is_transpose', False))
    if ks is None or pad is None:
        return None

    kH = int(ks[0]) if hasattr(ks, '__getitem__') else int(ks)
    kW = int(ks[1]) if hasattr(ks, '__getitem__') else int(ks)
    pH = int(pad[0]) if hasattr(pad, '__getitem__') else int(pad)
    pW = int(pad[1]) if hasattr(pad, '__getitem__') else int(pad)

    key = (nhw, C, kH, kW, pH, pW, is_tp)
    ext_y = _HALO_EXT_Y.get(key)
    if ext_y is not None:
        return ext_y
    if sku is None:
        return None
    return _HALO_EXT_Y_OVERRIDES_BY_DEVICE.get(sku, {}).get(key)


def halo_sinf(iTList, oTList, op, **kwargs):
    """Shape inference for Halo: logical shape passthrough with halo-extended hw_shape.

    The logical tensor shape is unchanged (halo extraction is transparent to
    the compute graph).  The hardware physical buffer grows by shard-border
    overlap rows; ``hw_shape`` is set to [1, 1, halo_ext_y, C] so that
    downstream Conv/Move LUT keys match the hardware profiler's recorded shapes.

    When ``op.attrs`` carries 'kernel_size', 'padding', and 'is_transpose'
    (set by ``_with_halo`` in ``op.py``), the extended Y is looked up in
    ``_HALO_EXT_Y``.  If the combination is absent (e.g. MaxPool 2×2 pass-through),
    the pre-halo hw_shape is propagated unchanged.
    """
    assert len(iTList) == 1 and len(oTList) == 1
    X = iTList[0]
    in_shape = require_shape_list(
        X.shape,
        "Halo shape inference: input tensor shape must be known",
    )
    oTList[0].shape = list(in_shape)
    oTList[0].dtype = X.dtype

    attrs = getattr(op, 'attrs', None) or {}
    elem_size = op.attrs.get('element_size', 2)

    # Resolved the same way bidir_bcast reaches a device (ttsim/ops/desc/helpers.py:488):
    # only the ttnn shim attaches one (ttsim/front/ttnn/tensor.py:207), so an ONNX or
    # functional graph yields None and keeps the base-table-only behaviour.
    #
    # capture_sku, not the back-end device name: the back-end pass keys on
    # ``Device.name`` from the arch spec (ttsim/back/device.py:728) and the two
    # strings coincide only by naming convention.  capture_sku is the one that
    # states which card a table row was measured on.
    _sku = getattr(getattr(X, 'device', None), 'capture_sku', None)
    ext_y = _halo_ext_y(in_shape, attrs, _sku)
    if ext_y is not None:
        # Halo extracts beyond the logical NCHW input — the output buffer
        # carries the halo-extended physical layout [1, 1, ext_y, C].
        # outElems must reflect this physical buffer so memory-traffic / util
        # estimates from analytical fallback are consistent with hw_shape.
        C = in_shape[1]  # NCHW channel dim
        oTList[0].hw_shape = [1, 1, ext_y, C]
        # A strided halo keeps only the sticks the conv reads, so ext_y can be BELOW the logical N*H*W
        # (WH resnet50 layer2.0 downsample: 46984 < 50176, as the capture records). Mark it so byte
        # accounting does not treat the smaller hw_shape as stale (SimTensor._storage_shape_list).
        oTList[0]._hw_shape_halo = True
        out_storage = [1, 1, ext_y, C]
    else:
        _propagate_hw_shape(X, oTList[0])
        # No halo extension: the output is still a new buffer that Halo writes in its own layout (row-major
        # on hardware), not the input's storage, so it is counted on its own shape and does not inherit the
        # input's explicit padding (Halo is not in STORAGE_KEEPING_OPTYPES).
        out_storage = _tensor_storage_shape(oTList[0])

    # Traffic is counted on the padded storage the hardware moves, not the logical elements.
    in_storage = _tensor_storage_shape(X)
    in_elems = _nelems(in_storage)
    out_elems = _nelems(out_storage)
    op.perf_stats = {
        'inElems': in_elems,
        'outElems': out_elems,
        'inBytes': _movement_bytes(X, in_storage, elem_size),
        'outBytes': _movement_bytes(oTList[0], out_storage, elem_size),
        'instrs': {'mov': out_elems},
    }
    return


def copy_sinf(iTList, oTList, op, **kwargs):
    """Shape inference for Copy: logical shape passthrough.

    tt-metal's CopyDeviceOperation copies a tensor to another memory config (to_memory_config
    falls back to it for an interleaved-to-interleaved change). Shape and dtype are unchanged;
    cost is one read and one write of the tensor.
    """
    assert len(iTList) == 1 and len(oTList) == 1
    X = iTList[0]
    in_shape = require_shape_list(
        X.shape,
        'Copy shape inference: input tensor shape must be known',
    )
    oTList[0].shape = list(in_shape)
    oTList[0].dtype = X.dtype
    _propagate_hw_shape(X, oTList[0])  # propagate NHWC-flattened hw shape (and its halo marker)

    op.perf_stats = _passthrough_movement_perf(X, oTList[0], op)
    return


def move_sinf(iTList, oTList, op, **kwargs):
    """Shape inference for Move: logical shape passthrough.

    MoveDeviceOperation copies the activation buffer to a new memory region
    (triggered by deallocate_activation=True in conv args).  The logical
    tensor shape and dtype are unchanged; cost is two memory transfers.
    """
    assert len(iTList) == 1 and len(oTList) == 1
    X = iTList[0]
    in_shape = require_shape_list(
        X.shape,
        'Move shape inference: input tensor shape must be known',
    )
    oTList[0].shape = list(in_shape)
    oTList[0].dtype = X.dtype
    _propagate_hw_shape(X, oTList[0])  # propagate NHWC-flattened hw shape (and its halo marker)

    op.perf_stats = _passthrough_movement_perf(X, oTList[0], op)
    return


# ---------------------------------------------------------------------------
# KV-cache ops: size by the cache region they touch, not the whole cache.
# Cache layout: [num_blocks, kv_heads, block_size, head_dim] (paged) or [users, kv_heads, max_seq_len, head_dim];
# both keep kv_heads on dim 1 and the positions of one block (or one user) on dim -2.
# The users follow tt-metal's batch B: update_idxs (one entry per user) / page_table rows for the update, page_table
# rows (paged) or the cache batch (non-paged) for decode SDPA. The builders record the index inputs by role in the
# op attrs. TT-Polaris's decode K/V and Q activations carry no batch (dim -3 is 1), so they are only the last
# fallback.
# Decode SDPA reads K/V for positions 0..cur_pos, rounded up to tt-metal's k chunk (sdpa_decode.cpp and
# rt_args_common.hpp get_workload_for_core), or the sliding window. The workload declares the position on the device
# as ``kv_cache_pos`` (llama3 decode: max_seq_len - 1, see workloads/ttnn/llama3_dualmode); without it the position
# is unknown and decode SDPA keeps whole-cache accounting.
# Bytes are counted on padded storage in each tensor's own dtype (_movement_bytes / _tensor_traffic).
# ---------------------------------------------------------------------------

def _kv_cache_pos(t: SimTensor) -> int | None:
    """Decode position declared on the tensor's device (``kv_cache_pos``), or None when not declared."""
    pos = getattr(getattr(t, 'device', None), 'kv_cache_pos', None)
    if pos is None:
        return None
    if isinstance(pos, bool) or int(pos) != pos or pos < 0:
        raise ValueError(f"kv_cache_pos must be a non-negative integer, got {pos!r}")
    return int(pos)


def _kv_index_inputs(op: Any, extras: Sequence[SimTensor], roles: Sequence[str]) -> dict[str, SimTensor]:
    """Map the optional index inputs after the data tensors to their roles. ``roles`` lists the candidates in
    builder order; ``op.attrs['has_<role>']`` says which the builder recorded (None inputs are dropped)."""
    present = [r for r in roles if op.attrs.get(f'has_{r}')]
    if len(present) != len(extras):
        raise ValueError(f"{op.optype}: {len(extras)} index input(s) but attrs record {present}")
    return dict(zip(present, extras))


def _kv_dim(t: SimTensor, dim: int, what: str) -> int:
    return int(require_shape_list(t.shape, f"KV-cache op: {what} shape must be known")[dim])


_SDPA_DECODE_DEFAULT_PAGED_K_CHUNK = 32   # sdpa_decode.cpp kDefaultDecodeChunkSize: paged call with no program config
_SDPA_DECODE_MAX_K_CHUNK = 512            # sdpa_decode.cpp get_chunk_size cap (non-paged default)


def _sdpa_decode_k_chunk(op: Any, pos: int, paged: bool, seq_len: int) -> int:
    """K chunk (positions) tt-metal's decode SDPA reader scans in (sdpa_decode.cpp). A program config's
    k_chunk_size > 0 is used as given. Otherwise a non-paged call takes the largest power-of-2 divisor of the cache
    length, at most 512 (get_chunk_size); a paged call with no program config gets the default config's 32; and a
    paged call with k_chunk_size 0 is sized in the kernels: the next power of 2 of the tiles up to pos, at most the
    DST size (4 tiles with fp32 accumulation, else 8; rt_args_common.hpp get_dynamic_Sk_chunk_t)."""
    k_chunk = op.attrs.get('k_chunk_size')
    if k_chunk:
        return int(k_chunk)
    if not paged:
        i = 1
        while i < seq_len and seq_len % (1 << (i + 1)) == 0:
            i += 1
        return min(_SDPA_DECODE_MAX_K_CHUNK, 1 << i)
    if k_chunk is None:
        return _SDPA_DECODE_DEFAULT_PAGED_K_CHUNK
    dst_tiles = 4 if op.attrs.get('fp32_dest_acc_en') else 8
    seq_tiles = pos // TILE_HEIGHT + 1
    return min(1 << (seq_tiles - 1).bit_length(), dst_tiles) * TILE_HEIGHT


def _sdpa_decode_positions(op: Any, pos: int, paged: bool, seq_len: int, capacity: int) -> int:
    """Positions of K/V each user's decode SDPA reads: 0..pos rounded up to the k chunk, or the chunk-aligned
    sliding window ending at pos (get_workload_for_core), at most ``capacity``."""
    chunk = _sdpa_decode_k_chunk(op, pos, paged, seq_len)
    window_end = pos + 1
    window = op.attrs.get('sliding_window_size')
    start = (max(0, window_end - window) // chunk) * chunk if window else 0
    return min(_round_up(window_end, chunk) - start, _round_up(capacity, TILE_HEIGHT))


def _kv_region_traffic(cache: SimTensor, region_shape: Sequence[int], elem_size: int) -> tuple[int, int]:
    """(elements, bytes) of the tiles of ``cache`` covering ``region_shape``, counted in the cache's own dtype and
    capped at the whole cache's storage."""
    region = _pad_to_tile_shape([int(d) for d in region_shape])
    whole = _tensor_storage_shape(cache)
    if _nelems(region) >= _nelems(whole):
        region = whole
    return _nelems(region), _movement_bytes(cache, region, elem_size)


def _kv_update_perf(iTList: Sequence[SimTensor], op: Any) -> dict[str, Any]:
    """PagedFusedUpdateCache: read-modify-write the cache tiles holding the new token, per user, head, cache.

    CONTRACT: inElems / outElems / inBytes / outBytes are the touched region (the traffic); the activation counts
    (inActCount / outActCount, set by update_tensor_counts) stay on the logical tensors (the footprint)."""
    elem_size = op.attrs.get('element_size', 2)
    k_cache, k_in, v_cache, v_in = iTList[:4]
    kc_shape = require_shape_list(k_cache.shape, "PagedFusedUpdateCache: k_cache shape must be known")
    vc_shape = require_shape_list(v_cache.shape, "PagedFusedUpdateCache: v_cache shape must be known")
    k_shape = require_shape_list(k_in.shape, "PagedFusedUpdateCache: k shape must be known")
    index = _kv_index_inputs(op, iTList[4:], ('update_idxs', 'page_table'))
    # tt-metal: B = input dim 1 = update_idxs entries = page_table rows (paged_fused_update_cache_device_operation.cpp)
    if 'update_idxs' in index:
        users = _nelems(require_shape_list(index['update_idxs'].shape, "update_idxs shape must be known"))
    elif 'page_table' in index:
        users = _kv_dim(index['page_table'], 0, 'page_table')
    else:
        users = int(k_shape[-3])
    k_elems, k_bytes = _kv_region_traffic(k_cache, [users, kc_shape[1], 1, kc_shape[-1]], elem_size)
    v_elems, v_bytes = _kv_region_traffic(v_cache, [users, vc_shape[1], 1, vc_shape[-1]], elem_size)
    side_elems, side_bytes = _tensor_traffic([k_in, v_in, *iTList[4:]], elem_size)
    return {
        'inElems': k_elems + v_elems + side_elems,
        'outElems': k_elems + v_elems,
        'inBytes': k_bytes + v_bytes + side_bytes,
        'outBytes': k_bytes + v_bytes,
        'instrs': {'mov': k_elems + v_elems},
    }


def _kv_fill_perf(iTList: Sequence[SimTensor], op: Any) -> dict[str, Any]:
    """PagedFillCache: write the input's tiles into the cache (prefix length comes from the input); the cache is
    not read.

    CONTRACT: inElems / outElems / inBytes / outBytes are the touched region (the traffic); the activation counts
    (inActCount / outActCount, set by update_tensor_counts) stay on the logical tensors (the footprint)."""
    elem_size = op.attrs.get('element_size', 2)
    cache, inp = iTList[0], iTList[1]
    inp_shape = require_shape_list(inp.shape, "PagedFillCache: input shape must be known")
    out_elems, out_bytes = _kv_region_traffic(cache, inp_shape, elem_size)
    in_elems, in_bytes = _tensor_traffic(iTList[1:], elem_size)
    return {
        'inElems': in_elems,
        'outElems': out_elems,
        'inBytes': in_bytes,
        'outBytes': out_bytes,
        'instrs': {'mov': out_elems},
    }


def _kv_sdpa_decode_perf(iTList: Sequence[SimTensor], oTList: Sequence[SimTensor], op: Any,
                         pos: int) -> dict[str, Any]:
    """SDPA decode: read K and V for the positions each user scans (_sdpa_decode_positions, at most its cache
    capacity), each with its own head dim; QK^T + PV MACs and softmax exp.

    CONTRACT: inElems / outElems / inBytes / outBytes are the touched region (the traffic); the activation counts
    (inActCount / outActCount, set by update_tensor_counts) stay on the logical tensors (the footprint)."""
    elem_size = op.attrs.get('element_size', 2)
    q, k_cache, v_cache = iTList[0], iTList[1], iTList[2]
    index = _kv_index_inputs(op, iTList[3:], ('cur_pos', 'page_table'))
    q_shape = require_shape_list(q.shape, "ScaledDotProductAttention: q shape must be known")
    kc_shape = require_shape_list(k_cache.shape, "ScaledDotProductAttention: k_cache shape must be known")
    vc_shape = require_shape_list(v_cache.shape, "ScaledDotProductAttention: v_cache shape must be known")
    # tt-metal rejects K and V caches with different block sizes (sdpa_decode_device_operation.cpp); the per-user
    # capacity below uses K's.
    if int(kc_shape[-2]) != int(vc_shape[-2]):
        raise ValueError(f"ScaledDotProductAttention: K and V must have the same block size, "
                         f"got {kc_shape[-2]} and {vc_shape[-2]}")
    paged = 'page_table' in index
    # tt-metal (sdpa_decode_device_operation.cpp): B = page_table rows when paged, else Q dim 1, which the cache batch
    # and the cur_pos entries must equal. TT-Polaris's Q carries no batch, so a non-paged call takes the cache's.
    if paged:
        users = _kv_dim(index['page_table'], 0, 'page_table')
    elif 'cur_pos' in index:
        users = _kv_dim(index['cur_pos'], -1, 'cur_pos')
    else:
        users = int(kc_shape[0])
    # K and V may have different head dims (tt-metal sdpa_decode: DH and vDH, e.g. MLA).
    q_heads, head_dim, v_head_dim = int(q_shape[-2]), int(kc_shape[-1]), int(vc_shape[-1])
    blocks_per_user = _kv_dim(index['page_table'], -1, 'page_table') if paged else 1
    capacity = blocks_per_user * int(kc_shape[-2])
    positions = _sdpa_decode_positions(op, pos, paged, int(kc_shape[-2]), capacity)
    k_elems, k_bytes = _kv_region_traffic(k_cache, [users, kc_shape[1], positions, head_dim], elem_size)
    v_elems, v_bytes = _kv_region_traffic(v_cache, [users, vc_shape[1], positions, v_head_dim], elem_size)
    side_elems, side_bytes = _tensor_traffic([q, *iTList[3:]], elem_size)
    out_elems, out_bytes = _tensor_traffic(oTList, elem_size)
    return {
        'inElems': k_elems + v_elems + side_elems,
        'outElems': out_elems,
        'inBytes': k_bytes + v_bytes + side_bytes,
        'outBytes': out_bytes,
        'instrs': {'mac': users * q_heads * positions * (head_dim + v_head_dim), 'exp': users * q_heads * positions},
    }


def _kv_update_single_perf(iTList: Sequence[SimTensor], op: Any) -> dict[str, Any]:
    """PagedUpdateCache: read-modify-write the cache tiles holding the new token, per user and head, for ONE cache
    (the single-cache form of _kv_update_perf).

    CONTRACT: inElems / outElems / inBytes / outBytes are the touched region (the traffic); the activation counts
    (inActCount / outActCount, set by update_tensor_counts) stay on the logical tensors (the footprint)."""
    elem_size = op.attrs.get('element_size', 2)
    cache, inp = iTList[0], iTList[1]
    c_shape = require_shape_list(cache.shape, "PagedUpdateCache: cache shape must be known")
    in_shape = require_shape_list(inp.shape, "PagedUpdateCache: input shape must be known")
    index = _kv_index_inputs(op, iTList[2:], ('update_idxs', 'page_table'))
    if 'update_idxs' in index:
        users = _nelems(require_shape_list(index['update_idxs'].shape, "update_idxs shape must be known"))
    elif 'page_table' in index:
        users = _kv_dim(index['page_table'], 0, 'page_table')
    else:
        users = int(in_shape[-3])
    elems, nbytes = _kv_region_traffic(cache, [users, c_shape[1], 1, c_shape[-1]], elem_size)
    side_elems, side_bytes = _tensor_traffic(iTList[1:], elem_size)
    return {
        'inElems': elems + side_elems,
        'outElems': elems,
        'inBytes': nbytes + side_bytes,
        'outBytes': nbytes,
        'instrs': {'mov': elems},
    }


def _kv_sdpa_chunked_perf(iTList: Sequence[SimTensor], oTList: Sequence[SimTensor], op: Any) -> dict[str, Any]:
    """Chunked prefill SDPA over a paged cache: each query chunk reads K and V for positions 0 .. chunk_start + q_len
    (the causal prefix), not the whole cache; QK^T + PV MACs and softmax exp over that prefix. Causal skipping of the
    masked half inside the prefix is not modelled.

    CONTRACT: inElems / outElems / inBytes / outBytes are the touched region (the traffic)."""
    elem_size = op.attrs.get('element_size', 2)
    q, k_cache, v_cache = iTList[0], iTList[1], iTList[2]
    q_shape = require_shape_list(q.shape, "ScaledDotProductAttention: q shape must be known")
    kc_shape = require_shape_list(k_cache.shape, "ScaledDotProductAttention: k_cache shape must be known")
    vc_shape = require_shape_list(v_cache.shape, "ScaledDotProductAttention: v_cache shape must be known")
    users, q_heads, q_len = int(q_shape[0]), int(q_shape[1]), int(q_shape[-2])
    positions = int(op.attrs.get('chunk_start_idx', 0)) + q_len
    head_dim, v_head_dim = int(kc_shape[-1]), int(vc_shape[-1])
    k_elems, k_bytes = _kv_region_traffic(k_cache, [users, kc_shape[1], positions, head_dim], elem_size)
    v_elems, v_bytes = _kv_region_traffic(v_cache, [users, vc_shape[1], positions, v_head_dim], elem_size)
    side_elems, side_bytes = _tensor_traffic([q, *iTList[3:]], elem_size)
    out_elems, out_bytes = _tensor_traffic(oTList, elem_size)
    return {
        'inElems': k_elems + v_elems + side_elems,
        'outElems': out_elems,
        'inBytes': k_bytes + v_bytes + side_bytes,
        'outBytes': out_bytes,
        'instrs': {'mac': users * q_heads * q_len * positions * (head_dim + v_head_dim),
                   'exp': users * q_heads * q_len * positions},
    }


def paged_update_cache_sinf(iTList, oTList, op, **kwargs):
    """Shape inference for PagedUpdateCache (decode): output = in0 (cache) shape; updated in place.

    Inputs: cache, input, then update_idxs_tensor and page_table when the builder records them."""
    assert 2 <= len(iTList) <= 4 and len(oTList) == 1
    cache = iTList[0]
    oTList[0].shape = list(require_shape_list(cache.shape, "PagedUpdateCache: cache shape must be known"))
    oTList[0].dtype = cache.dtype
    op.perf_stats = _kv_update_single_perf(iTList, op)
    return


def addcmul_sinf(iTList, oTList, op, **kwargs):
    """Shape inference for Addcmul (a + value * b * c): output = the broadcast of the three inputs' shapes.
    One ternary LLK op: two multiplies and one add per output element."""
    assert len(iTList) == 3 and len(oTList) == 1
    shapes = [require_shape_list(t.shape, "Addcmul: input shapes must be known") for t in iTList]
    out_shape = list(multidirectional_broadcast_shape_inference(shapes))
    oTList[0].shape = out_shape
    oTList[0].dtype = iTList[0].dtype
    perf = _storage_perf(iTList, oTList, op)
    n = _nelems(out_shape)
    perf['instrs'] = {'mul': 2 * n, 'add': n}
    op.perf_stats = perf
    return


def gated_delta_attn_seq_sinf(iTList, oTList, op, **kwargs):
    """Shape inference and analytical cost for GatedDeltaAttnSeq (tt-metal transformer/gated_delta_attn).

    Inputs: L_unit [BH,NC,C,C], v_beta_sc [BH,NC,C,Dv], k_bd_sc [BH,NC,C,Dk], intra_attn [BH,NC,C,C],
    q_decay [BH,NC,C,Dk], k_decay_t [BH,NC,Dk,C], dl_exp [BH,NC,1,1], L_inv [BH,NC,C,32], [initial_state [BH,Dk,Dv]].
    Outputs: output [BH,NC,C,Dv], final_state [BH,Dk,Dv].

    MACs per (head, chunk), from the kernel's per-chunk steps (kernels/compute/gated_delta_attn.cpp): blocked forward
    substitution of v_beta_sc and k_bd_sc against L_unit (32-wide diagonal blocks via L_inv, then the strictly lower
    off-diagonal blocks: (32*C + C*C/2) * D each); v_new = v_cor - k_cum S (C*Dk*Dv); out = q_decay S + intra v_new
    (C*Dk*Dv + C*C*Dv); S = S*dl_exp + k_decay_t^T v_new (Dk*Dv + Dk*C*Dv).

    LIMITATION: the kernel runs one core per head (BH cores) with the chunks in sequence on that core, while the
    backend costs every op as if it used the whole grid, so this analytical time is optimistic. It is an estimate
    to be replaced by measured (MST) data."""
    assert 8 <= len(iTList) <= 9 and len(oTList) == 2
    vb = require_shape_list(iTList[1].shape, "GatedDeltaAttnSeq: v_beta_sc shape must be known")
    kb = require_shape_list(iTList[2].shape, "GatedDeltaAttnSeq: k_bd_sc shape must be known")
    bh, nc, c, dv = (int(x) for x in vb)
    dk = int(kb[-1])
    oTList[0].shape = [bh, nc, c, dv]
    oTList[0].dtype = iTList[1].dtype
    oTList[1].shape = [bh, dk, dv]
    oTList[1].dtype = iTList[1].dtype
    subst = (32 * c + c * c // 2) * (dv + dk)
    per_chunk = subst + 3 * c * dk * dv + c * c * dv + dk * dv
    perf = _storage_perf(iTList, oTList, op)
    perf['instrs'] = {'mac': bh * nc * per_chunk}
    op.perf_stats = perf
    return


def chunk_gated_delta_rule_sinf(iTList, oTList, op, **kwargs):
    """Shape inference and analytical cost for ChunkGatedDeltaRule (tt-metal transformer/chunk_gated_delta_rule).

    Inputs: q, k, v, g, beta, then whichever of initial_state, eye, tril, ones, masks the caller passed.
    Outputs: o ([B,T,HV,V] ROW_MAJOR, or [B*HV,T,V] when output_head_major), then final_state [B,HV,K,V] fp32 when
    output_final_state. The builder records chunk_size, key_dim, value_dim and value_heads in the attrs.

    MACs per (batch, value head, chunk of C tokens), from the chunked delta rule the op implements: q k^T and
    k_beta k^T (2 C^2 K); the WY inverse of the C x C lower-triangular system (C^3 / 3); w and u (C^2 (K + V));
    w S, q S and k^T v_new (3 C K V); the intra-chunk attention times v_new (C^2 V).

    LIMITATION: the op's fused / phased program configs spread heads over a subset of the grid; the backend costs
    every op as if it used the whole grid, so this analytical time is optimistic. It is an estimate to be replaced
    by measured (MST) data."""
    assert 5 <= len(iTList) <= 10 and 1 <= len(oTList) <= 2
    g_shape = require_shape_list(iTList[3].shape, "ChunkGatedDeltaRule: g shape must be known")
    b, t = int(g_shape[0]), int(g_shape[1])
    hv = int(op.attrs['value_heads'])
    k_dim, v_dim, c = int(op.attrs['key_dim']), int(op.attrs['value_dim']), int(op.attrs['chunk_size'])
    if op.attrs.get('output_head_major'):
        oTList[0].shape = [b * hv, t, v_dim]
    else:
        oTList[0].shape = [b, t, hv, v_dim]
    oTList[0].dtype = iTList[2].dtype
    if len(oTList) == 2:
        oTList[1].shape = [b, hv, k_dim, v_dim]
        oTList[1].dtype = np.dtype(np.float32)
    n_chunks = -(-t // c)
    per_chunk = 2 * c * c * k_dim + (c ** 3) // 3 + c * c * (k_dim + v_dim) + 3 * c * k_dim * v_dim + c * c * v_dim
    perf = _storage_perf(iTList, oTList, op)
    perf['instrs'] = {'mac': b * hv * n_chunks * per_chunk}
    op.perf_stats = perf
    return


def rotary_embedding_llama_sinf(iTList, oTList, op, **kwargs):
    """Shape inference for RotaryEmbeddingLlama (prefill): output = in0 (x) shape.

    Inputs: x, cos, sin, trans_mat (rotary applied in-place on x's layout).
    """
    assert 1 <= len(iTList) <= 4 and len(oTList) == 1
    X = iTList[0]
    in_shape = require_shape_list(
        X.shape,
        "RotaryEmbeddingLlama shape inference: input tensor shape must be known",
    )
    oTList[0].shape = list(in_shape)
    oTList[0].dtype = X.dtype

    op.perf_stats = _storage_perf(iTList, oTList, op)
    return


def plus_one_sinf(iTList, oTList, op, **kwargs):
    """Shape inference for PlusOne (in-place position-counter increment): output = input shape."""
    assert len(iTList) == 1 and len(oTList) == 1
    X = iTList[0]
    in_shape = require_shape_list(
        X.shape, "PlusOne shape inference: input tensor shape must be known",
    )
    oTList[0].shape = list(in_shape)
    oTList[0].dtype = X.dtype
    op.perf_stats = _storage_perf(iTList, oTList, op)
    return


def manual_seed_sinf(iTList, oTList, op, **kwargs):
    """Shape inference for ManualSeed: output = seeds (in0) shape."""
    assert 1 <= len(iTList) <= 2 and len(oTList) == 1
    X = iTList[0]
    in_shape = require_shape_list(X.shape, "ManualSeed shape inference: seeds shape must be known")
    oTList[0].shape = list(in_shape)
    oTList[0].dtype = X.dtype
    op.perf_stats = _storage_perf(iTList, oTList, op)
    return


def sampling_sinf(iTList, oTList, op, **kwargs):
    """Shape inference for Sampling: one sampled index per user (topk_values last dim -> 1).

    Inputs: topk_values, topk_indices, [k, p, temp, output_tensor].
    output_tensor (input_5) is HW's preallocated output operand (arity-6 on the profiler).
    """
    assert 2 <= len(iTList) <= 6 and len(oTList) == 1
    V = iTList[0]
    in_shape = require_shape_list(V.shape, "Sampling shape inference: topk_values shape must be known")
    out_shape = list(in_shape[:-1]) + [1]
    oTList[0].shape = out_shape
    oTList[0].dtype = iTList[1].dtype
    op.perf_stats = _storage_perf(iTList, oTList, op)
    return


def rotary_embedding_llama_fused_qk_sinf(iTList, oTList, op, **kwargs):
    """Shape inference for RotaryEmbeddingLlamaFusedQK (decode): 2 outputs (q, k).

    Inputs: q, k, cos, sin, trans_mat. out0 = q shape, out1 = k shape.
    """
    assert 2 <= len(iTList) <= 5 and len(oTList) == 2
    Q = iTList[0]
    K = iTList[1]
    q_shape = require_shape_list(
        Q.shape, "RotaryEmbeddingLlamaFusedQK shape inference: q shape must be known",
    )
    k_shape = require_shape_list(
        K.shape, "RotaryEmbeddingLlamaFusedQK shape inference: k shape must be known",
    )
    oTList[0].shape = list(q_shape)
    oTList[0].dtype = Q.dtype
    oTList[1].shape = list(k_shape)
    oTList[1].dtype = K.dtype

    op.perf_stats = _storage_perf(iTList, oTList, op)
    return


def paged_fill_cache_sinf(iTList, oTList, op, **kwargs):
    """Shape inference for PagedFillCache (prefill): output = in0 (cache) shape.

    Inputs: cache, input (k or v), page_table. The cache is filled in place;
    the op returns the cache tensor unchanged in shape.
    """
    # PagedFillCache requires (cache, input) at minimum; page_table is optional.
    assert 2 <= len(iTList) <= 3 and len(oTList) == 1
    cache = iTList[0]
    cache_shape = require_shape_list(
        cache.shape, "PagedFillCache shape inference: cache shape must be known",
    )
    oTList[0].shape = list(cache_shape)
    oTList[0].dtype = cache.dtype

    op.perf_stats = _kv_fill_perf(iTList, op)
    return


def paged_fused_update_cache_sinf(iTList, oTList, op, **kwargs):
    """Shape inference for PagedFusedUpdateCache (decode): 2 outputs (k_cache, v_cache).

    Inputs: k_cache, k, v_cache, v, update_idxs_tensor, page_table.
    out0 = k_cache (in0) shape, out1 = v_cache (in2) shape; updated in place.
    """
    # Op semantics require (k_cache, k, v_cache, v) at minimum; update_idxs/page_table optional.
    assert 4 <= len(iTList) <= 6 and len(oTList) == 2
    k_cache = iTList[0]
    v_cache = iTList[2]
    k_cache_shape = require_shape_list(
        k_cache.shape, "PagedFusedUpdateCache shape inference: k_cache shape must be known",
    )
    v_cache_shape = require_shape_list(
        v_cache.shape, "PagedFusedUpdateCache shape inference: v_cache shape must be known",
    )
    oTList[0].shape = list(k_cache_shape)
    oTList[0].dtype = k_cache.dtype
    oTList[1].shape = list(v_cache_shape)
    oTList[1].dtype = v_cache.dtype

    op.perf_stats = _kv_update_perf(iTList, op)
    return


def nlp_create_qkv_heads_decode_sinf(iTList, oTList, op, **kwargs):
    """Shape inference for NLPCreateQKVHeadsDecode: 1 input -> 3 outputs (Q, K, V).

    Decode WZYX convention: input [1, 1, B, (num_q + 2*num_kv) * head_dim],
    outputs put heads on the Y axis and head_dim on X:
      Q = [1, 1, num_q_heads, head_dim]
      K = [1, 1, num_kv_heads, head_dim]
      V = [1, 1, num_kv_heads, head_dim]
    """
    assert len(iTList) == 1 and len(oTList) == 3
    X = iTList[0]
    in_shape = require_shape_list(
        X.shape, "NLPCreateQKVHeadsDecode shape inference: input shape must be known",
    )

    num_q_heads = op.attrs.get('num_heads', 1)
    num_kv_heads = op.attrs.get('num_kv_heads', num_q_heads)
    head_dim = op.attrs.get('head_dim', None)
    hidden = in_shape[-1]
    if head_dim is None:
        total_heads = num_q_heads + 2 * num_kv_heads
        if hidden % total_heads != 0:
            # Mirror nlp_create_qkv_heads_decode_op, which raises for this case.
            raise ValueError(
                f"NLPCreateQKVHeadsDecode shape inference: hidden {hidden} not divisible by "
                f"num_heads + 2*num_kv_heads ({total_heads})"
            )
        head_dim = hidden // total_heads

    lead = list(in_shape[:-2]) if len(in_shape) >= 2 else [1, 1]
    while len(lead) < 2:
        lead = [1] + lead
    q_shape = lead + [num_q_heads, head_dim]
    k_shape = lead + [num_kv_heads, head_dim]
    v_shape = lead + [num_kv_heads, head_dim]

    oTList[0].shape = q_shape
    oTList[0].dtype = X.dtype
    oTList[1].shape = k_shape
    oTList[1].dtype = X.dtype
    oTList[2].shape = v_shape
    oTList[2].dtype = X.dtype

    op.perf_stats = _storage_perf(iTList, oTList, op)
    return


def nlp_concat_heads_decode_sinf(iTList, oTList, op, **kwargs):
    """Shape inference for NLPConcatHeadsDecode: concatenate heads on the X axis.

    Decode WZYX convention: input [1, 1, num_heads, head_dim] (heads on Y),
    output [1, 1, num_heads, num_heads * head_dim] -- the input Y dim (in_shape[-2])
    is kept and head_dim is folded into X. HW keeps the Y dim (batch placeholder) and
    grows X = num_heads * head_dim.
    """
    assert len(iTList) == 1 and len(oTList) == 1
    X = iTList[0]
    in_shape = require_shape_list(
        X.shape, "NLPConcatHeadsDecode shape inference: input shape must be known",
    )
    assert len(in_shape) >= 2, f"NLPConcatHeadsDecode expects rank>=2 input, got {len(in_shape)}"
    num_heads = op.attrs.get('num_heads', in_shape[-2])
    head_dim = in_shape[-1]
    out_shape = list(in_shape[:-1]) + [num_heads * head_dim]

    oTList[0].shape = out_shape
    oTList[0].dtype = X.dtype

    op.perf_stats = _storage_perf(iTList, oTList, op)
    return


def sdpa_sinf(iTList, oTList, op, **kwargs):
    """Shape inference for ScaledDotProductAttention (prefill + decode): output = q (in0) shape.

    Inputs (prefill): q, k, v. Inputs (decode/paged): q, k_cache, v_cache, then cur_pos and page_table when the
    decode builder records them (attrs ``decode``, ``has_cur_pos``, ``has_page_table``).
    Output has the same shape as q in all cases.
    """
    # Match the op-table registration ARITY_VARIADIC[3-5]: prefill=3 (q,k,v), decode/paged up to 5.
    assert 3 <= len(iTList) <= 5 and len(oTList) == 1
    Q = iTList[0]
    q_shape = require_shape_list(
        Q.shape, "ScaledDotProductAttention shape inference: q shape must be known",
    )
    oTList[0].shape = list(q_shape)
    oTList[0].dtype = Q.dtype

    # Chunked prefill over a paged cache: region sizing by the causal prefix.
    if op.attrs.get('chunked'):
        op.perf_stats = _kv_sdpa_chunked_perf(iTList, oTList, op)
        return
    # Decode form (the decode builders set attrs['decode']) with a declared position: region sizing.
    pos = _kv_cache_pos(Q) if op.attrs.get('decode') else None
    if pos is not None:
        op.perf_stats = _kv_sdpa_decode_perf(iTList, oTList, op, pos)
        return
    op.perf_stats = _storage_perf(iTList, oTList, op)
    return


def register_layout_ops():
    d = _TTNN_OP_DOMAIN
    _optbl = [
        ['Tilize', 'ARITY_1->1', d, 'COMMON', 24, 21, 1, 1, 1, 1, tilize_sinf, True, True, True, True, True],
        ['Untilize', 'ARITY_1->1', d, 'COMMON', 24, 21, 1, 1, 1, 1, untilize_sinf, True, True, True, True, True],
        ['Typecast', 'ARITY_1->1', d, 'COMMON', 24, 21, 1, 1, 1, 1, typecast_sinf, True, True, True, True, True],
        ['TilizeWithValPadding', 'ARITY_1->1', d, 'COMMON', 24, 21, 1, 1, 1, 1, tilize_with_val_padding_sinf, True, True, True, True, True],
        ['UntilizeWithUnpadding', 'ARITY_1->1', d, 'COMMON', 24, 21, 1, 1, 1, 1, untilize_with_unpadding_sinf, True, True, True, True, True],
        ['InterleavedToSharded', 'ARITY_1->1', d, 'COMMON', 24, 21, 1, 1, 1, 1, interleaved_to_sharded_sinf, True, True, True, True, True],
        ['ShardedToInterleaved', 'ARITY_1->1', d, 'COMMON', 24, 21, 1, 1, 1, 1, sharded_to_interleaved_sinf, True, True, True, True, True],
        ['Reshard', 'ARITY_1->1', d, 'COMMON', 24, 21, 1, 1, 1, 1, reshard_sinf, True, True, True, True, True],
        ['Halo', 'ARITY_1->1', d, 'COMMON', 24, 21, 1, 1, 1, 1, halo_sinf, True, True, True, True, True],
        ['Move', 'ARITY_1->1', d, 'COMMON', 24, 21, 1, 1, 1, 1, move_sinf, True, True, True, True, True],
        ['Copy', 'ARITY_1->1', d, 'COMMON', 24, 21, 1, 1, 1, 1, copy_sinf, True, True, True, True, True],
        ['ConcatHeads', 'ARITY_1->1', d, 'COMMON', 24, 21, 1, 1, 1, 1, nlp_concat_heads_sinf, True, True, True, True, True],
        ['CreateQKVHeads', 'ARITY_VARIADIC[1-2]->3', d, 'COMMON', 24, 21, 2, 1, 3, 3, nlp_create_qkv_heads_sinf, True, True, True, True, True],
        ['RotaryEmbeddingLlama', 'ARITY_VARIADIC[1-4]->1', d, 'COMMON', 24, 21, 4, 1, 1, 1, rotary_embedding_llama_sinf, True, True, True, True, True],
        ['RotaryEmbeddingLlamaFusedQK', 'ARITY_VARIADIC[2-5]->2', d, 'COMMON', 24, 21, 5, 2, 2, 2, rotary_embedding_llama_fused_qk_sinf, True, True, True, True, True],
        ['PagedFillCache', 'ARITY_VARIADIC[2-3]->1', d, 'COMMON', 24, 21, 3, 2, 1, 1, paged_fill_cache_sinf, True, True, True, True, True],
        ['PagedFusedUpdateCache', 'ARITY_VARIADIC[4-6]->2', d, 'COMMON', 24, 21, 6, 4, 2, 2, paged_fused_update_cache_sinf, True, True, True, True, True],
        ['NLPCreateQKVHeadsDecode', 'ARITY_1->3', d, 'COMMON', 24, 21, 1, 1, 3, 3, nlp_create_qkv_heads_decode_sinf, True, True, True, True, True],
        ['NLPConcatHeadsDecode', 'ARITY_1->1', d, 'COMMON', 24, 21, 1, 1, 1, 1, nlp_concat_heads_decode_sinf, True, True, True, True, True],
        ['ScaledDotProductAttention', 'ARITY_VARIADIC[3-5]->1', d, 'COMMON', 24, 21, 5, 3, 1, 1, sdpa_sinf, True, True, True, True, True],
        ['PlusOne', 'ARITY_1->1', d, 'COMMON', 24, 21, 1, 1, 1, 1, plus_one_sinf, True, True, True, True, True],
        ['ManualSeed', 'ARITY_VARIADIC[1-2]->1', d, 'COMMON', 24, 21, 2, 1, 1, 1, manual_seed_sinf, True, True, True, True, True],
        # arity up to 6: HW SamplingDeviceOperation takes a preallocated output_tensor as input_5.
        ['Sampling', 'ARITY_VARIADIC[2-6]->1', d, 'COMMON', 24, 21, 6, 2, 1, 1, sampling_sinf, True, True, True, True, True],
        ['PagedUpdateCache', 'ARITY_VARIADIC[2-4]->1', d, 'COMMON', 24, 21, 4, 2, 1, 1, paged_update_cache_sinf, True, True, True, True, True],
        ['Addcmul', 'ARITY_3->1', d, 'COMMON', 24, 21, 3, 3, 1, 1, addcmul_sinf, True, True, True, True, True],
        ['GatedDeltaAttnSeq', 'ARITY_VARIADIC[8-9]->2', d, 'COMMON', 24, 21, 9, 8, 2, 2, gated_delta_attn_seq_sinf, True, True, True, True, True],
        ['ChunkGatedDeltaRule', 'ARITY_VARIADIC[5-10]->VARIADIC[1-2]', d, 'COMMON', 24, 21, 10, 5, 2, 1, chunk_gated_delta_rule_sinf, True, True, True, True, True],
    ]
    register_ops('layout', _optbl)
    return
