# SPDX-FileCopyrightText: (C) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""TopK compute model for Wormhole and Blackhole: tt-metal's single-core TopK.

Modelled version: tt-metal f71633b (2026-12-24), single-core TopK device operation.
  - ttnn/cpp/ttnn/operations/reduction/topk/device/kernels/compute/topk.cpp
      single-core insertion-sort kernel (one topk_local_sort per insertion step)
  - ttnn/cpp/ttnn/operations/reduction/topk/device/topk_single_core_program_factory.cpp
      whole 32-row tile rows per core (split_work_to_cores); Wt includes the reader's pad tiles
  - tt_metal/hw/ckernels/{blackhole,wormhole_b0}/metal/llk_api/llk_sfpu/ckernel_sfpu_topk.h
      the 64-element bitonic network topk_local_sort runs on the SFPU

The kernel spends its compute in ``topk_local_sort``, applied to two transposed tiles (32 columns of
64 values, with their indices). Its instruction count is fixed, so the kernel's cost is
(number of network calls) x local_sort_instrs(largest).

Not modelled: tt-metal's multi-core factory (chosen for some power-of-two widths with k <= 64;
those shapes are costed with the single-core factory), and the Blackhole composite route to
topk_large_indices in ttnn.topk, taken by calls without an indices tensor
(topk.cpp::should_route_to_topk_large_indices).

Scope: the unstable TopK network on the last axis. Stable TopK, padded rows that ttnn.topk sorts
stably (no indices tensor) and other axes keep the whole-grid analytical fallback
(ttsim/ops/desc/math.py::topk_sinf). The cost is the WH/BH SFPU network; other architectures keep
the fallback (ttsim/back/active_cores.py).
"""

from __future__ import annotations

from dataclasses import dataclass

TILE = 32

# tt-metal topk_constants.hpp min_dim_per_core: the device op needs at least 64 columns per row.
MIN_SORT_WIDTH = 64

# Instructions one topk_local_sort(idst, idir, end_phase=5) call issues at tt-metal f71633b, default
# mode (unstable, not fused-key, not rank-stamped), identical on BH and WH. Per face/column:
#   phases 0-3, run back to back in LREGs per 16-datum group (bitonic_topk_ph0_to_3_group):
#     4 groups x (load16 8 + ph0 3 + ph1 5 + ph2 9 + ph3 2x5 + store16 8) + 1 SETRWC = 173
#   phase 4: step 5 (4 x (8 + 2 + 8) + 18 INCRWC) + steps 4-1 (4 x 26) + 3 SETRWC     = 197
#   phase 5: steps 6, 5 (2 x 72 + 22 + 18 INCRWC) + steps 4-1 (4 x 26) + 4 SETRWC     = 292
# x 2 faces x 2 columns = 2,648. Replayed instructions count as issued; windows recorded without
# executing (NoExec) do not.
LOCAL_SORT_NETWORK_INSTRS = 2648
# bitonic_topk_ph3_st4_to_1 wraps every ph3 pass whose direction is ArgMin in SFPCONFIG + 2 SFPNOP
# (reverse SWAP) and SFPCONFIG + 2 SFPNOP (restore): 6 instructions.
DIR_SWAP_INSTRS = 6
# ArgMin ph3 passes per face/column. The kernel calls topk_local_sort with idir = (largest == 0), and
# SortDir::ArgMax is 0. Phases 0-3 alternate direction over the 4 groups (2 run ArgMin either way);
# phase 4 steps 4-1 flip after 32 datums (2 of 4); phase 5 steps 4-1 keep idir (4 of 4 for
# smallest, 0 for largest).
ARGMIN_PH3_PASSES = {True: 2 + 2 + 0, False: 2 + 2 + 4}
FACES_X_COLUMNS = 4
# Not counted: the SETC16 dest-address writes (6 per call) and the addr_mod register writes.


def local_sort_instrs(largest: bool = True) -> int:
    """SFPU instructions one topk_local_sort call issues: 2,744 for largest, 2,840 for smallest."""
    swaps = FACES_X_COLUMNS * ARGMIN_PH3_PASSES[bool(largest)] * DIR_SWAP_INSTRS
    return LOCAL_SORT_NETWORK_INSTRS + swaps


# Each SFPU instruction works on 32 lanes; the Polaris vector pipe counts element operations
# (tpt 32 per cycle per core), so one SFPU instruction is 32 element operations.
SFPU_LANES = 32


def tile_rows(row_dims: list[int]) -> int:
    """32-row tile rows of a TopK input, from its dims without the sort axis. The innermost remaining
    dim is padded to 32 rows within each entry of the outer dims (tile layout), so
    [4, 1, 1] -> 4 tile rows and [1, 1, 32] -> 1. A rank-1 input is one row: 1 tile row."""
    if not row_dims:
        return 1
    outer = 1
    for d in row_dims[:-1]:
        outer *= d
    return outer * -(-row_dims[-1] // TILE)


def insertion_sort_calls(wt: int, kt: int) -> int:
    """topk_local_sort calls one tile row costs in the single-core kernel (kernels/compute/topk.cpp).

    The first iteration sorts the first two tiles (1 call). While fewer than Kt result tiles are
    held (ktiles_saved = s), an iteration makes s calls and keeps one more tile; once Kt tiles are
    held, every new input tile makes Kt calls."""
    if wt < 2:
        return 0
    if kt <= 1:
        return wt - 1
    calls, saved, iters_left = 1, 2, wt - 2
    while iters_left > 0 and saved < kt:
        calls += saved
        saved += 1
        iters_left -= 1
    return calls + iters_left * kt


@dataclass(frozen=True)
class TopKPlan:
    active_cores: int
    busiest_core_sfpu_instrs: int  # per op, on the most loaded core


def plan(rows: int, width: int, k: int, num_cores: int, largest: bool = True) -> TopKPlan:
    """Active cores and busiest-core work for a TopK over ``rows`` rows of ``width`` on a device with
    ``num_cores`` worker cores, using tt-metal's single-core factory: split_work_to_cores puts whole
    32-row tile rows on cores."""
    tile_rows = max(1, -(-rows // TILE))
    # Rows narrower than MIN_SORT_WIDTH are padded to it (reader pad tiles or a host pad in the
    # composite, tt-metal topk_utils.cpp::topk_reader_pad_tiles / topk.cpp), so Wt >= 2.
    wt = max(-(-width // TILE), MIN_SORT_WIDTH // TILE)
    kt = max(1, -(-k // TILE))
    cores = max(1, min(tile_rows, num_cores))
    rows_per_core = -(-tile_rows // cores)
    return TopKPlan(cores, rows_per_core * insertion_sort_calls(wt, kt) * local_sort_instrs(largest))
