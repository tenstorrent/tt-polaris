# SPDX-FileCopyrightText: (C) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""TopK compute model against tt-metal's TopK device operation (ttsim/ops/desc/topk_perf.py)."""

import numpy as np
import pytest

import ttsim.front.functional.op as F
import ttsim.front.ttnn as ttnn
from ttsim.front.ttnn.device import ARCH, Device
from ttsim.front.ttnn.tensor import DataType, Layout, Tensor
from ttsim.ops.desc import topk_perf as tp


def _kernel_calls(wt: int, kt: int) -> int:
    """kernels/compute/topk.cpp count/index loops, line for line: topk_local_sort calls per tile row."""
    calls, saved = 0, 0
    for _count in range(1, wt):
        index = 0
        while index < kt:
            if saved == 0:                                    # CASE A: first sort
                calls += 1
                saved = saved + 2 if kt > 1 else 1
                index = kt
            elif index >= saved - 1 and saved < kt:           # CASE B: growing
                calls += 1
                saved += 1
                index = kt
            else:                                             # CASE C: steady state
                calls += 1
            index += 1
    return calls


@pytest.mark.unit
def test_local_sort_instruction_count() -> None:
    # tt-metal f71633b, default mode: (173 phases 0-3 + 197 phase 4 + 292 phase 5) per face/column,
    # over 2 faces x 2 columns, plus the SFPCONFIG + 2 SFPNOP pairs around each ArgMin ph3 pass.
    assert tp.LOCAL_SORT_NETWORK_INSTRS == 4 * (173 + 197 + 292) == 2648
    # largest (idir = ArgMax): 4 ArgMin ph3 passes per face/column (phases 0-3: 2, phase 4: 2).
    assert tp.local_sort_instrs(True) == 2648 + 4 * 4 * 6 == 2744
    # smallest (idir = ArgMin): phase 5's 4 passes are ArgMin too.
    assert tp.local_sort_instrs(False) == 2648 + 4 * 8 * 6 == 2840
    assert tp.local_sort_instrs() == tp.local_sort_instrs(True)


@pytest.mark.unit
def test_smallest_costs_more_than_largest() -> None:
    big = tp.plan(rows=32, width=64128, k=32, num_cores=110, largest=True)
    small = tp.plan(rows=32, width=64128, k=32, num_cores=110, largest=False)
    assert big.busiest_core_sfpu_instrs == 2003 * 2744
    assert small.busiest_core_sfpu_instrs == 2003 * 2840


@pytest.mark.unit
@pytest.mark.parametrize("wt", [1, 2, 3, 4, 5, 17, 2004])
@pytest.mark.parametrize("kt", [1, 2, 3, 4, 7])
def test_insertion_sort_calls_match_the_kernel_loop(wt: int, kt: int) -> None:
    assert tp.insertion_sort_calls(wt, kt) == _kernel_calls(wt, kt)


@pytest.mark.unit
def test_llama3_sampling_topk_runs_on_one_core() -> None:
    # [32 x 64128] k=32: single-core factory, one tile row -> one core, 2003 insertion calls.
    p = tp.plan(rows=32, width=64128, k=32, num_cores=110)
    assert p.active_cores == 1
    assert p.busiest_core_sfpu_instrs == 2003 * 2744


@pytest.mark.unit
def test_single_core_factory_splits_tile_rows() -> None:
    # 10 tile rows over 4 cores: split_work_to_cores gives the busiest core 3 rows.
    p = tp.plan(rows=320, width=4000, k=32, num_cores=4)
    assert p.active_cores == 4
    assert p.busiest_core_sfpu_instrs == 3 * tp.insertion_sort_calls(125, 1) * 2744


@pytest.mark.unit
def test_topk_descriptor_is_device_neutral_and_records_geometry() -> None:
    # The descriptor keeps the whole-grid fallback cost; the SFPU work is charged per device
    # (ttsim/back/active_cores.py), only on Wormhole and Blackhole.
    x = F._from_shape("TopKPerfIn", [1, 1, 32, 64128], np_dtype=np.float32)
    op_handle = F.topk("TopKPerf", k=32, axis=-1, largest=True, sorted=True)
    values, _ = op_handle(x)
    stats = op_handle.sim_op.perf_stats
    assert stats['instrs'] == {'mov': 0}
    assert stats['topk'] == {'rows': 32, 'width': 64128, 'k': 32, 'largest': True}
    assert values.shape == [1, 1, 32, 32]


@pytest.mark.unit
def test_topk_descriptor_records_smallest() -> None:
    x = F._from_shape("TopKSmallIn", [1, 1, 32, 64128], np_dtype=np.float32)
    op_handle = F.topk("TopKSmall", k=32, axis=-1, largest=False, sorted=True)
    op_handle(x)
    assert op_handle.sim_op.perf_stats['topk'] == {'rows': 32, 'width': 64128, 'k': 32, 'largest': False}


@pytest.mark.unit
@pytest.mark.parametrize("row_dims, expected", [
    ([1, 1, 32], 1),     # llama3 sampling: 32 rows in one tile row
    ([4, 1, 1], 4),      # each batch entry pads its single row to a tile row
    ([2, 3, 40], 12),    # 2 x 3 entries, 40 rows -> 2 tile rows each
    ([5], 1),            # rank-2 input [5, W]
    ([], 1),             # rank-1 input
    ([0, 32], 0),        # empty batch
])
def test_tile_rows_pad_the_innermost_row_dim(row_dims: list[int], expected: int) -> None:
    assert tp.tile_rows(row_dims) == expected


@pytest.mark.unit
def test_topk_descriptor_pads_rows_per_batch_entry() -> None:
    # [4, 1, 1, 64128]: 4 single-row entries -> 4 tile rows (128 padded rows).
    x = F._from_shape("TopKBatchIn", [4, 1, 1, 64128], np_dtype=np.float32)
    op_handle = F.topk("TopKBatch", k=32, axis=-1, largest=True, sorted=True)
    op_handle(x)
    stats = op_handle.sim_op.perf_stats
    assert stats['instrs'] == {'mov': 0}
    assert stats['topk'] == {'rows': 128, 'width': 64128, 'k': 32, 'largest': True}


@pytest.mark.unit
def test_topk_descriptor_does_not_model_a_non_last_axis() -> None:
    x = F._from_shape("TopKAxisIn", [1, 2, 64128, 32], np_dtype=np.float32)
    op_handle = F.topk("TopKAxis", k=32, axis=2, largest=True, sorted=True)
    op_handle(x)
    stats = op_handle.sim_op.perf_stats
    assert 'topk' not in stats
    assert stats['instrs'] == {'mov': 0}


@pytest.mark.unit
def test_topk_descriptor_does_not_model_stable_topk() -> None:
    x = F._from_shape("TopKStableIn", [1, 1, 32, 64128], np_dtype=np.float32)
    op_handle = F.topk("TopKStable", k=32, axis=-1, largest=True, sorted=True, stable=True)
    op_handle(x)
    stats = op_handle.sim_op.perf_stats
    assert 'topk' not in stats
    assert stats['instrs'] == {'mov': 0}


@pytest.mark.unit
def test_topk_rejects_zero_k() -> None:
    x = F._from_shape("TopKZeroKIn", [1, 1, 32, 64128], np_dtype=np.float32)
    op_handle = F.topk("TopKZeroK", k=0, axis=-1, largest=True, sorted=True)
    with pytest.raises(ValueError, match="K value > 0"):
        op_handle(x)


def _ttnn_topk(width: int, with_indices: bool, name: str) -> dict:
    # ttnn.topk through the TTNN shim, as the workloads call it; returns the op's perf stats.
    device = Device(device_id=0)
    device.architecture = ARCH.BLACKHOLE
    x = Tensor(name=f"{name}_x", shape=[1, 1, 32, width], dtype=DataType.BFLOAT16,
               layout=Layout.TILE_LAYOUT, device=device)
    idx = Tensor(name=f"{name}_idx", shape=[1, 1, 32, width], dtype=DataType.UINT16,
                 layout=Layout.TILE_LAYOUT, device=device) if with_indices else None
    ttnn.topk(x, k=min(2, width), dim=-1, indices_tensor=idx)
    ops = [op for op in device.ops.values() if op.optype == "TopK"]
    assert len(ops) == 1
    return ops[0].perf_stats


@pytest.mark.unit
@pytest.mark.parametrize("width", [2, 8, 32, 33, 100])
def test_padded_rows_without_indices_tensor_keep_the_fallback(width: int) -> None:
    # tt-metal sorts a row narrower than 64 or not a multiple of 32 with the stable network unless
    # the call passes an indices tensor: no geometry, like stable TopK.
    stats = _ttnn_topk(width, with_indices=False, name=f"tkpad{width}")
    assert 'topk' not in stats
    assert stats['instrs'] == {'mov': 0}


@pytest.mark.unit
def test_k_tensor_is_not_an_indices_tensor() -> None:
    # ONNX-style TopK passes K as a scalar second input; a padded row still keeps the fallback.
    x = F._from_shape("TopKKTensorIn", [1, 1, 32, 8], np_dtype=np.float32)
    op_handle = F.topk("TopKKTensor", k=2, axis=-1, largest=True, sorted=True)
    op_handle(x)
    assert 'topk' not in op_handle.sim_op.perf_stats


@pytest.mark.unit
@pytest.mark.parametrize("width", [8, 33])
def test_padded_rows_with_indices_tensor_are_modelled(width: int) -> None:
    # With an indices tensor tt-metal keeps the unstable network on the padded row.
    stats = _ttnn_topk(width, with_indices=True, name=f"tkidx{width}")
    assert stats['topk'] == {'rows': 32, 'width': width, 'k': 2, 'largest': True}


@pytest.mark.unit
@pytest.mark.parametrize("width", [64, 2048])
def test_aligned_rows_are_modelled_without_indices_tensor(width: int) -> None:
    stats = _ttnn_topk(width, with_indices=False, name=f"tkaln{width}")
    assert stats['topk'] == {'rows': 32, 'width': width, 'k': 2, 'largest': True}


@pytest.mark.unit
@pytest.mark.parametrize("width", [2, 8, 32, 33, 64])
def test_rows_of_at_most_64_columns_make_one_local_sort(width: int) -> None:
    # tt-metal pads rows below min_dim_per_core (64) to 64 columns, so Wt is at least 2 and each
    # tile row makes one local sort. The descriptor reaches this for padded rows only with an
    # indices tensor (unstable network); without one they keep the fallback.
    p = tp.plan(rows=32, width=width, k=min(2, width), num_cores=110)
    assert p.busiest_core_sfpu_instrs == tp.insertion_sort_calls(2, 1) * 2744 == 2744


@pytest.mark.unit
def test_k_above_64_uses_the_insertion_loop() -> None:
    # k = 300 (detection heads): Kt = 10 result tiles, single-core factory on one tile row.
    p = tp.plan(rows=32, width=27300, k=300, num_cores=110)
    assert p.active_cores == 1
    assert p.busiest_core_sfpu_instrs == tp.insertion_sort_calls(854, 10) * 2744
