# SPDX-FileCopyrightText: (C) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Per-op active cores (ttsim/back/active_cores.py) through Device.execute_op, on the real arch configs."""

import math
from types import SimpleNamespace
from typing import Any, Optional

import numpy as np
import pytest

import ttsim.front.functional.op as F

from ttsim.back import active_cores
from ttsim.back.device import Device
from ttsim.config import get_arspec_from_yaml
from ttsim.ops.desc import topk_perf

VECTOR_TPT = 32       # vector-pipe element ops / cycle / core
LLAMA3_TOPK_INSTRS = 2003 * 2744 * 32   # [32 x 64128] k=32 largest: 2003 local sorts of 2744 SFPU instrs, 32 lanes


def _device(yaml_path: str, name: str) -> Device:
    _, packages = get_arspec_from_yaml(yaml_path)
    return Device(packages[name])


def _cycles(instr: int, cores: int, tpt: int = VECTOR_TPT) -> int:
    return math.ceil(instr / (cores * tpt * Device.DG_COMPUTE_UTIL_CONSTANT))


def _topk(rows: int, width: int, k: int, instrs: int, geom: Optional[dict[str, int]] = None,
          largest: bool = True) -> SimpleNamespace:
    return SimpleNamespace(
        name='tk', optype='TopK', attrs={'k': k}, uses_compute_pipe='vector', precision='int8',
        perf_stats={'instrs': {'cmp': instrs}, 'inBytes': 0, 'outBytes': 0,
                    'topk': {'rows': rows, 'width': width, 'k': k, 'largest': largest} if geom is None else geom})


@pytest.mark.unit
@pytest.mark.parametrize("yaml_path, name", [("config/tt_bh_llama3.yaml", "p100a"),
                                             ("config/tt_wh_llama3.yaml", "n150")])
def test_llama3_sampling_topk_computes_on_one_core(yaml_path: str, name: str) -> None:
    dev = _device(yaml_path, name)
    op = _topk(32, 64128, 32, instrs=LLAMA3_TOPK_INSTRS)
    dev.execute_op(op)
    assert op.compute_cycles == _cycles(LLAMA3_TOPK_INSTRS, 1)


@pytest.mark.unit
def test_topk_smallest_charges_the_argmin_direction_swaps() -> None:
    dev = _device("config/tt_bh_llama3.yaml", "p100a")
    op = _topk(32, 64128, 32, instrs=1, largest=False)
    dev.execute_op(op)
    assert op.compute_cycles == _cycles(2003 * 2840 * 32, 1)


@pytest.mark.unit
def test_topk_tile_rows_spread_over_cores() -> None:
    # 256 tile rows on 110 cores: the busiest core gets 3 rows; all 110 cores are active.
    dev = _device("config/tt_bh_llama3.yaml", "p100a")
    row = 3 * 2744 * 32       # width 128 -> 4 tiles -> 3 local sorts per row
    op = _topk(256 * 32, 128, 32, instrs=256 * row)
    dev.execute_op(op)
    assert op.compute_cycles == _cycles(3 * row * 110, 110)


@pytest.mark.unit
@pytest.mark.parametrize("devname", ["Blackhole", "Wormhole", "blackhole"])
def test_topk_allocation_on_wormhole_and_blackhole(devname: str) -> None:
    sim = SimpleNamespace(devname=devname, compute_units=lambda: 110)
    alloc = active_cores.allocate(_topk(32, 64128, 32, instrs=1), sim)
    assert alloc is not None
    assert alloc.cores == 1
    assert alloc.instrs == {'cmp': LLAMA3_TOPK_INSTRS}


@pytest.mark.unit
@pytest.mark.parametrize("devname", ["Grendel", "Quasar", ""])
def test_topk_keeps_the_grid_on_other_architectures(devname: str) -> None:
    # The SFPU network cost is WH/BH specific: other devices get no allocation and keep the
    # descriptor's whole-grid cost.
    sim = SimpleNamespace(devname=devname, compute_units=lambda: 32)
    assert active_cores.allocate(_topk(32, 64128, 32, instrs=1), sim) is None


@pytest.mark.unit
@pytest.mark.parametrize("yaml_path, name, charged", [
    ("config/tt_bh_llama3.yaml", "p100a", True),
    ("config/tt_wh_llama3.yaml", "n150", True),
    ("config/all_archs.yaml", "Q1_A1", False),
])
def test_topk_descriptor_through_the_device(yaml_path: str, name: str, charged: bool) -> None:
    # End to end: the device-neutral descriptor, then Device.execute_op on each architecture.
    x = F._from_shape(f"TopKDev{name}In", [1, 1, 32, 64128], np_dtype=np.float32)
    op_handle = F.topk(f"TopKDev{name}", k=32, axis=-1, largest=True, sorted=True)
    op_handle(x)
    op = op_handle.sim_op
    op.uses_compute_pipe, op.precision = 'vector', 'int8'   # set by graph compile in a full run
    _device(yaml_path, name).execute_op(op)
    assert op.compute_cycles == (_cycles(LLAMA3_TOPK_INSTRS, 1) if charged else 0)


@pytest.mark.unit
@pytest.mark.parametrize("geom", [
    {},                                        # no geometry recorded
    {'rows': 32, 'width': 0, 'k': 1},          # empty sort axis
    {'rows': 0, 'width': 64128, 'k': 32},      # empty batch
    {'rows': 32, 'width': 64128},              # missing k
    {'rows': 32, 'width': 64128, 'k': 32},     # missing largest
])
def test_topk_without_geometry_keeps_the_grid(geom: dict[str, int]) -> None:
    sim = SimpleNamespace(devname='Blackhole', compute_units=lambda: 110)
    assert active_cores.allocate(_topk(32, 64128, 32, instrs=1, geom=geom), sim) is None


@pytest.mark.unit
def test_other_ops_keep_the_grid_and_do_not_read_the_device() -> None:
    # Only TopK reads the device; any other op returns None before touching it.
    class NoDevice:
        def __getattr__(self, item: str) -> Any:
            raise AssertionError(f"device read for a non-TopK op: {item}")

    mm = SimpleNamespace(optype='MatMul', perf_stats={'instrs': {'mac': 1}})
    assert active_cores.allocate(mm, NoDevice()) is None
    no_stats = SimpleNamespace(optype='TopK', perf_stats=None)
    assert active_cores.allocate(no_stats, NoDevice()) is None


@pytest.mark.unit
def test_non_topk_compute_is_unchanged() -> None:
    dev = _device("config/tt_bh_llama3.yaml", "p100a")
    op = SimpleNamespace(name='add', optype='Add', uses_compute_pipe='vector', precision='int8',
                         perf_stats={'instrs': {'add': 110 * 32 * 1000}, 'inBytes': 0, 'outBytes': 0})
    dev.execute_op(op)
    assert op.compute_cycles == _cycles(110 * 32 * 1000, 110)


@pytest.mark.unit
@pytest.mark.parametrize("yaml_path, name, expected", [
    ("config/tt_bh_llama3.yaml", "p100a", {'cmp': LLAMA3_TOPK_INSTRS}),
    ("config/all_archs.yaml", "Q1_A1", {'mov': 0}),
])
def test_device_records_the_instructions_it_charges(yaml_path: str, name: str,
                                                    expected: dict[str, int]) -> None:
    # Per-op stats report op.exec_instrs: the SFPU sort on BH, the descriptor's cost elsewhere.
    # perf_stats is left untouched, so the same op on another device starts from the same cost.
    op = _topk(32, 64128, 32, instrs=0)
    op.perf_stats['instrs'] = {'mov': 0}
    _device(yaml_path, name).execute_op(op)
    assert op.exec_instrs == expected
    assert op.perf_stats['instrs'] == {'mov': 0}


@pytest.mark.unit
def test_reused_op_is_recosted_per_device() -> None:
    op = _topk(32, 64128, 32, instrs=0)
    op.perf_stats['instrs'] = {'mov': 0}
    _device("config/tt_bh_llama3.yaml", "p100a").execute_op(op)
    _device("config/all_archs.yaml", "Q1_A1").execute_op(op)
    assert (op.exec_instrs, op.compute_cycles) == ({'mov': 0}, 0)
