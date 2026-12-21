# SPDX-FileCopyrightText: (C) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Per-op active cores and compute work, for ops tt-metal runs on fewer cores than the grid.

The analytical model spreads an op's compute over every worker core of the device
(``SimConfig.compute_units()``). Some ops run on fewer cores on hardware, because their program
factory picks the cores. For those ops ``allocate`` returns the cores they run on and the compute
work to charge; ``Device.execute_op`` divides the work over those cores only and keeps the rest of
the formula (compute derate, ramp, guardband).

Covered:
  - TopK on Wormhole and Blackhole: tt-metal's single-core factory (whole 32-row tile rows per core)
    charged the SFPU sort network of ttsim/ops/desc/topk_perf.py. Other architectures have no
    modelled TopK kernel and keep the op descriptor's whole-grid analytical cost.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from ttsim.ops.desc import topk_perf

# SimConfig.devname of the architectures whose TopK kernel topk_perf.py models
# (the package names in config/tt_wh*.yaml and config/tt_bh*.yaml).
TOPK_SFPU_DEVICES = frozenset({'wormhole', 'blackhole'})


@dataclass(frozen=True)
class CoreAllocation:
    cores: int                 # worker cores the op computes on
    instrs: dict[str, float]   # compute work to charge, spread evenly over ``cores``


def _topk(op: Any, num_cores: int) -> Optional[CoreAllocation]:
    geom = op.perf_stats.get('topk')
    if not geom or not geom.get('width') or not geom.get('rows') or not geom.get('k') or 'largest' not in geom:
        return None     # incomplete geometry, or an empty input: no sort to place on cores
    p = topk_perf.plan(geom['rows'], geom['width'], geom['k'], num_cores, bool(geom['largest']))
    # Work is charged as the busiest core's instructions on every active core, so the compute
    # term equals the busiest core's time.
    work = p.busiest_core_sfpu_instrs * topk_perf.SFPU_LANES * p.active_cores
    return CoreAllocation(p.active_cores, {'cmp': work})


def allocate(op: Any, simconfig: Any) -> Optional[CoreAllocation]:
    """Cores and compute work for ``op`` on the device ``simconfig`` describes, or None to use the
    op's own instructions on the whole grid. The device is read only for the ops covered above."""
    if op.optype != 'TopK' or op.perf_stats is None:
        return None
    if str(getattr(simconfig, 'devname', '')).lower() not in TOPK_SFPU_DEVICES:
        return None
    return _topk(op, simconfig.compute_units())
