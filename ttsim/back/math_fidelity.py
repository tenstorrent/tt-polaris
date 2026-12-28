#!/usr/bin/env python
# SPDX-FileCopyrightText: (C) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Math-fidelity cost of matmul work (MVMULs) on the Tensix FPU.

The FPU's multipliers take a reduced-precision slice of each operand per pass, and math fidelity sets how
many passes they make over the same tiles: LoFi 1, HiFi2 2, HiFi3 3, HiFi4 4 (tt-llk ``llk_math_matmul.h``:
``inner_loops = high_fidelity ? math_fidelity : 1``). Only matmul, conv and SDPA MACs are costed here:
their Polaris 'mac' count is MVMUL work. Eltwise multiplies, reductions and norms also make fidelity
passes in tt-metal, but their descriptors and pipe rates do not yet model FPU work, so they keep their
existing cost.

Each op keeps its existing cost (instruction rate x DG_COMPUTE_UTIL_CONSTANT); its MACs are charged once
per pass. They run at the matrix pipe's LoFi rate (ComputePipeModel.macs_per_cycle_lofi: 2048 per Tensix
core, one MVMUL of 8x16x16 per cycle, whatever the data format) when the arch declares it, rather than the
per-precision 'mac' rate, whose bf16/fp16 entries (512) are that rate at HiFi4 and would charge fidelity
twice. At the default precision (int8, 2048) every op costs at LoFi exactly what it did before.

Only Wormhole and Blackhole devices are costed by fidelity (ttsim/utils/math_fidelity.FIDELITY_ARCHS, read
from the backend's SimConfig.devname). On any other arch, including ones added later, every op keeps exactly
its existing cost: no fidelity, no LoFi MAC rate, and no default arch to fall back to.

Which fidelity an op runs at follows tt-metal (ttsim/utils/math_fidelity.py): a TTNN-shim op carries the
inputs on ``SimOp.fidelity_inputs`` and is resolved here with this device's arch. Matmuls and convs that
did not come through the shim use their attrs, else ttsim's documented default (LoFi,
ttsim/front/ttnn/config.py), which is also the cost they always had.

Hardware captures are used only to validate the model; no constant or rule here is derived from them.
Nothing here writes to an op, so ``attrs['math_fidelity']`` (an operator-LUT key field) is never changed.
"""

from typing import Any, Optional

from ttsim.utils.math_fidelity import (PHASES, FidelityInputs, fidelity_arch, fidelity_name, ttnn_op_fidelity,
                                       warn_once)

#: Ops whose 'mac' instructions are MVMULs. Outside the TTNN shim the matmul types fall back to their
#: attrs, then DEFAULT_FIDELITY; an SDPA from outside the shim keeps its existing cost.
MATMUL_OPTYPES = frozenset({'matmul', 'gemm', 'conv', 'convtranspose'})
FIDELITY_OPTYPES = MATMUL_OPTYPES | {'scaleddotproductattention'}

#: Fidelity assumed for a matmul/conv that records none outside the TTNN shim: ttsim's documented
#: ComputeKernelConfig default (ttsim/front/ttnn/config.py).
DEFAULT_FIDELITY = 'lofi'


def _optype(op: Any) -> str:
    return str(getattr(op, 'optype', '')).lower()


def op_math_fidelity(op: Any, arch: Any) -> Optional[str]:
    """Fidelity ``op``'s MACs run at on a device of ``arch`` (SimConfig.devname), or None when none is
    modelled: an op type other than FIDELITY_OPTYPES, or an arch other than Wormhole and Blackhole.

    A TTNN-shim op is resolved from ``op.fidelity_inputs``. A matmul/conv from elsewhere uses, first match
    wins, ``attrs['math_fidelity']``, ``attrs['compute_kernel_config']``, then DEFAULT_FIDELITY.
    """
    op_t = _optype(op)
    if op_t not in FIDELITY_OPTYPES or fidelity_arch(arch) is None:
        return None
    inputs = getattr(op, 'fidelity_inputs', None)
    if isinstance(inputs, FidelityInputs):      # not a test double's stand-in attribute
        return ttnn_op_fidelity(op_t, inputs, arch)
    if op_t not in MATMUL_OPTYPES:
        return None
    attrs = getattr(op, 'attrs', None)
    attrs = attrs if isinstance(attrs, dict) else {}
    sources = (attrs.get('math_fidelity'), attrs.get('compute_kernel_config'))
    for value in sources:
        name = fidelity_name(value)
        if name is not None:
            return name
    for value in sources:
        # 'N/A' is the operator LUT's placeholder for "no fidelity recorded", not a bad value.
        if value is not None and value != 'N/A' and not (isinstance(value, str) and not value.strip()):
            warn_once(f'math fidelity: unreadable value {value!r} on {getattr(op, "optype", "?")}; '
                      f'using {DEFAULT_FIDELITY}')
            break
    return DEFAULT_FIDELITY


def op_math_fidelity_phases(op: Any, arch: Any) -> int:
    """FPU passes per tile of ``op``'s MACs on ``arch`` (1 when none are modelled)."""
    name = op_math_fidelity(op, arch)
    return 1 if name is None else PHASES[name]


def uses_lofi_mac_rate(op: Any, arch: Any) -> bool:
    """Whether ``op``'s 'mac' instructions are MVMULs whose fidelity is modelled on ``arch``: they then run at
    the pipe's format-independent LoFi rate (ComputePipeModel.macs_per_cycle_lofi), divided by the passes,
    instead of the per-precision rate, whose bf16/fp16 entries already price in HiFi4. False when no
    fidelity is modelled: an SDPA from outside the shim, or any arch other than Wormhole and Blackhole, even
    one that declares the rate."""
    return getattr(op, 'uses_compute_pipe', None) == 'matrix' and op_math_fidelity(op, arch) is not None


def fidelity_instr_counts(op: Any, instrs: dict[str, Any], arch: Any) -> dict[str, Any]:
    """``instrs`` with the MACs charged once per FPU pass on ``arch``. Equal to ``instrs`` (the same
    object) at LoFi, for ops whose fidelity is not modelled and on archs other than Wormhole and Blackhole."""
    mac = instrs.get('mac', 0)
    if not isinstance(mac, (int, float)) or isinstance(mac, bool) or not mac:
        return instrs
    phases = op_math_fidelity_phases(op, arch)
    if phases == 1:
        return instrs
    return {**instrs, 'mac': phases * mac}
