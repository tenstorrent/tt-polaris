#!/usr/bin/env python
# SPDX-FileCopyrightText: (C) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Which math fidelity tt-metal (commit 63a26a7) runs a matmul, conv or SDPA at.

Shared by the TTNN front end, which records an op's arch-independent inputs when it builds the op
(``FidelityInputs`` on ``SimOp.fidelity_inputs``), and the backend, which resolves the fidelity from
them and its own arch (``ttnn_op_fidelity``). The arch is only known to the backend: the front-end
TTNN device defaults to Wormhole when a workload does not set it, so it is never read here.

The rules are tt-metal's for Wormhole and Blackhole only (FIDELITY_ARCHS). Any other arch, including
ones added later, has no fidelity modelled and keeps its existing cost; there is no default arch.

Fidelity sets how many passes the FPU makes over each tile: LoFi 1, HiFi2 2, HiFi3 3, HiFi4 4
(tt-llk ``llk_math_matmul.h``: ``inner_loops = high_fidelity ? math_fidelity : 1``).
"""

from dataclasses import dataclass
from typing import Any, Optional

from loguru import logger

#: FPU passes per tile at each fidelity.
PHASES = {'lofi': 1, 'hifi2': 2, 'hifi3': 3, 'hifi4': 4}

#: FidelityInputs.kernel value for a 1x1 conv lowered to a MatMul (conv's default, not matmul's).
CONV_1X1 = 'conv_1x1'

#: Backend arch package names (SimConfig.devname, compared as Device._is_wormhole / _is_blackhole do)
#: whose fidelity rules and rates are modelled. Every other arch keeps its existing cost.
FIDELITY_ARCHS = frozenset({'wormhole', 'blackhole'})

_BLOCK_FLOAT = frozenset({'BFLOAT8_B', 'BFLOAT4_B'})
_warned: set[str] = set()


def fidelity_arch(devname: Any) -> Optional[str]:
    """'wormhole' or 'blackhole' for a device whose fidelity is modelled, else None (no fallback arch)."""
    name = str(devname or '').lower()
    return name if name in FIDELITY_ARCHS else None


def warn_once(msg: str) -> None:
    if msg not in _warned:
        _warned.add(msg)
        logger.warning(msg)


def fidelity_name(value: Any) -> Optional[str]:
    """Lower-case fidelity name from a string ('HiFi2'), an enum (MathFidelity.HiFi2), a ComputeKernelConfig
    carrying ``.math_fidelity`` or a dict with a 'math_fidelity' key; None if it names no known fidelity."""
    if value is None:
        return None
    if isinstance(value, dict):
        value = value.get('math_fidelity')
    elif not isinstance(value, str):
        # One level only: a config holds an enum, an enum has a name. Not recursive, so an object that
        # answers every attribute (a unittest Mock) ends here as "not a fidelity" instead of looping.
        inner = getattr(value, 'math_fidelity', None)
        if inner is not None:
            value = inner
    if value is not None and not isinstance(value, str):
        value = getattr(value, 'name', None)
    if not isinstance(value, str):
        return None
    value = value.split('.')[-1].strip().lower()
    return value if value in PHASES else None


def caller_fidelity(config: Any, optype: str) -> Optional[str]:
    """The fidelity a caller's compute kernel config asks for; None (with a warning) if it is unreadable."""
    if config is None:
        return None
    name = fidelity_name(config)
    if name is None:
        warn_once(f'math fidelity: unreadable compute kernel config {config!r} on {optype}; '
                  f"using the op's default fidelity")
    return name


@dataclass(frozen=True)
class FidelityInputs:
    """What a TTNN op's fidelity depends on, apart from the device arch; fixed when the op is built, so a
    config the caller changes afterwards does not move it.

    ``config``: the fidelity the caller's compute kernel config asks for, or None. ``dtypes``: TT dtype
    names of the tensor inputs in order ('BFLOAT16', 'BFLOAT8_B', ...). ``kernel``: CONV_1X1 for a 1x1 conv
    lowered to a matmul. ``program_config`` / ``core_grid``: whether the call passed one.
    """
    config: Optional[str] = None
    dtypes: tuple[Optional[str], ...] = ()
    kernel: Optional[str] = None
    program_config: bool = False
    core_grid: bool = False


def ttnn_op_fidelity(optype: str, inputs: FidelityInputs, arch: Any) -> Optional[str]:
    """Fidelity tt-metal runs ``optype``'s MVMULs at on the backend arch ``arch`` ('Wormhole' or
    'Blackhole'), or None for any other arch and for an op type whose fidelity is not modelled. Paths are
    under ttnn/cpp/ttnn/operations/."""
    tt_arch = fidelity_arch(arch)
    if tt_arch is None:
        return None
    wh = tt_arch == 'wormhole'
    dts = [d.upper() if isinstance(d, str) else None for d in inputs.dtypes]
    a = dts[0] if dts else None
    b = dts[1] if len(dts) > 1 else a
    fp32_pair = a == 'FLOAT32' and b == 'FLOAT32'
    op = optype.lower()

    if op in ('conv', 'convtranspose') or (op == 'matmul' and inputs.kernel == CONV_1X1):
        # conv2d/conv2d_utils.cpp:620-631 get_conv_default_compute_kernel_config; conv2d.cpp:356-367 passes
        # the resolved config on to the matmul a 1x1 conv lowers to.
        default = 'hifi3' if (wh and fp32_pair) else 'hifi4'
    elif op == 'matmul':
        # matmul/device/matmul_device_operation.cpp:3418-3430.
        low_precision = a in _BLOCK_FLOAT and b in _BLOCK_FLOAT
        default = 'hifi2' if not (inputs.program_config or inputs.core_grid or low_precision) else 'lofi'
        if fp32_pair:
            default = 'hifi3' if wh else 'hifi4'
    elif op == 'scaleddotproductattention':
        # transformer/sdpa (sdpa.cpp:53-54) and sdpa_decode (sdpa_decode.cpp:74-75): HiFi2.
        default = 'hifi2'
    else:
        return None
    return inputs.config or default
