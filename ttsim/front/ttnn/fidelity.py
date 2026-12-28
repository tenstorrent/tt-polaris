#!/usr/bin/env python
# SPDX-FileCopyrightText: (C) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Record on a TTNN-shim op what its math fidelity depends on (ttsim/utils/math_fidelity.py).

The backend resolves the fidelity from these inputs and its own arch (ttsim/back/math_fidelity.py).
They are kept off attrs, which key the operator LUT.
"""

from typing import Any, Optional, Sequence

from ttsim.ops.op import SimOp
from ttsim.utils.math_fidelity import FidelityInputs, caller_fidelity

from .tensor import DataType

#: Op types whose fidelity the backend costs (their 'mac' count is MVMUL work).
_RECORDED_OPTYPES = frozenset({'matmul', 'conv', 'convtranspose', 'scaleddotproductattention'})


def _tt_dtype_name(t: Any) -> Optional[str]:
    """The TT dtype name ('BFLOAT16', 'BFLOAT8_B', ...) a tensor carries on device, or None if unknown."""
    dt = getattr(t, '_ttnn_dtype', None)
    if dt is None:
        try:
            dt = DataType.from_numpy(t.dtype)
        except Exception:
            return None
    return getattr(dt, 'name', None)


def record_fidelity_inputs(opobj: SimOp, optype: str, *, config: Any, call_kwargs: dict,
                           tensors: Sequence[Any], kernel: Optional[str] = None) -> None:
    """Set ``opobj.fidelity_inputs`` for a matmul, conv or SDPA; other op types are left at None. The
    caller's config is read now, so changing it after the call does not move the op's fidelity."""
    if optype.lower() not in _RECORDED_OPTYPES:
        return
    opobj.fidelity_inputs = FidelityInputs(
        config=caller_fidelity(config, optype),
        dtypes=tuple(_tt_dtype_name(t) for t in tensors),
        kernel=kernel,
        program_config=call_kwargs.get('program_config') is not None,
        core_grid=call_kwargs.get('core_grid') is not None,
    )
