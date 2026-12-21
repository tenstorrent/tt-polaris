#!/usr/bin/env python
# SPDX-FileCopyrightText: (C) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Math-fidelity cost model for the Tensix FPU.

The FPU's multipliers take a reduced-precision slice of each operand per pass, and math fidelity sets how
many passes they make over the same tiles: LoFi 1, HiFi2 2, HiFi3 3, HiFi4 4 (tt-llk ``llk_math_matmul.h``:
``inner_loops = high_fidelity ? math_fidelity : 1``). Three kinds of FPU work make those passes: matmul
(MVMUL), elementwise multiply (ELWMUL) and SUM/AVG reductions (GAPOOL). Add and subtract (static_assert in
``llk_math_eltwise_binary.h``), MAX reductions and everything on the SFPU run once whatever the fidelity.

Each op keeps its existing cost (instruction rate x DG_COMPUTE_UTIL_CONSTANT); the part of it that is
fidelity-sensitive work is charged (passes - 1) more times at the same rate. Matmul MACs run at the matrix
pipe's LoFi rate (ComputePipeModel.macs_per_cycle_lofi: 2048 per Tensix core, one MVMUL of 8x16x16 per cycle,
whatever the data format) when the arch declares it, rather than the per-precision 'mac' rate, whose
bf16/fp16 entries (512) are that rate at HiFi4 and would charge fidelity twice. At the default precision
(int8, 2048) every op costs at LoFi exactly what it did before.

Which fidelity an op runs at follows tt-metal (commit 63a26a7), resolved by the TTNN shim when it builds
the op and stored on ``SimOp.math_fidelity``: the caller's compute kernel config where the op honours one,
otherwise the op's own default (ttnn_op_fidelity below). The shim stores None when the op's kernel makes
no fidelity-sensitive FPU call on that path (e.g. a bf16 x bf16 multiply, which runs on the SFPU).
Matmuls and convs that did not come through the shim use their compute kernel config or attrs, else ttsim's
documented default (LoFi, ttsim/front/ttnn/config.py), which is also the cost they always had.

Hardware captures are used only to validate the model; no constant or rule here is derived from them.
Nothing here writes to an op, so ``attrs['math_fidelity']`` (an operator-LUT key field) is never changed.
"""

from typing import Any, Iterable, Optional

from loguru import logger

#: FPU passes per tile at each fidelity.
PHASES = {'lofi': 1, 'hifi2': 2, 'hifi3': 3, 'hifi4': 4}

#: Ops that run a matmul whatever path they take. Outside the TTNN shim they fall back to their config,
#: their attrs, then DEFAULT_FIDELITY.
MATMUL_OPTYPES = frozenset({'matmul', 'gemm', 'conv', 'convtranspose'})

#: Fidelity assumed for a matmul/conv that records none outside the TTNN shim: ttsim's documented
#: ComputeKernelConfig default (ttsim/front/ttnn/config.py).
DEFAULT_FIDELITY = 'lofi'

#: SimOp.fidelity_kernel value for an RMSNorm (built as a LayerNormalization op).
RMS_NORM = 'rms_norm'
#: SimOp.fidelity_kernel value for a 1x1 conv lowered to a MatMul (conv's default, not matmul's).
CONV_1X1 = 'conv_1x1'

_BLOCK_FLOAT = frozenset({'BFLOAT8_B', 'BFLOAT4_B'})
_warned: set[str] = set()


def _warn_once(msg: str) -> None:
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


def _caller_fidelity(config: Any, optype: str) -> Optional[str]:
    """The fidelity a caller's compute kernel config asks for; None (with a warning) if it is unreadable."""
    if config is None:
        return None
    name = fidelity_name(config)
    if name is None:
        _warn_once(f'math fidelity: unreadable compute kernel config {config!r} on {optype}; '
                   f"using the op's default fidelity")
    return name


# --------------------------------------------------------------------------------------------------------
# Which fidelity a TTNN op runs at (tt-metal 63a26a7). Paths are under ttnn/cpp/ttnn/operations/.
# --------------------------------------------------------------------------------------------------------

def ttnn_op_fidelity(optype: str, *, arch: str, config: Any = None, dtypes: Iterable[Optional[str]] = (),
                     kernel: Optional[str] = None, program_config: Any = None, core_grid: Any = None,
                     fast_and_approximate_mode: Optional[bool] = None, reduces_hw: bool = True,
                     kernel_hw: Optional[int] = None, channels: Optional[int] = None,
                     mode: Optional[str] = None) -> Optional[str]:
    """Fidelity tt-metal runs ``optype`` at, or None when that op's kernel makes no fidelity-sensitive FPU
    call on this path.

    ``arch`` is the device's arch name ('wormhole_b0', 'blackhole'); ``dtypes`` the TT dtype names of the
    tensor inputs in order ('BFLOAT16', 'BFLOAT8_B', ...); ``config`` the compute kernel config the caller
    passed, if any. The other arguments are the call's own, for the ops whose default depends on them.
    """
    wh = 'wormhole' in arch.lower()
    dts = [d.upper() if isinstance(d, str) else None for d in dtypes]
    a = dts[0] if dts else None
    b = dts[1] if len(dts) > 1 else a
    op = optype.lower()
    wh_hifi3 = 'hifi3' if wh else 'hifi4'

    if op in ('conv', 'convtranspose') or (op == 'matmul' and kernel == CONV_1X1):
        # conv2d/conv2d_utils.cpp:620-631 get_conv_default_compute_kernel_config; conv2d.cpp:356-367 passes
        # the resolved config on to the matmul a 1x1 conv lowers to.
        default = 'hifi3' if (wh and a == 'FLOAT32' and b == 'FLOAT32') else 'hifi4'
        return _caller_fidelity(config, optype) or default
    if op == 'matmul':
        # matmul/device/matmul_device_operation.cpp:3418-3430.
        low_precision = a in _BLOCK_FLOAT and b in _BLOCK_FLOAT
        default = 'hifi2' if (program_config is None and core_grid is None and not low_precision) else 'lofi'
        if a == 'FLOAT32' and b == 'FLOAT32':
            default = wh_hifi3
        return _caller_fidelity(config, optype) or default
    if op in ('mul', 'div'):
        # binary_ng: FPU only off the SFPU path (binary_ng_device_operation.cpp:47-112 is_binary_sfpu_op),
        # always HiFi4 there; the caller cannot set it (binary_ng_program_factory.cpp:1681-1684).
        if op == 'mul':
            # eltwise/binary/binary.cpp:1739-1740: a block-float operand forces fast_and_approximate_mode.
            fast = (a in _BLOCK_FLOAT or b in _BLOCK_FLOAT) or bool(fast_and_approximate_mode)
            sfpu = not fast or (a == b and a in ('FLOAT32', 'INT32', 'UINT32', 'UINT16'))
        else:
            # FPU divide = SFPU reciprocal of b, then ELWMUL (binary_ng_utils.cpp:164-170).
            fast = bool(fast_and_approximate_mode)
            sfpu = not fast or (a == 'FLOAT32' and b == 'FLOAT32') or (a == 'INT32' and b == 'INT32')
        return None if sfpu else 'hifi4'
    if op == 'layernormalization':
        # normalization/layernorm: layernorm.cpp:15-22 (WH HiFi3, BH HiFi4), rmsnorm.cpp:16-20 (HiFi4).
        default = 'hifi4' if kernel == RMS_NORM else wh_hifi3
        return _caller_fidelity(config, optype) or default
    if op == 'softmax':
        # normalization/softmax/device/softmax_device_operation.cpp:476-526: fp32 accumulation, and with it
        # HiFi3 on Wormhole, defaults on except under a sharded program config with a non-fp32 input.
        sharded = program_config is not None and 'sharded' in type(program_config).__name__.lower()
        default = 'hifi4' if (sharded and a != 'FLOAT32') else wh_hifi3
        return _caller_fidelity(config, optype) or default
    if op in ('sum', 'mean', 'globalaveragepool'):
        # reduction/generic: reduce_op.cpp:155-160 (WH HiFi3, BH HiFi4). SUM/AVG of the H and W dims is
        # FPU reduce_tile; N/C dims are add_tiles (fast_reduce_nc), and an fp32 input reduces on the SFPU
        # (reduce_op.cpp:213-226). global_avg_pool2d is a SUM reduce over H (pool/generic/generic_pools.cpp).
        if not reduces_hw or a == 'FLOAT32':
            return None
        return _caller_fidelity(config, optype) or wh_hifi3
    if op == 'averagepool':
        # pool/generic/device/pool_multi_core_program_factory.cpp:914-921: HiFi3 on WH for a large kernel.
        # pool_utils.cpp:186-191: large = kernel_h*kernel_w > 32 rows (16 when the last channel tile is
        # half full), taken here for the whole channel count, i.e. without channel sharding.
        large = False
        if kernel_hw is not None:
            c_rem = (channels or 0) % 32
            large = kernel_hw > (16 if 0 < c_rem <= 16 else 32)
        return _caller_fidelity(config, optype) or ('hifi3' if wh and large else 'hifi4')
    if op == 'batchnormalization':
        # normalization/batch_norm: fp32 accumulation defaults on (batch_norm_utils.cpp:25-37) and selects
        # the SFPU kernel (batch_norm_program_factory.cpp:369). Only a config turning it off, with no fp32
        # tensor, runs the FPU kernel.
        if config is None or getattr(config, 'fp32_dest_acc_en', True) or 'FLOAT32' in dts:
            return None
        return _caller_fidelity(config, optype) or wh_hifi3
    if op == 'gridsample':
        # pool/grid_sample: bilinear is an AVG-pool reduce with weights (GAPOOL), HiFi4 by default
        # (grid_sample_device_operation.cpp:318-324); nearest has no compute kernel.
        if (mode or 'bilinear') != 'bilinear':
            return None
        return _caller_fidelity(config, optype) or 'hifi4'
    if op == 'scaleddotproductattention':
        # transformer/sdpa (sdpa.cpp:53-54) and sdpa_decode (sdpa_decode.cpp:74-75): HiFi2.
        return _caller_fidelity(config, optype) or 'hifi2'
    return None


# --------------------------------------------------------------------------------------------------------
# What an op's fidelity costs, in its own Polaris instructions.
# --------------------------------------------------------------------------------------------------------

def op_math_fidelity(op: Any) -> Optional[str]:
    """Fidelity ``op``'s fidelity-sensitive work runs at, or None when it has none.

    A TTNN-shim op carries it in ``op.math_fidelity``. A matmul/conv from elsewhere uses, first match wins,
    ``op.compute_kernel_config``, ``attrs['math_fidelity']``, ``attrs['compute_kernel_config']``, then
    DEFAULT_FIDELITY.
    """
    resolved = getattr(op, 'math_fidelity', None)
    if isinstance(resolved, str) and resolved in PHASES:
        return resolved
    if str(getattr(op, 'optype', '')).lower() not in MATMUL_OPTYPES:
        return None
    attrs = getattr(op, 'attrs', None)
    attrs = attrs if isinstance(attrs, dict) else {}
    sources = (getattr(op, 'compute_kernel_config', None), attrs.get('math_fidelity'), attrs.get('compute_kernel_config'))
    for value in sources:
        name = fidelity_name(value)
        if name is not None:
            return name
    for value in sources:
        # 'N/A' is the operator LUT's placeholder for "no fidelity recorded", not a bad value.
        if value is not None and value != 'N/A' and not (isinstance(value, str) and not value.strip()):
            _warn_once(f'math fidelity: unreadable value {value!r} on {getattr(op, "optype", "?")}; '
                       f'using {DEFAULT_FIDELITY}')
            break
    return DEFAULT_FIDELITY


def op_math_fidelity_phases(op: Any) -> int:
    """FPU passes per tile of ``op``'s fidelity-sensitive work (1 when it has none)."""
    name = op_math_fidelity(op)
    return 1 if name is None else PHASES[name]


def fidelity_work(op: Any, instrs: dict[str, Any]) -> dict[str, float]:
    """The fidelity-sensitive part of ``op``'s instruction counts, keyed by the instruction whose rate
    it is charged at. Each entry is the count of FPU multiplies / SUM-reductions in the op's tt-metal
    kernel, expressed in the op's Polaris instructions (ttsim/ops/desc)."""
    def n(instr: str) -> float:
        v = instrs.get(instr, 0)
        return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else 0.0

    op_t = str(getattr(op, 'optype', '')).lower()
    if op_t in MATMUL_OPTYPES or op_t == 'scaleddotproductattention':
        # MVMULs. SDPA's 'mac' is its QK^T and PV matmuls; its exp is SFPU.
        return {'mac': n('mac')}
    if op_t == 'mul':
        return {'mul': n('mul')}
    if op_t == 'div':
        # FPU divide: SFPU reciprocal, then one ELWMUL per element.
        return {'mul': n('div')}
    if op_t == 'layernormalization':
        # ln_sinf counts N 'mac' (gamma), 2N 'mul' (square, normalise) and 2N+R 'add'. tt-metal
        # layernorm.cpp: 2 SUM reduces (mean, variance), 2 ELWMUL and the gamma ELWMUL per element; RMSNorm
        # has no mean pass, so 1 SUM reduce.
        elems = n('mac')
        reduces = elems if getattr(op, 'fidelity_kernel', None) == RMS_NORM else 2 * elems
        return {'add': reduces, 'mul': n('mul'), 'mac': elems}
    if op_t == 'softmax':
        # softmax.cpp: one SUM reduce and one mul_bcast_cols (by 1/sum) per element. Polaris counts those as
        # its 'add' and 'div'; the multiply is charged at the 'mul' rate.
        return {'add': n('add'), 'mul': n('div')}
    if op_t in ('sum', 'mean', 'averagepool', 'globalaveragepool'):
        # One SUM/AVG reduce per input element; the 'div' of a mean is an SFPU scale.
        return {'add': n('add')}
    if op_t == 'batchnormalization':
        # FPU kernel (batch_norm_kernel.cpp:65-86): ELWMUL by rstd and by weight per element.
        return {'mac': n('mac'), 'mul': n('mac')}
    if op_t == 'gridsample':
        # Bilinear: a weighted AVG-pool reduce of the 4 neighbours (compute_pool_2d.cpp).
        return {'mul': n('mul'), 'add': n('add')}
    return {}


def uses_lofi_mac_rate(op: Any) -> bool:
    """Whether ``op``'s 'mac' instructions are MVMULs whose fidelity is modelled here: they then run at the
    pipe's format-independent LoFi rate (ComputePipeModel.macs_per_cycle_lofi), divided by the passes, instead
    of the per-precision rate, whose bf16/fp16 entries already price in HiFi4."""
    op_t = str(getattr(op, 'optype', '')).lower()
    return getattr(op, 'uses_compute_pipe', None) == 'matrix' and (
        op_t in MATMUL_OPTYPES or op_t == 'scaleddotproductattention')


def fidelity_instr_counts(op: Any, instrs: dict[str, Any]) -> dict[str, Any]:
    """``instrs`` with each fidelity-sensitive count charged once per FPU pass. Equal to ``instrs`` at LoFi
    and for ops with no fidelity-sensitive work."""
    phases = op_math_fidelity_phases(op)
    if phases == 1:
        return instrs
    counts = dict(instrs)
    for instr, work in fidelity_work(op, instrs).items():
        if work:
            counts[instr] = counts.get(instr, 0) + (phases - 1) * work
    return counts
