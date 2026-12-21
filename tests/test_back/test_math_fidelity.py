# SPDX-FileCopyrightText: (C) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Analytical compute cost follows math fidelity (ttsim/back/math_fidelity.py, Device.execute_op).

Every instruction keeps its existing rate (peak * DG_COMPUTE_UTIL_CONSTANT). The part of an op that is
fidelity-sensitive FPU work (matmul MACs, eltwise multiplies, SUM reductions) is charged once per pass, so
LoFi costs exactly what it always did and HiFi2/HiFi3/HiFi4 charge that work 2x/3x/4x. Which fidelity a
TTNN op runs at follows tt-metal's own rules for that op, resolved by the shim when it builds the op.
"""

import math
from types import SimpleNamespace
from typing import Any

import pytest

import ttsim.front.ttnn as ttnn
from ttsim.back.device import Device, _group_util_factor
from ttsim.back.math_fidelity import (CONV_1X1, RMS_NORM, fidelity_name, op_math_fidelity,
                                      op_math_fidelity_phases, ttnn_op_fidelity)
from ttsim.config import get_arspec_from_yaml
from ttsim.front.ttnn.config import WormholeComputeKernelConfig
from ttsim.front.ttnn.device import close_device, open_device, set_default_device
from ttsim.front.ttnn.op import MathFidelity
from ttsim.front.ttnn.tensor import DataType, Layout, Tensor

FLAT = Device.DG_COMPUTE_UTIL_CONSTANT
WH, BH = 'WORMHOLE_B0', 'BLACKHOLE'


class SoftmaxShardedMultiCoreProgramConfig:
    """Stands in for tt-metal's sharded softmax program config, which the shim has no class for."""


def _ckc(mf, fp32_dest_acc_en=False):
    return WormholeComputeKernelConfig(math_fidelity=getattr(MathFidelity, mf), fp32_dest_acc_en=fp32_dest_acc_en)


class _IPGroup:
    def __init__(self, iptype):
        self.iptype = iptype


class _SimConfig:
    """Minimal sim config for Device.execute_op / get_exec_stats. ``peak_ipc`` is the per-device rate:
    a number, or a callable like PackageInstanceModel.peak_ipc."""

    def __init__(self, peak_ipc=128.0, freq_mhz=1000):
        self._peak_ipc = peak_ipc
        self._freq_mhz = freq_mhz
        self.devname = 'TestArch'
        self.name = 'test_device'
        self.ipgroups = [_IPGroup('compute'), _IPGroup('memory')]

    def frequency(self, pipe, units='MHz'):
        return self._freq_mhz

    def mem_frequency(self, units='MHz'):
        return self._freq_mhz

    def ramp_penalty(self):
        return 0

    def peak_bandwidth_per_cycle(self):
        return 1e9     # memory never binds in these tests

    def mem_size(self, units='GB'):
        return 32.0

    def peak_bandwidth(self, freq_units='GHz'):
        return 1000.0

    def peak_flops(self, pipe, instr, precision, mul_factor=1):
        return 100.0

    def peak_ipc(self, pipe, instr, precision):
        return self._peak_ipc(pipe, instr, precision) if callable(self._peak_ipc) else self._peak_ipc


def _op(optype='MatMul', attrs=None, instrs=None, pipe='matrix', name='op1', ckc=None, precision='int8',
        mf=None, kernel=None):
    return SimpleNamespace(
        name=name, optype=optype, attrs={} if attrs is None else attrs, compute_kernel_config=ckc,
        math_fidelity=mf, fidelity_kernel=kernel,
        uses_compute_pipe=pipe, precision=precision, removed_in_optimization=False,
        fused_in_optimization=False, fused_with_op=None, fused_op_cycles=None, repeat_count=1, exec_stats={},
        perf_stats={'instrs': instrs or {'mac': 128 * 6000}, 'inBytes': 64, 'outBytes': 64,
                    'inParamCount': 0, 'inActCount': 0, 'outActCount': 0},
    )


def _old(instr_count, peak_ipc=128.0):
    """The cost every instruction had before math fidelity: peak * DG_COMPUTE_UTIL_CONSTANT."""
    return math.ceil(instr_count / (peak_ipc * FLAT))


def _cycles(op, peak_ipc=128.0):
    Device(_SimConfig(peak_ipc=peak_ipc)).execute_op(op)
    return op.compute_cycles


# ---- reading a fidelity ----------------------------------------------------------------------------
@pytest.mark.unit
@pytest.mark.parametrize('value, name', [
    ('HiFi2', 'hifi2'), (MathFidelity.HiFi3, 'hifi3'), (_ckc('HiFi4'), 'hifi4'), ({'math_fidelity': 'LoFi'}, 'lofi'),
    ('MathFidelity.HiFi2', 'hifi2'), ('N/A', None), ('', None), (None, None), (4, None),
])
def test_fidelity_name(value, name):
    assert fidelity_name(value) == name


@pytest.mark.unit
@pytest.mark.parametrize('kw, phases', [
    ({'ckc': _ckc('HiFi4')}, 4),                                          # SimOp field
    ({'attrs': {'math_fidelity': 'HiFi2'}}, 2),                           # ttnn.linear / 1x1 conv attrs
    ({'attrs': {'compute_kernel_config': _ckc('HiFi4')}}, 4),             # ttnn.matmul kwargs as attrs
    ({'ckc': _ckc('HiFi2'), 'attrs': {'math_fidelity': 'HiFi4'}}, 2),     # the SimOp field wins
    ({}, 1),                                                              # none recorded: LoFi
    ({'attrs': {'math_fidelity': 'N/A'}}, 1),                             # the LUT's placeholder: LoFi
    ({'mf': 'hifi3', 'ckc': _ckc('HiFi4')}, 3),                           # the shim's resolution wins
])
def test_matmul_fidelity_outside_the_shim(kw, phases):
    assert op_math_fidelity_phases(_op('MatMul', **kw)) == phases


@pytest.mark.unit
@pytest.mark.parametrize('optype', ['LayerNormalization', 'Softmax', 'Mul', 'Add', 'Untilize'])
def test_other_ops_run_at_the_fidelity_the_shim_resolved_and_only_that(optype):
    assert op_math_fidelity_phases(_op(optype, {'math_fidelity': 'HiFi4'}, ckc=_ckc('HiFi4'))) == 1
    assert op_math_fidelity_phases(_op(optype, mf='hifi4')) == 4


@pytest.mark.unit
def test_an_object_that_answers_every_attribute_is_not_a_fidelity():
    # Regression: a unittest Mock never runs out of attributes; reading it must not recurse.
    from unittest.mock import Mock
    assert op_math_fidelity_phases(_op('MatMul', ckc=Mock())) == 1


@pytest.mark.unit
def test_reading_fidelity_leaves_attrs_untouched():
    # attrs['math_fidelity'] is a LUT key field: costing must never add or rewrite it.
    op = _op('MatMul', {'compute_kernel_config': _ckc('HiFi2')}, ckc=_ckc('HiFi2'))
    _cycles(op)
    assert 'math_fidelity' not in op.attrs


# ---- tt-metal's per-op fidelity rules --------------------------------------------------------------
@pytest.mark.unit
@pytest.mark.parametrize('arch, dtypes, kw, expected', [
    (BH, ['BFLOAT16', 'BFLOAT8_B'], {}, 'hifi2'),                         # no program config, grid, block pair
    (BH, ['BFLOAT16', 'BFLOAT8_B'], {'program_config': object()}, 'lofi'),
    (BH, ['BFLOAT16', 'BFLOAT8_B'], {'core_grid': (8, 8)}, 'lofi'),
    (BH, ['BFLOAT8_B', 'BFLOAT4_B'], {}, 'lofi'),                         # both block-float
    (WH, ['FLOAT32', 'FLOAT32'], {}, 'hifi3'),                            # fp32 pair: HiFi3 on WH
    (BH, ['FLOAT32', 'FLOAT32'], {}, 'hifi4'),
    (BH, ['BFLOAT16', 'BFLOAT8_B'], {'config': _ckc('HiFi4'), 'program_config': object()}, 'hifi4'),
])
def test_matmul_rule(arch, dtypes, kw, expected):
    assert ttnn_op_fidelity('MatMul', arch=arch, dtypes=dtypes, **kw) == expected


@pytest.mark.unit
@pytest.mark.parametrize('optype, arch, dtypes, kw, expected', [
    ('Conv', BH, ['BFLOAT16', 'BFLOAT8_B'], {}, 'hifi4'),
    ('Conv', WH, ['FLOAT32', 'FLOAT32'], {}, 'hifi3'),
    ('ConvTranspose', BH, ['BFLOAT16', 'BFLOAT8_B'], {}, 'hifi4'),
    ('MatMul', BH, ['BFLOAT16', 'BFLOAT8_B'], {'kernel': CONV_1X1}, 'hifi4'),   # 1x1 conv: conv's default
    ('Conv', BH, ['BFLOAT16', 'BFLOAT8_B'], {'config': _ckc('LoFi')}, 'lofi'),
])
def test_conv_rule(optype, arch, dtypes, kw, expected):
    assert ttnn_op_fidelity(optype, arch=arch, dtypes=dtypes, **kw) == expected


@pytest.mark.unit
@pytest.mark.parametrize('optype, dtypes, fast, expected', [
    ('Mul', ['BFLOAT16', 'BFLOAT16'], None, None),          # SFPU multiply: no fidelity passes
    ('Mul', ['BFLOAT16', 'BFLOAT8_B'], None, 'hifi4'),      # a block-float operand forces the FPU
    ('Mul', ['BFLOAT8_B'], False, 'hifi4'),                 # ... even against fast=False (tensor * scalar)
    ('Mul', ['BFLOAT16', 'BFLOAT16'], True, 'hifi4'),
    ('Mul', ['FLOAT32', 'FLOAT32'], True, None),
    ('Div', ['BFLOAT16', 'BFLOAT8_B'], None, None),
    ('Div', ['BFLOAT16', 'BFLOAT16'], True, 'hifi4'),
    ('Div', ['FLOAT32', 'FLOAT32'], True, None),
    ('Add', ['BFLOAT8_B', 'BFLOAT8_B'], True, None),        # add never makes fidelity passes
])
def test_binary_rule(optype, dtypes, fast, expected):
    # binary_ng ignores any caller fidelity: always HiFi4 on its FPU path
    got = ttnn_op_fidelity(optype, arch=BH, dtypes=dtypes, fast_and_approximate_mode=fast, config=_ckc('LoFi'))
    assert got == expected


@pytest.mark.unit
@pytest.mark.parametrize('optype, arch, kw, expected', [
    ('LayerNormalization', WH, {}, 'hifi3'),
    ('LayerNormalization', BH, {}, 'hifi4'),
    ('LayerNormalization', WH, {'kernel': RMS_NORM}, 'hifi4'),
    ('LayerNormalization', WH, {'config': _ckc('HiFi2')}, 'hifi2'),
    ('Softmax', WH, {}, 'hifi3'),
    ('Softmax', BH, {}, 'hifi4'),
    ('Softmax', WH, {'program_config': SoftmaxShardedMultiCoreProgramConfig()}, 'hifi4'),
    ('Sum', WH, {}, 'hifi3'),
    ('Mean', BH, {}, 'hifi4'),
    ('Sum', WH, {'reduces_hw': False}, None),               # N/C reduction: add_tiles, not reduce_tile
    ('Sum', WH, {'dtypes': ['FLOAT32']}, None),             # fp32 reduces on the SFPU
    ('GlobalAveragePool', WH, {}, 'hifi3'),
    ('AveragePool', WH, {'kernel_hw': 9, 'channels': 64}, 'hifi4'),
    ('AveragePool', WH, {'kernel_hw': 49, 'channels': 64}, 'hifi3'),   # large kernel on WH
    ('AveragePool', BH, {'kernel_hw': 49, 'channels': 64}, 'hifi4'),
    ('BatchNormalization', WH, {}, None),                   # fp32 accumulation default: SFPU kernel
    ('BatchNormalization', WH, {'config': _ckc('HiFi2', fp32_dest_acc_en=False)}, 'hifi2'),
    ('BatchNormalization', WH, {'config': _ckc('HiFi2', fp32_dest_acc_en=True)}, None),
    ('GridSample', BH, {}, 'hifi4'),
    ('GridSample', BH, {'mode': 'nearest'}, None),
    ('ScaledDotProductAttention', BH, {}, 'hifi2'),
    ('ScaledDotProductAttention', BH, {'config': _ckc('HiFi4')}, 'hifi4'),
    ('Exp', BH, {}, None),
    ('Untilize', BH, {}, None),
])
def test_other_op_rules(optype, arch, kw, expected):
    kw.setdefault('dtypes', ['BFLOAT16'])
    assert ttnn_op_fidelity(optype, arch=arch, **kw) == expected


@pytest.mark.unit
def test_an_unreadable_fidelity_outside_the_shim_warns_and_runs_at_lofi(monkeypatch):
    # Capture at the module's logger: other tests may disable or re-sink loguru.
    import ttsim.back.math_fidelity as mf
    seen: list[str] = []
    monkeypatch.setattr(mf, 'logger', SimpleNamespace(warning=seen.append))
    monkeypatch.setattr(mf, '_warned', set())
    assert op_math_fidelity(_op('MatMul', {'math_fidelity': 'HiFi5'})) == 'lofi'
    assert op_math_fidelity(_op('MatMul', {'math_fidelity': 'HiFi5'})) == 'lofi'         # warned once
    assert op_math_fidelity(_op('MatMul', {'math_fidelity': 'N/A'})) == 'lofi'           # placeholder: silent
    assert sum("unreadable value 'HiFi5'" in s for s in seen) == 1
    assert not any("'N/A'" in s for s in seen)


@pytest.mark.unit
def test_an_unreadable_config_falls_back_to_the_op_default():
    assert ttnn_op_fidelity('MatMul', arch=BH, dtypes=['BFLOAT16', 'BFLOAT16'], config=object()) == 'hifi2'


# ---- the TTNN shim resolves it when building the op -----------------------------------------------
@pytest.fixture(params=['blackhole', 'wormhole_b0'])
def device(request):
    dev = open_device()
    dev.set_arch(request.param)
    set_default_device(dev)
    dev.compute_with_storage_grid_size(12, 10) if request.param == 'blackhole' else None
    yield dev
    close_device(dev)


@pytest.fixture
def bh_device():
    dev = open_device()
    dev.set_arch('blackhole')
    set_default_device(dev)
    dev.compute_with_storage_grid_size(12, 10)
    yield dev
    close_device(dev)


def _new_ops(dev, before, optype):
    return [o for o in list(dev.ops.values())[before:] if o.optype == optype]


def _tt(dev, shape, dtype=DataType.BFLOAT16):
    return Tensor(shape=shape, dtype=dtype, device=dev, layout=Layout.TILE_LAYOUT)


@pytest.mark.unit
@pytest.mark.parametrize('kernel, padding, optype', [((3, 3), (1, 1), 'Conv'), ((1, 1), (0, 0), 'MatMul')])
@pytest.mark.parametrize('config, expected', [('HiFi2', 'hifi2'), (None, 'hifi4')])
def test_conv2d_fidelity_survives_its_preprocessor(bh_device, kernel, padding, optype, config, expected):
    # conv2d_pp rebuilds the conv's kwargs and drops compute_config; the op still runs at it, and at
    # conv's own default (HiFi4) without one, the 1x1 conv lowered to a matmul included.
    x = Tensor(shape=[1, 64, 32, 32], dtype=DataType.BFLOAT8_B, device=bh_device)
    w = Tensor(shape=[128, 64, *kernel], dtype=DataType.BFLOAT8_B, device=bh_device)
    b = Tensor(shape=[128], dtype=DataType.BFLOAT8_B, device=bh_device)
    no_shard: Any = None        # let the shim pick the sharding, as the other conv shim tests do
    before = len(bh_device.ops)
    ttnn.conv2d(input_tensor=x, weight_tensor=w, bias_tensor=b, in_channels=64, out_channels=128,
                batch_size=1, input_height=32, input_width=32, kernel_size=kernel, stride=(1, 1),
                padding=padding, dilation=(1, 1), groups=1, device=bh_device,
                conv_config=ttnn.Conv2dConfig(weights_dtype=DataType.BFLOAT8_B, shard_layout=no_shard),
                compute_config=_ckc(config) if config else None)
    (op,) = _new_ops(bh_device, before, optype)
    assert op_math_fidelity(op) == expected
    if optype == 'Conv':
        assert 'math_fidelity' not in op.attrs and 'compute_config' not in op.attrs   # LUT key unchanged


@pytest.mark.unit
def test_matmul_and_linear(bh_device):
    a = _tt(bh_device, [1, 1, 32, 64])
    w = _tt(bh_device, [1, 1, 64, 128], DataType.BFLOAT8_B)
    before = len(bh_device.ops)
    ttnn.matmul(a, w, compute_kernel_config=_ckc('HiFi4'))
    ttnn.linear(a, w, compute_kernel_config=_ckc('HiFi3'))
    ttnn.matmul(a, w)                                   # tt-metal default: HiFi2
    ttnn.matmul(a, w, core_grid=ttnn.CoreGrid(y=4, x=4))  # with a core grid: LoFi
    got = [op_math_fidelity(o) for o in _new_ops(bh_device, before, 'MatMul')]
    assert got == ['hifi4', 'hifi3', 'hifi2', 'lofi']


@pytest.mark.unit
def test_multiply_runs_on_the_fpu_only_with_a_block_float_operand(bh_device):
    a, b = _tt(bh_device, [1, 1, 32, 64]), _tt(bh_device, [1, 1, 32, 64])
    q = _tt(bh_device, [1, 1, 32, 64], DataType.BFLOAT8_B)
    before = len(bh_device.ops)
    ttnn.multiply(a, b)
    ttnn.multiply(a, q)
    assert [o.math_fidelity for o in _new_ops(bh_device, before, 'Mul')] == [None, 'hifi4']


@pytest.mark.unit
def test_layer_norm_and_rms_norm(device):
    x, g = _tt(device, [1, 1, 32, 256]), _tt(device, [1, 1, 1, 256])
    before = len(device.ops)
    ttnn.layer_norm(x, weight=g)
    ttnn.rms_norm(x, weight_tensor=g)
    ln, rms = _new_ops(device, before, 'LayerNormalization')
    wh = device.architecture.name == WH
    assert (ln.math_fidelity, rms.math_fidelity) == ('hifi3' if wh else 'hifi4', 'hifi4')
    assert (ln.fidelity_kernel, rms.fidelity_kernel) == (None, RMS_NORM)
    assert '_fidelity_kernel' not in rms.attrs


@pytest.mark.unit
def test_softmax_and_sdpa(device):
    x = _tt(device, [1, 1, 32, 256])
    q, k, v = (_tt(device, [1, 8, 128, 64]) for _ in range(3))
    before = len(device.ops)
    ttnn.softmax(x, dim=-1)
    ttnn.transformer.scaled_dot_product_attention(q, k, v)
    ttnn.transformer.scaled_dot_product_attention(q, k, v, compute_kernel_config=_ckc('HiFi4'))
    (sm,) = _new_ops(device, before, 'Softmax')
    assert sm.math_fidelity == ('hifi3' if device.architecture.name == WH else 'hifi4')
    assert [o.math_fidelity for o in _new_ops(device, before, 'ScaledDotProductAttention')] == ['hifi2', 'hifi4']


@pytest.mark.unit
def test_fidelity_is_fixed_when_the_op_is_built(bh_device):
    # A config the caller changes afterwards does not move an op already built.
    a, w = _tt(bh_device, [1, 1, 32, 64]), _tt(bh_device, [1, 1, 64, 128], DataType.BFLOAT8_B)
    cfg = _ckc('HiFi2')
    before = len(bh_device.ops)
    ttnn.matmul(a, w, compute_kernel_config=cfg)
    cfg.math_fidelity = MathFidelity.HiFi4
    (op,) = _new_ops(bh_device, before, 'MatMul')
    assert op_math_fidelity(op) == 'hifi2'


# ---- compute cycles --------------------------------------------------------------------------------
@pytest.mark.unit
@pytest.mark.parametrize('optype, instrs, pipe', [
    ('MatMul', {'mac': 128 * 6000, 'add': 128 * 300}, 'matrix'),
    ('Mul', {'mul': 128 * 777}, 'vector'),
    ('LayerNormalization', {'add': 900, 'sub': 400, 'mul': 800, 'div': 20, 'rsqrt': 10, 'mac': 400}, 'vector'),
])
def test_lofi_costs_exactly_what_it_did_before(optype, instrs, pipe):
    for mf in ('lofi', None):
        op = _op(optype, instrs=instrs, pipe=pipe, mf=mf)
        assert _cycles(op) == sum(_old(n) for n in instrs.values())
        assert op._util_factor == FLAT


@pytest.mark.unit
@pytest.mark.parametrize('fidelity, phases', [('HiFi2', 2), ('HiFi3', 3), ('HiFi4', 4)])
def test_matmul_macs_cost_one_pass_per_phase(fidelity, phases):
    # bias add and a fused activation keep the existing rate; only the MACs pay per pass
    op = _op('MatMul', instrs={'mac': 128 * 6000, 'add': 128 * 300}, ckc=_ckc(fidelity))
    assert _cycles(op) == _old(phases * 128 * 6000) + _old(128 * 300)


@pytest.mark.unit
@pytest.mark.parametrize('optype, kernel, instrs, extra', [
    # extra = the sensitive work charged (passes - 1) more times, by instruction
    ('Mul', None, {'mul': 6000}, {'mul': 6000}),
    ('Div', None, {'div': 6000}, {'mul': 6000}),               # SFPU reciprocal + one ELWMUL
    ('LayerNormalization', None, {'add': 2 * 400 + 8, 'sub': 400, 'mul': 800, 'div': 16, 'rsqrt': 8, 'mac': 400},
     {'add': 800, 'mul': 800, 'mac': 400}),                    # 2 reduces, square, normalise, gamma
    ('LayerNormalization', RMS_NORM, {'add': 2 * 400 + 8, 'sub': 400, 'mul': 800, 'div': 16, 'rsqrt': 8, 'mac': 400},
     {'add': 400, 'mul': 800, 'mac': 400}),                    # RMSNorm: one reduce
    ('Softmax', None, {'cmp': 500, 'sub': 500, 'exp': 500, 'add': 500, 'div': 500},
     {'add': 500, 'mul': 500}),                                # SUM reduce + multiply by 1/sum
    ('Sum', None, {'add': 6000}, {'add': 6000}),
    ('Mean', None, {'add': 6000, 'div': 60}, {'add': 6000}),
    ('AveragePool', None, {'add': 6000, 'div': 60, 'mov': 60}, {'add': 6000}),
    ('GlobalAveragePool', None, {'add': 6000, 'div': 60, 'mov': 60}, {'add': 6000}),
    ('BatchNormalization', None, {'add': 6001, 'mac': 6000, 'rsqrt': 1, 'sub': 1, 'mul': 1},
     {'mac': 6000, 'mul': 6000}),
    ('GridSample', None, {'mul': 4000, 'add': 3000}, {'mul': 4000, 'add': 3000}),
    ('ScaledDotProductAttention', None, {'mac': 6000, 'exp': 60}, {'mac': 6000}),
    ('RotaryEmbeddingLlama', None, {'mov': 6000}, {}),        # Polaris models no multiply work for it
])
@pytest.mark.parametrize('mf, phases', [('hifi2', 2), ('hifi4', 4)])
def test_fidelity_sensitive_work_pays_per_pass(optype, kernel, instrs, extra, mf, phases):
    op = _op(optype, instrs=instrs, pipe='vector', mf=mf, kernel=kernel)
    costed = dict(instrs)
    for instr, work in extra.items():
        costed[instr] = costed.get(instr, 0) + (phases - 1) * work
    assert _cycles(op) == sum(_old(n) for n in costed.values())


@pytest.mark.unit
def test_an_op_with_no_fidelity_sensitive_path_is_unchanged():
    # e.g. a bf16 x bf16 multiply: the shim resolves None and the SFPU cost stays as it was.
    op = _op('Mul', instrs={'mul': 6000}, pipe='vector', mf=None)
    assert _cycles(op) == _old(6000)


ARCH_CONFIGS = [('config/tt_wh.yaml', 'n150'), ('config/tt_bh.yaml', 'p100a'),
                ('config/tt_wh_llama3.yaml', 'n150'), ('config/tt_bh_llama3.yaml', 'p100a')]


class _RealSimConfig(_SimConfig):
    """_SimConfig with a real arch instance's compute rates."""

    def __init__(self, pkg):
        super().__init__(peak_ipc=pkg.peak_ipc)
        self.lofi_mac_ipc = pkg.lofi_mac_ipc


def _real_cycles(op, pkg):
    Device(_RealSimConfig(pkg)).execute_op(op)
    return op.compute_cycles


@pytest.mark.unit
@pytest.mark.parametrize('yaml_path, name', ARCH_CONFIGS)
def test_arch_configs_declare_the_lofi_mac_rate(yaml_path, name):
    pkg = get_arspec_from_yaml(yaml_path)[1][name]
    # one MVMUL (8x16x16) per cycle per core, as the int8/fp8 'mac' entries already say
    assert pkg.lofi_mac_ipc('matrix') == 2048 * pkg.compute_units() == pkg.peak_ipc('matrix', 'mac', 'int8')


@pytest.mark.unit
@pytest.mark.parametrize('yaml_path, name', ARCH_CONFIGS)
@pytest.mark.parametrize('precision', ['int8', 'fp8', 'bf16', 'fp16'])
def test_matmul_rate_is_the_same_for_every_format_and_fidelity_divides_it(yaml_path, name, precision):
    pkg = get_arspec_from_yaml(yaml_path)[1][name]
    n = 32 ** 3 * pkg.compute_units() * 300
    cycles = {mf: _real_cycles(_op('MatMul', instrs={'mac': n}, mf=mf, precision=precision), pkg)
              for mf in ('lofi', 'hifi2', 'hifi3', 'hifi4')}
    # LoFi: what an int8 matmul always cost, whatever the format (bf16 no longer pre-charged for HiFi4)
    assert cycles['lofi'] == _old(n, pkg.peak_ipc('matrix', 'mac', 'int8'))
    for mf, phases in (('hifi2', 2), ('hifi3', 3), ('hifi4', 4)):
        assert cycles[mf] == pytest.approx(phases * cycles['lofi'], abs=1)


@pytest.mark.unit
def test_other_matrix_pipe_ops_keep_the_per_precision_rate():
    pkg = get_arspec_from_yaml('config/tt_bh.yaml')[1]['p100a']
    n = 32 ** 3 * pkg.compute_units() * 300
    op = _op('Einsum', instrs={'mac': n}, precision='bf16')
    assert _real_cycles(op, pkg) == _old(n, pkg.peak_ipc('matrix', 'mac', 'bf16'))


@pytest.mark.unit
def test_without_a_declared_lofi_rate_matmuls_use_the_per_precision_rate():
    # _SimConfig has no lofi_mac_ipc: the arch declares none
    op = _op('MatMul', instrs={'mac': 128 * 6000}, mf='hifi2', precision='bf16')
    assert _cycles(op, peak_ipc=128.0) == _old(2 * 128 * 6000, 128.0)


@pytest.mark.unit
@pytest.mark.parametrize('bad', [0, -2048, True, 2048.5, '2048', [2048]])
def test_macs_per_cycle_lofi_must_be_a_positive_integer(bad):
    from pydantic import ValidationError
    from ttsim.config.simconfig import ComputePipeModel
    pipe: dict[str, Any] = dict(name='matrix', num_units=1, freq_MHz=1000,
                                instructions=[{'name': 'mac', 'tpt': {'int8': 2048}}])
    assert ComputePipeModel.model_validate({**pipe, 'macs_per_cycle_lofi': 2048}).lofi_mac_ipc() == 2048
    assert ComputePipeModel.model_validate(pipe).lofi_mac_ipc() is None
    with pytest.raises(ValidationError):
        ComputePipeModel.model_validate({**pipe, 'macs_per_cycle_lofi': bad})


# ---- pipe utilization ------------------------------------------------------------------------------
def _graph(*ops):
    by_name = {op.name: op for op in ops}
    return SimpleNamespace(get_ordered_nodes=lambda: list(by_name), get_op=by_name.__getitem__)


def _exec(*ops):
    device = Device(_SimConfig(peak_ipc=128.0))
    for op in ops:
        device.execute_op(op)
    return device.get_exec_stats(_graph(*ops), bs=1)


@pytest.mark.unit
@pytest.mark.parametrize('optype, instr, pipe', [('MatMul', 'mac', 'matrix'), ('Mul', 'mul', 'vector')])
@pytest.mark.parametrize('mf, util', [('lofi', FLAT), ('hifi2', FLAT / 2), ('hifi4', FLAT / 4)])
def test_pipe_util_reports_peak_equivalent_work(optype, instr, pipe, mf, util):
    # A compute-bound op: LoFi reports what it always did; each extra pass halves/quarters it.
    op = _op(optype, instrs={instr: 128 * 6000}, pipe=pipe, mf=mf)
    summary = _exec(op)
    assert op.exec_stats[f'{pipe}_pipe_util'] == pytest.approx(util)
    assert summary[f'tot_{pipe}_pipe_util'] == pytest.approx(util)


@pytest.mark.unit
def test_lofi_util_is_exactly_the_old_expression():
    mm = _op('MatMul', instrs={'mac': 128 * 6000}, name='mm')
    ln = _op('LayerNormalization', instrs={'mac': 128 * 600, 'mul': 128 * 1200}, pipe='vector', name='ln',
             mf='lofi')
    summary = _exec(mm, ln)
    for op, pipe in ((mm, 'matrix'), (ln, 'vector')):
        st = op.exec_stats
        assert st[f'{pipe}_pipe_util'] == st[f'{pipe}_cycles'] / st['ideal_cycles'] * FLAT
    tot_ideal = mm.exec_stats['ideal_cycles'] + ln.exec_stats['ideal_cycles']
    assert summary['tot_vector_pipe_util'] == ln.exec_stats['vector_cycles'] / tot_ideal * FLAT


@pytest.mark.unit
def test_graph_util_weights_each_op_by_its_factor():
    mm = _op('MatMul', instrs={'mac': 128 * 6000}, name='mm', mf='hifi2')
    sd = _op('ScaledDotProductAttention', {}, {'mac': 128 * 6000}, name='sd', mf='lofi')
    summary = _exec(mm, sd)
    c_mm, c_sd = mm.exec_stats['matrix_cycles'], sd.exec_stats['matrix_cycles']
    assert summary['tot_matrix_pipe_util'] == pytest.approx(
        (c_mm * mm._util_factor + c_sd * FLAT) / (c_mm + c_sd))
    assert mm._util_factor == pytest.approx(FLAT / 2)


@pytest.mark.unit
def test_fused_group_util_factor():
    assert _group_util_factor([(100, FLAT), (0, 0.1)], FLAT) == FLAT          # zero-cycle parts don't count
    assert _group_util_factor([], FLAT) == FLAT
    assert _group_util_factor([(100, FLAT), (300, FLAT / 4)], FLAT) == pytest.approx(
        (100 * FLAT + 300 * FLAT / 4) / 400)
