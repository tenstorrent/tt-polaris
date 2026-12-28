# SPDX-FileCopyrightText: (C) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Analytical compute cost follows math fidelity for matmul work (ttsim/back/math_fidelity.py,
Device.execute_op).

Every instruction keeps its existing rate (peak * DG_COMPUTE_UTIL_CONSTANT). Matmul, conv and SDPA MACs
(MVMULs) are charged once per FPU pass, so LoFi costs exactly what it always did and HiFi2/HiFi3/HiFi4
charge the MACs 2x/3x/4x. Which fidelity a TTNN op runs at follows tt-metal's rules for that op: the shim
records the arch-independent inputs when it builds the op, and the backend resolves them with its arch.
Only Wormhole and Blackhole are costed by fidelity; every other arch keeps exactly its existing cost.
Tests run on a Blackhole device unless they say otherwise.
"""

import math
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

import ttsim.front.ttnn as ttnn
from ttsim.back.device import Device
from ttsim.back.math_fidelity import op_math_fidelity, op_math_fidelity_phases
from ttsim.config import get_arspec_from_yaml
from ttsim.front.ttnn.config import WormholeComputeKernelConfig
from ttsim.front.ttnn.device import close_device, open_device, set_default_device
from ttsim.front.ttnn.op import MathFidelity
from ttsim.front.ttnn.tensor import DataType, Layout, Tensor
from ttsim.utils.math_fidelity import (CONV_1X1, FidelityInputs, caller_fidelity, fidelity_arch, fidelity_name,
                                       ttnn_op_fidelity)

FLAT = Device.DG_COMPUTE_UTIL_CONSTANT
WH, BH = 'Wormhole', 'Blackhole'        # the backend's arch package names (SimConfig.devname)
#: Archs with no fidelity modelled: other packages, future ones, front-end names, near misses, none at all.
OTHER_ARCHS = ['Grendel', 'TestArch', 'Quasar', 'WORMHOLE_B0', 'wormhole_b0', 'Blackhole2', '', None]


def _ckc(mf):
    return WormholeComputeKernelConfig(math_fidelity=getattr(MathFidelity, mf))


def _in(config=None, dtypes=('BFLOAT16', 'BFLOAT8_B'), **kw):
    return FidelityInputs(config=config, dtypes=tuple(dtypes), **kw)


class _IPGroup:
    def __init__(self, iptype):
        self.iptype = iptype


class _SimConfig:
    """Minimal sim config for Device.execute_op / get_exec_stats. ``peak_ipc`` is the per-device rate:
    a number, or a callable like PackageInstanceModel.peak_ipc."""

    def __init__(self, peak_ipc=128.0, freq_mhz=1000, devname=BH):
        self._peak_ipc = peak_ipc
        self._freq_mhz = freq_mhz
        self.devname = devname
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


def _op(optype='MatMul', attrs=None, instrs=None, pipe='matrix', name='op1', precision='int8', inputs=None):
    def fuse_op(head):
        op.fused_in_optimization, op.fused_with_op = True, head
    op = SimpleNamespace(
        name=name, optype=optype, attrs={} if attrs is None else attrs, fidelity_inputs=inputs,
        uses_compute_pipe=pipe, precision=precision, removed_in_optimization=False,
        fused_in_optimization=False, fused_with_op=None, fused_op_cycles=None, repeat_count=1, exec_stats={},
        perf_stats={'instrs': instrs or {'mac': 128 * 6000}, 'inBytes': 64, 'outBytes': 64,
                    'inParamCount': 0, 'inActCount': 0, 'outActCount': 0},
        fuse_op=fuse_op,
    )
    return op


def _old(instr_count, peak_ipc=128.0):
    """The cost every instruction had before math fidelity: peak * DG_COMPUTE_UTIL_CONSTANT."""
    return math.ceil(instr_count / (peak_ipc * FLAT))


def _cycles(op, peak_ipc=128.0, devname=BH):
    Device(_SimConfig(peak_ipc=peak_ipc, devname=devname)).execute_op(op)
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
@pytest.mark.parametrize('optype, attrs, phases', [
    ('MatMul', {'math_fidelity': 'HiFi2'}, 2),                            # ttnn.linear / 1x1 conv attrs
    ('Gemm', {'compute_kernel_config': _ckc('HiFi4')}, 4),                # ttnn.matmul kwargs as attrs
    ('Conv', {'math_fidelity': 'HiFi3', 'compute_kernel_config': _ckc('HiFi4')}, 3),
    ('MatMul', {}, 1),                                                    # none recorded: LoFi
    ('MatMul', {'math_fidelity': 'N/A'}, 1),                              # the LUT's placeholder: LoFi
    ('ScaledDotProductAttention', {'math_fidelity': 'HiFi4'}, 1),         # SDPA outside the shim: unchanged
])
def test_matmul_fidelity_outside_the_shim(optype, attrs, phases):
    assert op_math_fidelity_phases(_op(optype, attrs), BH) == phases


@pytest.mark.unit
@pytest.mark.parametrize('optype', ['LayerNormalization', 'Softmax', 'Mul', 'Sum', 'Add', 'Untilize'])
def test_other_ops_have_no_fidelity_modelled(optype):
    # Their FPU fidelity passes are out of scope until their descriptors and rates model FPU work.
    assert op_math_fidelity(_op(optype, {'math_fidelity': 'HiFi4'}, inputs=_in('hifi4')), BH) is None


@pytest.mark.unit
def test_shim_inputs_win_over_attrs():
    op = _op('MatMul', {'math_fidelity': 'HiFi4'}, inputs=_in('hifi3'))
    assert op_math_fidelity(op, BH) == 'hifi3'


@pytest.mark.unit
def test_an_object_that_answers_every_attribute_is_not_a_fidelity():
    # Regression: a unittest Mock never runs out of attributes; reading it must not recurse.
    from unittest.mock import Mock
    assert op_math_fidelity_phases(_op('MatMul', {'compute_kernel_config': Mock()}), BH) == 1


@pytest.mark.unit
def test_reading_fidelity_leaves_attrs_untouched():
    # attrs['math_fidelity'] is a LUT key field: costing must never add or rewrite it.
    op = _op('MatMul', {'compute_kernel_config': _ckc('HiFi2')}, inputs=_in('hifi2'))
    _cycles(op)
    assert 'math_fidelity' not in op.attrs


@pytest.mark.unit
def test_an_unreadable_fidelity_outside_the_shim_warns_and_runs_at_lofi(monkeypatch):
    # Capture at the module's logger: other tests may disable or re-sink loguru.
    import ttsim.utils.math_fidelity as umf
    seen: list[str] = []
    monkeypatch.setattr(umf, 'logger', SimpleNamespace(warning=seen.append))
    monkeypatch.setattr(umf, '_warned', set())
    assert op_math_fidelity(_op('MatMul', {'math_fidelity': 'HiFi5'}), BH) == 'lofi'
    assert op_math_fidelity(_op('MatMul', {'math_fidelity': 'HiFi5'}), BH) == 'lofi'      # warned once
    assert op_math_fidelity(_op('MatMul', {'math_fidelity': 'N/A'}), BH) == 'lofi'        # placeholder: silent
    assert sum("unreadable value 'HiFi5'" in s for s in seen) == 1
    assert not any("'N/A'" in s for s in seen)


@pytest.mark.unit
def test_an_unreadable_config_is_read_as_no_config(monkeypatch):
    import ttsim.utils.math_fidelity as umf
    seen: list[str] = []
    monkeypatch.setattr(umf, 'logger', SimpleNamespace(warning=seen.append))
    monkeypatch.setattr(umf, '_warned', set())
    assert caller_fidelity(object(), 'MatMul') is None
    assert caller_fidelity(_ckc('HiFi3'), 'MatMul') == 'hifi3'
    assert caller_fidelity(None, 'MatMul') is None
    assert len(seen) == 1


# ---- tt-metal's per-op fidelity rules --------------------------------------------------------------
@pytest.mark.unit
@pytest.mark.parametrize('arch, inputs, expected', [
    (BH, _in(), 'hifi2'),                                                 # no program config, grid, block pair
    (BH, _in(program_config=True), 'lofi'),
    (BH, _in(core_grid=True), 'lofi'),
    (BH, _in(dtypes=('BFLOAT8_B', 'BFLOAT4_B')), 'lofi'),                 # both block-float
    (WH, _in(dtypes=('FLOAT32', 'FLOAT32')), 'hifi3'),                    # fp32 pair: HiFi3 on Wormhole
    (BH, _in(dtypes=('FLOAT32', 'FLOAT32')), 'hifi4'),
    (BH, _in('hifi4', program_config=True), 'hifi4'),                     # the caller's config wins
])
def test_matmul_rule(arch, inputs, expected):
    assert ttnn_op_fidelity('MatMul', inputs, arch) == expected


@pytest.mark.unit
@pytest.mark.parametrize('optype, arch, inputs, expected', [
    ('Conv', BH, _in(), 'hifi4'),
    ('Conv', WH, _in(), 'hifi4'),
    ('Conv', WH, _in(dtypes=('FLOAT32', 'FLOAT32')), 'hifi3'),
    ('Conv', BH, _in(dtypes=('FLOAT32', 'FLOAT32')), 'hifi4'),
    ('ConvTranspose', BH, _in(), 'hifi4'),
    ('MatMul', BH, _in(kernel=CONV_1X1), 'hifi4'),                        # 1x1 conv: conv's default
    ('Conv', BH, _in('lofi'), 'lofi'),
    ('ScaledDotProductAttention', BH, _in(), 'hifi2'),
    ('ScaledDotProductAttention', WH, _in('hifi4'), 'hifi4'),
    ('LayerNormalization', BH, _in(), None),                              # not modelled
    ('Mul', BH, _in(), None),
])
def test_conv_and_sdpa_rules(optype, arch, inputs, expected):
    assert ttnn_op_fidelity(optype, inputs, arch) == expected


# ---- only Wormhole and Blackhole are modelled -----------------------------------------------------
@pytest.mark.unit
@pytest.mark.parametrize('arch', [WH, BH, 'wormhole', 'BLACKHOLE'])
def test_wormhole_and_blackhole_are_matched_as_device_is_wormhole_does(arch):
    assert op_math_fidelity_phases(_op('MatMul', inputs=_in('hifi4')), arch) == 4


@pytest.mark.unit
@pytest.mark.parametrize('arch', OTHER_ARCHS)
def test_no_fidelity_on_any_other_arch_and_no_default_arch(arch):
    # Not Wormhole by default, nor Blackhole: an arch the rules were not written for has none.
    assert fidelity_arch(arch) is None
    assert ttnn_op_fidelity('MatMul', _in('hifi4'), arch) is None
    assert ttnn_op_fidelity('MatMul', _in(dtypes=('FLOAT32', 'FLOAT32')), arch) is None
    assert op_math_fidelity(_op('MatMul', inputs=_in('hifi4')), arch) is None
    assert op_math_fidelity(_op('Conv', {'math_fidelity': 'HiFi4'}), arch) is None   # outside the shim too


class _LoFiRateSimConfig(_SimConfig):
    """_SimConfig whose matrix pipe declares a LoFi MAC rate different from its per-precision rate."""

    def __init__(self, devname):
        super().__init__(peak_ipc=128.0, devname=devname)
        self.lofi_mac_ipc = lambda pipe: 512.0


@pytest.mark.unit
@pytest.mark.parametrize('arch', OTHER_ARCHS)
@pytest.mark.parametrize('optype', ['MatMul', 'Gemm', 'Conv', 'ConvTranspose', 'ScaledDotProductAttention'])
def test_any_other_arch_keeps_the_existing_cost(arch, optype):
    # HiFi4 asked for and a LoFi MAC rate declared: still the per-precision rate, one pass.
    instrs = {'mac': 128 * 6000, 'add': 128 * 300}
    op = _op(optype, {'math_fidelity': 'HiFi4'}, instrs=instrs, inputs=_in('hifi4'), precision='bf16')
    Device(_LoFiRateSimConfig(arch)).execute_op(op)
    assert op.compute_cycles == _old(128 * 6000) + _old(128 * 300)


@pytest.mark.unit
@pytest.mark.parametrize('arch', [WH, BH])
def test_wormhole_and_blackhole_use_the_declared_lofi_rate(arch):
    op = _op('MatMul', instrs={'mac': 128 * 6000}, inputs=_in('hifi4'), precision='bf16')
    Device(_LoFiRateSimConfig(arch)).execute_op(op)
    assert op.compute_cycles == _old(4 * 128 * 6000, 512.0)


@pytest.mark.unit
def test_a_real_non_tt_arch_config_keeps_the_existing_cost():
    pkg = get_arspec_from_yaml('config/all_archs.yaml')[1]['Q1_A1']
    assert pkg.devname == 'Grendel'
    n = 32 ** 3 * pkg.compute_units() * 300
    for mf in ('lofi', 'hifi2', 'hifi4'):
        op = _op('MatMul', {'math_fidelity': mf}, instrs={'mac': n}, inputs=_in(mf), precision='bf16')
        assert _real_cycles(op, pkg) == _old(n, pkg.peak_ipc('matrix', 'mac', 'bf16'))


# ---- the TTNN shim records the inputs when building the op ----------------------------------------
@pytest.fixture
def bh_device():
    dev = open_device()
    dev.set_arch('blackhole')
    set_default_device(dev)
    dev.compute_with_storage_grid_size(12, 10)
    yield dev
    close_device(dev)


@pytest.fixture
def default_device():
    """A TTNN device whose arch the workload never set (Wormhole by default), as polaris.py opens it."""
    dev = open_device()
    set_default_device(dev)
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
    assert op_math_fidelity(op, BH) == expected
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
    got = [op_math_fidelity(o, BH) for o in _new_ops(bh_device, before, 'MatMul')]
    assert got == ['hifi4', 'hifi3', 'hifi2', 'lofi']


@pytest.mark.unit
def test_sdpa(bh_device):
    q, k, v = (_tt(bh_device, [1, 8, 128, 64]) for _ in range(3))
    before = len(bh_device.ops)
    ttnn.transformer.scaled_dot_product_attention(q, k, v)
    ttnn.transformer.scaled_dot_product_attention(q, k, v, compute_kernel_config=_ckc('HiFi4'))
    got = [op_math_fidelity(o, BH) for o in _new_ops(bh_device, before, 'ScaledDotProductAttention')]
    assert got == ['hifi2', 'hifi4']


@pytest.mark.unit
def test_other_ops_record_nothing(bh_device):
    x, g = _tt(bh_device, [1, 1, 32, 256]), _tt(bh_device, [1, 1, 1, 256])
    q = _tt(bh_device, [1, 1, 32, 256], DataType.BFLOAT8_B)
    before = len(bh_device.ops)
    ttnn.layer_norm(x, weight=g)
    ttnn.softmax(x, dim=-1)
    ttnn.multiply(x, q)
    assert all(o.fidelity_inputs is None for o in list(bh_device.ops.values())[before:])


@pytest.mark.unit
def test_fidelity_is_fixed_when_the_op_is_built(bh_device):
    # A config the caller changes afterwards does not move an op already built.
    a, w = _tt(bh_device, [1, 1, 32, 64]), _tt(bh_device, [1, 1, 64, 128], DataType.BFLOAT8_B)
    cfg = _ckc('HiFi2')
    before = len(bh_device.ops)
    ttnn.matmul(a, w, compute_kernel_config=cfg)
    cfg.math_fidelity = MathFidelity.HiFi4
    (op,) = _new_ops(bh_device, before, 'MatMul')
    assert op_math_fidelity(op, BH) == 'hifi2'


@pytest.mark.unit
def test_the_backend_arch_decides_not_the_front_end_device(default_device):
    # The front-end device was never set to an arch (Wormhole by default); a Blackhole run still gets
    # Blackhole's default for an fp32 matmul, and a Wormhole run Wormhole's.
    a = _tt(default_device, [1, 1, 32, 64], DataType.FLOAT32)
    w = _tt(default_device, [1, 1, 64, 128], DataType.FLOAT32)
    before = len(default_device.ops)
    ttnn.matmul(a, w)
    (op,) = _new_ops(default_device, before, 'MatMul')
    assert (op_math_fidelity(op, BH), op_math_fidelity(op, WH)) == ('hifi4', 'hifi3')
    op.perf_stats = {'instrs': {'mac': 128 * 6000}, 'inBytes': 64, 'outBytes': 64,
                     'inParamCount': 0, 'inActCount': 0, 'outActCount': 0}
    assert _cycles(op, devname=BH) == _old(4 * 128 * 6000)
    assert _cycles(op, devname=WH) == _old(3 * 128 * 6000)
    assert _cycles(op, devname='Grendel') == _old(128 * 6000)     # no fidelity on any other arch


# ---- compute cycles --------------------------------------------------------------------------------
@pytest.mark.unit
@pytest.mark.parametrize('optype, instrs, pipe, inputs', [
    ('MatMul', {'mac': 128 * 6000, 'add': 128 * 300}, 'matrix', _in('lofi')),
    ('MatMul', {'mac': 128 * 6000, 'add': 128 * 300}, 'matrix', None),
    ('Mul', {'mul': 128 * 777}, 'vector', None),
    ('LayerNormalization', {'add': 900, 'sub': 400, 'mul': 800, 'div': 20, 'rsqrt': 10, 'mac': 400}, 'vector', None),
])
def test_lofi_costs_exactly_what_it_did_before(optype, instrs, pipe, inputs):
    op = _op(optype, instrs=instrs, pipe=pipe, inputs=inputs)
    assert _cycles(op) == sum(_old(n) for n in instrs.values())


@pytest.mark.unit
@pytest.mark.parametrize('optype', ['MatMul', 'Conv', 'ConvTranspose', 'ScaledDotProductAttention'])
@pytest.mark.parametrize('fidelity, phases', [('hifi2', 2), ('hifi3', 3), ('hifi4', 4)])
def test_macs_cost_one_pass_per_phase(optype, fidelity, phases):
    # bias add, a fused activation and SDPA's exp keep the existing rate; only the MACs pay per pass
    op = _op(optype, instrs={'mac': 128 * 6000, 'add': 128 * 300}, inputs=_in(fidelity))
    assert _cycles(op) == _old(phases * 128 * 6000) + _old(128 * 300)


@pytest.mark.unit
@pytest.mark.parametrize('optype, instrs', [
    ('Mul', {'mul': 6000}),
    ('LayerNormalization', {'add': 808, 'sub': 400, 'mul': 800, 'div': 16, 'rsqrt': 8, 'mac': 400}),
    ('Softmax', {'cmp': 500, 'sub': 500, 'exp': 500, 'add': 500, 'div': 500}),
    ('BatchNormalization', {'add': 6001, 'mac': 6000, 'rsqrt': 1, 'sub': 1, 'mul': 1}),
])
def test_non_matmul_ops_keep_their_cost_whatever_their_attrs_say(optype, instrs):
    op = _op(optype, {'math_fidelity': 'HiFi4'}, instrs=instrs, pipe='vector', inputs=_in('hifi4'))
    assert _cycles(op) == sum(_old(n) for n in instrs.values())


ARCH_CONFIGS = [('config/tt_wh.yaml', 'n150'), ('config/tt_bh.yaml', 'p100a'),
                ('config/tt_wh_llama3.yaml', 'n150'), ('config/tt_bh_llama3.yaml', 'p100a')]


class _RealSimConfig(_SimConfig):
    """_SimConfig with a real arch instance's compute rates."""

    def __init__(self, pkg):
        super().__init__(peak_ipc=pkg.peak_ipc, devname=pkg.devname)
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
    cycles = {mf: _real_cycles(_op('MatMul', instrs={'mac': n}, inputs=_in(mf), precision=precision), pkg)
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
@pytest.mark.parametrize('yaml_path, name', ARCH_CONFIGS)
@pytest.mark.parametrize('precision', ['int8', 'bf16'])
def test_an_sdpa_without_fidelity_inputs_keeps_the_existing_cost(yaml_path, name, precision):
    # No fidelity to charge, so not the LoFi rate either: bf16 would get 4x cheaper than before.
    pkg = get_arspec_from_yaml(yaml_path)[1][name]
    n = 32 ** 3 * pkg.compute_units() * 300
    op = _op('ScaledDotProductAttention', instrs={'mac': n}, precision=precision)
    assert _real_cycles(op, pkg) == _old(n, pkg.peak_ipc('matrix', 'mac', precision))


@pytest.mark.unit
def test_fidelity_passes_are_not_recorded_as_instructions():
    op = _op('MatMul', instrs={'mac': 128 * 6000}, inputs=_in('hifi4'))
    assert _cycles(op) == _old(4 * 128 * 6000)
    assert op.exec_instrs == {'mac': 128 * 6000}


@pytest.mark.unit
def test_without_a_declared_lofi_rate_matmuls_use_the_per_precision_rate():
    # _SimConfig has no lofi_mac_ipc: the arch declares none
    op = _op('MatMul', instrs={'mac': 128 * 6000}, inputs=_in('hifi2'), precision='bf16')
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


# ---- pipe utilization and fusion -------------------------------------------------------------------
def _graph(*ops):
    by_name = {op.name: op for op in ops}
    return SimpleNamespace(get_ordered_nodes=lambda: list(by_name), get_op=by_name.__getitem__)


def _exec(*ops):
    device = Device(_SimConfig(peak_ipc=128.0))
    for op in ops:
        device.execute_op(op)
    return device.get_exec_stats(_graph(*ops), bs=1)


@pytest.mark.unit
@pytest.mark.parametrize('mf', ['lofi', 'hifi2', 'hifi4'])
def test_pipe_util_counts_busy_fpu_cycles_including_the_extra_passes(mf):
    # A compute-bound matmul keeps the FPU as busy at HiFi4 as at LoFi (it repeats its MVMULs), so it
    # reports the same util, as the profiler and the LUT path do.
    op = _op('MatMul', instrs={'mac': 128 * 6000}, inputs=_in(mf))
    summary = _exec(op)
    st = op.exec_stats
    assert st['matrix_pipe_util'] == pytest.approx(FLAT)
    assert st['matrix_pipe_util'] == st['matrix_cycles'] / st['ideal_cycles'] * FLAT
    assert summary['tot_matrix_pipe_util'] == pytest.approx(FLAT)


@pytest.mark.unit
def test_a_fused_group_sums_its_members_fidelity_costed_cycles():
    # MatMul (HiFi2) fused with an Add through Device.execute_graph: the group's compute is the matmul's
    # doubled MACs plus the add with the fusion overlap cost, as for any fused group.
    mm = _op('MatMul', instrs={'mac': 128 * 6000}, name='mm', inputs=_in('hifi2'))
    add = _op('Add', instrs={'add': 128 * 900}, pipe='vector', name='add')
    ops = {'mm': mm, 'add': add}
    graph = MagicMock()
    graph.get_ordered_nodes.return_value = list(ops)
    graph.get_op.side_effect = ops.__getitem__
    graph.fuse_nodes.return_value = [['mm', 'add']]
    wlmapspec = MagicMock()
    wlmapspec.removal_spec.is_included.return_value = False
    device = Device(_SimConfig(peak_ipc=128.0))
    device.execute_graph(graph, wlmapspec)

    mm_cycles = _old(2 * 128 * 6000)
    add_cycles = math.ceil(_old(128 * 900) * (1.0 + Device.G_FUSE_OP_OVERLAP_COST_CONSTANT))
    assert mm.compute_cycles == mm_cycles
    assert mm.fused_op_cycles['compute_cycles'] == mm_cycles + add_cycles
    assert mm.fused_op_cycles['matrix_cycles'] == mm_cycles
    assert mm.fused_op_cycles['vector_cycles'] == add_cycles
    assert add.fused_in_optimization and add.fused_with_op == 'mm'

    summary = device.get_exec_stats(_graph(mm, add), bs=1)
    st = mm.exec_stats
    assert st['matrix_pipe_util'] == st['matrix_cycles'] / st['ideal_cycles'] * FLAT
    assert st['vector_pipe_util'] == st['vector_cycles'] / st['ideal_cycles'] * FLAT
    # the fused-away Add adds nothing of its own; the graph totals are the head's
    assert summary['tot_matrix_pipe_util'] == pytest.approx(st['matrix_pipe_util'])
    assert summary['tot_vector_pipe_util'] == pytest.approx(st['vector_pipe_util'])
