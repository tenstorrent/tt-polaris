# SPDX-FileCopyrightText: (C) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""DRAM / L1 byte split of every op in the Llama3 dual-mode, ResNet-50, ViT and VGG-UNet workloads."""

from collections import Counter

import pytest

import polaris
from tests.common import reset_typespec  # noqa: F401  (fixture)
from ttsim.back.device import Device
from ttsim.config import get_arspec_from_yaml, get_wlmapspec_from_yaml, get_wlspec_from_yaml
from ttsim.ops.op import _split_bytes_by_placement

WH = ('config/tt_wh.yaml', 'n150')
BH = ('config/tt_bh.yaml', 'p100a')

# Ops whose output is retagged in place after the op is recorded, as (optype, direction): count.
# An entry that no longer occurs fails the test, so remove it when its cause is fixed.
RELABELLED_BY_TO_MEMORY_CONFIG = 'to_memory_config changes the placement without emitting an op (#549)'
RETAGGED_BY_WORKLOAD = 'sampling.py retags the TopK concat outputs to DRAM'

CASES = [
    ('llama3_dualmode_prefill', 'llama3_8b_dualmode_prefill_wh', WH, {}),
    ('llama3_dualmode_prefill', 'llama3_8b_dualmode_prefill_bh', BH, {}),
    ('llama3_dualmode_decode', 'llama3_8b_dualmode_decode_1L_b1', WH, {('Concat', 'out'): (2, RETAGGED_BY_WORKLOAD)}),
    ('llama3_dualmode_decode', 'llama3_8b_dualmode_decode_1L_b1', BH, {('Concat', 'out'): (2, RETAGGED_BY_WORKLOAD)}),
    # Not the *_perf_report instances: those run a projection of their own while they build the graph.
    ('resnet50_wh_device_perf', 'resnet50_wh_b16_device_perf', WH, {}),
    ('resnet50_bh_device_perf', 'resnet50_bh_b16_device_perf', BH, {}),
    ('vitoptim_wh', 'vitoptim_wh_b16', WH, {}),
    ('vitoptim_bh', 'vitoptim_bh_b16', BH, {}),
    ('vgg_unet_wh_device_perf', 'vgg_unet_wh_b1_device_perf', WH, {}),
    ('vgg_unet_bh_device_perf', 'vgg_unet_bh_b1_device_perf', BH, {}),
    ('VGG_UNET', 'vgg_unet_256x256', WH, {('Conv', 'out'): (1, RELABELLED_BY_TO_MEMORY_CONFIG)}),
]


def _executed_graph(workload, instance, arch):
    """Build the workload and run it on the backend, as polaris.py does, with the switch on and no LUT."""
    spec, = [w for wls in get_wlspec_from_yaml('config/all_workloads.yaml').values() for w in wls
             if w.name == workload]
    entry = spec.get_instances()[instance]
    _, graph = polaris.get_wlgraph({('TTNN', workload, instance, None): None}, 'TTNN', workload, instance,
                                   entry['cfg'], entry['path'], False)
    arch_yaml, devname = arch
    config = get_arspec_from_yaml(arch_yaml)[1][devname]
    config.ignore_lut = config.exclude_l1_from_dram = True
    device = Device(config)
    device.execute_graph(graph, get_wlmapspec_from_yaml('config/wl2archmapping.yaml'), disable_fusion=True)
    return device, graph


@pytest.mark.unit
@pytest.mark.parametrize('workload, instance, arch, known', CASES, ids=[f'{c[1]}-{c[2][1]}' for c in CASES])
def test_every_op_splits_its_bytes_by_placement(reset_typespec, workload, instance, arch, known):  # noqa: F811
    device, graph = _executed_graph(workload, instance, arch)
    ops = [graph.get_op(name) for name in graph.get_ordered_nodes()]
    assert ops

    not_adding_up, misplaced, details = [], Counter(), []
    for op in ops:
        for direction, names, dram, l1, tensor_bytes in (
                ('in', op.inList, op.inDramBytes, op.inL1Bytes, op.in_tensor_bytes),
                ('out', op.outList, op.outDramBytes, op.outL1Bytes, None)):
            total = op.perf_stats[f'{direction}Bytes']
            if dram + l1 != total:
                not_adding_up.append((op.name, op.optype, direction, dram, l1, total))
            # The sum holds even when a tensor is recorded in the wrong memory, so also compare with the
            # split its tensors give now. A tensor moved or resized after the op was recorded shows up here.
            final = _split_bytes_by_placement(total, [graph._tensors[n] for n in names], tensor_bytes)
            if (dram, l1) != final:
                misplaced[op.optype, direction] += 1
                details.append((op.name, op.optype, direction, 'recorded', (dram, l1), 'final', final))
    assert not not_adding_up
    assert misplaced == {key: count for key, (count, _) in known.items()}, details

    # The per-op split reaches the summary, and L1 is really exercised.
    stats = device.get_exec_stats(graph, bs=1)
    for direction in ('in', 'out'):
        assert stats[f'{direction}DramBytes'] + stats[f'{direction}L1Bytes'] == stats[f'{direction}Bytes']
    assert stats['inL1Bytes'] > 0
