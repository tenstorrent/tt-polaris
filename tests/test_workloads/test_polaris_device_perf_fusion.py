#!/usr/bin/env python
# SPDX-FileCopyrightText: (C) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""run_device_perf_polaris builds a TTNN graph, so it must skip graph op fusion."""

from typing import Any

import pytest

import ttsim.front.ttnn.device as ttnn_device
import workloads.common.polaris_device_perf as pdp


@pytest.mark.unit
def test_run_device_perf_polaris_skips_graph_fusion(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, bool] = {}

    class FakeFrontDevice:
        def get_graph(self) -> str:
            return 'graph'

    class FakeBackendDevice:
        def __init__(self, dev_obj: Any) -> None:
            pass

        def execute_graph(self, wlgraph: Any, wlmapspec: Any, *, disable_fusion: bool = False) -> None:
            seen['disable_fusion'] = disable_fusion

        def get_exec_stats(self, wlgraph: Any, batch_size: int) -> dict[str, float]:
            return {'tot_msecs': 1.0, 'perf_projection': 1.0}

    monkeypatch.setattr(ttnn_device, 'open_device', lambda: FakeFrontDevice())
    monkeypatch.setattr(ttnn_device, 'close_device', lambda dev: None)
    monkeypatch.setattr(pdp, 'get_arspec_from_yaml', lambda path: (None, {'n150': object()}))
    monkeypatch.setattr(pdp.WL2ArchTypeSpec, 'has_instance', classmethod(lambda cls: False))
    monkeypatch.setattr(pdp, 'get_wlmapspec_from_yaml', lambda path: object())
    monkeypatch.setattr(pdp, 'BackendDevice', FakeBackendDevice)

    results = pdp.run_device_perf_polaris(lambda dev, batch_size: dev, 1, ['DEVICE KERNEL'])

    assert seen['disable_fusion'] is True
    assert results['AVG DEVICE KERNEL DURATION [ns]'] == 1e6
