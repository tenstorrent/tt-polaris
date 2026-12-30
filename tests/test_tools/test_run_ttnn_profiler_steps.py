#!/usr/bin/env python
# SPDX-FileCopyrightText: (C) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the step selection of tools/si_profiling_helpers/run-ttnn-profiler.py.

--skip-noc-trace runs the raw and perf passes, then merges their two CSVs with --allow-missing-noctrace.
--only runs exactly one step and no merge. Without either option the passes and the merge are as before.
"""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[2] / 'tools' / 'si_profiling_helpers' / 'run-ttnn-profiler.py'
_spec = importlib.util.spec_from_file_location('run_ttnn_profiler_steps', _SCRIPT)
assert _spec is not None and _spec.loader is not None
rtp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rtp)


class _QuietLogger:
    """Stands in for loguru's logger so main() cannot remove the test session's handlers."""

    def __getattr__(self, name):
        return lambda *args, **kwargs: None


@pytest.fixture
def capture(monkeypatch):
    """Run main() without hardware. Record the passes, the pre-flight and the merge it starts.

    The NPE check reports NPE as absent, so a run that needs NPE fails before any step starts.
    """
    seen: dict = {'steps': [], 'merge_allow_missing': None}

    def ok(argv=None):
        return subprocess.CompletedProcess(argv or [], 0)

    def fake_run_profiler(command, output_dir, pytest_mode, report_name, **kwargs):
        seen['steps'].append(Path(output_dir).name)
        return ok()

    def fake_run_failcheck(command, pytest_mode, output_dir, **kwargs):
        seen['steps'].append('failcheck')
        return ok()

    def fake_run_merge(output_dir, bw, allow_missing_noctrace=False, **kwargs):
        seen['steps'].append('merge')
        seen['merge_allow_missing'] = allow_missing_noctrace
        return ok()

    monkeypatch.setattr(rtp, 'logger', _QuietLogger())
    monkeypatch.setattr(rtp, 'run_and_capture', lambda argv, **kwargs: ok(argv))  # board reset
    monkeypatch.setattr(rtp, 'run_profiler', fake_run_profiler)
    monkeypatch.setattr(rtp, 'run_failcheck', fake_run_failcheck)
    monkeypatch.setattr(rtp, 'run_merge', fake_run_merge)
    monkeypatch.setattr(rtp, 'is_npe_on_path', lambda: False)
    monkeypatch.setattr(rtp, 'detect_board_type', lambda: 'p150a')
    monkeypatch.setattr(rtp, 'resolve_interim_dram_peak_bw', lambda board: 512.0)
    return seen


def _main(monkeypatch, out: Path, *flags: str) -> int:
    monkeypatch.setattr(sys, 'argv', ['run-ttnn-profiler.py', '--command', 'a_test.py', '--pytest',
                                      '--output-dir', str(out), '--report-name', 'r', *flags])
    return rtp.main()


def _planned_steps(out: Path) -> list[str]:
    return [s['name'] for s in json.loads((out / 'run_status.json').read_text())['steps']]


@pytest.mark.unit
def test_skip_noc_trace_runs_raw_perf_and_two_csv_merge(capture, monkeypatch, tmp_path):
    out = tmp_path / 'out'
    assert _main(monkeypatch, out, '--skip-noc-trace') == 0
    assert capture['steps'] == ['raw', 'perf', 'merge']
    assert capture['merge_allow_missing'] is True
    assert _planned_steps(out) == ['board_reset', 'raw', 'perf', 'merge']


@pytest.mark.unit
def test_skip_noc_trace_with_fail_check(capture, monkeypatch, tmp_path):
    assert _main(monkeypatch, tmp_path / 'out', '--skip-noc-trace', '--fail-check') == 0
    assert capture['steps'] == ['failcheck', 'raw', 'perf', 'merge']


@pytest.mark.unit
@pytest.mark.parametrize('step', ['failcheck', 'raw', 'perf'])
def test_only_runs_one_step_without_merge(capture, monkeypatch, tmp_path, step):
    out = tmp_path / 'out'
    assert _main(monkeypatch, out, '--only', step) == 0
    assert capture['steps'] == [step]
    assert _planned_steps(out) == ['board_reset', step]


@pytest.mark.unit
def test_only_trace_requires_npe(capture, monkeypatch, tmp_path):
    assert _main(monkeypatch, tmp_path / 'out', '--only', 'trace') == 1
    assert capture['steps'] == []


@pytest.mark.unit
def test_default_capture_requires_npe(capture, monkeypatch, tmp_path):
    assert _main(monkeypatch, tmp_path / 'out') == 1
    assert capture['steps'] == []


@pytest.mark.unit
def test_default_capture_unchanged(capture, monkeypatch, tmp_path):
    monkeypatch.setattr(rtp, 'is_npe_on_path', lambda: True)
    out = tmp_path / 'out'
    assert _main(monkeypatch, out) == 0
    assert capture['steps'] == ['raw', 'perf', 'trace', 'merge']
    assert capture['merge_allow_missing'] is False
    assert _planned_steps(out) == ['board_reset', 'raw', 'perf', 'trace', 'merge']


@pytest.mark.unit
@pytest.mark.parametrize('other', [['--basic-only'], ['--fail-check'], ['--skip-noc-trace']])
def test_only_rejects_conflicting_options(capture, monkeypatch, tmp_path, other):
    out = tmp_path / 'out'
    assert _main(monkeypatch, out, '--only', 'raw', *other) == 1
    assert capture['steps'] == []
    assert not out.exists()


@pytest.mark.unit
@pytest.mark.parametrize('allow, expected', [(False, False), (True, True)])
def test_run_merge_passes_allow_missing_noctrace(monkeypatch, tmp_path, allow, expected):
    calls = []

    def fake_run_and_capture(argv, **kwargs):
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(rtp, 'run_and_capture', fake_run_and_capture)
    rtp.run_merge(str(tmp_path), 512.0, allow_missing_noctrace=allow)
    assert ('--allow-missing-noctrace' in calls[0]) is expected
