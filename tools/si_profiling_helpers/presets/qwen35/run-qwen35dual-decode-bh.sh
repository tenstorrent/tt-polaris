#!/usr/bin/env bash
# SPDX-FileCopyrightText: (C) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
# Run from the tt-metal checkout root. Prereqs: see ../si_profiling_helpers/presets/README.md
# Dual-mode-on-HW capture: runs the TT-Polaris Qwen3.5-9B decode workload (one token) through its
# real-ttnn branch (selected because IRD_ARCH_NAME is set). The cfg (layers, cur_pos) is the test's __main__ cfg.
# The tt-metal checkout must contain models/demos/blackhole/qwen36.
source "$(dirname "$0")/../check_arch.sh"; require_arch blackhole
source "$(dirname "$0")/../hw_id.sh"
BOARD=$(hw_id_board)
HEAD=$(git rev-parse --short=7 HEAD)
RUNID=qwen35dual-decode-b1-${HEAD}-${IRD_ARCH_NAME}${BOARD:+-$BOARD}-$(date +%y%m%d)
CMD=workloads/ttnn/qwen35_dualmode/test_qwen35_decode.py
require_dual_cmd "$CMD"
# Default (three-CSV) merge, not trace_replay: the dual-mode test runs one eager decode step
# with no trace capture or replay.
python ../si_profiling_helpers/run-ttnn-profiler.py --command "$CMD" --output-dir $RUNID --report-name $RUNID --disable-logging "$@"
rc=$?
hw_id_write "$RUNID"
exit "$rc"
