#!/usr/bin/env bash
# SPDX-FileCopyrightText: (C) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
# Run from the tt-metal checkout root. Prereqs: see ../si_profiling_helpers/presets/README.md
# Dual-mode-on-HW capture: runs the TT-Polaris Qwen3.5-9B prefill workload through its real-ttnn
# branch (selected because IRD_ARCH_NAME is set). The cfg (layers, seq_len) is the test's __main__ cfg.
# The tt-metal checkout must contain models/demos/blackhole/qwen36 (gated_delta_attn_seq and friends).
# Set QWEN36_GDN_FUSED_PREFILL=1 to capture the opt-in fused DeltaNet prefill; the RUNID is tagged -fused.
source "$(dirname "$0")/../check_arch.sh"; require_arch blackhole
source "$(dirname "$0")/../hw_id.sh"
BOARD=$(hw_id_board)
HEAD=$(git rev-parse --short=7 HEAD)
VARIANT=${QWEN36_GDN_FUSED_PREFILL:+-fused}
RUNID=qwen35dual-prefill-b1${VARIANT}-${HEAD}-${IRD_ARCH_NAME}${BOARD:+-$BOARD}-$(date +%y%m%d)
CMD=workloads/ttnn/qwen35_dualmode/test_qwen35_prefill.py
require_dual_cmd "$CMD"
# Default (three-CSV) merge, not trace_replay: the dual-mode test runs one eager forward
# with no trace capture or replay.
python ../si_profiling_helpers/run-ttnn-profiler.py --command "$CMD" --output-dir $RUNID --report-name $RUNID --disable-logging "$@"
rc=$?
hw_id_write "$RUNID"
exit "$rc"
