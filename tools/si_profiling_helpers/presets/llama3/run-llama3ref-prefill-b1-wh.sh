#!/usr/bin/env bash
# SPDX-FileCopyrightText: (C) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
# Run from the tt-metal checkout root. Prereqs: see ../si_profiling_helpers/presets/README.md
#
# WH prefill: NUM_LAYERS 1 to 6 runs without running out of memory. Anything else (including the full model)
# needs ALLOW_WH_PREFILL=1; see the capture matrix in presets/README.md.
case "${NUM_LAYERS:-}" in
    [1-6]) : ;;
    *) [ -n "${ALLOW_WH_PREFILL:-}" ] || { echo "⛔ WH prefill capture blocked except NUM_LAYERS=1..6; set ALLOW_WH_PREFILL=1 to override." >&2; exit 2; } ;;
esac
source "$(dirname "$0")/../check_arch.sh"; require_arch wormhole_b0
source "$(dirname "$0")/../hw_id.sh"
BOARD=$(hw_id_board)
HEAD=$(git rev-parse --short=7 HEAD)
RUNID=llama3-prefill-b1${NUM_LAYERS:+-l$NUM_LAYERS}${MAX_GEN:+-t$MAX_GEN}-${HEAD}-${IRD_ARCH_NAME}${BOARD:+-$BOARD}-$(date +%y%m%d)
# Batch-1 reference (cross-batch match test / batch-matched pair for the b1 dual), prefill phase.
# All knobs other than the batch (from the -k marker), the phase split (--mode) and the opt-in limits below
# are defaults.
# Optional limits, off by default so the preset runs the full reference command:
#   NUM_LAYERS=<n>  appends --num_layers=<n>;  MAX_GEN=<n>  appends --max_generated_tokens=<n>.
# A limited run tags its RUNID (-l<n>, -t<n>).
# The Polaris prefill instances are pinned to 1-layer captures at the demo's default token count
# (tt-metal 63a26a7: BH 261202, WH 261203); reproduce one with NUM_LAYERS=1 (its RUNID then carries -l1,
# which those captures predate). models/tt_transformers was renamed to models/ttt_compat in tt-metal #62523;
# the old demo path no longer exists.
LIMITS="${NUM_LAYERS:+ --num_layers=$NUM_LAYERS}${MAX_GEN:+ --max_generated_tokens=$MAX_GEN}"
# NOTE on quoting: the -k value must reach pytest as ONE token. tracy's report mode re-joins its
# argv with spaces and re-runs the command under `shell=True` (tt-metal tools/tracy/__main__.py),
# which would otherwise split the bare words of "performance and batch-1". The nested '"..."'
# keeps literal quotes on the token so it survives BOTH shlex.split here and tracy's shell re-parse.
CMD="models/ttt_compat/demo/simple_text_demo.py -k '\"performance and batch-1 and not log-probs\"' --mode prefill${LIMITS}"
require_ref_cmd "$CMD"
export PYTEST_TIMEOUT=3600  # long device-perf capture+replay; avoid pytest-timeout abort
# --no-op-info-cache: record every op's own tensor shapes. Without it the profiler reuses the shapes
# of the first op with the same program hash (WH: the second residual add is reported as [1,1,32,64]).
python ../si_profiling_helpers/run-ttnn-profiler.py --command "$CMD" --pytest --output-dir $RUNID --report-name $RUNID --disable-logging --merge-variant trace_replay --no-op-info-cache "$@"
rc=$?
hw_id_write "$RUNID"
exit "$rc"
