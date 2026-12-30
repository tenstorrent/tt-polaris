#!/usr/bin/env bash
# SPDX-FileCopyrightText: (C) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
# Run from the tt-metal checkout root. Prereqs: see ../si_profiling_helpers/presets/README.md
# Reference run: tt-metal Qwen3.5-9B text demo on a single Blackhole P150, case traced_128
# (128-token prompt, traced masked-bucket prefill, then traced decode). All other knobs are the case's defaults,
# except the generated-token count (MAX_GEN, below).
# Prefill and decode run in ONE capture: the demo has no phase switch. They are separated by the
# demo's tracy signposts (compile_prefill / inference_prefill / compile_decode / inference_decode).
source "$(dirname "$0")/../check_arch.sh"; require_arch blackhole
source "$(dirname "$0")/../hw_id.sh"
# The demo defaults to Qwen3.6-27B on a P150x4 mesh. The 9B is the single-device (1,1) path.
# HF_MODEL is always overwritten: a value left in the shell (e.g. Llama-3.1-8B from the llama3 runs) would load
# the wrong checkpoint. To use a local copy of the 9B, set QWEN35_HF_MODEL to its directory.
export HF_MODEL=${QWEN35_HF_MODEL:-Qwen/Qwen3.5-9B}
export MESH_DEVICE=P150
# bf16 paged KV cache. tt-metal 78cc74c6523 (#62191) made bf8 the default (QWEN_SDPA_BF8 unset = 1), but the
# single-device prefill (gated_attention_forward_ttnn) fills the cache with bf16 K/V without a cast, so
# paged_fill_cache fails its dtype check (TT_FATAL). =0 restores the 9B single-device behaviour before #62191.
export QWEN_SDPA_BF8=0
# Generated tokens. traced_128 generates 50: its 49 decode-trace replays overflow the device-profiler DRAM buffer,
# because the demo never reads the profiler mid-run, so the timed prefill and decode markers are dropped.
# MAX_GEN=<n> sets the count (default 8; MAX_GEN=50 is tt-metal's count). The demo reads it as QWEN36_MAX_GEN only
# with presets/patches/qwen36_max_gen.patch applied; unpatched, it ignores the variable, so the preset stops.
MAX_GEN=${MAX_GEN:-8}
case "$MAX_GEN" in
    ''|*[!0-9]*) echo "ERROR: MAX_GEN must be an integer >= 2: '$MAX_GEN'" >&2; exit 1 ;;
esac
if [ "$MAX_GEN" -lt 2 ]; then echo "ERROR: MAX_GEN must be >= 2 (one prefill token + at least one decode step)" >&2; exit 1; fi
if ! grep -qs QWEN36_MAX_GEN models/demos/blackhole/qwen36/demo/text_demo.py; then
    echo "ERROR: tt-metal lacks the QWEN36_MAX_GEN override. From the tt-metal root, run:" >&2
    echo "  patch -p1 -i ../si_profiling_helpers/presets/patches/qwen36_max_gen.patch" >&2
    exit 1
fi
export QWEN36_MAX_GEN=$MAX_GEN
BOARD=$(hw_id_board)
HEAD=$(git rev-parse --short=7 HEAD)
RUNID=qwen35-9b-b1-s128-g${MAX_GEN}-${HEAD}-${IRD_ARCH_NAME}${BOARD:+-$BOARD}-$(date +%y%m%d)
# NOTE on quoting: the -k value must reach pytest as ONE token (see the llama3 ref presets and README).
# "and not traced_128k" stops -k from also selecting the 128k case.
CMD="models/demos/blackhole/qwen36/demo/text_demo.py -k '\"traced_128 and not traced_128k\"'"
require_ref_cmd "$CMD"
export PYTEST_TIMEOUT=3600  # 9B weight load + trace capture + replay; avoid pytest-timeout abort
python ../si_profiling_helpers/run-ttnn-profiler.py --command "$CMD" --pytest --output-dir $RUNID --report-name $RUNID --disable-logging --merge-variant trace_replay "$@"
rc=$?
hw_id_write "$RUNID"
exit "$rc"
