# Configuration file examples

A TT-Polaris run is wired together from four YAML files. This page shows an annotated,
minimal excerpt of each. (These are *excerpts* — see the files under `config/` for the
full, current content.)

## Workload registry — `config/all_workloads.yaml`

Declares each workload, its frontend (`api`), the Python module implementing it, shared
`params`, and named size `instances`.

```yaml
workloads:
  - api: TTSIM                 # frontend: TTSIM | TTNN | ONNX
    name: basic_llm
    basedir: workloads
    module: BasicLLM.py        # implements the workload
    params:
      vocab_sz: 50257
      norm_type: layer
      bs: 1
    instances:
      gpt_nano  : { nL:  3, nH:  3, dE:   48, nW:   32}   # tiny — good for smoke runs
      gpt_micro : { nL:  4, nH:  4, dE:  128, nW:   32}
      gpt1      : { nL: 12, nH: 12, dE:  768, nW:  512}
```

Each `instances` entry is a preset (`nL` layers, `nH` heads, `dE` embedding dim, `nW`
sequence/window). `--filterwli gpt_nano` selects one.

## Architecture spec — `config/tt_bh.yaml` / `config/tt_wh.yaml`

Two top-level keys: `ipblocks` (reusable compute/memory block definitions) and `packages`
(chip products and their SKU `instances`).

```yaml
packages:
  - name: Blackhole
    instances:
      - name: p100a
        operator_lookup_file: lfc://hlm-lut/bh_p100a_lut_v6.yaml   # per-SKU perf LUT
        compute_grid_size: [11, 10]        # worker core grid: 11 x 10 = 110 cores
        ipgroups:
          - ipname: tensix                 # compute block from `ipblocks`
            iptype: compute
            num_units: 120                 # unused here: compute_grid_size takes precedence
            ramp_penalty: 100
            ip_overrides:
              pipes.matrix.freq_MHz: 1350
              pipes.vector.freq_MHz: 1350
          - ipname: gddr6_bh               # memory block
            iptype: memory
            num_units: 7
```

The `operator_lookup_file` is how a per-SKU performance LUT is attached (see
[YAML_MASTER_FORMAT](../YAML_MASTER_FORMAT.md)). `ipblocks` (not shown) define the
per-instruction throughput tables the perf model reads.

## Graph-mapping spec — `config/wl2archmapping.yaml`

Rules the backend (`Device.execute_graph` in `ttsim/back/device.py`) applies to the
workload graph. Splitting, dtype and pipe assignment run before per-op cycles are
computed; removal and fusion run after.

```yaml
op_data_type_spec:                 # dtype assignment
  global_type: int8
  override:
    dropout: int32

op_removal_spec:                   # ops excluded from timing
  - Dropout
  - Identity
  - Constant

op_fusion_spec:                    # op sequences timed as one fused op
  - [Add, LayerNormalization, Matmul, Add, Matmul, Add, Gelu]
  - [Conv, BatchNormalization, Relu]
  - [Matmul, Mul, Softmax]

op_rsrc_spec:                      # compute-pipe assignment (matrix vs vector) — not shown
op_split_spec:                     # arch-aware op splitting (e.g. lm_head) — not shown
```

Removal and fusion change timing, not graph structure. A removed op stays in the graph
and the per-op statistics with zero time. Node counts therefore do not shrink.

Fusion is part of the analytical model. For a fused sequence, the first op carries the
combined cycles (intermediate memory traffic suppressed, plus a per-op overlap cost); the
remaining ops stay in the graph, are marked fused, and report zero time.

An operator LUT (`operator_lookup_file` above) overrides this per op. An op with a LUT hit
reports its measured time: a first op uses its measured time instead of the combined
cycles, and an inner op is no longer marked fused and keeps its measured time. Only ops
with a LUT miss get the analytical fusion timing. `--disable-fusion` turns fusion off for
every op.

## Run config — `config/runcfg_*.yaml`

Bundles the three files above plus study parameters for a run. Used with `polproj.py`.

```yaml
title: Run all workloads
study: runall
odir: __runall
wlspec: config/all_workloads.yaml       # → workload registry
archspec: config/all_archs.yaml         # → architecture spec
wlmapspec: config/wl2archmapping.yaml   # → graph-mapping spec
filterwlg: TTSIM                        # workload-group filter
dump_stats_csv: true                    # emit the per-op stats CSV
```
