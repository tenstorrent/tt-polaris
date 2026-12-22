# qwen35_dualmode — provenance & port decisions (text model)

TT-Polaris dual-mode port of the Qwen3.5-9B text model (single Blackhole P150, batch 1).
The same code runs on silicon (real `ttnn`, `IRD_ARCH_NAME` set) and through the
TT-Polaris shim (`ttsim.front.ttnn`). This file covers the text files. The Gated DeltaNet
internals (`gdn.py`) and the vision tower (`vision.py`) have their own provenance.

## Source mirrored

tt-metal `models/demos/blackhole/qwen36/` (single-device path, `num_devices == 1`):

| File here | tt-metal source |
| --- | --- |
| `attention.py` | `tt/attention/{gated_attention,prefill,decode,weights,config}.py`; `models/experimental/gated_attention_gated_deltanet/tt/ttnn_gated_attention.py` (op sequence) |
| `mlp.py` | `tt/mlp.py` (`Qwen36MLP.forward`, `_down`); `tt/prefill_matmul.py` (`prefill_linear`, default branch) |
| `decoder.py` | `tt/layer.py` (`Qwen36DecoderLayer`); `models/common/rmsnorm.py` (`add_unit_offset=True`) |
| `model.py` | `tt/model.py` (`_forward_prefill_chunk`, `_forward_prefill_chunk_masked`, `prefill_masked_bucket`, `prefill_traced_chunked`, `ttnn_decode_forward`, `_forward_decode`, `_apply_vision_merge`, `_lm_head`); `tt/rope.py`; `tt/generator_interface.py` (`pack_rope_host` / `unpack_rope`); `models/ttt_compat/tt/embedding.py` |
| `test_qwen35_prefill.py`, `test_qwen35_decode.py` | `demo/text_demo.py` `_run_traced_generation` |

Out of scope: tensor parallelism, MTP / speculative decode, vLLM, on-device sampling, trace
capture itself. A traced replay is built as one eager pass of the same ops.

## How prefill and decode are driven

- Prompt shorter than 2048 tokens: one masked fixed-bucket forward. The bucket is the smallest of
  128/256/512/1024/2048 that holds the prompt.
- Prompt of 2048 tokens or more: one 2048-token chunk forward per full chunk. The remainder is a
  masked bucket at `chunk_start`, or a row slice if the prompt ends on a chunk boundary.
- Decode: one token at `cur_pos`. The 8 full-attention layers write K/V with
  `paged_update_cache` and attend with `paged_scaled_dot_product_attention_decode`.
  `device.kv_cache_pos` is set on the shim device.
- Paged KV cache: block size 64, `max_seq_len // 64` blocks, identity page table.

## Port decisions

- **Default tt-metal knobs only.** `QWEN36_PREFILL_MINIMAL_MATMUL` is off, so every projection is
  one `ttnn.linear` and SiLU is fused into the gate projection. Setting it to 1 raises
  `NotImplementedError`. `QWEN_SDPA_BF8=1` switches the KV cache to bf8, and
  `QWEN9B_SDPA_QK64=1` switches the prefill SDPA chunk size to 64, both as in tt-metal.
- **Vision splice always present.** tt-metal allocates the zero vision buffers whenever it
  captures the prefill trace, so text prefill runs `ttnn.where`. A bucket shorter than 2048
  rows slices both buffers first. The vision tower fills `model.vis_buf` / `model.vis_mask_buf`.
- **Host inputs.** Tokens, cos/sin, page tables, the chunk-start tensor and the one-hot row
  selector come from `ttnn.from_torch` on hardware. On TT-Polaris they are `ttnn.zeros` with the
  same shape, dtype and layout, which emit no op.
- **Embedding table 2D `[vocab, dim]`** (tt-metal: `[1, 1, vocab, dim]`). The shim's embedding
  shape inference needs a 2D table. Same choice as `tt_transformers_dualmode/embedding.py`.
- **Dummy weights** via `model_config.dummy_weight`, with tt-metal dtypes: attention projections
  and LM head bf8, MLP gate/up bf4, MLP down bf8, norm gammas bf16.
- **GDN import is lazy** (`decoder.gdn_class()`), so the full-attention parts build and test
  without `gdn.py`.

## Shim gaps (marked `# SHIM-GAP` in the code)

Each one keeps the tt-metal call on the hardware path and uses the closest substitute on TT-Polaris.

1. The shim Tensor has no `__getitem__`. Substitute: `ttnn.slice(slice=...)`, one Slice op.
2. The shim has no `ttnn.transformer.concatenate_heads`. Substitute: `ttnn.experimental.nlp_concat_heads`.
   This matches tt-metal, whose op is `nlp_concat_heads` + `squeeze`.
3. The shim has no `ttnn.SDPAProgramConfig`. Substitute: a local dataclass with the same fields.
4. The shim's `rms_norm` names its gamma `weight_tensor=`, not `weight=`.
5. On the shim, `to_memory_config` from interleaved to sharded emits no op. Hardware emits
   InterleavedToSharded, so the shim path calls `ttnn.interleaved_to_sharded`.
6. The shim's TILE `reshape` always emits Untilize + TilizeWithValPadding, even for a
   reshape that is a metadata-only view on hardware. Substitute for the decode cos/sin
   `[1,1,64] -> [1,1,1,64]` reshape: `ttnn.unsqueeze`, which emits no op.
