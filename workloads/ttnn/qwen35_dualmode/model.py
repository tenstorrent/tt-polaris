#!/usr/bin/env python
# SPDX-FileCopyrightText: (C) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Dual-mode Qwen3.5-9B text model, single device: embedding -> N hybrid decoder layers -> final RMSNorm -> LM head.

Mirrors tt-metal models/demos/blackhole/qwen36/tt/model.py Qwen36Model on one device:
  - prefill: _forward_prefill_chunk (one 2048-token chunk, model.py:2444) and _forward_prefill_chunk_masked (one
    masked fixed bucket, model.py:3464), then the logits of prefill_masked_bucket (one-hot row select, model.py:3752)
    or of prefill_traced_chunked's exact-multiple tail (row slice, model.py:4358);
  - decode: ttnn_decode_forward (model.py:5153: unpack_rope) + _forward_decode (model.py:1096);
  - the trace-safe vision splice ttnn.where(mask, vision, x) (model.py:509 _apply_vision_merge) over zero persistent
    buffers, which tt-metal allocates whenever it captures the prefill trace (model.py:2598), so text-only prefill
    still runs the where. The vision tower that fills the buffers is not part of this file.
Host-built inputs (tokens, cos/sin tables, page tables, the one-hot row selector) come from torch on hardware; on
TT-Polaris they are same-shape/dtype/layout ttnn.zeros tensors, which emit no op.
"""
import os
import sys
from typing import Any

sys.path.append(os.path.join(os.path.dirname(__file__), '../../..'))

from workloads.ttnn.qwen35_dualmode.attention import getitem
from workloads.ttnn.qwen35_dualmode.decoder import DecoderLayer, RMSNorm
from workloads.ttnn.qwen35_dualmode.model_config import KV_BLOCK_SIZE, PREFILL_BUCKETS, PREFILL_CHUNK, Qwen35Args
from workloads.ttnn.qwen35_dualmode.model_config import dummy_weight

IS_POLARIS = os.getenv('IRD_ARCH_NAME', '') == ''
if IS_POLARIS:
    import ttsim.front.ttnn as ttnn
else:
    import ttnn  # type: ignore[import-not-found, no-redef]


def mask_bucket_for(length: int) -> int:
    """model.py:3457 _mask_bucket_for: smallest bucket >= length, else the next 128-multiple."""
    for b in PREFILL_BUCKETS:
        if length <= b:
            return b
    return ((length + 127) // 128) * 128


def host_tensor(shape: list[int], dtype: Any, layout: Any, device: Any, torch_value: Any = None) -> Any:
    """A host-built input on device: ttnn.from_torch(torch_value) on hardware (zeros if None), ttnn.zeros on
    TT-Polaris (shim from_torch is not used: no hot-path op, same shape/dtype/layout)."""
    if IS_POLARIS:
        return ttnn.zeros(list(shape), dtype=dtype, layout=layout, device=device)
    import torch  # type: ignore[import-not-found]
    value = torch.zeros(shape) if torch_value is None else torch_value
    return ttnn.from_torch(value, dtype=dtype, layout=layout, device=device)


class Qwen35Model:
    """Qwen36Model, single device (num_devices == 1, no CCL, no MTP, no on-device sampling)."""

    def __init__(self, args: Qwen35Args, device: Any, vision_chunk_size: int = PREFILL_CHUNK) -> None:
        self.args = args
        self.device = device
        # models/ttt_compat/tt/embedding.py: bf16 ROW_MAJOR table. 2D [vocab, dim] here (tt-metal: [1, 1, vocab, dim]):
        # the shim's embedding shape inference needs a 2D table (same choice as tt_transformers_dualmode/embedding.py).
        self.embd_weight = ttnn.zeros([args.vocab_size, args.dim], dtype=ttnn.bfloat16,
                                      layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
        self.layers = [DecoderLayer(args, device, i) for i in range(args.n_layers)]
        self.norm = RMSNorm(device, args.dim, args.norm_eps)  # model.py:189 (add_unit_offset=True)
        # model.py:247: lm_head [dim, vocab] bfloat8_b DRAM, replicated (single device).
        self.lm_head_weight = dummy_weight([args.dim, args.vocab_size], device, ttnn.bfloat8_b)
        # model.py:491-504 _alloc_vision_merge_buffers: [1, chunk, dim] rows and [1, chunk, 1] mask, bf16 TILE DRAM,
        # zero (the where is the identity). A vision tower stages its rows here before a multimodal prefill.
        self.vis_buf = dummy_weight([1, vision_chunk_size, args.dim], device, ttnn.bfloat16,
                                    memory_config=ttnn.DRAM_MEMORY_CONFIG)
        self.vis_mask_buf = dummy_weight([1, vision_chunk_size, 1], device, ttnn.bfloat16,
                                         memory_config=ttnn.DRAM_MEMORY_CONFIG)
        self.attention_layer_indices = [i for i, layer in enumerate(self.layers) if layer.is_full_attention]
        self.kv_caches: list[tuple[Any, Any]] = []

    # ---- setup -------------------------------------------------------------------------------------------------
    def allocate_kv_caches(self, num_blocks: int) -> list[tuple[Any, Any]]:
        """model.py:4601: one [num_blocks, n_kv_heads, 64, head_dim] K and V cache per full-attention layer, bf16
        (bfloat8_b with QWEN_SDPA_BF8=1), TILE; text_demo.py:1463 sizes them."""
        dtype = ttnn.bfloat8_b if os.environ.get('QWEN_SDPA_BF8', '0') == '1' else ttnn.bfloat16
        shape = [num_blocks, self.args.n_kv_heads, KV_BLOCK_SIZE, self.args.head_dim]
        self.kv_caches = []
        for idx in self.attention_layer_indices:
            k_cache = ttnn.zeros(shape, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=self.device)
            v_cache = ttnn.zeros(shape, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=self.device)
            self.layers[idx].attention.set_paged_kv_cache(k_cache, v_cache)
            self.kv_caches.append((k_cache, v_cache))
        return self.kv_caches

    # ---- host-built inputs -------------------------------------------------------------------------------------
    def prefill_rot_mats(self, start: int, length: int) -> tuple[Any, Any]:
        """rope.py:220 get_prefill_rot_mats (text 1D RoPE): cos/sin [1, length, rope_head_dim] bf16 TILE."""
        rd = self.args.rope_head_dim
        shape = [1, length, rd]
        if IS_POLARIS:
            return (host_tensor(shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, self.device),
                    host_tensor(shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, self.device))
        import torch  # type: ignore[import-not-found]
        inv_freq = 1.0 / (self.args.rope_theta ** (torch.arange(0, rd, 2, dtype=torch.float32) / rd))
        t = torch.arange(start, start + length, dtype=torch.float32)
        emb = torch.cat([torch.outer(t, inv_freq)] * 2, dim=-1)
        return (host_tensor(shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, self.device, emb.cos().to(torch.bfloat16)[None]),
                host_tensor(shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, self.device, emb.sin().to(torch.bfloat16)[None]))

    def decode_rope_packed(self, pos: int) -> Any:
        """generator_interface.py:61 pack_rope_host of rope.py:134 get_cos_sin_host: [cos; sin] = [2, 1, 64] TILE."""
        rd = self.args.rope_head_dim
        if IS_POLARIS:
            return host_tensor([2, 1, rd], ttnn.bfloat16, ttnn.TILE_LAYOUT, self.device)
        import torch  # type: ignore[import-not-found]
        inv_freq = 1.0 / (self.args.rope_theta ** (torch.arange(0, rd, 2, dtype=torch.float32) / rd))
        emb = torch.cat([torch.outer(torch.tensor([float(pos)]), inv_freq)] * 2, dim=-1)  # [1, rd]
        packed = torch.cat([emb.cos()[None], emb.sin()[None]], dim=0).to(torch.bfloat16)  # [2, 1, rd]
        return host_tensor([2, 1, rd], ttnn.bfloat16, ttnn.TILE_LAYOUT, self.device, packed)

    # ---- forward pieces ----------------------------------------------------------------------------------------
    def embed(self, tokens: Any) -> Any:
        """models/ttt_compat/tt/embedding.py forward: tokens [1, T] uint32 -> [1, T, dim] bf16 TILE."""
        return ttnn.embedding(tokens, self.embd_weight, layout=ttnn.TILE_LAYOUT, memory_config=None)

    def apply_vision_merge(self, x: Any, length: int) -> Any:
        """model.py:509 _apply_vision_merge (single device, 3D buffers): where(mask, vision, x), the buffers sliced to
        `length` rows when shorter than them."""
        full = int(self.vis_buf.shape[1]) == length
        rows = (slice(None), slice(None, length), slice(None))
        mask = self.vis_mask_buf if full else getitem(self.vis_mask_buf, rows)
        vis = self.vis_buf if full else getitem(self.vis_buf, rows)
        out = ttnn.where(mask, vis, x)
        ttnn.deallocate(x)
        return out

    def forward_prefill_chunk(self, tokens: Any, cos: Any, sin: Any, chunk_start_idx_tensor: Any, page_table: Any,
                              chunk_page_table: Any, valid_len: int | None = None) -> Any:
        """One prefill segment: tokens [1, L] -> hidden [1, L, dim].

        valid_len None: a full chunk (model.py:2444 _forward_prefill_chunk, GDN unmasked); otherwise a masked
        bucket with valid_len real tokens (model.py:3464 _forward_prefill_chunk_masked, GDN masked to valid_len)."""
        length = int(tokens.shape[-1])
        x = self.embed(tokens)
        x = ttnn.to_memory_config(x, ttnn.DRAM_MEMORY_CONFIG)
        x = self.apply_vision_merge(x, length)
        for layer in self.layers:
            if layer.is_full_attention:
                x_new = layer.forward_prefill(x, cos=cos, sin=sin, page_table=page_table,
                                              chunk_page_table=chunk_page_table,
                                              chunk_start_idx_tensor=chunk_start_idx_tensor)
            else:
                x_new = layer.forward_prefill(x, valid_len=valid_len)
            ttnn.deallocate(x)
            x = x_new
        return x

    def lm_head(self, x: Any) -> Any:
        """model.py:629 _lm_head, single device: one ttnn.linear to the vocab (no compute kernel config)."""
        return ttnn.linear(x, self.lm_head_weight)

    def masked_bucket_logits(self, hidden: Any, actual_len: int) -> Any:
        """model.py:3752-3764: one-hot [1, 1, bucket] @ hidden selects row actual_len - 1, then norm + LM head."""
        bucket = int(hidden.shape[1])
        if IS_POLARIS:
            sel = host_tensor([1, 1, bucket], ttnn.bfloat16, ttnn.TILE_LAYOUT, self.device)
        else:
            import torch  # type: ignore[import-not-found]
            sel_host = torch.zeros(1, 1, bucket, dtype=torch.float32)
            sel_host[0, 0, actual_len - 1] = 1.0
            sel = ttnn.from_torch(sel_host, dtype=hidden.dtype, layout=ttnn.TILE_LAYOUT, device=self.device)
        x_last = ttnn.matmul(sel, hidden)
        ttnn.deallocate(sel)
        x_last = ttnn.to_memory_config(x_last, ttnn.DRAM_MEMORY_CONFIG)
        x_last = self.norm(x_last, 'prefill')
        return self.lm_head(x_last)

    def chunk_row_logits(self, hidden: Any, pos_in_chunk: int) -> Any:
        """model.py:4358-4367: a prompt that ends on a chunk boundary takes the last row by slicing."""
        x_last = getitem(hidden, (slice(None), slice(pos_in_chunk, pos_in_chunk + 1), slice(None)))
        x_last = ttnn.to_layout(x_last, ttnn.TILE_LAYOUT)
        x_last = ttnn.to_memory_config(x_last, ttnn.DRAM_MEMORY_CONFIG)
        x_last = self.norm(x_last, 'prefill')
        return self.lm_head(x_last)

    def forward_decode(self, tokens: Any, rope_packed: Any, cur_pos_tensor: Any, page_table: Any) -> Any:
        """model.py:5153 ttnn_decode_forward + :1096 _forward_decode: tokens [1, 1] -> logits [1, 1, vocab]."""
        # generator_interface.py:70 unpack_rope: two device slices of the packed [2, 1, 64] table.
        n = int(rope_packed.shape[0]) // 2
        cos = getitem(rope_packed, (slice(0, n),))
        sin = getitem(rope_packed, (slice(n, 2 * n),))
        x = self.embed(tokens)
        for layer in self.layers:
            if layer.is_full_attention:
                x = layer.forward_decode(x, cos, sin, cur_pos_tensor=cur_pos_tensor, page_table=page_table)
            else:
                x = layer.forward_decode(x)
        x = self.norm(x, 'decode')  # model.py:674 _final_norm_decode, single device
        logits = self.lm_head(x)
        ttnn.deallocate(x)
        return logits
