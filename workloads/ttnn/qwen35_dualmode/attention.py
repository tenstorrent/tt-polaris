#!/usr/bin/env python
# SPDX-FileCopyrightText: (C) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Dual-mode gated full attention of Qwen3.5-9B (16 Q heads, 4 KV heads, head_dim 256, sigmoid output gate), single
device, paged KV cache.

Mirrors tt-metal:
  - models/demos/blackhole/qwen36/tt/attention/gated_attention.py (Qwen36GatedAttention.forward: branch A paged
    prefill, branch B paged decode), weights.py (bf8 projections, +1 offset bf16 Q/K norm weights), config.py;
  - models/experimental/gated_attention_gated_deltanet/tt/ttnn_gated_attention.py gated_attention_forward_ttnn with
    norm_weights_pre_offset=True and use_optimized_concat=True: the op sequence below follows it line for line.
Prefill fills the paged cache (paged_fill_cache) and attends with the flexible chunked SDPA (chunk start as a device
tensor), as tt-metal's masked-bucket and chunk-trace prefill do. Decode writes K/V with paged_update_cache and attends
with paged_scaled_dot_product_attention_decode.
"""
import os
import sys
from dataclasses import dataclass
from typing import Any

sys.path.append(os.path.join(os.path.dirname(__file__), '../../..'))

from workloads.ttnn.qwen35_dualmode.mlp import prefill_linear
from workloads.ttnn.qwen35_dualmode.model_config import Qwen35Args, dummy_weight

IS_POLARIS = os.getenv('IRD_ARCH_NAME', '') == ''
if IS_POLARIS:
    import ttsim.front.ttnn as ttnn
else:
    import ttnn  # type: ignore[import-not-found, no-redef]


def getitem(t: Any, spec: tuple) -> Any:
    """``t[spec]`` (one Slice device op on hardware)."""
    if IS_POLARIS:
        # SHIM-GAP: the shim Tensor has no __getitem__; ttnn.slice(slice=spec) emits the same single Slice op.
        return ttnn.slice(t, slice=spec)
    return t[spec]  # type: ignore[index]


@dataclass(frozen=True)
class _ShimSDPAProgramConfig:
    """SHIM-GAP: the shim has no ttnn.SDPAProgramConfig. Same fields; the shim reads k_chunk_size."""
    compute_with_storage_grid_size: Any
    q_chunk_size: int
    k_chunk_size: int
    exp_approx_mode: bool = False


def sdpa_program_config(grid: Any, q_chunk: int, k_chunk: int) -> Any:
    if IS_POLARIS:
        return _ShimSDPAProgramConfig(grid, q_chunk, k_chunk)
    return ttnn.SDPAProgramConfig(compute_with_storage_grid_size=grid, q_chunk_size=q_chunk,  # type: ignore[attr-defined]
                                  k_chunk_size=k_chunk, exp_approx_mode=False)


def _grid(device: Any) -> Any:
    return None if IS_POLARIS else device.compute_with_storage_grid_size()


def _rms_norm(x: Any, weight: Any, eps: float) -> Any:
    """ttnn.rms_norm(x, weight=weight, epsilon=eps) with no compute kernel config (ttnn_gated_attention.py:264)."""
    if IS_POLARIS:
        # SHIM-GAP: the shim's rms_norm names the gamma weight_tensor=, not weight=.
        return ttnn.rms_norm(x, weight_tensor=weight, epsilon=eps)
    return ttnn.rms_norm(x, weight=weight, epsilon=eps)  # type: ignore[call-arg]


def _rotate_half(x: Any) -> Any:
    """ttnn_gated_attention.py:14 rotate_half_ttnn."""
    half_dim = int(x.shape[-1]) // 2
    x1 = getitem(x, (..., slice(None, half_dim)))
    x2 = getitem(x, (..., slice(half_dim, None)))
    return ttnn.concat([ttnn.neg(x2), x1], dim=-1)


def apply_rotary_pos_emb(q: Any, k: Any, cos: Any, sin: Any) -> tuple[Any, Any]:
    """ttnn_gated_attention.py:22 apply_rotary_pos_emb_ttnn: partial RoPE on the first cos.shape[-1] (64) of 256."""
    if len(cos.shape) < 4:
        # [1, T, 64] -> [1, 1, T, 64]: a view on hardware (last two dims unchanged), no op in either mode.
        cos = ttnn.unsqueeze(cos, 1)
        sin = ttnn.unsqueeze(sin, 1)
    rotary_dim = int(cos.shape[-1])
    full_dim = int(q.shape[-1])
    q_rot = getitem(q, (..., slice(None, rotary_dim)))
    k_rot = getitem(k, (..., slice(None, rotary_dim)))
    q_embed = ttnn.add(ttnn.multiply(q_rot, cos), ttnn.multiply(_rotate_half(q_rot), sin))
    k_embed = ttnn.add(ttnn.multiply(k_rot, cos), ttnn.multiply(_rotate_half(k_rot), sin))
    if rotary_dim < full_dim:
        q_pass = getitem(q, (..., slice(rotary_dim, None)))
        k_pass = getitem(k, (..., slice(rotary_dim, None)))
        q_embed = ttnn.concat([q_embed, q_pass], dim=-1)
        k_embed = ttnn.concat([k_embed, k_pass], dim=-1)
    return q_embed, k_embed


class GatedAttention:
    """Qwen36GatedAttention on one device with an attached paged KV cache (set_paged_kv_cache)."""

    def __init__(self, args: Qwen35Args, device: Any, layer_num: int) -> None:
        self.device = device
        self.layer_num = layer_num
        self.num_heads = args.n_heads
        self.num_kv_heads = args.n_kv_heads
        self.head_dim = args.head_dim
        self.norm_eps = args.norm_eps
        self.scaling = args.head_dim ** -0.5
        # weights.py:18-48: projections [in, out] bfloat8_b DRAM; q_proj is 2x wide (query | gate per head);
        # Q/K norm gammas [head_dim] bf16 TILE, pre-offset by +1 (zero-centred RMSNorm).
        self.q_proj = dummy_weight([args.dim, 2 * args.n_heads * args.head_dim], device, ttnn.bfloat8_b)
        self.k_proj = dummy_weight([args.dim, args.n_kv_heads * args.head_dim], device, ttnn.bfloat8_b)
        self.v_proj = dummy_weight([args.dim, args.n_kv_heads * args.head_dim], device, ttnn.bfloat8_b)
        self.o_proj = dummy_weight([args.n_heads * args.head_dim, args.dim], device, ttnn.bfloat8_b)
        self.q_norm = dummy_weight([args.head_dim], device, ttnn.bfloat16)
        self.k_norm = dummy_weight([args.head_dim], device, ttnn.bfloat16)
        # gated_attention.py:26-35
        self.compute_kernel_config = ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.LoFi, fp32_dest_acc_en=True, packer_l1_acc=False)
        self.compute_kernel_config_decode = ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.LoFi, fp32_dest_acc_en=True, packer_l1_acc=True)
        # ttnn_gated_attention.py:156 _get_sdpa_compute_kernel_config
        self.sdpa_compute_kernel_config = ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=True,
            packer_l1_acc=False)
        self.paged_kv_cache_key: Any = None
        self.paged_kv_cache_value: Any = None

    def set_paged_kv_cache(self, k_cache: Any, v_cache: Any) -> None:
        """gated_attention.py:120; caches are [num_blocks, n_kv_heads, block_size, head_dim]."""
        self.paged_kv_cache_key = k_cache
        self.paged_kv_cache_value = v_cache

    def _qkv(self, x: Any, ckc: Any, memory_config: Any) -> tuple[Any, Any, Any, Any]:
        """ttnn_gated_attention.py:239-281: projections, Q/K norms, head transposes. Returns (q, k, v, gate)."""
        B, T = int(x.shape[0]), int(x.shape[1])
        H, Hkv, D = self.num_heads, self.num_kv_heads, self.head_dim

        def _linear(a: Any, w: Any) -> Any:
            if T > 1:
                # prefill_linear passed in by attention/prefill.py:59; tt-metal gives it memory_config=None.
                return prefill_linear(a, w, ckc, memory_config=memory_config)
            return ttnn.linear(a, w, compute_kernel_config=ckc, memory_config=memory_config)

        qg = _linear(x, self.q_proj)
        qg = ttnn.reshape(qg, [B, T, H, D * 2])
        query_states, gate = ttnn.chunk(qg, 2, dim=-1)
        ttnn.deallocate(qg)
        gate = ttnn.reshape(gate, [B, T, H * D])
        query_states = _rms_norm(query_states, self.q_norm, self.norm_eps)
        query_states = ttnn.transpose(query_states, 1, 2)

        key_states = _linear(x, self.k_proj)
        key_states = ttnn.reshape(key_states, [B, T, Hkv, D])
        key_states = _rms_norm(key_states, self.k_norm, self.norm_eps)
        key_states = ttnn.transpose(key_states, 1, 2)

        value_states = _linear(x, self.v_proj)
        value_states = ttnn.reshape(value_states, [B, T, Hkv, D])
        value_states = ttnn.transpose(value_states, 1, 2)
        return query_states, key_states, value_states, gate

    def _gate_and_output(self, attn_output: Any, gate: Any, ckc: Any, memory_config: Any, T: int) -> Any:
        """ttnn_gated_attention.py:561-576: concatenate heads, sigmoid gate, output projection."""
        if IS_POLARIS:
            # SHIM-GAP: the shim has no ttnn.transformer.concatenate_heads. tt-metal implements it as
            # nlp_concat_heads + squeeze(1) (transformer/concatenate_heads/concatenate_heads.cpp:46-48); the shim's
            # nlp_concat_heads already returns [B, T, H*D], so it is the whole op.
            attn_output = ttnn.experimental.nlp_concat_heads(attn_output)
        else:
            attn_output = ttnn.transformer.concatenate_heads(attn_output)  # type: ignore[attr-defined]
        gate = ttnn.sigmoid(gate)
        attn_output = ttnn.multiply(attn_output, gate)
        ttnn.deallocate(gate)
        if T > 1:
            return prefill_linear(attn_output, self.o_proj, ckc, memory_config=memory_config)
        return ttnn.linear(attn_output, self.o_proj, compute_kernel_config=ckc, memory_config=memory_config)

    def forward_prefill(self, x: Any, cos: Any, sin: Any, page_table: Any, chunk_page_table: Any,
                        chunk_start_idx_tensor: Any) -> Any:
        """Branch A paged prefill (attention/prefill.py:32-61): x [1, T, dim] -> [1, T, dim].

        cos/sin [1, T, 64]; page_table [1, max_blocks] int32; chunk_page_table [1, blocks of this chunk's real
        tokens]; chunk_start_idx_tensor [1] int32 (the flexible chunked SDPA, as every tt-metal prefill path passes)."""
        assert self.paged_kv_cache_key is not None, 'call set_paged_kv_cache first'
        T = int(x.shape[1])
        assert T > 1, 'prefill needs T > 1'
        ckc = self.compute_kernel_config  # gated_attention.py:58; mc is None for T > 1
        query_states, key_states, value_states, gate = self._qkv(x, ckc, None)
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        # ttnn_gated_attention.py:302-311: fill only the chunk's real blocks; Q/K/V stay bf16.
        block_size_cache = int(self.paged_kv_cache_key.shape[2])
        page_len = int(chunk_page_table.shape[1]) * block_size_cache
        key_fill = getitem(key_states, (slice(None), slice(None), slice(None, page_len), slice(None))) \
            if page_len < int(key_states.shape[2]) else key_states
        value_fill = getitem(value_states, (slice(None), slice(None), slice(None, page_len), slice(None))) \
            if page_len < int(value_states.shape[2]) else value_states
        ttnn.experimental.paged_fill_cache(self.paged_kv_cache_key, key_fill, chunk_page_table, batch_idx=0)
        ttnn.experimental.paged_fill_cache(self.paged_kv_cache_value, value_fill, chunk_page_table, batch_idx=0)
        ttnn.deallocate(key_states)
        ttnn.deallocate(value_states)

        # ttnn_gated_attention.py:313-326 and :121 _get_flexible_sdpa_program_config (q/k chunk 128 unless
        # QWEN9B_SDPA_QK64=1).
        qk = 64 if os.environ.get('QWEN9B_SDPA_QK64') == '1' else 128
        attn_output = ttnn.transformer.chunked_scaled_dot_product_attention(
            query_states, self.paged_kv_cache_key, self.paged_kv_cache_value, page_table,
            chunk_start_idx_tensor=chunk_start_idx_tensor, scale=self.scaling,
            program_config=sdpa_program_config(_grid(self.device), qk, qk),
            compute_kernel_config=self.sdpa_compute_kernel_config)
        ttnn.deallocate(query_states)
        return self._gate_and_output(attn_output, gate, ckc, None, T)

    def forward_decode(self, x: Any, cos: Any, sin: Any, cur_pos_tensor: Any, page_table: Any) -> Any:
        """Branch B paged decode (attention/decode.py): x [1, 1, dim] -> [1, 1, dim]; cos/sin [1, 1, 64];
        cur_pos_tensor [B] int32; page_table [B, max_blocks] int32."""
        assert self.paged_kv_cache_key is not None, 'call set_paged_kv_cache first'
        B = int(x.shape[0])
        assert int(x.shape[1]) == 1, 'decode needs T == 1'
        mc = ttnn.L1_MEMORY_CONFIG  # gated_attention.py:57
        ckc = self.compute_kernel_config_decode
        Hkv, D = self.num_kv_heads, self.head_dim
        query_states, key_states, value_states, gate = self._qkv(x, ckc, mc)

        # ttnn_gated_attention.py:284-287: T == 1 with 3D cos/sin reshapes them to [B, 1, 1, 64].
        if len(cos.shape) == 3:
            if IS_POLARIS:
                # SHIM-GAP: [B, 1, 64] -> [B, 1, 1, 64] keeps the last two dims, a metadata-only view on hardware
                # (reshape.cpp this_is_view), but the shim's TILE reshape always emits Untilize + Tilize.
                cos_4d = ttnn.unsqueeze(cos, 1)
                sin_4d = ttnn.unsqueeze(sin, 1)
            else:
                cos_4d = ttnn.reshape(cos, [int(cos.shape[0]), 1, 1, int(cos.shape[-1])])
                sin_4d = ttnn.reshape(sin, [int(sin.shape[0]), 1, 1, int(sin.shape[-1])])
        else:
            cos_4d, sin_4d = cos, sin
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos_4d, sin_4d)

        # ttnn_gated_attention.py:345-364: [1, B, n_kv, D] height-sharded on B cores for paged_update_cache.
        k_for_paged = ttnn.reshape(key_states, [1, B, Hkv, D])
        v_for_paged = ttnn.reshape(value_states, [1, B, Hkv, D])
        shard_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(B - 1, 0))})
        shard_spec = ttnn.ShardSpec(shard_grid, [32, D], ttnn.ShardOrientation.ROW_MAJOR)
        sharded_mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard_spec)
        if IS_POLARIS:
            # SHIM-GAP: the shim's to_memory_config does not model interleaved -> sharded (it emits no op);
            # hardware dispatches it to InterleavedToSharded, which ttnn.interleaved_to_sharded emits.
            k_sharded = ttnn.interleaved_to_sharded(k_for_paged, sharded_mc)
            v_sharded = ttnn.interleaved_to_sharded(v_for_paged, sharded_mc)
        else:
            k_sharded = ttnn.to_memory_config(k_for_paged, sharded_mc)
            v_sharded = ttnn.to_memory_config(v_for_paged, sharded_mc)
        ttnn.experimental.paged_update_cache(self.paged_kv_cache_key, k_sharded, update_idxs_tensor=cur_pos_tensor,
                                             page_table=page_table)
        ttnn.experimental.paged_update_cache(self.paged_kv_cache_value, v_sharded,
                                             update_idxs_tensor=cur_pos_tensor, page_table=page_table)

        # ttnn_gated_attention.py:366-382; the program config is :141 (8x8 grid, q 32 / k 64) and no compute kernel
        # config is passed (tt-metal: custom configs break paged decode SDPA on Blackhole).
        q_decode = ttnn.transpose(query_states, 1, 2)
        q_decode = ttnn.to_memory_config(q_decode, ttnn.DRAM_MEMORY_CONFIG)
        attn_output = ttnn.transformer.paged_scaled_dot_product_attention_decode(
            q_decode, self.paged_kv_cache_key, self.paged_kv_cache_value, cur_pos_tensor=cur_pos_tensor,
            page_table_tensor=page_table, is_causal=True, scale=self.scaling,
            program_config=sdpa_program_config(ttnn.CoreCoord(8, 8), 32, 64))
        attn_output = ttnn.transpose(attn_output, 1, 2)
        ttnn.deallocate(query_states)
        return self._gate_and_output(attn_output, gate, ckc, mc, 1)
