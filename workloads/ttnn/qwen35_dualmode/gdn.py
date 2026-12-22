#!/usr/bin/env python
# SPDX-FileCopyrightText: (C) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Dual-mode Gated DeltaNet (GDN, linear attention) layer of Qwen3.5-9B, single device.

Fresh port from tt-metal:
  - models/demos/blackhole/qwen36/tt/gdn/gated_deltanet.py (Qwen36GatedDeltaNet: state, configs)
  - models/demos/blackhole/qwen36/tt/gdn/decode.py (recurrent_forward: the forward call and state copy-back)
  - models/demos/blackhole/qwen36/tt/gdn/weights.py (load_gdn_weights: weight shapes / dtypes / layouts)
  - models/demos/blackhole/qwen36/tt/gdn/fused_chunk.py (opt-in fused prefill: chunk_gated_delta_rule)
  - models/experimental/gated_attention_gated_deltanet/tt/ttnn_gated_deltanet.py (gated_deltanet_forward_ttnn)
The delta-rule cores (seq adapter, l2 norm, recurrent decode) are in delta_rule.py.

Only the branches the single-device Qwen3.5-9B layer reaches are ported: the mega-fused projection
(QKV + a + b + z in one [4096, 12352] matmul), the FIR causal conv on the fused QKV with the persistent conv state,
then the seq adapter (prefill, default), the fused chunk_gated_delta_rule (prefill, QWEN36_GDN_FUSED_PREFILL=1) or
the in-place recurrent step (decode). Not ported: stateless prefill, tp.py, the split q/k/v and ab-fused fallbacks.

Weights are config-only dummies (model_config.dummy_weight) with tt-metal's shapes, dtypes and layouts. Only the
device tensors the forward reads are created: the split qkv / a / b / z, ab-fused and per-stream conv-tap weights
that weights.py also builds are never read by this path and are omitted. Host-built constants (chunk masks, fused-op
const tiles, valid_len masks) keep tt-metal's torch + from_torch on HW and are plain device allocations on TT-Polaris.
"""
import os
from functools import partial
from typing import Any, Callable, Optional

from loguru import logger

from workloads.ttnn.qwen35_dualmode.delta_rule import (
    chunk_gated_delta_rule_seq_adapter,
    create_chunk_masks_seq,
    getitem,
    host_torch,
    host_upload,
    recurrent_gated_delta_rule_decode_inplace_ttnn,
    rms_norm,
    silu,
    tt_dtype,
    typecast,
    zeros,
)
from workloads.ttnn.qwen35_dualmode.model_config import Qwen35Args, dummy_weight, gdn_fused_prefill_enabled

IS_POLARIS = os.getenv('IRD_ARCH_NAME', '') == ''
if IS_POLARIS:
    import ttsim.front.ttnn as ttnn
else:
    import ttnn  # type: ignore[import-not-found, no-redef]

_DRAM = ttnn.DRAM_MEMORY_CONFIG
_L1 = ttnn.L1_MEMORY_CONFIG
_L1_SEQ_THRESHOLD = 512  # ttnn_gated_deltanet.py:20
_FUSED_CHUNK_SIZE = 32  # fused_chunk.py:36
_LONG_PREFILL_CHUNK_SIZE = 128  # gdn/config.py:18 — gated_delta_attn_seq supports only chunk 128
_S = slice(None)


def _seq_memory_config(seq_len: int) -> Any:
    """ttnn_gated_deltanet.py:23 — L1 for short sequences, DRAM (None) for long."""
    return _L1 if seq_len <= _L1_SEQ_THRESHOLD else None


# ---------------------------------------------------------------------------------------------------------------------
# Causal conv1d (ttnn_gated_deltanet.py), the two branches the mega-fused path reaches
# ---------------------------------------------------------------------------------------------------------------------

def _conv_new_state_select(B: int, K1: int, total_len: int, valid_len: Any, dtype: Any, device: Any) -> Any:
    """ttnn_gated_deltanet.py:200 — host-built one-hot [B, K-1, K-1+T] picking the real conv tail."""
    def build() -> Any:
        torch = host_torch()
        sel = torch.zeros(B, K1, total_len, dtype=torch.float32)
        if isinstance(valid_len, (list, tuple)):
            for bi in range(B):
                for j in range(K1):
                    sel[bi, j, int(valid_len[bi]) + j] = 1.0
        else:
            for j in range(K1):
                sel[:, j, valid_len + j] = 1.0
        return sel
    return host_upload(build, [B, K1, total_len], dtype, device)


def _causal_conv1d_fir(x: Any, kernel_size: int, device: Any, memory_config: Any, conv_state: Any,
                       weight_taps: list[Any], valid_len: Any = None) -> tuple[Any, Any]:
    """ttnn_gated_deltanet.py:136 — prefill depthwise causal conv1d + SiLU (T>1, conv_state set, no bias).

    Returns output [B,T,D] (DRAM) and new_state [B,K-1,D] (DRAM)."""
    mc = memory_config
    B, T = x.shape[0], x.shape[1]
    x_padded = ttnn.concat([conv_state, x], dim=1, memory_config=mc)

    total_len = (kernel_size - 1) + T
    if valid_len is None:
        new_state = getitem(x_padded, (_S, slice(total_len - (kernel_size - 1), None), _S))
        new_state = ttnn.to_layout(new_state, ttnn.TILE_LAYOUT)
        new_state = ttnn.to_memory_config(new_state, _DRAM)
    else:
        # ttnn_gated_deltanet.py:190 — one-hot matmul instead of a valid_len-dependent slice.
        sel_tt = _conv_new_state_select(B, kernel_size - 1, total_len, valid_len, tt_dtype(x_padded), device)
        xp = ttnn.to_layout(x_padded, ttnn.TILE_LAYOUT)
        new_state = ttnn.matmul(sel_tt, xp, memory_config=_DRAM)
        ttnn.deallocate(sel_tt)

    out = None
    for k in range(kernel_size):
        x_slice = getitem(x_padded, (_S, slice(k, k + T)))
        if k != 0:
            x_slice = ttnn.to_layout(x_slice, ttnn.TILE_LAYOUT)
        if out is None:
            out = ttnn.multiply(x_slice, weight_taps[k], memory_config=mc)
        else:
            out = ttnn.addcmul(out, x_slice, weight_taps[k], memory_config=mc)
    # ttnn_gated_deltanet.py:250 — no bias: standalone SiLU, output in DRAM.
    return silu(out, memory_config=_DRAM), new_state


def _causal_conv1d_decode_t1_inplace(x: Any, conv_buffer: Any, kernel_size: int, memory_config: Any,
                                     weight_taps: list[Any]) -> tuple[Any, Any]:
    """ttnn_gated_deltanet.py:110 — T=1 conv + SiLU; copies the shifted window back into conv_buffer."""
    mc = memory_config
    out = ttnn.multiply(x, weight_taps[kernel_size - 1], memory_config=mc)
    for k in range(kernel_size - 1):
        s_k = getitem(conv_buffer, (_S, slice(k, k + 1), _S))
        s_k = ttnn.to_layout(s_k, ttnn.TILE_LAYOUT)
        term = ttnn.multiply(s_k, weight_taps[k], memory_config=mc)
        out = ttnn.add(out, term, memory_config=mc)
    new_state = ttnn.concat([getitem(conv_buffer, (_S, slice(1, None), _S)), x], dim=1, memory_config=mc)
    new_state = ttnn.to_layout(new_state, ttnn.TILE_LAYOUT)
    ttnn.copy(new_state, conv_buffer)
    ttnn.deallocate(new_state)
    return silu(out, memory_config=mc), conv_buffer


# ---------------------------------------------------------------------------------------------------------------------
# Opt-in fused prefill (qwen36/tt/gdn/fused_chunk.py)
# ---------------------------------------------------------------------------------------------------------------------

def build_fused_const_tiles(device: Any, chunk_size: int = _FUSED_CHUNK_SIZE) -> tuple[Any, Any, Any, Any]:
    """fused_chunk.py:58 — float32 eye / tril / ones [1,1,C,C] and the quadrant masks [1,1,32,96]."""
    C = chunk_size

    def _quadrant_masks() -> Any:
        torch = host_torch()
        ii = torch.arange(32).unsqueeze(1)
        jj = torch.arange(32).unsqueeze(0)
        lo_i, lo_j = ii < 16, jj < 16
        qtl = (lo_i & lo_j).float()
        qbr = (~lo_i & ~lo_j).float()
        qbl = (~lo_i & lo_j).float()
        return torch.cat([qtl, qbr, qbl], dim=1)

    def _up(make: Callable[[], Any], rows: int, cols: int) -> Any:
        def build() -> Any:
            t = make()
            return t.reshape(1, 1, *t.shape)
        return host_upload(build, [1, 1, rows, cols], ttnn.float32, device, replicate=True)

    return (
        _up(lambda: host_torch().eye(C, dtype=host_torch().float32), C, C),
        _up(lambda: host_torch().tril(host_torch().ones(C, C, dtype=host_torch().float32)), C, C),
        _up(lambda: host_torch().ones(C, C, dtype=host_torch().float32), C, C),
        _up(_quadrant_masks, 32, 96),
    )


def mask_delta_inputs(q: Any, k: Any, v: Any, beta: Any, g: Any, valid_len: Any = None,
                      device: Any = None) -> tuple[Any, Any, Any, Any, Any]:
    """fused_chunk.py:235 — zero beta/g (and q/k/v) past valid_len; the masks=None branch."""
    B, T = q.shape[0], q.shape[1]
    _is_per_row = isinstance(valid_len, (list, tuple))
    if not (_is_per_row or (valid_len is not None and valid_len < T)):
        return q, k, v, beta, g

    def build_mask() -> Any:
        torch = host_torch()
        mt = torch.zeros(B, T, 1, dtype=torch.float32)
        if _is_per_row:
            for b in range(B):
                mt[b, :int(valid_len[b]), :] = 1.0
        else:
            mt[:, :valid_len, :] = 1.0
        return mt

    mq_shape = [B, T, 1] if len(q.shape) == 3 else [B, T, 1, 1]
    _m = host_upload(build_mask, [B, T, 1], ttnn.float32, device)
    beta = ttnn.multiply(beta, _m, memory_config=_DRAM)
    g = ttnn.multiply(g, _m, memory_config=_DRAM)
    _mq = host_upload(lambda: build_mask().reshape(*mq_shape), mq_shape, tt_dtype(q), device)
    q = ttnn.multiply(q, _mq, memory_config=_DRAM)
    k = ttnn.multiply(k, _mq, memory_config=_DRAM)
    v = ttnn.multiply(v, _mq, memory_config=_DRAM)
    ttnn.deallocate(_m)
    ttnn.deallocate(_mq)
    return q, k, v, beta, g


_logged_fused_path = False


def chunk_gated_delta_rule_fused_adapter(q: Any, k: Any, v: Any, beta: Any, g: Any, scale: Optional[float],
                                         initial_state: Any, device: Any, valid_len: Any,
                                         qkv_head_dims: tuple[int, int, int, int],
                                         const_tiles: Optional[tuple[Any, Any, Any, Any]]) -> tuple[Any, Any]:
    """fused_chunk.py:86 — flat q/k/v [B,T,H*D] path (flat_qkv_enabled() is hardcoded True, so no host l2 norm)."""
    global _logged_fused_path
    if not _logged_fused_path:
        logger.info('[GDN] fused chunk_gated_delta_rule active: chunk_size={}, flat_qkv=True', _FUSED_CHUNK_SIZE)
        _logged_fused_path = True
    B, T = q.shape[0], q.shape[1]
    Nk, Dk, Nv, Dv = qkv_head_dims
    beta = ttnn.reshape(beta, [B, T, Nv])
    g = ttnn.reshape(g, [B, T, Nv])
    q, k, v, beta, g = mask_delta_inputs(q, k, v, beta, g, valid_len=valid_len, device=device)

    s0 = None
    if initial_state is not None:
        s0 = ttnn.reshape(initial_state, [B, Nv, Dk, Dv])
        if tt_dtype(s0) != ttnn.float32:
            s0 = typecast(s0, ttnn.float32)

    extra: dict[str, Any] = {'num_key_heads': Nk} if Dk != Dv else {}
    _eye, _tril, _ones, _masks = const_tiles if const_tiles is not None else (None, None, None, None)
    o, final_state = ttnn.transformer.chunk_gated_delta_rule(
        q, k, v, g, beta, scale=scale, initial_state=s0, output_final_state=True, chunk_size=_FUSED_CHUNK_SIZE,
        output_head_major=False, program_config=None, eye=_eye, tril=_tril, ones=_ones, masks=_masks, **extra,
    )
    # fused_chunk.py:194 — token-major output comes back ROW_MAJOR; tilize to match the seq adapter.
    o = ttnn.to_layout(o, ttnn.TILE_LAYOUT)
    if tt_dtype(final_state) != ttnn.float32:
        final_state = typecast(final_state, ttnn.float32)
    return o, final_state


def chunk_gated_delta_rule_fused_gva_adapter(q: Any, k: Any, v: Any, beta: Any, g: Any, scale: Optional[float] = None,
                                             initial_state: Any = None, device: Any = None, valid_len: Any = None,
                                             const_tiles: Optional[tuple[Any, Any, Any, Any]] = None,
                                             **_: Any) -> tuple[Any, Any]:
    """fused_chunk.py:203 — GVA-repeated q/k/v [B,T,Nv,D] -> flat, fp32 gates, bf16 state out."""
    B, T, Nv, Dk = q.shape[0], q.shape[1], q.shape[2], q.shape[3]
    Dv = v.shape[3]

    def _flat(t: Any, D: int) -> Any:
        t = ttnn.to_layout(t, ttnn.ROW_MAJOR_LAYOUT, memory_config=_DRAM)
        t = ttnn.reshape(t, [B, T, Nv * D])
        return ttnn.to_layout(t, ttnn.TILE_LAYOUT, memory_config=_DRAM)

    def _gate(t: Any) -> Any:
        t = ttnn.reshape(t, [B, T, Nv])
        return t if tt_dtype(t) == ttnn.float32 else typecast(t, ttnn.float32)

    o, state = chunk_gated_delta_rule_fused_adapter(
        _flat(q, Dk), _flat(k, Dk), _flat(v, Dv), _gate(beta), _gate(g),
        scale=Dk ** -0.5 if scale is None else scale, initial_state=initial_state, device=device,
        valid_len=valid_len, qkv_head_dims=(Nv, Dk, Nv, Dv), const_tiles=const_tiles,
    )
    return o, typecast(state, ttnn.bfloat16)


# ---------------------------------------------------------------------------------------------------------------------
# The layer
# ---------------------------------------------------------------------------------------------------------------------

class GatedDeltaNet:
    """Qwen3.5-9B Gated DeltaNet layer (qwen36/tt/gdn/gated_deltanet.py Qwen36GatedDeltaNet), single device."""

    def __init__(self, args: Qwen35Args, device: Any, layer_num: int) -> None:
        self.device = device
        self.layer_num = layer_num
        self.num_heads = args.linear_num_key_heads  # 16
        self.num_v_heads = args.linear_num_value_heads  # 32
        self.head_k_dim = args.linear_key_head_dim  # 128
        self.head_v_dim = args.linear_value_head_dim  # 128
        self.conv_kernel_size = args.linear_conv_kernel_dim  # 4
        self.norm_eps = args.norm_eps
        self.q_dim = args.gdn_key_dim  # 2048
        self.k_dim = args.gdn_key_dim  # 2048
        self.v_dim = args.gdn_value_dim  # 4096
        self.long_prefill_chunk_size = _LONG_PREFILL_CHUNK_SIZE

        # gated_deltanet.py:40
        self.compute_kernel_config = ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.LoFi, fp32_dest_acc_en=True, packer_l1_acc=False)
        self.compute_kernel_config_decode = ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.LoFi, fp32_dest_acc_en=True, packer_l1_acc=True)

        # weights.py — mega-fused [dim, qkv | a | b | z] and out_proj [v_dim, dim], bf8 TILE DRAM.
        dim = args.dim
        self.mega_qkv_dim = self.q_dim + self.k_dim + self.v_dim  # 8192
        self.mega_a_dim = self.num_v_heads
        self.mega_b_dim = self.num_v_heads
        self.mega_g_dim = self.num_v_heads * self.head_v_dim
        mega_out = self.mega_qkv_dim + self.mega_a_dim + self.mega_b_dim + self.mega_g_dim  # 12352
        self.mega_fused_weight = dummy_weight([dim, mega_out], device, ttnn.bfloat8_b, memory_config=_DRAM)
        self.o_proj_weight = dummy_weight([self.v_dim, dim], device, ttnn.bfloat8_b, memory_config=_DRAM)
        # weights.py:192 — fused QKV conv taps, K x [1, 1, qkv_dim] bf16 TILE (from_torch default placement).
        self.fused_conv_weight_taps = [dummy_weight([1, 1, self.mega_qkv_dim], device, ttnn.bfloat16)
                                       for _ in range(self.conv_kernel_size)]
        # Qwen3.5 linear_attn conv1d has no bias, so weights.py leaves fused_conv_bias_dev None.
        # weights.py:96 load_1d — 1D bf16 TILE DRAM.
        self.dt_bias = dummy_weight([self.num_v_heads], device, ttnn.bfloat16, memory_config=_DRAM)
        self.o_norm_weight = dummy_weight([self.head_v_dim], device, ttnn.bfloat16, memory_config=_DRAM)
        if IS_POLARIS:
            # weights.py:156 computes A_neg = -exp(A_log) once at load; a load-time constant here, so the two
            # load-time device ops are not in the TT-Polaris graph.
            self.A_neg = dummy_weight([self.num_v_heads], device, ttnn.bfloat16, memory_config=_DRAM)
        else:
            A_log = dummy_weight([self.num_v_heads], device, ttnn.bfloat16, memory_config=_DRAM)
            self.A_neg = ttnn.neg(ttnn.exp(A_log))
        # weights.py:264 — gated_delta_attn_seq float32 masks, chunk 128.
        self.chunk_seq_masks = create_chunk_masks_seq(self.long_prefill_chunk_size, device)

        # gated_deltanet.py:53 — persistent B=1 state, updated in place.
        rec_shape = [1, self.num_v_heads, self.head_k_dim, self.head_v_dim]
        conv_shape = [1, self.conv_kernel_size - 1, self.mega_qkv_dim]
        self.recurrent_state = self._state_zeros(rec_shape)
        self.fused_conv_state = self._state_zeros(conv_shape)
        self._zero_recurrent = self._state_zeros(rec_shape)
        self._zero_conv = self._state_zeros(conv_shape)

        # gated_deltanet.py:70 — opt-in fused prefill (QWEN36_GDN_FUSED_PREFILL=1), read at construction.
        self.fused_prefill_fn: Optional[Callable[..., tuple[Any, Any]]] = None
        if gdn_fused_prefill_enabled():
            self.fused_prefill_fn = partial(chunk_gated_delta_rule_fused_gva_adapter,
                                            const_tiles=build_fused_const_tiles(device))

    def _state_zeros(self, shape: list[int]) -> Any:
        return zeros(shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, self.device, memory_config=_DRAM)

    def forward_prefill(self, x: Any, valid_len: Optional[int] = None) -> Any:
        """x [1, T, dim] TILE bf16 -> [1, T, dim]. valid_len: the real length of a right-padded bucket."""
        return self._recurrent_forward(x, mode='chunk', valid_len=valid_len)

    def forward_decode(self, x: Any) -> Any:
        """x [1, 1, dim] -> [1, 1, dim]."""
        return self._recurrent_forward(x, mode='recurrent')

    def reset_state_inplace(self) -> None:
        """gated_deltanet.py:81 — zero the state in place for a new sequence."""
        ttnn.copy(self._zero_recurrent, self.recurrent_state)
        ttnn.copy(self._zero_conv, self.fused_conv_state)

    def _recurrent_forward(self, x: Any, mode: str, valid_len: Optional[int] = None) -> Any:
        """decode.py:18 recurrent_forward (stateless=False): forward, then copy new state into the buffers."""
        chunk_size = self.long_prefill_chunk_size if mode == 'chunk' else 64
        output, new_state, new_fused_conv = self._gated_deltanet_forward(x, mode, chunk_size, valid_len)
        if new_state is not self.recurrent_state:
            if list(new_state.shape) != list(self.recurrent_state.shape):
                new_state = ttnn.reshape(new_state, list(self.recurrent_state.shape))
            ttnn.copy(new_state, self.recurrent_state)
            ttnn.deallocate(new_state)
        if new_fused_conv is not self.fused_conv_state:
            if new_fused_conv.layout != ttnn.TILE_LAYOUT:
                new_fused_conv = ttnn.to_layout(new_fused_conv, ttnn.TILE_LAYOUT)
            ttnn.copy(new_fused_conv, self.fused_conv_state)
            ttnn.deallocate(new_fused_conv)
        return output

    def _gated_deltanet_forward(self, hidden_states: Any, mode: str, chunk_size: int,
                                valid_len: Optional[int]) -> tuple[Any, Any, Any]:
        """ttnn_gated_deltanet.py:352 gated_deltanet_forward_ttnn, mega-fused branch (use_mega_fused is True)."""
        B, T = hidden_states.shape[0], hidden_states.shape[1]
        H, Hv, Dk, Dv = self.num_heads, self.num_v_heads, self.head_k_dim, self.head_v_dim
        q_dim, k_dim = self.q_dim, self.k_dim
        # ttnn_gated_deltanet.py:421 — valid_len forces DRAM.
        mc = None if valid_len is not None else _seq_memory_config(T)
        ckc = self.compute_kernel_config_decode if mode == 'recurrent' else self.compute_kernel_config

        mega_out = ttnn.linear(hidden_states, self.mega_fused_weight, memory_config=mc, compute_kernel_config=ckc)
        qa, ab, bg = self.mega_qkv_dim, self.mega_qkv_dim + self.mega_a_dim, \
            self.mega_qkv_dim + self.mega_a_dim + self.mega_b_dim
        qkv = ttnn.to_layout(getitem(mega_out, (_S, _S, slice(None, qa))), ttnn.TILE_LAYOUT)
        a_raw = ttnn.to_layout(getitem(mega_out, (_S, _S, slice(qa, ab))), ttnn.TILE_LAYOUT)
        b_raw = ttnn.to_layout(getitem(mega_out, (_S, _S, slice(ab, bg))), ttnn.TILE_LAYOUT)
        gate_raw = ttnn.to_layout(getitem(mega_out, (_S, _S, slice(bg, None))), ttnn.TILE_LAYOUT)
        ttnn.deallocate(mega_out)

        if T > 1:
            qkv, new_fused_conv_state = _causal_conv1d_fir(
                qkv, self.conv_kernel_size, self.device, mc, conv_state=self.fused_conv_state,
                weight_taps=self.fused_conv_weight_taps, valid_len=valid_len)
            # ttnn_gated_deltanet.py:473 — per-stream conv states for decode handoff (computed, unused here).
            for start, stop in ((None, q_dim), (q_dim, q_dim + k_dim), (q_dim + k_dim, None)):
                ttnn.to_layout(getitem(new_fused_conv_state, (_S, _S, slice(start, stop))), ttnn.TILE_LAYOUT)
        else:
            qkv, new_fused_conv_state = _causal_conv1d_decode_t1_inplace(
                qkv, self.fused_conv_state, self.conv_kernel_size, mc, weight_taps=self.fused_conv_weight_taps)

        q = ttnn.to_layout(getitem(qkv, (_S, _S, slice(None, q_dim))), ttnn.TILE_LAYOUT)
        k = ttnn.to_layout(getitem(qkv, (_S, _S, slice(q_dim, q_dim + k_dim))), ttnn.TILE_LAYOUT)
        v = ttnn.to_layout(getitem(qkv, (_S, _S, slice(q_dim + k_dim, None))), ttnn.TILE_LAYOUT)
        ttnn.deallocate(qkv)

        q = ttnn.reshape(q, [B, T, H, Dk], memory_config=mc)
        k = ttnn.reshape(k, [B, T, H, Dk], memory_config=mc)
        v = ttnn.reshape(v, [B, T, Hv, Dv], memory_config=mc)
        if Hv > H:  # ttnn_gated_deltanet.py:675 — GVA: repeat q, k to the value heads
            q = ttnn.repeat_interleave(q, Hv // H, dim=2)
            k = ttnn.repeat_interleave(k, Hv // H, dim=2)

        a = a_raw
        beta = ttnn.sigmoid(b_raw, memory_config=mc)
        a_biased = ttnn.add(a, self.dt_bias, memory_config=mc)
        sp = ttnn.softplus(a_biased, memory_config=mc)
        g = ttnn.multiply(self.A_neg, sp, memory_config=mc)

        if mode == 'chunk' and T > 1:
            delta_rule_fn = self.fused_prefill_fn or chunk_gated_delta_rule_seq_adapter
            o, new_state = delta_rule_fn(q=q, k=k, v=v, beta=beta, g=g, chunk_size=chunk_size,
                                         initial_state=self.recurrent_state, device=self.device,
                                         cached_masks=self.chunk_seq_masks, valid_len=valid_len)
        elif T == 1:
            o, new_state = recurrent_gated_delta_rule_decode_inplace_ttnn(
                q=q, k=k, v=v, beta=beta, g=g, state_buffer=self.recurrent_state, device=self.device)
        else:
            raise NotImplementedError('recurrent mode with T > 1 (recurrent_gated_delta_rule_ttnn) is not ported')

        # ttnn_gated_deltanet.py:757 — gated RMSNorm (rms_norm_gated_ttnn) + clip + out_proj.
        gate = ttnn.reshape(gate_raw, [B, T, Hv, Dv], memory_config=mc)
        x_normed = rms_norm(o, weight=self.o_norm_weight, epsilon=self.norm_eps, memory_config=mc)
        gate_act = silu(gate, memory_config=mc)
        gate_act = ttnn.clip(gate_act, min=-1e4, max=1e4)
        o = ttnn.multiply(x_normed, gate_act, memory_config=mc)

        o = ttnn.clip(o, min=-1e4, max=1e4, memory_config=mc)
        o = ttnn.reshape(o, [B, T, Hv * Dv], memory_config=mc)
        if mc is not None:
            o = ttnn.to_memory_config(o, mc)
        o = ttnn.linear(o, self.o_proj_weight, memory_config=mc, compute_kernel_config=ckc)
        return o, new_state, new_fused_conv_state
