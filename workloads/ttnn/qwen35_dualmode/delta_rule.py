#!/usr/bin/env python
# SPDX-FileCopyrightText: (C) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Dual-mode gated delta rule helpers for the Qwen3.5-9B Gated DeltaNet (GDN) layer.

Fresh port from tt-metal, single-device default paths only:
  - models/experimental/gated_attention_gated_deltanet/tt/ttnn_delta_rule_seq.py
    (chunk_gated_delta_rule_seq_adapter, chunk_gated_delta_rule_seq, _compute_L_inv_ttnn,
    _solve_lower_triangular_ttnn, create_chunk_masks_seq, _bmm_progcfg)
  - models/experimental/gated_attention_gated_deltanet/tt/ttnn_delta_rule_ops.py
    (l2_norm_ttnn, fused_decay_and_write_ttnn, recurrent_gated_delta_rule_decode_ttnn,
    recurrent_gated_delta_rule_decode_inplace_ttnn)

The ttnn call sequence, shapes, dtypes, layouts, memory configs and compute configs follow tt-metal. Where the
TT-Polaris shim lacks a call or its signature differs, the HW path keeps the tt-metal call and the TT-Polaris path
uses the closest substitute, marked ``SHIM-GAP``. Not ported: the legacy doubling inverse
(QWEN_GDN_INV_DOUBLING=1), the debug dumps (QWEN9B_GDN_DBG), the cached_masks=None fallback and the flat
qkv_head_dims / return_o_bh adapter forms (the single-device layer does not reach them).
"""
import os
from typing import Any, Callable, Optional, Sequence

IS_POLARIS = os.getenv('IRD_ARCH_NAME', '') == ''
if IS_POLARIS:
    import ttsim.front.ttnn as ttnn
else:
    import ttnn  # type: ignore[import-not-found, no-redef]

_TILE = 32
_DRAM = ttnn.DRAM_MEMORY_CONFIG
_L1 = ttnn.L1_MEMORY_CONFIG


# ---------------------------------------------------------------------------------------------------------------------
# Dual-mode call adapters. Each keeps the tt-metal call on HW; the TT-Polaris branch documents its SHIM-GAP.
# ---------------------------------------------------------------------------------------------------------------------

def tt_dtype(t: Any) -> Any:
    """The tensor's TT dtype: ``t.dtype`` on HW; on the shim ``t.dtype`` is numpy, the TT dtype is ``_ttnn_dtype``."""
    return t._ttnn_dtype if IS_POLARIS else t.dtype


def getitem(t: Any, spec: tuple) -> Any:
    """``t[spec]`` (ttnn.Tensor.__getitem__ -> ttnn.slice on HW)."""
    if IS_POLARIS:
        # SHIM-GAP: the shim Tensor has no __getitem__; ttnn.slice(slice=spec) emits the same single Slice.
        return ttnn.slice(t, slice=spec)
    return t[spec]


def zeros(shape: Sequence[int], dtype: Any, layout: Any, device: Any, memory_config: Any = None) -> Any:
    """``ttnn.zeros(shape, dtype=, layout=, device=, memory_config=)`` (a device allocation, no device op)."""
    if IS_POLARIS:
        # SHIM-GAP: shim ttnn.zeros takes no memory_config; set the tensor's memory config directly.
        t = ttnn.zeros(list(shape), dtype=dtype, layout=layout, device=device)
        if memory_config is not None:
            t._memory_config = memory_config
        return t
    return ttnn.zeros(list(shape), dtype=dtype, layout=layout, device=device,  # type: ignore[call-arg]
                      memory_config=memory_config)


def host_upload(build: Callable[[], Any], shape: Sequence[int], dtype: Any, device: Any,
                memory_config: Any = None, replicate: bool = False) -> Any:
    """``ttnn.from_torch(build(), dtype=, layout=TILE, device=[, mesh_mapper=][, memory_config=])``.

    On HW this is a host-to-device write, not a device op. TT-Polaris has no torch and no from_torch, so it
    allocates a same-shape / dtype / layout / memory-config device tensor, which emits no op either."""
    if IS_POLARIS:
        return zeros(shape, dtype, ttnn.TILE_LAYOUT, device, memory_config)
    kwargs: dict[str, Any] = {'dtype': dtype, 'layout': ttnn.TILE_LAYOUT, 'device': device}
    if replicate:
        kwargs['mesh_mapper'] = ttnn.ReplicateTensorToMesh(device)
    if memory_config is not None:
        kwargs['memory_config'] = memory_config
    return ttnn.from_torch(build(), **kwargs)


def typecast(t: Any, dtype: Any, memory_config: Any = None) -> Any:
    """``ttnn.typecast(t, dtype[, memory_config=])``."""
    if IS_POLARIS:
        # SHIM-GAP: shim ttnn.typecast takes no memory_config; set it on the output.
        out = ttnn.typecast(t, dtype)
        if memory_config is not None and out is not t:
            out._memory_config = memory_config
        return out
    if memory_config is None:
        return ttnn.typecast(t, dtype)
    return ttnn.typecast(t, dtype, memory_config=memory_config)  # type: ignore[call-arg]


def silu(x: Any, memory_config: Any = None) -> Any:
    """``ttnn.silu(x, memory_config=)``."""
    if IS_POLARIS:
        # SHIM-GAP: shim ttnn.silu takes no memory_config and emits Sigmoid + Mul where HW runs one unary op.
        out = ttnn.silu(x)
        if memory_config is not None:
            out._memory_config = memory_config
        return out
    return ttnn.silu(x, memory_config=memory_config)  # type: ignore[call-arg]


def rms_norm(x: Any, weight: Any = None, epsilon: float = 1e-5, memory_config: Any = None) -> Any:
    """``ttnn.rms_norm(x, weight=, epsilon=, memory_config=)``."""
    if IS_POLARIS:
        # SHIM-GAP: the shim names the gamma kwarg weight_tensor (real ttnn: weight), and its LayerNormalization
        # needs a gamma input; a gamma-free call (l2_norm_ttnn) passes a [K] bf16 stand-in gamma, so the op
        # reads one extra K-element input that HW does not.
        if weight is None:
            weight = zeros([x.shape[-1]], ttnn.bfloat16, ttnn.TILE_LAYOUT, x.device)
        return ttnn.rms_norm(x, weight_tensor=weight, epsilon=epsilon, memory_config=memory_config)
    return ttnn.rms_norm(x, weight=weight, epsilon=epsilon, memory_config=memory_config)  # type: ignore[call-arg]


def sum_keepdim(x: Any, memory_config: Any = None) -> Any:
    """``ttnn.sum(x, dim=-1, keepdim=True, memory_config=)``."""
    out = ttnn.sum(x, dim=-1, keepdim=True, memory_config=memory_config)
    if IS_POLARIS:
        # SHIM-GAP: the shim Sum shape inference drops the reduced dim even with keepdim=True; restore the
        # [..., 1] shape on the output tensor (the one Sum op and its element counts are unchanged).
        out.set_shape(list(x.shape[:-1]) + [1])
    return out


def move(t: Any) -> Any:
    """``ttnn.move(t)`` (one MoveDeviceOperation on HW)."""
    if IS_POLARIS:
        # SHIM-GAP: the shim exports no ttnn.move; its private Move op builder emits the same single Move.
        from ttsim.front.ttnn.op import _move
        return _move(t)
    return ttnn.move(t)  # type: ignore[attr-defined]


def repeat(t: Any, shape: Sequence[int], memory_config: Any = None) -> Any:
    """``ttnn.repeat(t, ttnn.Shape(shape), memory_config=)``."""
    if IS_POLARIS:
        # SHIM-GAP (known): shim ttnn.repeat emits no op and takes no memory_config; HW emits one Repeat.
        out = ttnn.repeat(t, list(shape))
        out.layout = t.get_layout()
        out._ttnn_dtype = tt_dtype(t)
        if memory_config is not None:
            out._memory_config = memory_config
        return out
    return ttnn.repeat(t, ttnn.Shape(list(shape)), memory_config=memory_config)  # type: ignore[call-arg]


def unary_exp() -> Any:
    """``ttnn.UnaryOpType.EXP`` for a binary op's fused input activation."""
    if IS_POLARIS:
        # SHIM-GAP: shim ttnn.UnaryOpType has no EXP member; the attr value is the tt-metal enum name.
        return 'EXP'
    return ttnn.UnaryOpType.EXP  # type: ignore[attr-defined]


def _hifi4_cfg() -> Any:
    # ttnn_delta_rule_seq.py:248 / :414 — HiFi4, no approx, fp32 dest, no packer L1 acc.
    return ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )


# ---------------------------------------------------------------------------------------------------------------------
# ttnn_delta_rule_ops.py
# ---------------------------------------------------------------------------------------------------------------------

def l2_norm_ttnn(x: Any, dim: int = -1, eps: float = 1e-6) -> Any:
    """ttnn_delta_rule_ops.py:228 — last-dim L2 norm as rms_norm(eps/K) * K**-0.5."""
    T = x.shape[1] if len(x.shape) >= 3 else x.shape[0]
    mc = _L1 if T <= 512 else _DRAM
    if dim not in (-1, len(x.shape) - 1):
        raise NotImplementedError('l2_norm_ttnn: only the last-dim (rms_norm) path is used by the GDN layer')
    K = x.shape[-1]
    normed = rms_norm(x, epsilon=eps / K)
    return ttnn.multiply(normed, K ** -0.5, memory_config=mc)


def _recurrent_read_query_program_config(device: Any, K: int, V: int) -> Any:
    """ttnn_delta_rule_ops.py:30 — progcfg for [BH,1,K] @ [BH,K,V]."""
    if IS_POLARIS:
        # SHIM-GAP: the shim has no MatmulMultiCoreReuseProgramConfig; the matmul runs with program_config=None.
        return None
    grid = device.compute_with_storage_grid_size()
    N_tiles = (V + _TILE - 1) // _TILE
    K_tiles = (K + _TILE - 1) // _TILE
    per_core_N = N_tiles
    return ttnn.MatmulMultiCoreReuseProgramConfig(  # type: ignore[attr-defined]
        compute_with_storage_grid_size=grid,
        in0_block_w=K_tiles,
        out_subblock_h=1,
        out_subblock_w=min(2, per_core_N) if per_core_N >= 2 else 1,
        per_core_M=1,
        per_core_N=per_core_N,
    )


def fused_decay_and_write_ttnn(h: Any, k_t: Any, delta: Any, decay_t: Any, beta_t: Any, device: Any = None,
                               apply_decay: bool = True) -> Any:
    """ttnn_delta_rule_ops.py:243 — h = decay*h + beta*(k outer delta)."""
    B, H, K, V = h.shape[0], h.shape[1], h.shape[2], h.shape[3]
    decay = ttnn.reshape(decay_t, [B, H, 1, 1], memory_config=_L1)
    beta_expanded = ttnn.reshape(beta_t, [B, H, 1, 1], memory_config=_L1)
    k_col = ttnn.reshape(k_t, [B, H, K, 1], memory_config=_L1)
    d_row = ttnn.reshape(delta, [B, H, 1, V], memory_config=_L1)
    k_col = ttnn.to_memory_config(k_col, _L1)
    d_row = ttnn.to_memory_config(d_row, _L1)
    matmul_compute_cfg = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi2,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )
    outer = ttnn.matmul(k_col, d_row, memory_config=_L1, compute_kernel_config=matmul_compute_cfg,
                        program_config=None)
    outer = ttnn.multiply(outer, beta_expanded, memory_config=_L1)
    if apply_decay:
        h = ttnn.multiply(h, decay, memory_config=_L1)
    return ttnn.add(h, outer, memory_config=_L1)


def recurrent_gated_delta_rule_decode_ttnn(q: Any, k: Any, v: Any, beta: Any, g: Any, scale: Optional[float] = None,
                                           initial_state: Any = None, device: Any = None,
                                           high_precision: bool = False) -> tuple[Any, Any]:
    """ttnn_delta_rule_ops.py:383 — T=1 decode. Returns o [B,1,H,V], state [B,H,K,V]."""
    B, H, K, V = q.shape[0], q.shape[2], q.shape[3], v.shape[3]
    if high_precision:
        q = typecast(q, ttnn.float32)
        k = typecast(k, ttnn.float32)
        v = typecast(v, ttnn.float32)
        beta = typecast(beta, ttnn.float32)
        g = typecast(g, ttnn.float32)

    q = l2_norm_ttnn(q, dim=-1)
    k = l2_norm_ttnn(k, dim=-1)
    if scale is None:
        scale = K ** -0.5
    q = ttnn.multiply(q, scale, memory_config=_L1)

    q_row = ttnn.reshape(q, [B, H, 1, K], memory_config=_L1)
    k_row = ttnn.reshape(k, [B, H, 1, K], memory_config=_L1)
    v_t = ttnn.reshape(v, [B, H, V], memory_config=_L1)
    beta_t = ttnn.reshape(beta, [B, H], memory_config=_L1)
    g_t = ttnn.reshape(g, [B, H], memory_config=_L1)

    h = initial_state
    if h is None:
        h = zeros([B, H, K, V], ttnn.float32 if high_precision else ttnn.bfloat16, ttnn.TILE_LAYOUT, device)
    elif high_precision and tt_dtype(h) != ttnn.float32:
        h = typecast(h, ttnn.float32)
    # ttnn_delta_rule_ops.py:435 — the [B,H,K,V] state is moved to L1 for the step.
    h = ttnn.to_memory_config(h, _L1)

    read_query_compute_cfg = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi2,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )
    read_query_prog_cfg = None
    if device is not None:
        try:
            read_query_prog_cfg = _recurrent_read_query_program_config(device, K, V)
        except Exception:
            pass

    # ttnn_delta_rule_ops.py:456 — decay exp(g) fused as the multiply's input-b activation (one op).
    g_bhkv = ttnn.reshape(g_t, [B, H, 1, 1], memory_config=_L1)
    h = ttnn.multiply(h, g_bhkv, input_tensor_b_activations=[unary_exp()], memory_config=_L1)

    v_read = ttnn.matmul(k_row, h, memory_config=_L1, program_config=read_query_prog_cfg,
                         compute_kernel_config=read_query_compute_cfg)
    v_read = ttnn.reshape(v_read, [B, H, V], memory_config=_L1)

    delta = ttnn.subtract(v_t, v_read, memory_config=_L1)
    k_t = ttnn.reshape(k_row, [B, H, K], memory_config=_L1)
    h = fused_decay_and_write_ttnn(h=h, k_t=k_t, delta=delta, decay_t=g_bhkv, beta_t=beta_t, device=device,
                                   apply_decay=False)

    o_t = ttnn.matmul(q_row, h, memory_config=_L1, program_config=read_query_prog_cfg,
                      compute_kernel_config=read_query_compute_cfg)
    o = ttnn.reshape(o_t, [B, 1, H, V], memory_config=_L1)
    return o, h


def recurrent_gated_delta_rule_decode_inplace_ttnn(q: Any, k: Any, v: Any, beta: Any, g: Any, state_buffer: Any,
                                                   scale: Optional[float] = None, device: Any = None,
                                                   high_precision: bool = False) -> tuple[Any, Any]:
    """ttnn_delta_rule_ops.py:484 — decode, then ttnn.copy the new state into the persistent buffer."""
    o, new_h = recurrent_gated_delta_rule_decode_ttnn(q=q, k=k, v=v, beta=beta, g=g, scale=scale,
                                                      initial_state=state_buffer, device=device,
                                                      high_precision=high_precision)
    ttnn.copy(new_h, state_buffer)
    ttnn.deallocate(new_h)
    return o, state_buffer


# ---------------------------------------------------------------------------------------------------------------------
# ttnn_delta_rule_seq.py
# ---------------------------------------------------------------------------------------------------------------------

def _bmm_progcfg(device: Any, mt: int, nt: int, kt: int) -> Any:
    """ttnn_delta_rule_seq.py:48 — per-chunk batched-matmul progcfg (None -> TTNN auto-config)."""
    if IS_POLARIS:
        # SHIM-GAP: the shim has no MatmulMultiCoreReuseProgramConfig; tt-metal's own fallback is None.
        return None
    if device is None or mt < 1 or nt < 1 or kt < 1:
        return None
    try:
        grid = device.compute_with_storage_grid_size()
        osb_h, osb_w, best = 1, 1, 0
        for h in range(1, mt + 1):
            if mt % h:
                continue
            for w in range(1, nt + 1):
                if nt % w:
                    continue
                if h * w <= 4 and h * w > best:
                    best, osb_h, osb_w = h * w, h, w
        in0_bw = 1
        for c in (4, 3, 2, 1):
            if c <= kt and kt % c == 0:
                in0_bw = c
                break
        return ttnn.MatmulMultiCoreReuseProgramConfig(  # type: ignore[attr-defined]
            compute_with_storage_grid_size=(grid.x, grid.y),
            in0_block_w=in0_bw,
            out_subblock_h=osb_h,
            out_subblock_w=osb_w,
            per_core_M=mt,
            per_core_N=nt,
        )
    except Exception:
        return None


def create_chunk_masks_seq(chunk_size: int, device: Any) -> dict[str, Any]:
    """ttnn_delta_rule_seq.py:208 — float32 [1,C,C] masks built once at init (from_torch on HW)."""
    def _from(make: Callable[[], Any], n: int) -> Any:
        def build() -> Any:
            m = make()
            return m.to(host_torch().float32).reshape(1, m.shape[-2], m.shape[-1])
        # Single device: mesh_mapper unset (ttnn_delta_rule_seq.py:217).
        return host_upload(build, [1, n, n], ttnn.float32, device, memory_config=_DRAM)

    def ones() -> Any:
        return host_torch().ones(chunk_size, chunk_size)

    return {
        'triu_ones': _from(lambda: host_torch().triu(ones(), diagonal=0), chunk_size),
        'tril_mask': _from(lambda: host_torch().tril(ones(), diagonal=0), chunk_size),
        'lower_causal': _from(lambda: host_torch().tril(ones(), diagonal=0), chunk_size),
        'eye': _from(lambda: host_torch().eye(chunk_size), chunk_size),
        'eye_32': _from(lambda: host_torch().eye(32), 32),
    }


def host_torch() -> Any:
    """torch, HW path only."""
    import torch  # type: ignore[import-not-found]
    return torch


def _solve_lower_triangular_ttnn(L: Any, eye_1cc: Any, mesh_device: Any) -> Any:
    """ttnn_delta_rule_seq.py:239 — batch L^-1 by the default Horner Neumann series (C-2 matmul steps)."""
    _hifi_cfg = _hifi4_cfg()
    mc = _L1
    C = L.shape[1]
    batch = L.shape[0]

    D_mat = ttnn.multiply(L, eye_1cc, memory_config=mc)
    D_diag = sum_keepdim(D_mat, memory_config=mc)
    D_inv_row = ttnn.reciprocal(D_diag, memory_config=mc)
    ttnn.deallocate(D_diag)
    # SHIM-GAP (known): shim ttnn.clone emits no op; HW emits one Clone here.
    D_inv_col = ttnn.clone(ttnn.reshape(D_inv_row, [batch, 1, C], memory_config=mc), memory_config=mc)

    L_strict = ttnn.subtract(L, D_mat, memory_config=mc)
    ttnn.deallocate(D_mat)
    N = ttnn.multiply(D_inv_row, L_strict, memory_config=mc)
    ttnn.deallocate(L_strict)

    if os.environ.get('QWEN_GDN_INV_DOUBLING', '0') != '0':
        raise NotImplementedError('QWEN_GDN_INV_DOUBLING (legacy doubling inverse) is not ported')

    neg_N = ttnn.neg(N, memory_config=mc)
    ttnn.deallocate(N)
    _eye = eye_1cc
    if batch > 1:
        _eye = repeat(eye_1cc, [batch, 1, 1], memory_config=mc)
    R = ttnn.add(_eye, neg_N, memory_config=mc)
    for _ in range(C - 2):  # ttnn_delta_rule_seq.py:323 — C=32 -> 30 steps
        NR = ttnn.matmul(neg_N, R, memory_config=mc, compute_kernel_config=_hifi_cfg)
        R_new = ttnn.add(_eye, NR, memory_config=mc)
        ttnn.deallocate(NR)
        ttnn.deallocate(R)
        R = R_new
    ttnn.deallocate(neg_N)
    if _eye is not eye_1cc:
        ttnn.deallocate(_eye)

    L_inv = ttnn.multiply(R, D_inv_col, memory_config=mc)
    ttnn.deallocate(R)
    ttnn.deallocate(D_inv_row)
    ttnn.deallocate(D_inv_col)
    return L_inv


def _compute_L_inv_ttnn(L_mat_4d: Any, BH: int, NC: int, C: int, mesh_device: Any, _cmc: Any = None,
                        eye_32: Any = None) -> Any:
    """ttnn_delta_rule_seq.py:341 — inverses of the Ct=C/32 diagonal 32x32 blocks, as [BH,NC,C,32]."""
    if eye_32 is None:
        raise NotImplementedError('_compute_L_inv_ttnn: the cached_masks=None fallback is not ported')
    Ct = C // 32
    batch = BH * NC
    L_flat = ttnn.reshape(L_mat_4d, [batch, C, C], memory_config=_cmc)

    diagonal_blocks = []
    for b in range(Ct):
        rs = b * 32
        block = ttnn.slice(L_flat, [0, rs, rs], [batch, rs + 32, rs + 32], memory_config=_cmc)
        diagonal_blocks.append(block)
    stacked_blocks = ttnn.concat(diagonal_blocks, dim=0, memory_config=_cmc)
    for block in diagonal_blocks:
        ttnn.deallocate(block)

    stacked_inv = _solve_lower_triangular_ttnn(stacked_blocks, eye_32, mesh_device)
    ttnn.deallocate(stacked_blocks)

    inv_blocks = []
    for b in range(Ct):
        bs = b * batch
        inv_blocks.append(ttnn.slice(stacked_inv, [bs, 0, 0], [bs + batch, 32, 32], memory_config=_cmc))
    L_inv_flat = ttnn.concat(inv_blocks, dim=1, memory_config=_cmc)
    for blk in inv_blocks:
        ttnn.deallocate(blk)
    ttnn.deallocate(stacked_inv)
    return ttnn.reshape(L_inv_flat, [BH, NC, C, 32], memory_config=_cmc)


def _valid_len_mask(BH: int, T: int, valid_len: Any, device: Any) -> Any:
    """ttnn_delta_rule_seq.py:441 — host-built float32 [BH,T,1] mask of the real positions (from_torch on HW)."""
    def build() -> Any:
        torch = host_torch()
        m = torch.zeros(BH, T, 1, dtype=torch.float32)
        if isinstance(valid_len, (list, tuple)):
            H = BH // len(valid_len)
            for b in range(len(valid_len)):
                m[b * H:(b + 1) * H, :int(valid_len[b]), :] = 1.0
        else:
            m[:, :valid_len, :] = 1.0
        return m
    return host_upload(build, [BH, T, 1], ttnn.float32, device)


def chunk_gated_delta_rule_seq(q: Any, k: Any, v: Any, beta: Any, g: Any, chunk_size: int = 128,
                               scale: Optional[float] = None, initial_state: Any = None, mesh_device: Any = None,
                               cached_masks: Optional[dict[str, Any]] = None,
                               valid_len: Any = None) -> tuple[Any, Any]:
    """ttnn_delta_rule_seq.py:395 — preprocessing + ttnn.transformer.gated_delta_attn_seq.

    q,k [BH,T,K], v [BH,T,V], beta [BH,T,1], g [BH,T] float32. Returns (o [BH,T,V], final_state [BH,K,V])."""
    if cached_masks is None:
        raise NotImplementedError('chunk_gated_delta_rule_seq: the cached_masks=None fallback is not ported')
    _hifi_cfg = _hifi4_cfg()
    BH, T, K = q.shape[0], q.shape[1], q.shape[2]
    V = v.shape[2]
    if scale is None:
        scale = K ** -0.5
    _bmm_cfg = _bmm_progcfg(mesh_device, chunk_size // _TILE, chunk_size // _TILE, K // _TILE)

    _is_per_row = isinstance(valid_len, (list, tuple))
    if _is_per_row or (valid_len is not None and valid_len < T):
        _m = _valid_len_mask(BH, T, valid_len, mesh_device)
        q = ttnn.multiply(q, _m, memory_config=None)
        k = ttnn.multiply(k, _m, memory_config=None)
        v = ttnn.multiply(v, _m, memory_config=None)
        beta = ttnn.multiply(beta, _m, memory_config=None)
        g = ttnn.reshape(g, [BH, T, 1], memory_config=None)
        g = ttnn.multiply(g, _m, memory_config=None)
        g = ttnn.reshape(g, [BH, T], memory_config=None)
        ttnn.deallocate(_m)

    q = ttnn.multiply(q, scale, memory_config=None)

    pad_len = (chunk_size - (T % chunk_size)) % chunk_size
    L = T + pad_len
    num_chunks = L // chunk_size
    batch = BH * num_chunks

    beta_flat = beta
    if pad_len > 0:
        zeros_q = zeros([BH, pad_len, K], ttnn.float32, ttnn.TILE_LAYOUT, mesh_device)
        zeros_v = zeros([BH, pad_len, V], ttnn.float32, ttnn.TILE_LAYOUT, mesh_device)
        zeros_beta = zeros([BH, pad_len, 1], ttnn.float32, ttnn.TILE_LAYOUT, mesh_device)
        q = ttnn.concat([q, zeros_q], dim=1, memory_config=None)
        k = ttnn.concat([k, zeros_q], dim=1, memory_config=None)
        v = ttnn.concat([v, zeros_v], dim=1, memory_config=None)
        beta_flat = ttnn.concat([beta_flat, zeros_beta], dim=1, memory_config=None)
        g_3d = ttnn.reshape(g, [BH, T, 1])
        zeros_g = zeros([BH, pad_len, 1], ttnn.float32, ttnn.TILE_LAYOUT, mesh_device)
        g_3d = ttnn.concat([g_3d, zeros_g], dim=1, memory_config=None)
        g = ttnn.reshape(g_3d, [BH, L])
        beta_flat = ttnn.reshape(beta_flat, [BH, L, 1])
    else:
        beta_flat = ttnn.reshape(beta_flat, [BH, L, 1])

    v_beta = ttnn.multiply(v, beta_flat, memory_config=None)
    k_beta = ttnn.multiply(k, beta_flat, memory_config=None)

    q_c = ttnn.reshape(q, [batch, chunk_size, K], memory_config=None)
    k_c = ttnn.reshape(k, [batch, chunk_size, K], memory_config=None)
    k_beta_c = ttnn.reshape(k_beta, [batch, chunk_size, K], memory_config=None)
    v_beta_c = ttnn.reshape(v_beta, [batch, chunk_size, V], memory_config=None)
    g_c = ttnn.reshape(g, [batch, chunk_size], memory_config=None)

    triu_ones = cached_masks['triu_ones']
    tril_mask = cached_masks['tril_mask']
    _eye_1cc = cached_masks['eye']
    lower_causal = cached_masks['lower_causal']
    _eye_32 = cached_masks.get('eye_32')

    _cmc = _DRAM if chunk_size > 64 else None

    # ---- decay preprocessing (ttnn_delta_rule_seq.py:532) ----
    triu_ones_2d = ttnn.reshape(triu_ones, [chunk_size, chunk_size], memory_config=None)
    decay = ttnn.matmul(g_c, triu_ones_2d, memory_config=None, compute_kernel_config=_hifi_cfg)
    decay_offset = getitem(decay, (slice(None), slice(0, 1)))
    decay_raw = decay
    decay = ttnn.subtract(decay_raw, decay_offset, memory_config=None)
    ttnn.deallocate(decay_offset)

    decay_exp = ttnn.reshape(ttnn.exp(ttnn.clip(decay_raw, min=-20.0, max=0.0), memory_config=None),
                             [batch, chunk_size, 1], memory_config=None)

    decay_col = ttnn.reshape(decay, [batch, chunk_size, 1], memory_config=None)
    decay_row = ttnn.reshape(decay, [batch, 1, chunk_size], memory_config=None)
    L_diff = ttnn.subtract(decay_col, decay_row, memory_config=_cmc)

    L_diff_masked = ttnn.multiply(L_diff, tril_mask, memory_config=_cmc)
    ttnn.deallocate(L_diff)
    L_diff_clamped = ttnn.clip(L_diff_masked, min=-20.0, max=0.0)
    ttnn.deallocate(L_diff_masked)
    L_mask = ttnn.multiply(ttnn.exp(L_diff_clamped, memory_config=_cmc), tril_mask, memory_config=_cmc)
    ttnn.deallocate(L_diff_clamped)

    # ---- kk = k_beta @ k.T (ttnn_delta_rule_seq.py:557) ----
    k_c = move(k_c)
    k_c_t = ttnn.transpose(k_c, 1, 2, memory_config=_cmc)
    kk = ttnn.matmul(k_beta_c, k_c_t, memory_config=_cmc, compute_kernel_config=_hifi_cfg, program_config=_bmm_cfg)
    ttnn.deallocate(k_c_t)

    if os.environ.get('QWEN_GDN_INV_DOUBLING', '0') != '0':
        raise NotImplementedError('QWEN_GDN_INV_DOUBLING (legacy doubling inverse) is not ported')
    # ttnn_delta_rule_seq.py:575 — L_mat = I + kk*L_mask - (1-alpha)*diag(kk*L_mask), default alpha 0.25.
    alpha = float(os.environ.get('QWEN_GDN_DIAG_ALPHA', '0.25'))
    kk_lmask = ttnn.multiply(kk, L_mask, memory_config=_cmc)
    ttnn.deallocate(kk)
    kk_diag = ttnn.multiply(kk_lmask, _eye_1cc, memory_config=_cmc)
    if alpha == 0.0:
        kk_reg = ttnn.subtract(kk_lmask, kk_diag, memory_config=_cmc)
    else:
        kk_drop = ttnn.multiply(kk_diag, 1.0 - alpha, memory_config=_cmc)
        kk_reg = ttnn.subtract(kk_lmask, kk_drop, memory_config=_cmc)
        ttnn.deallocate(kk_drop)
    ttnn.deallocate(kk_lmask)
    ttnn.deallocate(kk_diag)
    L_mat = ttnn.add(_eye_1cc, kk_reg, memory_config=_cmc)
    ttnn.deallocate(kk_reg)

    # ---- normalize to unit diagonal (ttnn_delta_rule_seq.py:594) ----
    D_mat = ttnn.multiply(L_mat, _eye_1cc, memory_config=_cmc)
    D_diag = sum_keepdim(D_mat, memory_config=_cmc)
    D_inv_row = ttnn.reciprocal(D_diag, memory_config=_cmc)
    ttnn.deallocate(D_diag)
    L_strict = ttnn.subtract(L_mat, D_mat, memory_config=_cmc)
    ttnn.deallocate(D_mat)
    ttnn.deallocate(L_mat)
    N = ttnn.multiply(D_inv_row, L_strict, memory_config=_cmc)
    ttnn.deallocate(L_strict)
    L_unit = ttnn.add(_eye_1cc, N, memory_config=_cmc)
    ttnn.deallocate(N)

    v_beta_sc = ttnn.multiply(D_inv_row, v_beta_c, memory_config=_cmc)
    k_beta_decay = ttnn.multiply(k_beta_c, decay_exp, memory_config=_cmc)
    k_bd_sc = ttnn.multiply(D_inv_row, k_beta_decay, memory_config=_cmc)
    ttnn.deallocate(k_beta_decay)
    ttnn.deallocate(D_inv_row)

    # ---- intra_attn = (q_decay @ k.T) * L_mask * lower_causal (ttnn_delta_rule_seq.py:619) ----
    decay_3d = ttnn.reshape(decay, [BH, num_chunks, chunk_size], memory_config=None)
    decay_last_raw = ttnn.reshape(ttnn.sum(g_c, dim=-1, memory_config=None), [BH, num_chunks, 1],
                                  memory_config=None)
    decay_last_normalized = ttnn.reshape(getitem(decay_3d, (slice(None), slice(None), slice(-1, None))),
                                         [BH, num_chunks, 1], memory_config=None)

    decay_raw_exp_4d = ttnn.reshape(decay_exp, [BH, num_chunks, chunk_size, 1], memory_config=_cmc)
    q_c_4d = ttnn.to_layout(ttnn.reshape(q_c, [BH, num_chunks, chunk_size, K], memory_config=None),
                            ttnn.TILE_LAYOUT, memory_config=_DRAM)
    q_decay_4d = ttnn.multiply(q_c_4d, decay_raw_exp_4d, memory_config=_cmc)
    ttnn.deallocate(decay_raw_exp_4d)

    decay_last_norm_4d = ttnn.reshape(decay_last_normalized, [BH, num_chunks, 1], memory_config=_cmc)
    decay_diff_3d = ttnn.subtract(decay_last_norm_4d, decay_3d, memory_config=_cmc)
    decay_diff_exp_4d = ttnn.reshape(ttnn.exp(ttnn.clip(decay_diff_3d, min=-20.0, max=0.0), memory_config=_cmc),
                                     [BH, num_chunks, chunk_size, 1], memory_config=_cmc)
    k_c_4d = ttnn.to_layout(ttnn.reshape(k_c, [BH, num_chunks, chunk_size, K], memory_config=None),
                            ttnn.TILE_LAYOUT, memory_config=_DRAM)
    k_decay_4d = ttnn.multiply(k_c_4d, decay_diff_exp_4d, memory_config=_cmc)
    ttnn.deallocate(decay_diff_exp_4d)
    k_decay_t_4d = ttnn.transpose(k_decay_4d, 2, 3, memory_config=_cmc)
    ttnn.deallocate(k_decay_4d)

    dl_exp_3d = ttnn.exp(ttnn.clip(decay_last_raw, min=-20.0, max=0.0), memory_config=_cmc)
    if tt_dtype(dl_exp_3d) != ttnn.float32:
        dl_exp_3d = typecast(dl_exp_3d, ttnn.float32, memory_config=_cmc)
    dl_exp_4d = ttnn.reshape(ttnn.to_layout(dl_exp_3d, ttnn.TILE_LAYOUT, memory_config=_DRAM),
                             [BH, num_chunks, 1, 1], memory_config=_DRAM)

    L_mask_4d = ttnn.reshape(L_mask, [BH, num_chunks, chunk_size, chunk_size], memory_config=None)
    L_mask_4d = ttnn.to_layout(L_mask_4d, ttnn.TILE_LAYOUT, memory_config=_DRAM)
    lower_causal_4d = ttnn.reshape(lower_causal, [1, 1, chunk_size, chunk_size], memory_config=None)
    combined_mask_4d = ttnn.multiply(L_mask_4d, lower_causal_4d, memory_config=_cmc)
    ttnn.deallocate(L_mask_4d)
    k_c_4d_t = ttnn.transpose(k_c_4d, 2, 3, memory_config=_cmc)
    qk_4d = ttnn.matmul(q_c_4d, k_c_4d_t, memory_config=_cmc, compute_kernel_config=_hifi_cfg,
                        program_config=_bmm_cfg)
    ttnn.deallocate(k_c_4d_t)
    intra_attn_4d = ttnn.multiply(qk_4d, combined_mask_4d, memory_config=_cmc)
    ttnn.deallocate(qk_4d)
    ttnn.deallocate(combined_mask_4d)

    def _to4d_f32(t: Any, d1: int, d2: int) -> Any:
        t4 = ttnn.reshape(t, [BH, num_chunks, d1, d2], memory_config=None)
        return ttnn.to_layout(t4, ttnn.TILE_LAYOUT, memory_config=_DRAM)

    L_unit_4d = _to4d_f32(L_unit, chunk_size, chunk_size)
    v_beta_sc_4d = _to4d_f32(v_beta_sc, chunk_size, V)
    k_bd_sc_4d = _to4d_f32(k_bd_sc, chunk_size, K)

    def _ensure_f32_dram(t: Any) -> Any:
        if tt_dtype(t) != ttnn.float32:
            t = typecast(t, ttnn.float32, memory_config=_DRAM)
        elif t.memory_config() != _DRAM:
            t = ttnn.to_memory_config(t, _DRAM)
        return t

    L_unit_4d = _ensure_f32_dram(L_unit_4d)
    v_beta_sc_4d = _ensure_f32_dram(v_beta_sc_4d)
    k_bd_sc_4d = _ensure_f32_dram(k_bd_sc_4d)
    intra_attn_4d = _ensure_f32_dram(intra_attn_4d)
    q_decay_4d = _ensure_f32_dram(q_decay_4d)
    k_decay_t_4d = _ensure_f32_dram(k_decay_t_4d)

    L_inv_4d = _compute_L_inv_ttnn(L_unit_4d, BH, num_chunks, chunk_size, mesh_device, _cmc, eye_32=_eye_32)

    S0_tt = None
    if initial_state is not None:
        S0_tt = typecast(ttnn.reshape(initial_state, [BH, K, V], memory_config=None), ttnn.float32,
                         memory_config=_DRAM)

    out_4d, final_state = ttnn.transformer.gated_delta_attn_seq(
        L_unit_4d, v_beta_sc_4d, k_bd_sc_4d, intra_attn_4d, q_decay_4d, k_decay_t_4d, dl_exp_4d, L_inv_4d,
        initial_state=S0_tt, memory_config=_DRAM,
    )
    ttnn.deallocate(L_inv_4d)

    # ttnn_delta_rule_seq.py:739 — to_layout without memory_config (the output is already TILE).
    if tt_dtype(out_4d) != ttnn.float32:
        out_4d = typecast(out_4d, ttnn.float32, memory_config=_L1)
    out_4d = ttnn.to_layout(out_4d, ttnn.TILE_LAYOUT)
    o = ttnn.reshape(out_4d, [BH, L, V], memory_config=_L1)
    if pad_len > 0:
        o = getitem(o, (slice(None), slice(None, T), slice(None)))
        o = ttnn.to_layout(o, ttnn.TILE_LAYOUT, memory_config=_L1)
    return o, final_state


def chunk_gated_delta_rule_seq_adapter(q: Any, k: Any, v: Any, beta: Any, g: Any, chunk_size: int = 128,
                                       scale: Optional[float] = None, initial_state: Any = None, device: Any = None,
                                       cached_masks: Optional[dict[str, Any]] = None,
                                       valid_len: Any = None) -> tuple[Any, Any]:
    """ttnn_delta_rule_seq.py:91 — [B,T,H,*] in -> (o [B,T,H,V], new_state [B,H,K,V] bf16).

    Only the head-split input form (qkv_head_dims=None, return_o_bh=False) that gated_deltanet_forward_ttnn uses."""
    B, T = q.shape[0], q.shape[1]
    H = v.shape[2]
    Hq = q.shape[2]
    K = q.shape[3]
    V = v.shape[3]
    BH = B * H

    q = l2_norm_ttnn(q, dim=-1)
    k = l2_norm_ttnn(k, dim=-1)

    def _tilize_f32(t: Any) -> Any:
        # ttnn_delta_rule_seq.py:134 — tilize + fp32 cast in one op.
        return ttnn.to_layout(t, ttnn.TILE_LAYOUT, dtype=ttnn.float32, memory_config=_DRAM)

    def _to_bhtd(t: Any, D: int, Hh: int) -> Any:  # [B,T,Hh,D] -> [B*Hh,T,D] float32 TILE
        t = ttnn.to_layout(t, ttnn.ROW_MAJOR_LAYOUT, memory_config=_L1)
        t = ttnn.reshape(t, [B, T, Hh, D])
        t = ttnn.permute(t, (0, 2, 1, 3))
        t = ttnn.reshape(t, [B * Hh, T, D])
        return _tilize_f32(t)

    def _to_bht(t: Any) -> Any:  # [B,T,H] -> [BH,T] float32 TILE
        t = ttnn.to_layout(t, ttnn.ROW_MAJOR_LAYOUT, memory_config=_L1)
        t = ttnn.reshape(t, [B, T, H])
        t = ttnn.permute(t, (0, 2, 1))
        t = ttnn.reshape(t, [BH, T])
        return _tilize_f32(t)

    q_bh = _to_bhtd(q, K, Hq)
    k_bh = _to_bhtd(k, K, Hq)
    v_bh = _to_bhtd(v, V, H)
    if Hq != H:
        rf = H // Hq
        q_bh = ttnn.repeat_interleave(q_bh, rf, dim=0)
        k_bh = ttnn.repeat_interleave(k_bh, rf, dim=0)
    g_bh = _to_bht(g)
    beta_bh = ttnn.reshape(_to_bht(beta), [BH, T, 1])

    s0 = None
    if initial_state is not None:
        s0 = ttnn.reshape(initial_state, [BH, K, V])

    o_bh, final_state = chunk_gated_delta_rule_seq(q_bh, k_bh, v_bh, beta_bh, g_bh, chunk_size=chunk_size,
                                                   scale=scale, initial_state=s0, mesh_device=device,
                                                   cached_masks=cached_masks, valid_len=valid_len)

    o = ttnn.to_layout(o_bh, ttnn.ROW_MAJOR_LAYOUT, memory_config=_L1)
    o = ttnn.reshape(o, [B, H, T, V])
    o = ttnn.permute(o, (0, 2, 1, 3))
    o = ttnn.to_layout(o, ttnn.TILE_LAYOUT, memory_config=_DRAM)

    new_state = ttnn.reshape(final_state, [B, H, K, V])
    _state_dtype = ttnn.float32 if os.environ.get('QWEN_GDN_FP32_STATE', '0') != '0' else ttnn.bfloat16
    if tt_dtype(new_state) != _state_dtype:
        new_state = typecast(new_state, _state_dtype, memory_config=_DRAM)
    return o, new_state
