#!/usr/bin/env python
# SPDX-FileCopyrightText: (C) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Dual-mode Qwen3.5-9B vision tower: vision blocks, attention, MLP, patch merger.

Ported fresh from tt-metal models/demos/blackhole/qwen36/tt/vision/ (model.py, vision_block.py,
vision_attention.py, vision_mlp.py, patch_merger.py, vision_distributed_layernorm.py, vision_layernorm.py,
vision_model_config.py), single device only.

Single-device reductions of the tensor-parallel tt-metal code:
  - tt_all_reduce returns its input unchanged on a [1, 1] mesh (models/ttt_compat/tt/ccl.py:162-165), so the
    all-reduce after the WO / FF2 / merger FC2 matmuls is dropped.
  - DistributedLayerNorm runs the plain LayerNorm when the device is not multi-chip
    (vision_distributed_layernorm.py:56-59), so there is no all-gather before a norm.
  - Every ShardTensor2dMesh weight is the whole tensor (TP = 1): no per-device chunk loop.

Precision follows the tt-metal default for a model without a model_params decoder config: VisionModelArgs
builds DecodersPrecision.accuracy (models/ttt_compat/tt/model_config.py:817-818), and for a Qwen3.5 model name
ModelOptimizations.accuracy sets KV_CACHE = BF16 and LI_QKV_PREFILL / SDPA_PREFILL / LI_O_PREFILL = HiFi4
(model_config.py:294-310); ACTIVATION stays None (model_config.py:419).

Weights are config-only dummies (model_config.dummy_weight) in both modes; values are irrelevant to perf.
"""
import math
import os
import sys
from typing import Any

sys.path.append(os.path.join(os.path.dirname(__file__), '../../..'))

from loguru import logger

from workloads.ttnn.qwen35_dualmode.model_config import IS_POLARIS, Qwen35VisionArgs, dummy_weight

if IS_POLARIS:
    import ttsim.front.ttnn as ttnn
else:
    import ttnn  # type: ignore[import-not-found, no-redef]

TILE = 32
# ModelArgs.MAX_QKV_MM_SEQ_LEN (models/ttt_compat/tt/model_config.py:636).
MAX_QKV_MM_SEQ_LEN = 2048
# DropInVisionTransformer pads the patch count to the next multiple of 2048, always adding at least one
# row (tt/vision/model.py:244): 1024 -> 2048, 2048 -> 4096.
PATCH_PAD_MULTIPLE = 2048


def padded_seq_len(image_patches: int) -> int:
    """Padded patch count the tower runs on (tt/vision/model.py:244)."""
    return ((image_patches // PATCH_PAD_MULTIPLE) + 1) * PATCH_PAD_MULTIPLE


def _ckc(math_fidelity: Any, approx: bool, fp32_acc: bool, packer_l1_acc: bool) -> Any:
    return ttnn.WormholeComputeKernelConfig(
        math_fidelity=math_fidelity, math_approx_mode=approx,
        fp32_dest_acc_en=fp32_acc, packer_l1_acc=packer_l1_acc,
    )


# ModelArgs compute kernel configs (models/ttt_compat/tt/model_config.py:959-970).
CKC_HIFI2_FP16 = _ckc(ttnn.MathFidelity.HiFi2, False, False, True)
CKC_HIFI4 = _ckc(ttnn.MathFidelity.HiFi4, False, True, True)
# Interleaved LayerNorm config (tt/vision/vision_layernorm.py:108-113).
CKC_LAYERNORM = _ckc(ttnn.MathFidelity.HiFi4, False, False, False)


def _tt_dtype(t: Any) -> Any:
    """TT dtype of a tensor: the shim keeps it in _ttnn_dtype (its .dtype is numpy)."""
    return t._ttnn_dtype if IS_POLARIS else t.dtype


def _resolve_shape(t: Any, shape: list[int]) -> list[int]:
    shape = [int(d) for d in shape]
    if -1 in shape:
        known = math.prod(d for d in shape if d != -1)
        shape[shape.index(-1)] = math.prod(int(d) for d in t.shape) // known
    return shape


def _view_reshape(t: Any, shape: list[int]) -> Any:
    """A tt-metal ttnn.reshape that keeps the last dim on tile-aligned rows.

    Real ttnn performs it as a metadata view with no device op (ttnn reshape.cpp:841-851).
    """
    if IS_POLARIS:
        # SHIM-GAP: the shim lowers every TILE reshape to Untilize + TilizeWithValPadding. relabel_shape is the
        # shim's model of ttnn::experimental::view (no op). Each call site's tensor has exactly one consumer.
        return ttnn.relabel_shape(t, _resolve_shape(t, shape))
    return ttnn.reshape(t, shape)


def _add(a: Any, b: Any, *, memory_config: Any = None, dtype: Any = None) -> Any:
    """ttnn.add with tt-metal's output dtype: dtype, else input_a's dtype (binary_ng_device_operation.cpp:459)."""
    if IS_POLARIS and dtype is None:
        # SHIM-GAP: the shim gives a mixed bf16 + bf8 add the bf8 dtype; HW keeps input_a's dtype.
        dtype = _tt_dtype(a)
    kw: dict[str, Any] = {}
    if memory_config is not None:
        kw['memory_config'] = memory_config
    if dtype is not None:
        kw['dtype'] = dtype
    return ttnn.add(a, b, **kw)


def _tt_all_reduce(x: Any) -> Any:
    """tt_all_reduce on a [1, 1] mesh returns its input (models/ttt_compat/tt/ccl.py:162-165)."""
    return x


def _is_blackhole(device: Any) -> bool:
    return bool(ttnn.device.is_blackhole(device))  # type: ignore[attr-defined]


def _get_out_subblock_w(per_core_n: int, out_subblock_h: int) -> int:
    """models/ttt_compat/tt/common.py:672-681."""
    out_subblock_w = 4
    while out_subblock_w > 1:
        if out_subblock_w * out_subblock_h <= 4 and per_core_n % out_subblock_w == 0:
            break
        out_subblock_w -= 1
    return out_subblock_w


def _find_prefill_grid(row_tiles: int, col_tiles: int) -> tuple[int, int]:
    """ModelArgs.find_prefill_grid (models/ttt_compat/tt/model_config.py:3927-3951)."""
    rows = next(i for i in range(8, 0, -1) if row_tiles % i == 0)
    cols = next(i for i in range(8, 0, -1) if col_tiles % i == 0)
    return rows, cols


class VisionLayerNorm:
    """Interleaved LayerNorm (tt/vision/vision_layernorm.py); weight and bias are [1, 32, dim] bf16."""

    def __init__(self, device: Any, dim: int, eps: float) -> None:
        self.eps = eps
        # vision_layernorm.py:28-56: weight/bias expanded to [1, SHARD_HEIGHT=32, dim], bf16 (callers pass
        # weight_dtype=ttnn.bfloat16, vision_block.py:72), TILE, DRAM.
        self.weight = dummy_weight((1, TILE, dim), device, ttnn.bfloat16, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        self.bias = dummy_weight((1, TILE, dim), device, ttnn.bfloat16, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def __call__(self, x: Any) -> Any:
        return ttnn.layer_norm(x, weight=self.weight, bias=self.bias, epsilon=self.eps,
                               compute_kernel_config=CKC_LAYERNORM)


class VisionAttention:
    """tt/vision/vision_attention.py forward_prefill, non-causal, TP = 1."""

    def __init__(self, args: Qwen35VisionArgs, device: Any, transformation_mats: dict[str, Any]) -> None:
        self.device = device
        self.hidden_size = args.hidden_size
        self.n_heads = args.num_heads
        self.n_kv_heads = args.num_heads  # vision_model_config.py:45
        self.head_dim = args.head_dim
        self.padded_head_dim = math.ceil(self.head_dim / TILE) * TILE  # 72 -> 96 (vision_attention.py:101)
        self.qkv_size = (self.n_heads + 2 * self.n_kv_heads) * self.padded_head_dim
        self.transformation_mats = transformation_mats
        self.scale = self.head_dim ** -0.5
        self.activation_dtype = None  # TensorGroup.ACTIVATION
        self.kv_cache_dtype = ttnn.bfloat16  # TensorGroup.KV_CACHE under accuracy (model_config.py:298)

        # wqkv is hard-coded bfloat8_b (vision_attention.py:185-193); its bias too (:209-217).
        self.wqkv = dummy_weight((1, 1, self.hidden_size, self.qkv_size), device, ttnn.bfloat8_b,
                                 memory_config=ttnn.DRAM_MEMORY_CONFIG)
        self.wqkv_bias = dummy_weight((self.qkv_size,), device, ttnn.bfloat8_b, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        # wo / wo bias use the tower dtype bfloat8_b (vision_attention.py:240-262; model.py:170).
        self.wo = dummy_weight((1, 1, self.n_heads * self.padded_head_dim, self.hidden_size), device,
                               ttnn.bfloat8_b, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        self.wo_bias = dummy_weight((self.hidden_size,), device, ttnn.bfloat8_b, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    # ---- HW program configs (the shim ignores program_config, so None on TT-Polaris) ----
    def _qkv_program_config(self, seq_len: int) -> Any:
        """vision_attention.py:268-282."""
        if IS_POLARIS:
            return None
        return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(  # type: ignore[attr-defined]
            compute_with_storage_grid_size=(8, 8),
            in0_block_w=1,
            out_subblock_h=1,
            out_subblock_w=1,
            per_core_M=max(1, 8 if seq_len >= MAX_QKV_MM_SEQ_LEN else math.ceil(seq_len / TILE / 8)),
            per_core_N=math.ceil(self.qkv_size / 32 / 8),
            transpose_mcast=False,
            fused_activation=None,
            fuse_batch=seq_len <= MAX_QKV_MM_SEQ_LEN,
        )

    def _sdpa_program_config(self, seq_len: int) -> Any:
        """ModelArgs.get_attn_sdpa_prefill_program_config, chunk_start_idx None (model_config.py:1700-1746)."""
        if IS_POLARIS:
            return None
        chunk = 256 if seq_len >= 2048 else 64
        if _is_blackhole(self.device):
            grid = self.device.compute_with_storage_grid_size()
            grid_size: Any = (grid.x, grid.y)
        else:
            grid_size = (8, 8)
        return ttnn.SDPAProgramConfig(  # type: ignore[attr-defined]
            compute_with_storage_grid_size=grid_size, exp_approx_mode=False,
            q_chunk_size=chunk, k_chunk_size=chunk,
        )

    def _wo_program_config(self, seq_len: int) -> Any:
        """VISION_WO_PREFILL_PROGCFG (vision_model_config.py:59-69) via ModelArgs.matmul_config (model_config.py:3785)."""
        if IS_POLARIS:
            return None
        m = min(seq_len, 2048)
        k = n = self.hidden_size
        # tt-metal passes the row count (not tiles) as row_tiles here; mirrored as written.
        grid_size = _find_prefill_grid(m, n // TILE)
        per_core_n = math.ceil(n / (TILE * grid_size[0]))
        return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(  # type: ignore[attr-defined]
            compute_with_storage_grid_size=grid_size,
            in0_block_w=k // 1024,
            out_subblock_h=1,
            out_subblock_w=_get_out_subblock_w(per_core_n, 1),
            per_core_M=math.ceil(m / (TILE * grid_size[1])),
            per_core_N=per_core_n,
            transpose_mcast=False,
            fused_activation=None,
            fuse_batch=seq_len <= 1024,
        )

    def _pad_rot_mat(self, t: Any, value: float) -> Any:
        """vision_attention.py:343-347: pad cos/sin from head_dim to padded_head_dim."""
        shape = [int(d) for d in t.shape]
        if IS_POLARIS:
            # SHIM-GAP: HW ttnn.pad on a TILE tensor whose padded shape already covers the request runs
            # fill_implicit_tile_padding (a FillPad device op) plus a view (ttnn pad.cpp:612-614). The shim has no
            # FillPad op; a padded tensor of the same shape/dtype/layout stands in (no op recorded).
            return ttnn.zeros(shape[:-1] + [self.padded_head_dim], dtype=_tt_dtype(t), layout=ttnn.TILE_LAYOUT,
                              device=self.device)
        return ttnn.pad(t, (shape[0], shape[1], shape[2], self.padded_head_dim), (0, 0, 0, 0), value)

    def forward(self, x_11SH: Any, rot_mats: list[Any]) -> Any:
        seq_len = int(x_11SH.shape[-2])
        assert seq_len % 128 == 0 and seq_len > 0, 'Seqlen must be divisible by 128'

        if seq_len > MAX_QKV_MM_SEQ_LEN:
            if seq_len % MAX_QKV_MM_SEQ_LEN != 0:
                raise ValueError(f'seq_len {seq_len} must be divisible by {MAX_QKV_MM_SEQ_LEN}')
            x_11SH = _view_reshape(x_11SH, [1, seq_len // MAX_QKV_MM_SEQ_LEN, MAX_QKV_MM_SEQ_LEN, -1])

        xqkv_fused = ttnn.linear(
            x_11SH, self.wqkv, dtype=self.activation_dtype, memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=CKC_HIFI4, program_config=self._qkv_program_config(seq_len),
        )
        # tt-metal `xqkv_fused + self.wqkv_bias_prefill` (vision_attention.py:313-314): a plain ttnn.add.
        xqkv_fused = _add(xqkv_fused, self.wqkv_bias)
        if seq_len > MAX_QKV_MM_SEQ_LEN:
            xqkv_fused = _view_reshape(xqkv_fused, [1, 1, seq_len, -1])
        ttnn.deallocate(x_11SH)

        q_pre, k_pre, v_heads = ttnn.experimental.nlp_create_qkv_heads(
            xqkv_fused, num_heads=self.n_heads, num_kv_heads=self.n_kv_heads,
            transpose_k_heads=False, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        ttnn.deallocate(xqkv_fused)  # q_norm / k_norm are the identity for this tower (vision_attention.py:224-229)

        if _tt_dtype(q_pre) != ttnn.bfloat16:
            q_pre = ttnn.typecast(q_pre, dtype=ttnn.bfloat16)
        if self.head_dim != self.padded_head_dim:
            rot_mats = [self._pad_rot_mat(rot_mats[0], 1.0), self._pad_rot_mat(rot_mats[1], 0.0)]
        q_heads = ttnn.experimental.rotary_embedding_llama(
            q_pre, rot_mats[0], rot_mats[1], self.transformation_mats['prefill'], is_decode_mode=False,
        )
        ttnn.deallocate(q_pre)
        if _tt_dtype(k_pre) != ttnn.bfloat16:
            k_pre = ttnn.typecast(k_pre, dtype=ttnn.bfloat16)
        k_heads = ttnn.experimental.rotary_embedding_llama(
            k_pre, rot_mats[0], rot_mats[1], self.transformation_mats['prefill'], is_decode_mode=False,
        )
        ttnn.deallocate(k_pre)

        q_8b = ttnn.typecast(q_heads, dtype=ttnn.bfloat8_b)
        ttnn.deallocate(q_heads)
        # kv_cache_dtype is bf16 here, so this is a bf16 -> bf16 typecast. HW still dispatches the typecast program
        # (ttnn typecast.cpp has no same-dtype early return).
        # SHIM-GAP: the shim's typecast returns its input for a same-dtype cast, so TT-Polaris records no op here.
        k_8b = ttnn.typecast(k_heads, dtype=self.kv_cache_dtype)
        ttnn.deallocate(k_heads)
        v_8b = ttnn.typecast(v_heads, dtype=ttnn.bfloat8_b)
        ttnn.deallocate(v_heads)

        # The shim's SDPA does not record compute_kernel_config (HiFi4 here).
        attn_out = ttnn.transformer.scaled_dot_product_attention(
            q_8b, k_8b, v_8b, is_causal=False, cu_window_seqlens=None, scale=self.scale,
            compute_kernel_config=CKC_HIFI4, program_config=self._sdpa_program_config(seq_len),
        )
        ttnn.deallocate(q_8b)
        ttnn.deallocate(k_8b)
        ttnn.deallocate(v_8b)

        # vision_attention.py:395 reshapes to [1, n_heads, -1, padded_head_dim]; at batch 1 the SDPA output already
        # has that shape, so the reshape is a view on HW. Skip it when the shape matches (same as llama3 attention).
        target = [1, self.n_heads, int(attn_out.shape[-2]), self.padded_head_dim]
        if [int(d) for d in attn_out.shape] != target:
            attn_out = ttnn.reshape(attn_out, target)

        attn_11SH = ttnn.experimental.nlp_concat_heads(attn_out, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(attn_out)
        if seq_len > 1024:
            attn_11SH = _view_reshape(attn_11SH, [1, seq_len // 1024, 1024, -1])

        output = ttnn.linear(
            attn_11SH, self.wo, compute_kernel_config=CKC_HIFI4,
            dtype=self.activation_dtype or ttnn.bfloat8_b, memory_config=ttnn.DRAM_MEMORY_CONFIG,
            program_config=self._wo_program_config(seq_len),
        )
        ttnn.deallocate(attn_11SH)
        if seq_len > 1024:
            output = _view_reshape(output, [1, 1, seq_len, -1])

        output = _tt_all_reduce(output)
        return _add(output, self.wo_bias)  # tt-metal `output_frac + self.wo_bias_prefill` (vision_attention.py:440)


class VisionMLP:
    """tt/vision/vision_mlp.py, TP = 1, bfp4_mlp False (vision_model_config.py:19)."""

    def __init__(self, args: Qwen35VisionArgs, device: Any) -> None:
        dim = args.hidden_size
        # hidden_dim = nearest_multiple(intermediate_size, tile_size * num_devices) (vision_model_config.py:38-40).
        self.hidden_dim = math.ceil(args.intermediate_size / TILE) * TILE  # 4304 -> 4320
        dram = ttnn.DRAM_MEMORY_CONFIG
        self.w1 = dummy_weight((1, 1, dim, self.hidden_dim), device, ttnn.bfloat8_b, memory_config=dram)
        self.b1 = dummy_weight((self.hidden_dim,), device, ttnn.bfloat16, memory_config=dram)
        self.w2 = dummy_weight((1, 1, self.hidden_dim, dim), device, ttnn.bfloat8_b, memory_config=dram)
        self.b2 = dummy_weight((dim,), device, ttnn.bfloat16, memory_config=dram)

    def forward(self, x: Any) -> Any:
        seq_len = int(x.shape[-2])
        if seq_len >= 1024:
            x = _view_reshape(x, [1, seq_len // 1024, 1024, -1])
        w1_out = ttnn.linear(x, self.w1, bias=self.b1, activation='gelu', compute_kernel_config=CKC_HIFI2_FP16,
                             memory_config=ttnn.DRAM_MEMORY_CONFIG)
        w2_partial = ttnn.linear(w1_out, self.w2, compute_kernel_config=CKC_HIFI2_FP16,
                                 memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(w1_out)
        w2 = _tt_all_reduce(w2_partial)
        out = _add(w2, self.b2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        s = [int(d) for d in out.shape]
        return _view_reshape(out, [1, 1, s[-4] * s[-3] * s[-2], s[-1]])


class VisionBlock:
    """tt/vision/vision_block.py."""

    def __init__(self, args: Qwen35VisionArgs, device: Any, transformation_mats: dict[str, Any]) -> None:
        # eps=1e-6: Qwen2_5_VLVisionBlock hard-codes it (vision_block.py:69).
        self.attention_norm = VisionLayerNorm(device, args.hidden_size, 1e-6)
        self.attention = VisionAttention(args, device, transformation_mats)
        self.ff_norm = VisionLayerNorm(device, args.hidden_size, 1e-6)
        self.feed_forward = VisionMLP(args, device)

    def forward(self, x: Any, rot_mats: list[Any]) -> Any:
        skip_mem_cfg = ttnn.DRAM_MEMORY_CONFIG
        assert x.memory_config() == skip_mem_cfg, f'VisionBlock input memcfg mismatch: {x.memory_config()}'
        attn_in = self.attention_norm(x)
        attn_out = self.attention.forward(attn_in, rot_mats=rot_mats)
        h = _add(x, attn_out, memory_config=skip_mem_cfg, dtype=None)
        ttnn.deallocate(attn_out)
        ttnn.deallocate(x)
        ff_in = self.ff_norm(h)
        ff_out = self.feed_forward.forward(ff_in)
        ttnn.deallocate(ff_in)
        out = _add(h, ff_out, memory_config=skip_mem_cfg, dtype=ttnn.bfloat16)
        ttnn.deallocate(h)
        ttnn.deallocate(ff_out)
        return out


class PatchMerger:
    """tt/vision/patch_merger.py, TP = 1, postshuffle_norm False."""

    def __init__(self, args: Qwen35VisionArgs, device: Any, dtype: Any) -> None:
        self.mlp_size = args.hidden_size * args.spatial_merge_size ** 2
        # eps=1e-6: Qwen3_VLPatchMerger hard-codes it (patch_merger.py:95).
        self.norm = VisionLayerNorm(device, args.hidden_size, 1e-6)
        dram = ttnn.DRAM_MEMORY_CONFIG
        self.w1 = dummy_weight((1, 1, self.mlp_size, self.mlp_size), device, dtype, memory_config=dram)
        self.b1 = dummy_weight((self.mlp_size,), device, ttnn.bfloat16, memory_config=dram)
        self.w2 = dummy_weight((1, 1, self.mlp_size, args.out_hidden_size), device, dtype, memory_config=dram)
        self.b2 = dummy_weight((args.out_hidden_size,), device, ttnn.bfloat16, memory_config=dram)

    def forward(self, x: Any) -> Any:
        x_norm = self.norm(x)
        # Merge spatial_merge_size^2 rows into one through ROW_MAJOR (tt-metal#29932 workaround, patch_merger.py:162-166).
        x_norm = ttnn.to_layout(x_norm, ttnn.ROW_MAJOR_LAYOUT)
        x_norm = ttnn.reshape(x_norm, (int(x_norm.shape[0]), int(x_norm.shape[1]), -1, self.mlp_size))
        x_norm = ttnn.to_layout(x_norm, ttnn.TILE_LAYOUT)
        w1_out = ttnn.linear(x_norm, self.w1, bias=self.b1, activation='gelu', compute_kernel_config=CKC_HIFI2_FP16,
                             memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(x_norm)
        w2_partial = ttnn.linear(w1_out, self.w2, compute_kernel_config=CKC_HIFI2_FP16,
                                 memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(w1_out)
        w2 = _tt_all_reduce(w2_partial)
        return _add(w2, self.b2, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def make_transformation_mats(device: Any) -> dict[str, Any]:
    """RoPE prefill transformation matrix, one 32x32 tile (model.py:60-72; common.py:561-565)."""
    if IS_POLARIS:
        mat = ttnn.zeros([1, 1, TILE, TILE], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
        mat._memory_config = ttnn.DRAM_MEMORY_CONFIG
    else:
        from models.ttt_compat.tt.common import get_rot_transformation_mat  # type: ignore[import-not-found]
        mat = ttnn.as_tensor(get_rot_transformation_mat(TILE), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                             device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    return {'prefill': mat}


class VisionTransformer:
    """tt/vision/model.py VisionTransformer: blocks then the patch merger.

    Runs the merger on the full padded length (trim_before_merger=False), the serving path that
    get_image_features selects with host_trim=True (tt/model.py:375; tt/vision/model.py:298).
    """

    def __init__(self, args: Qwen35VisionArgs, device: Any, n_layers: int | None = None,
                 dtype: Any = None) -> None:
        dtype = ttnn.bfloat8_b if dtype is None else dtype  # DropInVisionTransformer default (model.py:170)
        n_layers = args.depth if n_layers is None else n_layers
        self.transformation_mats = make_transformation_mats(device)
        self.blocks = [VisionBlock(args, device, self.transformation_mats) for _ in range(n_layers)]
        self.patch_merger = PatchMerger(args, device, dtype)
        logger.info(f'Qwen3.5 vision tower: {n_layers} blocks + patch merger')

    def forward(self, x: Any, rot_mats: list[Any]) -> Any:
        for block in self.blocks:
            x = block.forward(x, rot_mats=rot_mats)
        return self.patch_merger.forward(x)
