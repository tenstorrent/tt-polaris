#!/usr/bin/env python
# SPDX-FileCopyrightText: (C) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Dual-mode hybrid decoder layer of Qwen3.5-9B, single device.

Mirrors tt-metal models/demos/blackhole/qwen36/tt/layer.py Qwen36DecoderLayer (num_devices == 1):
  x -> attention_norm -> {Gated DeltaNet | gated full attention} -> + x -> ffn_norm -> SwiGLU MLP -> + h.
The layer type comes from the HF layer_types (every 4th layer is full attention). Both norms are the framework
zero-centred RMSNorm, models/common/rmsnorm.py with add_unit_offset=True (the +1 is folded into the gamma, so the
op is a plain ttnn.rms_norm). The Gated DeltaNet internals live in workloads/ttnn/qwen35_dualmode/gdn.py.
"""
import os
import sys
from typing import Any

sys.path.append(os.path.join(os.path.dirname(__file__), '../../..'))

from workloads.ttnn.qwen35_dualmode.attention import GatedAttention
from workloads.ttnn.qwen35_dualmode.mlp import MLP
from workloads.ttnn.qwen35_dualmode.model_config import Qwen35Args

IS_POLARIS = os.getenv('IRD_ARCH_NAME', '') == ''
if IS_POLARIS:
    import ttsim.front.ttnn as ttnn
else:
    import ttnn  # type: ignore[import-not-found, no-redef]

TILE = 32


def gdn_class() -> Any:
    """The GatedDeltaNet class (imported on first use, so the full-attention parts build without gdn.py)."""
    from workloads.ttnn.qwen35_dualmode.gdn import GatedDeltaNet
    return GatedDeltaNet


class RMSNorm:
    """models/common/rmsnorm.py RMSNorm, single device, not distributed, interleaved input.

    Gamma (1, 1, dim // 32, 32) bf16 ROW_MAJOR in DRAM (rmsnorm.py:76-95); compute kernel config HiFi2, fp32 dest
    accumulation, packer L1 accumulation (rmsnorm.py:118)."""

    def __init__(self, device: Any, dim: int, eps: float) -> None:
        self.device = device
        self.dim = dim
        self.eps = eps
        wshape = [1, 1, dim // TILE, TILE]
        self.weight = ttnn.zeros(wshape, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
        self.compute_kernel_config_hifi2 = ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True)

    def _short_prefill_block(self, x: Any) -> bool:
        """rmsnorm.py:228-246: a prefill input [1, 1, S, dim] of at most 4 tile rows runs block-sharded. The model's
        activations are [1, T, dim] (dims 0 x 1 = T) or a single row, so this branch is not taken; refuse it rather
        than emit a different graph."""
        shape = [int(d) for d in x.shape]
        if len(shape) < 2 or (shape[0] * shape[1] if len(shape) > 2 else 1) != 1:
            return False
        seq = shape[-2]
        return seq % TILE == 0 and self.dim % TILE == 0 and seq // TILE <= 4 and self.dim // TILE >= 16

    def __call__(self, x: Any, mode: str, output_mem_config: Any = None) -> Any:
        """rmsnorm.py:155 forward with in_sharded=out_sharded=False; output_mem_config is norm_config's."""
        if mode == 'prefill' and self._short_prefill_block(x):
            raise NotImplementedError('the block-sharded short-prefill RMSNorm (rmsnorm.py:196) is not ported')
        if IS_POLARIS:
            # SHIM-GAP: the shim's rms_norm names the gamma weight_tensor=, not weight=.
            out = ttnn.rms_norm(x, epsilon=self.eps, weight_tensor=self.weight, memory_config=None,
                                compute_kernel_config=self.compute_kernel_config_hifi2)
        else:
            out = ttnn.rms_norm(x, epsilon=self.eps, weight=self.weight,  # type: ignore[call-arg]
                                program_config=None, memory_config=None,
                                compute_kernel_config=self.compute_kernel_config_hifi2)
        if output_mem_config is not None:
            out = ttnn.to_memory_config(out, output_mem_config)
        return out


class DecoderLayer:
    """Qwen36DecoderLayer, single device."""

    def __init__(self, args: Qwen35Args, device: Any, layer_num: int) -> None:
        self.args = args
        self.device = device
        self.layer_num = layer_num
        self.is_full_attention = args.layer_types[layer_num] == 'full_attention'
        self.attention_norm = RMSNorm(device, args.dim, args.norm_eps)
        self.ffn_norm = RMSNorm(device, args.dim, args.norm_eps)
        self.attention: Any
        if self.is_full_attention:
            self.attention = GatedAttention(args, device, layer_num)
        else:
            self.attention = gdn_class()(args, device, layer_num)
        self.feed_forward = MLP(args, device)

    def _residual_mlp(self, x: Any, attn_output: Any, mode: str, norm_mc: Any) -> Any:
        """layer.py:460-472."""
        h = ttnn.add(x, attn_output)
        ttnn.deallocate(attn_output)
        ff_input = self.ffn_norm(h, mode, norm_mc)
        ff_output = self.feed_forward.forward(ff_input)
        ttnn.deallocate(ff_input)
        output = ttnn.add(h, ff_output)
        ttnn.deallocate(h)
        ttnn.deallocate(ff_output)
        return output

    def forward_prefill(self, x: Any, cos: Any = None, sin: Any = None, page_table: Any = None,
                        chunk_page_table: Any = None, chunk_start_idx_tensor: Any = None,
                        valid_len: int | None = None) -> Any:
        """x [1, T, dim] -> [1, T, dim]. Full attention takes the paged-prefill inputs; Gated DeltaNet takes valid_len
        (the masked-bucket prefill's real-token count, None in a full chunk)."""
        # layer.py:326-331: in prefill the single-device norms keep the framework default (no norm_config).
        attn_input = self.attention_norm(x, 'prefill')
        if self.is_full_attention:
            attn_output = self.attention.forward_prefill(attn_input, cos, sin, page_table, chunk_page_table,
                                                         chunk_start_idx_tensor)
        else:
            attn_output = self.attention.forward_prefill(attn_input, valid_len=valid_len)
        ttnn.deallocate(attn_input)
        return self._residual_mlp(x, attn_output, 'prefill', None)

    def forward_decode(self, x: Any, cos: Any = None, sin: Any = None, cur_pos_tensor: Any = None,
                       page_table: Any = None) -> Any:
        """x [1, 1, dim] -> [1, 1, dim]."""
        # layer.py:329-331: in decode the norm output stays in L1 (norm_config output_mem_config).
        norm_mc = ttnn.L1_MEMORY_CONFIG
        attn_input = self.attention_norm(x, 'decode', norm_mc)
        if self.is_full_attention:
            attn_output = self.attention.forward_decode(attn_input, cos, sin, cur_pos_tensor, page_table)
        else:
            attn_output = self.attention.forward_decode(attn_input)
        ttnn.deallocate(attn_input)
        return self._residual_mlp(x, attn_output, 'decode', norm_mc)
