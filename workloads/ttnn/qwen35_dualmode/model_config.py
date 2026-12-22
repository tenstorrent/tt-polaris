#!/usr/bin/env python
# SPDX-FileCopyrightText: (C) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Config-only model arguments for the Qwen3.5-9B dual-mode workload (no HF checkpoint).

Values are the public Hugging Face Qwen/Qwen3.5-9B config.json (text_config and vision_config), read 2026-12-21.
tt-metal's models/demos/blackhole/qwen36/tt/model_config.py reads the same fields from the downloaded config; the
TT-Polaris path bakes them in so that it never needs the checkpoint.
"""
import os
from dataclasses import dataclass, field

IS_POLARIS = os.getenv('IRD_ARCH_NAME', '') == ''
if IS_POLARIS:
    import ttsim.front.ttnn as ttnn
else:
    import ttnn  # type: ignore[import-not-found, no-redef]

# tt-metal qwen36 prefill: masked-bucket prefill pads the prompt to one of these lengths (tt/model.py
# prefill_masked_bucket); prompts at or above the largest bucket run in 2048-token chunks.
PREFILL_BUCKETS = (128, 256, 512, 1024, 2048)
PREFILL_CHUNK = 2048
KV_BLOCK_SIZE = 64  # demo/text_demo.py paged KV cache block size

# Opt-in fused GDN prefill, the same switch tt-metal reads (qwen36 tt/model_config.py, tt/gdn/config.py).
GDN_FUSED_PREFILL_ENV = 'QWEN36_GDN_FUSED_PREFILL'


def gdn_fused_prefill_enabled() -> bool:
    return os.getenv(GDN_FUSED_PREFILL_ENV, '0') == '1'


@dataclass
class Qwen35VisionArgs:
    depth: int = 27
    hidden_size: int = 1152
    intermediate_size: int = 4304
    num_heads: int = 16
    in_channels: int = 3
    patch_size: int = 16
    temporal_patch_size: int = 2
    spatial_merge_size: int = 2
    out_hidden_size: int = 4096
    num_position_embeddings: int = 2304
    hidden_act: str = 'gelu_pytorch_tanh'
    layer_norm_eps: float = 1e-6

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_heads


@dataclass
class Qwen35Args:
    # text_config
    dim: int = 4096
    n_layers: int = 32
    n_heads: int = 16
    n_kv_heads: int = 4
    head_dim: int = 256
    hidden_dim: int = 12288  # MLP intermediate_size
    vocab_size: int = 248320
    norm_eps: float = 1e-6
    rope_theta: float = 1e7
    partial_rotary_factor: float = 0.25
    full_attention_interval: int = 4
    linear_conv_kernel_dim: int = 4
    linear_key_head_dim: int = 128
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 32
    linear_value_head_dim: int = 128
    max_position_embeddings: int = 262144
    tie_word_embeddings: bool = False
    # run settings
    max_batch_size: int = 1
    max_seq_len: int = 4096
    vision: Qwen35VisionArgs = field(default_factory=Qwen35VisionArgs)

    @property
    def layer_types(self) -> list[str]:
        """HF layer_types: every full_attention_interval-th layer is full attention, the rest Gated DeltaNet."""
        return ['full_attention' if (i + 1) % self.full_attention_interval == 0 else 'linear_attention'
                for i in range(self.n_layers)]

    @property
    def rope_head_dim(self) -> int:
        return int(self.head_dim * self.partial_rotary_factor)

    @property
    def gdn_key_dim(self) -> int:
        return self.linear_num_key_heads * self.linear_key_head_dim

    @property
    def gdn_value_dim(self) -> int:
        return self.linear_num_value_heads * self.linear_value_head_dim

    @property
    def gdn_qkv_dim(self) -> int:
        return 2 * self.gdn_key_dim + self.gdn_value_dim

    @property
    def max_num_blocks(self) -> int:
        return self.max_batch_size * (self.max_seq_len // KV_BLOCK_SIZE)


def dummy_weight(shape, device, dtype, layout=None, memory_config=None):
    """Config-only dummy weight, fabricated on device in both modes (values are irrelevant to perf).
    DRAM interleaved unless ``memory_config`` says otherwise."""
    w = ttnn.zeros(list(shape), dtype=dtype, layout=layout if layout is not None else ttnn.TILE_LAYOUT,
                   device=device)
    if memory_config is not None:
        if IS_POLARIS:
            w._memory_config = memory_config
        else:
            w = ttnn.to_memory_config(w, memory_config)
    return w
