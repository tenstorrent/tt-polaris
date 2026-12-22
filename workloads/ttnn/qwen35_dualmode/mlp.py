#!/usr/bin/env python
# SPDX-FileCopyrightText: (C) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Dual-mode SwiGLU MLP of Qwen3.5-9B: down(silu(gate(x)) * up(x)), single device.

Mirrors tt-metal models/demos/blackhole/qwen36/tt/mlp.py Qwen36MLP.forward / _down on one device (num_devices == 1),
with the default prefill_matmul settings (models/demos/blackhole/qwen36/tt/prefill_matmul.py: minimal_matmul and the
fused SwiGLU are off unless QWEN36_PREFILL_MINIMAL_MATMUL=1), so every projection is one ttnn.linear and SiLU is fused
into the gate projection.
"""
import os
import sys
from typing import Any

sys.path.append(os.path.join(os.path.dirname(__file__), '../../..'))

from workloads.ttnn.qwen35_dualmode.model_config import Qwen35Args, dummy_weight

IS_POLARIS = os.getenv('IRD_ARCH_NAME', '') == ''
if IS_POLARIS:
    import ttsim.front.ttnn as ttnn
else:
    import ttnn  # type: ignore[import-not-found, no-redef]

# tt-metal prefill_matmul.py:54 enabled(): the minimal_matmul prefill path, off by default. Not ported.
MINIMAL_MATMUL_ENV = 'QWEN36_PREFILL_MINIMAL_MATMUL'


def prefill_linear(x: Any, w: Any, compute_kernel_config: Any, activation: str | None = None,
                   memory_config: Any = None) -> Any:
    """tt-metal prefill_matmul.py:190 prefill_linear on its default (minimal_matmul disabled) branch: one ttnn.linear,
    memory_config passed only when given."""
    if os.getenv(MINIMAL_MATMUL_ENV, '0') == '1':
        raise NotImplementedError(f'{MINIMAL_MATMUL_ENV}=1 selects ttnn.experimental.minimal_matmul, which this port '
                                  'does not mirror')
    kw: dict[str, Any] = {} if activation is None else {'activation': activation}
    if memory_config is not None:
        kw['memory_config'] = memory_config
    return ttnn.linear(x, w, compute_kernel_config=compute_kernel_config, **kw)


class MLP:
    """Qwen36MLP, single device. Weights [in, out]: gate/up bfloat4_b, down bfloat8_b (tt-metal mlp.py:161)."""

    def __init__(self, args: Qwen35Args, device: Any) -> None:
        self.device = device
        # tt-metal mlp.py:201-202: args.mlp_gateup_dtype / mlp_math_fidelity are None on the default 9B profile.
        self.w1 = dummy_weight([args.dim, args.hidden_dim], device, ttnn.bfloat4_b)  # gate_proj
        self.w3 = dummy_weight([args.dim, args.hidden_dim], device, ttnn.bfloat4_b)  # up_proj
        self.w2 = dummy_weight([args.hidden_dim, args.dim], device, ttnn.bfloat8_b)  # down_proj
        fid = ttnn.MathFidelity.LoFi
        # tt-metal mlp.py:214-223 (mlp_l1_acc is False on the default profile, model_config.py:40).
        self.compute_kernel_config = ttnn.WormholeComputeKernelConfig(
            math_fidelity=fid, fp32_dest_acc_en=True, packer_l1_acc=False)
        self.compute_kernel_config_decode = ttnn.WormholeComputeKernelConfig(
            math_fidelity=fid, fp32_dest_acc_en=True, packer_l1_acc=True)

    def forward(self, x: Any) -> Any:
        # tt-metal mlp.py:254-274. The path follows T = x.shape[1]: T == 1 is decode.
        T = int(x.shape[1]) if len(x.shape) >= 3 else 1
        ckc = self.compute_kernel_config_decode if T <= 1 else self.compute_kernel_config
        mc = ttnn.L1_MEMORY_CONFIG if T <= 512 else ttnn.DRAM_MEMORY_CONFIG
        if T > 1:
            # fuses_silu() is True with minimal_matmul off, so SiLU stays fused in the gate projection.
            w1_out = prefill_linear(x, self.w1, ckc, activation='silu', memory_config=mc)
            w3_out = prefill_linear(x, self.w3, ckc, memory_config=mc)
        else:
            w1_out = ttnn.linear(x, self.w1, activation='silu', compute_kernel_config=ckc, memory_config=mc)
            w3_out = ttnn.linear(x, self.w3, compute_kernel_config=ckc, memory_config=mc)
        hidden = ttnn.mul(w1_out, w3_out, memory_config=mc)
        ttnn.deallocate(w1_out)
        ttnn.deallocate(w3_out)
        # tt-metal mlp.py:276-290 _down: single device has no args.prefill_progcfg, so prefill takes prefill_linear and
        # decode a plain ttnn.linear with program_config=None.
        if T > 1:
            output = prefill_linear(hidden, self.w2, ckc, memory_config=mc)
        else:
            output = ttnn.linear(hidden, self.w2, compute_kernel_config=ckc, memory_config=mc)
        ttnn.deallocate(hidden)
        return output
