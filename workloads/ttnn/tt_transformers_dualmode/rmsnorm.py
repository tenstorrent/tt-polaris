#!/usr/bin/env python
# SPDX-FileCopyrightText: (C) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Dual-mode RMSNorm for the llama3 tt_transformers port.

Basis: shim-only workloads/ttnn/tt_transformers/rmsnorm.py, made dual-mode.
The gamma weight shape (1, 1, dim//TILE, TILE) matches the HW LayerNormDeviceOperation
in1 (e.g. dim=4096 -> 1x1x128x32, ROW_MAJOR/bf16). Audit vs the shim-only base: the
per-dim if/elif weight shapes are replaced by the generic (1,1,dim//TILE,TILE) (same
values, no hardcoded dim list). Dummy weights (config-only); shim path uses ttnn._rand,
HW path a torch dummy.
"""
import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), '../../..'))

IS_POLARIS = os.getenv('IRD_ARCH_NAME', '') == ''
if IS_POLARIS:
    import ttsim.front.ttnn as ttnn
else:
    import ttnn  # type: ignore[import-not-found, no-redef]

TILE = 32
SHARD_HEIGHT = TILE  # ttnn.rms_norm requires shard height = a single tile


class RMSNorm:
    def __init__(self, device=None, dim=None, eps=1e-5, state_dict=None, weight_cache_path=None,
                 state_dict_prefix='', weight_dtype=ttnn.bfloat16, weight_key='ffn_norm',
                 is_distributed=False, add_unit_offset=False, sharded_program_config=None,
                 sharded_output_config=None, ccl_topology=None):
        self.device = device
        self.dim = dim
        self.eps = eps
        self.state_dict = state_dict
        self.weight_cache_path = weight_cache_path
        self.state_dict_prefix = state_dict_prefix
        self.weight_dtype = weight_dtype
        self.weight_key = weight_key
        self.is_distributed = is_distributed
        self.add_unit_offset = add_unit_offset
        self.sharded_program_config = sharded_program_config
        self.sharded_output_config = sharded_output_config
        self.ccl_topology = ccl_topology
        self.compute_kernel_config_hifi2 = ttnn.MathFidelity.HiFi2
        if not IS_POLARIS:
            # tt-metal models/common/rmsnorm.py (63a26a7) compute_kernel_config_hifi2: HiFi2,
            # math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True. BH p100a 261202 and WH n150
            # 261203 captures: every prefill norm runs with exactly this; without it ttnn defaults to HiFi4
            # and the LUT key misses.
            self._hw_compute_kernel_config = ttnn.WormholeComputeKernelConfig(
                math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False,
                fp32_dest_acc_en=True, packer_l1_acc=True,
            )

        # gamma weight: (1, 1, dim//TILE, TILE), ROW_MAJOR — matches HW LayerNorm in1
        wshape = (1, 1, dim // TILE, TILE)
        if IS_POLARIS:
            self.weight = ttnn._rand(shape=wshape, device=device, dtype=weight_dtype)
        else:
            import torch  # type: ignore[import-not-found]
            self.weight = ttnn.from_torch(
                torch.randn(*wshape), dtype=weight_dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device,
            )

    def __call__(self, x, mode='decode'):
        if mode == 'prefill':
            block = self._short_prefill_block_config(x)
            if block is not None:
                return self._short_prefill_block_norm(x, *block)
        if IS_POLARIS:
            # Shim signature: weight_tensor / dim / compute_kernel_config carry the LUT-key info
            # (the LayerNorm emission + math_fidelity).
            return ttnn.rms_norm(
                x,
                epsilon=self.eps,
                weight_tensor=self.weight,
                memory_config=None,
                compute_kernel_config=self.compute_kernel_config_hifi2,
                dim=self.dim,
            )
        # Real ttnn.rms_norm: weight= (not weight_tensor), no dim; compute_kernel_config must be a
        # ComputeKernelConfig, not a bare MathFidelity — omit it (defaults) for the HW run.
        # This branch only executes on real ttnn (IRD_ARCH_NAME set), where ttnn.rms_norm's
        # parameter is `weight=`. But mypy always resolves the dual-mode `ttnn` symbol to the shim
        # stubs (ttsim.front.ttnn), whose rms_norm uses `weight_tensor=`, so it flags `weight=` here
        # even though the shim never runs this line. The type: ignore is deliberate — the alternative
        # (adding a `weight=` alias to the shim's rms_norm just to satisfy the type checker) would
        # diverge the shim API from a real tt-metal op for no runtime benefit. Keep the pragma
        # localized to this real-ttnn-only call.
        # Prefill only: tt-metal passes the same config in decode too, but the decode HW path is pinned
        # to its own capture and left unchanged here.
        hw_kw = {'compute_kernel_config': self._hw_compute_kernel_config} if mode == 'prefill' else {}
        return ttnn.rms_norm(x, epsilon=self.eps, weight=self.weight, memory_config=None, **hw_kw)  # type: ignore[call-arg]

    def _grid(self, x):
        """(x, y) of device.compute_with_storage_grid_size().

        Real ttnn returns a CoreCoord. The TT-Polaris shim device leaves its grid at (0, 0) (see
        model_config.core_grid_from), so the shim path uses the silicon worker grid of the arch: 8x8 on
        WH n150 and 11x10 on BH p100a (the 63a26a7 captures' hw_id.json compute_grid_size).
        """
        if not IS_POLARIS:
            g = x.device().compute_with_storage_grid_size()
            return g.x, g.y
        gx, gy = self.device.compute_with_storage_grid_size() if self.device is not None else (0, 0)
        if gx and gy:
            return gx, gy
        return (8, 8) if ttnn.get_arch_name() == 'wormhole_b0' else (11, 10)

    def _short_prefill_block_config(self, x):
        """Block-sharded layout for a short prefill norm, or None to keep the interleaved norm.

        tt-metal models/common/rmsnorm.py _short_prefill_block_config / _build_short_prefill_block_config
        (63a26a7; #61748 "Block-shard the short-prefill RMSNorm across 32 cores", grid-rows guard #64305):
        the interleaved norm splits by tile rows only, so a prompt of <= 4 tile rows ran on <= 4 cores.
        It now runs on a (seq/32) x cols block grid, cols = the largest divisor of dim/32 up to
        min(8, grid.x). For llama3-8B (dim 4096): 4 x 8 = 32 cores at seq 128, 1 x 8 = 8 cores for the
        32-row final norm, on both WH n150 and BH p100a (captures 261203 / 261202).
        """
        mc = x.memory_config()
        if (mc is not None and mc.is_sharded()) or x.layout != ttnn.TILE_LAYOUT \
                or int(x.shape[0]) * int(x.shape[1]) != 1:
            return None
        seq, dim = int(x.shape[-2]), int(x.shape[-1])
        if seq % TILE or dim % TILE or seq // TILE > 4:
            return None
        grid_x, grid_y = self._grid(x)
        rows, width_tiles = seq // TILE, dim // TILE
        if rows > grid_y or width_tiles < 16:
            return None
        cols = max(c for c in range(1, min(8, grid_x) + 1) if width_tiles % c == 0)
        if cols <= 1:
            return None
        mem_config = ttnn.create_sharded_memory_config(
            (seq, dim),
            core_grid=ttnn.CoreGrid(y=rows, x=cols),
            strategy=ttnn.ShardStrategy.BLOCK,
            orientation=ttnn.ShardOrientation.ROW_MAJOR,
        )
        if IS_POLARIS:
            return mem_config, None
        block_w = width_tiles // cols
        program_config = ttnn.LayerNormShardedMultiCoreProgramConfig(  # type: ignore[attr-defined]  # real ttnn only
            compute_with_storage_grid_size=(cols, rows),
            subblock_w=max(b for b in range(1, 5) if block_w % b == 0),
            block_h=1,
            block_w=block_w,
            inplace=False,
        )
        return mem_config, program_config

    def _short_prefill_block_norm(self, x, block_mem_config, block_program_config):
        """to_memory_config(block) -> sharded rms_norm -> to_memory_config(back), as tt-metal does.

        Silicon records InterleavedToSharded (DRAM -> L1_BLOCK_SHARDED), LayerNorm (L1_BLOCK_SHARDED in
        and out) and ShardedToInterleaved (-> the input's memory config, DRAM). The shim's to_memory_config
        does not model interleaved <-> sharded (#549), so its path emits the pair explicitly.
        """
        out_mem_config = x.memory_config()
        if IS_POLARIS:
            x_block = ttnn.interleaved_to_sharded(x, block_mem_config)
            y_block = ttnn.rms_norm(
                x_block,
                epsilon=self.eps,
                weight_tensor=self.weight,
                memory_config=block_mem_config,
                compute_kernel_config=self.compute_kernel_config_hifi2,
                dim=self.dim,
            )
            return ttnn.sharded_to_interleaved(
                y_block, memory_config=out_mem_config if out_mem_config is not None else ttnn.DRAM_MEMORY_CONFIG,
            )
        x_block = ttnn.to_memory_config(x, block_mem_config)
        y_block = ttnn.rms_norm(  # type: ignore[call-arg]
            x_block,
            epsilon=self.eps,
            weight=self.weight,
            program_config=block_program_config,
            memory_config=block_mem_config,
            compute_kernel_config=self._hw_compute_kernel_config,
        )
        ttnn.deallocate(x_block)
        y = ttnn.to_memory_config(y_block, out_mem_config)
        ttnn.deallocate(y_block)
        return y
