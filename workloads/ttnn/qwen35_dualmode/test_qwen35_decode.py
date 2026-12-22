#!/usr/bin/env python
# SPDX-FileCopyrightText: (C) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Dual-mode Qwen3.5-9B text DECODE runner (single device, batch 1, one token, paged KV cache).

Mirrors one step of tt-metal models/demos/blackhole/qwen36/demo/text_demo.py _run_traced_generation decode:
Generator.decode_forward -> tt/model.py ttnn_decode_forward (rope unpack) -> _forward_decode (embedding, 24 Gated
DeltaNet + 8 full-attention layers with paged_update_cache + paged decode SDPA, final norm, LM head). The argmax is on
the host and is not an op. TT-Polaris extracts the WorkloadGraph from the device after this returns.

cfg: bs (1), n_layers (32), cur_pos (decode position, default max_seq_len - 1), max_seq_len (4096, a multiple of 64).
"""
import os
import sys
from typing import Any

sys.path.append(os.path.join(os.path.dirname(__file__), '../../..'))

from loguru import logger

from workloads.ttnn.qwen35_dualmode.model import Qwen35Model
from workloads.ttnn.qwen35_dualmode.model_config import KV_BLOCK_SIZE, Qwen35Args
from workloads.ttnn.qwen35_dualmode.test_qwen35_prefill import common_config, int_input, page_table_cols

IS_POLARIS = os.getenv('IRD_ARCH_NAME', '') == ''
if IS_POLARIS:
    import ttsim.front.ttnn as ttnn
else:
    import ttnn  # type: ignore[import-not-found, no-redef]


def run_qwen35_dualmode_decode(wlname: str, device: Any, cfg: dict) -> None:
    assert isinstance(cfg, dict), 'cfg must be a dictionary'
    assert isinstance(wlname, str), 'wlname must be a string'
    n_layers, max_seq_len = common_config(cfg)
    cur_pos = cfg.get('cur_pos', max_seq_len - 1)
    if not isinstance(cur_pos, int) or isinstance(cur_pos, bool) or not 0 <= cur_pos < max_seq_len:
        raise ValueError(f'cur_pos must be an integer in [0, max_seq_len={max_seq_len}), got {cur_pos!r}')
    if IS_POLARIS:
        # The position the paged decode SDPA / KV-cache perf model sizes its traffic from.
        device.kv_cache_pos = cur_pos

    args = Qwen35Args(n_layers=n_layers, max_seq_len=max_seq_len)
    logger.info(f'Building dual-mode Qwen3.5-9B decode ({n_layers} layers, cur_pos={cur_pos}, '
                f'max_seq_len={max_seq_len})...')
    model = Qwen35Model(args, device)
    num_blocks = max_seq_len // KV_BLOCK_SIZE
    model.allocate_kv_caches(num_blocks)

    # model.py:5108 prepare_decode_inputs_host: tokens [1, 1] uint32, cur_pos [1] int32, packed rope, page table.
    tokens = int_input([1, 1], ttnn.uint32, device)
    if IS_POLARIS:
        cur_pos_tensor = int_input([1], ttnn.int32, device)
    else:
        import torch  # type: ignore[import-not-found]
        cur_pos_tensor = int_input([1], ttnn.int32, device, torch.tensor([cur_pos], dtype=torch.int32))
    rope_packed = model.decode_rope_packed(cur_pos)
    page_table = page_table_cols(num_blocks, 0, num_blocks, device)

    logits = model.forward_decode(tokens, rope_packed, cur_pos_tensor, page_table)
    expected = [1, 1, args.vocab_size]
    if list(logits.shape) == expected:
        logger.info(f'Decode logits shape is correct {expected}')
    else:
        logger.warning(f'Decode logits shape {list(logits.shape)} != expected {expected}')
    logger.info('Finished dual-mode Qwen3.5-9B decode.')


if __name__ == '__main__':
    dev = ttnn.open_device(device_id=0)
    run_qwen35_dualmode_decode('qwen35_dualmode', dev, {'n_layers': 4, 'cur_pos': 128, 'max_seq_len': 4096})
