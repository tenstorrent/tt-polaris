#!/usr/bin/env python
# SPDX-FileCopyrightText: (C) 2025 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

from typing import TYPE_CHECKING, Any, Union

import numpy as np

import ttsim.utils.common as common

from .desc.registry import get_opdesc_registry
from .tensor import SimTensor


class SimOp:
    def __init__(self, cfg):
        self.name         = cfg['name']
        self.optype       = cfg['optype']
        self.attrs        = cfg.get('attrs', {})
        self.inList       = cfg.get('inList', [])
        self.outList      = cfg.get('outList', [])
        self.domain       = cfg.get('domain', "")
        self.docstr       = cfg.get('docstr', "")
        self.opclass_str  = 'None'
        # Sequence number assigned when operator is added to a WorkloadGraph (see WorkloadGraph.add_op).
        # This is used as a tie-breaker in lexicographical topological sort to ensure deterministic
        # operator ordering in CSV stats and other outputs, even when the graph has multiple valid orderings.
        self.seqno        = None
        #special counter for some workloads, e.g., Transformer Blocks
        # where we execute the op only once, but account for repeated
        # executions for the full workload
        self.repeat_count = 1

        #These fields are set via __call__ / get_perf_counts() when the op is executed
        # with input tensors dim/shape being well defined
        self.perf_stats: Union[dict, None]   = None

        # Bytes read from each input, in inList order. A descriptor sets it when inBytes is not the sum of
        # the input tensor sizes (e.g. KV-cache ops); record_byte_placement() uses it.
        self.in_tensor_bytes: Union[list[int], None] = None

        # inBytes / outBytes split by where the tensors live, set by record_byte_placement().
        self.inDramBytes: Union[int, None]  = None
        self.outDramBytes: Union[int, None] = None
        self.inL1Bytes: int  = 0
        self.outL1Bytes: int = 0

        # Frozen shape snapshots: captured at the end of get_perf_counts() so that
        # later tensor mutations (e.g. model-level set_shape) don't retroactively
        # alter the shapes recorded in CSV output.  See docs/design/simop-shape-snapshot.md.
        self._frozen_input_shapes: list[Any]  = []
        self._frozen_output_shapes: list[Any] = []

        #These fields are set via execution of op of a device...
        self.precision               = None
        self.removed_in_optimization = False
        self.fused_in_optimization   = False
        self.fused_with_op           = None
        self.uses_compute_pipe       = None
        self.compute_cycles          = None
        self.exec_instrs             = None   # instructions charged on the device (see Device.execute_op)
        self.mem_rd_cycles           = None
        self.mem_wr_cycles           = None
        self.fused_op_cycles         = None
        self.exec_stats              = None
        self._kw_args_defaults       = {}

    def __str__(self):
        s  = f"SimOp({self.name}) optype={self.optype}, cls={self.opclass_str}, "
        s += f"prec={self.precision}, attrs={self.attrs}, domain={self.domain}, "
        s += f"rpt={self.repeat_count}, "
        s += f"removed={self.removed_in_optimization}, "
        s += f"fused={self.fused_in_optimization}, "
        s += f"fused_with_op={self.fused_with_op}, "
        s += f"uses_compute_pipe={self.uses_compute_pipe}, "
        s += f"inList={self.inList}, "
        s += f"outList={self.outList}"
        return s

    def check_known_args(self, args) -> None:
        common.check_known_args(str(type(self)), args=args,
                                default_args=self._kw_args_defaults)

    def get_effective_args(self, args: dict[str, Any]) -> dict[str, Any]:
        return common.get_kwargs_with_defaults(str(type(self)),
                                               args=args,
                                               default_args=self._kw_args_defaults)

    def get_perf_counts(self, inT, outT, **kwargs):
        if self.perf_stats is not None:
            return self.perf_stats

        opdesc = get_opdesc_registry().get_opdesc(self.optype)

        #check in/out counts
        in_range  = range(opdesc['min_input'], opdesc['max_input']+1)
        out_range = range(opdesc['min_output'], opdesc['max_output']+1)
        assert len(inT) in in_range,   f"#inputs for {self} operator should be in {in_range}, is {len(inT)}"
        assert len(outT) in out_range, f"#outputs for {self} operator should be in {out_range}, is {len(outT)}"

        #Do Shape Inference, Update perf_stats
        shape_inf_func = opdesc['shape_inf_func']
        shape_inf_func(inT, outT, self, **kwargs)
        for tmp in outT:
            # NOTE: shape type is now considered to be ttsim.ops.tensor.Shape.
            # If any shape inference function sets it to just a list or a tuple,
            # that would break the code. Hence the shapes are intercepted here,
            # and converted to Shape type through the set_shape() method.
            tmp.set_shape(tmp.shape)

        # Snapshot tensor shapes now (post shape-inference, pre model mutations).
        # CSV serialization reads these instead of the live tensor, so that
        # subsequent set_shape() calls don't corrupt the op's recorded shapes.
        self._frozen_input_shapes = [
            list(t.shape) if t.shape is not None else None for t in inT
        ]
        self._frozen_output_shapes = [
            list(t.shape) if t.shape is not None else None for t in outT
        ]

        return self.perf_stats

    def update_tensor_counts(self, inT, outT, **kwargs):
        in_param_count  = sum([x.nelems() for x in inT if x.is_param == True])
        in_act_count    = sum([x.nelems() for x in inT if x.is_param == False])
        out_act_count   = sum([x.nelems() for x in outT if x.is_param == False])
        out_param_count = sum([x.nelems() for x in outT if x.is_param == True])
        assert out_param_count == 0, "OP{self.name} has output param count > 0: {out_param_count}"
        if TYPE_CHECKING:
            assert self.perf_stats is not None
        self.perf_stats.update({
            'inParamCount': int(in_param_count),
            'inActCount'  : int(in_act_count),
            'outActCount' : int(out_act_count),
            })
        return

    def record_byte_placement(self, inT, outT) -> None:
        """Record how many of the op's bytes are DRAM and how many are L1.

        Call it once the outputs' memory configs are final (they are set after get_perf_counts) and before
        a later in-place to_memory_config can change them. An op it is never called for (ONNX, TTSIM) counts
        as all DRAM."""
        if self.perf_stats is None:
            return
        self.inDramBytes, self.inL1Bytes = _split_bytes_by_placement(
            self.perf_stats['inBytes'], inT, self.in_tensor_bytes)
        self.outDramBytes, self.outL1Bytes = _split_bytes_by_placement(self.perf_stats['outBytes'], outT)

    def set_precision(self, prec):
        self.precision = prec

    def remove_in_optimization(self):
        self.removed_in_optimization = True

    def fuse_op(self, fused_with_op):
        self.fused_in_optimization = True
        self.fused_with_op         = fused_with_op

    def get_effective_precision(self, tensor: SimTensor) -> np.dtype:
        """
        Get the effective precision for a tensor based on the op's precision.
        If the op's precision is not set, return the tensor's dtype.
        """
        if self.precision is not None:
            return self.precision
        assert tensor.dtype is not None, f"Tensor {tensor.name} has no dtype set"
        return tensor.dtype

def _in_l1(tensor) -> bool:
    """True when the tensor's memory config places it in L1. No memory config means DRAM."""
    buffer_type = getattr(tensor.memory_config(), 'buffer_type', None)
    return getattr(buffer_type, 'name', None) in ('L1', 'L1_SMALL')


def _split_bytes_by_placement(total: int, tensors, tensor_bytes=None) -> tuple[int, int]:
    """Split an op's byte count into (DRAM bytes, L1 bytes) by where its tensors live.

    ``tensor_bytes`` is the traffic per tensor when the descriptor recorded it, and is used as given.
    Otherwise a uniform placement gives the whole ``total`` to one side, and a mixed one shares ``total``
    in proportion to tensor size: exact when ``total`` is the sum of the tensor sizes."""
    in_l1 = [_in_l1(t) for t in tensors]
    if tensor_bytes is not None:
        assert len(tensor_bytes) == len(in_l1), \
            f"per-tensor bytes cover {len(tensor_bytes)} tensors, op has {len(in_l1)}"
        l1_bytes = int(sum(b for b, l1 in zip(tensor_bytes, in_l1) if l1))
        return int(sum(tensor_bytes)) - l1_bytes, l1_bytes
    total = int(total)
    if not any(in_l1):
        return total, 0
    if all(in_l1):
        return 0, total
    sizes = [int(t.nbytes()) for t in tensors]
    if sum(sizes) <= 0:
        return total, 0
    l1_bytes = total * sum(s for s, l1 in zip(sizes, in_l1) if l1) // sum(sizes)
    return total - l1_bytes, l1_bytes


def get_tensor_broadcast_shape(shape1, shape2):
    """Determine broadcasted shape for element-wise operations"""
    s1 = shape1[::-1]
    s2 = shape2[::-1]
    max_len = max(len(s1), len(s2))
    s1_list = list(s1)
    s2_list = list(s2)
    s1_list.extend([1] * (max_len - len(s1_list)))
    s2_list.extend([1] * (max_len - len(s2_list)))

    result = []
    for d1, d2 in zip(s1_list, s2_list):
        if d1 == d2:
            result.append(d1)
        elif d1 == 1:
            result.append(d2)
        elif d2 == 1:
            result.append(d1)
        else:
            raise ValueError(f"Shapes {shape1} and {shape2} not broadcast-compatible")
    return result[::-1]
