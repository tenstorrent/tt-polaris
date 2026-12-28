#!/usr/bin/env python
# SPDX-FileCopyrightText: (C) 2025 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import copy
import pickle
from enum import Enum, auto
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Set, TypeVar

import numpy
import yaml
import json
from loguru import logger
from pydantic import BaseModel

from ttsim.config import TTSimHLWlDevRunPerfStats
from ttsim.utils.common import print_csv
from ttsim.utils.types import get_bpe, get_sim_dtype
from ttsim.ops.tensor import shape_as_optional_list

BaseModel_SubType = TypeVar('BaseModel_SubType', bound=BaseModel)

LOG     = logger
INFO    = LOG.info
DEBUG   = LOG.debug
ERROR   = LOG.error
WARNING = LOG.warning

# Threshold for numpy array size to determine truncation in logging/output
NUMPY_ARRAY_SIZE_THRESHOLD = 100

class OutputFormat(Enum):
    FMT_NONE = auto()
    FMT_YAML = auto()
    FMT_JSON = auto()
    FMT_PICKLE = auto()

    @classmethod
    def enumvalue(cls, s:str):
        return OutputFormat['FMT_' + s.upper()]

    @property
    @lru_cache(4)
    def cname(self)->str:
        return self.name.replace('FMT_', '').lower()

def process_numpy_attr(v: numpy.ndarray, op_index: int, opstats: Any, k: str) -> None:
    """Process a numpy array attribute for JSON serialization.

    Converts numpy arrays to descriptive strings containing shape, dtype, and value
    information (truncated for large arrays as needed)

    Args:
        v: The numpy array to process.
        op_index: The index of the operator in the model.
        opstats: The operator statistics object containing the attribute.
        k: The key of the attribute in opstats.attrs.
    """
    # Truncate large arrays for logging
    if v.size > NUMPY_ARRAY_SIZE_THRESHOLD:
        truncated = numpy.array2string(v, threshold=10, edgeitems=3)
        value_for_output = f"shape={v.shape}, dtype={v.dtype}, truncated: {truncated}"
    else:
        value_for_output = f"shape={v.shape}, dtype={v.dtype}, value={v.tolist()}"
    if opstats.optype in ['Constant', 'ConstantOfShape']:
        logger.warning(
            f"Unexpected numpy.ndarray value for operator op#{op_index} "
            f"(opname {opstats.opname}, optype {opstats.optype}): {k} = {value_for_output}"
        )
    opstats.attrs[k] = value_for_output

def prepare_model_for_json(model: BaseModel_SubType) -> BaseModel_SubType:
    """Prepare a Pydantic model for JSON serialization by handling numpy arrays.

    Checks for numpy arrays in operatorstats attributes and creates a deep copy
    if any are found to avoid mutating the original model. Then processes each
    numpy array to make it JSON-serializable.

    Args:
        model: The Pydantic BaseModel to prepare.

    Returns:
        The prepared model (original or deep copy) with numpy arrays converted.
    """
    if not hasattr(model, 'operatorstats'):
        return model
    has_numpy_arrays = any(
        isinstance(v, numpy.ndarray)
        for opstats in model.operatorstats
        if hasattr(opstats, 'attrs')
        for v in opstats.attrs.values()
    )
    if not has_numpy_arrays:
        return model
    model_to_dump = copy.deepcopy(model)
    if TYPE_CHECKING:
        assert hasattr(model_to_dump, 'operatorstats')
    for op_index, opstats in enumerate(model_to_dump.operatorstats):
        if hasattr(opstats, 'attrs'):
            for k, v in opstats.attrs.items():
                if isinstance(v, numpy.ndarray):
                    process_numpy_attr(v, op_index, opstats, k)
    return model_to_dump

def _to_builtin(obj: Any) -> Any:
    """Recursively convert numpy scalars/arrays in nested structures
    into plain Python types so YAML/JSON (and Pydantic) can serialize them."""

    if isinstance(obj, numpy.generic):
        return obj.item()
    if isinstance(obj, numpy.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: _to_builtin(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_builtin(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_to_builtin(v) for v in obj)
    if isinstance(obj, set):
        return [_to_builtin(v) for v in obj]
    return obj


def save_data(model: BaseModel, filename, outputfmt: OutputFormat)->None:
    if outputfmt == OutputFormat.FMT_NONE:
        return
    elif outputfmt == OutputFormat.FMT_YAML:
        with open(filename, 'w') as fout:
            data = model.model_dump()
            data = _to_builtin(data)
            yaml.dump(data, fout, indent=4, Dumper=yaml.CDumper)
    elif outputfmt == OutputFormat.FMT_JSON:
        model_to_dump = prepare_model_for_json(model)
        data = model_to_dump.model_dump()
        data = _to_builtin(data)
        with open(filename, 'w') as fout:
            json.dump(data, fout, indent=4, default=str)
    elif outputfmt == OutputFormat.FMT_PICKLE:
        with open(filename, 'wb') as foutbin:
            pickle.dump(model, foutbin)

def format_tensor_for_stats(tensor, shape_override=None) -> str:
    """Format a single tensor as name[dim1xdim2xdim3{|hw:dim1xdim2}]:precision for stats output.

    The optional ``|hw:`` suffix encodes the hardware NHWC-flattened shape
    (tensor.hw_shape) alongside the logical NCHW shape. This suffix is
    **diagnostic-only**: it appears in the raw stats CSV for human / post-hoc
    inspection but is NOT consumed by downstream layer-comparison tooling.
    ``show_layers_polaris._parse_tensor_fields`` strips it before returning
    shapes, so compare_layers (and anything else built on layers_polaris) sees
    only the logical NCHW shape.

    Args:
        tensor: The tensor to format.
        shape_override: If provided, use this shape instead of the live tensor.shape.
            Used by _extract_tensor_info to pass frozen shapes from SimOp so that
            post-op set_shape mutations don't corrupt recorded shapes.
    """
    name = tensor.name
    shape = shape_as_optional_list(
        shape_override if shape_override is not None else tensor.shape
    ) or []
    # Prefer the original ttnn DataType name (e.g. "bfloat8_b") over the
    # numpy dtype name (e.g. "float32") because multiple ttnn types collapse
    # to the same numpy dtype (BFLOAT8_B, BFLOAT4_B, FLOAT32 -> np.float32).
    ttnn_dtype = getattr(tensor, '_ttnn_dtype', None)
    if ttnn_dtype is not None:
        precision = ttnn_dtype.name.lower()
    elif hasattr(tensor.dtype, 'name'):
        precision = tensor.dtype.name.lower()
    elif isinstance(tensor.dtype, str):
        precision = tensor.dtype.lower()
    else:
        precision = str(tensor.dtype).lower()
    shape_str = 'x'.join(str(d) for d in shape) if shape else ''
    # Append hw_shape (NHWC-flattened) as a `|hw:` suffix for diagnostic
    # visibility in the raw stats CSV. The suffix is stripped by
    # ``show_layers_polaris._parse_tensor_fields`` before downstream tooling
    # sees the shape — see ``format_tensor_for_stats`` docstring for details.
    hw_shape = getattr(tensor, 'hw_shape', None)
    if hw_shape is not None:
        hw_str = 'x'.join(str(d) for d in hw_shape)
        shape_str = f'{shape_str}|hw:{hw_str}'
    return f'{name}[{shape_str}]:{precision}'

class HLMStats:
    def __init__(self, _dev, _wlgraph, _wlinfo, _sinfo):
        self.device                  = _dev
        # Note: For backward compatibility, Device stores architecture package name in 'devname'
        # and device instance name in 'name'. Here we map them to their output field names:
        self.archname                = _dev.devname  # Architecture package name (e.g., "Grendel", "Wormhole")
        self.devname                 = _dev.name     # Device instance name (e.g., "Q1_A1", "n150")
        self.devFreqMHz              = _dev.freq_MHz
        self.wlgraph                 = _wlgraph
        self.wlgroup                 = _wlinfo['wlg']
        self.wlname                  = _wlinfo['wln']
        self.wlinstance              = _wlinfo['wli']
        self.batchsize               = _wlinfo['wlb']
        self.flag_dump_stats_csv     = _sinfo['flag_dump_stats_csv']
        self.outputfmt               = _sinfo['outputfmt']
        self.stat_dir                = _sinfo['stat_dir']
        self.config_dir              = _sinfo['config_dir']
        self.odir                    = _sinfo['odir']
        self.saved_devices: Set[str] = _sinfo['saved_devices']

        self.check_precision()

        return

    @staticmethod
    def _tensor_attrs_dict(tensor) -> dict:
        """Return a dict of layout/memory/dtype for a single tensor."""
        layout = getattr(tensor, 'layout', None)
        layout_str = layout.name if layout is not None else None
        mem = tensor.memory_config() if callable(getattr(tensor, 'memory_config', None)) else None
        mem_str = str(mem) if mem is not None else None
        ttnn_dtype = getattr(tensor, '_ttnn_dtype', None)
        if ttnn_dtype is not None:
            dtype_str = ttnn_dtype.name.lower()
        elif hasattr(tensor.dtype, 'name'):
            dtype_str = tensor.dtype.name.lower()
        elif isinstance(tensor.dtype, str):
            dtype_str = tensor.dtype.lower()
        else:
            dtype_str = str(tensor.dtype).lower()
        return {'layout': layout_str, 'memory': mem_str, 'dtype': dtype_str}

    def _extract_tensor_info(self, op):
        """Extract tensor information (name and shape) for input, output, and weight tensors.

        Returns a dict with four keys:
        - input_tensors: String representation (name[dim1xdim2]:precision;…)
        - output_tensors: String representation
        - weight_tensors: String representation
        - tensor_attributes: JSON-serializable dict with per-tensor layout/memory/dtype
        """
        input_parts = []
        output_parts = []
        weight_parts = []
        input_attrs = []
        output_attrs = []

        # Prefer frozen shapes from SimOp (captured at op execution time) over
        # live tensor shapes which may have been mutated by later set_shape() calls.
        frozen_in = getattr(op, '_frozen_input_shapes', [])
        frozen_out = getattr(op, '_frozen_output_shapes', [])

        # Process input tensors
        for i, tensor_name in enumerate(op.inList):
            if tensor_name in self.wlgraph._tensors:
                tensor = self.wlgraph._tensors[tensor_name]
                shape_ov = frozen_in[i] if i < len(frozen_in) else None
                input_parts.append(format_tensor_for_stats(tensor, shape_override=shape_ov))
                input_attrs.append(self._tensor_attrs_dict(tensor))

                # If tensor is a parameter/weight, also add to weight_tensors
                if tensor.is_param:
                    weight_parts.append(format_tensor_for_stats(tensor, shape_override=shape_ov))
            else:
                WARNING(
                    f"Tensor '{tensor_name}' not found in workload graph tensors for op '{op.name}'.",
                    once=True
                )

        # Process output tensors
        for i, tensor_name in enumerate(op.outList):
            if tensor_name in self.wlgraph._tensors:
                tensor = self.wlgraph._tensors[tensor_name]
                shape_ov = frozen_out[i] if i < len(frozen_out) else None
                output_parts.append(format_tensor_for_stats(tensor, shape_override=shape_ov))
                output_attrs.append(self._tensor_attrs_dict(tensor))
            else:
                WARNING(
                    f"Tensor '{tensor_name}' not found in workload graph tensors for op '{op.name}'.",
                    once=True
                )

        return {
            'input_tensors': ';'.join(input_parts),
            'output_tensors': ';'.join(output_parts),
            'weight_tensors': ';'.join(weight_parts),
            'tensor_attributes': json.dumps({'inputs': input_attrs, 'outputs': output_attrs}),
        }

    def dump_stats(self, dfreq):
        summary_dict = self.device.get_exec_stats(self.wlgraph, self.batchsize)

        graph_ordered_nodes = self.wlgraph.get_ordered_nodes()

        opstats_tbl = []
        for opnum,opname in enumerate(graph_ordered_nodes):
            op  = self.wlgraph.get_op(opname)

            # Extract tensor shape information
            tensor_info = self._extract_tensor_info(op)
            # Instructions the device charged (e.g. TopK's SFPU sort on WH/BH), else the descriptor's.
            charged_instrs = getattr(op, 'exec_instrs', None)
            if not isinstance(charged_instrs, dict):
                charged_instrs = op.perf_stats['instrs']

            val = {
                    'archname'         : self.archname,
                    'devname'          : self.devname,
                    'freq_MHz'         : self.devFreqMHz,
                    'pipe'             : op.uses_compute_pipe.upper(),
                    'precision'        : op.precision.upper(),
                    'wlgroup'          : self.wlgroup,
                    'wlname'           : self.wlname,
                    'wlinstance'       : self.wlinstance,
                    'batch'            : self.batchsize,
                    'opnum'            : opnum,
                    'opname'           : opname,
                    'is_input_node'    : self.wlgraph.is_input_node(opname),
                    'is_output_node'   : self.wlgraph.is_output_node(opname),
                    'optype'           : op.optype,
                    'op_rpt_count'     : op.repeat_count,
                    'attrs'            : op.attrs,
                    'inList'           : op.inList,
                    'outList'          : op.outList,
                    'input_tensors'    : tensor_info['input_tensors'],
                    'output_tensors'   : tensor_info['output_tensors'],
                    'weight_tensors'   : tensor_info['weight_tensors'],
                    'tensor_attributes': tensor_info['tensor_attributes'],
                    'domain'           : op.domain,
                    'opclass'          : op.opclass_str,
                    'removed'          : op.removed_in_optimization,
                    'fused'            : op.fused_in_optimization,
                    'fused_with_op'    : 'NA' if op.fused_with_op is None else op.fused_with_op,
                    'inElems'          : op.perf_stats['inElems'],
                    'outElems'         : op.perf_stats['outElems'],
                    'inBytes'          : op.perf_stats['inBytes'],
                    'outBytes'         : op.perf_stats['outBytes'],
                    'inDramBytes'      : op.inDramBytes,
                    'outDramBytes'     : op.outDramBytes,
                    'inL1Bytes'        : op.inL1Bytes,
                    'outL1Bytes'       : op.outL1Bytes,
                    'instrs'           : charged_instrs,
                    'inParamCount'     : op.perf_stats['inParamCount'],
                    'inActCount'       : op.perf_stats['inActCount'],
                    'outActCount'      : op.perf_stats['outActCount'],
                    'instr_count'      : sum(charged_instrs.values()),
                    'compute_cycles'   : op.compute_cycles,
                    'mem_rd_cycles'    : op.mem_rd_cycles,
                    'mem_wr_cycles'    : op.mem_wr_cycles,
                    }
            val.update(op.exec_stats)
            opstats_tbl.append(val)

        model_rows = copy.deepcopy(opstats_tbl)
        for rec in model_rows:
            for tmp in ['archname', 'devname', 'freq_MHz', 'wlgroup', 'wlname', 'wlinstance', 'batch']:
                del rec[tmp]

        model_dict = {
                'archname'     : self.archname,
                'devname'      : self.devname,
                'freq_MHz'     : self.devFreqMHz,
                'wlgroup'      : self.wlgroup,
                'wlname'       : self.wlname,
                'wlinstance'   : self.wlinstance,
                'batch'        : self.batchsize,
                'operatorstats': model_rows,
                }
        model = TTSimHLWlDevRunPerfStats(**model_dict)

        #dumps stats
        statF_parts  = [f"{self.devname}"]
        statF_parts += [] if dfreq is None else [f"f{dfreq}"]
        statF_parts += [f"{self.wlgroup}", f"{self.wlname}", f"{self.wlinstance}"]
        statF_parts += [] if self.batchsize is None else [f"b{self.batchsize}"]
        statF = "-".join(statF_parts) + '-opstats.csv'
        statP = self.stat_dir / statF

        if self.flag_dump_stats_csv:
            print_csv(opstats_tbl[0].keys(), opstats_tbl, statP)

        if self.outputfmt != OutputFormat.FMT_NONE:
            statyamlP = self.stat_dir / (statP.stem + '.' + self.outputfmt.cname)
            save_data(model, statyamlP, self.outputfmt)

            if self.devname not in self.saved_devices:
                devF = self.config_dir / f'{self.devname}.{self.outputfmt.cname}'
                save_data(self.device.simconfig_obj, devF, self.outputfmt)
                self.saved_devices.add(self.devname)
        else:
            statyamlP = None

        #collect and return dump summary stats
        final_summary_dict = {
                'archname'     : self.archname,
                'devname'      : self.devname,
                'freq_Mhz'     : self.devFreqMHz,
                'wlgroup'      : self.wlgroup,
                'wlname'       : self.wlname,
                'wlinstance'   : self.wlinstance,
                'bs'           : self.batchsize,
                }
        final_summary_dict.update(summary_dict)

        if self.outputfmt != OutputFormat.FMT_NONE:
            final_summary_dict['stat_filename'] = statyamlP.relative_to(self.odir).as_posix()
        else:
            final_summary_dict['stat_filename'] = ''

        return final_summary_dict

    def check_precision(self):
        _graph_ordered_nodes = self.wlgraph.get_ordered_nodes()
        for opnum, opname in enumerate(_graph_ordered_nodes):
            op = self.wlgraph.get_op(opname)
            if op.perf_stats['inElems'] == 0:
                continue
            val_in_bpe = op.perf_stats['inBytes'] // op.perf_stats['inElems']
            if (not op.removed_in_optimization) and val_in_bpe != get_bpe(get_sim_dtype(op.precision)):
                WARNING(
                        f"device={self.devname} workload={self.wlname} instance={self.wlinstance}" + \
                                f" optype={op.optype} opclass={op.opclass_str} input bpe mismatch:" + \
                                f" bytes/elems {val_in_bpe}  != operator precision {op.precision}" + \
                                f" bpe {get_bpe(get_sim_dtype(op.precision))}",
                    once=True
                )
        return
