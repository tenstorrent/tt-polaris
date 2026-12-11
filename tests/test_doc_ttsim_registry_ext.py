# SPDX-FileCopyrightText: (C) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Tests for the docs build code: the reference-table extension (doc/_ext/ttsim_registry.py)
and the repo-link rewriter in doc/conf.py."""

import functools
import importlib.util
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from docutils import nodes  # type: ignore[import-untyped]
from docutils.parsers.rst import DirectiveError  # type: ignore[import-untyped]

from ttsim.ops.desc import initialize_op_desc
from ttsim.ops.desc.registry import get_opdesc_registry

_DOC_DIR = Path(__file__).resolve().parents[1] / 'doc'
_EXT_PATH = _DOC_DIR / '_ext' / 'ttsim_registry.py'
_BLOB = 'https://github.com/tenstorrent/tt-polaris/blob/main'
_TREE = 'https://github.com/tenstorrent/tt-polaris/tree/main'


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_ext():
    return _load_module('ttsim_registry_ext', _EXT_PATH)


@pytest.fixture
def conf(monkeypatch):
    # conf.py edits sys.path and os.environ at import; keep both changes inside this test.
    monkeypatch.setattr(sys, 'path', list(sys.path))
    with patch.dict(os.environ):
        yield _load_module('polaris_doc_conf', _DOC_DIR / 'conf.py')


def _directive(cls):
    """A directive instance without docutils' parser state; only `_note_deps` reads `state`."""
    d = cls.__new__(cls)
    d.state = SimpleNamespace(document=SimpleNamespace(settings=SimpleNamespace(env=Mock())))
    return d


def _first_column(table):
    return [row.children[0].astext() for row in table.findall(nodes.row)][1:]  # skip header


def _tables(result):
    return [n for n in result if isinstance(n, nodes.table)]


@pytest.mark.unit
def test_generated_tables_depend_on_the_extension_file():
    # A change to the table-building logic must regenerate the tables on an incremental build,
    # even when the registry and shim inputs are unchanged.
    ext = _load_ext()
    env = Mock()
    directive = SimpleNamespace(state=SimpleNamespace(document=SimpleNamespace(settings=SimpleNamespace(env=env))))

    ext._GeneratedDirective._note_deps(directive, [Path('/inputs/op.py')])

    noted = {Path(c.args[0]).resolve() for c in env.note_dependency.call_args_list}
    assert _EXT_PATH in noted
    assert Path('/inputs/op.py').resolve() in noted


@pytest.mark.unit
def test_simops_table_lists_every_registered_op_type():
    ext = _load_ext()
    initialize_op_desc()
    registry = get_opdesc_registry()._registry

    (table,) = _tables(_directive(ext.SimOpsTableDirective)._build_nodes())

    assert set(_first_column(table)) == set(registry)


@pytest.mark.unit
def test_onnx_table_and_stub_note_partition_the_ai_onnx_op_types():
    ext = _load_ext()
    initialize_op_desc()
    registry = get_opdesc_registry()._registry
    onnx_ops = {n for n, d in registry.items() if d.get('domain') == 'ai.onnx'}
    callable_ops = {n for n in onnx_ops if callable(registry[n].get('shape_inf_func'))}

    result = _directive(ext.ONNXSimOpMapDirective)._build_nodes()
    (table,) = _tables(result)

    assert set(_first_column(table)) == callable_ops
    stub_ops = onnx_ops - callable_ops
    if stub_ops:
        note = result[-1].astext()
        assert all(n in note for n in stub_ops)


@pytest.mark.unit
def test_ttnn_table_excludes_private_and_shadowed_names():
    ext = _load_ext()

    result = _directive(ext.TTNNSimOpMapDirective)._build_nodes()
    (table,) = _tables(result)
    shims = _first_column(table)

    assert shims
    assert not any(s.startswith('_') for s in shims)
    assert 'permute' not in shims and 'reshape' not in shims
    assert 'permute' in result[-1].astext() and 'reshape' in result[-1].astext()


@pytest.mark.unit
def test_overridden_op_names_covers_every_rebinding_after_the_star_import(tmp_path, monkeypatch):
    ext = _load_ext()
    init_py = tmp_path / '__init__.py'
    init_py.write_text(
        'def before(): pass\n'
        'from .op import *\n'
        'from .ttnn_shim import permute, other as renamed\n'
        'def reshape(): pass\n'
        'async def gather(): pass\n'
        'add = 1\n'
        'mul: int = 2\n'
        'sub, div = 3, 4\n'
    )
    monkeypatch.setattr(ext, '_TTNN_INIT_PY', init_py)

    assert ext._overridden_op_names() == {'permute', 'renamed', 'reshape', 'gather', 'add', 'mul', 'sub', 'div'}


@pytest.mark.unit
def test_shape_fn_cell_handles_callables_without_a_name_and_string_stubs():
    ext = _load_ext()

    def shape_fn():
        pass

    class CallableShapeFn:
        def __call__(self):
            pass

    assert ext._shape_fn_cell(shape_fn) == ('code', 'shape_fn')
    assert ext._shape_fn_cell(functools.partial(shape_fn)) == ('code', 'partial')
    assert ext._shape_fn_cell(CallableShapeFn()) == ('code', 'CallableShapeFn')
    assert ext._shape_fn_cell('todo_shape_fn') == [('code', 'todo_shape_fn'), ' (declared, unimplemented)']


@pytest.mark.unit
def test_directive_run_raises_a_docutils_error_when_the_table_cannot_be_built():
    # A warning node would let `sphinx-build -W` pass with the table missing; an error fails it.
    ext = _load_ext()

    class Broken(ext._GeneratedDirective):
        def _build_nodes(self):
            raise RuntimeError('registry unavailable')

    with pytest.raises(DirectiveError) as exc_info:
        _directive(Broken).run()

    assert exc_info.value.level == 3                       # docutils "error", not a warning
    assert 'registry unavailable' in exc_info.value.msg


def _rewrite(conf, text, docname='user_guide', env=None):
    source = [text]
    conf._rewrite_repo_links(SimpleNamespace(srcdir=str(_DOC_DIR), env=env or Mock()), docname, source)
    return source[0]


@pytest.mark.unit
def test_rewrite_records_conf_and_linked_files_as_dependencies(conf):
    # An incremental build must re-read a page when conf.py or a linked file changes or is deleted;
    # otherwise the page keeps a stale GitHub URL and `-W` passes for a deleted target.
    env = Mock()
    repo_root = _DOC_DIR.parent

    _rewrite(conf, '[f](../ttsim/back/device.py) [d](../ttsim/front/ttnn/) [t](../ttsim/tpyo.py)', env=env)

    noted = {Path(c.args[0]).resolve() for c in env.note_dependency.call_args_list}
    assert all(c.kwargs == {'docname': 'user_guide'} for c in env.note_dependency.call_args_list)
    assert noted == {(_DOC_DIR / 'conf.py').resolve(), repo_root / 'ttsim/back/device.py'}


@pytest.mark.unit
@pytest.mark.parametrize('text, expected', [
    ('[x](../ttsim/back/device.py)', f'[x]({_BLOB}/ttsim/back/device.py)'),
    ('[x](../ttsim/front/ttnn/)', f'[x]({_TREE}/ttsim/front/ttnn)'),
    ('[x](../ttsim/back/device.py#L10)', f'[x]({_BLOB}/ttsim/back/device.py#L10)'),
    ('[x](README_dynamic_badges.md)', f'[x]({_BLOB}/doc/README_dynamic_badges.md)'),
    ('[`op.py`](../ttsim/ops/op.py)', f'[`op.py`]({_BLOB}/ttsim/ops/op.py)'),
    ('[a link\nwrapped](../ttsim/ops/op.py)', f'[a link\nwrapped]({_BLOB}/ttsim/ops/op.py)'),
    ('`unclosed\n\n[x](../ttsim/ops/op.py) `', f'`unclosed\n\n[x]({_BLOB}/ttsim/ops/op.py) `'),  # span ends at a blank line
])
def test_rewrite_sends_repo_content_to_github(conf, text, expected):
    assert _rewrite(conf, text) == expected


@pytest.mark.unit
@pytest.mark.parametrize('text', [
    '[x](user_guide.md)',                                   # in-tree doc page
    '[x](overview.md#system-layers)',                       # in-tree doc page with an anchor
    '[x](../ttsim/tpyo.py)',                                # typo: must still fail `-W`
    '[x](https://example.com/a.py)',                        # already absolute
    '![diagram](../config/tt_bh.yaml)',                     # image
    'Use `[x](../config/tt_bh.yaml)` in a page.',           # inline code
    'Use `an example\n[x](../config/tt_bh.yaml)` in a page.',  # inline code across a line break
    '```markdown\nsee [x](../config/tt_bh.yaml)\n```\n',    # fenced block
    '  ~~~\n  [x](../config/tt_bh.yaml)\n  ~~~\n',          # indented tilde fence
    '```\n[x](../config/tt_bh.yaml)\n',                     # unclosed fence runs to the end
])
def test_rewrite_leaves_other_targets_untouched(conf, text):
    assert _rewrite(conf, text) == text


@pytest.mark.unit
def test_rewrite_resumes_after_a_closed_fence(conf):
    text = '````\n```\n[x](../config/tt_bh.yaml)\n````\n[y](../config/tt_bh.yaml)\n'

    assert _rewrite(conf, text) == (
        '````\n```\n[x](../config/tt_bh.yaml)\n````\n'
        f'[y]({_BLOB}/config/tt_bh.yaml)\n'
    )
