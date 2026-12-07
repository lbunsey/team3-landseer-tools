"""Session/task-scoped source copies. No repository writes or code execution."""
import ast
from dataclasses import dataclass, replace
from threading import RLock
from typing import Literal

from langchain_core.tools import tool

from . import patch_store, patch_utils
from .patch_preview import prepare_patch


@dataclass(frozen=True)
class Draft:
    original_hash: str
    content: str
    operation: str
    source_patch_id: str | None = None
    revision: int = 0
    reviewed_revision: int = -1


_drafts = {}
_lock = RLock()


def _task(session_id, repo_name, task_id=''):
    from .add_dataset import add_dataset, runtime_task_summaries
    if not session_id:
        raise ValueError('A current session is required')
    matches = [t for t in runtime_task_summaries(session_id)
               if t['repo_name'].casefold() == repo_name.casefold()
               and (not task_id or t['task_id'] == task_id)]
    if len(matches) != 1:
        raise ValueError('Start add_dataset first; supply task_id if multiple tasks match this repository')
    task = matches[0]
    return add_dataset.invoke(dict(repo_name=task['repo_name'], dataset_name=task['dataset_name'],
                                  task_id=task['task_id'], session_id=session_id, action='status'))


def _key(task, session_id, file_path):
    return (session_id, task['task_id'], file_path.replace('\\', '/').casefold())


def _active_patch(task, file_path):
    return next((p['patch_id'] for p in task['patches']
                 if p['file_path'].casefold() == file_path.replace('\\', '/').casefold()), None)


def _check_base(repo_name, file_path, draft):
    target = patch_utils.resolve_target(repo_name, file_path, allow_missing=draft.operation == 'create')
    if draft.operation == 'create':
        if target.exists():
            raise ValueError('Create target now exists; draft was not saved or applied')
    elif patch_utils.compute_file_hash(target.read_bytes()) != draft.original_hash:
        raise ValueError('Original file changed; start a new task or reload the draft after inspecting the change')


def _load(task, session_id, repo_name, file_path):
    key = _key(task, session_id, file_path)
    draft = _drafts.get(key)
    active = _active_patch(task, file_path)
    if draft is None:
        if active:
            record = patch_store.get_patch(active)
            draft = Draft(record.original_hash if record.operation == 'modify' else '',
                          record.updated_content.decode('utf-8'), record.operation, active)
        else:
            raw = patch_utils.resolve_target(repo_name, file_path).read_bytes()
            draft = Draft(patch_utils.compute_file_hash(raw), raw.decode('utf-8'), 'modify')
        _drafts[key] = draft
    if active != draft.source_patch_id:
        raise ValueError('Saved proposal changed outside this draft. Use reload to read that proposal before editing again')
    _check_base(repo_name, file_path, draft)
    return key, draft


def _replace_symbol(source, symbol, new_text):
    tree = ast.parse(source.removeprefix('\ufeff'))
    matches = []

    def visit(nodes, prefix=''):
        for node in nodes:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                name = prefix + node.name
                if name == symbol:
                    matches.append(node)
                visit(node.body, name + '.')

    visit(tree.body)
    if len(matches) != 1:
        raise ValueError('symbol must identify exactly one existing function/class; use Class.method for methods')
    node = matches[0]
    # Require a complete same-named definition, rather than a partial body.
    import textwrap
    replacement = ast.parse(textwrap.dedent(new_text))
    if (len(replacement.body) != 1 or type(replacement.body[0]) is not type(node)
            or replacement.body[0].name != node.name):
        raise ValueError('new_text must contain exactly the complete same-named function/class, including its decorators')
    lines = source.splitlines(keepends=True)
    start = min([node.lineno] + [d.lineno for d in node.decorator_list]) - 1
    indent = ' ' * node.col_offset
    block = textwrap.indent(textwrap.dedent(new_text).rstrip('\n'), indent)
    if lines[node.end_lineno - 1].endswith('\n'):
        block += '\n'
    result = ''.join(lines[:start]) + block + ''.join(lines[node.end_lineno:])
    if source.startswith('\ufeff') and not result.startswith('\ufeff'):
        result = '\ufeff' + result
    return result


def export_draft(session_id, repo_name, file_path, task_id=''):
    """Return reviewed candidate contents to the shared patch dispatcher."""
    with _lock:
        task = _task(session_id, repo_name, task_id)
        _, draft = _load(task, session_id, repo_name, file_path)
        if draft.reviewed_revision != draft.revision:
            raise ValueError('Read the final candidate with edit_dataset_file(action="review") before saving this revision')
        prepared = prepare_patch(repo_name, file_path, draft.content, draft.original_hash, draft.operation)
        return dict(updated_content=prepared.updated_content.decode('utf-8'),
                    expected_hash=draft.original_hash, operation=draft.operation,
                    parent_patch_id=draft.source_patch_id)


def mark_saved(session_id, repo_name, file_path, task_id, patch_id):
    with _lock:
        task = _task(session_id, repo_name, task_id)
        key = _key(task, session_id, file_path)
        draft = _drafts[key]
        record = patch_store.get_patch(patch_id)
        if record.updated_content.decode('utf-8') == draft.content:
            _drafts[key] = replace(draft, source_patch_id=patch_id)


@tool
def edit_dataset_file(
    repo_name: str,
    file_path: str,
    action: Literal['read', 'replace_symbol', 'replace_text', 'create', 'review', 'reload'] = 'read',
    new_text: str = '',
    symbol: str = '',
    old_text: str = '',
    task_id: str = '',
    session_id: str = '',
) -> dict:
    """Read/edit a dataset task's cumulative in-memory source copy, never the live file.

    Start add_dataset, then read each file. replace_symbol accepts a qualified
    function/class name and its COMPLETE replacement definition (no line numbers).
    replace_text replaces exactly one literal fragment of the CURRENT copy; read
    it first, use small complete statements, and include context if ambiguous.
    Edits accumulate. Python syntax is checked after every edit without imports.
    Failed edits leave the last valid copy unchanged. create requires full content
    at an absent path with an existing parent directory. review returns the final
    source/diff and a manual source-review checklist; it does NOT certify logic.
    Then save via preview_patch(use_draft=True); do not resend source or line ranges.
    reload discards unsaved draft edits and reloads the latest saved proposal/base.
    No CPU tests, shell commands, downloads or repository writes occur here.
    """
    try:
        with _lock:
            task = _task(session_id, repo_name, task_id)
            key = _key(task, session_id, file_path)
            if action == 'reload':
                _drafts.pop(key, None)
            if action == 'create':
                if key in _drafts or _active_patch(task, file_path):
                    raise ValueError('A draft/proposal already exists; read and edit it instead of creating it again')
                prepared = prepare_patch(repo_name, file_path, new_text, '', 'create')
                draft = Draft('', prepared.updated_content.decode('utf-8'), 'create', revision=1)
                _drafts[key] = draft
            else:
                if action in {'replace_symbol', 'replace_text'} and key not in _drafts:
                    raise ValueError('Read this exact file with edit_dataset_file before editing its current copy')
                key, draft = _load(task, session_id, repo_name, file_path)
                if action in {'replace_symbol', 'replace_text'}:
                    source = draft.content.replace('\r\n', '\n')
                    proposed = new_text.replace('\r\n', '\n')
                    if action == 'replace_symbol':
                        if not symbol or old_text:
                            raise ValueError('replace_symbol requires symbol, without old_text')
                        updated = _replace_symbol(source, symbol, proposed)
                    else:
                        old = old_text.replace('\r\n', '\n')
                        if symbol or not old or source.count(old) != 1:
                            raise ValueError('old_text must match exactly once in the current copy; read it and include context')
                        updated = source.replace(old, proposed, 1)
                    if updated == source:
                        raise ValueError('Edit does not change the current copy')
                    prepared = prepare_patch(repo_name, file_path, updated, draft.original_hash, draft.operation)
                    draft = replace(draft, content=prepared.updated_content.decode('utf-8'),
                                    revision=draft.revision + 1, reviewed_revision=-1)
                    _drafts[key] = draft
            result = dict(ok=True, repo_name=repo_name, file_path=file_path, task_id=task['task_id'],
                          original_hash=draft.original_hash, operation=draft.operation,
                          draft_revision=draft.revision, repository_written=False, runtime_verified=False,
                          content=draft.content, complete=True)
            if action == 'review':
                prepared = prepare_patch(repo_name, file_path, draft.content, draft.original_hash, draft.operation)
                _drafts[key] = replace(draft, reviewed_revision=draft.revision)
                result.update(diff=prepared.diff, review_status='source_returned_for_review_not_logic_verified',
                    review_checklist=[
                        'Trace the real entry/selection to the new loader; preserve old dataset branches/defaults.',
                        'Check splits, sample/label format, channels, size and preprocessing.',
                        'Check original wrappers, augmentations and attack/trigger shape assumptions.',
                        'Check model output classes, loss and every changed cross-file signature/import/call.',
                        'Check clean/attack evaluation paths and logging; do not invent unavailable benchmarks.',
                        'Read/review other changed files and report unknowns; syntax is not runtime validation.',
                    ])
            return result
    except (ValueError, TypeError, KeyError, OSError, SyntaxError) as exc:
        return dict(ok=False, error=str(exc), repository_written=False, draft_unchanged=True,
                    **({'syntax_error': exc.syntax_error} if hasattr(exc, 'syntax_error') else {}))
