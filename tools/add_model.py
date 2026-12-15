"""add_model: proposes the code changes that make a cloned repo support a new model
(details in the tool docstring below). It never writes the repo itself: every changed file
becomes a pending patch that a person approves or rejects in the CLI (tools/patch_review.py).
Terminal: python -m tools.add_model <repo_name> <model_name> [model_code.py]"""

import ast
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import warnings
from collections import defaultdict
from pathlib import Path

from langchain_core.tools import tool

from . import patch_preview, patch_store, patch_utils
from .model_templates import find_template, template_names, template_title

REPOS_DIR = Path(__file__).resolve().parent.parent / "repos"
SKIP_DIRS = {"venv", "env", "node_modules", "__pycache__", "site-packages", "build", "dist"}

NAME_WORDS = {"model", "model_name", "model_type", "model_arch", "arch", "arch_name", "arch_type",
              "architecture", "backbone", "network", "network_name", "net", "net_name"}
REGISTRY_VAR = re.compile(
    r"(^|_)(models?|archs?|architectures?|backbones?|networks?)"
    r"(_names?|_list|_dict|_map|_registry|_choices|_zoo|_fns?)?$")
CHAIN_METHODS = {"to", "cuda", "cpu", "eval", "train", "float", "half"}   # resnet18(...).to(device)
SMOKE_TIMEOUT = 180


# ---------- helpers ----------

def normalize(name):
    """ResNet-18, resnet18 and resnet_18 all become 'resnet18'."""
    return re.sub(r"[^a-z0-9]", "", name.lower())


def words(node):
    """An expression as words: args.model.lower() -> ['args', 'model']."""
    return re.findall(r"\w+", re.sub(r"\.(lower|upper|strip)\(\)", "", ast.unparse(node)))


def strings(node):
    """The string constants in a literal: 'a', ['a', 'b'] or {'a': ...}."""
    items = node.elts if isinstance(node, (ast.List, ast.Tuple, ast.Set)) else \
        node.keys if isinstance(node, ast.Dict) else [node]
    return [i.value for i in items if isinstance(i, ast.Constant) and isinstance(i.value, str)]


def is_model_var(node):
    """True for args.model, opt.arch.lower(), cfg['model']['name'], model_name, netname, ..."""
    w = [] if isinstance(node, ast.Constant) else [x.lower() for x in words(node)]
    # netname / modelName / arch_type / base_architecture all count: compare with the separators removed
    return bool(w) and bool({normalize(w[-1]), normalize("_".join(w[-2:])), normalize(w[-1].split("_")[-1])}
                            & {normalize(n) for n in NAME_WORDS})


def named_after(callee, key):
    """resnet18 and resnet18_features are named after the key 'resnet18'; resnet180 is not."""
    c, k = normalize(callee), normalize(key)
    return bool(k) and c.startswith(k) and (len(c) == len(k) or not c[len(k)].isdigit())


def call_args(src, call):
    """The argument part of a call as written: `(pretrained=pretrained)`."""
    return src.text[src.end(call.func):src.end(call)]


def compared(test):
    """(model variable, string constant) pairs in `args.model == 'x'` / `model in ['x', 'y']`."""
    if not isinstance(test, ast.Compare):
        return []
    pairs, sides = [], [test.left] + test.comparators
    for op, a, b in zip(test.ops, sides, sides[1:]):
        if isinstance(op, ast.Eq):
            for var, value in ((a, b), (b, a)):
                if is_model_var(var) and isinstance(value, ast.Constant) and isinstance(value.value, str):
                    pairs.append((var, value))
        elif isinstance(op, ast.In) and is_model_var(a) and isinstance(b, (ast.List, ast.Tuple, ast.Set)):
            pairs += [(a, e) for e in b.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)]
    return pairs


def constructor(stmt):
    """The model-building call in `return f(...)` / `net = f(...).to(dev)`, else None."""
    value = getattr(stmt, "value", None)
    while isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute) \
            and value.func.attr in CHAIN_METHODS:
        value = value.func.value
    return value if isinstance(value, ast.Call) and isinstance(value.func, (ast.Name, ast.Attribute)) else None


def top_level_names(tree):
    """Names a module defines or imports at top level."""
    names = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names |= {(a.asname or a.name).split(".")[0] for a in node.names}
        elif isinstance(node, ast.Assign):
            names |= {t.id for t in node.targets if isinstance(t, ast.Name)}
    return names


class Source:
    """One repo file: its text, syntax tree and the edits proposed for it."""

    def __init__(self, path, rel):
        self.path, self.rel = path, rel
        self.text = path.read_bytes().decode("utf-8")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")   # the scanned repo's own warnings are not ours
            self.tree = ast.parse(self.text)
        self.lines = self.text.splitlines(keepends=True)
        self.starts = [0]
        for line in self.lines:
            self.starts.append(self.starts[-1] + len(line))
        self.edits = []                       # (offset, text to insert / replace span)

    def pos(self, lineno, col):               # AST columns count UTF-8 bytes
        return self.starts[lineno - 1] + len(self.lines[lineno - 1].encode()[:col].decode(errors="ignore"))

    def start(self, node):
        return self.pos(node.lineno, node.col_offset)

    def end(self, node):
        return self.pos(node.end_lineno, node.end_col_offset)

    def seg(self, node):
        return self.text[self.start(node):self.end(node)]

    def indent(self, lineno):
        line = self.lines[lineno - 1]
        return line[:len(line) - len(line.lstrip())]

    def insert(self, offset, text):
        self.edits.append((offset, text))

    def updated(self):
        text = self.text
        for offset, new in sorted(self.edits, key=lambda e: e[0], reverse=True):
            text = text[:offset] + new + text[offset:]
        return text


def splice(src, outer, inner, new):
    """Source of `outer` with the `inner` node inside it replaced by `new`."""
    return src.text[src.start(outer):src.start(inner)] + new + src.text[src.end(inner):src.end(outer)]


def append_item(src, container, last, item, indent_line=None):
    """Insert `item` after `last`, the final element of a list/dict literal, keeping its layout."""
    offset = src.end(last)
    comma = re.match(r"\s*,", src.text[offset:src.end(container)])
    if last.end_lineno < container.end_lineno or last.lineno > container.lineno:   # one element per line
        indent = src.indent(indent_line or last.lineno)
        if comma:
            src.insert(offset + comma.end(), f"\n{indent}{item},")
        else:
            src.insert(offset, f",\n{indent}{item}")
    else:
        src.insert(offset + comma.end() if comma else offset, f" {item}," if comma else f", {item}")


# ---------- scanning ----------

def load_sources(root):
    """Every parsable Python file in the repo, plus top-level definitions by name."""
    sources, defs = {}, defaultdict(list)     # rel -> Source; name -> [(rel, node)]
    for folder, subfolders, files in os.walk(root):   # os.walk never follows symlinked folders
        subfolders[:] = sorted(d for d in subfolders if d not in SKIP_DIRS and not d.startswith("."))
        for name in sorted(files):
            path = Path(folder) / name
            if not name.endswith(".py") or path.is_symlink() or path.stat().st_size > patch_utils.MAX_FILE_BYTES:
                continue
            rel = path.relative_to(root).as_posix()
            try:
                src = Source(path, rel)
            except (SyntaxError, ValueError, UnicodeDecodeError):
                continue                      # e.g. Python 2 code
            sources[rel] = src
            for node in src.tree.body:
                if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                    defs[node.name].append((rel, node))
            if len(sources) >= 3000:          # safety limit for huge repos
                return sources, defs
    return sources, defs


def find_sites(src):
    """Places in one file where the repo selects or lists models by name."""
    sites, elifs = [], set()
    looked_up = {}                            # FEATURES[base_architecture](pretrained=...): dict name -> that call
    for node in ast.walk(src.tree):
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and is_model_var(node.slice):
            looked_up.setdefault(node.value.id, None)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Subscript) \
                and isinstance(node.func.value, ast.Name) and is_model_var(node.func.slice):
            looked_up[node.func.value.id] = looked_up.get(node.func.value.id) or node
    for node in ast.walk(src.tree):
        if isinstance(node, ast.If) and id(node) not in elifs:        # if model == 'x': ... elif ...
            branches = [node]
            while len(branches[-1].orelse) == 1 and isinstance(branches[-1].orelse[0], ast.If) \
                    and src.lines[branches[-1].orelse[0].lineno - 1].lstrip().startswith("elif"):
                branches.append(branches[-1].orelse[0])
                elifs.add(id(branches[-1]))
            keys = [c.value for b in branches for _, c in compared(b.test)]
            if keys:
                sites.append({"kind": "if-chain", "src": src, "node": node, "branches": branches, "keys": keys})

        elif isinstance(node, (ast.Assign, ast.AnnAssign)):           # MODELS = {'x': X} / ['x']
            targets = getattr(node, "targets", None) or [node.target]
            value = node.value
            names = [(words(t) or [""])[-1] for t in targets]
            indexed = [n for n in names if n in looked_up and isinstance(value, ast.Dict)]   # used as d[args.arch]
            if (indexed or any(REGISTRY_VAR.search(n.lower()) for n in names)) and \
                    isinstance(value, (ast.Dict, ast.List, ast.Tuple)) and strings(value):
                kind = "registry" if isinstance(value, ast.Dict) else "name list"
                sites.append({"kind": kind, "src": src, "node": value, "keys": strings(value),
                              "call": looked_up.get(indexed[0]) if indexed else None})

        elif isinstance(node, ast.Call):
            w = words(node.func)
            if isinstance(node.func, ast.Call) and words(node.func.func) == ["eval"] and node.func.args \
                    and is_model_var(node.func.args[0]):              # net = eval(args.network)()
                sites.append({"kind": "eval", "src": src, "node": node, "keys": [], "var": node.func.args[0]})
            elif w[-1:] == ["add_argument"]:                           # --model ... choices=[...]
                flags = {f.lstrip("-").replace("-", "_").lower() for a in node.args for f in strings(a)}
                if flags & NAME_WORDS:
                    for kw in node.keywords:
                        if kw.arg == "choices" and isinstance(kw.value, (ast.List, ast.Tuple)) and strings(kw.value):
                            sites.append({"kind": "argparse choices", "src": src, "node": kw.value,
                                          "keys": strings(kw.value)})
                    flag = sorted(f for a in node.args for f in strings(a) if f.startswith("--"))
                    if flag:
                        sites.append({"kind": "flag", "src": src, "node": node, "keys": [], "flag": flag[0]})
            elif w == ["getattr"] and len(node.args) >= 2 and isinstance(node.args[0], ast.Name) \
                    and is_model_var(node.args[1]):                   # getattr(models, args.arch)
                sites.append({"kind": "getattr", "src": src, "node": node, "keys": [],
                              "module": node.args[0].id})
    return sites


def package_dir(src, module_name, root):
    """The local package a name in `src` refers to (`import models` -> root/models), or None."""
    for node in src.tree.body:
        if isinstance(node, ast.Import):
            for a in node.names:
                if (a.asname or a.name) == module_name:
                    folder = root.joinpath(*a.name.split("."))
                    return folder if (folder / "__init__.py").is_file() else None
        elif isinstance(node, ast.ImportFrom):
            for a in node.names:
                if (a.asname or a.name) == module_name:
                    base = src.path.parent if node.level else root
                    for _ in range(max(node.level - 1, 0)):
                        base = base.parent
                    folder = base.joinpath(*(node.module or "").split("."), a.name) if node.module \
                        else base / a.name
                    return folder if (folder / "__init__.py").is_file() else None
    return None


# ---------- planning the change ----------

def accepts(fn, call):
    """Could `fn` (a def or class node) be called with the arguments of `call`? True when unsure."""
    if isinstance(fn, ast.ClassDef):
        fn = next((n for n in fn.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"), None)
        if fn is None:
            return True                                               # inherited __init__: can't tell
        params = (fn.args.posonlyargs + fn.args.args)[1:]             # drop self
    elif isinstance(fn, ast.FunctionDef):
        params = fn.args.posonlyargs + fn.args.args
    else:
        return True
    a = fn.args
    if any(isinstance(x, ast.Starred) for x in call.args) or any(k.arg is None for k in call.keywords):
        return True
    if len(call.args) > len(params) and not a.vararg:
        return False
    named = {p.arg for p in params[len(call.args):]} | {p.arg for p in a.kwonlyargs}
    return all(k.arg in named for k in call.keywords) or a.kwarg is not None


def template_branch(site, fn=None):
    """(branch, compared var, string const, constructor call) to copy, preferring a branch whose call
    is named after its key (resnet18 -> resnet18(...)) and, given the new model's def `fn`, whose
    arguments it accepts. Also says whether the name matched and whether the arguments fit."""
    best, best_rank = None, None
    for branch in site["branches"]:
        pairs = compared(branch.test)
        call = next((c for c in map(constructor, branch.body) if c is not None), None)
        if len(pairs) != 1 or call is None:
            continue
        var, const = pairs[0]
        exact = normalize(words(call.func)[-1]).startswith(normalize(const.value))   # resnet18_encoder too
        fits = fn is None or accepts(fn, call)
        rank = (fits, exact)
        if best_rank is None or rank > best_rank:
            best, best_rank = (branch, var, const, call), rank
        if rank == (True, True):
            break
    return (best, best_rank[1], best_rank[0]) if best else (None, False, False)


def name_suffixes(dispatch):
    """Endings the repo's factories add to their keys: 'resnet18' -> resnet18_encoder gives {'encoder'}."""
    found = set()
    for s in dispatch:
        for branch in s.get("branches", []):
            call = next((c for c in map(constructor, branch.body) if c is not None), None)
            for _, const in compared(branch.test) if call is not None else []:
                callee, key = normalize(words(call.func)[-1]), normalize(const.value)
                if callee.startswith(key) and callee != key and not callee[len(key)].isdigit():
                    found.add(callee[len(key):])
        if s["kind"] == "registry":                                   # {'resnet18': resnet18_features}
            for k, v in zip(s["node"].keys, s["node"].values):
                if isinstance(k, ast.Constant) and isinstance(k.value, str) and words(v):
                    callee, key = normalize(words(v)[-1]), normalize(k.value)
                    if named_after(callee, key) and callee != key:
                        found.add(callee[len(key):])
    return found


def plan_if_chain(site, key, factory, notes, import_line, fn=None):
    """Add `elif <var> == '<key>':` with a copy of an existing branch body.
    Returns (the new call, whether the copied branch imports the model itself), or (None, False)."""
    src, branches = site["src"], site["branches"]
    picked, exact, fits = template_branch(site, fn)
    if picked is None:
        notes.append(f"{src.rel}:{site['node'].lineno}: if-chain has no branch to copy, so it was left alone.")
        return None, False
    branch, var, const, call = picked
    if not fits:
        notes.append(f"{src.rel}:{site['node'].lineno}: left alone: every model here is built like "
                     f"`{src.seg(call)}`, and {factory} does not accept those arguments.")
        return None, False
    if not exact:
        notes.append(f"{src.rel}:{branch.lineno}: copied the call arguments of the '{const.value}' branch; "
                     "check they fit the new model.")
    # rewrite the constructor's name, and any import of the old constructor inside the branch
    swaps, local_import = [(call.func, factory)], False
    for stmt in branch.body:
        if isinstance(stmt, (ast.Import, ast.ImportFrom)) and \
                words(call.func)[0] in {(a.asname or a.name).split(".")[0] for a in stmt.names}:
            swaps.append((stmt, import_line))
            local_import = True
    extra = [st for st in branch.body if constructor(st) is not call and not isinstance(st, (ast.Import, ast.ImportFrom))]
    if extra:
        notes.append(f"{src.rel}:{branch.lineno}: also copied {len(extra)} other line(s) of the '{const.value}' "
                     f"branch (e.g. `{src.seg(extra[0]).splitlines()[0][:80]}`); check they fit the new model.")
    quote = src.seg(const)[0] if src.seg(const)[:1] in ("'", '"') else "'"
    indent = src.indent(site["node"].lineno)
    first, last_stmt = branch.body[0], branch.body[-1]
    if first.lineno == branch.test.lineno:                            # if x == 'a': return f()
        b0, b1, lead = src.start(first), src.end(last_stmt), indent + "    "
    else:
        b0, b1, lead = src.starts[first.lineno - 1], src.starts[last_stmt.end_lineno], ""
    body = src.text[b0:b1]
    for node, text in sorted(swaps, key=lambda sw: src.start(sw[0]), reverse=True):
        body = body[:src.start(node) - b0] + text + body[src.end(node) - b0:]
    body = lead + body + ("" if body.endswith("\n") else "\n")
    new = f"{indent}elif {src.seg(var)} == {quote}{key}{quote}:\n{body}"

    last = branches[-1]
    if last.orelse:                                                   # insert before `else:`
        for lineno in range(last.orelse[0].lineno, last.body[-1].end_lineno, -1):
            if re.match(r"\s*else\s*:", src.lines[lineno - 1]):
                src.insert(src.starts[lineno - 1], new)
                break
        else:
            notes.append(f"{src.rel}:{last.lineno}: could not find the 'else:' line, so this if-chain was left alone.")
            return None, False
    else:
        offset = src.starts[last.body[-1].end_lineno]
        src.insert(offset, new if src.text[offset - 1:offset] == "\n" else "\n" + new)
    return splice(src, call, call.func, factory), local_import


def plan_registry(site, key, factory, notes):
    src, node = site["src"], site["node"]
    is_list = not isinstance(node, ast.Dict)                          # name list or argparse choices
    quote = src.seg(node.elts[0] if is_list else node.keys[0])[0]
    if is_list:
        append_item(src, node, node.elts[-1], f"{quote}{key}{quote}")
        return
    for k, v in zip(node.keys, node.values):                          # copy an entry built like its key
        hit = next((n for n in ast.walk(v) if isinstance(n, (ast.Name, ast.Attribute))
                    and named_after(words(n)[-1], str(getattr(k, "value", "")))), None)
        if hit is not None:
            value = splice(src, v, hit, factory)
            append_item(src, node, node.values[-1], f"{quote}{key}{quote}: {value}", node.keys[-1].lineno)
            return
    notes.append(f"{src.rel}:{node.lineno}: could not tell how registry entries are built, so it was left alone.")


def import_line(src, def_rel, factory, root, anchor=None, defs=None):
    """`from <module> import <factory>` as `src` should write it: in the same style as the file's
    import of an existing model (`from networks import resnet18_encoder` -> `from vgg import vgg16`)."""
    for n in ast.walk(src.tree):
        if anchor and isinstance(n, ast.ImportFrom) and not n.level and n.module \
                and anchor in {a.name for a in n.names}:
            parts = tuple(n.module.split("."))
            for rel, _ in (defs or {}).get(anchor, []):
                anchor_path = Path(rel).with_suffix("").parts
                if anchor_path[-len(parts):] == parts:             # where the file imports modules from
                    base, new = anchor_path[:-len(parts)], Path(def_rel).with_suffix("").parts
                    if new[:len(base)] == base:
                        return f"from {'.'.join(new[len(base):])} import {factory}"
    def_path = root / def_rel
    relative = any(isinstance(n, ast.ImportFrom) and n.level for n in src.tree.body)
    if relative and def_path.parent == src.path.parent:
        module = "." + def_path.stem
    else:
        module = ".".join(Path(def_rel).with_suffix("").parts)
    return f"from {module} import {factory}"


def plan_import(src, def_rel, factory, root, anchor_name=None, defs=None):
    """Make `factory` importable in `src` (unless it is already defined or imported there)."""
    if def_rel == src.rel or factory in top_level_names(src.tree):
        return
    imports = [n for n in src.tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    after = next((n for n in imports if anchor_name in {a.asname or a.name for a in n.names}), None) \
        or (imports[-1] if imports else None)
    if after is not None:
        offset = src.starts[after.end_lineno]
    else:                                                             # after a module docstring, if any
        doc = src.tree.body[0] if src.tree.body and isinstance(getattr(src.tree.body[0], "value", None), ast.Constant) \
            and isinstance(src.tree.body[0].value.value, str) else None
        offset = src.starts[doc.end_lineno] if doc else 0
    line = import_line(src, def_rel, factory, root, anchor_name, defs) + "\n"
    src.insert(offset, line if offset == 0 or src.text[offset - 1:offset] == "\n" else "\n" + line)


def default_classes(src, name):
    """The class count `name()` builds when called with no arguments, read from the defaults
    (def resnet18(): return ResNet(BasicBlock, [2, 2, 2, 2]) with ResNet(..., num_classes=100) -> 100)."""
    top = {n.name: n for n in src.tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}

    def default(fn, param="num_classes"):
        args = fn.args.posonlyargs + fn.args.args
        pairs = list(zip(args[len(args) - len(fn.args.defaults):], fn.args.defaults)) + \
            list(zip(fn.args.kwonlyargs, fn.args.kw_defaults))
        return next((d.value for a, d in pairs if a.arg == param and isinstance(d, ast.Constant)
                     and isinstance(d.value, int)), None)

    node = top.get(name)
    if isinstance(node, ast.ClassDef):
        init = next((n for n in node.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"), None)
        return default(init) if init else None
    if not isinstance(node, ast.FunctionDef):
        return None
    if (d := default(node)) is not None:
        return d
    for ret in (n for n in ast.walk(node) if isinstance(n, ast.Return) and isinstance(n.value, ast.Call)):
        kw = next((k.value for k in ret.value.keywords if k.arg == "num_classes"), None)
        if isinstance(kw, ast.Constant) and isinstance(kw.value, int):
            return kw.value
        callee = top.get(words(ret.value.func)[-1]) if words(ret.value.func) else None
        if callee is not None and callee is not node:
            return default_classes(src, callee.name)
    return None


def eval_default(site):
    """For `eval(args.network)()`: the flag's default name ('resnet18') and the import that binds it
    (`from Nets.cifar10_models import ResNet18 as resnet18`), as (default, import node, alias)."""
    src, flag = site["src"], normalize(words(site["var"])[-1])
    default = next((kw.value.value for n in ast.walk(src.tree) if isinstance(n, ast.Call)
                    and words(n.func)[-1:] == ["add_argument"]
                    and any(normalize(f.lstrip("-")) == flag for a in n.args for f in strings(a))
                    for kw in n.keywords if kw.arg == "default" and isinstance(kw.value, ast.Constant)
                    and isinstance(kw.value.value, str)), None)
    imp = next(((n, a) for n in src.tree.body if isinstance(n, ast.ImportFrom) and n.module
                for a in n.names if (a.asname or a.name) == default), (None, None))
    return (default, *imp)


def plan_eval(site, key, factory, fn, def_rel, root, sources, wrapped, notes):
    """`net = eval(args.network)()` builds whatever name --network gives, from the names the script
    imports. Make `key` one of them, imported from the same module as the default model (the
    script's per-dataset model file), with that module's class count. Returns a smoke check or None."""
    src, node = site["src"], site["node"]
    where = f"{src.rel}:{node.lineno}"
    if key in top_level_names(src.tree):
        return {"where": where, "done": True}
    default, imp_node, alias = eval_default(site)
    if imp_node is None:
        notes.append(f"{where}: eval() picks the model by name, but the default model "
                     f"'{default}' is not imported from a module, so it was left alone.")
        return None
    base = src.path.parent if imp_node.level else root
    for _ in range(max(imp_node.level - 1, 0)):
        base = base.parent
    ref_path = base.joinpath(*imp_node.module.split(".")).with_suffix(".py")
    ref_rel = ref_path.relative_to(root).as_posix() if ref_path.is_file() else None
    ref_src = sources.get(ref_rel)
    if ref_src is None:
        notes.append(f"{where}: the default model '{default}' comes from {imp_node.module}, which is not a "
                     "parsable file of the repo, so it was left alone.")
        return None
    grey = any(isinstance(n, ast.Call) and words(n.func)[-1:] == ["Conv2d"] and (
        (n.args and isinstance(n.args[0], ast.Constant) and n.args[0].value == 1) or
        any(k.arg == "in_channels" and isinstance(k.value, ast.Constant) and k.value.value == 1 for k in n.keywords))
        for n in ast.walk(ref_src.tree))
    if grey:
        notes.append(f"{where}: left alone: the models in {ref_rel} take 1-channel (greyscale) input and "
                     f"{factory} is a 3-channel model.")
        return None
    args = call_args(src, node)
    module = ("." * imp_node.level) + imp_node.module
    own = next((n.name for n in ref_src.tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))
                and normalize(n.name) == normalize(key)), None)       # e.g. ResNet34 already defined there
    if own is None and ref_rel not in wrapped:                        # a factory in the module, like the others
        n = default_classes(ref_src, alias.name)
        takes = fn is not None and accepts(fn, ast.parse(f"f(num_classes={n})").body[0].value)
        if n and n != 10 and not takes:
            notes.append(f"{where}: left alone: the models in {ref_rel} have {n} classes, and {factory} has no "
                         "num_classes argument to build them.")
            return None
        hidden = f"_{factory}" if factory == key else factory
        imports = [i for i in ref_src.tree.body if isinstance(i, (ast.Import, ast.ImportFrom))]
        line = import_line(ref_src, def_rel, factory, root) + (f" as {hidden}" if hidden != factory else "") + "\n"
        ref_src.insert(ref_src.starts[imports[-1].end_lineno] if imports else 0, line)
        body = (f"def {key}(num_classes={n}):\n    return {hidden}(num_classes=num_classes)\n" if n and takes
                else f"def {key}(*args, **kwargs):\n    return {hidden}(*args, **kwargs)\n")
        anchor = next((d for d in ref_src.tree.body if isinstance(d, (ast.FunctionDef, ast.ClassDef))
                       and d.name == alias.name), None)
        at = ref_src.starts[anchor.end_lineno] if anchor else len(ref_src.text)
        ref_src.insert(at, ("" if ref_src.text[:at].endswith("\n") else "\n") + f"\n\n{body}" +
                       ("" if ref_src.text[at:at + 2] == "\n\n" else "\n"))
        wrapped[ref_rel] = key
    name = own or key
    line = f"from {module} import {name}" + (f" as {key}" if name != key else "") + "\n"
    src.insert(src.starts[imp_node.end_lineno], line)
    ref_module = ".".join(Path(ref_rel).with_suffix("").parts)
    return {"where": where, "module": ref_module, "factory": name, "call": f"{name}{args}",
            "ref": {"module": ref_module, "factory": alias.name, "call": f"{alias.name}{args}"}}


def find_definition(targets, defs, models_dir):
    """A top-level def/class in the repo named like one of the targets, preferring factories in models_dir."""
    hits = [(rel, node) for name, found in defs.items() if normalize(name) in targets for rel, node in found]
    hits.sort(key=lambda h: (not isinstance(h[1], ast.FunctionDef), str(Path(h[0]).parent) != models_dir))
    return hits[0] if hits else None


def signature(node):
    if isinstance(node, ast.ClassDef):
        init = next((n for n in node.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"), None)
        return f"class {node.name}: __init__({ast.unparse(init.args) if init else ''})"
    return f"def {node.name}({ast.unparse(node.args)})"


# ---------- smoke test ----------

SMOKE_SCRIPT = r"""
import importlib, json, re, sys, types
sys.path.insert(0, sys.argv[1])
cfg = json.loads(sys.argv[2])
try:
    import torch, torch.nn as nn
except ImportError:
    print(json.dumps({"status": "skipped", "detail": "PyTorch is not installed in this Python"})); sys.exit()
class ProbeBN(nn.BatchNorm2d):
    pass
if not torch.cuda.is_available():             # repo code that calls .cuda() (even at import) runs on CPU
    nn.Module.cuda = lambda self, *a, **k: self
    torch.Tensor.cuda = lambda self, *a, **k: self
s = cfg["size"]
x = torch.randn(2, 3, s, s)

def load(module):
    try:
        return importlib.import_module(module)
    except ImportError:                       # e.g. src/networks.py imported as `networks` by src/ scripts
        sys.path.insert(0, "/".join([sys.argv[1]] + module.split(".")[:-1]))
        return importlib.import_module(module.split(".")[-1])

def run(module, factory, call):
    # build the model the way the repo calls it (no pretrained downloads) and run one batch
    fn = getattr(load(module), factory)
    ns = dict(num_classes=10, n_classes=10, nclasses=10, num_class=10, classes=10, norm_layer=ProbeBN,
              args=types.SimpleNamespace(num_classes=10, n_classes=10), nn=nn, **{factory: fn})
    how = re.sub(r"\b(pretrained\s*=\s*)[^,)]+", r"\1False", call)
    try:
        net = eval(how, ns)
    except NameError:
        how = factory + "(num_classes=10)"
        net = fn(num_classes=10)
    net.eval()
    with torch.no_grad():
        return net, how, net(x)

def shape(out):
    if isinstance(out, torch.Tensor):
        return tuple(out.shape)
    if isinstance(out, (tuple, list)):
        return [shape(o) for o in out]
    return type(out).__name__

def flat(sh):
    return [t for o in sh for t in flat(o)] if isinstance(sh, list) else [sh]

def same_form(got, ref):
    # same output structure as an existing model of the same selector; the last output (the
    # prediction) must have the same size, other outputs (e.g. features) only the same rank.
    # A model that returns only a feature map (N, C, H, W) may differ in channels and size.
    a, b = flat(got), flat(ref)
    if not (isinstance(got, list) == isinstance(ref, list) and len(a) == len(b) and
            all(isinstance(p, tuple) and isinstance(q, tuple) and len(p) == len(q) for p, q in zip(a, b))):
        return False
    return a[-1] == b[-1] or (len(a[-1]) == 4 and a[-1][0] == b[-1][0])

def build_ref(r):
    try:
        _, ref_how, ref_out = run(**r)
        return ref_how, shape(ref_out), ""
    except ModuleNotFoundError:
        raise                                 # a missing package: reported as a skipped check
    except Exception as e:
        return None, None, f" (could not build the reference model {r['call']}: {type(e).__name__})"

net, how, out = run(cfg["module"], cfg["factory"], cfg["call"])
got = shape(out)
detail = f"built {how} ({sum(p.numel() for p in net.parameters()):,} parameters); forward pass on 2x3x{s}x{s} gave {got}"
ref = None
if cfg.get("ref"):
    ref_how, ref, note = build_ref(cfg["ref"])
    detail += note
if ref is not None:
    same = same_form(got, ref)
    if not same:
        print(json.dumps({"status": "failed", "detail": detail + f", but the repo's existing model {ref_how} gives "
              f"{ref}. The new model must return outputs of the same form."})); sys.exit()
    detail += f", same form as the existing {ref_how}"
else:                                         # no existing model to compare with: expect the class count asked for
    n = re.search(r"\bnum_classes\s*=\s*(\d+)", how)
    want_shape = (2, int(n.group(1)) if n else 10)
    if shape(out) != want_shape:
        print(json.dumps({"status": "failed", "detail": detail + f", expected {want_shape}"})); sys.exit()
bns = [(n, m) for n, m in net.named_modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
if "norm_layer" in how:
    bad = [n for n, m in bns if not isinstance(m, ProbeBN)]
    if bad:
        print(json.dumps({"status": "failed", "detail": detail + f"; {len(bad)} of {len(bns)} BatchNorm layers "
              f"ignore norm_layer (e.g. {bad[0]}), so defenses that swap in their own BatchNorm would miss them"}))
        sys.exit()
    detail += f"; all {len(bns)} BatchNorm layers are built through norm_layer"
for o in cfg.get("others", []):
    if isinstance(o, dict):                   # another model module (eval() selectors): compare with its default
        where, other = o["where"], o["call"]
        try:
            _, _, o_out = run(o["module"], o["factory"], other)
        except Exception as e:
            print(json.dumps({"status": "failed", "detail": detail + f"; but {other} from {o['module']} (used at "
                  f"{where}) fails: {type(e).__name__}: {e}"})); sys.exit()
        o_ref_how, o_ref, _ = build_ref(o["ref"])
        if o_ref is not None and not same_form(shape(o_out), o_ref):
            print(json.dumps({"status": "failed", "detail": detail + f"; but {other} from {o['module']} gives "
                  f"{shape(o_out)} where its existing {o_ref_how} gives {o_ref}"})); sys.exit()
        continue
    where, other = o
    try:
        run(cfg["module"], cfg["factory"], other)
    except Exception as e:
        print(json.dumps({"status": "failed", "detail": detail + f"; but the call added at {where}, {other}, "
              f"fails: {type(e).__name__}: {e}"})); sys.exit()
if cfg.get("others"):
    detail += f"; the calls added at {len(cfg['others'])} other place(s) also build"
if cfg.get("spec"):                           # is it really the requested architecture?
    sp, sns = cfg["spec"], {}
    exec(sp["source"], sns)
    def arch(m):
        cs = [x for x in m.modules() if isinstance(x, nn.Conv2d)]
        return len(cs), sorted({x.out_channels for x in cs}), sum(x.weight.numel() for x in cs)
    got_a, want = arch(net), arch(sns[sp["factory"]](num_classes=10))
    if got_a[0] != want[0] or got_a[1] != want[1] or abs(got_a[2] - want[2]) > 0.05 * want[2]:
        print(json.dumps({"status": "failed", "kind": "architecture", "detail": detail + f"; but it is not a standard "
              f"{sp['title']}: it has {got_a[0]} conv layers with widths {got_a[1]} and {got_a[2]:,} conv weights, "
              f"the standard one has {want[0]} conv layers with widths {want[1]} and {want[2]:,}"})); sys.exit()
    detail += f"; matches the standard {sp['title']} ({want[0]} conv layers, widths {want[1]})"
print(json.dumps({"status": "passed", "detail": detail}))
"""


def smoke_test(root, changes, def_rel, factory, call, size, ref=None, others=(), spec=None):
    """Build the model from a scratch copy of the repo's Python files with the changes applied.
    The real repo is not touched. Returns (status, detail)."""
    with tempfile.TemporaryDirectory(prefix="add_model_") as tmp:
        copy = Path(tmp) / "repo"

        def ignore(folder, names):
            return [n for n in names if n.startswith(".") or n in SKIP_DIRS or (Path(folder) / n).is_symlink()
                    or ((Path(folder) / n).is_file() and not n.endswith(".py"))]

        shutil.copytree(root, copy, ignore=ignore)
        for rel, text in changes.items():
            (copy / rel).write_text(text, encoding="utf-8")
        module = ".".join(Path(def_rel).with_suffix("").parts) if def_rel.endswith(".py") else def_rel
        cfg = {"module": module, "factory": factory,
               "call": call or f"{factory}(num_classes=10)", "size": size, "ref": ref, "others": list(others),
               "spec": spec}
        try:
            result = subprocess.run([sys.executable, "-c", SMOKE_SCRIPT, str(copy), json.dumps(cfg)],
                                    capture_output=True, text=True, timeout=SMOKE_TIMEOUT, cwd=copy,
                                    env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
        except subprocess.TimeoutExpired:
            return "failed", f"timed out after {SMOKE_TIMEOUT} seconds"
    lines = result.stdout.strip().splitlines()
    if result.returncode == 0 and lines:
        try:
            report = json.loads(lines[-1])
            return report["status"], report["detail"]
        except (ValueError, KeyError):
            pass
    err = result.stderr.strip() or result.stdout.strip()
    missing = re.findall(r"ModuleNotFoundError: No module named '([\w.]+)'", err)
    if missing:
        top = missing[-1].split(".")[0]
        if not (root / top).is_dir() and not any(root.rglob(f"{top}.py")):   # not one of the repo's own modules
            return "skipped", (f"the check needs the Python package '{top}', which is not installed where the "
                               "agent runs; install the repo's requirements to enable it")
    if "Traceback" in err:                                            # drop warnings printed before it
        err = err[err.index("Traceback"):]
    return "failed", err[-1500:]


# ---------- repos add_model cannot extend ----------

FRAMEWORKS = [("PyTorch", r"^\s*(import|from)\s+torch\b"), ("TensorFlow", r"^\s*(import|from)\s+tensorflow\b"),
              ("Keras", r"^\s*(import|from)\s+keras\b"), ("scikit-learn", r"^\s*(import|from)\s+sklearn\b")]
BUILD_NAMES = re.compile(r"(?i)^((\w+_)?(model|net|network|clf|classifier|estimator)(_\w+)?|"
                         r"(lr|rf|svm|svc|nb|dt|gb)\d*)$")       # model, keras_model, net_g, clf, rf, ...
ESTIMATOR = re.compile(r"(Classifier|Regressor|Regression|SVC|SVR|NB|Model|Net|Sequential)$")


def no_selector(name, root, sources, defs, model_name):
    """No model selector to extend: say which framework the repo uses and where it builds its
    models, so the change can be made there (with preview_patch) instead."""
    used, cells = {}, []                                              # framework -> first file; notebook code
    for folder, subfolders, files in os.walk(root):
        subfolders[:] = sorted(d for d in subfolders if d not in SKIP_DIRS and not d.startswith("."))
        for f in sorted(files):
            path = Path(folder) / f
            if not f.endswith((".py", ".ipynb")) or path.is_symlink() or path.stat().st_size > 5_000_000:
                continue
            rel = path.relative_to(root).as_posix()
            text = path.read_text(encoding="utf-8", errors="ignore")
            if f.endswith(".ipynb"):
                try:
                    nb = json.loads(text)
                except ValueError:
                    continue
                code = [(i, "".join(c.get("source", []))) for i, c in enumerate(nb.get("cells", []))
                        if c.get("cell_type") == "code"]
                cells += [(rel, i, src) for i, src in code]
                text = "\n".join(src for _, src in code)
            for fw, pattern in FRAMEWORKS:
                if re.search(pattern, text, re.M):
                    used.setdefault(fw, rel)

    builds = []                                                       # where models are constructed
    for src in sources.values():
        for node in ast.walk(src.tree):
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call) and words(node.value.func):
                callee = words(node.value.func)[-1]
                if any(BUILD_NAMES.match((words(t) or [""])[-1]) for t in node.targets) and \
                        (any(isinstance(n, ast.ClassDef) for _, n in defs.get(callee, [])) or ESTIMATOR.search(callee)):
                    builds.append(f"{src.rel}:{node.lineno} `{src.seg(node).splitlines()[0][:90]}`")
    for rel, i, code in cells:                                        # e.g. lr=LogisticRegression() in a notebook
        for line in code.splitlines():
            m = re.match(r"\s*(\w+)\s*=\s*([A-Z]\w*)\(", line)
            if m and BUILD_NAMES.match(m.group(1)) and ESTIMATOR.search(m.group(2)):
                builds.append(f"{rel} (cell {i}) `{line.strip()[:90]}`")
    builds = list(dict.fromkeys(builds))

    fws = ", ".join(f"{fw} (e.g. {rel})" for fw, rel in used.items()) or "no ML framework imports found"
    lines = [f"Error: add_model found no model-selection code to extend in '{name}' (no if-chain on a model/arch "
             "variable, model registry, eval(args.model) or getattr(models, args.arch)).",
             f"Frameworks used: {fws}."]
    if "PyTorch" not in used:
        lines.append("add_model only edits PyTorch model selectors, so it cannot make this change itself.")
    if builds:
        lines.append("Models are built at:")
        lines += [f"  - {b}" for b in builds[:8]]
        lines.append(f"To add '{model_name}', read that code and propose the change with preview_patch, following "
                     "the repo's existing pattern (e.g. a config value, or a new function/branch next to the existing "
                     "ones) and keeping the existing models working. Say that add_model could not do it.")
    else:
        lines.append(f"No place where the repo builds a model was found, so '{model_name}' may not apply to this "
                     "repo (e.g. a library that takes the user's own model). Explain this instead of inventing a "
                     "model registry.")
    return "\n".join(lines)


# ---------- the change ----------

def propose(name, root, model_name, code, input_size, session_id):
    target = normalize(model_name)
    if not target:
        return "Error: model_name must contain letters or digits."

    sources, defs = load_sources(root)
    sites = [s for src in sources.values() for s in find_sites(src)]
    dispatch = [s for s in sites if s["kind"] in ("if-chain", "registry", "getattr", "eval")]
    selector_vars = {normalize(words(var)[-1]) for s in sites if s["kind"] == "if-chain"
                     for b in s["branches"] for var, _ in compared(b.test)}
    flags = {}                                                        # --model -> where it is defined
    for s in sites:
        if s["kind"] == "flag" and (not selector_vars or normalize(s["flag"]) in selector_vars):
            flags.setdefault(s["flag"], []).append(f"{s['src'].rel}:{s['node'].lineno}")
    if not dispatch:
        return no_selector(name, root, sources, defs, model_name)

    for s in sites:                                                   # already selectable by name?
        if s["kind"] in ("if-chain", "registry") and target in map(normalize, s["keys"]):
            return (f"'{model_name}' is already supported: {s['src'].rel}:{s['node'].lineno} ({s['kind']}). "
                    "No changes proposed.")

    # where the repo keeps its models: next to the existing factories the dispatch calls
    known_calls = []                                                  # (site, example constructor call)
    for s in dispatch:
        if s["kind"] == "if-chain":
            picked, _, _ = template_branch(s)
            if picked:
                known_calls.append((s, picked[3]))
        elif s.get("call") is not None:                               # FEATURES[arch](pretrained=...)
            known_calls.append((s, s["call"]))
        elif s["kind"] == "eval":
            known_calls.append((s, s["node"]))
    # every model the selectors build that is defined in the repo itself (not torchvision etc.)
    branch_calls = [(s, c) for s in dispatch for b in s.get("branches", [])
                    for c in [next((c for c in map(constructor, b.body) if c is not None), None)] if c is not None]
    local_calls = [(s, c) for s, c in branch_calls          # bare names only: models.resnet18 is torchvision's
                   if isinstance(c.func, ast.Name) and defs.get(c.func.id)]
    callees = [words(c.func)[-1] for _, c in local_calls]
    callees += [words(v)[-1] for s in dispatch if s["kind"] == "registry" for v in s["node"].values if words(v)]
    eval_refs = {}                                                    # eval site -> its default model's name
    for s in dispatch:
        if s["kind"] == "eval" and (alias := eval_default(s)[2]) is not None:
            eval_refs[id(s)] = alias.name
            callees.append(alias.name)
    callee_defs = [defs[c][0] for c in callees if defs.get(c)]
    packages = [package_dir(s["src"], s["module"], root) for s in dispatch if s["kind"] == "getattr"]
    if callee_defs:                                                   # the folder most of them live in
        folders = [str(Path(rel).parent) for rel, _ in callee_defs]
        models_dir = max(dict.fromkeys(folders), key=folders.count)
    elif any(packages):
        models_dir = next(p for p in packages if p).relative_to(root).as_posix()
    else:
        models_dir = str(Path(dispatch[0]["src"].rel).parent)

    shown, styles = set(), []                                         # how the repo calls its models
    for s, c in local_calls or known_calls:
        if s["src"].seg(c) not in shown:                              # each distinct way of calling once
            shown.add(s["src"].seg(c))
            styles.append(f"{s['src'].seg(c)} ({s['src'].rel}:{c.lineno})")
    for s in dispatch:                                                # registries and eval() call by name
        model_ref = next((words(v)[-1] for v in s["node"].values if words(v)), None) if s["kind"] == "registry" \
            else eval_refs.get(id(s))
        call = s.get("call") if s["kind"] == "registry" else s["node"] if s["kind"] == "eval" else None
        if model_ref and call is not None:
            text = f"{model_ref}{call_args(s['src'], call)}"
            if text not in shown:
                shown.add(text)
                styles.append(f"{text} ({s['src'].rel}:{call.lineno}, via {s['src'].seg(call.func)})")

    def interface_lines(example):
        """What code passed as `code` must match: the repo's interface, never its architecture."""
        out = []
        if styles:
            out.append("  - be callable the same way the repo calls its models: " + styles[0])
            if len(styles) > 1:
                out.append("    other models are called like: " + "; ".join(styles[1:4]) +
                           " (a selector whose calls your model does not accept is left alone)")
            if any(s["kind"] == "eval" for s in dispatch):
                out.append("  - take num_classes as an argument (default 10): each dataset's model file wraps it "
                           "with its own class count (e.g. 10 for CIFAR-10, 100 for CIFAR-100)")
            if any("norm_layer" in st for st in styles):
                out.append("  - build EVERY BatchNorm layer as norm_layer(num_features): the repo swaps in its own "
                           "BatchNorm subclass through this argument")
        if example:
            out.append(f"  - copy the INTERFACE of {example[0]}:{example[1].lineno} ({signature(example[1])}): its "
                       "arguments, how it builds BatchNorm and what it returns. Do NOT copy its architecture "
                       f"(channel widths, depth, blocks): use the standard architecture of '{model_name}'")
        return out

    # names the model may have: as given, or with the repo's usual ending (resnet18 -> resnet18_encoder)
    targets = {target} | {target + suffix for suffix in name_suffixes(dispatch)}

    # 1) the model's code: user-supplied, already in the repo, or a built-in template
    new_files, notes, origin, spec, standard = {}, [], "", None, None
    if code.strip():
        try:
            tree = ast.parse(code)
        except SyntaxError as e:
            return f"Error: the supplied code does not parse: line {e.lineno}: {e.msg}"
        # several candidates (e.g. a _ResNet20 backbone and a resnet20_encoder wrapper): prefer the one
        # the repo's selectors can call, then a factory function
        found = sorted((n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))
                        and normalize(n.name) in targets),
                       key=lambda n: (not any(accepts(n, c) for _, c in known_calls), not isinstance(n, ast.FunctionDef)))
        if not found:
            return f"Error: the supplied code must define a top-level function or class named like '{model_name}'."
        factory, fn = found[0].name, found[0]
        def_rel = (Path(models_dir) / f"{factory.lower()}.py").as_posix()
        new_files[def_rel] = code if code.endswith("\n") else code + "\n"
        origin = f"new file {def_rel} (code supplied by the agent)"
        if (std := find_template(model_name)) is not None:            # check it really is that architecture
            spec = {"source": std[2], "factory": std[0], "title": template_title(model_name)}
    elif (hit := find_definition(targets, defs, models_dir)) is not None:
        def_rel, node = hit
        factory, fn = node.name, node
        origin = f"already defined at {def_rel}:{node.lineno} ({signature(node)}), only registration was missing"
    elif (template := find_template(model_name)) is not None:
        factory, stem, body, note = template
        fn = next(n for n in ast.parse(body).body if isinstance(n, ast.FunctionDef) and n.name == factory)
        def_rel = (Path(models_dir) / f"{stem}.py").as_posix()
        if (root / def_rel).exists():
            def_rel = (Path(models_dir) / f"landseer_{stem}.py").as_posix()
        new_files[def_rel] = body
        origin = f"new file {def_rel} (built-in template)"
        standard = (template_title(model_name), body)
        notes += [note] if note else []
    else:
        example = callee_defs[0] if callee_defs else None
        lines = [f"Error: '{model_name}' is not defined anywhere in '{name}' and there is no built-in template "
                 f"for it (templates: {', '.join(template_names())}).",
                 "Write the model yourself and call add_model again with the full module source as `code`. It must:",
                 f"  - define a top-level function or class named like '{model_name}'",
                 "  - import everything it uses (e.g. torch, torch.nn as nn)"]
        lines += interface_lines(example)
        lines.append(f"It will be saved in {models_dir or '.'}/ and registered automatically.")
        return "\n".join(lines)

    # 2) register it: same key style as the existing names
    existing = [k for s in sites for k in s["keys"]]
    plain = factory if normalize(factory) == target else re.sub(r"[^\w]", "_", model_name.strip())
    key = plain.lower() if all(k == k.lower() for k in existing) else plain
    registered, calls, ref = [], [], None
    checks, wrapped = [], {}                                          # eval(): per-module smoke checks
    for s in dispatch:
        src = s["src"]
        if s["kind"] == "if-chain":
            picked = template_branch(s, fn)[0]
            anchor = words(picked[3].func)[0] if picked else None
            call, local_import = plan_if_chain(s, key, factory, notes,
                                               import_line(src, def_rel, factory, root, anchor, defs), fn)
            if call:
                calls.append((f"{src.rel}:{s['node'].lineno}", call))
                example = picked[3]
                if not local_import:
                    plan_import(src, def_rel, factory, root, anchor, defs)
                registered.append(f"{src.rel}:{s['node'].lineno} (if-chain)")
                ref_def = defs.get(words(example.func)[-1])
                if ref is None and ref_def:                           # an existing model to compare against
                    ref = {"module": ".".join(Path(ref_def[0][0]).with_suffix("").parts),
                           "factory": words(example.func)[-1], "call": src.seg(example)}
        elif s["kind"] == "registry":
            call = s.get("call")
            first = next((words(v)[-1] for v in s["node"].values if words(v)), None)
            if call is not None and fn is not None and not accepts(fn, call):
                notes.append(f"{src.rel}:{s['node'].lineno}: left alone: every model here is built like "
                             f"`{first}{call_args(src, call)}`, and {factory} does not accept those arguments.")
                continue
            before = len(src.edits)
            plan_registry(s, key, factory, notes)
            if len(src.edits) > before:
                plan_import(src, def_rel, factory, root)
                registered.append(f"{src.rel}:{s['node'].lineno} (registry)")
                if call is not None:
                    calls.append((f"{src.rel}:{call.lineno}", f"{factory}{call_args(src, call)}"))
                    if ref is None and defs.get(first):
                        ref = {"module": ".".join(Path(defs[first][0][0]).with_suffix("").parts),
                               "factory": first, "call": f"{first}{call_args(src, call)}"}
        elif s["kind"] == "eval":
            check = plan_eval(s, key, factory, fn, def_rel, root, sources, wrapped, notes)
            if check and check.get("done"):
                registered.append(f"{check['where']} (already importable for eval)")
            elif check:
                checks.append(check)
                registered.append(f"{check['where']} (eval(): imported from {check['module']})")
        elif s["kind"] == "getattr":                                  # export it from the package
            folder = package_dir(src, s["module"], root)
            init_rel = (folder / "__init__.py").relative_to(root).as_posix() if folder else None
            if init_rel in sources:
                plan_import(sources[init_rel], def_rel, factory, root)
                registered.append(f"{init_rel} (exported for getattr at {src.rel}:{s['node'].lineno})")
            else:
                notes.append(f"{src.rel}:{s['node'].lineno}: getattr on '{s['module']}' but it is not a local "
                             "package, so it was left alone.")
    def adapt_standard(reason):
        title, body = standard
        return "\n".join([f"Error: add_model has the standard definition of '{model_name}' ({title}), but it cannot "
                          f"be used as-is in this repo: {reason}",
                          "Write a version that keeps EXACTLY this architecture but matches how the repo builds its "
                          "models (e.g. wrap it), and call add_model again with the full module as `code`. It must:",
                          *interface_lines(callee_defs[0] if callee_defs else None),
                          "The standard definition:", body])

    if not registered and standard:
        return adapt_standard("; ".join(n for n in notes if "left alone" in n) or "no model selector accepts it")
    if not registered:
        return ("Error: found model-selection code but could not extend it automatically.\n" + "\n".join(notes) +
                "\nTo support it anyway, write a version of the model that accepts the arguments shown above and "
                "call add_model again with it as `code`.")
    for s in sites:
        if s["kind"] in ("argparse choices", "name list"):
            plan_registry(s, key, factory, notes)
            registered.append(f"{s['src'].rel}:{s['node'].lineno} ({s['kind']})")

    changes = dict(new_files)
    for src in sources.values():
        if src.edits:
            changes[src.rel] = src.updated()
    clash = [r.file_path for r in patch_store.list_pending_patches()      # only pending edits of the same files
             if r.repo_name == name and r.file_path in changes]
    if clash:
        return (f"Error: {', '.join(sorted(set(clash)))} in '{name}' already has changes waiting for review. "
                "Ask the user to approve or reject them first, then call add_model again.")
    for rel, text in changes.items():
        try:
            ast.parse(text)
        except SyntaxError as e:
            return f"Error: the proposed {rel} would not parse (line {e.lineno}: {e.msg}); nothing was proposed."

    # 3) build the model once from a scratch copy, before asking anyone to approve it
    print(f"[DEBUG][add_model] Smoke-testing {factory} on a scratch copy", flush=True)
    others, seen = [], {calls[0][1]} if calls else set()
    for where, call in calls[1:]:                                      # each differently-written call once
        if call not in seen:
            seen.add(call)
            others.append((where, call))
    seen_modules = set()
    for c in checks:                                                   # eval(): one check per model module
        if c["module"] not in seen_modules:
            seen_modules.add(c["module"])
            others.append(c)
    if calls:
        status, detail = smoke_test(root, changes, def_rel, factory, calls[0][1], input_size, ref, others, spec)
    elif others and isinstance(others[0], dict):                       # only eval() selectors
        first = others.pop(0)
        status, detail = smoke_test(root, changes, first["module"], first["factory"], first["call"], input_size,
                                    first["ref"], others, spec)
    else:
        status, detail = smoke_test(root, changes, def_rel, factory, None, input_size, ref, others, spec)
    if status == "failed" and standard:
        return adapt_standard(f"its smoke test failed: {detail}")
    if status == "failed" and spec and "is not a standard" in detail:
        return (f"Error: the model was not proposed because it is not the requested architecture: {detail}\n"
                "Keep the repo's interface but fix the architecture, and call add_model again with it as `code`. "
                "The standard definition to base it on:\n" + spec["source"])
    if status == "failed":
        return (f"Error: the model was not proposed because the smoke test failed: {detail}\n"
                "Fix the model code (pass it as `code`) and call add_model again.")

    # 4) hand every changed file to the patch workflow; the person approves in the CLI
    proposed = []
    try:
        for rel, text in changes.items():                             # new files first
            prepared = patch_preview.prepare_patch(name, rel, text, "", operation="create") if rel in new_files else \
                patch_preview.prepare_patch(name, rel, text, patch_utils.compute_file_hash(
                    (root / rel).read_bytes()))
            proposed.append(patch_preview._save_prepared(prepared, session_id, None))
    except (ValueError, TypeError, KeyError, OSError) as exc:
        for record in proposed:
            patch_store.reject_patch(record.patch_id)
        return f"Error: could not prepare the patches: {type(exc).__name__}: {exc}"

    out = [f"PROPOSED (not applied yet): add model '{key}' to repo '{name}'. The user will see the diffs "
           "and must approve each saved patch through the CLI before it is applied.",
           f"Model code: {origin}",
           "Registered in:", *[f"  - {r}" for r in registered],
           f"Smoke test: {status} ({detail})"]
    skipped = {n.split(":")[0] for n in notes if "left alone" in n}  # files whose selector was not extended
    for flag, where in sorted(flags.items()):
        where = [w for w in where if w.split(":")[0] not in skipped]
        if where:
            out.append(f"Once applied, select it with {flag} {key} ({', '.join(sorted(where))})")
    if notes:
        out += ["Notes:", *[f"  - {n}" for n in notes]]
    out += ["Pending patches:", *[f"  - {r.patch_id} {r.file_path}" + (" (new file)" if (r.operation == "create") else "")
                                  for r in proposed]]
    out += ["", "Diff of edited files:", *[r.diff for r in proposed if not (r.operation == "create")]]
    return "\n".join(out)


# ---------- the tool ----------

@tool
def add_model(repo_name: str, model_name: str, code: str = "", input_size: int = 32, session_id: str = "") -> str:
    """Proposes the code changes that make a cloned repository support a new model.
    Call this FIRST for any request to add or support a model: it searches the repository
    itself, so do not read or search files beforehand.

    Input: repo_name, a folder inside the local 'repos' folder; model_name, e.g. 'resnet34',
    'vgg16' or 'preactresnet18'; optionally code, the full source of a Python module defining
    the model (only needed when the tool says the model has no definition or template); and
    input_size, the image height/width used for the smoke test (32 for CIFAR, 64 for Tiny-ImageNet).
    It finds where the repo selects models by name (if-chains, registries, argparse choices),
    reuses a definition already in the repo or a built-in template (VGG11-19, PreAct ResNet18/34,
    MobileNetV2), wires it in the same way as the existing models, and builds the model once on a
    scratch copy to check it. Nothing is written: the changes become pending patches that the user
    approves through the CLI. session_id identifies the current conversation and is injected by the agent runtime. Returns the plan and diffs, or an error explaining what
    is missing.
    """
    if not isinstance(session_id, str) or not session_id.strip():
        return "Error: session_id must identify the current conversation."
    name = repo_name.strip().rstrip("/")
    print(f"[DEBUG][add_model] add_model started: {name} {model_name}", flush=True)
    if not name or Path(name).name != name or name in (".", ".."):   # a folder name, not a path
        return "Error: repo_name must be a folder name inside 'repos', not a path."
    root = REPOS_DIR / name
    if root.is_symlink() or not root.is_dir():
        available = sorted(p.name for p in REPOS_DIR.iterdir() if p.is_dir()) if REPOS_DIR.is_dir() else []
        return f"Error: repo '{name}' not found in repos/. Available repos: {', '.join(available) or 'none'}."
    try:
        report = propose(name, root.resolve(), model_name.strip(), code, input_size, session_id)
    except Exception as e:
        print(f"[ERROR][add_model] add_model failed: {type(e).__name__}: {e}", flush=True)
        raise
    print("[DEBUG][add_model] add_model finished.", flush=True)
    return report[:8000]


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4):
        sys.exit("usage: python -m tools.add_model <repo_name> <model_name> [model_code.py]")
    from .patch_review import review_pending_patches
    source = Path(sys.argv[3]).read_text() if len(sys.argv) == 4 else ""
    from uuid import uuid4
    session_id = uuid4().hex
    print(add_model.invoke({"repo_name": sys.argv[1], "model_name": sys.argv[2], "code": source, "session_id": session_id}))
    review_pending_patches(session_id=session_id)
