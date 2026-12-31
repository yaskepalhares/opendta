"""Mata execution: statements, expressions, user functions and the
link to the session (`mata ... end` blocks, `mata: statement`).

Argument passing: as in Mata, by reference. When the argument is
a variable, whatever the function does to the parameter goes back to the caller's
variable.
"""

from __future__ import annotations

from collections import ChainMap
from typing import TYPE_CHECKING

import numpy as np

from ..core.errors import StataError
from . import ops
from .display import render
from .lexer import MataSyntaxError, tokenize
from .parser import (AddrOf, Assign, Binary, Block, Break, Call, ClassDef, Continue, Decl, Deref, DoWhile,
                     Empty, ExprStmt, For, FuncDef, If, IncDec, Member, MethodCall, Name, Num, Parser, PointerCall, RangeSub,
                     Return, Str, StructDef, Subscript, Ternary, Transpose, Unary, While)
from .values import MV, MataError, MataExit, Pointer, StructVal, SYS, empty, real, string, truth

if TYPE_CHECKING:
    from ..session import Session


class ClassVal(StructVal):
    """Instance of a Mata class: sname is the (dynamic) class name."""


class _Break(Exception):
    pass


class _Continue(Exception):
    pass


class _Return(Exception):
    def __init__(self, value):
        self.value = value


class MataLeave(Exception):
    """exit() without a code: leaves the mata block silently."""


class Frame:
    def __init__(self, name: str = "<istmt>", parent: "Frame | None" = None):
        self.name = name
        self.vars: dict[str, MV] = {}
        self.fleeting: set[str] = set()
        self.types: dict[str, tuple[str, str]] = {}
        self.parent = parent           # only for external (global) variables
        self.this = None               # ClassVal inside a method
        self.cls = ""                  # class where the running method is defined (for super)

    def get(self, name: str) -> MV:
        if name in self.vars:
            return self.vars[name]
        raise MataError(3499, f"{name} not found")

    def has(self, name: str) -> bool:
        return name in self.vars


class Ref:
    """Argument passed by reference to a library function."""

    def __init__(self, frame: Frame, name: str):
        self.frame = frame
        self.name = name

    def set(self, value: MV) -> None:
        self.frame.vars[self.name] = value

    def get(self) -> MV | None:
        return self.frame.vars.get(self.name)


class FieldRef:
    """Writable Mata member or dereferenced pointer passed to a library routine."""

    def __init__(self, engine, frame, member):
        self.engine, self.frame, self.member = engine, frame, member

    def get(self):
        return self.engine._value(self.member, self.frame)

    def set(self, value):
        self.engine.assign(self.member, value, self.frame)


_DEFAULT_ORG_TYPES = {"real": "real", "complex": "complex", "string": "string", "pointer": "pointer",
                      "numeric": "real", "transmorphic": "real"}


def _names_used(node, out: set | None = None) -> set:
    """Names mentioned anywhere in a piece of the AST (declarations do not count)."""
    import dataclasses
    if out is None:
        out = set()
    if isinstance(node, Name):
        out.add(node.name)
    elif isinstance(node, Call):
        out.add(node.func)
        _names_used(node.args, out)
    elif isinstance(node, Decl):
        pass
    elif isinstance(node, (list, tuple)):
        for x in node:
            _names_used(x, out)
    elif dataclasses.is_dataclass(node):
        for fld in dataclasses.fields(node):
            _names_used(getattr(node, fld.name), out)
    return out


class MataEngine:
    def __init__(self, session: "Session"):
        self.s = session
        self.files = {}
        self.globals = Frame()
        self.funcs: dict[str, FuncDef] = {}
        self.libraries: dict[str, dict] = {}
        self.structs: dict[str, StructDef] = {}
        self._classes: dict[str, ClassDef] = {}
        self._methods: dict[tuple[str, str], FuncDef] = {}
        self._statics: dict[str, dict[str, MV]] = {}
        self.depth = 0
        self.argc: list[int] = []      # number of arguments of each call (args())
        from . import library  # noqa: F401  (registers the functions)

    # ------------------------------------------------------------------
    # Entry from Stata
    # ------------------------------------------------------------------
    def run_statement(self, text: str) -> None:
        """`mata: statement` or `mata statement` on a single line."""
        try:
            stmts = Parser(text).parse_program()
        except MataSyntaxError as e:
            raise StataError(3000, str(e))
        for st in stmts:
            self._top(st)

    def run_block(self, chunks: list[tuple[str, tuple[str, ...]]], *, echo: bool, stop_on_error: bool) -> None:
        """mata ... end block. `chunks`: (text without comments, lines for the
        echo). Each statement is echoed with ': ' (continuations with '> ')."""
        out = self.s.output
        k = 0
        n = len(chunks)
        while k < n:
            text, raw = chunks[k]
            if not text.strip():
                k += 1
                continue
            if text.strip().split()[0] == "mata" and len(text.split()) > 1:
                if echo:
                    self._echo(raw, first=True)
                self._guard(lambda t=text: self.subcommand(t.split(None, 1)[1]), stop_on_error, echo)
                k += 1
                continue
            dup = self._redefinition(text)
            if dup:
                # Stata reports it right after the header; the body becomes loose statements
                # (observed in Stata 14)
                if echo:
                    self._echo(raw, first=True)
                self._guard(lambda d=dup: (_ for _ in ()).throw(StataError(3000, f"{d}() already exists")),
                            stop_on_error, echo, self._remaining(chunks, k))
                k += 1
                continue
            source, echo_lines = [text], list(raw)
            j, depth = k, 0
            buffer_body = True
            while True:
                # Buffer braced bodies before parsing. Incomplete lines inside
                # a function may not be valid expressions on their own.
                try:
                    for tok in tokenize(source[-1]):
                        if tok.kind == "op":
                            depth += (tok.value == "{") - (tok.value == "}")
                except MataSyntaxError:
                    depth = 0  # let the parser report the original error
                if buffer_body and depth > 0 and j + 1 < n:
                    j += 1
                    source.append(chunks[j][0])
                    echo_lines.extend(chunks[j][1])
                    continue
                try:
                    stmts = Parser("\n".join(source)).parse_program()
                    break
                except MataSyntaxError as e:
                    if buffer_body and not e.incomplete and len(source) > 1:
                        # Replay malformed input incrementally to report the
                        # error on the same line and resume at the next prompt.
                        source, echo_lines = [text], list(raw)
                        j, depth, buffer_body = k, 0, False
                        continue
                    if e.incomplete and j + 1 < n:
                        j += 1
                        source.append(chunks[j][0])
                        echo_lines.extend(chunks[j][1])
                        continue
                    stmts = e
                    break
            if echo:
                for idx, ln in enumerate(echo_lines):
                    out.write((": " if idx == 0 else "> ") + ln + "\n", "command")
            if isinstance(stmts, MataSyntaxError):
                self._guard(lambda e=stmts: (_ for _ in ()).throw(StataError(3000, str(e))),
                            stop_on_error, echo, self._remaining(chunks, j))
            else:
                def run(sts=stmts):
                    for st in sts:
                        self._top(st)
                self._guard(run, stop_on_error, echo, self._remaining(chunks, j))
            k = j + 1

    @staticmethod
    def _remaining(chunks, j: int) -> int:
        return sum(1 for text, _ in chunks[j + 1:] if text.strip())

    _HEADER = None

    @property
    def classes(self):
        ns = self.s.interp.namespace
        return self._classes if ns is None else ChainMap(ns.classes, self._classes)

    @property
    def methods(self):
        ns = self.s.interp.namespace
        return self._methods if ns is None else ChainMap(ns.methods, self._methods)

    @property
    def statics(self):
        ns = self.s.interp.namespace
        return self._statics if ns is None else ChainMap(ns.statics, self._statics)

    def _definitions(self):
        ns = self.s.interp.namespace
        return ns.functions if ns is not None else self.funcs

    def _function(self, name):
        return self._definitions().get(name) or self.funcs.get(name)

    def _redefinition(self, text: str) -> str | None:
        """Name of the function (or struct) that the line redefines, if it already exists."""
        import re
        if MataEngine._HEADER is None:
            types = r"(?:real|string|complex|pointer|transmorphic|numeric|void|struct\s+\w+|class\s+\w+)"
            orgs = r"(?:scalar|vector|rowvector|colvector|matrix)"
            MataEngine._HEADER = re.compile(
                rf"^\s*(?:function\s+(\w+)\s*\(|{types}\s+(?:{orgs}\s+)?(\w+)\s*\(|"
                rf"{orgs}\s+(\w+)\s*\(|struct\s+(\w+)\s*\{{?\s*$)")
        m = MataEngine._HEADER.match(text)
        if not m:
            return None
        name = next(g for g in m.groups() if g)
        return name if (name in self._definitions() or name in self.structs) else None

    def _echo(self, raw, first: bool) -> None:
        for idx, ln in enumerate(raw):
            self.s.output.write((": " if idx == 0 and first else "> ") + ln + "\n", "command")

    def _guard(self, action, stop_on_error: bool, echo: bool, remaining: int = 0) -> None:
        out = self.s.output
        try:
            action()
        except StataError as e:
            if stop_on_error:
                # mata: stops at the error and counts the lines that did not run (Stata 14)
                if remaining:
                    e.message = (e.message + "\n" if e.message else "") + \
                        f"({remaining} line{'s' if remaining != 1 else ''} skipped)"
                raise
            self.s.report_error(e)
            self.s.set_rc(e.rc)
        if echo:
            out.ensure_line_start()
            out.write("\n", "text")

    # ------------------------------------------------------------------
    # Top-level statements
    # ------------------------------------------------------------------
    def _top(self, st) -> None:
        try:
            if isinstance(st, ClassDef):
                if st.parent and st.parent not in self.classes:
                    raise MataError(3000, f"class {st.parent} not found")   # VERIFY
                self.classes[st.name] = st
                self.statics[st.name] = {nm: self._initial(el, org) for el, org, nm, static in st.fields
                                         if static}
                return
            if isinstance(st, FuncDef) and "::" in st.name:
                cname, mname = st.name.split("::", 1)
                if cname not in self.classes:
                    raise MataError(3000, f"class {cname} not found")   # VERIFY
                if mname not in self.classes[cname].methods and mname not in ("new", "destroy"):
                    raise MataError(3000, f"{mname}() not declared in class {cname}")   # VERIFY
                self.methods[(cname, mname)] = st
                return
            if isinstance(st, FuncDef):
                if st.name in self._definitions():
                    raise MataError(3000, f"{st.name}() already exists")   # VERIFY
                self._definitions()[st.name] = st
                # the compiler warns about arguments the body does not use (observed in Stata 14,
                # compat 0406)
                used = _names_used(st.body)
                for prm in st.params:
                    if prm.name not in used:
                        self.s.output.write(f"note: argument {prm.name} unused\n", "text")
                return
            if isinstance(st, StructDef):
                self.structs[st.name] = st
                return
            if isinstance(st, ExprStmt) and not isinstance(st.expr, (Assign, IncDec)):
                v = self.eval(st.expr, self.globals)
                if isinstance(v, MV):
                    for line in render(v):
                        self.s.output.write(line + "\n", "result")
                return
            self.exec(st, self.globals)
        except (_Break, _Continue):
            raise StataError(3000, "break or continue outside of a loop")
        except _Return:
            return
        except MataError as e:
            raise StataError(e.code, self._format_error(e))
        except MataExit as e:
            if e.rc:
                raise StataError(e.rc, "")
            raise MataLeave()

    @staticmethod
    def _format_error(e: MataError) -> str:
        if e.code == 3000 and not e.where:
            return e.message
        lines = []
        stack = e.where or []
        if stack:
            lines.append(f"{stack[0]:>24}:  {e.code:>4}  {e.message}")
            for name in stack[1:]:
                lines.append(f"{name:>24}:     -  function returned error")
            lines.append(f"{'<istmt>':>24}:     -  function returned error")
        else:
            lines.append(f"{'<istmt>':>24}:  {e.code:>4}  {e.message}")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Subcomandos (mata clear, mata describe, mata drop)
    # ------------------------------------------------------------------
    def subcommand(self, text: str) -> None:
        words = text.split()
        if not words:
            return
        sub = words[0]
        out = self.s.output
        if sub == "mlib":
            # Source-built libraries live in this session, independently of
            # loaded symbols. No binary .mlib is read or written.
            if len(words) > 2 and words[1] in ("create", "add"):
                name = words[2].rstrip(",")
                if words[1] == "create":
                    self.libraries[name] = {}
                else:
                    from fnmatch import fnmatchcase
                    library = self.libraries.setdefault(name, {})
                    for symbol, entry in {**self.structs, **self.funcs}.items():
                        if any(fnmatchcase(symbol+"()", pat) for pat in words[3:]):
                            library[symbol] = entry
            return
        if sub == "clear":
            for handle in self.files.values():
                handle.close()
            self.files.clear()
            self.globals = Frame()
            self.funcs.clear()
            self.structs.clear()
            self.classes.clear()
            self.methods.clear()
            self.statics.clear()
            return
        if sub in ("describe", "d", "de", "des", "desc", "descr", "descri", "describ"):
            # VERIFY: layout of mata describe
            out.write("\n      # bytes   type                        name and extent\n", "text")
            out.write("-" * 79 + "\n", "text")
            for name in sorted(self.funcs):
                f = self.funcs[name]
                out.write(f"{'':>13}   {(f.rettype + ' ' + f.retorg).strip():<27} {name}()\n", "text")
            for name in sorted(self.globals.vars):
                v = self.globals.vars[name]
                out.write(f"{v.a.nbytes:>13,}   {(v.t + ' ' + v.orgtype()):<27} {name}"
                          f"[{v.rows},{v.cols}]\n" if not v.is_scalar else
                          f"{v.a.nbytes:>13,}   {(v.t + ' ' + v.orgtype()):<27} {name}\n", "text")
            out.write("-" * 79 + "\n", "text")
            return
        if sub == "drop":
            for w in words[1:]:
                if w.endswith("()"):
                    if self.funcs.pop(w[:-2], None) is None and self.structs.pop(w[:-2], None) is None:
                        raise StataError(3499, f"{w} not found")
                else:
                    if self.globals.vars.pop(w, None) is None:
                        raise StataError(3499, f"{w} not found")
            return
        if sub in ("set", "mosave", "which", "memory", "query", "rename"):
            if sub == "rename" and len(words) == 3:
                old, new = words[1], words[2]
                if old.endswith("()"):
                    self.funcs[new[:-2]] = self.funcs.pop(old[:-2])
                else:
                    self.globals.vars[new] = self.globals.vars.pop(old)
            return       # accepted without effect (VERIFY)
        self.run_statement(text)

    # ------------------------------------------------------------------
    # Statements
    # ------------------------------------------------------------------
    def exec(self, st, fr: Frame) -> None:
        if isinstance(st, ExprStmt):
            v = self.eval(st.expr, fr)
            # at the top level (outside functions), expressions show their value, even inside
            # loops: for (i=1; i<=3; i++) i
            if fr is self.globals and isinstance(v, MV) and not isinstance(st.expr, (Assign, IncDec)):
                for line in render(v):
                    self.s.output.write(line + "\n", "result")
        elif isinstance(st, Block):
            for s2 in st.body:
                self.exec(s2, fr)
        elif isinstance(st, If):
            if truth(self.eval(st.cond, fr)):
                self.exec(st.then, fr)
            elif st.other is not None:
                self.exec(st.other, fr)
        elif isinstance(st, For):
            if st.init is not None:
                self.eval(st.init, fr)
            while st.cond is None or truth(self.eval(st.cond, fr)):
                try:
                    self.exec(st.body, fr)
                except _Break:
                    break
                except _Continue:
                    pass
                if st.step is not None:
                    self.eval(st.step, fr)
        elif isinstance(st, While):
            while truth(self.eval(st.cond, fr)):
                try:
                    self.exec(st.body, fr)
                except _Break:
                    break
                except _Continue:
                    continue
        elif isinstance(st, DoWhile):
            while True:
                try:
                    self.exec(st.body, fr)
                except _Break:
                    break
                except _Continue:
                    pass
                if not truth(self.eval(st.cond, fr)):
                    break
        elif isinstance(st, Break):
            raise _Break()
        elif isinstance(st, Continue):
            raise _Continue()
        elif isinstance(st, Return):
            raise _Return(None if st.value is None else self.eval(st.value, fr))
        elif isinstance(st, Decl):
            for nm in st.names:
                if st.external:
                    if nm not in self.globals.vars:
                        self.globals.vars[nm] = self._initial(st.eltype, st.org)
                    fr.vars[nm] = self.globals.vars[nm]
                    fr.types[nm] = ("external", st.org)
                    continue
                fr.types[nm] = (st.eltype, st.org)
                fr.vars[nm] = self._initial(st.eltype, st.org)
        elif isinstance(st, (Empty,)):
            pass
        elif isinstance(st, (FuncDef, StructDef, ClassDef)):
            raise MataError(3000, "function definitions must be at the top level")
        else:
            raise MataError(3000, "invalid statement")

    def _initial(self, eltype: str, org: str) -> MV:
        """Initial value of a declared variable (missing scalar, empty vector...)."""
        if eltype.startswith("struct "):
            return MV(np.array([[self.new_struct(eltype[7:])]], dtype=object), "struct")
        t = _DEFAULT_ORG_TYPES.get(eltype, "real")
        if org == "scalar":
            if t == "string":
                return string("")
            if t == "pointer":
                return MV(np.array([[None]], dtype=object), "pointer")
            if t == "complex":
                return MV(np.array([[complex(SYS, 0)]]), "complex")
            return real(SYS)
        r, c = (1, 0) if org == "rowvector" else (0, 1) if org == "colvector" else (0, 0)
        return empty(t, r, c)

    # classes ----------------------------------------------------------------
    def _lineage(self, cname: str) -> list[str]:
        """The class and its ancestors, from the root to the class."""
        out = []
        while cname:
            cd = self.classes.get(cname)
            if cd is None:
                raise MataError(3000, f"class {cname} not found")
            out.append(cname)
            cname = cd.parent
        return out[::-1]

    def new_instance(self, cname: str) -> "ClassVal":
        fields: dict[str, MV] = {}
        for c in self._lineage(cname):
            for el, org, nm, static in self.classes[c].fields:
                if not static:
                    fields[nm] = self._initial(el, org)
        obj = ClassVal(cname, fields)
        # constructors run from the root class down ([M-2] class)
        for c in self._lineage(cname):
            f = self.methods.get((c, "new"))
            if f is not None:
                self.call_method(obj, f, c, [], self.globals)
        return obj

    def find_method(self, cname: str, mname: str) -> tuple[FuncDef, str] | None:
        while cname:
            f = self.methods.get((cname, mname))
            if f is not None:
                return f, cname
            cname = self.classes[cname].parent if cname in self.classes else ""
        return None

    def _static_owner(self, cname: str, name: str) -> str | None:
        while cname:
            if name in self.statics.get(cname, {}):
                return cname
            cname = self.classes[cname].parent if cname in self.classes else ""
        return None

    def call_method(self, obj, f: FuncDef, defined_in: str, args: list, fr: Frame):
        return self.call_user(f, args, fr, this=obj, cls=defined_in)

    def _method_call(self, node: MethodCall, fr: Frame):
        if isinstance(node.base, Name) and node.base.name == "super" and fr.this is not None:
            parent = self.classes[fr.cls].parent
            hit = self.find_method(parent, node.name) if parent else None
            if hit is None:
                raise MataError(3000, f"{node.name}() not found in parent class")   # VERIFY
            return self.call_method(fr.this, hit[0], hit[1], node.args, fr)
        base = self._value(node.base, fr)
        if node.arrow:
            base = self._deref(base)
        obj = base.scalar() if base.t == "struct" else None
        if not isinstance(obj, ClassVal):
            if isinstance(obj, StructVal) and node.name in obj.fields:
                v = obj.fields[node.name]
                if v.t == "pointer" and isinstance(v.scalar().get() if v.scalar() else None, str):
                    return self.call_user(self._function(v.scalar().get()), node.args, fr)
            raise MataError(3000, "class required")   # VERIFY
        hit = self.find_method(obj.sname, node.name)
        if hit is None:
            raise MataError(3000, f"{node.name}() not found in class {obj.sname}")   # VERIFY
        return self.call_method(obj, hit[0], hit[1], node.args, fr)

    def new_struct(self, sname: str) -> StructVal:
        if sname in self.classes:
            return self.new_instance(sname)
        sd = self.structs.get(sname)
        if sd is None:
            for library in self.libraries.values():
                if isinstance(library.get(sname), StructDef):
                    sd = self.structs[sname] = library[sname]
                    break
        if sd is None:
            raise MataError(3000, f"struct {sname} not found")
        return StructVal(sname, {nm: self._initial(el, org) for el, org, nm in sd.fields})

    # ------------------------------------------------------------------
    # Expressions
    # ------------------------------------------------------------------
    def eval(self, node, fr: Frame):
        if isinstance(node, Num):
            return real(node.value)
        if isinstance(node, Str):
            return string(node.value)
        if isinstance(node, Name):
            if node.name == "NULL":
                return MV([[None]], "pointer")
            if node.name in fr.vars:
                return fr.vars[node.name]
            if fr.this is not None:
                if node.name == "this":
                    return MV(np.array([[fr.this]], dtype=object), "struct")
                if node.name in fr.this.fields:
                    return fr.this.fields[node.name]
                owner = self._static_owner(fr.this.sname, node.name)
                if owner:
                    return self.statics[owner][node.name]
            if fr is not self.globals and node.name not in self.funcs:
                # VERIFY: an implicitly declared, unset local starts as 0 x 0.
                fr.vars[node.name] = empty("real", 0, 0)
                return fr.vars[node.name]
            raise MataError(3499, f"{node.name} not found")
        if isinstance(node, MethodCall):
            return self._method_call(node, fr)
        if isinstance(node, Binary):
            if node.op in ("&&", "||"):
                left = truth(self.eval(node.left, fr))
                if node.op == "&&" and not left:
                    return real(0.0)
                if node.op == "||" and left:
                    return real(1.0)
                return real(1.0 if truth(self.eval(node.right, fr)) else 0.0)
            a = self._value(node.left, fr)
            b = self._value(node.right, fr)
            try:
                return ops.binary(node.op, a, b)
            except MataError as e:
                # the matrix product appears as a "function" (*:  3200 ...); the other operators
                # give the error in <istmt> (observed in Stata 14)
                if not e.where and node.op == "*":
                    e.where.append(node.op)
                raise
        if isinstance(node, Unary):
            return ops.unary(node.op, self._value(node.operand, fr))
        if isinstance(node, Transpose):
            return ops.transpose(self._value(node.operand, fr))
        if isinstance(node, Ternary):
            return self.eval(node.a if truth(self._value(node.cond, fr)) else node.b, fr)
        if isinstance(node, Assign):
            v = self._value(node.value, fr)
            self.assign(node.target, v, fr)
            return v
        if isinstance(node, IncDec):
            cur = self._value(node.target, fr)
            new = ops.binary("+" if node.op == "++" else "-", cur, real(1.0))
            self.assign(node.target, new, fr)
            return new if node.prefix else cur
        if isinstance(node, Call):
            return self.call(node, fr)
        if isinstance(node, Subscript):
            return self.subscript(self._value(node.base, fr), node, fr)
        if isinstance(node, RangeSub):
            base = self._value(node.base, fr)
            r, c = self._range_index(base, self._value(node.spec, fr))
            return MV(base.a[np.ix_(r, c)].copy(), base.t)
        if isinstance(node, AddrOf):
            return MV(np.array([[self._pointer_to(node.operand, fr)]], dtype=object), "pointer")
        if isinstance(node, PointerCall):
            ptr = self._value(node.pointer, fr)
            if ptr.t != "pointer" or ptr.scalar() is None:
                raise MataError(3010, "attempt to dereference NULL pointer")
            name = ptr.scalar().get()
            if not isinstance(name, str):
                raise MataError(3000, "function pointer required")
            return self.call(Call(name, node.args, global_call=True), fr)
        if isinstance(node, Deref):
            p = self._value(node.operand, fr)
            return self._deref(p)
        if isinstance(node, Member):
            return self._member(node, fr)
        raise MataError(3000, "invalid expression")

    def _value(self, node, fr: Frame) -> MV:
        v = self.eval(node, fr)
        if v is None:
            raise MataError(3000, "void function used in expression")   # VERIFY
        return v

    # ponteiros e structs --------------------------------------------------
    def _pointer_to(self, target, fr: Frame) -> Pointer:
        if isinstance(target, Name):
            name = target.name
            if name not in fr.vars:
                raise MataError(3499, f"{name} not found")
            return Pointer(lambda: fr.vars[name], lambda v: fr.vars.__setitem__(name, v), name)
        if isinstance(target, Call) and not target.args and self._function(target.func) is not None:
            return Pointer(lambda: target.func, None, target.func + "()")
        val = self._value(target, fr)
        box = {"v": val.copy()}
        return Pointer(lambda: box["v"], lambda v: box.__setitem__("v", v), "temp")

    def _deref(self, p: MV) -> MV:
        if p.t != "pointer":
            raise MataError(3000, "pointer required")   # VERIFY
        ptr = p.scalar()
        if ptr is None:
            raise MataError(3010, "attempt to dereference NULL pointer")
        v = ptr.get()
        if isinstance(v, str):          # pointer to a function
            raise MataError(3000, "function pointer dereferenced without call")
        return v

    def _member(self, node: Member, fr: Frame) -> MV:
        if fr is self.globals and isinstance(node.base, Name) and not node.arrow:
            v = fr.vars.get(node.base.name)
            if v is None or v.t != "struct":
                # compile error in Stata 14
                raise MataError(3000, "type mismatch:  exp.exp:  transmorphic found where struct expected")
        base = self._value(node.base, fr)
        if node.arrow:
            base = self._deref(base)
        if base.t != "struct":
            raise MataError(3000, "struct required")
        sv = base.scalar()
        if node.name not in sv.fields:
            if isinstance(sv, ClassVal):
                owner = self._static_owner(sv.sname, node.name)
                if owner:
                    return self.statics[owner][node.name]
                raise MataError(3000, f"{node.name} not found in class {sv.sname}")   # VERIFY
            raise MataError(3000, f"{node.name} not found in struct {sv.sname}")
        return sv.fields[node.name]

    # subscritos -----------------------------------------------------------
    def _index(self, spec, n: int, fr: Frame) -> np.ndarray:
        if spec is None:
            return np.arange(n)
        v = self._value(spec, fr)
        if v.t != "real":
            raise MataError(3253, "nonreal found where real required")
        idx = v.a.ravel()
        if idx.size and (np.any(idx >= SYS) or np.any(idx < 1) or np.any(idx > n)):
            raise MataError(3301, "subscript invalid")
        return idx.astype(np.int64) - 1

    def subscript(self, base: MV, node: Subscript, fr: Frame) -> MV:
        if node.single:
            if base.rows != 1 and base.cols != 1:
                raise MataError(3301, "subscript invalid")
            flat = base.a.ravel()
            idx = self._index(node.rows, flat.size, fr)
            out = flat[idx]
            shape = (1, len(idx)) if base.rows == 1 else (len(idx), 1)
            return MV(out.reshape(shape).copy(), base.t)
        r = self._index(node.rows, base.rows, fr)
        c = self._index(node.cols, base.cols, fr)
        return MV(base.a[np.ix_(r, c)].copy(), base.t)

    def _range_index(self, base: MV, spec: MV) -> tuple[np.ndarray, np.ndarray]:
        s = spec.a
        if spec.t != "real":
            raise MataError(3253, "nonreal found where real required")
        if s.shape == (2, 2):
            r1, c1, r2, c2 = s[0, 0], s[0, 1], s[1, 0], s[1, 1]
        elif s.shape in ((2, 1), (1, 2)) and (base.rows == 1 or base.cols == 1):
            a, b = s.ravel()
            if base.rows == 1:
                r1, r2, c1, c2 = 1, 1, a, b
            else:
                r1, r2, c1, c2 = a, b, 1, 1
        else:
            raise MataError(3301, "subscript invalid")
        r1 = 1 if r1 >= SYS else r1
        c1 = 1 if c1 >= SYS else c1
        r2 = base.rows if r2 >= SYS else r2
        c2 = base.cols if c2 >= SYS else c2
        if not (1 <= r1 <= r2 + 1 and r2 <= base.rows and 1 <= c1 <= c2 + 1 and c2 <= base.cols):
            raise MataError(3301, "subscript invalid")
        return np.arange(int(r1) - 1, int(r2)), np.arange(int(c1) - 1, int(c2))

    # assignment -------------------------------------------------------------
    def assign(self, target, value: MV, fr: Frame) -> None:
        if isinstance(target, Name) and fr.this is not None and target.name not in fr.vars \
                and target.name not in fr.types:
            if target.name in fr.this.fields:
                fr.this.fields[target.name] = value.copy()
                return
            owner = self._static_owner(fr.this.sname, target.name)
            if owner:
                self.statics[owner][target.name] = value.copy()
                return
        if isinstance(target, Name):
            declared = fr.types.get(target.name)
            if fr is self.globals and declared and declared[0] != "external":
                self._check_type(target.name, declared, value)
            new = value.copy()
            if declared and declared[0] == "external":
                self.globals.vars[target.name] = new
            fr.vars[target.name] = new
            return
        if isinstance(target, Deref):
            p = self._value(target.operand, fr)
            if p.t != "pointer" or p.scalar() is None:
                raise MataError(3010, "attempt to dereference NULL pointer")
            ptr = p.scalar()
            if ptr.set is None:
                raise MataError(3000, "invalid lval")
            ptr.set(value.copy())
            return
        if isinstance(target, Member):
            if fr is self.globals and isinstance(target.base, Name) and not target.arrow:
                v = fr.vars.get(target.base.name)
                if v is None or v.t != "struct":
                    raise MataError(3000, "type mismatch:  exp.exp:  transmorphic found where struct expected")
            base = self._value(target.base, fr)
            if target.arrow:
                base = self._deref(base)
            if base.t != "struct":
                raise MataError(3000, "struct required")
            sv = base.scalar()
            if isinstance(sv, ClassVal) and target.name not in sv.fields:
                owner = self._static_owner(sv.sname, target.name)
                if owner:
                    self.statics[owner][target.name] = value.copy()
                    return
            sv.fields[target.name] = value.copy()
            return
        if isinstance(target, (Subscript, RangeSub)):
            base = self._value(target.base, fr)
            if value.t != base.t and not (base.a.size == 0):
                if {value.t, base.t} == {"real", "complex"}:
                    base.a = base.a.astype(np.complex128)
                    base.t = "complex"
                else:
                    raise MataError(3250, "type mismatch")
            if isinstance(target, RangeSub):
                r, c = self._range_index(base, self._value(target.spec, fr))
            elif target.single:
                if base.rows != 1 and base.cols != 1:
                    raise MataError(3301, "subscript invalid")
                n = base.a.size
                idx = self._index(target.rows, n, fr)
                if base.rows == 1:
                    r, c = np.array([0]), idx
                else:
                    r, c = idx, np.array([0])
            else:
                r = self._index(target.rows, base.rows, fr)
                c = self._index(target.cols, base.cols, fr)
            block = (len(r), len(c))
            val = value.a
            if value.is_scalar:
                val = np.broadcast_to(val, block)
            elif target.__class__ is Subscript and target.single and val.size == block[0] * block[1]:
                val = val.reshape(block)
            elif val.shape != block:
                raise MataError(3200, "conformability error")
            base.a[np.ix_(r, c)] = val
            if base.view is not None:
                from .stata_api import write_view
                write_view(self, base, c)
            return
        raise MataError(3000, "invalid lval")

    @staticmethod
    def _check_type(name: str, declared: tuple[str, str], v: MV) -> None:
        el, org = declared
        want = {"real": "real", "string": "string", "complex": "complex", "pointer": "pointer"}.get(el)
        if want and v.t != want and not (want == "complex" and v.t == "real"):
            raise MataError(3250, "type mismatch")
        if org == "scalar" and not v.is_scalar:
            raise MataError(3204, f"{v.orgtype()} found where scalar required")
        if org == "rowvector" and v.rows != 1:
            raise MataError(3203, f"{v.orgtype()} found where rowvector required")
        if org == "colvector" and v.cols != 1:
            raise MataError(3203, f"{v.orgtype()} found where colvector required")
        if org == "vector" and v.rows != 1 and v.cols != 1:
            raise MataError(3203, f"{v.orgtype()} found where vector required")

    # function calls -----------------------------------------------------
    def call(self, node: Call, fr: Frame):
        name = node.func
        if fr.this is not None and not node.global_call:
            hit = self.find_method(fr.this.sname, name)
            if hit is not None:
                return self.call_method(fr.this, hit[0], hit[1], node.args, fr)
        if name in self.classes and self._function(name) is None:
            dims = [self._value(a, fr).int_scalar() for a in node.args]
            if len(dims) > 2 or any(n < 0 for n in dims):
                raise MataError(3300, "argument out of range")
            rows, cols = ([1, 1] + dims)[-2:]
            values = np.empty((rows, cols), dtype=object)
            for idx in np.ndindex(values.shape):
                values[idx] = self.new_instance(name)
            return MV(values, "struct")
        # variable holding a pointer to a function: (*f)(x) is not accepted syntax here
        if name == "isfleeting" and len(node.args) == 1:
            arg = node.args[0]
            self._value(arg, fr)
            if isinstance(arg, Name):
                return real(float(arg.name in fr.fleeting))
            return real(float(not isinstance(arg, (Member, Deref, Assign))))
        if self._function(name) is None:
            for library in self.libraries.values():
                if isinstance(library.get(name), FuncDef):
                    self.funcs[name] = library[name]
                    break
        f = self._function(name)
        if f is not None:
            return self.call_user(f, node.args, fr)
        from .library import LIBRARY
        entry = LIBRARY.get(name)
        if entry is None:
            if name in fr.vars and fr.vars[name].t == "pointer":
                target = fr.vars[name].scalar().get() if fr.vars[name].scalar() else None
                if isinstance(target, str) and self._function(target):
                    return self.call_user(self._function(target), node.args, fr)
            raise MataError(3499, f"{name}() not found")
        fn, lo, hi, outs = entry
        n = len(node.args)
        while n and node.args[n - 1] is None:
            n -= 1
        if not lo <= n <= hi:
            raise MataError(3001, f"expected {lo if lo == hi else f'{lo} to {hi}'} arguments "
                                  f"but received {n}")   # VERIFY texto
        vals, refs = [], []
        for k, a in enumerate(node.args[:n]):
            if a is None:
                vals.append(None)
                refs.append(None)
                continue
            if k in outs:
                if isinstance(a, Assign) and isinstance(a.target, Name):
                    self.eval(a, fr)
                    a = a.target
                if isinstance(a, Name) and not (fr.this and a.name not in fr.vars and a.name in fr.this.fields):
                    refs.append(Ref(fr, a.name))
                    vals.append(fr.vars.get(a.name))
                    continue
                refs.append(FieldRef(self, fr, a) if isinstance(a, (Member, Name, Deref)) else None)
                vals.append(self._value(a, fr))
                continue
            refs.append(Ref(fr, a.name) if isinstance(a, Name) else None)
            vals.append(self._value(a, fr))
        try:
            return fn(self, vals, refs)
        except MataError as e:
            if not e.where:
                e.where.append(name + "()")
            raise

    def call_with_values(self, f: FuncDef, values: list[MV]) -> list:
        """Calls f with values (not expressions) and returns the final value of each
        parameter (the "output arguments" of evaluators, as in optimize)."""
        local = Frame(f.name)
        for p, v in zip(f.params, values):
            local.vars[p.name] = v.copy()
            local.types[p.name] = (p.eltype, p.org)
        self.depth += 1
        self.argc.append(len(values))
        try:
            self.exec(f.body, local)
        except _Return:
            pass
        except MataError as e:
            e.where.append(f.name + "()")
            raise
        finally:
            self.depth -= 1
            self.argc.pop()
        return [local.vars.get(p.name) for p in f.params[:len(values)]]

    def call_user(self, f: FuncDef, args: list, fr: Frame, *, this=None, cls: str = ""):
        n = len(args)
        required = sum(1 for p in f.params if not p.optional)
        if not required <= n <= len(f.params):
            exp = required if required == len(f.params) else len(f.params)
            raise MataError(3001, f"expected {exp} argument{'s' if exp != 1 else ''} but received {n}")
        if self.depth > 500:
            raise MataError(3000, "stack overflow")
        local = Frame(f.name)
        local.this, local.cls = this, cls
        back: list[tuple[str, object, MV]] = []
        for p, a in zip(f.params, args):
            if a is None:
                continue
            v = self._value(a, fr)
            if p.eltype != "transmorphic" or p.org != "matrix":
                try:
                    self._check_type(p.name, (p.eltype, p.org), v)
                except MataError as e:
                    e.where.insert(0, f.name + "()")
                    raise
            local.vars[p.name] = v
            local.types[p.name] = (p.eltype, p.org)
            if isinstance(a, Assign):
                a = a.target
            if not isinstance(a, (Name, Member, Deref)) or (isinstance(a, Name) and a.name in fr.fleeting):
                local.fleeting.add(p.name)
            if isinstance(a, (Name, Member, Deref)):
                back.append((p.name, a, v))
        for p in f.params[n:]:
            local.types[p.name] = (p.eltype, p.org)
            local.vars[p.name] = self._initial(p.eltype, p.org)
        self.depth += 1
        self.argc.append(n)
        result = None
        try:
            self.exec(f.body, local)
        except _Return as r:
            result = r.value
        except (_Break, _Continue):
            raise MataError(3000, "break or continue outside of a loop")
        except MataError as e:
            e.where.append(f.name + "()")
            raise
        finally:
            self.depth -= 1
            self.argc.pop()
        # pass by reference: the final value of the parameter goes back to the variable
        for pname, target, original in back:
            if pname in local.vars and local.vars[pname] is not original:
                self.assign(target, local.vars[pname], fr)
        if f.rettype == "void":
            return None
        if result is None:
            if f.rettype == "transmorphic" and f.retorg == "matrix":
                return None
            raise MataError(3000, f"{f.name}() returned nothing")   # VERIFY
        return result
