"""Local and global macros and their expansion.

Expansion (manual [U] 18.3 and [P] macro):

* `name'  -> local macro (scope of the running do-file/program)
* $name and ${name} -> global macro
* nested references are resolved from the inside out: ``i''
* `=exp' evaluates the expression; `:function' calls an extended function
* `++i', `i++', `--i', `i--' increment/decrement the local
* a nonexistent macro expands to nothing
* the text resulting from the expansion is not expanded again
* `.obj.member' is the printable form of a class object (lang/classeval.py)
* `"' opens compound quotes and is not treated as a macro reference
"""

from __future__ import annotations

import re
from typing import Callable

from ..core.errors import StataError

_GLOBAL_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,31}")


class MacroStore:
    def __init__(self) -> None:
        self.globals: dict[str, str] = {}
        self._frames: list[dict[str, str]] = [{}]

    # -- scope of locals ------------------------------------------------
    @property
    def locals(self) -> dict[str, str]:
        return self._frames[-1]

    def push_frame(self, initial: dict[str, str] | None = None) -> None:
        self._frames.append(dict(initial or {}))

    def pop_frame(self) -> None:
        if len(self._frames) > 1:
            self._frames.pop()

    @property
    def depth(self) -> int:
        return len(self._frames)

    # -- acesso ---------------------------------------------------------------
    def get_local(self, name: str) -> str:
        if name == "*":
            return " ".join(self.locals[k] for k in sorted(
                (k for k in self.locals if k.isdigit() and k != "0"), key=int))
        return self.locals.get(name, "")

    def set_local(self, name: str, value: str) -> None:
        if value == "":
            self.locals.pop(name, None)
        else:
            self.locals[name] = value

    def set_caller_local(self, name: str, value: str) -> None:
        if self.depth < 2:
            raise StataError(198, "invalid syntax")
        caller = self._frames[-2]
        if value:
            caller[name] = value
        else:
            caller.pop(name, None)

    def get_global(self, name: str) -> str:
        if name in ("S_DATE", "S_TIME") and name not in self.globals:
            # system globals that follow the clock (VERIFY: same text as c(current_date), c(current_time))
            import datetime as _dt
            now = _dt.datetime.now()
            if name == "S_TIME":
                return now.strftime("%H:%M:%S")
            months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
            return f"{now.day:2d} {months[now.month - 1]} {now.year}"
        return self.globals.get(name, "")

    def set_global(self, name: str, value: str) -> None:
        if value == "":
            self.globals.pop(name, None)
        else:
            self.globals[name] = value

    def clear_globals(self) -> None:
        self.globals.clear()


Resolver = Callable[[str], str]


def expand(text: str, store: MacroStore, *,
           eval_inline: Resolver | None = None,
           extended: Resolver | None = None,
           results: Callable[[str, str], str] | None = None,
           objects: Resolver | None = None, _depth: int = 0) -> str:
    """Expands all macro references in `text`.

    eval_inline receives the text after '=' in `=exp' and returns the resulting string.
    extended receives the text after ':' in `:function' and returns the resulting string.
    """
    s = text
    stack: list[int | None] = []
    i = 0
    while i < len(s):
        c = s[i]
        if c == "\\" and i + 1 < len(s) and s[i + 1] in ("$", "`"):
            s = s[:i] + s[i + 1:]
            i += 1
            continue
        if c == "`":
            if i + 1 < len(s) and s[i + 1] == '"':
                stack.append(None)  # a compound quote inside an inline expression
                i += 2
                continue
            stack.append(i)
            i += 1
            continue
        if c == "'" and stack:
            if stack[-1] is None:
                if s[i - 1] == '"':
                    stack.pop()
                i += 1
                continue
            p = stack.pop()
            inner = s[p + 1:i]
            value = _resolve_local(inner, store, eval_inline, extended, results, objects)
            if "`" in value and inner in store.locals:
                if _depth >= 60:
                    raise StataError(1000, "too many macro expansions")
                value = expand(value, store, eval_inline=eval_inline, extended=extended,
                               results=results, objects=objects, _depth=_depth + 1)
            s = s[:p] + value + s[i + 1:]
            i = p + len(value)
            continue
        if c == "$":
            if i + 1 < len(s) and s[i + 1] == "{":
                j = s.find("}", i + 2)
                if j != -1:
                    name = s[i + 2:j]
                    if "`" in name:
                        # ${`m'}: the local inside names the global
                        name = expand(name, store, eval_inline=eval_inline, extended=extended,
                                      results=results, objects=objects)
                    value = store.get_global(name)
                    s = s[:i] + value + s[j + 1:]
                    i += len(value)
                    continue
            m = _GLOBAL_NAME.match(s, i + 1)
            if m:
                value = store.get_global(m.group(0))
                s = s[:i] + value + s[m.end():]
                i += len(value)
                continue
        i += 1
    return s


_RESULT_REF = re.compile(r"^([recs]|return)\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)$")


def _resolve_local(inner: str, store: MacroStore,
                   eval_inline: Resolver | None,
                   extended: Resolver | None,
                   results: Callable[[str, str], str] | None = None,
                   objects: Resolver | None = None) -> str:
    stripped = inner.strip()
    if objects is not None and len(stripped) > 1 and stripped[0] == "." and (
            stripped[1].isalpha() or stripped[1] == "_"):
        # `.obj.member': printable form of a class object ([P] class)
        return objects(stripped)
    m = _RESULT_REF.match(stripped)
    if m and results is not None:
        # `r(name)', `e(name)', `s(name)', `c(name)'
        return results(m.group(1), m.group(2))
    if stripped.startswith("="):
        if eval_inline is None:
            raise StataError(198, "invalid syntax")
        return eval_inline(stripped[1:])
    if stripped.startswith(":"):
        if extended is None:
            raise StataError(198, "invalid syntax")
        return extended(stripped[1:].strip())
    for op, delta in (("++", 1), ("--", -1)):
        if stripped.startswith(op) or stripped.endswith(op):
            prefix = stripped.startswith(op)
            name = stripped[2:] if prefix else stripped[:-2]
            current = store.get_local(name)
            try:
                num = float(current) if current else 0.0
            except ValueError:
                raise StataError(198, f"{name} is not a number")
            new = num + delta
            new_s = _num_str(new)
            store.set_local(name, new_s)
            return new_s if prefix else _num_str(num)
    if stripped.startswith("macval(") and stripped.endswith(")"):
        return store.get_local(stripped[7:-1].strip())
    return store.get_local(inner)


def _num_str(x: float) -> str:
    return str(int(x)) if x == int(x) else repr(x)
