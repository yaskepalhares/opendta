"""use, save, saveold, notes, char.

Messages follow Stata 14; those marked VERIFY have cases in
compat/do/0104_arquivos.do.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from ..core.errors import StataError
from ..core.varlist import expand, resolve_name, unique
from ..io.dta import read_dta, write_dta
from ..lang.syntax import match_options, parse_standard
from ..lang.words import strip_outer_quotes
from ._util import touse
from .registry import command

if TYPE_CHECKING:
    from ..session import Session


@command("_getfilename")
def cmd_getfilename(s: "Session", args: str) -> None:
    path = strip_outer_quotes(strip_outer_quotes(args.strip()).strip())
    s.r = {"filename": path.rsplit("/", 1)[-1]}


def dta_path(text: str) -> Path:
    t = strip_outer_quotes(text.strip())
    if not t:
        raise StataError(198, "invalid file specification")
    p = Path(os.path.expanduser(t))
    if p.suffix == "":
        p = p.with_suffix(".dta")
    return p


def _shown(p: Path) -> str:
    """File name as Stata shows it in messages (what was typed, with /)."""
    return p.as_posix()


# ---------------------------------------------------------------------------
# use
# ---------------------------------------------------------------------------

@command("use", "u")
def cmd_use(s: "Session", args: str) -> None:
    p = parse_standard(args)
    opts = match_options(p.options, {"clear": 5, "nolabel": 5})
    if p.using is not None:
        path = dta_path(p.using)
        want_vars, if_, in_ = p.varlist, p.if_, p.in_
    else:
        path = dta_path(p.varlist)
        want_vars, if_, in_ = "", p.if_, p.in_
    ds = s.data
    if ds.changed and ds.nvars and not opts.get("clear"):
        raise StataError(4, "no; data in memory would be lost")
    if not path.exists():
        raise StataError(601, f"file {_shown(path)} not found")
    new = read_dta(path)
    if opts.get("nolabel"):
        new.value_labels = {}
        for v in new.vars:
            v.value_label = ""
    keep = unique(expand(new, want_vars)) if want_vars else None
    if keep is not None:
        # the if only sees the variables read (observed in Stata 14)
        new.drop_vars([n for n in new.names if n not in set(keep)])
    s.data = new
    if new.label:
        s.output.write(f"({new.label})\n", "text")
    if if_ or in_:
        try:
            from ..lang.syntax import Parsed
            mask = touse(s, Parsed(if_=if_, in_=in_))
            new.keep_obs(mask)
        except StataError:
            # Stata has already replaced the data: an error in the if leaves memory empty
            from ..core.dataset import Dataset
            s.data = Dataset()
            s.notify_state()
            raise
    new.changed = False   # also with a varlist, if or in (compat 2001)
    s.notify_state()


# ---------------------------------------------------------------------------
# save / saveold
# ---------------------------------------------------------------------------

def _save(s: "Session", args: str, release: int, extra_opts: dict | None = None,
          old_note: bool = False) -> None:
    head, comma, opts_text = args.partition(",")
    spec = {"replace": 3, "emptyok": 5}
    spec.update(extra_opts or {})
    opts = match_options(opts_text, spec) if comma else {}
    ds = s.data
    if head.strip():
        path = dta_path(head)
        shown = _shown(path)
    elif ds.fullpath or ds.filename:
        path = Path(ds.fullpath or ds.filename)
        shown = ds.filename or _shown(path)   # VERIFY: name shown by `save, replace`
    else:
        raise StataError(198, "invalid file specification")
    if ds.nvars == 0 and not opts.get("emptyok"):
        raise StataError(2000, "no variables defined")
    exists = path.exists()
    if exists and not opts.get("replace"):
        raise StataError(602, f"file {shown} already exists")
    if opts.get("version"):
        v = int(str(opts["version"]))
        # Stata 14 writes version(11) in Stata 12 format (115), which Stata 11 reads
        release = {11: 115, 12: 115, 13: 117, 14: 118}.get(v, 0)
        if not release:
            raise StataError(198, f"version({opts['version']}) invalid\n    Stata 14 can write .dta "
                                  "files for Stata 14, 13, 12, or 11.  It cannot write .dta formats "
                                  "older than that.  (Stata 11 was released in 2009.)")
    if not exists and opts.get("replace"):
        s.output.write(f"(note: file {shown} not found)\n", "text")
    if old_note and release in (114, 115, 117):
        version = {114: 11, 115: 12, 117: 13}[release]
        asked = int(str(opts["version"])) if opts.get("version") else 13
        tail = {12: ", which can be read by Stata 11 or 12", 11: ", which Stata 11 can read"}.get(asked, "")
        s.output.write(f"(saving in Stata {version} format{tail})\n", "text")
        if not opts.get("version"):
            s.output.write("(FYI, saveold has options version(12) and version(11) "
                           "that write files in older Stata formats)\n", "text")
        if release in (114, 115):
            from ..io.dta import _old_vars
            _, cut = _old_vars(ds)
            for name in cut:
                # VERIFY: warning about strings cut at 244 characters
                s.output.write(f"(note: variable {name} truncated to str244)\n", "text")
    try:
        ds.timestamp = write_dta(ds, path, release=release)
    except OSError:
        raise StataError(603, f"file {shown} could not be opened")
    if head.strip():
        ds.filename = str(path)
    ds.fullpath = str(path.resolve())
    ds.changed = False
    s.output.write(f"file {shown} saved\n", "text")
    s.notify_state()


@command("save", "sa")
def cmd_save(s: "Session", args: str) -> None:
    _save(s, args, 118)


@command("saveold")
def cmd_saveold(s: "Session", args: str) -> None:
    # Stata 14's saveold writes for Stata 13 (format 117) by default
    _save(s, args, 117, {"version": 1}, old_note=True)


# ---------------------------------------------------------------------------
# notes (stored as characteristics: note0 = count, note1.. = texts)
# ---------------------------------------------------------------------------

def _notes_of(s: "Session", owner: str) -> list[str]:
    chars = s.data.chars.get(owner, {})
    try:
        n = int(chars.get("note0", "0"))
    except ValueError:
        n = 0
    return [chars.get(f"note{k}", "") for k in range(1, n + 1)]


def _touch_char(chars: dict, key: str, value: str) -> None:
    """Stores a characteristic. Stata lists characteristics from the most
    recent to the oldest, and changing an existing one makes it the most
    recent (observed in compat/expected/0104_arquivos.log)."""
    chars.pop(key, None)
    chars[key] = value


def _set_notes(s: "Session", owner: str, notes: list[str]) -> None:
    chars = s.data.chars.setdefault(owner, {})
    for k in [k for k in chars if re.match(r"^note\d+$", k)]:
        del chars[k]
    if notes:
        chars["note0"] = str(len(notes))
        for k, text in enumerate(notes, start=1):
            chars[f"note{k}"] = text
    if not chars:
        s.data.chars.pop(owner, None)
    s.data.changed = True


def _add_note(s: "Session", owner: str, text: str) -> None:
    """New note: first updates note0 (the count), then creates note#."""
    chars = s.data.chars.setdefault(owner, {})
    n = len(_notes_of(s, owner)) + 1
    _touch_char(chars, "note0", str(n))
    _touch_char(chars, f"note{n}", text)
    s.data.changed = True


@command("notes", "note")
def cmd_notes(s: "Session", args: str) -> None:
    t = args.strip()
    ds = s.data
    m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)?\s*:\s*(.*)$", t, re.S)
    if m:
        owner = m.group(1) or "_dta"
        if owner != "_dta":
            owner = resolve_name(ds, owner)
        text = m.group(2).strip()
        _add_note(s, owner, text)
        return
    words = t.split()
    if words and words[0] == "drop":
        targets = words[1:] or ["_all"]
        owners = ["_dta"] + ds.names if targets == ["_all"] else [
            "_dta" if w == "_dta" else resolve_name(ds, w) for w in targets]
        dropped = 0
        for o in owners:
            dropped += len(_notes_of(s, o))
            if _notes_of(s, o):
                _set_notes(s, o, [])
        s.output.write(f"  ({dropped} note{'s' if dropped != 1 else ''} dropped)\n", "text")
        return
    if words and words[0] in ("list", "l", "li", "lis"):
        words = words[1:]
    owners = ["_dta"] + ds.names if not words or words == ["_all"] else [
        "_dta" if w == "_dta" else resolve_name(ds, w) for w in words]
    out = s.output
    # VERIFY: layout of the notes listing
    for o in owners:
        notes = _notes_of(s, o)
        if not notes:
            continue
        out.write(f"\n{o}:\n", "text")
        for k, text in enumerate(notes, start=1):
            out.write(f"{k:>3}.  {text}\n", "text")


# ---------------------------------------------------------------------------
# char
# ---------------------------------------------------------------------------

@command("char")
def cmd_char(s: "Session", args: str) -> None:
    t = args.strip()
    ds = s.data
    sub, _, rest = t.partition(" ")
    if sub in ("define", "def", "de", "defi", "defin") or "[" in sub:
        spec = rest if sub.startswith("de") and "[" not in sub else t
        m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\[([A-Za-z_][A-Za-z0-9_]*)\]\s*(.*)$", spec.strip(), re.S)
        if not m:
            raise StataError(198, "invalid syntax")
        owner = m.group(1) if m.group(1) == "_dta" else resolve_name(ds, m.group(1))
        value = strip_outer_quotes(m.group(3)) if m.group(3).strip() else ""
        chars = ds.chars.setdefault(owner, {})
        if value:
            _touch_char(chars, m.group(2), value)
        else:
            chars.pop(m.group(2), None)
            if not chars:
                ds.chars.pop(owner, None)
        ds.changed = True
        return
    if sub in ("list", "l", "li", "lis", ""):
        # a target is a variable or _dta; "_dta[]" is the same (compat 1701)
        targets = [x.split("[")[0] for x in rest.split()]
        out = s.output
        owners = [o for o in ["_dta"] + ds.names if o in ds.chars]
        owners += [o for o in ds.chars if o not in owners]
        for owner in owners:
            chars = ds.chars[owner]
            if targets and owner not in targets:
                continue
            for name, value in reversed(list(chars.items())):
                out.write(f"  {owner}[{name}]:".ljust(30) + f"{value}\n", "text")
        return
    raise StataError(198, "invalid syntax")


# ---------------------------------------------------------------------------
# browse / edit (open the Data Browser in the graphical interface)
# ---------------------------------------------------------------------------

def _browse(s: "Session", args: str, *, edit: bool = False) -> None:
    from ..lang.syntax import Parsed
    p = parse_standard(args)
    o = match_options(p.options, {"nolabel": 3}) if p.options.strip() else {}
    names = unique(expand(s.data, p.varlist)) if p.varlist.strip() else None
    rows = None
    if p.if_ or p.in_:
        rows = np.flatnonzero(touse(s, Parsed(if_=p.if_, in_=p.in_)))
    hook = s.ui_hooks.get("browse")
    if hook is not None:
        # without the interface (batch mode) Stata also shows nothing
        hook(names, rows, edit=edit, nolabel=bool(o.get("nolabel")))


@command("browse", "br")
def cmd_browse(s: "Session", args: str) -> None:
    _browse(s, args)


@command("edit", "ed")
def cmd_edit(s: "Session", args: str) -> None:
    _browse(s, args, edit=True)


# ---------------------------------------------------------------------------
# type (shows a text file)
# ---------------------------------------------------------------------------

@command("type", "ty")
def cmd_type(s: "Session", args: str) -> None:
    head, comma, opts_text = args.partition(",")
    o = match_options(opts_text, {"asis": 4, "smcl": 4, "showtabs": 8, "starbang": 8,
                                  "lines": 4}) if comma else {}
    t = strip_outer_quotes(head.strip())
    if not t:
        raise StataError(198, "invalid file specification")
    path = Path(os.path.expanduser(t))
    if not path.exists():
        raise StataError(601, f"file {t} not found")
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    if o.get("lines"):
        lines = lines[:int(str(o["lines"]))]
    out = []
    for ln in lines:
        if not o.get("starbang") and ln.startswith("*!"):
            continue   # VERIFY: *! lines only appear with starbang
        # VERIFY: tabs expanded every 8 columns; showtabs shows <T>
        ln = ln.replace("\t", "<T>") if o.get("showtabs") else ln.expandtabs(8)
        out.append(ln)
    s.output.write("".join(x + "\n" for x in out), "text")


# ---------------------------------------------------------------------------
# erase / rm
# ---------------------------------------------------------------------------

def _erase(s: "Session", args: str) -> None:
    t = strip_outer_quotes(args.strip())
    if not t:
        raise StataError(198, "invalid file specification")
    path = Path(os.path.expanduser(t))
    if not path.exists():
        raise StataError(601, f"file {t} not found")
    try:
        path.unlink()
    except OSError as e:
        raise StataError(693, f"could not erase file {t} ({e.strerror})")


@command("erase")
def cmd_erase(s: "Session", args: str) -> None:
    _erase(s, args)


@command("rm")
def cmd_rm(s: "Session", args: str) -> None:
    _erase(s, args)


@command("varmanage")
def cmd_varmanage(s: "Session", args: str) -> None:
    hook = s.ui_hooks.get("varmanage")
    if hook is not None:
        hook()
