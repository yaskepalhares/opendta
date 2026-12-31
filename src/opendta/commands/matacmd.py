"""One-line mata command: `mata: statement`, `mata statement` and the
subcommands `mata clear`, `mata describe`, `mata drop`. The
`mata ... end` block is handled by the interpreter (lang/interpreter.py)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .registry import command

if TYPE_CHECKING:
    from ..session import Session

_SUBCOMMANDS = {"clear", "describe", "d", "drop", "set", "mlib", "mosave", "which", "memory",
                "query", "rename"}


@command("mata")
def cmd_mata(s: "Session", args: str) -> None:
    text = args.strip()
    if text.startswith(":"):
        text = text[1:].strip()
        # A one-line Mata statement can itself be a Mata command, as in
        # mata: mata set matastrict on or mata: mata drop x.
        words = text.split()
        if len(words) >= 2 and words[0] == "mata" and words[1] in _SUBCOMMANDS:
            text = text.split(None, 1)[1]
    if not text:
        return
    first = text.split()[0]
    from ..mata.interp import MataLeave
    try:
        if first in _SUBCOMMANDS:
            s.mata.subcommand(text)
        else:
            s.mata.run_statement(text)
    except MataLeave:
        pass
