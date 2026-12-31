"""Column layout for the _tab class used in estimation output."""

import re

from ..core.errors import StataError
from ..core.formats import format_value
from .classes import Cell, ClassDef
from .programs import Program
from .words import split_words, strip_outer_quotes


def table_class():
    methods = "new width pad numfmt numcolor sep titles row".split()
    return ClassDef("_tab", "<built-in>", programs={k: Program(k, []) for k in methods})


def table_call(s, state, method, args):
    # VERIFY: widths include separator padding, as in compat 2025.
    if method == "new":
        cols = re.search(r"col(?:umns)?\((\d+)\)", args)
        margin = re.search(r"lmargin\((\d+)\)", args)
        if not cols:
            raise StataError(198, "invalid syntax")
        n = int(cols[1])
        state.update(cols=Cell(n), margin=Cell(int(margin[1]) if margin else 0),
                     _width=Cell("10 " * n), _pad=Cell("0 " * n), _numfmt=Cell(". " * n))
        return
    n = state["cols"].value
    if method in ("width", "pad", "numfmt", "numcolor"):
        tokens = args.split()
        if len([x for x in tokens if x != "|"]) != n:
            raise StataError(198, "invalid syntax")
        if method in ("width", "pad") and not all(x.isdigit() or x in (".", "|") for x in tokens):
            raise StataError(198, "invalid syntax")
        state["_" + method] = Cell(args)
        return
    sep = method == "sep"
    cells = split_words(args, keep_quotes=True)
    if not sep and len(cells) != n:
        raise StataError(198, "invalid syntax")
    styles = state["_numfmt"].value.split()
    pads = state["_pad"].value.split()
    text = " " * state["margin"].value
    j = 0
    layout = state["_width"].value.split()
    for i, token in enumerate(layout):
        if token == "|":
            if not sep:
                text += "|"
            elif args.endswith("middle"):
                text += "|" if j in (0, n) else "+"
            else:
                text += "+" if j in (0, n) else "-"
            continue
        width = int(token) if token != "." else 10
        if sep:
            text += "-" * width
        else:
            value = strip_outer_quotes(cells[j])
            border = (i > 0 and layout[i - 1] == "|") or (i + 1 < len(layout) and layout[i + 1] == "|")
            right = int(border and width > len(value))
            pad = int(pads[j]) if pads[j] != "." else 0
            if method == "row" and cells[j] == value:
                try:
                    number = float(value)
                except ValueError:
                    pass
                else:
                    if styles[j] != ".":
                        value = " " * pad + format_value(number, styles[j])
                    else:
                        value = value.rjust(width - right + pad)
            if value == strip_outer_quotes(cells[j]):
                value = value.rjust(width - right)
            text += value.ljust(width)
        j += 1
    s.output.write(text + "\n", "text")
