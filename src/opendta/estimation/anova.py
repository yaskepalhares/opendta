"""oneway, anova and tabulate, summarize() ([R] oneway, [R] anova,
[R] tabulate, summarize()).

anova uses partial sums of squares (type III): each term is tested with
the others in the model, in a deviation (sum-to-zero) coding, which is what
Stata reports as Partial SS. The e(b) and e(V) coefficients come from a
regress with the same terms (factors with i.), so that predict, test and
margins work after anova."""

from __future__ import annotations

import math
import re
from itertools import combinations
from typing import TYPE_CHECKING

import numpy as np

from ..core import missing as M
from ..core.errors import StataError
from ..core.formats import format_value
from ..core.stats import chi2_tail as _chi2_tail
from ..lang.functions import _abbrev
from ..lang.syntax import match_options, parse_standard
from ..lazy import lazy
from .results import g9

# imported on first use (start-up time; see opendta/lazy.py)
st = lazy("scipy.stats")

if TYPE_CHECKING:
    from ..session import Session

SYS = M.SYSMISS


def _g(x: float, fmt: str = "%10.0g") -> str:
    return g9(x, fmt)


def _group_values(s: "Session", name: str, mask: np.ndarray):
    from ..commands.inspect import cell_text
    v = s.data.get(name)
    col = np.asarray(v.raw if v.is_string else v.data)
    vals = sorted(set(col[mask].tolist()), key=lambda x: (isinstance(x, str), x))
    labels = [cell_text(s.data, v, int(np.flatnonzero(mask & (col == x))[0])) for x in vals]
    return col, vals, labels


# ---------------------------------------------------------------------------
# oneway
# ---------------------------------------------------------------------------

def cmd_oneway(s: "Session", args: str) -> None:
    from ..commands._util import touse
    p = parse_standard(args)
    o = match_options(p.options, {"tabulate": 3, "means": 1, "standard": 2, "freq": 1, "obs": 2,
                                  "noanova": 4, "nolabel": 5, "wrap": 4, "missing": 1,
                                  "bonferroni": 1, "scheffe": 1, "sidak": 2})
    names = s.expand_varlist(p.varlist)
    if len(names) != 2:
        raise StataError(102 if len(names) < 2 else 103,
                         "too few variables specified" if len(names) < 2 else "too many variables specified")
    yv, gv = s.data.get(names[0]), s.data.get(names[1])
    if yv.is_string:
        raise StataError(109, "type mismatch")
    mask = touse(s, p) & (yv.data < SYS)
    if not gv.is_string:
        mask &= gv.data < SYS
    from ..commands.summarize import weights
    w, wtype, mask = weights(s, p, mask, ("aweight", "fweight"))
    y = yv.data.astype(float)
    col, vals, labels = _group_values(s, gv.name, mask)
    out = s.output
    if o.get("tabulate"):
        _summary_table(s, gv, names[0], [(lab, mask & (col == v)) for v, lab in zip(vals, labels)], mask,
                       y, w, o)
    ww = np.ones(len(y)) if w is None else w
    N = float(ww[mask].sum())
    ybar = float((ww[mask] * y[mask]).sum() / N)
    ssb = ssw = 0.0
    sds = []
    ns = []
    for v in vals:
        sel = mask & (col == v)
        n_g = float(ww[sel].sum())
        m_g = float((ww[sel] * y[sel]).sum() / n_g)
        ssb += n_g * (m_g - ybar) ** 2
        ssw += float((ww[sel] * (y[sel] - m_g) ** 2).sum())
        ns.append(n_g)
        sds.append(float((ww[sel] * (y[sel] - m_g) ** 2).sum() / (n_g - 1)) if n_g > 1 else SYS)
    k = len(vals)
    dfb, dfw = k - 1, N - k
    msb = ssb / dfb if dfb > 0 else SYS
    msw = ssw / dfw if dfw > 0 else SYS
    F = msb / msw if dfb > 0 and msw > 0 and msw < SYS else SYS
    pF = float(st.f.sf(F, dfb, dfw)) if F < SYS else SYS
    tss = ssb + ssw
    if not o.get("noanova"):
        out.write("\n" + " " * 24 + "Analysis of Variance\n", "text")
        out.write("    Source              SS         df      MS            F     Prob > F\n", "text")
        out.write("-" * 72 + "\n", "text")
        out.write(f"{'Between groups':<14}", "text")
        out.write(f"{_g(ssb, '%11.0g'):>16}{dfb:>7.0f}{_g(msb, '%11.0g'):>13}{F:>10.2f}{pF:>11.4f}\n", "result")
        out.write(f"{' Within groups':<14}", "text")
        out.write(f"{_g(ssw, '%11.0g'):>16}{dfw:>7.0f}{_g(msw, '%11.0g'):>13}\n", "result")
        out.write("-" * 72 + "\n", "text")
        out.write(f"{'    Total':<14}", "text")
        out.write(f"{_g(tss, '%11.0g'):>16}{N - 1:>7.0f}{_g(tss / (N - 1), '%11.0g'):>13}\n", "result")
    # Bartlett: only when all groups have 2 or more observations
    chi_b = SYS
    if all(n_g > 1 for n_g in ns) and all(v > 0 for v in sds):
        sp2 = sum((n_g - 1) * v for n_g, v in zip(ns, sds)) / dfw
        num = dfw * math.log(sp2) - sum((n_g - 1) * math.log(v) for n_g, v in zip(ns, sds))
        den = 1 + (sum(1 / (n_g - 1) for n_g in ns) - 1 / dfw) / (3 * (k - 1))
        chi_b = num / den
        pb = float(_chi2_tail(chi_b, k - 1))
        if not o.get("noanova"):
            out.write(f"\nBartlett's test for equal variances:  chi2({k - 1}) = {chi_b:>8.4f}  Prob>chi2 = {pb:.3f}\n",
                      "text")
    # return list order of Stata 14 (compat 0802)
    s.r = dict(reversed([("N", N), ("mss", ssb), ("df_m", float(dfb)), ("rss", ssw), ("df_r", dfw),
                         ("F", F), ("chi2bart", chi_b), ("df_bart", float(k - 1))]))


def _summary_table(s: "Session", gv, yname: str, groups, mask, y, w, o) -> None:
    """Table of means, standard deviations and frequencies by group (oneway, tabulate and
    tabulate, summarize())."""
    show = [k for k in ("means", "standard", "freq", "obs") if o.get(k)]
    if not show:
        show = ["means", "standard", "freq"]
    for k in ("means", "standard", "freq", "obs"):
        if o.get("no" + k) and k in show:
            show.remove(k)
    heads = {"means": "Mean", "standard": "Std. Dev.", "freq": "Freq.", "obs": "Obs."}
    yvar = s.data.get(yname)
    title = f"Summary of {yvar.label or yname}"
    if yvar.label:
        title = f"Summary of {yvar.label}"
    width = 12 * len(show)
    out = s.output
    rowlab = gv.label or gv.name
    words = rowlab.split()
    lines: list[str] = []
    cur = ""
    for wd in words:
        if cur and len(cur) + 1 + len(wd) > 11:
            lines.append(cur)
            cur = wd
        else:
            cur = (cur + " " + wd).strip()
    if cur:
        lines.append(cur)
    lines = [ln[:11] for ln in lines] or [""]
    head_lines = [""] * max(0, 2 - len(lines)) + lines
    out.write("\n", "text")
    tlines = _wrap(title, width)
    nhead = max(len(tlines) + 1, 2, len(lines))
    head_lines = [""] * (nhead - len(lines)) + lines
    for k, ln in enumerate(head_lines):
        right = ""
        ti = k - (nhead - 1 - len(tlines))
        if 0 <= ti < len(tlines):
            pad = width - len(tlines[ti])
            right = (" " * ((pad + 1) // 2) + tlines[ti]).rstrip()
        elif k == nhead - 1:
            right = "".join(f"{heads[c]:>12}" for c in show)
        out.write(f"{ln:>11} |{right}\n", "text")
    out.write("-" * 12 + "+" + "-" * width + "\n", "text")
    ww = np.ones(len(y)) if w is None else w

    def cells(sel):
        x, wx = y[sel], ww[sel]
        n = float(wx.sum())
        m = float((wx * x).sum() / n) if n else SYS
        sd = float(math.sqrt((wx * (x - m) ** 2).sum() / (n - 1))) if n > 1 else SYS
        vals = {"means": _g(m), "standard": _g(sd), "freq": f"{n:,.0f}", "obs": f"{int(sel.sum()):,}"}
        return "".join(f"{vals[c]:>12}" for c in show)

    for lab, sel in groups:
        out.write(f"{_abbrev(str(lab), 11):>11} |", "text")
        out.write(cells(sel) + "\n", "result")
    out.write("-" * 12 + "+" + "-" * width + "\n", "text")
    out.write(f"{'Total':>11} |", "text")
    out.write(cells(mask) + "\n", "result")


def _wrap(text: str, width: int) -> list[str]:
    """Wraps the title in lines of up to `width` characters (compat 0802:
    "Summary of" / "price" over a single column)."""
    if len(text) <= width:
        return [text]
    lines, cur = [], ""
    for w in text.split():
        if cur and len(cur) + 1 + len(w) > width:
            lines.append(cur)
            cur = w
        else:
            cur = (cur + " " + w).strip()
    if cur:
        lines.append(cur)
    return lines


def tab_summarize(s: "Session", gv, yname: str, mask: np.ndarray, w, o: dict) -> None:
    """tabulate var1, summarize(var2): one line per value of var1."""
    yv = s.data.get(yname)
    if yv.is_string:
        raise StataError(109, "type mismatch")
    mask = mask & (yv.data < SYS)
    if not gv.is_string and not o.get("missing"):
        mask &= gv.data < SYS
    col, vals, labels = _group_values(s, gv.name, mask)
    if o.get("nolabel"):
        labels = [format_value(float(v), gv.fmt, pad=False).strip() if not isinstance(v, str) else v for v in vals]
    _summary_table(s, gv, yv.name, [(lab, mask & (col == v)) for v, lab in zip(vals, labels)], mask,
                   yv.data.astype(float), w, o)


# ---------------------------------------------------------------------------
# anova
# ---------------------------------------------------------------------------

_TERM = re.compile(r"^(?:(c|i)\.)?([A-Za-z_]\w*)$")


class _Term:
    """A model term: crossed components (a#b) optionally nested in other variables (a|b)."""

    def __init__(self, comps: list[tuple[str, bool]], nest: list[str], seps: list[str] | None = None):
        # seps: the separators between the nesting variables as typed (A|B|C nests A in the cells
        # of B and C; the name keeps the "|")
        # the factors come first: c.x#f is f#x (compat 2018)
        self.comps = sorted(comps, key=lambda c: c[1])
        self.nest, self.seps = nest, seps or ["#"] * max(len(nest) - 1, 0)

    @property
    def name(self) -> str:
        left = "#".join(n for n, _ in self.comps)
        if not self.nest:
            return left
        right = self.nest[0] + "".join(sp + n for sp, n in zip(self.seps, self.nest[1:]))
        return left + "|" + right

    @property
    def variables(self) -> list[str]:
        return [n for n, _ in self.comps] + list(self.nest)

    def key(self):
        return (tuple(sorted(self.comps)), tuple(sorted(self.nest)))


def _parse_terms(s: "Session", text: str, continuous: set[str]):
    """Segments of terms separated by "/" (error terms). Each term: _Term."""
    segments: list[list[_Term]] = [[]]
    seen = set()
    for tok in text.replace("/", " / ").split():
        if tok == "/":
            segments.append([])
            continue
        left, bar, right = tok.partition("|")
        nest = [s.expand_varlist(n)[0] for n in re.split(r"[|#]", right)] if bar else []
        seps = re.findall(r"[|#]", right) if bar else []
        if "##" in left:
            comps = [_comp(s, p_, continuous) for p_ in left.split("##")]
            new = [list(c) for size in range(1, len(comps) + 1) for c in combinations(comps, size)]
        else:
            new = [[_comp(s, p_, continuous) for p_ in left.split("#")]]
        if bar and any(cont for c in new for _, cont in c):
            raise StataError(198, "invalid interaction specification;\n"
                                  "'|' requires a factor variable on each side")
        for c in new:
            term = _Term(c, nest, seps)
            if term.key() not in seen:
                seen.add(term.key())
                segments[-1].append(term)
    return segments


def _comp(s: "Session", tok: str, continuous: set[str]) -> tuple[str, bool]:
    m = _TERM.match(tok.strip())
    if not m:
        raise StataError(198, f"{tok} invalid term")   # VERIFY
    prefix, name = m.group(1), m.group(2)
    name = s.expand_varlist(name)[0]
    return name, (prefix == "c" or name in continuous)


def _effect_columns(x: np.ndarray, levels: list, reference: bool = False) -> np.ndarray:
    """Deviation coding: k-1 columns, the last category = -1. With `reference`, the indicators
    of the levels after the first, as in regress."""
    if reference:
        return (x[:, None] == np.array(levels[1:])).astype(float)
    k = len(levels)
    cols = np.zeros((len(x), max(k - 1, 0)))
    for j, lv in enumerate(levels[:-1]):
        cols[:, j] = (x == lv).astype(float)
    if k > 1:
        cols[x == levels[-1], :] = -1.0
    return cols


def _crossed(comps, data: dict, rows: np.ndarray, reference: bool = False) -> np.ndarray:
    out = np.ones((len(rows), 1))
    for name, cont in comps:
        x = data[name][0][rows]
        m_ = x[:, None] if cont else _effect_columns(x, sorted(set(x.tolist())), reference)
        out = np.einsum("ij,ik->ijk", out, m_).reshape(len(out), -1)
    return out


def _subsets(items: list) -> list[tuple]:
    return [c for size in range(len(items) + 1) for c in combinations(items, size)]


def _term_matrices(terms: list[_Term], data: dict, sequential: bool = False) -> list[np.ndarray]:
    """Columns of each term. The cells of a term split into one effect per subset of its factors
    (g#f: constant, g, f and g by f), and each effect of the model belongs to a single term: the
    one with the fewest variables that contains it or, among equals, the first (compat 2018).
    So g#f has only the g by f effect after g and f, but all of them when it enters alone.
    The sequential SS use the coding of regress, which matters when g#f comes before g and f.

    VERIFY: when two terms share an effect and neither contains the other (g#f g#h without g),
    the df match Stata, but its partial SS follow the column that its regress omits as collinear,
    which drop_collinear does not reproduce."""
    n = len(next(iter(data.values()))[0])
    owned = {((), ())}          # the constant
    out: list[np.ndarray] = [np.zeros((n, 0))] * len(terms)
    for k in sorted(range(len(terms)), key=lambda k: len(terms[k].variables)):
        t = terms[k]
        cont = [c for c in t.comps if c[1]]
        # a|b: the effects of a are coded within the cells of b, and only those of b are split
        split = [(v, False) for v in t.nest] if t.nest else [c for c in t.comps if not c[1]]
        blocks = [_nested_matrix(t, data, sequential)] if t.nest else []
        for sub in _subsets(split):
            if _effect_key(sub, cont) not in owned:
                blocks.append(_crossed(list(sub) + cont, data, np.arange(n), sequential))
        factors = [(v, False) for v in t.variables if (v, True) not in cont]
        owned |= {_effect_key(sub, cont) for sub in _subsets(factors)}
        out[k] = np.column_stack([np.zeros((n, 0))] + blocks)
    return out


def _effect_key(factors, cont) -> tuple:
    return tuple(sorted(n for n, _ in factors)), tuple(sorted(n for n, _ in cont))


def _nested_matrix(t: _Term, data: dict, reference: bool) -> np.ndarray:
    # the coding of the components is built within each cell of the nesting variables, so the
    # term does not repeat their effects
    cells = _cells(data, t.nest)
    n = len(cells)
    blocks = []
    for c in np.unique(cells):
        rows = np.flatnonzero(cells == c)
        sub = _crossed(t.comps, data, rows, reference)
        full = np.zeros((n, sub.shape[1]))
        full[rows] = sub
        blocks.append(full)
    return np.column_stack(blocks)


def _rss(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> tuple[float, int]:
    sw = np.sqrt(w)
    Xw, yw = X * sw[:, None], y * sw
    beta, *_ = np.linalg.lstsq(Xw, yw, rcond=None)
    r = yw - Xw @ beta
    return float(r @ r), int(np.linalg.matrix_rank(Xw))


def _refuse_old_options(s: "Session", o: dict) -> None:
    """continuous(), category() and class() exist only under version control (compat 2020)."""
    for name, kind in (("continuous", "c. factor variable operator on your continuous"),
                       ("category", "i. factor variable operator on your categorical"),
                       ("class", "i. factor variable operator on your categorical")):
        if name in o and s.version >= 11:
            opt = f"{name}({o[name]})" if isinstance(o[name], str) else name
            raise StataError(198, f"option {opt} not allowed\n    Option {opt} only allowed under version "
                                  f"control with version < 11.  Or, use the {kind} variables.")


def _row(out, label, ss, df, ms, F=None, pv=None) -> None:
    out.write(f"{_abbrev(label, 24) if len(label) > 24 else label:>24} |", "text")
    tail = f" {_g(ss):>10}{df:>11.0f}{_g(ms):>12}"
    if F is not None:
        tail += f"{F:>10.2f}{pv:>8.4f}" if F < SYS else f"{'.':>10}{'.':>8}"
    out.write(tail + "\n", "result")


def cmd_anova(s: "Session", args: str) -> None:
    from ..commands._util import touse
    from ..commands.summarize import weights
    p = parse_standard(args)
    o = match_options(p.options, {"partial": 4, "sequential": 3, "continuous": 4, "repeated": 6,
                                  "noconstant": 4, "dropemptycells": 4, "category": 3, "class": 5,
                                  "bse": 3, "bseunit": 4, "grouping": 3})
    _refuse_old_options(s, o)
    sequential = bool(o.get("sequential"))
    body = p.varlist.replace("/", " / ")
    words = body.split()
    if len(words) < 2:
        raise StataError(102, "too few variables specified")
    dep = s.expand_varlist(words[0])[0]
    continuous = set(s.expand_varlist(o["continuous"])) if isinstance(o.get("continuous"), str) else set()
    segments = _parse_terms(s, " ".join(words[1:]), continuous)
    terms = [t_ for seg in segments for t_ in seg]
    if not terms:
        raise StataError(102, "too few variables specified")
    allvars = sorted({n for t_ in terms for n in t_.variables})
    mask = touse(s, p)
    yv = s.data.get(dep)
    mask &= yv.data < SYS
    for n in allvars:
        v = s.data.get(n)
        if v.is_string:
            raise StataError(109, "type mismatch")
        mask &= v.data < SYS
    w, wtype, mask = weights(s, p, mask, ("aweight", "fweight"))
    y = yv.data[mask].astype(float)
    ww = np.ones(len(y)) if w is None else w[mask].astype(float)
    if wtype == "aweight":
        ww = ww * len(ww) / ww.sum()
    data = {}
    for n in allvars:
        x = s.data.get(n).data[mask].astype(float)
        data[n] = (x, sorted(set(x.tolist())))
    blocks = _term_matrices(terms, data, sequential)
    one = np.ones((len(y), 1))
    Xfull = np.column_stack([one] + blocks)
    rss, rank = _rss(Xfull, y, ww)
    N = float(ww.sum())
    ybar = float((ww * y).sum() / N)
    tss = float((ww * (y - ybar) ** 2).sum())
    mss = tss - rss
    df_m = rank - 1
    df_r = N - rank
    mse = rss / df_r if df_r > 0 else SYS
    ss_df = []
    prev_rss, prev_rank = _rss(one, y, ww)
    for k, t_ in enumerate(terms):
        if sequential:
            r_k, rk_k = _rss(np.column_stack([one] + blocks[:k + 1]), y, ww)
            ss_df.append((prev_rss - r_k, rk_k - prev_rank))
            prev_rss, prev_rank = r_k, rk_k
        else:
            Xr = np.column_stack([one] + [b for j, b in enumerate(blocks) if j != k])
            rss_k, rank_k = _rss(Xr, y, ww)
            ss_df.append((rss_k - rss, rank - rank_k))
    index = {id(t_): k for k, t_ in enumerate(terms)}

    def ms_of(k):
        ss, df = ss_df[k]
        return ss / df if df > 0 else SYS

    def test(k, err_ms, err_df):
        ss, df = ss_df[k]
        ms = ms_of(k)
        F = ms / err_ms if df > 0 and err_ms < SYS and err_ms > 0 else SYS
        pv = float(st.f.sf(F, df, err_df)) if F < SYS else SYS
        return F, pv

    # groups: terms of segment i tested against the first term of segment i+1 (or the residual
    # when that segment is empty: a trailing "/"); the last segment against the residual
    groups = []
    tested_against = {}
    for i, seg in enumerate(segments):
        rest = seg if i == 0 else seg[1:]
        if i + 1 < len(segments):
            nxt = segments[i + 1]
            err = nxt[0] if nxt else None
            members = seg
            groups.append((members, err))
            for t_ in members:
                tested_against[index[id(t_)]] = None if err is None else index[id(err)]
        else:
            groups.append((rest, None))
            for t_ in rest:
                tested_against[index[id(t_)]] = None
    rows = []
    for k, t_ in enumerate(terms):
        e = tested_against.get(k, "none")
        if e == "none":
            F, pv = SYS, SYS
        elif e is None:
            F, pv = test(k, mse, df_r)
        else:
            F, pv = test(k, ms_of(e), ss_df[e][1])
        ss, df = ss_df[k]
        rows.append((t_.name, ss, df, ms_of(k), F, pv))
    F_m = (mss / df_m) / mse if df_m > 0 and mse < SYS and mse > 0 else SYS
    p_m = float(st.f.sf(F_m, df_m, df_r)) if F_m < SYS else SYS
    r2 = mss / tss if tss > 0 else SYS
    r2a = 1 - (1 - r2) * (N - 1) / df_r if df_r > 0 and r2 < SYS else SYS
    rmse = math.sqrt(mse) if mse < SYS else SYS

    # e(b) and e(V): regress with the same terms (factors with i.; a|b as i.a#i.b)
    def fv(t_):
        parts = [("c." if c else "i.") + n for n, c in t_.comps] + ["i." + n for n in t_.nest]
        return "#".join(parts)
    rhs = " ".join(fv(t_) for t_ in terms)
    wtxt = f" [{wtype}={p.weight[1]}]" if p.weight else ""
    cond = f" if {p.if_}" if p.if_ else ""
    rng = f" in {p.in_}" if p.in_ else ""
    with s.output.quietly():
        s.interp._execute_expanded(f"regress {dep} {rhs}{wtxt}{cond}{rng}")

    out = s.output
    out.write("\n", "text")
    out.write(" " * 25 + "Number of obs = ", "text")
    out.write(f"{N:>10,.0f}", "result")
    out.write("    R-squared     = ", "text")
    out.write(f"{r2:>7.4f}\n", "result")
    out.write(" " * 25 + "Root MSE      = ", "text")
    out.write(f"{_g(rmse, '%8.0g'):>10}", "result")
    out.write("    Adj R-squared = ", "text")
    out.write(f"{r2a:>7.4f}\n", "result")
    head = "   Seq. SS" if sequential else "Partial SS"
    out.write("\n" + f"{'Source':>24} | {head}         df         MS        F    Prob>F\n", "text")
    longest = max([len(r[0]) for r in rows] + [10])
    dash = max(11, longest + 1)
    sep = " " * (25 - dash) + "-" * dash + "+" + "-" * 52 + "\n"
    out.write(sep, "text")

    def line(*cells):
        _row(out, *cells)

    line("Model", mss, df_m, mss / df_m if df_m else SYS, F_m, p_m)
    out.write(f"{'':>24} |\n", "text")
    after_sep = False
    for gi, (members, err) in enumerate(groups):
        last = gi == len(groups) - 1
        for t_ in members:
            name, ss, df, ms, F, pv = rows[index[id(t_)]]
            line(name, ss, df, ms, F, pv)
            after_sep = False
        if err is not None:
            k = index[id(err)]
            line(err.name, ss_df[k][0], ss_df[k][1], ms_of(k))
            out.write(sep, "text")
            after_sep = True
        elif not last and any(m for m, _ in groups[gi + 1:]):
            out.write(f"{'':>24} |\n", "text")
            line("Residual", rss, df_r, mse)
            out.write(sep, "text")
            after_sep = True
    if not after_sep:
        out.write(f"{'':>24} |\n", "text")
    line("Residual", rss, df_r, mse)
    out.write(sep, "text")
    line("Total", tss, N - 1, tss / (N - 1))

    repeated = []
    if isinstance(o.get("repeated"), str):
        repeated = s.expand_varlist(o["repeated"])
        _repeated(s, o, terms, ss_df, data, y, ww, repeated, tested_against, index, rss, df_r)

    # e() of anova in Stata 14, in ereturn list order (compat 0802)
    e0 = dict(s.e)
    seen: list[str] = []
    for t_ in terms:
        for n_ in t_.variables:
            if n_ not in seen:
                seen.append(n_)
    extra = getattr(s, "_anova_extra", {})
    s._anova_extra = {}
    scalars = [("N", N), ("df_m", float(df_m)), ("df_r", float(df_r)), ("F", F_m), ("r2", r2),
               ("rmse", rmse), ("mss", mss), ("rss", rss), ("r2_a", r2a), ("ll", e0.get("ll", SYS)),
               ("ll_0", e0.get("ll_0", SYS))]
    scalars += [(k_, v) for k_, v in extra.items() if not k_.startswith("_")]
    scalars.append(("rank", e0.get("rank", SYS)))
    for k, (name, ss, df, ms, F, pv) in enumerate(rows, start=1):
        trio = [(f"ss_{k}", ss), (f"df_{k}", float(df)), (f"F_{k}", F)]
        # the tests of the repeated variables are stored again, in reverse (compat 0805)
        if set(terms[k - 1].variables) & set(repeated):
            trio.reverse()
        scalars += trio
        e = tested_against.get(k - 1)
        if isinstance(e, int):     # VERIFY: names of the error-term results
            scalars += [(f"ssdenom_{k}", ss_df[e][0]), (f"dfdenom_{k}", float(ss_df[e][1]))]
    macros = [("cmdline", f"anova {args.strip()}"), ("depvar", dep), ("cmd", "anova"),
              ("varnames", " ".join(seen)), ("estat_cmd", "anova_estat")]
    macros += [(f"term_{k}", rows[k - 1][0]) for k in range(len(rows), 0, -1)]
    macros.append(("sstype", "sequential" if sequential else "partial"))
    if repeated:
        macros.append(("repvars", " ".join(repeated)))
        macros += [(f"repvar{i}", v) for i, v in enumerate(extra.get("_repvar", []), start=1)]
    macros += [("properties", "b V"),
               ("predict", "regres_p"), ("model", "ols")]
    e: dict = {}
    for k_, v in reversed(macros):
        e[k_] = v
    for k_, v in reversed(scalars):
        e[k_] = float(v)
    if "_Srep" in extra:
        from ..commands.matrix import Matrix
        nm = [str(i) for i in range(1, len(extra["_Srep"]) + 1)]   # VERIFY: row and column names
        e["Srep"] = Matrix(np.asarray(extra["_Srep"], float), nm, nm)
    for k_ in ("V", "b"):
        if k_ in e0:
            e[k_] = e0[k_]
    s.e = e
    est = getattr(s, "_estimates", None)
    if est is not None:
        est.cmd = "anova"
        est.extra["anova"] = {"terms": terms, "data": data, "y": y, "w": ww, "rss": rss, "df_r": df_r,
                              "blocks": _term_matrices(terms, data) if sequential else blocks,
                              "ref_blocks": blocks if sequential else _term_matrices(terms, data, True)}
        _nested_names(s, est, terms)


def _nested_names(s: "Session", est, terms: list[_Term]) -> None:
    """The names of a|b in e(b) and in the table of regress: 2.a|1.b, and 2.a|1.b#1.c for
    a|b|c (compat 2020)."""
    nested = {tuple(t_.variables): len(t_.comps) for t_ in terms if t_.nest}

    def renamed(name: str) -> str:
        parts = name.split("#")
        k = nested.get(tuple(p_.rpartition(".")[2] for p_ in parts))
        return name if k is None else "#".join(parts[:k]) + "|" + "#".join(parts[k:])

    if not nested:
        return
    est.names = [renamed(n) for n in est.names]
    for row in est.rows:
        row.label, row.name = renamed(row.label), renamed(row.name)
    s.e["b"].colnames = list(est.names)
    s.e["V"].rownames, s.e["V"].colnames = list(est.names), list(est.names)


# ---------------------------------------------------------------------------
# test after anova ([R] anova postestimation)
# ---------------------------------------------------------------------------

def test_after_anova(s: "Session", est, args: str) -> bool:
    """test term [term ...] [/ term [term ...]], test, showorder and test, test(matname).
    False when the command is one of the usual tests of coefficients."""
    head, _, opts = args.partition(",")
    m = est.extra["anova"]
    if opts.strip():
        if re.match(r"\s*symb", opts) or not head.strip() and re.search(r"\b(mtest|matvlc)\b", opts) \
                and re.search(r"\btest\(", opts):
            raise StataError(198, f"option {opts.strip()} is not available yet in test after anova")   # OpenDTA
        if head.strip():
            return False
        o = match_options(opts, {"showorder": 5, "test": 4})
        if len(o) > 1:
            raise StataError(198, "option showorder not allowed")
        if "showorder" in o:
            from ..commands.mvtests import _design_order
            s.output.write("\n Order of columns in the design matrix\n", "text")
            for i, lab in enumerate(_design_order(m["terms"], m["data"]), start=1):
                s.output.write(f"{i:>7}: {lab}\n", "text")
        elif isinstance(o["test"], str):
            _test_matrix(s, est, o["test"].strip())
        else:
            raise StataError(198, "option test not allowed")
        return True
    if not head.strip() or "=" in head:
        return False
    sides = [[_model_term(s, m["terms"], tok) for tok in side.split()] for side in head.split("/")]
    if len(sides) == 1 and None in sides[0]:
        return False
    if len(sides) > 2 or not all(sides):
        raise StataError(198, "invalid syntax")
    if any(None in side for side in sides):
        raise StataError(147, "term not in model")
    _test_terms(s, m, sides)
    return True


def _model_term(s: "Session", terms: list[_Term], tok: str) -> int | None:
    """Position in the model of a term as typed; the order of the variables does not matter, and
    g#h also finds h|g. A continuous variable needs its c. (compat 2020)."""
    try:
        key = sorted(_comp(s, p_, set()) for p_ in re.split(r"[|#]", tok))
    except StataError:
        return None
    for k, t_ in enumerate(terms):
        if sorted(t_.comps + [(v, False) for v in t_.nest]) == key:
            return k
    return None


def joint_ss(blocks: list[np.ndarray], tested: list[int], y: np.ndarray, w: np.ndarray) -> tuple[float, int]:
    """Partial SS and df of several terms together: the projection of y on their columns, net of
    the other terms (more exact than the difference of two residual SS)."""
    sw = np.sqrt(w)[:, None]
    rest = np.column_stack([sw] + [b * sw for k, b in enumerate(blocks) if k not in tested])
    cols = np.column_stack([blocks[k] * sw for k in sorted(set(tested))])
    u, d, _ = np.linalg.svd(rest, full_matrices=False)
    u = u[:, d > d[0] * 1e-10]
    net = cols - u @ (u.T @ cols)
    net -= u @ (u.T @ net)
    v, d, _ = np.linalg.svd(net, full_matrices=False)
    v = v[:, d > np.linalg.norm(cols) * 1e-10]
    return float(np.sum((v.T @ (y * sw[:, 0])) ** 2)), v.shape[1]


def _hypothesis(m: dict, tested: list[int]) -> tuple[float, int]:
    """SS and df of the terms: one term is its partial SS. Several leave the model together, in
    the coding of regress except for the interactions that contain all their variables and
    others, which keep the sum-to-zero coding (from the output of test, symbolic; compat 2020)."""
    blocks = m["blocks"]
    if len(set(tested)) > 1:
        used = {v for k in tested for v in m["terms"][k].variables}
        blocks = [b if used < set(t_.variables) else r
                  for t_, b, r in zip(m["terms"], blocks, m["ref_blocks"])]
    return joint_ss(blocks, tested, m["y"], m["w"])


def _label_lines(terms: list[_Term], width: int = 24) -> list[str]:
    """The terms as the Source column of test shows them: variables cut to 11 characters, lines
    of up to 24 that break after a #, a | or a space (compat 2020)."""
    label = " ".join(re.sub(r"[^#|]+", lambda v: _abbrev(v.group(), 11), t_.name) for t_ in terms)
    lines = [""]
    for piece in re.findall(r"[^#| ]+[#| ]?", label):
        if lines[-1] and len(lines[-1]) + len(piece) > width:
            lines.append("")
        lines[-1] += piece
    return [ln.rstrip() for ln in lines]


def _test_terms(s: "Session", m: dict, sides: list[list[int]]) -> None:
    ss, df = _hypothesis(m, sides[0])
    ess, edf, err = m["rss"], m["df_r"], ["Residual"]
    if len(sides) == 2:
        ess, edf = _hypothesis(m, sides[1])
        err = _label_lines([m["terms"][k] for k in sides[1]])
    label = _label_lines([m["terms"][k] for k in sides[0]])
    ms, ems = ss / df if df > 0 else SYS, ess / edf if edf > 0 else SYS
    F = ms / ems if ms < SYS and 0 < ems < SYS else SYS
    p = float(st.f.sf(F, df, edf)) if F < SYS else SYS
    out = s.output
    dash = max(11, *(len(ln) + 1 for ln in label + err))
    out.write(f"\n{'Source':>24} | Partial SS         df         MS        F    Prob>F\n", "text")
    out.write(" " * (25 - dash) + "-" * dash + "+" + "-" * 52 + "\n", "text")
    for lines, cells in ((label, (ss, df, ms, F, p)), (err, (ess, edf, ems))):
        for ln in lines[:-1]:
            out.write(f"{ln:>24} |\n", "text")
        _row(out, lines[-1], *cells)
    s.r = {"F": F, "df_r": float(edf), "rss": ess, "df": float(df), "ss": ss}


def _test_matrix(s: "Session", est, name: str) -> None:
    from ..commands.matrix import get_matrix
    from .postest import _wald
    A = get_matrix(s, name).data
    if A.shape[1] != len(est.b):
        raise StataError(503, "conformability error")
    _wald(s, est, [({j: float(v) for j, v in enumerate(row) if v}, 0.0) for row in A])
    s.output.write("\n", "text")


def _cells(data: dict, names: list[str]) -> np.ndarray:
    n = len(next(iter(data.values()))[0])
    ids = np.zeros(n, dtype=np.int64)
    for v in names:
        ids = ids * (len(data[v][1]) + 1) + np.searchsorted(data[v][1], data[v][0])
    return np.unique(ids, return_inverse=True)[1]


def _repeated(s, o, terms, ss_df, data, y, w, repeated, tested_against, index, rss, df_r) -> None:
    """repeated(): Huynh-Feldt, Greenhouse-Geisser and Box's conservative corrections of the
    tests of the repeated variables ([R] anova, "Repeated-measures ANOVA"). The covariance of
    the repeated measures is computed on the subject (between-subjects error unit) by level
    matrix, pooled within the between-subjects groups (VERIFY: details for designs with more
    than one repeated variable)."""
    out = s.output
    # between-subjects error term: given by bse(), or the term without repeated variables that,
    # together with them, identifies the observations with the fewest levels
    bse = None
    if isinstance(o.get("bse"), str):
        want = o["bse"].strip().replace(" ", "")
        bse = next((t_ for t_ in terms if t_.name == want), None)
        if bse is None:
            raise StataError(198, f"bse({o['bse']}) not a term in the model")   # VERIFY
    else:
        best = None
        for t_ in terms:
            if set(t_.variables) & set(repeated) or any(c for _, c in t_.comps):
                continue
            ids = _cells(data, t_.variables + repeated)
            if len(np.unique(ids)) != len(ids):
                continue
            nlev = len(np.unique(_cells(data, t_.variables)))
            if best is None or nlev < best[0]:
                best = (nlev, t_)
        if best is None:
            raise StataError(421, "could not determine between-subjects error term; use bse() "
                                  "option")   # VERIFY
        bse = best[1]
    unit_var = (s.expand_varlist(o["bseunit"])[0] if isinstance(o.get("bseunit"), str)
                else bse.comps[0][0])
    unit = _cells(data, bse.variables)
    nunits = int(unit.max()) + 1
    k_bse = index[id(bse)]
    out.write(f"\nBetween-subjects error term:  {bse.name}\n", "text")
    out.write(f"{'Levels:':>28}  ", "text")
    out.write(f"{nunits:<10}", "result")
    out.write(f"({ss_df[k_bse][1]:.0f} df)\n", "text")
    out.write(f"{'Lowest b.s.e. variable:':>28}  {unit_var}\n", "text")
    # between-subjects groups: model variables constant within each subject
    if isinstance(o.get("grouping"), str):
        gvars = s.expand_varlist(o["grouping"])
    else:
        gvars = []
        for v in sorted({n for t_ in terms for n in t_.variables}):
            if v in repeated or v == unit_var:
                continue
            x = data[v][0]
            if all(len(set(x[unit == u].tolist())) == 1 for u in range(nunits)):
                gvars.append(v)
    if gvars:
        out.write(f"{'Covariance pooled over:':>28}  {' '.join(gvars):<10}(for repeated variable)\n",
                  "text")
    group = _cells(data, gvars) if gvars else np.zeros(len(y), dtype=np.int64)
    extra = {"_repvar": []}
    for r_i, rv in enumerate(repeated, start=1):
        levels = data[rv][1]
        kl = len(levels)
        lev = np.searchsorted(levels, data[rv][0])
        Y = np.full((nunits, kl), np.nan)
        sums = np.zeros((nunits, kl))
        cnt = np.zeros((nunits, kl))
        np.add.at(sums, (unit, lev), w * y)
        np.add.at(cnt, (unit, lev), w)
        with np.errstate(invalid="ignore", divide="ignore"):
            Y = sums / cnt
        ok = ~np.isnan(Y).any(axis=1)
        ug = np.zeros(nunits, dtype=np.int64)
        ug[unit] = group
        Yc = Y[ok]
        gg = ug[ok]
        D = np.zeros_like(Yc)
        for gcode in np.unique(gg):
            m_ = gg == gcode
            D[m_] = Yc[m_] - Yc[m_].mean(axis=0)
        n_sub, n_grp = int(ok.sum()), len(np.unique(gg))
        S_ = D.T @ D / max(n_sub - n_grp, 1)
        # orthonormal contrasts orthogonal to the constant
        C = np.linalg.qr(np.column_stack([np.ones(kl), np.eye(kl)[:, :kl - 1]]))[0][:, 1:].T
        Mx = C @ S_ @ C.T
        km1 = kl - 1
        gg_eps = float(np.trace(Mx) ** 2 / (km1 * np.trace(Mx @ Mx))) if km1 > 0 else 1.0
        hf = (n_sub * km1 * gg_eps - 2) / (km1 * (n_sub - n_grp - km1 * gg_eps))
        box = 1 / km1 if km1 > 0 else 1.0
        out.write(f"\nRepeated variable: {rv}\n", "text")
        pad = " " * 42
        out.write(f"{pad}Huynh-Feldt epsilon        = ", "text")
        out.write(f"{hf:7.4f}\n", "result")
        if hf > 1:
            out.write(f"{pad}*Huynh-Feldt epsilon reset to 1.0000\n", "text")
        hf_used = min(hf, 1.0)
        out.write(f"{pad}Greenhouse-Geisser epsilon = ", "text")
        out.write(f"{gg_eps:7.4f}\n", "result")
        out.write(f"{pad}Box's conservative epsilon = ", "text")
        out.write(f"{box:7.4f}\n", "result")
        out.write("\n" + " " * 44 + "------------ Prob > F ------------\n", "text")
        out.write(f"{'Source':>24} |     df      F    Regular    H-F      G-G      Box\n", "text")
        sep = " " * 14 + "-" * 11 + "+" + "-" * 52 + "\n"
        out.write(sep, "text")
        shown_err = set()
        for k, t_ in enumerate(terms):
            if rv not in t_.variables:
                continue
            ss, df = ss_df[k]
            e = tested_against.get(k)
            if isinstance(e, int):
                ems, edf, ename = ss_df[e][0] / ss_df[e][1], ss_df[e][1], terms[e].name
            else:
                ems, edf, ename = rss / df_r, df_r, "Residual"
            F = (ss / df) / ems if df > 0 and ems > 0 else SYS
            ps = [float(st.f.sf(F, df * eps, edf * eps)) if F < SYS else SYS
                  for eps in (1.0, hf_used, gg_eps, box)]
            out.write(f"{t_.name:>24} |", "text")
            out.write(f"{df:>7.0f}{F:>9.2f}" + "".join(f"{x:>9.4f}" for x in ps) + "\n", "result")
            shown_err.add((ename, edf))
        for ename, edf in shown_err:
            out.write(f"{ename:>24} |", "text")
            out.write(f"{edf:>7.0f}\n", "result")
        out.write(" " * 14 + "-" * 64 + "\n", "text")
        # Stata 14 (compat 0805): box#, gg#, hf# (not reset to 1), the error unit, Srep
        extra[f"box{r_i}"] = box
        extra[f"gg{r_i}"] = gg_eps
        extra[f"hf{r_i}"] = hf
        extra["_repvar"].append(rv)
        extra["_Srep"] = S_
    extra["N_bse"] = float(nunits)
    extra["df_bse"] = float(ss_df[k_bse][1])
    s._anova_extra = extra
