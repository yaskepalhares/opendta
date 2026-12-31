"""Mata's st_* functions: reading and writing Stata's data, macros, scalars and
matrices ([M-5] st_data(), st_store(), st_local()...).

st_view() returns a matrix linked to the data: assigning to its elements
(V[i,j] = x, V[.,1] = ...) writes to the dataset, as in Stata. Reading is a
snapshot taken at the time of st_view (in Stata, the view follows the data;
VERIFY changes made to the dataset after st_view).
"""

from __future__ import annotations

import re

import numpy as np

from ..core.dataset import Variable, check_name
from ..core.errors import StataError
from .libbase import lib
from .values import MV, MataError, SYS, conformability, empty, real, string


def _ds(eng):
    return eng.s.data


def _var_names(eng, jv: MV) -> list[str]:
    ds = _ds(eng)
    if jv.t == "string":
        text = " ".join(str(x) for x in jv.a.ravel())
        try:
            return eng.s.expand_varlist(text)
        except StataError:
            raise MataError(3500, "invalid Stata variable name")   # VERIFY
    idx = jv.a.ravel()
    if idx.size == 1 and idx[0] >= SYS:
        return list(ds.names)
    names = []
    for k in idx:
        if k >= SYS or not 1 <= k <= ds.nvars:
            raise MataError(3500, "invalid Stata variable name")
        names.append(ds.vars[int(k) - 1].name)
    return names


def _obs_rows(eng, iv: MV | None, sel: MV | None) -> np.ndarray:
    n = _ds(eng).nobs
    if iv is None or (iv.is_scalar and iv.a[0, 0] >= SYS):
        rows = np.arange(n)
    else:
        a = iv.a
        if iv.t != "real":
            raise MataError(3253, "nonreal found where real required")
        if a.shape[1] == 2 and a.shape[0] >= 1 and a.shape != (2, 1):
            # each row (i1, i2) is a range of observations: st_data((1,3), .) reads from the 1st to
            # the 3rd (observed in Stata 14)
            a = np.where(a >= SYS, np.array([[1.0, float(n)]]), a)
            if np.any(a < 1) or np.any(a > n) or np.any(a[:, 0] > a[:, 1]):
                raise MataError(3301, "subscript invalid")
            rows = np.concatenate([np.arange(int(x) - 1, int(y)) for x, y in a])
            return _select_rows(eng, rows, sel)
        flat = a.ravel()
        if np.any(flat >= SYS) or np.any(flat < 1) or np.any(flat > n):
            raise MataError(3301, "subscript invalid")
        rows = flat.astype(np.int64) - 1
    return _select_rows(eng, rows, sel)


def _select_rows(eng, rows: np.ndarray, sel: MV | None) -> np.ndarray:
    if sel is not None and not (sel.t == "string" and sel.str_scalar() == "") \
            and not (sel.t == "real" and sel.is_scalar and sel.a[0, 0] >= SYS):
        if sel.t == "string":
            var = _ds(eng).get(eng.s.expand_varlist(sel.str_scalar())[0])
        else:
            var = _ds(eng).vars[int(sel.real_scalar()) - 1]
        keep = var.data[rows] != 0
        rows = rows[keep]
    return rows


@lib("st_nobs", 0)
def _st_nobs(eng, v, r):
    return real(float(_ds(eng).nobs))


@lib("st_nvar", 0)
def _st_nvar(eng, v, r):
    return real(float(_ds(eng).nvars))


@lib("st_varindex", 1, 2)
def _st_varindex(eng, v, r):
    ds = _ds(eng)
    out = []
    for nm in " ".join(str(x) for x in v[0].a.ravel()).split():
        try:
            full = eng.s.expand_varlist(nm)[0] if (len(v) > 1 and v[1].real_scalar()) else nm
            out.append(float(ds.index(full) + 1))
        except StataError:
            out.append(SYS)
    return real(np.array(out).reshape(1, -1))


@lib("st_tsrevar", 1)
def _st_tsrevar(eng, v, r):
    from ..commands.varlistcmds import cmd_tsrevar
    saved = eng.s.r
    try:
        cmd_tsrevar(eng.s, " ".join(v[0].a.ravel()))
        return _st_varindex(eng, [string(eng.s.r["varlist"])], r)
    finally:
        eng.s.r = saved


@lib("st_varname", 1)
def _st_varname(eng, v, r):
    ds = _ds(eng)
    idx = v[0].a.ravel()
    arr = np.empty((1, idx.size), dtype=object)
    for k, i in enumerate(idx):
        if i >= SYS or not 1 <= i <= ds.nvars:
            raise MataError(3300, "argument out of range")
        arr[0, k] = ds.vars[int(i) - 1].name
    return MV(arr, "string")


def _data(eng, v, *, strings: bool) -> MV:
    rows = _obs_rows(eng, v[0], v[2] if len(v) > 2 else None)
    names = _var_names(eng, v[1])
    ds = _ds(eng)
    cols = []
    for nm in names:
        var = ds.get(nm)
        if var.is_string != strings:
            if strings:
                raise MataError(3254, "nonstring found where string required")   # VERIFY
            cols.append(np.full(len(rows), SYS))
            continue
        cols.append(np.asarray(var.raw if strings else var.data)[rows])
    if strings:
        out = np.empty((len(rows), len(names)), dtype=object)
        for j, c in enumerate(cols):
            out[:, j] = c
        return MV(out, "string")
    return real(np.column_stack(cols) if cols else np.zeros((len(rows), 0)))


@lib("st_data", 2, 3)
def _st_data(eng, v, r):
    return _data(eng, v, strings=False)


@lib("st_sdata", 2, 3)
def _st_sdata(eng, v, r):
    return _data(eng, v, strings=True)


def _view(eng, v, r, strings: bool) -> None:
    val = _data(eng, v[1:], strings=strings)
    rows = _obs_rows(eng, v[1], v[3] if len(v) > 3 else None)
    val.view = (_var_names(eng, v[2]), rows)
    if r[0] is not None:
        r[0].set(val)


@lib("st_subview", 4, outs=(0,))
def _st_subview(eng, v, r):
    def indices(a, n):
        if a.is_scalar and a.real_scalar() == SYS:
            return np.arange(n)
        if a.t != "real" or np.any((a.a < 1) | (a.a > n)):
            raise MataError(3301, "subscript invalid")
        return a.a.ravel().astype(int) - 1

    base = v[1]
    rows, cols = indices(v[2], base.rows), indices(v[3], base.cols)
    result = MV(base.a[np.ix_(rows, cols)], base.t)
    if base.view is not None:
        names, obs = base.view
        result.view = ([names[i] for i in cols], obs[rows])
    if r[0] is not None:
        r[0].set(result)


@lib("st_view", 3, 4, outs=(0,))
def _st_view(eng, v, r):
    _view(eng, v, r, strings=False)
    return None


@lib("st_sview", 3, 4, outs=(0,))
def _st_sview(eng, v, r):
    _view(eng, v, r, strings=True)
    return None


def write_view(eng, base: MV, cols) -> None:
    """Writes the changed columns of a view to the variables."""
    names, rows = base.view
    ds = _ds(eng)
    for j in sorted(set(int(c) for c in cols)):
        var = ds.get(names[j])
        if var.is_string:
            ds.set_string(var, np.array(base.a[:, j], dtype=object), rows)
        else:
            ds.set_numeric(var, np.asarray(base.a[:, j], dtype=np.float64), rows, promote=False)
    eng.s.notify_state()


def _store(eng, v, *, strings: bool) -> None:
    if len(v) == 4:
        iv, jv, sel, X = v
    else:
        iv, jv, X = v
        sel = None
    rows = _obs_rows(eng, iv, sel)
    names = _var_names(eng, jv)
    ds = _ds(eng)
    data = X.a
    if X.t != ("string" if strings else "real"):
        raise MataError(3250, "type mismatch")
    if data.shape != (len(rows), len(names)):
        if X.is_scalar:
            data = np.broadcast_to(data, (len(rows), len(names)))
        else:
            raise MataError(3200, "conformability error")
    for j, nm in enumerate(names):
        var = ds.get(nm)
        if strings:
            if not var.is_string:
                raise MataError(3250, "type mismatch")
            ds.set_string(var, np.array(data[:, j], dtype=object), rows)
        else:
            if var.is_string:
                raise MataError(3250, "type mismatch")
            ds.set_numeric(var, np.asarray(data[:, j], dtype=np.float64), rows, promote=False)
    eng.s.notify_state()


@lib("st_store", 3, 4)
def _st_store(eng, v, r):
    _store(eng, v, strings=False)
    return None


@lib("st_sstore", 3, 4)
def _st_sstore(eng, v, r):
    _store(eng, v, strings=True)
    return None


@lib("st_addvar", 2, 3)
def _st_addvar(eng, v, r):
    ds = _ds(eng)
    names = " ".join(str(x) for x in v[1].a.ravel()).split()
    types = [str(x) for x in v[0].a.ravel()] if v[0].t == "string" else \
        [f"str{int(x)}" for x in v[0].a.ravel()]
    if len(types) == 1:
        types = types * len(names)
    out = []
    for t, nm in zip(types, names):
        if ds.has(nm):
            raise MataError(3300, f"variable {nm} already defined")   # VERIFY
        try:
            check_name(nm)
        except StataError:
            raise MataError(3300, f"{nm} invalid name")
        if t.startswith("str"):
            ds.add(Variable(nm, t, np.array([""] * ds.nobs, dtype=object)))
        else:
            ds.add(Variable(nm, t, np.full(ds.nobs, SYS)))
        out.append(float(ds.index(nm) + 1))
    eng.s.notify_state()
    return real(np.array(out).reshape(1, -1))


@lib("st_addobs", 1, 2)
def _st_addobs(eng, v, r):
    ds = _ds(eng)
    ds.set_obs(ds.nobs + v[0].int_scalar())
    eng.s.notify_state()
    return None


@lib("st_dropvar", 1)
def _st_dropvar(eng, v, r):
    _ds(eng).drop_vars(_var_names(eng, v[0]))
    eng.s.notify_state()
    return None


@lib("st_keepvar", 1)
def _st_keepvar(eng, v, r):
    keep = set(_var_names(eng, v[0]))
    ds = _ds(eng)
    ds.drop_vars([n for n in ds.names if n not in keep])
    eng.s.notify_state()
    return None


# macros, escalares e matrizes --------------------------------------------

_RESULT = re.compile(r"^([res])\((\w+)\)$")


@lib("st_macroexpand", 1)
def _st_macroexpand(eng, v, r):
    return string(eng.s.expand(v[0].str_scalar()))


@lib("st_local", 1, 2)
def _st_local(eng, v, r):
    name = v[0].str_scalar()
    if len(v) == 1:
        return string(eng.s.macros.get_local(name))
    eng.s.macros.set_local(name, v[1].str_scalar())
    return None


@lib("st_global", 1, 2)
def _st_global(eng, v, r):
    name = v[0].str_scalar()
    m = _RESULT.match(name)
    if m:
        store = {"r": eng.s.r, "e": eng.s.e, "s": eng.s.sret}[m.group(1)]
        if len(v) == 1:
            val = store.get(m.group(2), "")
            return string(val if isinstance(val, str) else "")
        store[m.group(2)] = v[1].str_scalar()
        return None
    if len(v) == 1:
        return string(eng.s.macros.get_global(name))
    eng.s.macros.set_global(name, v[1].str_scalar())
    return None


@lib("st_numscalar", 1, 2)
def _st_numscalar(eng, v, r):
    name = v[0].str_scalar()
    m = _RESULT.match(name)
    store = {"r": eng.s.r, "e": eng.s.e, "s": eng.s.sret}[m.group(1)] if m else eng.s.scalars
    key = m.group(2) if m else name
    if len(v) == 1:
        val = store.get(key)
        if isinstance(val, (int, float)):
            return real(float(val))
        return empty("real", 0, 0)
    if v[1].a.shape == (0, 0):
        store.pop(key, None)
        return None
    store[key] = v[1].real_scalar()
    return None


@lib("st_strscalar", 1, 2)
def _st_strscalar(eng, v, r):
    name = v[0].str_scalar()
    if len(v) == 1:
        val = eng.s.scalars.get(name)
        return string(val) if isinstance(val, str) else empty("string", 0, 0)
    eng.s.scalars[name] = v[1].str_scalar()
    return None


def _matrix_target(eng, name: str):
    from ..commands.matrix import _store
    m = _RESULT.match(name)
    if m:
        return {"r": eng.s.r, "e": eng.s.e, "s": eng.s.sret}[m.group(1)], m.group(2)
    return _store(eng.s), name


@lib("st_matrix", 1, 2)
def _st_matrix(eng, v, r):
    from ..commands.matrix import Matrix
    name = v[0].str_scalar()
    store, key = _matrix_target(eng, name)
    if len(v) == 1:
        mat = store.get(key)
        if not isinstance(mat, Matrix):
            return empty("real", 0, 0)
        return real(mat.data.copy())
    X = v[1]
    if X.t != "real":
        raise MataError(3253, "nonreal found where real required")
    if X.a.size == 0:
        store.pop(key, None)
        return None
    store[key] = Matrix(X.a.copy())
    return None


def _stripe(eng, v, which: str):
    from ..commands.matrix import Matrix
    name = v[0].str_scalar()
    store, key = _matrix_target(eng, name)
    mat = store.get(key)
    if not isinstance(mat, Matrix):
        raise MataError(3499, f"matrix {name} not found")   # VERIFY
    names = mat.rownames if which == "row" else mat.colnames
    if len(v) == 1:
        out = np.empty((len(names), 2), dtype=object)
        for k, nm in enumerate(names):
            eq, _, base = nm.rpartition(":")
            stripe = (mat.roweq if which == "row" else mat.coleq)[k]
            out[k, 0], out[k, 1] = eq or ("" if stripe == "_" else stripe), base
        return MV(out, "string")
    S = v[1]
    if S.t != "string" or S.cols != 2:
        raise MataError(3200, "conformability error")
    if S.rows != len(names):
        raise conformability()
    eqs = [a or "_" for a in S.a[:, 0]]
    new = list(S.a[:, 1])
    if which == "row":
        mat.rownames, mat.roweq = new, eqs
    else:
        mat.colnames, mat.coleq = new, eqs
    return None


@lib("st_matrixrowstripe", 1, 2)
def _st_rowstripe(eng, v, r):
    return _stripe(eng, v, "row")


@lib("st_matrixcolstripe", 1, 2)
def _st_colstripe(eng, v, r):
    return _stripe(eng, v, "col")


@lib("st_sclear", 0)
def _st_sclear(eng, v, r):
    eng.s.sret = {}


@lib("st_rclear", 0)
def _st_rclear(eng, v, r):
    eng.s.r = {}
    return None


@lib("st_eclear", 0)
def _st_eclear(eng, v, r):
    eng.s.e = {}
    return None


# variable attributes ------------------------------------------------------

def _one_var(eng, v):
    names = _var_names(eng, v[0])
    if len(names) != 1:
        raise MataError(3200, "conformability error")
    return _ds(eng).get(names[0])


@lib("st_vartype", 1)
def _st_vartype(eng, v, r):
    return string(_one_var(eng, v).vtype)


@lib("st_varformat", 1, 2)
def _st_varformat(eng, v, r):
    var = _one_var(eng, v)
    if len(v) == 1:
        return string(var.fmt)
    var.fmt = v[1].str_scalar()
    return None


@lib("st_varlabel", 1, 2)
def _st_varlabel(eng, v, r):
    var = _one_var(eng, v)
    if len(v) == 1:
        return string(var.label)
    var.label = v[1].str_scalar()
    return None


@lib("st_varvaluelabel", 1, 2)
def _st_varvaluelabel(eng, v, r):
    var = _one_var(eng, v)
    if len(v) == 1:
        return string(var.value_label)
    var.value_label = v[1].str_scalar()
    return None


@lib("st_isnumvar", 1)
def _st_isnumvar(eng, v, r):
    return real(0.0 if _one_var(eng, v).is_string else 1.0)


@lib("st_isstrvar", 1)
def _st_isstrvar(eng, v, r):
    return real(1.0 if _one_var(eng, v).is_string else 0.0)


@lib("st_tempname", 0, 1)
def _st_tempname(eng, v, r):
    n = v[0].int_scalar() if v else 1
    from ..commands.preserve import _counter, current_scope
    scope = current_scope(eng.s)
    names = [_counter(eng.s) for _ in range(n)]
    scope.tempnames.extend(names)
    arr = np.empty((1, n), dtype=object)
    for k, nm in enumerate(names):
        arr[0, k] = nm
    return MV(arr, "string")


# running Stata commands --------------------------------------------------

@lib("stata", 1, 3)
def _stata(eng, v, r):
    cmd = v[0].str_scalar()
    quiet = len(v) > 1 and v[1] is not None and v[1].real_scalar() != 0
    rc = _run_stata(eng, cmd, quiet)
    if rc:
        raise MataError(rc, "Stata returned error")    # VERIFY (3598?)
    return None


@lib("_stata", 1, 3)
def _stata_rc(eng, v, r):
    cmd = v[0].str_scalar()
    quiet = len(v) > 1 and v[1] is not None and v[1].real_scalar() != 0
    return real(float(_run_stata(eng, cmd, quiet)))


def _run_stata(eng, cmd: str, quiet: bool) -> int:
    s = eng.s
    out = s.output
    if quiet:
        out.quiet_depth += 1
    try:
        s.interp.execute(cmd)
        return 0
    except StataError as e:
        if not quiet:
            s.report_error(e)
        return e.rc
    finally:
        if quiet:
            out.quiet_depth -= 1
