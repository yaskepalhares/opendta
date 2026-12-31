"""Mata library ([M-5]): errors, exit and utilities."""

from __future__ import annotations

import math

import numpy as np

from ..core import missing as M
from .libbase import int_arg, lib, real_arg
from .values import SYS, MataError, MataExit, clean, real, string

# ---------------------------------------------------------------------------
# errors and utilities
# ---------------------------------------------------------------------------

@lib("exit", 0, 1)
def _exit(eng, v, r):
    rc = int_arg(v[0]) if v else 0
    raise MataExit(rc)


@lib("_error", 1, 2)
def _error_(eng, v, r):
    if v[0].t == "string":
        raise MataError(3498, v[0].str_scalar())
    rc = int_arg(v[0])
    msg = v[1].str_scalar() if len(v) > 1 else ""
    raise MataError(rc, msg)


@lib("error", 1)
def _error(eng, v, r):
    rc = int_arg(v[0])
    # VERIFY: Mata prints Stata's message for the code
    return real(float(rc))


@lib("assert", 1)
def _assert(eng, v, r):
    if real_arg(v[0]).size == 0 or not np.all(real_arg(v[0]) != 0):
        raise MataError(3498, "assertion is false")
    return None


@lib("args", 0)
def _args(eng, v, r):
    if not eng.argc:
        raise MataError(3000, "args() used outside of a function")   # VERIFY
    return real(float(eng.argc[-1]))


@lib("c", 1)
def _c(eng, v, r):
    val = eng.s.creturn(v[0].str_scalar())
    return string(val) if isinstance(val, str) else real(float(val))


@lib("swap", 2, outs=(0, 1))
def _swap(eng, v, r):
    if r[0] and r[1]:
        a, b = r[0].get(), r[1].get()
        r[0].set(b)
        r[1].set(a)
    return None


@lib("st_isname", 1)
def _isname(eng, v, r):
    from ..core.dataset import NAME_RE, RESERVED
    s = v[0].str_scalar()
    return real(1.0 if NAME_RE.match(s) and s not in RESERVED else 0.0)


@lib("floatround", 1)
def _floatround(eng, v, r):
    return real(clean(np.where(real_arg(v[0]) >= SYS, SYS, real_arg(v[0]).astype(np.float32).astype(np.float64))))


@lib("epsilon", 1)
def _epsilon(eng, v, r):
    return real(np.abs(real_arg(v[0])) * 2.0 ** -52)


@lib("maxdouble", 0)
def _maxdouble(eng, v, r):
    return real(M.MAXDOUBLE)


@lib("mindouble", 0)
def _mindouble(eng, v, r):
    return real(M.MINDOUBLE)


@lib("smallestdouble", 0)
def _smallestdouble(eng, v, r):
    return real(2.0 ** -1022)


@lib("pi", 0)
def _pi(eng, v, r):
    return real(math.pi)


@lib("findfile", 1, 2)
def _findfile(eng, v, r):
    from ..lang.adopath import find_file
    path = v[1].str_scalar().split(";") if len(v) == 2 else None
    hits = find_file(eng.s, v[0].str_scalar(), path=path)
    return string(str(hits[0]) if hits else "")


@lib("fopen", 2)
def _fopen(eng, v, r):
    from pathlib import Path
    name, mode = (a.str_scalar() for a in v)
    if mode != "r":
        raise MataError(3498, "only read mode is supported")
    i = 0
    while i in eng.files:
        i += 1
    try:
        eng.files[i] = Path(name).expanduser().open(encoding="utf-8-sig", errors="replace")
    except FileNotFoundError:
        raise MataError(601, "file not found") from None
    except OSError:
        raise MataError(603, "file could not be opened") from None
    return real(float(i))


@lib("fget", 1)
def _fget(eng, v, r):
    from .values import empty
    f = eng.files.get(int_arg(v[0]))
    if f is None:
        raise MataError(3601, "invalid file handle")
    line = f.readline()
    return string(line.rstrip("\r\n")) if line else empty("string")


@lib("fclose", 1)
def _fclose(eng, v, r):
    f = eng.files.pop(int_arg(v[0]), None)
    if f is None:
        raise MataError(3601, "invalid file handle")
    f.close()
