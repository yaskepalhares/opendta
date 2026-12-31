"""Phase 6: svyset and Taylor linearization."""

import numpy as np
import pytest

DATA = """clear
set seed 600
set obs 200
gen estrato = ceil(_n/50)
gen upa = ceil(_n/10)
gen peso = 50 + mod(_n, 7)*10
gen sexo = mod(_n, 2)
gen imc = 22 + 2*sexo + round(runiform()*4, .01)
svyset upa [pweight=peso], strata(estrato)
"""


def _manual_mean_se(y, w, h, u):
    W = w.sum()
    m = (w * y).sum() / W
    z = w * (y - m) / W
    V = 0.0
    for hv in np.unique(h):
        sel = h == hv
        psus = np.unique(u[sel])
        zh = np.array([z[sel & (u == p)].sum() for p in psus])
        nh = len(psus)
        V += nh / (nh - 1) * ((zh - zh.mean()) ** 2).sum()
    return m, np.sqrt(V)


def test_svy_mean_matches_manual_linearization(run):
    run(DATA)
    out = run("svy: mean imc")
    ds = run.session.data
    y, w, h, u = (ds.get(n).data.astype(float) for n in ("imc", "peso", "estrato", "upa"))
    m, se = _manual_mean_se(y, w, h, u)
    b = run.session.e["b"].data[0, 0]
    V = run.session.e["V"].data[0, 0]
    assert b == pytest.approx(m, rel=1e-12)
    assert np.sqrt(V) == pytest.approx(se, rel=1e-10)
    assert "Linearized" in out and "Design df       =         16" in out


def test_subpop_keeps_design(run):
    run(DATA)
    run("svy, subpop(sexo): mean imc")
    assert run.eval("e(N_psu)") == 20 and run.eval("e(df_r)") == 16


def test_svy_regress_point_estimates_are_weighted_ls(run):
    run(DATA)
    run("quietly svy: regress imc sexo")
    ds = run.session.data
    y, w, x = (ds.get(n).data.astype(float) for n in ("imc", "peso", "sexo"))
    X = np.column_stack([x, np.ones_like(x)])
    b = np.linalg.solve((X * w[:, None]).T @ X, X.T @ (w * y))
    assert run.eval("_b[sexo]") == pytest.approx(b[0], rel=1e-10)


def test_requires_svyset(run):
    run("clear\nset obs 5\ngen y = _n")
    out = run("svy: mean y")
    assert "svyset" in out and run.rc == 119


@pytest.mark.parametrize("cmd,dep", [("regress", "imc"), ("logit", "d"), ("probit", "d"),
                                     ("cloglog", "d"), ("poisson", "count")])
def test_svy_rank_check_uses_complete_cases(run, cmd, dep):
    run(DATA + """
gen double x = mod(_n, 13)/10
gen d = mod(_n*3, 11) < 3 + 2*x
gen count = mod(_n, 5) + (x > .6)
replace x = .a if mod(_n, 17) == 0
""")
    fit = f"quietly svy: {cmd} {dep} x"
    with np.errstate(over="raise", invalid="raise"):
        run(fit)
    assert run.rc == 0
    b, se = run.eval("_b[x]"), run.eval("_se[x]")
    assert se > 0 and run.eval("e(N)") == 189
    run("drop if missing(x)\n" + fit)
    assert run.rc == 0
    assert run.eval("_b[x]") == pytest.approx(b)
    assert run.eval("_se[x]") == pytest.approx(se)


def test_svy_rank_and_psus_with_subpopulation(run):
    run(DATA + """
gen domain = upa != 20
gen x = mod(_n, 7)
replace x = . if upa == 1 | !domain
gen twice = 2*x
quietly svy, subpop(domain): regress imc x twice
""")
    assert run.rc == 0
    assert run.eval("e(N)") == 190
    assert run.eval("e(N_sub)") == 180
    assert run.eval("e(N_psu)") == 19
    assert run.eval("e(df_r)") == 15
    assert run.eval("_se[twice]") > 0 and run.eval("_se[x]") == 0
    run("quietly svy, subpop(domain): regress imc x if upa != 20")
    assert run.rc == 0 and run.eval("e(N_psu)") == 18
