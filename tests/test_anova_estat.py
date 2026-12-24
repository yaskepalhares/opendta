"""Phase 8: oneway, anova, tabulate summarize() and estat, checked against independent
computations (scipy and numpy)."""

import math

import numpy as np
import pytest
from scipy import stats as st

DATA = """clear
set seed 802
set obs 90
gen g = mod(_n, 3) + 1
gen h = _n > 40
gen x = rnormal(5, 2)
gen y = 2 + .5*x + g + h*(g == 2) + rnormal()
gen d = y > 6
"""


def _col(run, name):
    return run.session.data.get(name).data.astype(float)


def test_oneway_matches_f_oneway(run):
    run(DATA)
    out = run("oneway y g")
    assert "Analysis of Variance" in out
    assert "Bartlett's test for equal variances" in out
    y, g = _col(run, "y"), _col(run, "g")
    F, p = st.f_oneway(*[y[g == k] for k in (1, 2, 3)])
    assert run.session.r["F"] == pytest.approx(F, rel=1e-10)
    stat, _ = st.bartlett(*[y[g == k] for k in (1, 2, 3)])
    assert run.session.r["chi2bart"] == pytest.approx(stat, rel=1e-10)


def test_tabulate_summarize(run):
    run(DATA)
    out = run("tabulate g, summarize(y)")
    assert "Summary of y" in out
    y, g = _col(run, "y"), _col(run, "g")
    assert f"{y[g == 1].mean():.6f}"[:8] in out.replace(" ", "")


def _partial_ss(y, X_full, X_red):
    def rss(X):
        b, *_ = np.linalg.lstsq(X, y, rcond=None)
        r = y - X @ b
        return r @ r
    return rss(X_red) - rss(X_full)


def test_anova_partial_ss_interaction(run):
    run(DATA)
    run("anova y g##h")
    e = run.session.e
    y, g, h = _col(run, "y"), _col(run, "g"), _col(run, "h")
    # deviation coding, independent of the implementation
    G = np.column_stack([(g == 1) * 1.0 - (g == 3), (g == 2) * 1.0 - (g == 3)])
    H = ((h == 0) * 1.0 - (h == 1) * 1.0)[:, None]
    GH = G * H
    one = np.ones((len(y), 1))
    full = np.column_stack([one, G, H, GH])
    assert e["ss_1"] == pytest.approx(_partial_ss(y, full, np.column_stack([one, H, GH])), rel=1e-9)
    assert e["ss_3"] == pytest.approx(_partial_ss(y, full, np.column_stack([one, G, H])), rel=1e-9)
    assert e["df_1"] == 2 and e["df_3"] == 2
    assert e["cmd"] == "anova"
    # the model is the same as regress with factors
    b, *_ = np.linalg.lstsq(full, y, rcond=None)
    r = y - full @ b
    assert e["rss"] == pytest.approx(r @ r, rel=1e-9)


def test_anova_continuous(run):
    run(DATA)
    run("anova y g c.x")
    e = run.session.e
    assert e["term_2"] == "x"
    assert e["df_2"] == 1


def test_estat_ic_and_vce(run):
    run(DATA)
    run("quietly regress y x i.g")
    out = run("estat ic")
    assert "Akaike's information criterion" in out
    S = run.session.r["S"]
    ll = run.session.e["ll"]
    k = run.session.e["rank"]
    assert S.data[0, 4] == pytest.approx(-2 * ll + 2 * k)
    assert S.data[0, 5] == pytest.approx(-2 * ll + math.log(90) * k)
    out = run("estat vce, correlation")
    assert "Correlation matrix of coefficients of regress model" in out
    V = run.session.r["V"].data
    assert V[0, 0] == pytest.approx(1.0)


def test_estat_hettest_default_matches_formula(run):
    run(DATA)
    run("quietly regress y x")
    run("estat hettest")
    y, x = _col(run, "y"), _col(run, "x")
    X = np.column_stack([x, np.ones_like(x)])
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    fit = X @ b
    e = y - fit
    u = e * e / (e @ e / len(y))
    Z = np.column_stack([fit, np.ones_like(x)])
    g, *_ = np.linalg.lstsq(Z, u, rcond=None)
    ess = ((Z @ g - u.mean()) ** 2).sum()
    assert run.session.r["chi2"] == pytest.approx(ess / 2, rel=1e-9)


def test_estat_classification_and_gof(run):
    run(DATA)
    run("quietly logit d x")
    out = run("estat classification")
    assert "Correctly classified" in out
    r = run.session.r
    assert 0 <= r["P_corr"] <= 100
    run("estat gof, group(10)")
    assert run.session.r["df"] == run.session.r["m"] - 2


def test_estat_requires_valid_model(run):
    run(DATA)
    run("quietly logit d x")
    run("capture estat hettest")
    assert run.session.rc == 321


def test_estat_dwatson_matches_formula_and_skips_gaps(run):
    run("clear\nset obs 30\ngen t = _n\ngen x = mod(_n*7, 11)\ngen y = 2 + 0.5*x + sin(_n)")
    run("quietly regress y x")
    run("capture estat dwatson")
    assert run.session.rc == 111
    run("tsset t\ndrop if t == 10\nquietly regress y x")
    out = run("estat dwatson")
    assert "Number of gaps in sample:  1" in out
    assert "Durbin-Watson d-statistic(  2,    29) =" in out
    y, x, t = _col(run, "y"), _col(run, "x"), _col(run, "t")
    X = np.column_stack([x, np.ones_like(x)])
    e = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    adj = np.diff(t) == 1
    dw = (np.diff(e)[adj] ** 2).sum() / (e @ e)
    r = run.session.r
    assert r["dw"] == pytest.approx(dw, rel=1e-10)
    assert (r["N"], r["k"], r["N_gaps"]) == (29, 2, 1)


# the df and the partial SS are those of Stata (compat 2018); g has 3 levels and f has 2
@pytest.mark.parametrize("terms, df", [
    ("g c.x#f", [2, 2]),
    ("c.x#f", [2]),
    ("g c.x c.x#f", [2, 1, 1]),
    ("g f c.x#f", [2, 1, 2]),
    ("g f c.x c.x#f", [2, 1, 1, 1]),
    ("c.x#f c.x", [1, 1]),
    ("g#f", [5]),
    ("g g#f", [2, 3]),
    ("g#f f", [4, 1]),
    ("g f c.x c.x#g#f", [2, 1, 1, 5]),
    ("g|f", [5]),
])
def test_anova_interaction_without_main_effects(run, terms, df):
    run("clear\nset obs 60\ngen g = 1 + mod(_n*7, 3)\ngen f = 1 + mod(int(_n/2), 2)\n"
        "gen x = mod(_n*17, 23)\ngen y = x*f + g + mod(_n*31, 11)")
    run(f"anova y {terms}")
    e = run.session.e
    assert [e[f"df_{k}"] for k in range(1, len(df) + 1)] == df
    assert e["df_m"] == sum(df) == e["rank"] - 1


def test_anova_one_slope_per_level(run):
    run("clear\nset obs 60\ngen g = 1 + mod(_n*7, 3)\ngen f = 1 + mod(int(_n/2), 2)\n"
        "gen x = mod(_n*17, 23)\ngen y = x*f + g + mod(_n*31, 11)")
    out = run("anova y g c.x#f")
    assert "f#x |" in out
    ss, rss = run.session.e["ss_2"], run.session.e["rss"]
    run("quietly regress y i.g i.f#c.x")
    assert run.session.e["rss"] == pytest.approx(rss, rel=1e-10)
    run("quietly regress y i.g")
    assert run.session.e["rss"] - rss == pytest.approx(ss, rel=1e-10)


def test_anova_continuous_in_nested_term_is_an_error(run):
    run("clear\nset obs 20\ngen f = mod(_n, 2)\ngen x = _n\ngen y = mod(_n*7, 5)")
    run("capture anova y f c.x|f")
    assert run.session.rc == 198


OVERLAP = ("clear\nset obs 60\ngen g = 1 + mod(_n*7, 3)\ngen f = 1 + mod(int(_n/2), 2)\n"
           "gen h = 1 + (mod(_n*5, 13) > 6)\ngen x = mod(_n*17, 23)\ngen y = x*f + g + mod(_n*31, 11)")


# regress omits the later of the collinear columns, those of terms with fewer variables going first
# (compat 2019)
@pytest.mark.parametrize("terms, omitted", [
    ("c.x#i.g c.x#i.f", ["2o.f#co.x"]),
    ("c.x#i.f c.x#i.g", ["3o.g#co.x"]),
    ("i.g#i.f i.g#i.h", ["2o.g#2o.h", "3o.g#2o.h"]),
    ("ib2.g#i.f ib2.g#i.h", ["1o.g#2o.h", "3o.g#2o.h"]),
    ("c.x#i.g#i.f c.x#i.h", ["3o.g#2o.f#co.x"]),
])
def test_regress_omits_overlapping_interactions(run, terms, omitted):
    run(OVERLAP)
    run(f"quietly regress y {terms}")
    names = run.session.e["b"].colnames
    assert [n for n in names if "o." in n] == omitted


@pytest.mark.parametrize("terms, k, reduced", [
    ("c.x#g c.x#f", 1, "1.f#c.x"),                  # what regress keeps of the other term
    ("g#f g#h", 1, "1.g#2.h 2.g#1.h 3.g#1.h"),
    ("g#f g#h", 2, "i.g#i.f"),
])
def test_anova_partial_ss_of_overlapping_terms(run, terms, k, reduced):
    run(OVERLAP)
    run(f"quietly anova y {terms}")
    ss, rss = run.session.e[f"ss_{k}"], run.session.e["rss"]
    if k == 1:
        for j, cell in enumerate(reduced.split()):
            conds = [p.split(".") for p in cell.split("#")]
            prod = "*".join(v if lv == "c" else f"({v}=={lv})" for lv, v in conds)
            run(f"gen r{j} = {prod}")
        reduced = " ".join(f"r{j}" for j in range(len(reduced.split())))
    run(f"quietly regress y {reduced}")
    assert run.session.e["rss"] - rss == pytest.approx(ss, rel=1e-9)


def test_anova_main_effect_with_an_empty_cell(run):
    # type III: the difference between the levels of f, averaged over the levels of g seen in both
    run(OVERLAP)
    run("drop if g == 2 & f == 1\nquietly anova y f g g#f")
    e = run.session.e
    assert [e["df_1"], e["df_2"], e["df_3"]] == [1, 2, 1]
    ss, mse = e["ss_1"], e["rss"] / e["df_r"]
    run("quietly regress y i.f i.g i.g#i.f\nlincom 2.f + .5*3.g#2.f")
    assert (run.session.r["estimate"] / run.session.r["se"]) ** 2 * mse == pytest.approx(ss, rel=1e-8)
