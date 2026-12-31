"""Interaction between ado scopes, source libraries and posted results."""

import numpy as np


def test_private_ado_helpers(run, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for n in (1, 2):
        (tmp_path / f"estimate{n}.ado").write_text(f"""program estimate{n}
    helper
end
program helper
    mata: shared()
end
mata:
real scalar shared() {{
    return({n})
}}
end
""")
    assert run("estimate1\nestimate2\nestimate1").split() == ["1", "2", "1"]
    assert run.rc == 0
    run("helper")
    assert run.rc == 199
    run("mata: shared()")
    assert run.rc == 3499


def test_caller_and_pending_results(run):
    text = run("""
program inner, sclass
    c_local copy done
    sreturn local b two
end
program outer, rclass
    tokenize x y
    return local copied "`*'"
    inner
    display "`return(copied)' `copy' `s(a)' `s(b)'"
end
program seed, sclass
    sreturn local a one
end
seed
outer
""")
    assert run.rc == 0
    assert text.strip() == "x y done one two"
    assert run.session.r["copied"] == "x y"


def test_source_library_survives_drop_and_clear(run, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    run("""
mata:
struct payload {
    real scalar n
}
real scalar readvalue(struct payload scalar data) {
    return(data.n)
}
real scalar testlib(real scalar x) {
    struct payload scalar data
    data.n = x
    return(readvalue(data))
}
mata mlib create lcheck, replace
mata mlib add lcheck *()
end
mata: mata drop readvalue()
mata: mata mlib index
""")
    assert run.rc == 0
    assert run("mata: testlib(7)").strip() == "7"
    assert run("clear all\nmata: testlib(8)").strip() == "8"
    assert not list(tmp_path.iterdir())


def test_pivoted_householder_solve_and_fullsvd(run):
    out = run(r"""
mata:
A = (1,2\3,4\5,6)
_hqrdp(H=A, tau=., R=., p=.)
z = hqrdmultq1t(H,tau,A*(3\-1))
rank = _solveupper(R,z,.)
beta = z[invorder(p),.]
fullsvd(A,U=.,s=.,Vt=.)
end
""")
    assert run.rc == 0, out
    values = run.session.mata.globals.vars
    assert values["rank"].real_scalar() == 2
    np.testing.assert_allclose(values["beta"].a, [[3], [-1]])
    assert values["U"].a.shape == (3, 3)
    restored = values["U"].a[:, :2] @ np.diag(values["s"].a.ravel()) @ values["Vt"].a
    np.testing.assert_allclose(restored, values["A"].a)


def test_posted_covariance_and_late_degrees_of_freedom(run):
    out = run("""
program fit, eclass
    matrix b = (3, 5)
    matrix colnames b = x _cons
    matrix V = diag((4,1))
    ereturn post b V, depname(y) obs(30)
    ereturn scalar df_r = 8
    ereturn local cmd fit
    _coef_table
end
fit
""")
    assert run.rc == 0, out
    assert run.eval("_b[x]") == 3 and run.eval("_se[x]") == 2
    assert "P>|t|" in out
    assert run.session.e["N"] == 30


def test_matrix_stripes_roundtrip(run):
    out = run("""
matrix b = (3, 4)
matrix colnames b = a:x b:x
matrix v = b'
mata: st_matrixrowstripe("v")
local eq: roweq v, q
display `"`eq'"'
""")
    assert run.rc == 0, out
    assert '"a" "b"' in out
    stripe = run('mata: st_matrixrowstripe("v")')
    assert "a" in stripe and "b" in stripe
