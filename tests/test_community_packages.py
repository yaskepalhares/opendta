"""Optional integration tests using installed, unmodified community sources.

The reference numbers were obtained with Stata 14 and 17. See docs/testing.md.
"""

import os
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    not os.environ.get("OPENDTA_TEST_SSC"), reason="set OPENDTA_TEST_SSC to a local PLUS directory"
)

SAMPLE = """
clear all
set obs 192
generate id = ceil(_n/6)
generate t = mod(_n-1,6)+1
generate double w = mod(id*t + 7*t,11)/7
generate double z = mod(7*id + 5*t + 3*id*t,19)/6
generate double x = .6*z + mod(3*id + t*t,13)/10
generate double y = 3 + .85*x - .2*w + id/9 + t/4 + mod(7*id*t+5*id+t,17)/10
generate k = mod(5*id+t,7) + floor(1.5*x)
"""


@pytest.fixture
def sample(run, tmp_path, monkeypatch):
    from opendta.lang.adopath import sysdir
    plus = Path(os.environ["OPENDTA_TEST_SSC"]).expanduser().resolve()
    monkeypatch.chdir(tmp_path)
    sysdir(run.session)["PLUS"] = str(plus)
    out = run(SAMPLE)
    assert run.rc == 0, out
    return run


def check_fit(run, command, expected):
    out = run(command)
    assert run.rc == 0, out
    assert run.session.e["N"] == 192
    assert run.session.e["N_clust"] == 32
    actual = [[run.eval(f"_b[{name}]"), run.eval(f"_se[{name}]")] for name in ("x", "w", "_cons")]
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-10)
    return out


def test_absorbed_models_in_one_session(sample):
    # The two packages load different implementations of the same Mata class.
    hdfe = [[.9164058380848, .0548630368699], [-.1888096548477, .1150435193485],
            [6.4237755400663, .1211090337528]]
    ppml = [[.2983424610769, .0652874799298], [-.0660525941420, .0996996130256],
            [1.1389298950348, .1252338289575]]
    options = "x w, absorb(id t) vce(cluster id)"
    check_fit(sample, "reghdfe y " + options, hdfe)
    assert sample.session.e["df_r"] == 31
    check_fit(sample, "ppmlhdfe k " + options, ppml)
    check_fit(sample, "reghdfe y " + options, hdfe)


def test_clustered_iv_and_rank_diagnostics(sample):
    source = Path(os.environ["OPENDTA_IVREG2_SOURCE"]).expanduser()
    out = sample(f'run "{source}"')
    assert sample.rc == 0, out
    expected = [[.7581374500415, .1414524177646], [-.2371911555354, .2564464487988],
                [6.6742170352820, .3400626896940]]
    out = check_fit(sample, "ivreg2 y w (x = z), cluster(id)", expected)
    assert "ranktest- error" not in out
    e = sample.session.e
    np.testing.assert_allclose([e["idstat"], e["widstat"], e["cdf"]],
                               [27.9237817903816, 599.8446313836596, 470.1171014108830], rtol=1e-9)


def test_stored_estimate_csv(sample):
    out = sample("""regress y x w, vce(robust)
estimates store m1
esttab m1 using table.csv, replace se""")
    assert sample.rc == 0, out
    assert Path("table.csv").read_text() == '''
="",="(1)"
="",="y"

="x",="0.816***"
="",="(0.129)"

="w",="-0.236"
="",="(0.198)"

="_cons",="6.594***"
="",="(0.243)"

="N",="192"

="Standard errors in parentheses"
="* p<0.05, ** p<0.01, *** p<0.001"
'''
