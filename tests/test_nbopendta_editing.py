from __future__ import annotations

import pytest

from opendta.session import Session

from nbopendta.editing import complete, inspect_code, is_complete


@pytest.fixture()
def session():
    s = Session()
    assert s.run(
        "clear\n"
        "set obs 5\n"
        "generate alpha = _n\n"
        "generate beta = alpha^2\n"
        "summarize alpha\n"
        "local mylocal value\n"
        "global myglobal value\n"
    ) == 0
    return s


def _snapshot(s: Session):
    return (
        dict(s.r),
        dict(s.e),
        s.rc,
        list(s.data.names),
        dict(s.macros.locals),
        dict(s.macros.globals),
    )


def test_complete_commands_and_abbreviation(session):
    r = complete(session, "summ", 4)
    assert r["status"] == "ok"
    assert "summarize" in r["matches"]
    assert r["cursor_start"] == 0
    assert r["cursor_end"] == 4
    assert r["metadata"] == {}

    r = complete(session, "quietly dis", len("quietly dis"))
    assert "display" in r["matches"]
    assert r["cursor_start"] == len("quietly ")
    assert r["cursor_end"] == len("quietly dis")


def test_complete_variables_and_macros(session):
    code = "display al"
    r = complete(session, code, len(code))
    assert "alpha" in r["matches"]
    assert "beta" not in r["matches"]

    code = "display $myg"
    r = complete(session, code, len(code))
    assert "$myglobal" in r["matches"]
    assert r["cursor_start"] == code.index("$")

    code = "display `myl"
    r = complete(session, code, len(code))
    assert "`mylocal'" in r["matches"]
    assert r["cursor_start"] == code.index("`")


def test_complete_unknown_is_empty_and_read_only(session):
    before = _snapshot(session)
    r = complete(session, "zzzz", 4)
    assert r["status"] == "ok"
    assert r["matches"] == []
    assert r["cursor_start"] == r["cursor_end"] == 4
    complete(session, "display al", len("display al"))
    assert _snapshot(session) == before


def test_inspect_command_and_bundled_help(session):
    before = _snapshot(session)
    r = inspect_code(session, "display 1", 3)
    assert r["status"] == "ok"
    assert r["found"] is True
    assert "display" in r["data"]["text/plain"].lower()
    assert r["metadata"] == {}

    # Abbreviations and aliases resolve to the bundled page too.
    r = inspect_code(session, "di", 2)
    assert r["found"] is True
    assert "display" in r["data"]["text/plain"].lower()

    r = inspect_code(session, "help reg", len("help reg"))
    assert r["found"] is True
    assert "regress" in r["data"]["text/plain"].lower()

    r = inspect_code(session, "not_a_command", 5)
    assert r["status"] == "ok"
    assert r["found"] is False
    assert r["data"] == {}

    # Inspection must not execute even commands with side effects.
    inspect_code(session, "clear", 2)
    assert _snapshot(session) == before


@pytest.mark.parametrize(
    "code",
    [
        "",
        "   \n",
        "display 1",
        "display 1\ndisplay 2",
        "* comment\n// another\n/* done */",
        "if 1 {\ndisplay 1\n}",
        "program define foo\ndisplay 1\nend",
        "mata\nx = 1\nend",
        "input x\n1\nend",
        "foreach x in a b {\n display `x'\n}",
        "if 1 { // brace in comment\n display 1\n}",
        'display "{"',
        "#delimit ;\ndisplay 1;\n#delimit cr",
        "display 1 /* closed */",
        "#delimit ;",
        "mata: x = 1",
        "program dir",
        "input x\n1\nend\nif 1 {\n}",
    ],
)
def test_is_complete_complete(code):
    assert is_complete(code)["status"] == "complete"


@pytest.mark.parametrize(
    "code",
    [
        "display 1 ///",
        "display 1 ///\n",
        "/* open comment",
        "display 1 /* open\nstill open",
        "#delimit ;\ndisplay 1",
        "#delimit ;\ndisplay 1;\ndisplay 2",
        "if 1 {",
        "if 1 {\ndisplay 1",
        "foreach x in a b {\n display `x'",
        "program define foo",
        "program define foo\ndisplay 1",
        "mata",
        "mata\nx = 1",
        "input x",
        "input x\n1",
        "quietly {\n display 1",
    ],
)
def test_is_complete_incomplete(code):
    r = is_complete(code)
    assert r["status"] == "incomplete"
    assert "indent" in r


@pytest.mark.parametrize(
    "code",
    [
        "display \"unterminated",
        "display `\"unterminated",
    ],
)
def test_is_complete_ambiguous_is_unknown(code):
    assert is_complete(code)["status"] == "unknown"


def test_is_complete_stray_close_brace_invalid():
    assert is_complete("}")["status"] == "invalid"


def test_braced_macro_replaces_existing_close(session):
    code = "display ${myg}"
    reply = complete(session, code, len(code) - 1)
    assert "${myglobal}" in reply["matches"]
    assert code[reply["cursor_start"]:reply["cursor_end"]] == "${myg}"
