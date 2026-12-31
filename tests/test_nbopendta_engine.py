"""Tests for the in-process OpenDTA engine adapter."""

from __future__ import annotations

import pytest

from nbopendta.engine import Engine

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


@pytest.fixture
def engine() -> Engine:
    return Engine()


def run(engine: Engine, code: str, read=lambda: None):
    """Execute code, returning (rc, text, images, ordered_events)."""
    events: list[tuple[str, object]] = []

    def stream(text: str) -> None:
        events.append(("text", text))

    def display(png: bytes) -> None:
        events.append(("display", png))

    rc = engine.execute(code, stream, display, read)
    text = "".join(value for kind, value in events if kind == "text")
    images = [value for kind, value in events if kind == "display"]
    return rc, text, images, events


def test_acceptance_sequence_state_and_error_policy(engine: Engine) -> None:
    rc, text, _, _ = run(
        engine,
        "set obs 5\n"
        "generate x = _n\n"
        "generate y = x^2\n"
        "local v x",
    )
    assert rc == 0
    # echo=False: no ". command" prompts and no command echo.
    assert "generate x" not in text
    assert not text.startswith(". ")

    rc, text, _, _ = run(engine, "summarize `v'")
    assert rc == 0
    assert "Variable" in text and "Mean" in text

    rc, text, _, _ = run(engine, "display r(mean)")
    assert rc == 0
    assert text == "3\n"

    # capture noisily: diagnostic visible, whole call succeeds, _rc remembers.
    rc, text, _, _ = run(engine, "capture noisily summarize nonexistent")
    assert rc == 0
    assert "nonexistent" in text
    assert text.count("r(111);") <= 1

    rc, text, _, _ = run(engine, "display _rc")
    assert rc == 0
    assert text == "111\n"

    # Uncaptured error: nonzero rc, one diagnostic, remaining line skipped.
    rc, text, _, _ = run(engine, "summarize nonexistent\ndisplay 999")
    assert rc == 111
    assert "nonexistent" in text
    assert text.count("r(111);") == 1
    assert "999" not in text

    # State remains usable after the error.
    rc, text, _, _ = run(engine, "display _N")
    assert rc == 0
    assert text == "5\n"


def test_echo_disabled_and_ordinary_output_exactly_once(engine: Engine) -> None:
    rc, text, images, _ = run(engine, "display 40 + 2")
    assert (rc, text, images) == (0, "42\n", [])

    rc, text, _, _ = run(engine, 'display "marker"\nno_such_command')
    assert rc == 199
    assert text.count("marker") == 1
    assert text.count("r(199);") == 1
    assert text.count("is unrecognized") == 1


def test_macros_programs_and_data_persist_across_cells(engine: Engine) -> None:
    rc, _, _, _ = run(engine, "local value 42")
    assert rc == 0
    rc, text, _, _ = run(engine, 'display "`value\'"')
    assert rc == 0
    assert text == "42\n"

    rc, _, _, _ = run(
        engine,
        "program define showit\n"
        '    display "from program"\n'
        "end",
    )
    assert rc == 0
    rc, text, _, _ = run(engine, "showit")
    assert rc == 0
    assert text == "from program\n"


def test_graphs_render_inline_png_in_order(engine: Engine) -> None:
    run(engine, "set obs 5\ngenerate x = _n\ngenerate y = x^2")

    rc, text, images, events = run(
        engine,
        'display "before"\n'
        "scatter y x\n"
        'display "middle"\n'
        "line y x\n"
        'display "after"',
    )
    assert rc == 0
    assert len(images) == 2
    for png in images:
        assert isinstance(png, bytes)
        assert png.startswith(PNG_SIGNATURE)

    kinds = [kind for kind, _ in events]
    assert kinds.index("display") > 0
    first_display = kinds.index("display")
    second_display = kinds.index("display", first_display + 1)

    before = "".join(v for k, v in events[:first_display] if k == "text")
    between = "".join(v for k, v in events[first_display + 1:second_display] if k == "text")
    after = "".join(v for k, v in events[second_display + 1:] if k == "text")
    assert "before" in before
    assert "middle" in between
    assert "after" in after

    # nodraw and graphics off do not display graphs; graph display redraws.
    rc, _, images, _ = run(engine, "scatter y x, nodraw")
    assert rc == 0 and images == []
    rc, text, images, _ = run(engine, "graph display")
    assert rc == 0 and len(images) == 1 and images[0].startswith(PNG_SIGNATURE)

    rc, _, _, _ = run(engine, "set graphics off")
    assert rc == 0
    rc, _, images, _ = run(engine, "scatter y x")
    assert rc == 0 and images == []
    run(engine, "set graphics on")


def test_input_provider_and_cancellation(engine: Engine) -> None:
    answers = iter(["hello world"])
    calls = []

    def read() -> str:
        calls.append(1)
        return next(answers)

    rc, text, _, _ = run(engine, 'display _request(ans)\ndisplay "$ans"', read=read)
    assert rc == 0
    assert len(calls) == 1
    assert text.count("hello world") == 2

    rc, text, _, _ = run(engine, "display _request(answer)", read=lambda: None)
    assert rc == 1
    assert "--Break--" in text
    assert "r(1);" in text

    # Session is still usable after cancelled input.
    rc, text, _, _ = run(engine, "display 7")
    assert (rc, text) == (0, "7\n")


def test_exit_request_is_contained_and_state_survives(engine: Engine) -> None:
    run(engine, "set obs 5")

    rc, text, _, _ = run(engine, 'display "before"\nexit 7\ndisplay "after"')
    assert rc == 7
    assert "before" in text
    assert "after" not in text

    rc, text, _, _ = run(engine, "display _N")
    assert (rc, text) == (0, "5\n")

    rc, text, _, _ = run(engine, "exit")
    assert rc == 0
    rc, text, _, _ = run(engine, "exit, clear")
    assert rc == 0
    rc, text, _, _ = run(engine, "display _N")
    assert (rc, text) == (0, "5\n")


def test_quiet_and_capture_modes_unwind_after_exit_and_error(engine: Engine) -> None:
    rc, text, _, _ = run(engine, "quietly {\n    display 1\n}\ndisplay 2")
    assert (rc, text) == (0, "2\n")

    rc, text, _, _ = run(engine, "quietly {\n    exit 4\n}\ndisplay hidden")
    assert (rc, text) == (4, "")

    rc, text, _, _ = run(engine, 'display "visible"')
    assert (rc, text) == (0, "visible\n")

    rc, _, _, _ = run(engine, "capture quietly summarize nonexistent")
    assert rc == 0
    rc, text, _, _ = run(engine, "display _rc")
    assert (rc, text) == (0, "111\n")


def test_no_listener_hook_or_input_provider_leaks(engine: Engine) -> None:
    session = engine.session
    baseline_listeners = list(session.output._listeners)

    for _ in range(4):
        rc, text, images, _ = run(engine, 'display "once"\nscatter y x')
        # scatter fails here without data, but cleanup must still happen.
        assert "once" in text or rc != 0
        assert len(session.output._listeners) == len(baseline_listeners)
        assert "graph" not in session.ui_hooks
        assert session.input_provider is None
    assert rc != 0

    run(engine, "set obs 3\ngenerate x = _n\ngenerate y = x^2")
    for _ in range(3):
        rc, text, images, _ = run(engine, "display 1\nscatter y x")
        assert rc == 0
        assert text.count("1\n") == 1
        assert len(images) == 1
        assert len(session.output._listeners) == len(baseline_listeners)
        assert "graph" not in session.ui_hooks
        assert session.input_provider is None

    run(engine, "display _request(x)", read=lambda: "a")
    run(engine, "summarize missingvar")
    run(engine, "exit 2")
    assert len(session.output._listeners) == len(baseline_listeners)
    assert "graph" not in session.ui_hooks
    assert session.input_provider is None


def test_existing_listener_and_graph_hook_are_restored(engine: Engine) -> None:
    session = engine.session
    seen = []

    def existing_listener(text: str, style: str) -> None:
        seen.append((text, style))

    def existing_hook(graph) -> None:
        pass

    session.output.add_listener(existing_listener)
    session.ui_hooks["graph"] = existing_hook
    try:
        rc, text, _, _ = run(engine, "display 5")
        assert (rc, text) == (0, "5\n")
        assert existing_listener in session.output._listeners
        assert session.ui_hooks["graph"] is existing_hook
    finally:
        session.output.remove_listener(existing_listener)
