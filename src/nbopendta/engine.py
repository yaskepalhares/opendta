"""In-process adapter between nbopendta and an OpenDTA Session.

The engine owns one OpenDTA Session and translates its callbacks into
per-execution plain callables.  It does not depend on Jupyter.
"""

from __future__ import annotations

import os
from io import BytesIO
from typing import Callable

# Choose a headless Matplotlib backend before OpenDTA (or anything else)
# imports Matplotlib.
os.environ.setdefault("MPLBACKEND", "Agg")

from opendta.core.errors import ExitRequest  # noqa: E402
from opendta.graphics import render as _render  # noqa: E402
from opendta.session import Session  # noqa: E402

_MISSING = object()


def _noop_display(_png: bytes) -> None:
    pass


def _noop_stream(_text: str) -> None:
    pass


class Engine:
    """Run OpenDTA source cells against one persistent Session."""

    def __init__(self) -> None:
        # Make sure a backend selected earlier in this process is headless too.
        try:
            import matplotlib

            if matplotlib.get_backend().lower() != "agg":
                matplotlib.use("Agg", force=True)
        except ImportError:  # pragma: no cover - OpenDTA needs Matplotlib
            pass
        self.session = Session()

    def _render_png(self, graph) -> bytes:
        """Render one OpenDTA graph to in-memory PNG bytes."""
        fig = _render.figure(graph)
        try:
            buf = BytesIO()
            fig.savefig(buf, format="png", dpi=150, facecolor=fig.get_facecolor())
            return buf.getvalue()
        finally:
            fig.clear()

    def execute(
        self,
        code: str,
        stream: Callable[[str], None],
        display: Callable[[bytes], None],
        read: Callable[[], str | None],
    ) -> int:
        """Execute one complete cell with OpenDTA and return its status code.

        ``stream`` receives all output fragments in order, ``display`` receives
        a PNG for each displayed graph in order, and ``read`` supplies lines for
        interactive input (``None`` cancels the request).
        """
        s = self.session
        out = s.output
        emit = stream if stream is not None else _noop_stream
        show = display if display is not None else _noop_display

        def on_output(text: str, style: str) -> None:
            emit(text)

        def on_graph(graph) -> None:
            show(self._render_png(graph))

        def on_read() -> str | None:
            if read is None:
                return None
            value = read()
            return None if value is None else str(value)

        saved_graph_hook = s.ui_hooks.get("graph", _MISSING)
        saved_input_provider = s.input_provider
        saved_depths = (out.quiet_depth, out.noisy_depth, out.capture_depth)

        out.add_listener(on_output)
        s.ui_hooks["graph"] = on_graph
        s.input_provider = on_read
        try:
            try:
                return int(s.run(code, echo=False))
            except ExitRequest as exc:
                # A top-level exit must end this cell, not the kernel process.
                return int(exc.rc)
        finally:
            out.remove_listener(on_output)
            if saved_graph_hook is _MISSING:
                s.ui_hooks.pop("graph", None)
            else:
                s.ui_hooks["graph"] = saved_graph_hook
            s.input_provider = saved_input_provider
            # Defensive cleanup if an exit or unexpected exception crossed a
            # quietly/capture prefix before its finally block could run.
            out.quiet_depth, out.noisy_depth, out.capture_depth = saved_depths
