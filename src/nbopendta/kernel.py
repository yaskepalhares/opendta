"""Jupyter protocol for one persistent OpenDTA session."""
import base64
from fnmatch import fnmatchcase
from importlib.metadata import version

from ipykernel.kernelbase import Kernel

from . import __version__ as implementation_version
from .engine import Engine


class OpenDTAKernel(Kernel):
    implementation = "nbopendta"
    implementation_version = implementation_version
    language = "stata"
    language_version = version("opendta")
    language_info = {
        "name": language,
        "mimetype": "text/x-stata",
        "file_extension": ".do",
        "version": language_version,
        "pygments_lexer": "stata",
    }
    banner = f"OpenDTA {language_version} (nbopendta {implementation_version})"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.engine = Engine()
        self.history = []

    async def do_execute(self, code, silent, store_history=True, user_expressions=None,
                         allow_stdin=False, **kwargs):
        if store_history and not silent:
            self.history.append((1, self.execution_count, code))
        pending = []

        def flush():
            if pending:
                self.send_response(self.iopub_socket, "stream",
                                   {"name": "stdout", "text": "".join(pending)})
                pending.clear()

        def stream(text):
            if not silent:
                pending.append(text)
                if len(pending) >= 256:
                    flush()

        def display(png):
            if silent:
                return
            flush()
            data = {"image/png": base64.b64encode(png).decode("ascii"),
                    "text/plain": "OpenDTA graph"}
            self.send_response(self.iopub_socket, "display_data", {"data": data, "metadata": {}})

        def read():
            flush()
            return self.raw_input("") if allow_stdin else None

        def failure(name, message):
            error = {"ename": name, "evalue": message, "traceback": [message]}
            if not silent:
                self.send_response(self.iopub_socket, "error", error)
            return dict(error, status="error", execution_count=self.execution_count)

        self._allow_stdin = allow_stdin
        try:
            rc = self.engine.execute(code, stream, display, read)
        except KeyboardInterrupt:
            return failure("KeyboardInterrupt", "Execution interrupted")
        except Exception as exc:
            self.log.exception("OpenDTA execution failed")
            return failure(type(exc).__name__, str(exc))
        finally:
            self._allow_stdin = False
            flush()

        if rc:
            return failure("OpenDTAError", f"OpenDTA returned code {rc}")
        return {"status": "ok", "execution_count": self.execution_count, "payload": [],
                "user_expressions": {key: {"status": "error", "ename": "NotImplementedError",
                                          "evalue": "User expressions unavailable", "traceback": []}
                                     for key in user_expressions or {}}}

    async def do_complete(self, code, cursor_pos):
        from . import editing
        return editing.complete(self.engine.session, code, cursor_pos)

    async def do_inspect(self, code, cursor_pos, detail_level=0, omit_sections=()):
        from . import editing
        return editing.inspect_code(self.engine.session, code, cursor_pos)

    async def do_is_complete(self, code):
        from . import editing
        return editing.is_complete(code)

    async def do_history(self, hist_access_type, output, raw, session=0, start=0, stop=None,
                   n=None, pattern="*", unique=False, **kwargs):
        rows = self.history
        if hist_access_type == "range":
            rows = [r for r in rows if session in (0, 1) and r[1] >= start
                    and (stop is None or r[1] < stop)]
        elif hist_access_type == "search":
            rows = [r for r in rows if fnmatchcase(r[2], pattern)]
            if unique:
                rows = sorted({r[2]: r for r in rows}.values())
        if n is not None:
            rows = rows[-n:] if n > 0 else []
        if output:
            rows = [(s, i, (code, None)) for s, i, code in rows]
        return {"status": "ok", "history": rows}
