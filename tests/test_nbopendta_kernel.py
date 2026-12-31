"""Exercise the installed kernel from a separate process over Jupyter sockets."""
from base64 import b64decode
from pathlib import Path
import re

import nbformat
import pytest
from jupyter_client import KernelManager
from nbclient import NotebookClient

from nbopendta.install import install_kernel_spec


@pytest.fixture
def kernelspec(tmp_path, monkeypatch):
    monkeypatch.setenv("JUPYTER_PATH", str(tmp_path / "share/jupyter"))
    install_kernel_spec(str(tmp_path))
    return tmp_path


@pytest.fixture
def client(kernelspec):
    manager = KernelManager(kernel_name="nbopendta")
    assert manager.kernel_spec.language == "stata"
    assert manager.kernel_spec.display_name == "OpenDTA (nbopendta)"
    manager.start_kernel(cwd=str(kernelspec))
    connection = manager.client()
    connection.start_channels()
    try:
        connection.wait_for_ready(timeout=45)
        yield connection
    finally:
        connection.stop_channels()
        manager.shutdown_kernel(now=True)


def execute(client, code, expected="ok", **options):
    events = []
    reply = client.execute_interactive(code, timeout=30, allow_stdin=False,
                                       output_hook=events.append, **options)
    assert reply["content"]["status"] == expected, (reply, events)
    assert all(m["parent_header"]["msg_id"] == reply["parent_header"]["msg_id"]
               for m in events)
    return [(m["msg_type"], m["content"]) for m in events
            if m["msg_type"] not in ("execute_input", "status")]


def output(events):
    return "".join(c["text"] for kind, c in events if kind == "stream")


def test_do_file_cells(client):
    source = (Path(__file__).parents[1] / "examples/demo.do").read_text()
    cells = re.split(r"(?m)^\* %%.*\n", source)[1:]
    first, second, third, graph = [execute(client, code) for code in cells]
    assert "x" in output(second)
    assert output(third).strip().splitlines()[0] == "3"
    assert [kind for kind, _ in graph] == ["stream", "display_data", "stream"]
    assert "Before graph" in graph[0][1]["text"]
    assert b64decode(graph[1][1]["data"]["image/png"]).startswith(b"\x89PNG")
    assert "After graph" in graph[-1][1]["text"]
    assert execute(client, "display 123", silent=True) == []
    assert "missingvar" in output(execute(client, "capture noisily summarize missingvar"))
    assert output(execute(client, "display _rc")).strip() == "111"
    failed = execute(client, "summarize missingvar\ndisplay 999", "error")
    assert "999" not in output(failed)
    assert [kind for kind, _ in failed].count("error") == 1
    assert output(execute(client, "display _N")).strip() == "5"


def test_editor_requests(client):
    assert "summarize" in client.complete("summ", reply=True, timeout=10)["content"]["matches"]
    assert client.inspect("summarize", reply=True, timeout=10)["content"]["found"]
    request = client.is_complete("display 1")
    reply = client.get_shell_msg(timeout=10)
    assert reply["parent_header"]["msg_id"] == request
    assert reply["content"]["status"] == "complete"
    execute(client, "display 123")
    assert client.history(hist_access_type="tail", n=1, reply=True,
                          timeout=10)["content"]["history"][0][2] == "display 123"


def test_demo_notebook(kernelspec):
    path = Path(__file__).parents[1] / "examples/demo.ipynb"
    notebook = nbformat.read(path, as_version=4)
    NotebookClient(
        notebook,
        kernel_name="nbopendta",
        timeout=60,
        resources={"metadata": {"path": str(kernelspec)}},
    ).execute()
    code_cells = [cell for cell in notebook.cells if cell.cell_type == "code"]

    def text(cell):
        return "".join(o.get("text", "") for o in cell.outputs
                       if o.output_type == "stream")

    assert "Variable" in text(code_cells[1]) and "Mean" in text(code_cells[1])
    assert text(code_cells[2]).strip().splitlines()[0] == "3"
    assert "After graph" in text(code_cells[3])
    images = [o for o in code_cells[3].outputs if o.output_type == "display_data"]
    assert len(images) == 1
    assert b64decode(images[0]["data"]["image/png"]).startswith(b"\x89PNG")
