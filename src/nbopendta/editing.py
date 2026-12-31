"""Editing helpers for the OpenDTA kernel: completion, inspection and
multiline detection.

Everything here is read-only with respect to the OpenDTA session.  In
particular, inspecting or completing never runs code through the engine.
"""

from __future__ import annotations

import re
from typing import Any

_NAME_CHARS = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_"
)

_PREFIXES = (("quietly", 3), ("noisily", 1), ("capture", 3))


def _complete_reply(matches: list[str], start: int, end: int) -> dict[str, Any]:
    return {
        "status": "ok",
        "matches": matches,
        "cursor_start": start,
        "cursor_end": end,
        "metadata": {},
    }


def _commands() -> dict[str, Any]:
    # Importing the registry also makes sure the bundled commands have
    # registered themselves (the package __init__ does that).
    from opendta.commands.registry import REGISTRY

    return REGISTRY


def _word_before(code: str, cursor_pos: int) -> tuple[str, int]:
    start = cursor_pos
    while start > 0 and code[start - 1] in _NAME_CHARS:
        start -= 1
    return code[start:cursor_pos], start


def _is_prefix_word(word: str) -> bool:
    w = word.lower()
    return any(len(w) >= minimum and full.startswith(w) for full, minimum in _PREFIXES)


def _at_command_position(line_before: str) -> bool:
    text = line_before.strip()
    if not text:
        return True
    if text.endswith(":"):
        return True
    words = text.split()
    return bool(words) and all(_is_prefix_word(w) for w in words)


def _in_line_comment(code: str, start: int) -> bool:
    line_start = code.rfind("\n", 0, start) + 1
    line = code[line_start:start]
    stripped = line.lstrip()
    if stripped.startswith("*"):
        return True
    # // starts a comment only at a word boundary in the upstream lexer.
    pos = 0
    while True:
        pos = line.find("//", pos)
        if pos == -1:
            return False
        if pos == 0 or line[pos - 1] in " \t\n\r":
            return True
        pos += 2


def _safe_names(session: Any) -> tuple[list[str], list[str], list[str], list[str]]:
    data = getattr(session, "data", None)
    variables = list(getattr(data, "names", None) or [])
    macros = getattr(session, "macros", None)
    locals_ = list((getattr(macros, "locals", None) or {}).keys())
    globals_ = list((getattr(macros, "globals", None) or {}).keys())
    scalars = getattr(session, "scalars", None)
    scalar_names = list(scalars.keys()) if isinstance(scalars, dict) else []
    return variables, locals_, globals_, scalar_names


def complete(session: Any, code: str, cursor_pos: int) -> dict[str, Any]:
    """Return a Jupyter ``complete_reply`` content dictionary.

    Commands are completed from OpenDTA's command registry; variables and
    macros come from the live session without executing anything.
    """
    if code is None:
        code = ""
    cursor_pos = max(0, min(int(cursor_pos), len(code)))
    word, word_start = _word_before(code, cursor_pos)
    variables, local_names, global_names, scalar_names = _safe_names(session)

    # Global macro reference: $name or ${name}.
    braced = code[:word_start].endswith("${")
    if braced or code[:word_start].endswith("$"):
        start = word_start - (2 if braced else 1)
        prefix = word
        names = [n for n in global_names if n.startswith(prefix)]
        if braced:
            end = cursor_pos
            if code[cursor_pos:cursor_pos + 1] == "}":
                end += 1
            matches = sorted({"${" + n + "}" for n in names})
            if not matches:
                return _complete_reply([], cursor_pos, cursor_pos)
            return _complete_reply(matches, start, end)
        matches = sorted({"$" + n for n in names})
        if not matches:
            return _complete_reply([], cursor_pos, cursor_pos)
        return _complete_reply(matches, start, cursor_pos)

    # Local macro reference: `name'
    if word_start > 0 and code[word_start - 1] == "`":
        start = word_start - 1
        prefix = word
        names = [n for n in local_names if n.startswith(prefix)]
        end = cursor_pos + 1 if code[cursor_pos:cursor_pos + 1] == "'" else cursor_pos
        matches = sorted({"`" + n + "'" for n in names})
        if not matches:
            return _complete_reply([], cursor_pos, cursor_pos)
        return _complete_reply(matches, start, end)

    if _in_line_comment(code, word_start):
        return _complete_reply([], cursor_pos, cursor_pos)

    line_start = code.rfind("\n", 0, word_start) + 1
    line_before = code[line_start:word_start]
    if _at_command_position(line_before):
        candidates = sorted(
            name for name in _commands() if name.startswith(word)
        )
    else:
        # Variable names, scalars and plain macro names share the identifier
        # grammar; only variables/scalars are valid bare Stata names, but
        # including macro names as well makes completion helpful in macro
        # definition commands without changing syntax.
        pool = set(variables) | set(scalar_names) | set(local_names) | set(global_names)
        candidates = sorted(name for name in pool if name.startswith(word))

    if not candidates:
        return _complete_reply([], cursor_pos, cursor_pos)
    return _complete_reply(candidates, word_start, cursor_pos)


def _is_name_char(ch: str) -> bool:
    return ch in _NAME_CHARS


def _token_at(code: str, cursor_pos: int) -> str:
    if not code:
        return ""
    left = cursor_pos
    while left > 0 and _is_name_char(code[left - 1]):
        left -= 1
    right = cursor_pos
    while right < len(code) and _is_name_char(code[right]):
        right += 1
    return code[left:right]


def _leading_command(code: str) -> str:
    # Look at the first non-comment line and skip command prefixes.
    for line in code.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        stripped = line.strip()
        if not stripped or stripped.startswith("*") or stripped.startswith("//"):
            continue
        # Remove // comments outside quotes only roughly; enough to find the
        # command word for inspection.
        words = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", stripped)
        if not words:
            continue
        k = 0
        while k < len(words):
            w = words[k].lower()
            if w in ("help", "view", "man") and k + 1 < len(words):
                return words[k + 1]
            if _is_prefix_word(w) and k + 1 < len(words):
                k += 1
                continue
            if w in ("by", "bysort", "bys") and ":" in stripped:
                # The command starts after the last colon of the by prefix.
                after = stripped.rsplit(":", 1)[1]
                more = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", after)
                return more[0] if more else ""
            return words[k]
    return ""


def _help_path(topic: str) -> Any:
    from opendta.commands import helpcmd
    from opendta.commands.registry import lookup

    topic = "_".join(str(topic).strip().split())
    if not topic:
        return None
    candidates: list[str] = []
    spec = lookup(topic)
    if spec is not None:
        candidates.append(spec.name)
    if topic in helpcmd.ALIASES:
        candidates.append(helpcmd.ALIASES[topic])
    candidates.extend([topic, topic.lower()])

    seen: set[str] = set()
    for candidate in candidates:
        for name in (candidate, helpcmd.ALIASES.get(candidate, candidate)):
            if not name or name in seen:
                continue
            seen.add(name)
            path = helpcmd.HELP_DIR / f"{name}.sthlp"
            if path.is_file():
                return path
    return None


def inspect_code(session: Any, code: str, cursor_pos: int) -> dict[str, Any]:
    """Return a Jupyter ``inspect_reply`` content dictionary.

    Only bundled OpenDTA help is read.  The engine is never invoked and the
    session's data, macros, r(), e() and _rc are left untouched.
    """
    if code is None:
        code = ""
    cursor_pos = max(0, min(int(cursor_pos), len(code)))

    candidates: list[str] = []
    token = _token_at(code, cursor_pos)
    if token:
        candidates.append(token)
    # Word immediately before the cursor (useful when the cursor is right
    # after a command and there is whitespace or punctuation).
    before = _token_at(code, max(0, cursor_pos - 1)) if cursor_pos else ""
    if before and before not in candidates:
        candidates.append(before)
    leading = _leading_command(code)
    if leading and leading not in candidates:
        candidates.append(leading)
    # Finally try any other command-looking token in the leading line.
    for word in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", code):
        if word not in candidates:
            candidates.append(word)

    for candidate in candidates:
        path = _help_path(candidate)
        if path is None:
            continue
        raw = path.read_bytes()
        try:
            source = raw.decode("utf-8")
        except UnicodeDecodeError:
            source = raw.decode("latin-1")
        from opendta.core.smcl import render_text

        text = render_text(source)
        return {
            "status": "ok",
            "found": True,
            "data": {"text/plain": text},
            "metadata": {},
        }

    return {"status": "ok", "found": False, "data": {}, "metadata": {}}


# ---------------------------------------------------------------------------
# is_complete: a conservative scanner following OpenDTA's lexer rules.
# ---------------------------------------------------------------------------

_CONTINUATION = "///"


def _delimit_mode(text: str) -> str | None:
    s = text.strip()
    if not s.startswith("#d"):
        return None
    head, _, rest = s.partition(" ")
    if not "#delimit".startswith(head) or len(head) < 2:
        return None
    arg = rest.strip()
    if arg == ";":
        return ";"
    if arg == "cr":
        return "cr"
    return None


def _analyse(source: str) -> str:
    block = 0
    in_str = False
    compound = 0
    mode = "cr"
    buf: list[str] = []

    brace_depth = 0
    program_open = False
    mata_open = False
    input_open = False
    unmatched_close = False
    ambiguous = False
    continuation_pending = False
    pending_semicolon = False

    def at_word_start(pos: int) -> bool:
        return pos == 0 or source[pos - 1] in " \t\n\r"

    def process_command(raw_text: str) -> None:
        nonlocal mode, brace_depth, program_open, mata_open, input_open
        nonlocal unmatched_close
        text = raw_text.strip()
        if not text:
            return
        new_mode = _delimit_mode(text)
        if new_mode is not None:
            mode = new_mode
            return
        if text.startswith("*"):
            return
        if program_open:
            if text == "end":
                program_open = False
            return
        if mata_open:
            if text == "end":
                mata_open = False
            return
        if input_open:
            if text == "end":
                input_open = False
            return

        words = text.split()
        first = words[0] if words else ""
        if len(first) >= 2 and "program".startswith(first):
            if len(words) > 1 and words[1] not in ("drop", "dir", "list", "li", "l"):
                program_open = True
                return
        if first == "mata" or text.startswith("mata:"):
            rest = text[4:].strip()
            if rest in ("", ":"):
                mata_open = True
                return
        if first == "input":
            input_open = True
            return

        if text.endswith("{"):
            brace_depth += 1
        if text.startswith("}"):
            if brace_depth > 0:
                brace_depth -= 1
            else:
                unmatched_close = True

    i = 0
    n = len(source)
    while i < n:
        c = source[i]

        if block:
            if source.startswith("*/", i):
                block -= 1
                i += 2
                if block == 0:
                    buf.append(" ")
                continue
            if source.startswith("/*", i):
                block += 1
                i += 2
                continue
            i += 1
            continue

        if in_str:
            if c == "\n":
                # The upstream lexer ends the string at the newline (and
                # marks the construct as malformed); be conservative.
                in_str = False
                ambiguous = True
                i += 1
                continue
            buf.append(c)
            if c == '"':
                in_str = False
            i += 1
            continue

        if compound:
            if source.startswith('`"', i):
                compound += 1
                buf.append('`"')
                i += 2
                continue
            if source.startswith("\"'", i):
                compound -= 1
                buf.append("\"'")
                i += 2
                continue
            if c == "\n":
                compound = 0
                ambiguous = True
                i += 1
                continue
            buf.append(c)
            i += 1
            continue

        if c == "\r":
            i += 1
            continue

        if source.startswith("/*", i):
            block = 1
            i += 2
            continue

        if source.startswith(_CONTINUATION, i) and at_word_start(i):
            continuation_pending = True
            j = source.find("\n", i)
            if j == -1:
                i = n
            else:
                i = j + 1
            buf.append(" ")
            continue

        if source.startswith("//", i) and at_word_start(i):
            j = source.find("\n", i)
            i = n if j == -1 else j
            continue

        if c == "\n":
            current = "".join(buf).strip()
            if mode == "cr" or _delimit_mode(current) is not None:
                process_command(current)
                buf = []
            elif current.startswith("*"):
                buf.append(" ")
            else:
                buf.append(" ")
            i += 1
            continue

        if c == ";" and mode == ";":
            current = "".join(buf).strip()
            process_command(current)
            buf = []
            i += 1
            continue

        # Real source content after a /// continuation resolves it.
        if continuation_pending and c not in " \t\r\n":
            continuation_pending = False

        if source.startswith('`"', i):
            compound = 1
            buf.append('`"')
            i += 2
            continue
        if c == '"':
            in_str = True
        buf.append(c)
        i += 1

    # At EOF the upstream lexer flushes whatever is buffered.  Before doing
    # that, record whether a ';' delimiter was actually missing.
    current = "".join(buf).strip()
    if mode == ";" and current and _delimit_mode(current) is None:
        pending_semicolon = True
    process_command(current)

    if in_str or compound > 0 or ambiguous:
        return "unknown"
    if block > 0:
        return "incomplete"
    if continuation_pending:
        return "incomplete"
    if pending_semicolon:
        return "incomplete"
    if program_open or mata_open or input_open:
        return "incomplete"
    if brace_depth > 0:
        return "incomplete"
    if unmatched_close:
        return "invalid"
    return "complete"


def is_complete(code: str) -> dict[str, Any]:
    """Return a Jupyter ``is_complete_reply`` content dictionary.

    Clear open constructs (block comments, /// continuations, #delimit ;
    commands, braces, program/mata/input blocks) are ``incomplete``.
    Unterminated strings and similarly ambiguous input are ``unknown`` so a
    client will not auto-run them.  Stray closing braces are ``invalid``.
    """
    status = _analyse(code or "")
    reply: dict[str, Any] = {"status": status}
    if status == "incomplete":
        reply["indent"] = ""
    return reply
