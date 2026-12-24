# Instructions for development sessions

## Project rules

- Project: OpenDTA, a do-file interpreter with a Stata-style interface. The target version is in the goal of ROADMAP.md; elsewhere, don't name the version.
- Follow docs/clean-room-policy.md: no StataCorp code, files or graphical elements, and no decompiling. Use only manuals, public help, the .dta specification and observation of behavior.
- Language: everything in the repository is in English: documentation, code comments, docstrings, code names and commit messages. Each documentation page (README, ROADMAP, docs/) has a Portuguese copy with the `.pt-BR.md` suffix and an **English | Português** selector at the top; when a page changes, update both. The interface is bilingual through src/opendta/i18n.py.
- Error messages and output imitate Stata (in English); after an error message, OpenDTA adds its own explanation (core/hints.py, English or Portuguese following the interface language), turned off with `set hints off` in compare.py and in the format tests.
- Undocumented details get a `VERIFY` mark in the code and a case in compat/do/.
- Stata runs: ask for `do gerar_esperados.do` (no argument) in compat/. It runs only the cases with no log in compat/expected/ and deletes the older logs from compat/stata/, so that folder holds just the new round. After each run, copy every log in compat/stata/ to compat/expected/ unchanged, so that the next round has only new cases. Never ask for `all` or a prefix unless a reference must be redone. The user runs it, or, if the computer is linked and computer use is available, run it in Stata on their computer in the background. Read the logs yourself either way.
- New commands keep the statistics apart from Stata: the computation goes in plain functions in src/opendta/core/ (or estimation/ for models) that take arrays and numbers and return results, with no Session, no reading of variables and no printing; the command module parses the syntax, reads the data, calls them, writes Stata's output and stores r()/e(). Example: core/epi.py and commands/epitab.py.
- The plan for the commands still missing, block by block, with what to reuse, is docs/next-steps.md.
- Before opening a PR: `pytest` passing and `python tools/compare.py` with no regressions.
- Work on a branch and open a PR for review. Do not push directly to main.
- At the end of each step, write the state to `progresso.md` (local, not in the repository) and
  give a ready-to-paste prompt to continue the work in a new chat: where the state is, what was
  done, what the next step is and how to finish it (branch, PR, CI, merge commit). Keep
  `progresso.md` short (current state and next step only); move finished steps to
  `progresso-arquivo.md`.
- Files on the user's computer (the Stata logs in `compat/stata/`, `progresso.md`): never ask the user to paste or attach them. In every new chat, call `device_request_folder_access` for `~/opendta`, find the file with `device_list_dir` and bring it in with `device_stage_files`. If the computer is not linked, say so and stop.
- One block per session (two for a large block: implement, then check against Stata). Keep tool
  output short (`tools/compare.py --brief --show-diff`, `pytest -q` with `tail`); run the full
  `pytest` and `compare.py` once at the end, and again only if something failed, changed or looks doubtful; wait for CI in a single call; merge documentation-only
  PRs without waiting for CI. Details in docs/next-steps.md ("Keeping a session small").

## Working guidelines

These bias toward caution in the code, not toward asking. For trivial tasks, use judgment.

### 1. Think before coding

- Decide and continue: take the most reasonable reading, and list the assumptions at the end of the step.
- Ask only when the answer changes the result and is not in the code, the docs or the logs, or when the action cannot be undone.
- Don't ask to confirm steps these rules already require (tests, comparison, updating both languages, copying logs, opening the PR). Do them and report the result.
- If a simpler approach exists, say so. Push back when warranted.
- If the manual does not settle how Stata behaves, say so: don't guess silently. Mark it `VERIFY` and add a compat/do/ case instead.

### 2. Simplicity first

- Minimum code that solves the problem. No features, options or configurability beyond what was asked.
- No abstractions for single-use code, no error handling for impossible scenarios.
- If 200 lines could be 50, rewrite it.

### 3. Surgical changes

- Touch only what the request needs. Don't "improve" adjacent code, comments or formatting, and don't refactor what isn't broken.
- Match the existing style of the module.
- Remove imports, variables and functions that your own change made unused; mention unrelated dead code instead of deleting it.
- Every changed line should trace back to the request.

### 4. Goal-driven execution

Turn each task into something verifiable before writing code:

- "Fix a difference from Stata" → reproduce it with a do-file in compat/do/ (or a pytest case), then make the output match.
- "Add a command or option" → write the tests from the manual's examples, then make them pass.
- "Refactor X" → `pytest` and `tools/compare.py` give the same result before and after.

For multi-step tasks, state a brief plan:

```
1. [Step] → verify: [check]
2. [Step] → verify: [check]
```

A known difference goes in compat/known_differences.txt only with the reason it cannot match; it is not a way to make a failing case pass.
