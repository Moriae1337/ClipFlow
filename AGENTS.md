# Code language

- Use English only in source code and tests, including identifiers, comments, docstrings, messages, prompts, MCP tool descriptions, examples, fixtures and test data.

# Documentation

- Write Python docstrings in English, in concise Google style, as `mistral-common` does.
- Start with one sentence. A one-line docstring is enough for simple helpers.
- Add `Args:`, `Returns:`, `Raises:` or `Attributes:` (`name: Description.`, indented by 4) only for useful contract details: units, time axes, mutation, ordering and failure boundaries. Put code names in single backticks and the closing quotes of a multi-line docstring on their own line.
- Keep type annotations in signatures; do not repeat them in the docstring. Skip obvious `self`/`cls`, constructors and trivial getters.
- Keep ordinary `#` comments for reasons, invariants and workarounds; they are short sentences without divider lines. Avoid comments that repeat the next statement.
- Do not change prompt text, schema descriptions, signatures or behavior during documentation edits. Avoid duplicating canonical docs in compatibility aliases.
- Preserve Pydantic class docstrings: they feed JSON Schema and cache keys. Use `#` comments for additional model explanations.
- Prefer 1–6 lines; longer public APIs may need more, but omit boilerplate and implementation walkthroughs. Keep documentation accurate when code changes.

# Architecture

- For editing, MCP or media review work, extend existing operations incrementally, preserve clients without native video, and keep editorial control independent of media support.
- Layout: eight folders, `agent`, `source`, `editing`, `picture`, `sound`, `live`, `setup` and `core`; [the map](clipflow/README.md) says what each holds and where to change what, so update it when a module it names moves. Put new code in the feature it serves, not in a folder for its technical kind. Give a topic its own folder when it has several modules, not one or two. Join a small helper to its only user; split a module when it mixes topics. Import the defining module; there are no re-export facades.
- Shared contracts (`core.contracts`) stay independent of features. Packages import only lower layers, and never the model and decoder modules of another source feature; `agent` owns composition. Only entry points import `agent.mcp`.
- `tests/contracts/test_feature_architecture.py` enforces the layer order and these boundaries, a 1500-line module limit and that every module is reachable from an entry point: delete code nothing uses instead of keeping it.
- Preserve schema JSON, prompt literals, cache keys/versions, time axes and failure ordering during refactors. Prefer prepared evidence and pure decision/command helpers to hidden I/O.
- See README.md for offline checks and supported-import policy.

# ClipFlow services

- Check `context.services` in `clipflow doctor` before asking for an API key. A sandbox or a different Windows profile may hide saved credentials. Distinguish local visibility from verified access. Use `search_online(action="fish_status", options={})` for an authorized Fish Audio check. Never print credentials.

# ClipFlow skills

- For editing work use the `clipflow-*` skills, starting with `clipflow-editing`. Open each when you reach that work. For custom Python effects, read `.agents/skills/clipflow-performance/references/python-rendering.md`.

- For any new or revised skill, identify a decision the agent misses or handles inconsistently without the skill. State how to recognize a better result.
- Prefer concrete observations, techniques, trade-offs and exceptions. Cut generic advice and duplicated MCP schemas. Keep the entry point short and load detailed references only when relevant.
- Test creative changes against a no-skill baseline on the same brief and inputs. Compare with the previous version when revising. Record blind preferences separately from technical checks, including ties, losses and missing evidence. Treat a single preference as a hypothesis to retest.

# Collaboration workflow

- Work autonomously within the user's requested scope in small, reviewable steps. Run relevant checks and report results and limitations.
- For experiments and edits, import `temporary_work` from `clipflow.editing.scratch` and use `with temporary_work(workspace) as tmp:` for disposable input copies, indexes, logs, frames, proxies and build files. Point isolated experiment subprocesses' `CLIPFLOW_CACHE_DIR` at `tmp / "cache"`. Wait for workers before exiting. Keep originals, scripts, revision dependencies, drafts awaiting approval, reports and deliverables outside `tmp`.
- Commit directly on main; do not create feature branches.
- Never add Claude or any AI assistant as a co-author or attribution (no `Co-Authored-By`, "Generated with" or similar lines) in commit messages or pull requests.
- Explain Applied AI/ML terms in plain language, using short project examples. Clearly distinguish proposed behavior from implemented and verified behavior.
