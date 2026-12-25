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

- For editing, MCP or media review work, read [the agent editing architecture](docs/agent-editing-architecture.md). Extend existing operations incrementally, preserve clients without native video, and keep editorial control independent of media support.
- Layout: eight folders, `agent`, `source`, `editing`, `picture`, `sound`, `live`, `setup` and `core`; [the map](clipflow/README.md) says what each holds and where to change what, so update it when a module it names moves. Put new code in the feature it serves, not in a folder for its technical kind. Give a topic its own folder when it has several modules, not one or two. Join a small helper to its only user; split a module when it mixes topics. Import the defining module; there are no re-export facades.
- Shared contracts (`core.contracts`) stay independent of features. Packages import only lower layers, and never the model and decoder modules of another source feature; `agent` owns composition. Only entry points import `agent.mcp`. `clipflow/moved.py` maps former module names for saved Python effects and installed launchers only; add a line there when a module they import moves.
- `tests/contracts/test_feature_architecture.py` enforces the layer order and these boundaries, a 1500-line module limit and that every module is reachable from an entry point: delete code nothing uses instead of keeping it.
- Preserve schema JSON, prompt literals, cache keys/versions, time axes and failure ordering during refactors. Prefer prepared evidence and pure decision/command helpers to hidden I/O.
- See README.md for offline checks and supported-import policy, and [docs/README.md](docs/README.md) for the docs by topic.

# ClipFlow services

- Check `project_context(guide_for="services")` before asking for an API key. A sandbox or a different Windows profile may hide saved credentials. Distinguish local visibility from verified access. Use `search_online(action="fish_status", options={})` for an authorized Fish Audio check. Never print credentials.

# ClipFlow skills

- When producing a stylized edit, compare a ClipFlow VFX treatment with the clean shot. For custom Python, check the [VFX import map](docs/python-vfx.md) before reimplementing effects. Verify the chosen treatment at its export timestamp or explain the rejection. Respect locked picture and targeted fixes.

- For any new or revised skill, follow the [skill authoring and evaluation guide](docs/skill-authoring.md). Identify a decision the agent misses or handles inconsistently without the skill. State how to recognize a better result.
- Prefer concrete observations, techniques, trade-offs and exceptions. Cut generic advice and duplicated MCP schemas. Keep the entry point short and load detailed references only when relevant.
- Test creative changes against a no-skill baseline on the same brief and inputs. Compare with the previous version when revising. Record blind preferences separately from technical checks, including ties, losses and missing evidence. Treat a single preference as a hypothesis to retest.

# Collaboration workflow

- Work autonomously within the user's requested scope in small, reviewable steps. Run relevant checks and report results and limitations.
- Commit directly on main; do not create feature branches.
- Never add Claude or any AI assistant as a co-author or attribution (no `Co-Authored-By`, "Generated with" or similar lines) in commit messages or pull requests.
- Explain Applied AI/ML terms in plain language, using short project examples. Clearly distinguish proposed behavior from implemented and verified behavior.
