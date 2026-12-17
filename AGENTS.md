# Code language

- Use English only in source code and tests, including identifiers, comments, docstrings, messages, prompts, MCP tool descriptions, examples, fixtures and test data.

# Documentation

- Write Python docstrings in English, using concise Sphinx/reStructuredText style.
- Start with one sentence. A one-line docstring is enough for simple helpers.
- Add `:param name:`, `:returns:`, `:raises Error:` or `:ivar name:` only for useful contract details: units, time axes, mutation, ordering and failure boundaries.
- Keep type annotations in signatures; do not repeat them with `:type:`/`:rtype:`. Skip obvious `self`/`cls`, constructors and trivial getters.
- Keep ordinary `#` comments for reasons, invariants and workarounds; Sphinx fields belong in docstrings. Avoid comments that repeat the next statement.
- Do not change prompt text, schema descriptions, signatures or behavior during documentation edits. Avoid duplicating canonical docs in compatibility aliases.
- Preserve Pydantic class docstrings: they feed JSON Schema and cache keys. Use `#` comments for additional model explanations.
- Prefer 1–6 lines; longer public APIs may need more, but omit boilerplate and implementation walkthroughs. Keep documentation accurate when code changes.

# Architecture

- For editing, MCP or media review work, read [the agent editing architecture](docs/agent-editing-architecture.md). Extend existing operations incrementally, preserve clients without native video, and keep editorial control independent of media support.
- Use canonical feature imports in new code; legacy redirects preserve existing callers and patch locations.
- Shared contracts stay independent of features. Features use public operations and policies, never another feature's adapters; application/bootstrap own composition. The retained VideoAnalysisCache facade is an explicit migration exception.
- Preserve schema JSON, prompt literals, cache keys/versions, time axes and failure ordering during refactors. Prefer prepared evidence and pure decision/command helpers to hidden I/O.
- See README.md for offline checks and supported-import policy.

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
