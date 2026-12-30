# Developing ClipFlow

Codex, Claude Code and Gemini share this file. For instructions installed in video projects,
edit [the project template](clipflow/setup/project-agents.md) or the [script guide](clipflow/setup/INDEX.md).

## Architecture

- Find the owning feature in the [package map](clipflow/README.md). Update the map when a listed module moves.
- Keep small helpers with their caller. Split modules by responsibility before they reach 1,500 lines.
  Remove unreachable code. Introduce a shared abstraction only when callers share the same behavior.
- Import directly from the defining module. Follow the [layer order](tests/contracts/test_feature_architecture.py)
  even for local imports. Keep `core.contracts` independent of features.
- Compose features in `agent`. Only entry points import `agent.mcp`. Keep each source feature's models
  and decoders behind its own public operations.
- Extend existing MCP operations where possible. Clients without native audio or video must still be
  able to inspect evidence, make edits and request checks.

## Python style

- Use English throughout code and tests, including prompts, messages, examples and fixtures.
- Put type hints in signatures. Use short Google-style docstrings. One sentence usually suffices.
  Document units, time axes, mutation, ordering and failure conditions where they matter.
- Explain constraints and workarounds in comments. Pydantic class docstrings affect schemas and
  cache keys, so put internal notes in comments.

## Compatibility

- During refactors preserve prompt literals, schema JSON, cache keys and versions, time axes and
  error ordering. Keep documentation edits separate from behavior changes.
- Distinguish source time from timeline time. If the edit opens with a clip trimmed to start at
  source time `00:02`, its first frame appears at timeline time `00:00`.
- When changing project setup, test fresh installs and upgrades. Preserve files users edited or deleted.

## Tests and performance

- For a bug fix, reproduce the failure and add a regression test that fails before the fix.
  Assert observable behavior at a public boundary. Reuse fixtures and parametrize similar cases.
- Run focused tests first, then the [offline checks](README.md#development). Report what passed,
  what failed and what you could not verify. Keep unrelated local changes out of the commit.
- For speed claims, compare the same workload before and after on the same hardware. Report the
  input, settings, cache state and median of repeated runs. Check output quality and timing too.

## Media and services

- Use [`temporary_work(workspace)`](clipflow/README.md#temporary-files) from `clipflow.editing.scratch`
  for disposable files. Set isolated workers' `CLIPFLOW_CACHE_DIR` to `tmp / "cache"` and wait for
  workers before cleanup. Keep originals, scripts, revision dependencies and deliverables outside.
- Check `context.services` in `clipflow doctor` before requesting credentials. A sandbox or another
  user profile can hide saved keys. Distinguish configured services from verified access.
  For an authorized Fish Audio check use `search_online(action="fish_status", options={})`. Never print secrets.

## Editing skills

- For video edits, start with [clipflow-editing](.agents/skills/clipflow-editing/SKILL.md).
  Read [Python rendering](.agents/skills/clipflow-performance/references/python-rendering.md) before writing custom effects.
- When changing a skill, name the decision it should improve and how to judge the result.
  Give concrete techniques and exceptions. Keep detailed examples in references.
- Compare creative changes on the same brief and inputs with the skill disabled and, for revisions,
  with the previous version. Record blind preferences separately from technical checks, including
  ties, losses and missing evidence. Retest single preferences before generalizing.
