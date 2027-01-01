# Developing ClipFlow

Codex, Claude Code and Gemini share this file. For instructions installed in video projects,
edit [the project template](clipflow/setup/project-agents.md) or the [script guide](clipflow/setup/INDEX.md).

## Architecture

- Find the owning feature in the [package map](clipflow/README.md). Update the map when a listed module moves.
- Keep small helpers with their caller. Split modules by responsibility before they reach 1,500 lines.
  Introduce a shared abstraction only when callers share the same behavior.
- Always delete redundant or unused code in the area you change. Check callers first.
  Remove obsolete branches, wrappers and fixtures along with the code they served.
  Keep compatibility code only when an active requirement depends on it.
- Import directly from the defining module. Follow the [layer order](tests/core/test_architecture.py)
  even for local imports. Keep `core.contracts` independent of features.
- Compose features in `agent`. Only entry points import `agent.mcp`. Keep each source feature's models
  and decoders behind its own public operations.
- Keep two workflows for editing agents. Use MCP for Library search, media preparation and Live feedback.
  `edit_visuals.prepare_video` prepares silent footage. Use Python (`import clipflow as cf`) for the cut,
  effects, mixing and export. Package reusable components locally. Use the Library offer from
  `review_edit.workflow` to share only the user's selection. Expose existing operations
  through [the package](clipflow/__init__.py). Keep internal imports pointed at the defining modules.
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

- Put disposable files in `StagingDirectory("output", ".tmp-")` from `clipflow.core.files`. Set isolated
  workers' `CLIPFLOW_CACHE_DIR` to a `cache` folder inside it and wait for workers before cleanup. Keep originals,
  scripts, revision dependencies and deliverables outside.
- Check `context.services` in `clipflow doctor` before requesting credentials. A sandbox or another
  user profile can hide saved keys. Distinguish configured services from verified access.
  For an authorized Fish Audio check use `search_online(action="fish_status", options={})`. Never print secrets.

## Basic effects and sounds

Agents get ten effects in [basic.py](clipflow/picture/effects/basic.py) (`clipflow.fx`) and ten sounds in
[effects.py](clipflow/sound/effects.py) (`clipflow.sfx`). For existing audio, use the five processors in [processing.py](clipflow/sound/processing.py) (`clipflow.afx`). They preserve duration and channel count. Agents write anything else in the same form.

- Keep ten in each set. Improve a member before replacing it. Add one only in place of a weaker one, when edit
  scripts keep rewriting it by hand, and ask the user first.
- Keep the form. Effects take and return BGR uint8 with sizes as fractions of the short side. Sounds return
  48 kHz float32 stereo peaking at 0.5. Both repeat exactly for the same frame or seed and never change their input.
- Run `python benchmarks/basic_effects.py` and `python benchmarks/basic_sfx.py` before and after a change. Stay within
  20 ms per 1080p frame, 70 ms for long smears and 100 ms per sound. Compare a faster version with an exact slow one.
- Look at an effect in motion on real footage. Listen to a sound, or give the user a WAV and say you could not hear it.
- Update `EXAMPLES`, the tests and the lists in `clipflow-performance` together. Live and `effect_index` read `EXAMPLES`.

## Editing skills

- For video edits, start with [clipflow-editing](.agents/skills/clipflow-editing/SKILL.md).
  Read [Python rendering](.agents/skills/clipflow-performance/references/python-rendering.md) before writing custom effects.
- When changing a skill, name the decision it should improve and how to judge the result.
  Give concrete techniques and exceptions. Keep detailed examples in references.
- Compare creative changes on the same brief and inputs with the skill disabled and, for revisions,
  with the previous version. Record blind preferences separately from technical checks, including
  ties, losses and missing evidence. Retest single preferences before generalizing.
