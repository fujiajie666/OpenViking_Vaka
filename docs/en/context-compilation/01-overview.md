# Context Compilation Overview

`ov compile` reads documents, notes, web pages, or session records from OpenViking and uses a Skill to organize them into a Wiki, knowledge graph, daily report, or other output stored in OpenViking.

## How it works

Compilation with an installed Skill needs:

- `--from`: one or more source directories.
- `--to`: the output directory.
- `--skill`: the URI of an installed Skill that defines the output's content and structure.

Use the optional `--instruction` to specify this run's scope, audience, language, emphasis, or date range.

The configured [Agent Runtime](../api/23-agent-runtime.md) runs the compilation; local deployments can use the built-in [VikingBot](../concepts/15-vikingbot.md). It reads the sources and Skill under the requesting user's identity, then organizes and writes content in a dedicated agent loop. The task runs asynchronously and returns a `task_id` for checking progress and results.

## Create a configuration and run it

First import the sources and install the Skill using the [LLM Wiki example](02-llm-wiki.md), then run:

```bash
ov compile create --compile-name research-summary \
  --from viking://resources/research \
  --to viking://resources/research-wiki \
  --skill viking://agent/skills/llm-wiki \
  --instruction "Organize the research into a knowledge base the team can search"
ov compile --compile-name research-summary
```

The command returns a `cmp_...` task ID immediately. Use `ov task status <id>` to check progress and `ov task cancel <id>` to stop it. The full field reference, task lifecycle, and HTTP API are in the [Agent Runtime API](../api/23-agent-runtime.md).

## Reuse a saved compilation

Creation requires a caller-selected `compile_name`, converts spaces to underscores, returns the normalized name, prepares and tags the output directory, and does not execute Compile. Each execution returns a new `cmp_...` task ID. The first run is full; later successful runs advance a shared manual/scheduled baseline. Use `/api/v1/compile/create` with scheduling controls in `args` for recurring execution. Saved configurations are independent even when they share an output directory. Ordinary file moves and deletes never update saved configuration.

## Use Web Studio

Studio separates saved configuration creation from one-off full execution. Saved configurations are keyed by `compile_name` and rerun with that name. Studio provides a Compile list at `/compile`, a form at `/compile/new`, and task details at `/compile/tasks/<task_id>`. Select and preview a Skill, browse source directories, submit multiple sources, inspect or cancel a task, and open its output directory. The Filesystem terminal also supports `compile` and `task`; it can hand parameters to the form.

Task-list cursors are signed with a process-local key and bound to the caller and filters. Restarting the service invalidates old cursors; refresh the list to start again. A cursor from one replica is not portable to another. Pagination scans stored task records rather than using an index, so read cost grows with retained history.

For HTTP submission retries, reuse the same `Idempotency-Key` and request parameters; a changed request with the same key returns `409`. Recovery lasts only as long as the task record: completed/cancelled records expire 24 hours after their last update, failed records after 7 days. This is not permanent submission history or a cross-instance exactly-once guarantee. See [Agent Runtime](../api/23-agent-runtime.md) for submission recovery and [Tasks](../api/17-tasks.md) for task operations.

## Swap the Skill, get a different output

The Skill defines the output. The repository includes these examples; LLM Wiki and Knowledge Graph also include visualization scripts:

| Skill | Output shape | Good for | Example |
|-------|-------------|----------|---------|
| **LLM Wiki** | A set of interlinked Markdown pages (entity, concept, method…) plus a navigation `index.md` | A knowledge base that both people and agents can quickly search, navigate, and reuse | [LLM Wiki example](./02-llm-wiki.md) |
| **Knowledge Graph** | `entities/*.md` nodes plus a `relations.jsonl` edge file | Structured knowledge you traverse by entity, type, and relationship | [Knowledge Graph example](./03-knowledge-graph.md) |
| **Daily Report** | One `<YYYY-MM-DD>.md` page per date | Reconstructing "what actually happened each day" from conversations, sessions, messages, and task records | [Daily Report example](./04-daily-report.md) |
| **Knowledge Distillation** | Topic-organized high-level conclusion pages | Distilling cross-source findings, trends, and changes out of one or more knowledge bases | [Knowledge Distillation example](./05-knowledge-distillation.md) |

The first two examples also give the complete `ov` commands from **importing sources → adding the Skill → running compile → visualizing the output**, ending in an interactive HTML graph.

## Not only new artifacts: consolidating existing memories

Besides compiling source material into new knowledge artifacts with a Skill, `ov compile` has a special mode — set `--skill` to `memory` to consolidate an existing **memory** directory in place (dedup, merge, split, compact), without going through VikingBot. See [Memory Consolidation](./06-memory-consolidation.md).

## Prerequisites

- For the Skill-based examples, a running OpenViking service with a Compile Runtime configured. For local use, install the `openviking[bot]` dependencies and enable the built-in VikingBot with `--with-bot`. The `--skill memory` mode runs in-process without a Compile Runtime and takes no `--from`. The default endpoint is `http://localhost:1933`; remote use needs an API Key — see [Authentication](../guides/04-authentication.md). No service yet? Start with the [Quick Start](../getting-started/02-quickstart.md).
- The `ov` CLI configured with a connection (`~/.openviking/ovcli.conf`, or a file selected by `OPENVIKING_CLI_CONFIG_FILE`).
- Paths beginning with `examples/...` are relative to the repository. Download the [OpenViking repository](https://github.com/volcengine/OpenViking) and run the commands from its root.
- Python 3 for the visualization scripts. The [LLM Wiki script](https://github.com/volcengine/OpenViking/blob/main/examples/compile/graph-show/llm-wiki/wiki_graph.py) also requires the `openviking` Python package.

## Tell the pipeline how a Skill works

The built-in pipeline gives each source shard to one worker. A compile with several shards then groups the drafts and merges the drafts that cover one subject. By default a planner model reads the Skill and writes the instructions of each stage. A Skill can declare its own worker procedures in the frontmatter of `SKILL.md`:

```yaml
compile:
  map: [references/write-pages.md, references/conflict-spec.md]
  reduce: [references/merge-pages.md, references/conflict-spec.md]
  root_index: true
```

- `map` and `reduce` list the Skill files that hold the procedure of a worker in that stage. Their text becomes the stage task of the worker.
- With `map` set, no planner call is made. A compile with one shard goes from Map straight to publication.
- `root_index: true` makes the pipeline write the root `index.md` from the pages, so no worker writes it.

A worker may leave a `result.json` next to its pages. The pipeline passes it to the merge stage and never publishes it. In `skipped` it can list sources it could not use, each with a reason.

For a Wiki target, every source must be cited by a finished page. A worker whose pages do not cite an assigned source is asked once more to cite it or to skip it with a reason, and the same check asks a merge worker to keep every source its drafts cited. Skipped sources appear in the result warnings. Before publication, a source link that misses its URI by a few characters is repaired when it names exactly one source. Workers have no shell: the LLM Wiki Skill uses `scripts/write_wiki.py` only when one agent runs the whole compile in a runtime that provides a shell.

## Related docs

- [VikingBot concepts](../concepts/15-vikingbot.md) — the built-in Compile runtime
- [Agent Runtime API](../api/23-agent-runtime.md) — full reference for creating, inspecting, and cancelling Compile tasks
- [Skills API](../api/04-skills.md) — managing and customizing Skills
