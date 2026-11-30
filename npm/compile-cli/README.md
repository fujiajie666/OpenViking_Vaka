# @openviking/compile

The package installs an `ov` command for cloud agents to retrieve and manage content, submit a compilation, and check its status.

## Install

```bash
npm i -g @openviking/compile@0.1.14
```

Do not install this package globally alongside `@openviking/cli`; both packages provide an executable named `ov`. Install one package globally, or run this restricted distribution in an isolated project with `npm exec`.

```bash
npm exec --yes --package=@openviking/compile@0.1.14 -- ov --help
```

## Authentication

The CLI reads its API key only from `OPENVIKING_API_KEY`:

```bash
export OPENVIKING_API_KEY="<your-api-key>"
```

The value is sent unchanged as a Bearer credential in the `Authorization`
header. This is compatible with sandbox Vaults that expose a placeholder in
the environment and replace it at the network egress. The native CLI trusts
both Mozilla public roots and certificates installed in the operating
system's trust store, including sandbox egress gateway CAs.

Without a config file, the API endpoint defaults to:

```text
https://api.vikingdb.cn-beijing.volces.com/openviking
```

Set the endpoint, HTTP request timeout, and custom request headers in `~/.openviking/ovcli.conf`.
The `timeout` value is a positive number of seconds and defaults to 60.
A config file that omits `url` uses `http://127.0.0.1:1933`.

```json
{
  "url": "https://openviking.example.com/openviking",
  "timeout": 300,
  "extra_headers": {
    "X-Request-Source": "compile"
  }
}
```

Header names and values are strings. `Authorization` and `X-API-Key` are reserved
for API-key authentication, regardless of casing. `X-Gateway-Token` follows the
standard CLI gateway challenge flow. Use `OPENVIKING_CLI_CONFIG_FILE` to select
a different config file.

## Commands

| Command | Purpose |
| --- | --- |
| `ov read <uri>` | Read full content or a range of lines |
| `ov write <uri> --content <text>` | Replace, append, or create text content |
| `ov grep --uri <uri> <pattern>` | Search file content with a regular expression |
| `ov glob <pattern>` | Search file names with a glob pattern |
| `ov ls [uri]` | List directory contents |
| `ov tree <uri>` | Print a directory tree |
| `ov find <query>` | Run semantic retrieval |
| `ov search <query>` | Retrieve ranked hits or assembled context using semantic or keyword search |
| `ov snapshot diff <uri> --to <ref>` | Compare one file between snapshots |
| `ov snapshot diff-paths --paths <uris> --to <ref>` | List changed source files under directories between snapshots |
| `ov export <uri> <local.ovpack>` | Save an OVPack archive, replacing the destination if it exists |
| `ov get <uri> <local-path>` | Download a file to a new local path |
| `ov mkdir <uri>` | Create a directory |
| `ov stat <uri>` | Show resource metadata |
| `ov add-skill <source>` | Install skills from a local file or directory, a Git source, or raw content |
| `ov compile --from <uri> --to <uri> --skill <uri>` | Submit a compilation and print its task ID |
| `ov task status <task-id>` | Look up an asynchronous task |
| `ov rm <uri> [--recursive]` | Remove a resource, optionally including its descendants |
| `ov health` | Check service health |

Run `ov --help` for the command list or `ov <command> --help` for its options. Use `--output json` for structured results. `get` writes the downloaded bytes to disk and prints a confirmation.

```bash
ov read viking://resources/notes.md --offset 10 --limit 20
ov ls viking://resources --offset 0 --limit 50 --sort-by mtime --sort-order desc
ov tree viking://resources --directories-only --include-overview
ov grep --uri viking://resources/docs --uri viking://resources/notes "pattern" --before-context 2 --after-context 2
ov search "deployment" --search-type keywords --args '{"bm25_k1":1.2}'
ov search "project context" --mode context
ov find "recent events" --events-time-decay-protection 7d
```

Both `grep` and `glob` accept repeated `--uri` options. Compilation accepts repeated `--from` options and an optional instruction. Use the returned task ID to check progress.

```bash
ov add-skill ./llm-wiki --parent-auto-create viking://agent/skills --yes --wait
ov compile --from viking://resources/docs --from viking://resources/notes \
  --to viking://resources/wiki --skill viking://agent/skills/llm-wiki \
  --instruction "Summarize the source material"
ov task status <task-id>
```

Listings preserve `has_more` in JSON output and display a pagination hint in table output when more entries are available.

`snapshot diff` compares one file between snapshots. Use `--from` to select the older snapshot; omitting it compares against an empty file. The default output is diff text; add `--output json` for the structured result.

```bash
ov snapshot diff viking://resources/docs/notes.md --from <base-ref> --to <head-ref>
```

`snapshot diff-paths` accepts comma-separated directory URIs. Use `--from` to select the older snapshot; omitting it compares against an empty tree. References accept commit IDs, branches, or tags. Pagination uses `--offset` (default: `0`) and `--limit` (default: `100`, range: `1`–`1000`).

```bash
ov snapshot diff-paths --paths viking://resources/docs,viking://resources/notes --from <base-ref> --to <head-ref> --offset 0 --limit 100 --output json
```

`write` accepts inline text or a local UTF-8 text file:

```bash
ov write viking://resources/notes.md --content "updated text"
ov write viking://resources/notes.md --from-file ./notes.md --append
ov write viking://resources/new.md --content "new text" --mode create --wait
ov write viking://resources/notes.md --content "updated text" --processing-mode vectors_only
```

The write modes are `replace` (default), `append`, and `create`. Writes use `semantic_and_vectors` processing by default, updating semantic content and vectors. Set `--processing-mode vectors_only` to update vectors without semantic processing. Writes support `--tags`, `--tag-mode replace|append|clear`, and ACL JSON via `--acl`. The `clear` tag mode does not require `--tags`.

`write` sends no `edit_source` field and accepts no `--edit-source` option.

`write --wait` waits within the HTTP request timeout. A separate `write --timeout` option is not supported by the current API.

## Supported platforms

| Platform | Architecture |
| --- | --- |
| Linux | x64, ARM64 |
| macOS | Apple Silicon, Intel |
| Windows | x64 |

## License

Apache-2.0
