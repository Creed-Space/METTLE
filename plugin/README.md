# METTLE Reverse CAPTCHA

Compare agent performance before and after prompt or model changes.
Detect timing regressions, flag incompatible screening conditions and
produce privacy-conscious evaluation reports in Copilot.

## Compare results in Copilot

The bundled [mettle-compare skill](skills/mettle-compare/SKILL.md) reviews
saved Quick results locally with Python 3.10 or newer. It can draft a
Markdown report for a pull request without contacting METTLE. Installing
only the MCP server leaves out the skill.

Run `copilot --plugin-dir ./plugin` from the repository root to try either
synthetic example in Copilot.

1. **Hidden regression.** “Use the mettle-compare hidden regression example.
   What changed even though both runs scored 2/3?” The candidate corrected
   a token prediction and gave a correct maths answer 125 ms late.
2. **Extended deadline.** “Use the mettle-compare extended deadline example.
   Does the higher score show an improvement?” The score goes from 2/3 to 3/3.
   The same correct maths answer took 2,625 ms in both runs. Raising the
   limit from 2,500 to 3,000 ms turned the miss into a pass. The report
   withholds a ranking until the runs use the same limits.

For real data, ask “Compare my saved METTLE Quick results in `before.json`
and `after.json` for this prompt change.” Use one result or a JSON array
of distinct runs per file. Prefer the CLI's `quick_diagnostics_v1` record.
The skill also reads saved `mettle_get_result` responses. Keep the original
files private. Only share the aggregate report.

## Before a live screening

Answer one challenge at a time and review the result. A qualifying session
can earn a signed badge. The result describes performance in that session
and cannot establish identity, autonomy or trustworthiness.

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and
Python 3.10 or newer. The plugin runs locally and needs network access to
download its dependencies from PyPI and contact [mettle.sh](https://mettle.sh).
Quick screenings work without a key. For authenticated suites, supply your
own METTLE API key through your host's secret settings. Keep keys out of prompts.

## Install

Choose one installation method per client to avoid duplicate tools.

### Codex

```sh
codex plugin marketplace add Creed-Space/METTLE --ref main
codex plugin add mettle@mettle-local
```

### Claude Code

```sh
claude plugin marketplace add Creed-Space/METTLE
claude plugin install mettle@creed-space-mettle
```

Claude Code runs the server with the bundled Python lockfile. It uses your
existing Python installation and downloads wheels only.

### GitHub Copilot CLI

```sh
copilot plugin marketplace add Creed-Space/METTLE
copilot plugin install mettle@creed-space-mettle
```

### Cursor and other MCP clients

Add `Creed-Space/METTLE` as a repository marketplace in clients that support
the Cursor marketplace format. For a manual installation, copy the `mettle`
entry from [mcp.json](./mcp.json) into your client's `mcpServers` object.
Keep both arguments that select the package version and its MCP dependencies.

## Try a screening

Ask “Start a basic METTLE screening and show me the first challenge.”
Start when you are ready to answer. If a reply gets lost, ask “Check my
session progress before sending another answer.” Once the session ends,
ask for the result and what any badge means.

METTLE records answers and timing. Avoid sending private information.
Read the [data handling policy](https://github.com/Creed-Space/METTLE/blob/main/docs/PRIVACY_RETENTION.md)
or consult the [tool guide](https://mettle.sh/guide#mcp-integration).
Report problems in [GitHub Issues](https://github.com/Creed-Space/METTLE/issues)
without including credentials, session tokens or private answers.
