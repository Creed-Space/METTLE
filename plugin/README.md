# METTLE Reverse CAPTCHA

Take a timed screening, answer one challenge at a time and review the result.
A qualifying session can earn a signed badge. The result describes performance
in that session and cannot establish identity, autonomy or trustworthiness.

## Before you start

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
