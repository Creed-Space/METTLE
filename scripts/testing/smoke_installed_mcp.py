"""Smoke the installed wheel's stdio MCP tool surface."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import tempfile
from pathlib import Path


EXPECTED_TOOLS = {
    "mettle_start_session",
    "mettle_answer_challenge",
    "mettle_get_result",
    "mettle_list_suites",
    "mettle_start_v2_session",
    "mettle_verify_suite",
    "mettle_get_v2_result",
    "mettle_get_session",
    "mettle_cancel_session",
    "mettle_submit_round",
    "mettle_get_round_feedback",
}


async def smoke(command: str, args: list[str], cwd: Path) -> None:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    params = StdioServerParameters(
        command=command,
        args=args,
        cwd=str(cwd),
        env={**os.environ, "METTLE_API_URL": "https://mettle.sh/api"},
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.list_tools()
    names = {tool.name for tool in result.tools}
    if names != EXPECTED_TOOLS:
        raise RuntimeError(
            f"installed MCP tools differ: expected {sorted(EXPECTED_TOOLS)}, "
            f"observed {sorted(names)}"
        )
    if "mettle_auto_verify" in names:
        raise RuntimeError("forbidden automatic solver is present")
    print(f"installed MCP smoke passed ({command}): 11 approved tools")


async def main(wheel_dir: Path | None) -> None:
    with tempfile.TemporaryDirectory() as directory:
        cwd = Path(directory)
        await smoke(sys.executable, ["-m", "mettle.mcp_server"], cwd)
        if wheel_dir is None:
            return

        manifest = Path(__file__).resolve().parents[2] / "server.json"
        (package,) = json.loads(manifest.read_text())["packages"]
        name, version = package["identifier"], package["version"]
        (extra,) = package["runtimeArguments"]
        if (
            package["registryType"] != "pypi"
            or package["runtimeHint"] != "uvx"
            or package["transport"]["type"] != "stdio"
            or name != "mettle-verifier"
            or extra
            != {"type": "named", "name": "--with", "value": f"{name}[mcp]=={version}"}
        ):
            raise RuntimeError("Unexpected MCP registry launch recipe")
        # Resolve this build even if the same version already exists on PyPI.
        (wheel,) = wheel_dir.resolve().glob("*.whl")
        constraint = cwd / "constraint.txt"
        constraint.write_text(f"{name} @ {wheel.as_uri()}\n")
        await smoke(
            package["runtimeHint"],
            [
                "--isolated",
                "--constraints",
                str(constraint),
                extra["name"],
                extra["value"],
                f"{name}@{version}",
            ],
            cwd,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--registry-wheel-dir", type=Path)
    asyncio.run(main(parser.parse_args().registry_wheel_dir))
