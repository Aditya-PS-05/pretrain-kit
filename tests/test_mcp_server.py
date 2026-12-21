"""End-to-end test of pack/mcp_server.py over stdio, using the MCP SDK's own client.

Skipped unless the `mcp` package is installed:
    uv run --no-project --python 3.12 --with pytest --with "mcp>=2.4,<3" pytest tests/test_mcp_server.py -q
"""

import asyncio
import shlex
import sys
from pathlib import Path

import pytest

pytest.importorskip("mcp")

from mcp import ClientSession  # noqa: E402
from mcp.client.stdio import StdioServerParameters, stdio_client  # noqa: E402

from test_ptk import FAKE_TRAIN  # noqa: E402

SERVER = Path(__file__).resolve().parent.parent / "pack" / "mcp_server.py"


def text_of(result):
    return "\n".join(block.text for block in result.content if hasattr(block, "text"))


async def session_script(cwd):
    params = StdioServerParameters(command=sys.executable, args=[str(SERVER)], cwd=str(cwd))
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            names = sorted(tool.name for tool in (await session.list_tools()).tools)
            train = "%s train.py --seed {seed} " % shlex.quote(sys.executable)
            better = text_of(await session.call_tool("compare_runs", {
                "baseline": train + "--base 1.0", "candidate": train + "--base 0.8", "metric": "val_loss"}))
            bad = text_of(await session.call_tool("compare_runs", {
                "baseline": "python train.py", "candidate": train, "metric": "val_loss"}))
            pinned = text_of(await session.call_tool("guard_files", {"paths": ["train.py"]}))
            table = text_of(await session.call_tool("report", {}))
            return names, better, bad, pinned, table


def test_server_over_stdio(tmp_path):
    (tmp_path / "train.py").write_text(FAKE_TRAIN)
    names, better, bad, pinned, table = asyncio.run(session_script(tmp_path))
    assert names == ["compare_runs", "guard_check", "guard_files", "report", "verify_claim"]
    assert "verdict: better" in better
    assert bad.startswith("error:") and "{seed}" in bad
    assert "pinned 1 file(s)" in pinned
    assert "unverified" in table
    assert (tmp_path / ".ptk" / "ledger.jsonl").is_file()
