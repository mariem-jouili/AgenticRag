import asyncio
import sys

from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def main():

    project_dir = Path(__file__).resolve().parents[1]

    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "src.mcp_server"],
        cwd=str(project_dir)
    )

    async with stdio_client(params) as (read, write):

        async with ClientSession(read, write) as session:

            await session.initialize()

            # ==============================
            # TEST 1: MCP tool discovery
            # ==============================

            print("\n=== TEST 1: MCP TOOL DISCOVERY ===")

            response = await session.list_tools()

            names = sorted(
                tool.name for tool in response.tools
            )

            print("Available MCP tools:", names)

            assert names == [
                "document_retrieval",
                "sql_retrieval",
                "web_search"
            ]

            print("TEST 1 PASSED!")

            # ==============================
            # TEST 2: Input security
            # ==============================

            print("\n=== TEST 2: INPUT SECURITY ===")

            result = await session.call_tool(
                "document_retrieval",
                {"query": ""}
            )

            assert result.isError, (
                "Empty question must be rejected."
            )

            print("Invalid input rejected.")
            print("TEST 2 PASSED!")

    print("\n" + "=" * 60)
    print("All MCP server tests passed!")
    print("=" * 60)


if __name__ == "__main__":

    asyncio.run(main())