import asyncio
import json

from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from src.guardrails import InputGuardrails


class MCPToolClient:

    ALLOWED_TOOLS = {
        "document_retrieval",
        "sql_retrieval",
        "web_search"
    }

    # ==============================
    # Initialization
    # ==============================

    def __init__(self, timeout_seconds=180):

        if timeout_seconds <= 0:

            raise ValueError(
                "Invalid MCP timeout."
            )

        self.timeout_seconds = timeout_seconds

        self.url = "http://127.0.0.1:8765/mcp"

    # ==============================
    # Parse MCP response
    # ==============================

    def parse_response(self, result, tool_name):

        if result.isError:

            raise RuntimeError(
                f"MCP tool failed: {tool_name}"
            )

        payload = result.structuredContent

        # Fallback to JSON text

        if payload is None:

            if len(result.content) != 1:

                raise ValueError(
                    "Invalid MCP response."
                )

            content = getattr(
                result.content[0],
                "text",
                None
            )

            if not isinstance(content, str):

                raise ValueError(
                    "Invalid MCP content."
                )

            try:

                payload = json.loads(content)

            except json.JSONDecodeError:

                raise ValueError(
                    "Invalid MCP JSON response."
                ) from None

        if not isinstance(payload, dict):

            raise ValueError(
                "Invalid MCP payload."
            )

        # Handle wrapped structured results

        if (
            set(payload) == {"result"}
            and isinstance(payload["result"], dict)
        ):

            payload = payload["result"]

        # Preserve SQL result format

        if tool_name == "sql_retrieval":

            return payload

        # Preserve document and web result format

        results = payload.get("results")

        if not isinstance(results, list):

            raise ValueError(
                "Invalid MCP results."
            )

        return results

    # ==============================
    # Asynchronous MCP invocation
    # ==============================

    async def invoke_async(self, tool_name, query):

        # Validate selected tool

        if (
            not isinstance(tool_name, str)
            or tool_name not in self.ALLOWED_TOOLS
        ):

            raise ValueError(
                "Unauthorized MCP tool."
            )

        # Validate user query

        query = InputGuardrails.validate_question(
            query
        )

        try:

            async with asyncio.timeout(
                self.timeout_seconds
            ):

                # Connect to local MCP server

                async with streamable_http_client(
                    self.url
                ) as (read, write, _):

                    async with ClientSession(
                        read,
                        write
                    ) as session:

                        # Initialize MCP session

                        await session.initialize()

                        # Execute selected tool

                        result = await session.call_tool(
                            tool_name,
                            {
                                "query": query
                            }
                        )

                        # Return normalized result

                        return self.parse_response(
                            result,
                            tool_name
                        )

        except TimeoutError:

            raise TimeoutError(
                f"MCP tool '{tool_name}' timed out "
                f"after {self.timeout_seconds} seconds."
            ) from None

    # ==============================
    # Synchronous invocation
    # for LangGraph
    # ==============================

    def invoke(self, tool_name, query):

        try:

            asyncio.get_running_loop()

        except RuntimeError:

            pass

        else:

            raise RuntimeError(
                "An asyncio event loop is already running. "
                "Use await invoke_async() instead."
            )

        return asyncio.run(
            self.invoke_async(
                tool_name,
                query
            )
        )