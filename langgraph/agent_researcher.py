from langchain.agents import create_agent
from langchain.mcp import MCPAdapter  # beta: the import prints a LangChainBetaWarning
from fastmcp.client.group import ClientGroup
from settings import TAVILY_API_KEY, create_llm, require_setting


async def get_research_mcp_tools():
    """Load tools from Tavily MCP server."""
    # Two servers -> ClientGroup: one MCP client per server. Every tool name
    # gets its server as a prefix (tavily_..., arxiv_...), and each tool call
    # goes to the server that owns the tool.
    servers = ClientGroup.from_config(
        {
            "mcpServers": {
                "tavily": {
                    "url": (
                        "https://mcp.tavily.com/mcp/?tavilyApiKey="
                        f"{require_setting(TAVILY_API_KEY, 'TAVILY_API_KEY')}"
                    ),
                },
            }
        }
    )
    mcp = MCPAdapter(servers)
    # Both servers are stateless (arxiv keeps its papers on disk), so the
    # connection can close here: each tool call opens its own MCP session.
    async with mcp:
        tools = await mcp.list_tools()
    return tools, mcp


async def create_researcher_agent():

    # tools
    research_tools, _ = await get_research_mcp_tools()

    # model
    llm = create_llm()

    # agent
    researcher_agent = create_agent(
        model=llm,  
        tools=research_tools,  
        system_prompt="You are a web researcher. Try to find out all relevant facts." \
        " Just provide the data — ideally verified from multiple sources. You're just a subagent; leave all the coding and file handling to another subagent!"  
    )

    return researcher_agent
