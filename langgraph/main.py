from langgraph.graph import StateGraph
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import START, END
from pprint import pprint
import json
from pathlib import Path
from graph import (
    MyState,
    ResearcherNode,
    CoderNode,
    SupervisorNode,
    supervisor_router,
)

# ---------------------------
# Visualize the graph
# ---------------------------

def visualize(graph, output_file_name):
    output_file_name = Path(__file__).resolve().parent / output_file_name
    png = graph.get_graph().draw_mermaid_png()
    with open(output_file_name, "wb") as output_file:
        output_file.write(png)
 

async def main():

    # ---------------------------
    # Define the graph
    # ---------------------------
    workflow = StateGraph(MyState)

    workflow.add_node("researcher", ResearcherNode)
    workflow.add_node("coder", CoderNode)
    workflow.add_node("supervisor", SupervisorNode)

    workflow.add_edge(START, "supervisor")
    workflow.add_conditional_edges(
        "supervisor",
        supervisor_router,
        {
            "researcher": "researcher",
            "coder": "coder",
            "supervisor": "supervisor",
            "__end__": END,
        },
    )
    workflow.add_edge("coder", "supervisor")
    workflow.add_edge("researcher", "supervisor")

    # Graph object
    graph = workflow.compile()

    # Visualize the graph
    visualize(graph, "graph.png")

    # ---------------------------
    # Run the graph
    # ---------------------------

    #input_message = "Zjisti kolika let se dožívá kůň?"
    #input_message = "Ulož Python script pro výpočet faktoriálu."
    #input_message = "Udělej skript pro výpočet přepony pravoúhlého trojúhelníku ."
    #input_message = "Zjisti kolika let se dožívá dané zvíře. Ptej se mě opakovaně které, dokud neřeknu „dost“."
    input_message = "Ulož mi do souboru program, který zobrazí graf průměrné hmotnosti člověka v závislosti na věku (od malých dětí až po staré důchodce)." \
    " Budou tam dvě datové čáry v kilogramech, jedna pro muže a jedna pro ženy. Dej si pozor, aby čísla byla fakticky správná. Nic si nevymýšlej, uveď zdroje. "

    print(f"\n{'='*60}")
    #print(f"💬 {input_message}")
    input_message = input("📌 Zadej úkol: ")   
    print(f"{'='*60}")

    conversation = {
        "messages": [
            {
                "role": "user",
                "content": input_message,
            }
        ],
    }
  

    def parse_mcp_tool_name(tool_name: str) -> tuple[str | None, str]:
        """
        Parse MCP tool name to extract server name and actual tool name.

        Args:
            tool_name: Full tool name (e.g., "tavily_tavily_search" or "regular_tool").
                With 2+ servers in one config, fastmcp names each tool "{server}_{tool}".

        Returns:
            Tuple of (server_name, actual_tool_name).
            server_name is None if not an MCP tool (or the only server in its config).
        """
        for server_name in ("tavily", "arxiv", "python"):  # the MCP servers in this lesson
            if tool_name.startswith(f"{server_name}_"):
                return server_name, tool_name.removeprefix(f"{server_name}_")
        return None, tool_name

    async for chunk in graph.astream(
        conversation,
        # the default limit is 10007 steps - a supervisor that never says "finish"
        # would call the model thousands of times. Stop it much earlier
        # (the agents inside the nodes get the same limit for their tool loop).
        {"recursion_limit": 50},
        stream_mode="updates",
        subgraphs=True,
    ):
        if isinstance(chunk, tuple) and len(chunk) == 2:
            namespace, data = chunk

            if namespace:
                subgraph_name = (
                    namespace[-1].split(":")[0]
                    if ":" in namespace[-1]
                    else namespace[-1]
                )
            else:
                subgraph_name = "main"

            if isinstance(data, dict):
                for node_name, node_data in data.items():
                    print(f"\n{'='*60}")
                    print(f"🔷 [{subgraph_name}] Node: {node_name}")
                    print(f"{'='*60}")

                    if "messages" in node_data:
                        messages = node_data["messages"]
                        if not isinstance(messages, list):
                            messages = [messages]

                        for message in messages:
                            print(f"\n📌 {type(message).__name__}")

                            if isinstance(message, AIMessage):
                                if message.content:
                                    print(f"💬 {message.content}")

                                if message.tool_calls:
                                    print("\n🔧 Tool Calls:")
                                    for tc in message.tool_calls:
                                        server_name, tool_name = parse_mcp_tool_name(
                                            tc["name"]
                                        )

                                        if server_name:
                                            print(f"   └─ [{server_name}] {tool_name}")
                                        else:
                                            print(f"   └─ {tool_name}")

                                        print(f"      {tc['args']}")

                            elif isinstance(message, ToolMessage):
                                tool_name = getattr(message, "name", "unknown")
                                server_name, actual_tool_name = parse_mcp_tool_name(
                                    tool_name
                                )

                                if server_name:
                                    print(
                                        f"✅ [{server_name}] {actual_tool_name} Result:"
                                    )
                                else:
                                    print(f"✅ {actual_tool_name} Result:")

                                result = str(message.content)[:500]
                                print(
                                    f"   {result}{'...' if len(str(message.content)) > 500 else ''}"
                                )


if __name__ == "__main__":
    import asyncio

    asyncio.run(main())
