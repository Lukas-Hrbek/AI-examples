from langchain.tools import tool
from settings import create_llm


# Tools = possible hand-offs
@tool("transfer_to_researcher", description="Ask the researcher for help. He can find the facts on the web.")
def transfer_to_researcher():
    """Transfer the task to the researcher."""
    return {"next": "researcher"}


@tool("transfer_to_coder", description="Ask the coder for help. He can read and write a local text files.")
def transfer_to_coder():
    """Transfer the task to the coder."""
    return {"next": "coder"}


# tool_choice="required" forces a tool call - so "we are done" must be a tool too,
# else the supervisor can never stop
@tool("finish", description="The user's request is fully done. End the conversation.")
def finish():
    """End the conversation."""
    return {"next": "__end__"}


@tool("ask_user", parse_docstring=True)
def ask_user(question: str) -> str:
    """Ask the user a question and return their answer.

    Args:
        question: A specific clarification needed to continue the user's request.
    """
    print(f"\nSupervisor question: {question}")
    return input("Your answer: ")


tools = [transfer_to_researcher, transfer_to_coder, ask_user, finish]


# model
llm = create_llm()

llm_with_tools = llm.bind_tools(tools, tool_choice="required")


# Prompt
members = ["researcher", "coder"]
system_prompt = (
    "You are a supervisor tasked with managing a conversation between the"
    " following workers: {members}. Given the following user request,"
    " plan subtasks for workers to fulfill the main request, so"
    " you should know which worker select to act next. Each worker will perform a"
    " subtask and respond with their results and status. If an important detail"
    " is missing, use ask_user tool to ask the user and continue with his answer."
    " When reqest is clear and completed, call the finish tool."
)

system_message = {"role": "system", "content": system_prompt.format(members=", ".join(members))}

# goes AFTER the conversation (see graph.py)
routing_question = {
    "role": "user",
    "content": "Given the conversation above, who should act next?"
    " Or are we done? Select one of: {members}, or call finish (when you are sure that everything is complete)".format(
        members=", ".join(members)
    ),
}
