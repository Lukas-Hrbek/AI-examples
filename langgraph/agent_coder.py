from pathlib import Path
from langchain.agents import create_agent
from langchain.tools import tool
from settings import create_llm


_PROJECT_DIRECTORY = Path(__file__).resolve().parent
#_PROJECT_DIRECTORY = Path(".").resolve()
_CODER_WORKSPACE = _PROJECT_DIRECTORY / "coder_workspace"


def _resolve_workspace_path(path: str) -> Path:
    workspace = _CODER_WORKSPACE.resolve()
    if workspace != _CODER_WORKSPACE:
        raise RuntimeError("The coder workspace must not resolve through a symlink.")

    resolved_path = (workspace / path).resolve()
    try:
        resolved_path.relative_to(workspace)
    except ValueError:
        raise ValueError("File paths must stay inside the coder workspace.") from None
    return resolved_path


@tool(parse_docstring=True)
def read_text_file(path: str) -> str:
    """Read a UTF-8 text file from coder_workspace.

    Return an explicit not-found message if the file or one of its parent
    directories does not exist.

    Args:
        path: Path relative to coder_workspace of the text file to read.
    """
    file_path = _resolve_workspace_path(path)
    try:
        return file_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return f"File not found in coder_workspace: {path}"


@tool(parse_docstring=True)
def write_text_file(path: str, content: str) -> str:
    """Write UTF-8 text to a file in coder_workspace, replacing its contents.

    Args:
        path: Path relative to coder_workspace; its parent directory must exist.
        content: Complete text to write, replacing any existing file contents.
    """
    _resolve_workspace_path(path).write_text(content, encoding="utf-8")
    return f"Wrote text file: {path}"


async def create_coder_agent():
    """Create a coder agent with tools for reading and writing workspace files."""

    coder_tools = [read_text_file, write_text_file]

    # model
    llm = create_llm()

    # agent
    coder_agent = create_agent(
        model=llm,
        tools=coder_tools,
        system_prompt="You are a coding subagent, you can write text or any code, prefered language is Python." \
        " Use the file tools to read and write UTF-8 text files (only inside the coder_workspace directory)." \
        " If you're missing any essential or factual information, don't make things up. In that case, you can decline the assignment and instead explain what information you need."       
    )

    return coder_agent
