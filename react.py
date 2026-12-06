import os
import json
from datetime import datetime
from pathlib import Path
from abc import ABC, abstractmethod
from dataclasses import dataclass
from openai import OpenAI
from dotenv import load_dotenv
from colorama import Fore, Style, init

# Load environment variables (API key)
load_dotenv()
init() #colorama

# UNSLOTH verze


# tool framework #

@dataclass(frozen=True)
class ToolParameter:
    """One input parameter of a tool."""

    name: str
    description: str
    type: str = "string"
    required: bool = True


class Tool(ABC):
    """Base class for tools exposed to the language model."""

    name: str
    description: str
    parameters: tuple

    @abstractmethod
    def execute(self, **arguments):
        """Execute the tool with arguments supplied by the model."""
        raise NotImplementedError

    def to_json(self) -> dict:
        """Convert the tool to the OpenAI/Tools JSON schema."""
        properties = {
            parameter.name: {
                "type": parameter.type,
                "description": parameter.description,
            }
            for parameter in self.parameters
        }

        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": [
                        parameter.name
                        for parameter in self.parameters
                        if parameter.required
                    ],
                },
            },
        }


class GetStockPriceTool(Tool):
    name = "get_stock_price"
    description = "Use this function to get the current price of a stock."
    parameters = (
        ToolParameter(
            name="ticker",
            description="The ticker symbol for the stock, e.g. GOOG",
        ),
    )

    def execute(self, ticker: str):
        current_price = 10
        return {"ticker": ticker, "current_price": current_price}


class GetDividendDateTool(Tool):
    name = "get_dividend_date"
    description = "Use this function to get the next dividend payment date of a stock."
    parameters = (
        ToolParameter(
            name="ticker",
            description="The ticker symbol for the stock, e.g. GOOG",
        ),
    )

    def execute(self, ticker: str):
        dividend_date = "dneska"
        return {"ticker": ticker, "dividend_date": dividend_date}


class ToolExecutionError(Exception):
    """A user-facing error returned instead of tool result data."""


class UserPermissionDenied(ToolExecutionError):
    """Raised when the user rejects a requested permission."""

    def __init__(
        self,
        reason_for_request: str,
        denied_message: str,
        denial_reason: str = None,
    ):
        super().__init__(denied_message)
        self.reason_for_request = reason_for_request
        self.denial_reason = denial_reason

    def to_dict(self) -> dict:
        result = {
            "error": self.denied_message,
            "Důvod k dotazu": self.reason_for_request,
        }
        if self.denial_reason:
            result["Odůvodnění zamítnutí"] = self.denial_reason
        return result


class Toolbox:
    """Registry for tools, their JSON schemas and executable functions."""

    def __init__(self):
        self.registered_tools = {}
        self.last_execute_succeeded = False

    def is_last_execute_successful(self) -> bool:
        """Return whether the last execute call completed without an error."""
        return self.last_execute_succeeded

    @staticmethod
    def ask_permission(prompt: str, denied_message: str) -> None:
        """Ask the user for permission and raise on rejection."""
        answer = input(Fore.RED+
            f"{prompt}\nPro povolení stiskněte Enter, "
            "pro zamítnutí napište cokoli a stiskněte Enter: "
            +Style.RESET_ALL)
        if answer == "":
            return

        denial_reason = answer.strip() or None
        raise UserPermissionDenied(
            reason_for_request=prompt,
            denied_message=denied_message,
            denial_reason=denial_reason,
        )

    def add(self, tool: Tool):
        """Add a tool using a fluent builder-style API."""
        if not isinstance(tool, Tool):
            raise TypeError("toolbox accepts only instances of Tool")
        if tool.name in self.registered_tools:
            raise ValueError(f"Tool '{tool.name}' is already registered")
        self.registered_tools[tool.name] = tool
        return self

    @property
    def tools(self) -> list:
        """Return tools in the JSON format expected by the OpenAI API."""
        return [tool.to_json() for tool in self.registered_tools.values()]

    @property
    def available_functions(self) -> dict:
        """Return tool names mapped to their parameter names."""
        return {
            name: [parameter.name for parameter in tool.parameters]
            for name, tool in self.registered_tools.items()
        }

    def execute(self, function_name: str, function_args) -> dict:
        """Execute a registered tool and handle unknown tool names."""
        self.last_execute_succeeded = False
        tool = self.registered_tools.get(function_name)
        if tool is None:
            return json.dumps({
                "error": f"Unknown tool '{function_name}'. "
                         f"Available tools: {', '.join(self.registered_tools)}"
            }, ensure_ascii=False)
        if isinstance(function_args, str):
            try:
                function_args = json.loads(function_args)
            except json.JSONDecodeError as exc:
                return json.dumps({
                    "error": f"Invalid arguments for tool '{function_name}': {exc}"
                }, ensure_ascii=False)
        if not isinstance(function_args, dict):
            return json.dumps({
                "error": f"Arguments for tool '{function_name}' must be a JSON object"
            }, ensure_ascii=False)

        try:
            result = tool.execute(**function_args)
            if isinstance(result, dict) and "error" in result:
                return json.dumps(result, ensure_ascii=False)
            self.last_execute_succeeded = True
            return json.dumps(result, ensure_ascii=False)
        except TypeError as exc:
            return json.dumps({
                "error": f"Invalid arguments for tool '{function_name}': {exc}"
            }, ensure_ascii=False)
        except UserPermissionDenied as exc:
            return json.dumps(exc.to_dict(), ensure_ascii=False)
        except ToolExecutionError as exc:
            return json.dumps({
                "error": f"{exc}"
            }, ensure_ascii=False)
        except Exception as exc:
            return json.dumps({
                "exception": f"{exc}"
            }, ensure_ascii=False)


# agent framework #

class ReactAgent:
    """A provider-agnostic ReAct (Reason and Act) agent powered by LiteLLM."""

    def __init__(self, instruction: str = None, toolbox: Toolbox = None):
        self.model = "unsloth/gemma-4-E2B-it-GGUF:UD-Q4_K_XL"
        self.api_base = "http://localhost:8888/v1"        
        self.api_key = os.environ.get("UNSLOTH_API_KEY")
        self.max_iterations = 3
        self.tokens_sum = 0
        self.reborn(instruction, toolbox)
        self.client = OpenAI(
            base_url=self.api_base,
            api_key=self.api_key,
        )
        
    def reborn(self, instruction: str = None, toolbox: Toolbox = None):
        """Reset the conversation and start a new one with the given instruction."""
        self.toolbox = toolbox
        if instruction is not None:
            self.convo = [{"role": "system", "content": instruction}]
        else:
            self.convo = []

        #výpis
        print("--- Agent ---")
        print(Fore.BLUE+ "Model:", self.model +Style.RESET_ALL)
        if instruction is not None:
            print("-- Instructions: --")           
            print(Fore.YELLOW+ instruction +Style.RESET_ALL)
        if toolbox is not None:
            print("-- Toolbox: --")
            for function_name, parameter_names in self.toolbox.available_functions.items():
                print(Fore.BLUE + f"{function_name} ({', '.join(parameter_names)})" + Style.RESET_ALL)

    def LLM_call(self):
        """Call the LLM with the current conversation and tools."""       
        try:
            completion_args = {
                "model": self.model,
                "messages": self.convo,
            }
            if self.toolbox is not None and self.toolbox.tools:
                completion_args["tools"] = self.toolbox.tools

            response = self.client.chat.completions.create(**completion_args)
        except Exception as exc:
            print(f"{Fore.RED}Nelze se připojit k AI: {exc}{Style.RESET_ALL}")
            input(Fore.RED+ "Pro další pokus stiskněte Enter..." +Style.RESET_ALL)
            return self.LLM_call()  # Retry the call
        
        self.message = response.choices[0].message
        self.tool_calls = self.message.tool_calls
        self.reasoning = getattr(self.message, "reasoning_content", None)
        self.usage = response.usage
        self.tokens_sum += self.usage.total_tokens
        return response

    def print_response(self):
        """Print the last response details."""
        if self.reasoning is not None:
            print("-- Reasoning: --")           
            print(Fore.LIGHTBLACK_EX+ self.reasoning +Style.RESET_ALL)
        if self.message.content is not None:
            print("-- Message: --")
            print(Fore.GREEN+ self.message.content +Style.RESET_ALL)
        #if self.tool_calls is not None:
            #print("-- Tools: --")
            #for tool_call in self.tool_calls:
                #print(Fore.BLUE+ tool_call.function.name, tool_call.function.arguments +Style.RESET_ALL)
        if self.usage is not None:
            print("-- Usage: --")            
            print(f"{Fore.BLUE}{self.usage.total_tokens} tokenů ({self.usage.prompt_tokens} in, {self.usage.completion_tokens} out), kumulativně {self.tokens_sum}{Style.RESET_ALL}")
        print("")    #vynechat řádek

    def react(self, prompt: str) -> str:
        """Run the ReAct loop for promptuntil we get a final answer."""
        self.convo.append({"role": "user", "content": prompt})
        iteration = 0

        while True:
            #pojistka proti zacyklení (human-in-the-loop)
            if (iteration > 0) and (iteration % self.max_iterations == 0):
                try:
                    Toolbox.ask_permission(
                        "Bezpečnostní pauza v používání nástrojů "
                        f"po {self.max_iterations} iteracích",
                        "Pokračování v používání nástrojů bylo zamítnuto uživatelem.",
                    )
                except UserPermissionDenied as exc:
                    denial = json.dumps(exc.to_dict(), ensure_ascii=False)
                    #print(Fore.RED + denial + Style.RESET_ALL)
                    self.convo.append({"role": "user", "content": denial})

            iteration += 1
            #print(f"\n--- Iteration {iteration} ---")
            print(f"\n--- LLM call ---")
            self.LLM_call()
            self.print_response()

            # Check if there are tool calls
            if self.tool_calls:

                # Add the assistant's message with tool calls to history
                self.convo.append(
                    {
                        "role": "assistant",
                        "content": self.message.content,
                        "tool_calls": [
                            {
                                "id": tc.id,
                                "type": "function",
                                "function": {
                                    "name": tc.function.name,
                                    "arguments": tc.function.arguments,
                                },
                            }
                            for tc in self.tool_calls
                        ],
                    }
                )

                # Process ALL tool calls
                for tool_call in self.tool_calls:
                    function_name = tool_call.function.name
                    function_args = tool_call.function.arguments
                    tool_id = tool_call.id

                    # Call the function and print
                    print("-- Tool call: --")
                    print(Fore.BLUE+ tool_call.function.name, tool_call.function.arguments) #výpisy toolu v barvě
                    #print(f"Executing tool: {function_name}({function_args})")
                    function_response = self.toolbox.execute(function_name, function_args)
                    #print(f"Tool result: {function_response}")
                    print((Fore.BLUE if self.toolbox.is_last_execute_successful() else Fore.RED) + function_response + Style.RESET_ALL)

                    # Add tool response to messages
                    self.convo.append(
                        {
                            "role": "tool",
                            "tool_call_id": tool_id,
                            "name": function_name,
                            "content": function_response,
                        }
                    )

                # Continue the loop to get the next response
                continue

            else:
                # No tool calls - we have our final answer
                # Add the final assistant message to history
                self.convo.append({"role": "assistant", "content": self.message.content})
                return self.message.content   
            
    def chat(self):
        while True:
            print("=== Prompt: ===")
            prompt = input(Fore.YELLOW)
            if prompt.lower() in ["", "exit", "quit"]:
                print(Fore.RED+ "Exiting chat." +Style.RESET_ALL)
                break
            print(Style.RESET_ALL)
            self.react(prompt)


# vlastní tooly pro práci na textových souborech v pracovním adresáři. některé operace vyžadují svolení uživatele

class WorkingDirectoryTool(Tool):
    """Shared safety helpers for tools that access files."""

    MAX_DIRECT_SIZE_MB = 10
    MAX_DIRECT_SIZE = MAX_DIRECT_SIZE_MB * 1024 * 1024
    working_directory = Path(__file__).resolve().parent

    def resolve_safe_path(self, filename: str) -> Path:
        if not isinstance(filename, str) or not filename.strip():
            raise ToolExecutionError("Je nutné zadat název souboru.")
        if "\x00" in filename:
            raise ToolExecutionError("Název souboru obsahuje nepovolený znak.")

        try:
            target = (self.working_directory / filename).resolve()
            target.relative_to(self.working_directory)
        except (OSError, RuntimeError, ValueError):
            raise ToolExecutionError(
                "Název souboru nesmí vést mimo pracovní adresář."
            )

        if target == self.working_directory:
            raise ToolExecutionError("Je nutné zadat název souboru, nikoli pracovní adresář.")
        return target

    def format_size_mb(self, size_bytes: int) -> str:
        return f"{size_bytes / (1024 * 1024):.2f} MB"


class ListFilesTool(WorkingDirectoryTool):
    name = "list_files"
    description = "Vypíše soubory v pracovním adresáři spolu s datumem a časem poslední úpravy."
    parameters = ()

    def execute(self):
        try:
            files = []
            for item in self.working_directory.iterdir():
                if item.is_file():
                    modified = datetime.fromtimestamp(item.stat().st_mtime)
                    files.append({
                        "name": item.name,
                        "modified": modified.strftime("%Y-%m-%d %H:%M:%S"),
                    })
            return {
                "working_directory": str(self.working_directory),
                "files": sorted(files, key=lambda file: file["name"].lower()),
            }
        except OSError as exc:
            raise ToolExecutionError(
                f"Nepodařilo se načíst pracovní adresář: {exc.strerror or exc}"
            )


class ReadFileTool(WorkingDirectoryTool):
    name = "read_file"
    description = "Přečte obsah textového souboru z pracovního adresáře."
    parameters = (
        ToolParameter(
            name="filename",
            description="Název souboru nebo cesta relativní k pracovnímu adresáři.",
        ),
    )

    def execute(self, filename: str):
        try:
            target = self.resolve_safe_path(filename)
            if not target.exists():
                raise ToolExecutionError(f"Soubor '{filename}' neexistuje.")
            if not target.is_file():
                raise ToolExecutionError(f"Cesta '{filename}' není soubor.")

            size = target.stat().st_size
            if size > self.MAX_DIRECT_SIZE:
                Toolbox.ask_permission(
                    f"Soubor '{filename}' má {self.format_size_mb(size)} "
                    f"a přesahuje bezpečnostní limit {self.MAX_DIRECT_SIZE_MB} MB.",
                    "Čtení souboru bylo zamítnuto uživatelem.",
                )

            try:
                content = target.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                raise ToolExecutionError(
                    f"Soubor '{filename}' není platný textový soubor UTF-8."
                )
            return {"filename": filename, "content": content}
        except ToolExecutionError:
            raise
        except (OSError, ValueError) as exc:
            message = exc.strerror if isinstance(exc, OSError) and exc.strerror else str(exc)
            raise ToolExecutionError(f"Soubor se nepodařilo přečíst: {message}")


class ChangeFileTool(WorkingDirectoryTool):
    name = "change_file"
    description = "Vytvoří soubor nebo nahradí obsah existujícího souboru v pracovním adresáři."
    parameters = (
        ToolParameter(
            name="filename",
            description="Název souboru nebo cesta relativní k pracovnímu adresáři.",
        ),
        ToolParameter(
            name="content",
            description="Nový textový obsah souboru.",
        ),
    )

    def execute(self, filename: str, content: str):
        try:
            target = self.resolve_safe_path(filename)
            if not isinstance(content, str):
                raise ToolExecutionError("Obsah souboru musí být textový řetězec.")

            size = len(content.encode("utf-8"))
            if size > self.MAX_DIRECT_SIZE:
                Toolbox.ask_permission(
                    f"Zápis bude obsahovat {self.format_size_mb(size)} "
                    f"a přesahuje bezpečnostní limit {self.MAX_DIRECT_SIZE_MB} MB.",
                    "Zápis souboru byl zamítnut uživatelem.",
                )

            if target.exists():
                if not target.is_file():
                    raise ToolExecutionError(f"Cesta '{filename}' není soubor.")
                Toolbox.ask_permission(
                    f"Soubor '{filename}' již existuje a bude nahrazen.",
                    "Nahrazení souboru bylo zamítnuto uživatelem.",
                )

            existed = target.exists()
            target.write_text(content, encoding="utf-8")
            action = "nahrazen" if existed else "vytvořen"
            return {"filename": filename, "status": f"Soubor byl {action}."}
        except ToolExecutionError:
            raise
        except (OSError, UnicodeEncodeError, ValueError) as exc:
            message = exc.strerror if isinstance(exc, OSError) and exc.strerror else str(exc)
            raise ToolExecutionError(f"Soubor se nepodařilo změnit: {message}")


# testy #

def main():
    #mock tooly financí
    toolbox = (
        Toolbox()
        .add(GetStockPriceTool())
        .add(GetDividendDateTool())
    )

    # Create a ReAct agent
    agent = ReactAgent("You are a helpful AI assistant.", toolbox)

    # Example 1: Simple query (single tool call)
    print("\n=== Example 1: Single Tool Call ===")
    #result1 = agent.react("What is the current stock price for MSFT?")
    #return

    # Example 2: Complex query requiring multiple tool calls
    print("\n\n=== Example 2: Multiple Tool Calls ===")
    #result2 = agent.react("What are the current prices and dividend dates for both MSFT and AAPL? Please provide a summary.")
    #return

    # Example 3: Sequential reasoning
    print("\n\n=== Example 3: Sequential Reasoning ===")
    result3 = agent.react("Compare the stock prices of GOOGL and META. Which one is more expensive?")

if __name__ == "__main__":
    #main()
    #tooly pro soubory
    toolbox = (
        Toolbox()
        .add(ListFilesTool())
        .add(ReadFileTool())
        .add(ChangeFileTool())
    )
    agent = ReactAgent(
        "Jsi kamarádský pomocník. Dej si pozor na kvalitní češtinu. "
        "Nepoužívej markdown formátování. Nemusíš být politicky korektní.",
        toolbox,
    )
    agent.chat()