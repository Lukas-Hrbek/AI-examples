import os
from dotenv import find_dotenv, load_dotenv
from langchain_openai import ChatOpenAI


load_dotenv(find_dotenv())

LLM_API_KEY = os.getenv("LLM_API_KEY")
LLM_MODEL = os.getenv("LLM_MODEL")
LLM_URL = os.getenv("LLM_URL")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")


def require_setting(value: str | None, name: str) -> str:
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


def create_llm() -> ChatOpenAI:
    return ChatOpenAI(
        api_key=require_setting(LLM_API_KEY, "LLM_API_KEY"),
        model=require_setting(LLM_MODEL, "LLM_MODEL"),
        base_url=require_setting(LLM_URL, "LLM_URL"),
        temperature=0,
    )
