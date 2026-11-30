import os
from functools import lru_cache
from pathlib import Path
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")

LLM_TIMEOUT_SECONDS = float(os.getenv("LLM_TIMEOUT_SECONDS", "60"))
LLM_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "2"))


@lru_cache(maxsize=4)
def get_llm(model: str | None = None) -> ChatOpenAI:
    api_key = os.getenv("OPENROUTER_API_KEY")
    model = model or os.getenv("OPENROUTER_MODEL")

    if not api_key or not model:
        raise RuntimeError(
            "OPENROUTER_API_KEY / OPENROUTER_MODEL are missing. "
            "Copy .env.example to module1/.env and fill them in."
        )

    return ChatOpenAI(
        model=model,
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
        temperature=0,
        timeout=LLM_TIMEOUT_SECONDS,
        max_retries=LLM_MAX_RETRIES,
    )


def __getattr__(name):
    if name == "llm":
        return get_llm()
    raise AttributeError(name)