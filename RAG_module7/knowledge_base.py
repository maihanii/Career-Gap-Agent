import json
from functools import lru_cache
from pathlib import Path
from RAG_module7.schemas import RetrievedDocument

DATA_PATH = Path(__file__).resolve().parent / "data" / "knowledge_base.json"


@lru_cache(maxsize=1)
def load_knowledge_base() -> list[RetrievedDocument]:
    if not DATA_PATH.exists():
        return []

    with open(DATA_PATH, "r", encoding="utf-8") as file:
        data = json.load(file)

    return [RetrievedDocument(**item) for item in data]
