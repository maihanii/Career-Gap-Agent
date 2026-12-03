"""Load career data from ESCO and merge AI-generated enrichment."""

import json
from functools import lru_cache
from pathlib import Path
from module2.schemas import CareerSchema

DATA_DIR = Path(__file__).resolve().parent / "data"
DATASET_PATH = DATA_DIR / "esco_career_dataset.json"
ENRICHMENT_PATH = DATA_DIR / "career_enrichment_cleaned.json"

ENRICHMENT_FIELDS = (
    "relevant_project_keywords",
    "relevant_experience_keywords",
    "relevant_education_fields",
    "career_direction_keywords",
)

@lru_cache(maxsize=2)
def load_careers(
    dataset_path: str | Path = DATASET_PATH,
    enrichment_path: str | Path = ENRICHMENT_PATH,
) -> list[CareerSchema]:
    """Load ESCO careers and merge enrichment data.

    Cached: the two JSON files (about 10 MB) are read once per process.
    Treat the returned list as read-only.
    """

    dataset_file = Path(dataset_path)
    enrichment_file = Path(enrichment_path)

    if not dataset_file.is_file():
        raise FileNotFoundError(f"Career dataset not found: {dataset_file}")

    if not enrichment_file.is_file():
        raise FileNotFoundError(f"Career enrichment not found: {enrichment_file}")

    with dataset_file.open("r", encoding="utf-8") as file:
        careers = json.load(file)

    with enrichment_file.open("r", encoding="utf-8") as file:
        enrichment_data = json.load(file)

    if isinstance(careers, dict):
        careers = careers.get("careers")

    if not isinstance(careers, list):
        raise ValueError("The career dataset must contain a list.")

    if not isinstance(enrichment_data, list):
        raise ValueError("The career enrichment must contain a list.")

    enrichment_by_id = {}

    for item in enrichment_data:
        if not isinstance(item, dict) or not item.get("career_id"):
            raise ValueError("Invalid career enrichment record.")

        career_id = item["career_id"]

        if career_id in enrichment_by_id:
            raise ValueError(f"Duplicate enrichment career_id: {career_id}")

        enrichment_by_id[career_id] = item

    merged_careers = []
    seen_careers = {}

    for career in careers:
        if not isinstance(career, dict) or not career.get("career_id"):
            raise ValueError("Invalid career dataset record.")

        career_id = career["career_id"]

        if career_id in seen_careers:
            if career != seen_careers[career_id]:
                raise ValueError(
                    f"Conflicting duplicate career_id: {career_id}"
                )
        else:
            seen_careers[career_id] = career

        merged = career.copy()
        enriched = enrichment_by_id.get(career_id, {})

        for field in ENRICHMENT_FIELDS:
            value = enriched.get(field)

            if isinstance(value, list) and value:
                merged[field] = value

        merged_careers.append(CareerSchema.model_validate(merged))

    return merged_careers