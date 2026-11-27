"""Generate career enrichment data using OpenRouter and ESCO."""

import json
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

BASE_DIR = Path(__file__).resolve().parent.parent

ENV_PATH = BASE_DIR / "module1" / ".env"

DATASET_PATH = (
    BASE_DIR
    / "module2"
    / "data"
    / "esco_career_dataset.json"
)

OUTPUT_PATH = (
    BASE_DIR
    / "module2"
    / "data"
    / "career_enrichment.json"
)

MAX_CAREERS = None

ENRICHMENT_FIELDS = [
    "relevant_project_keywords",
    "relevant_experience_keywords",
    "relevant_education_fields",
    "career_direction_keywords",
]

load_dotenv(ENV_PATH)

api_key = os.getenv("OPENROUTER_API_KEY")
model_name = os.getenv("OPENROUTER_MODEL")

if not api_key or not model_name:
    raise ValueError(
        "OpenRouter API key or model is missing from .env"
    )

llm = ChatOpenAI(
    model=model_name,
    base_url="https://openrouter.ai/api/v1",
    api_key=api_key,
    max_tokens=1000,
    temperature=0,
)

def build_prompt(career: dict) -> str:
    """Create a strict enrichment prompt for one career."""

    career_data = {
        "title": career.get("title", ""),
        "description": career.get("description", ""),
        "required_skills": career.get("required_skills", []),
        "optional_skills": career.get("optional_skills", []),
        "required_knowledge": career.get("required_knowledge", []),
    }

    return f"""
You are an expert in occupational analysis.

Your task is to enrich one ESCO occupation
for an AI-powered CV-to-career matching system.

CAREER DATA:
{json.dumps(career_data, ensure_ascii=False, indent=2)}

Generate these four categories:

1. relevant_project_keywords:
Specific practical projects that demonstrate the competencies
needed for this occupation.

2. relevant_experience_keywords:
Specific work tasks and responsibilities directly related
to this occupation.

3. relevant_education_fields:
Academic disciplines and fields of study relevant
to this occupation.

4. career_direction_keywords:
Closely related occupations, specializations,
and professional career paths.

STRICT RULES:
- Every keyword must be supported by the career data.
- Use the description, skills, and knowledge as evidence.
- Do not invent technologies, tools, or certifications.
- Do not add generic terms unrelated to this occupation.
- Do not repeat keywords across the same category.
- Use specific and meaningful English phrases.
- Do not generate a keyword just because it is common
  in the occupation's industry.
- If evidence is insufficient, return an empty list.
- Return between 3 and 8 items per category when evidence
  supports them. Never add irrelevant items to reach this number.

Return ONLY valid JSON:

{{
    "relevant_project_keywords": [],
    "relevant_experience_keywords": [],
    "relevant_education_fields": [],
    "career_direction_keywords": []
}}
"""

def parse_response(response) -> dict:
    """Parse and validate the generated JSON."""

    content = response.content

    if isinstance(content, list):
        content = "".join(
            block.get("text", "")
            if isinstance(block, dict)
            else str(block)
            for block in content
        )

    content = str(content).strip()

    if content.startswith("```"):
        content = content.split("\n", 1)[-1]
        content = content.rsplit("```", 1)[0].strip()

    start = content.find("{")
    end = content.rfind("}")

    if start == -1 or end == -1:
        raise ValueError("No JSON object found in LLM response.")

    result = json.loads(content[start:end + 1])

    validated_result = {}

    for field in ENRICHMENT_FIELDS:
        values = result.get(field, [])

        if not isinstance(values, list):
            raise ValueError(f"{field} must be a list.")

        if not all(isinstance(value, str) for value in values):
            raise ValueError(f"{field} must contain strings only.")

        # Remove empty values and duplicates.
        cleaned_values = []
        seen = set()

        for value in values:
            value = value.strip()

            if value and value.casefold() not in seen:
                cleaned_values.append(value)
                seen.add(value.casefold())

        validated_result[field] = cleaned_values

    return validated_result

def save_progress(results: list[dict]) -> None:
    """Save results safely after every career."""

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temp_path = OUTPUT_PATH.with_suffix(".tmp")

    with temp_path.open("w", encoding="utf-8") as file:
        json.dump(
            results,
            file,
            ensure_ascii=False,
            indent=4
        )

    temp_path.replace(OUTPUT_PATH)


def generate_enrichment() -> None:
    """Generate enrichment data for ESCO careers."""

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"ESCO dataset not found: {DATASET_PATH}"
        )

    with DATASET_PATH.open("r", encoding="utf-8") as file:
        careers = json.load(file)

    if not isinstance(careers, list):
        raise ValueError("ESCO dataset must contain a list.")

    if OUTPUT_PATH.exists():
        with OUTPUT_PATH.open("r", encoding="utf-8") as file:
            results = json.load(file)
    else:
        results = []

    processed_ids = {
        item["career_id"]
        for item in results
    }

    remaining_careers = [
        career
        for career in careers
        if career["career_id"] not in processed_ids
    ]

    if MAX_CAREERS is not None:
        remaining_careers = remaining_careers[:MAX_CAREERS]

    print(f"Total ESCO careers: {len(careers)}")
    print(f"Already processed: {len(processed_ids)}")
    print(f"To process now: {len(remaining_careers)}")

    for index, career in enumerate(remaining_careers, start=1):

        career_id = career["career_id"]
        title = career.get("title", "Unknown")

        print(
            f"\n[{index}/{len(remaining_careers)}] "
            f"Processing: {title}"
        )

        prompt = build_prompt(career)

        response = llm.invoke(prompt)

        enrichment = parse_response(response)

        result = {
            "career_id": career_id,
            "title": title,
            **enrichment,
        }

        results.append(result)

        save_progress(results)

        print("Saved successfully.")

    print("\nEnrichment generation finished.")
    print(f"Saved careers: {len(results)}")
    print(f"Output file: {OUTPUT_PATH}")

if __name__ == "__main__":
    generate_enrichment()
