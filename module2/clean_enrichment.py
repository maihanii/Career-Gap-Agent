"""Clean duplicate career records from the enrichment dataset."""

import json
from collections import Counter, defaultdict
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent

INPUT_PATH = BASE_DIR / "data" / "career_enrichment.json"
OUTPUT_PATH = BASE_DIR / "data" / "career_enrichment_cleaned.json"

KEEP_OCCURRENCE = {
    "http://data.europa.eu/esco/occupation/4d27152a-a8ee-4f5a-9f93-a2fb4fb2b2e3": 0,
    "http://data.europa.eu/esco/occupation/5d601b40-7e0e-404e-bbff-bb98e147437c": 0,
    "http://data.europa.eu/esco/occupation/ad404c6b-291f-439e-9ad4-c93ddabd3c13": 0,
    "http://data.europa.eu/esco/occupation/b4bff870-5c8f-4c33-b07f-f04d79830633": 1,
}


def clean_enrichment():
    with open(INPUT_PATH, "r", encoding="utf-8") as file:
        careers = json.load(file)

    grouped = defaultdict(list)

    for career in careers:
        grouped[career["career_id"]].append(career)

    duplicate_ids = {
        career_id
        for career_id, records in grouped.items()
        if len(records) > 1
    }

    if duplicate_ids != set(KEEP_OCCURRENCE):
        raise ValueError(
            "Unexpected duplicate IDs found. "
            "Review the duplicates before cleaning."
        )

    cleaned_careers = []

    for career_id, records in grouped.items():

        if career_id in KEEP_OCCURRENCE:
            if len(records) != 2:
                raise ValueError(
                    f"Expected exactly 2 records for {career_id}"
                )

            selected_index = KEEP_OCCURRENCE[career_id]
            selected_record = records[selected_index]

            cleaned_careers.append(selected_record)

        else:
            cleaned_careers.append(records[0])

    cleaned_ids = [
        career["career_id"]
        for career in cleaned_careers
    ]

    if len(cleaned_ids) != len(set(cleaned_ids)):
        raise ValueError("Duplicates still exist after cleaning.")

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(
            cleaned_careers,
            file,
            ensure_ascii=False,
            indent=2
        )

    print("Enrichment cleaning completed!")
    print("Original records:", len(careers))
    print("Cleaned records:", len(cleaned_careers))
    print("Unique Career IDs:", len(set(cleaned_ids)))
    print("Duplicates remaining:", len(cleaned_ids) - len(set(cleaned_ids)))
    print("Output file:", OUTPUT_PATH)

if __name__ == "__main__":
    clean_enrichment()
