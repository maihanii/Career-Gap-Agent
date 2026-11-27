import csv
import json
from pathlib import Path
from collections import defaultdict

ESCO_PATH = Path(__file__).parent / "data" / "esco_source"

MODULE2_PATH = Path(__file__).parent
OUTPUT_PATH = MODULE2_PATH / "data" / "esco_career_dataset.json"

def read_csv(filename):
    """Read an ESCO CSV file."""
    file_path = ESCO_PATH / filename

    with open(file_path, "r", encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))

def add_unique(items, value):
    """Add a value without creating duplicates."""
    value = value.strip()

    if value and value not in items:
        items.append(value)

def main():

    print("Loading ESCO files...")

    occupations = read_csv("occupations_en.csv")
    relations = read_csv("occupationSkillRelations_en.csv")

    print(f"Loaded {len(occupations)} occupations.")
    print(f"Loaded {len(relations)} relations.")

    occupation_relations = defaultdict(list)

    skipped_relations = 0

    for relation in relations:

        skill_type = relation["skillType"].strip()
        relation_type = relation["relationType"].strip()

        if not skill_type or relation_type not in ["essential", "optional"]:
            skipped_relations += 1
            continue

        occupation_uri = relation["occupationUri"]

        occupation_relations[occupation_uri].append(relation)

    career_dataset = []

    print("Converting occupations...")

    for occupation in occupations:

        if occupation["status"] != "released":
            continue

        if occupation["conceptType"] != "Occupation":
            continue

        occupation_uri = occupation["conceptUri"]

        career = {
            "career_id": occupation_uri,
            "title": occupation["preferredLabel"],
            "description": (
                occupation.get("description")
                or occupation.get("definition")
                or occupation.get("scopeNote")
                or ""
            ),
            "required_skills": [],
            "optional_skills": [],
            "required_knowledge": [],
            "optional_knowledge": [],
            "relevant_project_keywords": [],
            "relevant_experience_keywords": [],
            "relevant_education_fields": [],
            "career_direction_keywords": [],
            "source": "ESCO",
            "esco_uri": occupation_uri
        }

        related_items = occupation_relations.get(occupation_uri, [])

        for relation in related_items:

            relation_type = relation["relationType"]
            skill_type = relation["skillType"]
            skill_label = relation["skillLabel"]

            if skill_type == "skill/competence":

                if relation_type == "essential":
                    add_unique(career["required_skills"], skill_label)

                elif relation_type == "optional":
                    add_unique(career["optional_skills"], skill_label)

            elif skill_type == "knowledge":

                if relation_type == "essential":
                    add_unique(career["required_knowledge"], skill_label)

                elif relation_type == "optional":
                    add_unique(career["optional_knowledge"], skill_label)

        career_dataset.append(career)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(
            career_dataset,
            file,
            ensure_ascii=False,
            indent=2
        )

    print("\nConversion completed successfully!")
    print(f"Total careers: {len(career_dataset)}")
    print(f"Skipped relations: {skipped_relations}")
    print(f"Output file: {OUTPUT_PATH}")

if __name__ == "__main__":
    main()
