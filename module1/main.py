import json
import os
import sys
from pathlib import Path
from module1.database import initialize_database
from module1.profile_agent import process_cv_file

def process_cv(file_path: str):
    cv = process_cv_file(file_path)

    # Saved in outputs/ (ignored by git) so real CVs never get committed.
    output_dir = Path(__file__).resolve().parents[1] / "outputs"
    output_dir.mkdir(exist_ok=True)

    json_filename = output_dir / (os.path.splitext(os.path.basename(file_path))[0] + ".json")
    with open(json_filename, "w", encoding="utf-8") as file:
        json.dump(cv["extracted_data"], file, indent=4, ensure_ascii=False)

    print(f"\nCV saved successfully! ID: {cv['id']}")
    print("\nExtracted CV Information:")
    print(json.dumps(cv["extracted_data"], indent=4, ensure_ascii=False))

    return cv

def main():
    if len(sys.argv) < 2:
        print("Usage: python -m module1.main <path-to-cv>")
        sys.exit(1)

    initialize_database()

    file_path = sys.argv[1]
    process_cv(file_path)

if __name__ == "__main__":
    main()