"""Profile Agent: processes a CV and stores the extracted user profile."""

import os
from module1.cv_parser import read_cv
from module1.ai_parser import parse_cv_with_ai
from module1.skill_normalizer import normalize_skills
from module1.schemas import CVSchema
from module1.database import save_cv, get_cv, update_cv
from module1.validator import filter_unsupported_skills

def build_profile(
    file_path: str,
    original_filename: str | None = None,
    existing_cv_id: int | None = None
) -> dict:
    """
    Extract, validate, normalize, and store a CV profile.

    If existing_cv_id is provided, update that CV instead of creating a new one.
    """

    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"CV file not found: {file_path}")

    cv_text = read_cv(file_path)

    if not cv_text or not cv_text.strip():
        raise ValueError(
            "No text was extracted from the CV. "
            "The file may be empty or scanned."
        )

    extracted_data = parse_cv_with_ai(cv_text)

    validated_data = CVSchema.model_validate(extracted_data)

    profile_data = validated_data.model_dump(mode="json")

    certifications = profile_data.get("certifications", [])
    courses = profile_data.get("courses_and_trainings", [])

    remaining_certifications = []

    for item in certifications:

        duration = item.get("duration")
        topics = item.get("topics", [])

        if duration or topics:

            course_item = {
                "name": item.get("name"),
                "provider": item.get("issuer"),
                "date": item.get("issue_date"),
                "duration": duration,
                "score": item.get("score"),
                "topics": topics
            }

            courses.append(course_item)

        else:
            remaining_certifications.append(item)

    profile_data["certifications"] = remaining_certifications
    profile_data["courses_and_trainings"] = courses

    profile_data["skills"] = normalize_skills(
        profile_data["skills"]
    )

    normalized_all_skills = normalize_skills(
        profile_data["all_skills"]
    )

    training_topics = []

    for course in courses:
        training_topics.extend(course.get("topics", []))

    profile_data["all_skills"] = normalize_skills(
        normalized_all_skills
        + profile_data["skills"]
        + training_topics
    )

    supported, dropped = filter_unsupported_skills(profile_data["all_skills"], cv_text)
    profile_data["all_skills"] = supported
    profile_data["skills"] = [s for s in profile_data["skills"] if s in supported]
    profile_data["validation"] = {"dropped_skills": dropped}

    filename = original_filename or os.path.basename(file_path)

    if existing_cv_id is not None:

        saved_profile = update_cv(
            cv_id=existing_cv_id,
            cv_data=profile_data
        )

        if saved_profile is None:
            raise ValueError(
                f"CV with ID {existing_cv_id} was not found."
            )

    else:

        cv_id = save_cv(
            filename=filename,
            cv_data=profile_data
        )

        saved_profile = get_cv(cv_id)

        if saved_profile is None:
            raise RuntimeError(
                "CV was saved but could not be retrieved."
            )

    return saved_profile

def process_cv_file(
    file_path: str,
    original_filename: str | None = None,
    existing_cv_id: int | None = None
) -> dict:
    """Process a CV file and save or update its profile."""

    return build_profile(
        file_path=file_path,
        original_filename=original_filename,
        existing_cv_id=existing_cv_id
    )
