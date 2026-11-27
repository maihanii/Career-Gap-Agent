import re
from copy import deepcopy

ACADEMIC_REQUIREMENT_PATTERNS = [
    re.compile(r"\bacademic research\b", re.IGNORECASE),
    re.compile(r"\bscholarly research\b", re.IGNORECASE),
    re.compile(r"\bscholarly\b", re.IGNORECASE),

    re.compile(
        r"\b(scientific|academic)\s+publications?\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(scientific|academic)\s+papers?\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bdissertations?\b", re.IGNORECASE),
    re.compile(r"\btheses\b|\bthesis\b", re.IGNORECASE),
    re.compile(r"\bpeer[- ]reviewed\b", re.IGNORECASE),
    re.compile(r"\bacademic journals?\b", re.IGNORECASE),

    re.compile(
        r"\bpublish(?:ing|ed)?\s+academic research\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bdisseminat(?:e|es|ed|ing|ion)\b.*"
        r"\bscientific community\b",
        re.IGNORECASE,
    ),

    re.compile(r"\bacademic researcher\b", re.IGNORECASE),
    re.compile(r"\bpostdoctoral researcher\b", re.IGNORECASE),
    re.compile(r"\bpost-doc(?:toral)? researcher\b", re.IGNORECASE),

    re.compile(r"\bacademic lecturer\b", re.IGNORECASE),
    re.compile(r"\bprofessor of\b", re.IGNORECASE),
    re.compile(r"\bacademic dean\b", re.IGNORECASE),
]

def is_academic_research_requirement(text):
    if not isinstance(text, str):
        return False

    normalized = re.sub(r"\s+", " ", text.casefold()).strip()

    return any(
        pattern.search(normalized)
        for pattern in ACADEMIC_REQUIREMENT_PATTERNS
    )

def filter_requirement_list(items):
    filtered_items = []
    removed_items = []

    for item in items or []:
        if is_academic_research_requirement(item):
            removed_items.append(item)
        else:
            filtered_items.append(item)

    return filtered_items, removed_items

def filter_career(career):
    filtered_career = deepcopy(career)

    fields = [
        "required_skills",
        "optional_skills",
        "required_knowledge",
        "optional_knowledge",
        "relevant_project_keywords",
        "relevant_experience_keywords",
        "career_direction_keywords",
    ]

    removal_report = {}

    for field in fields:
        original_items = getattr(career, field, None) or []

        filtered_items, removed_items = filter_requirement_list(
            original_items
        )

        setattr(filtered_career, field, filtered_items)
        removal_report[field] = removed_items

    return filtered_career, removal_report

def filter_careers(careers):
    filtered_careers = []
    reports = []

    for career in careers:
        filtered_career, report = filter_career(career)

        filtered_careers.append(filtered_career)

        reports.append({
            "career": career.title,
            "removed": report,
        })

    return filtered_careers, reports