"""Compare a job's requirements with a user's CV and report the gaps."""

import re
from datetime import date
import networkx as nx

from module3.concept_resolver import concept_labels, label_pattern, skill_key
from module3.graph_store import get_graph
from module4.schemas import (
    ExperienceGap,
    GapAnalysisResult,
    GapStatus,
    JobRequirements,
    SkillGap,
)
from module4.evidence import is_training_title

MONTH_PATTERN = re.compile(
    r"\b("
    r"jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|"
    r"aug(?:ust)?|sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?"
    r")\b"
)

MONTH_NUMBERS = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}

SEASONS = {"spring": 3, "summer": 6, "fall": 9, "autumn": 9, "winter": 12}

PRESENT_PATTERN = re.compile(r"\b(present|current|now|ongoing|today)\b")

REQUIREMENT_WORDING = {
    "required": "required by the job",
    "preferred": "preferred by the job",
    "technology": "a technology listed in the job",
}


def parse_date(text) -> tuple[int, int] | None:
    """Turn a CV date like 'Jun 2023' or '2023-06' into (year, month)."""

    if not isinstance(text, str) or not text.strip():
        return None

    lowered = text.casefold()

    if PRESENT_PATTERN.search(lowered):
        today = date.today()
        return today.year, today.month

    year_match = re.search(r"(?:19|20)\d{2}", lowered)

    if not year_match:
        return None

    year = int(year_match.group())
    month = 1

    named = MONTH_PATTERN.search(lowered)
    season = next(
        (m for name, m in SEASONS.items() if re.search(rf"\b{name}\b", lowered)),
        None,
    )

    if named:
        month = MONTH_NUMBERS[named.group(1)[:3]]
    elif season:
        month = season
    else:
        after = re.search(r"(?:19|20)\d{2}[-/](0?[1-9]|1[0-2])\b", lowered)
        before = re.search(r"\b(0?[1-9]|1[0-2])[-/](?:19|20)\d{2}", lowered)
        found = after or before

        if found:
            month = int(found.group(1))

    return year, month


def _merge_intervals(intervals: list[tuple[int, int]]) -> int:
    """Total months covered by intervals, counting overlaps once."""

    total = 0
    cur_start = cur_end = None

    for start, end in sorted(intervals):
        if cur_end is None or start > cur_end:
            if cur_end is not None:
                total += cur_end - cur_start
            cur_start, cur_end = start, end
        else:
            cur_end = max(cur_end, end)

    if cur_end is not None:
        total += cur_end - cur_start

    return total


def estimate_years_of_experience(experience: list[dict]) -> float | None:
    """Approximate total years from CV experience items.

    Overlapping jobs are counted once, and training items (courses,
    bootcamps, tracks) are skipped. Internships count as experience.
    Returns None when no item has readable start and end dates.
    """

    intervals = []

    for item in experience or []:
        if not isinstance(item, dict):
            continue

        if is_training_title(item.get("job_title")):
            continue

        start = parse_date(item.get("start_date"))
        end = parse_date(item.get("end_date"))

        if start is None or end is None:
            continue

        start_index = start[0] * 12 + start[1]
        end_index = end[0] * 12 + end[1]

        if end_index > start_index:
            intervals.append((start_index, end_index))

    if not intervals:
        return None

    return round(_merge_intervals(intervals) / 12, 1)


def find_skill_gaps(
    job: JobRequirements,
    user_skills: list[str],
    graph: nx.DiGraph | None = None,
) -> tuple[list[str], list[SkillGap]]:
    """Split the job's skills into matched skills and gaps.

    A skill counts as matched only if the CV lists it (same name, or two
    names for the same concept). Knowing a related skill is not enough.
    """

    graph = graph or get_graph()

    user_keys = {skill_key(graph, skill)[0] for skill in user_skills if skill}

    requested = (
        [(s, "required") for s in job.required_skills]
        + [(s, "preferred") for s in job.preferred_skills]
        + [(s, "technology") for s in job.technologies]
    )

    matched: list[str] = []
    gaps: list[SkillGap] = []
    seen: set[str] = set()

    for skill, kind in requested:
        if not skill or not skill.strip():
            continue

        key, concept_id = skill_key(graph, skill)

        if key in seen:
            continue

        seen.add(key)

        if key in user_keys:
            matched.append(skill)
        else:
            gaps.append(
                SkillGap(
                    skill=skill,
                    requirement_type=kind,
                    status=GapStatus.POTENTIAL,
                    concept_id=concept_id,
                    evidence=[
                        f"Listed as {kind} in the job description.",
                        "Not found in the CV skills.",
                    ],
                )
            )

    return matched, gaps


def find_experience_gap(
    job: JobRequirements,
    user_years: float | None,
) -> ExperienceGap | None:
    """Report an experience gap only when it is supported by the data."""

    required = job.min_years_experience

    if required is None or required <= 0:
        return None

    if user_years is None:
        return ExperienceGap(required_years=required, user_years=None)

    if user_years >= required:
        return None

    return ExperienceGap(required_years=required, user_years=user_years)

def _gap_labels(gap: SkillGap, graph: nx.DiGraph) -> list[str]:
    """The skill name plus every name of its concept, if it has one."""

    labels = [gap.skill]

    if gap.concept_id:
        labels.extend(concept_labels(graph, gap.concept_id))

    return labels

def apply_rejection_feedback(
    gaps: list[SkillGap],
    feedback: list[str] | None,
    graph: nx.DiGraph | None = None,
) -> tuple[list[str], list[str]]:
    """Separate confirmed reasons from potential factors.

    Confirmed reasons are the company's own words. A gap is marked
    confirmed only if the feedback names that skill as a whole word
    (or one of its concept's aliases). Nothing is invented.
    """

    graph = graph or get_graph()
    feedback = [text.strip() for text in (feedback or []) if text and text.strip()]
    confirmed_reasons = list(feedback)
    potential_factors: list[str] = []

    for gap in gaps:
        patterns = [label_pattern(label) for label in _gap_labels(gap, graph)]

        stated = next(
            (
                text
                for text in feedback
                if any(pattern.search(text) for pattern in patterns)
            ),
            None,
        )

        if stated:
            gap.status = GapStatus.CONFIRMED
            gap.evidence.append(f"Stated in rejection feedback: {stated}")
        else:
            wording = REQUIREMENT_WORDING.get(
                gap.requirement_type, "listed in the job"
            )
            potential_factors.append(
                f"{gap.skill} is {wording} but was not found in the CV."
            )

    return confirmed_reasons, potential_factors


def analyze_gaps(
    job: JobRequirements,
    user_skills: list[str],
    experience: list[dict] | None = None,
    feedback: list[str] | None = None,
    cv_id: int | None = None,
    graph: nx.DiGraph | None = None,
) -> GapAnalysisResult:
    """Compare a job with a user's profile."""

    graph = graph or get_graph()

    matched, gaps = find_skill_gaps(job, user_skills, graph)
    confirmed_reasons, potential_factors = apply_rejection_feedback(
        gaps, feedback, graph
    )

    user_years = estimate_years_of_experience(experience or [])
    experience_gap = find_experience_gap(job, user_years)

    return GapAnalysisResult(
        cv_id=cv_id,
        job_title=job.job_title,
        matched_skills=matched,
        skill_gaps=gaps,
        experience_gap=experience_gap,
        confirmed_reasons=confirmed_reasons,
        potential_factors=potential_factors,
    )