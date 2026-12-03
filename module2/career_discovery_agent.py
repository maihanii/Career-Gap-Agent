"""Career Discovery Agent."""

from module2.schemas import UserSkills, CareerDiscoveryResponse
from module2.career_loader import load_careers
from module2.career_matcher import calculate_match, prepare_user_embeddings

MIN_GRAPH_CONCEPTS = 3

NOT_SUPPORTED_NOTE = (
    " The skills assessment and learning roadmap do not cover this career yet."
)


def is_assessment_supported(career) -> bool:
    """True if enough of the career's requirements are knowledge-graph concepts."""

    from module4.career_adapter import to_graph_vocabulary

    names = [
        skill if isinstance(skill, str) else skill.name
        for skill in career.required_skills
    ]
    names += list(career.required_knowledge)

    return len(set(to_graph_vocabulary(names))) >= MIN_GRAPH_CONCEPTS

def discover_careers(
    user: UserSkills,
    top_n: int = 5,
) -> CareerDiscoveryResponse:
    """Discover and rank unique careers based on user skills."""

    if not isinstance(top_n, int) or isinstance(top_n, bool) or top_n < 1:
        raise ValueError("top_n must be a positive integer.")

    careers = load_careers()

    if not careers:
        raise ValueError("No career data is available.")

    user_embeddings = prepare_user_embeddings(user)

    results = []
    seen_ids = set()

    for index, career in enumerate(careers):
        if career.career_id in seen_ids:
            continue

        seen_ids.add(career.career_id)

        result = calculate_match(
            user=user,
            career=career,
            career_index=index,
            user_embeddings=user_embeddings,
        )

        results.append((result, career))

    results.sort(
        key=lambda item: item[0].match_percentage,
        reverse=True,
    )

    recommendations = []

    for result, career in results[:top_n]:
        result.assessment_supported = is_assessment_supported(career)

        if not result.assessment_supported:
            result.explanation += NOT_SUPPORTED_NOTE

        recommendations.append(result)

    return CareerDiscoveryResponse(
        cv_id=user.cv_id,
        recommendations=recommendations,
    )