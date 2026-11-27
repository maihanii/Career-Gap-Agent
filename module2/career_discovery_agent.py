"""Career Discovery Agent."""

from module2.schemas import UserSkills, CareerDiscoveryResponse
from module2.career_loader import load_careers
from module2.career_matcher import calculate_match, prepare_user_embeddings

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

        results.append(result)

    results.sort(
        key=lambda result: result.match_percentage,
        reverse=True,
    )

    return CareerDiscoveryResponse(
        cv_id=user.cv_id,
        recommendations=results[:top_n],
    )
