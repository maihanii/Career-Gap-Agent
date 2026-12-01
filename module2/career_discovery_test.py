import sys
from module2.cv_career_recommendation import get_career_recommendations

DEFAULT_CV_ID = 9
TOP_N = 10

WATCH_CAREERS = [
    "data scientist",
    "data analyst",
    "data engineer",
    "computer vision engineer",
    "artificial intelligence engineer",
]


def print_career(rank, career):
    print(f"\n#{rank}  {career.title}  ->  {career.match_percentage:.2f}%")

    def show_score(value):
        return f"{value:.1f}" if value is not None else "N/A"

    print(
        f"    skills={show_score(career.skills_score)}  "
        f"projects={show_score(career.projects_score)}  "
        f"knowledge={show_score(career.knowledge_score)}  "
        f"experience={show_score(career.experience_score)}  "
        f"education={show_score(career.education_score)}  "
        f"direction={show_score(career.career_direction_score)}"
    )
    print(
        f"    required skills: {len(career.matched_required_skills)} matched, "
        f"{len(career.missing_required_skills)} missing"
    )
    print(f"    matched: {career.matched_required_skills[:8]}")
    print(f"    why: {career.explanation}")


def main():
    cv_id = int(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_CV_ID

    response = get_career_recommendations(cv_id=cv_id, top_n=10000)
    ranking = response.recommendations

    print("=" * 70)
    print(f"CV ID: {cv_id}   |   careers ranked: {len(ranking)}")
    print("=" * 70)

    print(f"\nTOP {TOP_N}:")
    for rank, career in enumerate(ranking[:TOP_N], start=1):
        print_career(rank, career)

    print("\n" + "=" * 70)
    print("WATCHED CAREERS:")
    print("=" * 70)

    titles = [career.title.casefold() for career in ranking]

    for name in WATCH_CAREERS:
        if name in titles:
            index = titles.index(name)
            print_career(index + 1, ranking[index])
        else:
            print(f"\n{name}: not found in the dataset")

if __name__ == "__main__":
    main()