import sys
from module2.cv_career_recommendation import get_career_recommendations

DEFAULT_CV_ID = 9
TOP_N = 10

# Careers to locate in the full ranking, even if they are not in the top N
WATCH_CAREERS = [
    "data scientist",
    "data analyst",
    "data engineer",
    "computer vision engineer",
    "artificial intelligence engineer",
]

def print_career(rank, career):
    print(f"\n#{rank}  {career.title}  ->  {career.match_percentage:.2f}%")
    print(
        f"    skills={career.skills_score:.1f}  "
        f"projects={career.projects_score:.1f}  "
        f"knowledge={career.knowledge_score:.1f}  "
        f"experience={career.experience_score:.1f}  "
        f"education={career.education_score:.1f}  "
        f"direction={career.career_direction_score:.1f}"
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