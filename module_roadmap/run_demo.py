"""Run:  python -m module_roadmap.run_demo   (from the repo root)"""
from __future__ import annotations

from .mock_data import MOCK_GAPS, MOCK_GRAPH, MOCK_KNOWN_SKILLS, MOCK_RESOURCES
from .progress import completion_percent, mark_progress, next_up
from .replanner import replan
from .roadmap_agent import RoadmapAgent
from .schemas import ReassessmentResult, Roadmap, SkillUpdate, UserConstraints


def show(roadmap: Roadmap) -> None:
    print(f"\n=== Roadmap v{roadmap.version} | {roadmap.target_career} | "
          f"{roadmap.total_hours}h | {roadmap.total_weeks} weeks ===")
    for phase in roadmap.phases:
        print(f"\n{phase.title}  (weeks {phase.start_week}-{phase.end_week}, {phase.est_hours}h)")
        for item in phase.items:
            tag = "prereq" if item.is_prerequisite else item.importance
            print(f"  - {item.skill}: {item.current_level} -> {item.target_level} "
                  f"[{tag}] {item.est_hours}h [{item.status}]")
            print(f"      why: {item.reason}")
            for res in item.resources:
                print(f"      * {res.title} ({res.level}, {res.est_hours}h) {res.url}")
        print(f"  checkpoint: {phase.checkpoint}")
    if roadmap.completed_skills:
        print("\nCompleted:", ", ".join(roadmap.completed_skills))
    for w in roadmap.warnings:
        print("WARNING:", w)


if __name__ == "__main__":
    agent = RoadmapAgent(MOCK_GRAPH, MOCK_RESOURCES)
    plan = agent.generate("user-1", "Data Analyst", MOCK_GAPS, MOCK_KNOWN_SKILLS,
                          UserConstraints(hours_per_week=8, weeks_per_phase=2, max_weeks=6))
    show(plan)

    # user finishes the first item, then a reassessment arrives
    first = next_up(plan)
    mark_progress(plan, first.skill, "done")
    print(f"\nMarked '{first.skill}' as done -> progress {completion_percent(plan)}%")

    result = ReassessmentResult(skill_updates=[SkillUpdate(skill="SQL", new_level="intermediate")])
    show(replan(agent, plan, result))
