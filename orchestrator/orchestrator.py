"""Agent orchestrator: decides which agent of the project runs next for a user.

The agents are the existing modules (real files and functions):

    profile_agent           module1/profile_agent.py          build_profile()
    career_discovery_agent  module2/career_discovery_agent.py discover_careers()
    gap_agent               module4/gap_agent.py              run_gap_analysis()
        job analysis + hidden knowledge gaps in one agent; it asks
        module3/knowledge_agent.py (get_root_cause_candidates) for the
        suspected prerequisites through module4/root_cause.py
    assessment_agent        module5/assessment_session.py     start_session(), submit_answer()
    roadmap_agent           module6/roadmap_agent.py          generate_roadmap()
    progress_agent          module6/progress.py               mark_progress(), replan()
    memory_agent            RAG_module7/memory_agent.py       retrieve_memory()
        (+ RAG_module7/rag_pipeline.py: the RAG assistant, available at any step)

The orchestrator reads the user's state (CV, memory, latest assessment flow,
latest roadmap) and picks the next agent with explicit rules. `decide()` is a
pure function, so every routing rule is unit-tested.
"""

from enum import Enum

from pydantic import BaseModel

REASSESS_AT_PERCENT = 50.0


class Agent(str, Enum):
    PROFILE = "profile_agent"
    CAREER = "career_discovery_agent"
    GAP = "gap_agent"
    ASSESSMENT = "assessment_agent"
    ROADMAP = "roadmap_agent"
    PROGRESS = "progress_agent"
    MEMORY = "memory_agent"


class AgentInfo(BaseModel):
    agent: Agent
    module: str
    entry_point: str
    responsibility: str


AGENTS = [
    AgentInfo(agent=Agent.PROFILE, module="module1/profile_agent.py",
              entry_point="build_profile()",
              responsibility="Parse the CV into a validated, normalized profile."),
    AgentInfo(agent=Agent.CAREER, module="module2/career_discovery_agent.py",
              entry_point="discover_careers()",
              responsibility="Rank careers that match the profile and explain why."),
    AgentInfo(agent=Agent.GAP, module="module4/gap_agent.py",
              entry_point="run_gap_analysis()",
              responsibility=(
                  "Analyze the job or career, find skill gaps, and ask the knowledge "
                  "agent (module3/knowledge_agent.py) for suspected hidden gaps."
              )),
    AgentInfo(agent=Agent.ASSESSMENT, module="module5/assessment_session.py",
              entry_point="start_session() / submit_answer()",
              responsibility="Ask adaptive questions and validate or reject suspected gaps."),
    AgentInfo(agent=Agent.ROADMAP, module="module6/roadmap_agent.py",
              entry_point="generate_roadmap()",
              responsibility="Turn validated gaps into a prerequisite-ordered roadmap."),
    AgentInfo(agent=Agent.PROGRESS, module="module6/progress.py",
              entry_point="mark_progress() / replan()",
              responsibility="Track learning progress, reassess and replan."),
    AgentInfo(agent=Agent.MEMORY, module="RAG_module7/memory_agent.py",
              entry_point="retrieve_memory()",
              responsibility="Remember the user's target, skills, gaps and assessments."),
]


class UserState(BaseModel):
    """What the orchestrator knows about one user."""

    cv_id: int
    has_cv: bool = False
    target_career: str | None = None  # from the memory agent

    # Latest assessment flow
    flow_id: str | None = None
    flow_kind: str | None = None
    flow_finished: bool = False
    flow_roadmap_version: int | None = None
    flow_has_decided_results: bool = False

    # Latest roadmap
    roadmap_version: int | None = None
    completion_percent: float = 0.0
    next_item: str | None = None


class Decision(BaseModel):
    agent: Agent
    action: str
    reason: str
    method: str
    endpoint: str
    needs_user_input: bool
    flow_id: str | None = None


def decide(state: UserState) -> Decision:
    """Pick the next agent for this user. Rules are checked in order."""

    cv_id = state.cv_id

    # 1. No profile yet.
    if not state.has_cv:
        return Decision(
            agent=Agent.PROFILE,
            action="Upload a CV so the profile agent can build the profile",
            reason="No CV profile exists for this ID yet.",
            method="POST",
            endpoint="/cv/upload",
            needs_user_input=True,
        )

    # 2. Profile exists, nothing analyzed yet.
    if state.flow_id is None:
        return Decision(
            agent=Agent.CAREER,
            action="Recommend careers, then let the gap agent analyze the chosen one",
            reason="The profile exists, but no career or job has been analyzed yet.",
            method="GET",
            endpoint=f"/careers/{cv_id}",
            needs_user_input=False,
        )

    # 3. An assessment is still running.
    if not state.flow_finished:
        return Decision(
            agent=Agent.ASSESSMENT,
            action="Answer the next assessment question",
            reason="Suspected hidden gaps still need assessment evidence.",
            method="POST",
            endpoint=f"/flows/{state.flow_id}/answer",
            needs_user_input=True,
            flow_id=state.flow_id,
        )

    # 4. A finished assessment has not been turned into a roadmap yet.
    if state.flow_roadmap_version is None:
        if state.flow_kind != "reassessment":
            return Decision(
                agent=Agent.ROADMAP,
                action="Build the personalized roadmap",
                reason="The assessment finished, so the validated gaps are ready for a roadmap.",
                method="POST",
                endpoint=f"/flows/{state.flow_id}/roadmap",
                needs_user_input=False,
                flow_id=state.flow_id,
            )

        if state.flow_has_decided_results:
            return Decision(
                agent=Agent.PROGRESS,
                action="Apply the reassessment and replan the roadmap",
                reason="The reassessment confirmed results that the roadmap does not include yet.",
                method="POST",
                endpoint=f"/roadmaps/{cv_id}/reassess/{state.flow_id}/apply",
                needs_user_input=False,
                flow_id=state.flow_id,
            )

    # 5. No roadmap at all.
    if state.roadmap_version is None:
        return Decision(
            agent=Agent.CAREER,
            action="Recommend careers, then let the gap agent analyze the chosen one",
            reason="There is no roadmap yet, so a new career analysis is needed.",
            method="GET",
            endpoint=f"/careers/{cv_id}",
            needs_user_input=False,
        )

    percent = state.completion_percent

    # 6. Everything learned, or half learned since the first assessment.
    if percent >= 100 or (
        percent >= REASSESS_AT_PERCENT and state.flow_kind != "reassessment"
    ):
        return Decision(
            agent=Agent.PROGRESS,
            action="Reassess the roadmap skills",
            reason=(
                f"{percent:g}% of the roadmap is done, so it is time to check "
                "what was learned and replan."
            ),
            method="POST",
            endpoint=f"/roadmaps/{cv_id}/reassess",
            needs_user_input=True,
        )

    # 7. Keep learning.
    action = f"Keep learning: {state.next_item}" if state.next_item else "Keep learning"

    return Decision(
        agent=Agent.PROGRESS,
        action=action,
        reason=f"The roadmap is {percent:g}% done. Mark skills as done while learning.",
        method="PATCH",
        endpoint=f"/roadmaps/{cv_id}/progress",
        needs_user_input=True,
    )


def collect_state(cv_id: int) -> UserState:
    """Read the user's current state from the database and the memory agent."""

    from module1.database import get_cv
    from module5.assessment_store import get_latest_flow
    from module5.schemas import AssessmentSession
    from module6.gap_adapter import reassessment_from_session
    from module6.progress import completion_percent, next_up
    from RAG_module7.memory_agent import retrieve_memory
    from RAG_module7.memory_store import get_latest_roadmap

    state = UserState(cv_id=cv_id, has_cv=get_cv(cv_id) is not None)

    if not state.has_cv:
        return state

    memory = retrieve_memory(cv_id)

    if memory is not None:
        state.target_career = memory.target_career

    latest = get_latest_flow(cv_id)

    if latest is not None:
        flow_id, data = latest
        session = AssessmentSession.model_validate(data.get("session") or {})
        result = reassessment_from_session(session)

        state.flow_id = flow_id
        state.flow_kind = data.get("kind", "gap")
        state.flow_finished = session.finished
        state.flow_roadmap_version = data.get("roadmap_version")
        state.flow_has_decided_results = bool(result.skill_updates or result.new_gaps)

    roadmap = get_latest_roadmap(cv_id)

    if roadmap is not None:
        item = next_up(roadmap)

        state.roadmap_version = roadmap.version
        state.completion_percent = completion_percent(roadmap)
        state.next_item = item.skill if item else None

    return state