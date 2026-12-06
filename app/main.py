"""One API for the whole flow: CV -> careers -> gap -> assessment -> roadmap."""

import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import lru_cache
from typing import Literal

import openai
from fastapi import HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from module1.api import app
from module1.database import get_engine
from module4.root_cause import collect_assessment_targets
from module4.schemas import GapAnalysisResult
from module5.assessment_session import next_question, start_session, submit_answer
from module5.assessment_store import get_flow_data, save_flow
from module5.schemas import AssessmentSession, Question
from module5.validator import apply_results, build_report
from module6.gap_adapter import reassessment_from_session, roadmap_inputs
from module6.progress import completion_percent, mark_progress, replan
from module6.roadmap_agent import generate_roadmap
from module6.schemas import Status, UserConstraints
from RAG_module7.memory_store import (
    add_memory_event,
    get_latest_roadmap,
    get_memory,
    get_memory_history,
    save_memory,
    save_roadmap,
    update_latest_roadmap,
)
from RAG_module7.rag_pipeline import build_rag_context
from RAG_module7.schemas import MemoryEvent, UserMemory
from orchestrator.orchestrator import COMPONENTS, Agent, Kind, collect_state, decide


class Flow(BaseModel):
    """Everything one user run needs between requests."""

    cv_id: int
    analysis: GapAnalysisResult
    session: AssessmentSession
    # "gap": started by /gap or /gap/career; "reassessment": started by /roadmaps/{cv_id}/reassess
    kind: Literal["gap", "reassessment"] = "gap"
    # Version of the roadmap this flow produced (None = not turned into a roadmap yet)
    roadmap_version: int | None = None


class PublicQuestion(BaseModel):
    """A question without its answer key."""

    question_id: str
    concept_id: str
    text: str
    options: list[str]


def public(question: Question | None) -> PublicQuestion | None:
    if question is None:
        return None

    return PublicQuestion(
        **question.model_dump(
            include={"question_id", "concept_id", "text", "options"}
        )
    )


@contextmanager
def http_errors():
    """Turn known errors into clear HTTP responses (one place for every endpoint)."""

    try:
        yield

    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error

    except ValueError as error:
        # "CV with ID ... was not found." -> 404; any other invalid input -> 422.
        status_code = 404 if "not found" in str(error).casefold() else 422
        raise HTTPException(status_code=status_code, detail=str(error)) from error

    except RuntimeError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error

    except openai.APITimeoutError:
        raise HTTPException(
            status_code=504,
            detail="The LLM did not answer in time. Try again.",
        ) from None

    except openai.APIError as error:
        raise HTTPException(
            status_code=502,
            detail=f"The LLM request failed: {error.__class__.__name__}.",
        ) from error


def get_flow(flow_id: str) -> Flow:
    data = get_flow_data(flow_id)

    if data is None:
        raise HTTPException(status_code=404, detail="Unknown flow_id.")

    return Flow.model_validate(data)


@app.get("/health/ready")
def readiness(warm: bool = False):
    """Is everything ready? warm=true also loads the embedding model and the career data."""

    import os
    from pathlib import Path

    from fastapi.responses import JSONResponse
    from sqlalchemy import text

    from module2.career_vector_store import CHROMA_PATH
    from module5.question_bank import DEFAULT_BANK_PATH

    checks = {}

    try:
        with get_engine().connect() as connection:
            connection.execute(text("SELECT 1"))
        checks["database"] = True
    except Exception:
        checks["database"] = False

    checks["llm_configured"] = bool(
        os.getenv("OPENROUTER_API_KEY") and os.getenv("OPENROUTER_MODEL")
    )
    checks["question_bank"] = Path(
        os.getenv("QUESTION_BANK_PATH") or DEFAULT_BANK_PATH
    ).is_file()
    checks["career_vector_store"] = (CHROMA_PATH / "chroma.sqlite3").is_file()

    if warm and checks["career_vector_store"]:
        from module2.career_vector_store import load_all_career_embeddings
        from module2.semantic_matcher import get_model

        get_model()
        load_all_career_embeddings()

        # Build (or load) the saved label embeddings, so the first job
        # analysis after a graph change does not wait for them.
        from module3.concept_resolver import _compute_semantic_match
        from module3.graph_store import get_graph

        _compute_semantic_match(get_graph(), "warm up")

    ready = all(checks.values())

    return JSONResponse(
        status_code=200 if ready else 503,
        content={"ready": ready, "checks": checks},
    )


@app.get("/careers/{cv_id}")
async def careers(cv_id: int, top_n: int = Query(default=5, ge=1, le=20)):
    from module2.career_vector_store import get_career_collection
    from module2.cv_career_recommendation import get_career_recommendations

    try:
        await run_in_threadpool(get_career_collection)

        return await run_in_threadpool(
            get_career_recommendations, cv_id, top_n
        )

    except ValueError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error

    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


def merge_skills(existing: list[str], new: list[str]) -> list[str]:
    """Existing skills first, then new ones, without case-insensitive duplicates."""

    merged = {}

    for skill in [*existing, *new]:
        merged.setdefault(skill.casefold(), skill)

    return list(merged.values())


def start_flow(cv_id: int, analysis: GapAnalysisResult) -> dict:
    """Start the assessment, then save memory and the flow.

    The session is created FIRST, so if the question bank is missing
    nothing is written to the database.
    """

    with http_errors():
        session = start_session(
            collect_assessment_targets(analysis),
            cv_id=cv_id,
        )

    memory = get_memory(cv_id) or UserMemory(cv_id=cv_id)

    if analysis.job_title:
        memory.target_career = analysis.job_title

    # Add the CV skills, but keep skills already remembered
    # (for example, skills the user finished in the roadmap).
    memory.current_skills = merge_skills(
        memory.current_skills,
        [item.skill for item in analysis.skill_evidence],
    )
    memory.updated_at = datetime.now(timezone.utc)

    event = MemoryEvent(
        cv_id=cv_id,
        event_type="career_selected",
        details={
            "target_career": analysis.job_title,
            "matched_skills": analysis.matched_skills,
        },
    )

    flow_id = uuid.uuid4().hex
    flow = Flow(cv_id=cv_id, analysis=analysis, session=session)

    # Memory, event and flow are saved together: all or nothing.
    with Session(get_engine()) as db:
        save_memory(memory, db)
        add_memory_event(event, db)
        save_flow(flow_id, cv_id, flow.model_dump(mode="json"), db)
        db.commit()

    return {
        "flow_id": flow_id,
        "analysis": analysis,
        "question": public(next_question(session)),
    }


class GapRequest(BaseModel):
    cv_id: int
    job_description: str = Field(min_length=20, max_length=20_000)
    feedback: list[str] = Field(default_factory=list)


@app.post("/gap")
def gap(request: GapRequest):
    from module4.gap_agent import analyze_job_gap

    with http_errors():
        analysis = analyze_job_gap(
            request.cv_id,
            request.job_description,
            request.feedback,
        )

    return start_flow(request.cv_id, analysis)


@lru_cache(maxsize=1)
def careers_by_id() -> dict:
    """All ESCO careers keyed by career_id (the JSON files are read only once)."""

    from module2.career_loader import load_careers

    return {career.career_id: career for career in load_careers()}


class CareerGapRequest(BaseModel):
    cv_id: int
    career_id: str = Field(min_length=1)


@app.post("/gap/career")
def gap_from_career(request: CareerGapRequest):
    """Gap analysis for a career picked from /careers (no job description needed)."""

    from module2.career_discovery_agent import is_assessment_supported
    from module4.gap_agent import analyze_career_gap

    with http_errors():
        career = careers_by_id().get(request.career_id)

    if career is None:
        raise HTTPException(status_code=404, detail="Unknown career_id.")

    # Same rule as /careers (assessment_supported), so the two never disagree.
    if not is_assessment_supported(career):
        raise HTTPException(
            status_code=409,
            detail="Assessment and roadmap are not supported for this career yet.",
        )

    with http_errors():
        analysis = analyze_career_gap(request.cv_id, career)

    return start_flow(request.cv_id, analysis)


class AnswerRequest(BaseModel):
    question_id: str
    chosen_index: int | None = None


@app.post("/flows/{flow_id}/answer")
def answer(flow_id: str, request: AnswerRequest):
    flow = get_flow(flow_id)
    question = next_question(flow.session)

    if question is None or question.question_id != request.question_id:
        raise HTTPException(
            status_code=409,
            detail="That is not the current question.",
        )

    if (
        request.chosen_index is not None
        and not 0 <= request.chosen_index < len(question.options)
    ):
        raise HTTPException(
            status_code=422,
            detail="chosen_index is out of range.",
        )

    result = submit_answer(
        flow.session,
        question,
        request.chosen_index,
    )

    upcoming = next_question(flow.session)

    body = {
        "correct": result.is_correct,
        "question": public(upcoming),
    }

    if upcoming is None:
        updated = apply_results(
            flow.analysis.root_cause_hypotheses,
            flow.session,
        )

        report = build_report(updated, flow.session)
        body["report"] = report

        memory = get_memory(flow.cv_id) or UserMemory(
            cv_id=flow.cv_id,
            target_career=flow.analysis.job_title,
        )

        event_type = (
            "reassessment_completed"
            if memory.assessment_summary
            else "assessment_completed"
        )

        # Knowledge confidence per concept, and how it changed since the last assessment.
        confidence = {
            result.concept_name: result.confidence
            for result in flow.session.results.values()
            if result.asked
        }
        previous = (memory.assessment_summary or {}).get("knowledge_confidence", {})
        changes = {
            name: {"before": previous[name], "after": value}
            for name, value in confidence.items()
            if name in previous
        }
        body["confidence"] = confidence
        body["confidence_changes"] = changes

        memory.assessment_summary = {
            "questions_asked": report.questions_asked,
            "knowledge_confidence": {**previous, **confidence},
            "confidence_changes": changes,
            "knowledge_gaps": [
                gap.model_dump(mode="json")
                for gap in report.knowledge_gaps
            ],
            "cleared_concepts": report.cleared_concepts,
            "untested_concepts": report.untested_concepts,
            "concept_results": {
                key: value.model_dump(mode="json")
                for key, value in flow.session.results.items()
            },
        }

        memory.knowledge_gaps = [
            gap.concept_name for gap in report.knowledge_gaps
        ]

        memory.updated_at = datetime.now(timezone.utc)

        event = MemoryEvent(
            cv_id=flow.cv_id,
            event_type=event_type,
            details={
                "questions_asked": report.questions_asked,
                "knowledge_gaps": memory.knowledge_gaps,
            },
        )

        # The finished flow, the memory and the event are saved together:
        # either all of them are stored or none of them.
        with Session(get_engine()) as session:
            save_flow(flow_id, flow.cv_id, flow.model_dump(mode="json"), session)
            save_memory(memory, session)
            add_memory_event(event, session)
            session.commit()

    else:
        save_flow(flow_id, flow.cv_id, flow.model_dump(mode="json"))

    return body


class RoadmapRequest(BaseModel):
    hours_per_week: float = Field(default=8.0, gt=0, le=80)


@app.post("/flows/{flow_id}/roadmap")
def roadmap(flow_id: str, request: RoadmapRequest):
    flow = get_flow(flow_id)

    if flow.kind != "gap":
        raise HTTPException(
            status_code=409,
            detail=(
                "This is a reassessment flow. Use "
                "POST /roadmaps/{cv_id}/reassess/{flow_id}/apply instead."
            ),
        )

    if not flow.session.finished:
        raise HTTPException(
            status_code=409,
            detail="Finish the assessment questions before building the roadmap.",
        )

    previous = get_latest_roadmap(flow.cv_id)
    report = None

    memory = get_memory(flow.cv_id)
    target_career = (
        flow.analysis.job_title
        or (memory.target_career if memory else None)
        or "Target job"
    )

    if flow.session.answers:
        updated = apply_results(
            flow.analysis.root_cause_hypotheses,
            flow.session,
        )

        report = build_report(updated, flow.session)

    gaps, known = roadmap_inputs(
        flow.analysis,
        report,
        flow.session,
    )

    with http_errors():
        new_roadmap = generate_roadmap(
            gaps=gaps,
            known_skills=known,
            cv_id=flow.cv_id,
            target_career=target_career,
            constraints=UserConstraints(
                hours_per_week=request.hours_per_week
            ),
            completed_skills=previous.completed_skills if previous else None,
        )

    # Keep the progress the user already made on the same skills.
    if previous is not None:
        old_status = {item.key: item.status for item in previous.all_items()}

        for item in new_roadmap.all_items():
            item.status = old_status.get(item.key, item.status)

    with Session(get_engine()) as session:
        save_roadmap(new_roadmap, session)

        flow.roadmap_version = new_roadmap.version
        save_flow(flow_id, flow.cv_id, flow.model_dump(mode="json"), session)

        add_memory_event(
            MemoryEvent(
                cv_id=flow.cv_id,
                event_type="roadmap_created",
                details={"version": new_roadmap.version},
            ),
            session,
        )

        session.commit()

    return new_roadmap


class ProgressRequest(BaseModel):
    skill: str = Field(min_length=1)
    status: Status


@app.get("/roadmaps/{cv_id}")
def latest_roadmap(cv_id: int):
    """The latest roadmap version of this CV (used by the Streamlit front end)."""

    current_roadmap = get_latest_roadmap(cv_id)

    if current_roadmap is None:
        raise HTTPException(
            status_code=404,
            detail="No roadmap found for this CV.",
        )

    return current_roadmap


@app.patch("/roadmaps/{cv_id}/progress")
def update_progress(cv_id: int, request: ProgressRequest):
    current_roadmap = get_latest_roadmap(cv_id)

    if current_roadmap is None:
        raise HTTPException(
            status_code=404,
            detail="No roadmap found for this CV.",
        )

    with Session(get_engine()) as session:
        updated = mark_progress(
            current_roadmap,
            request.skill,
            request.status,
            session=session,
        )

        if not updated:
            raise HTTPException(
                status_code=404,
                detail="Skill not found in roadmap.",
            )

        update_latest_roadmap(current_roadmap, session=session)
        session.commit()

    return {
        "message": "Progress updated successfully.",
        "cv_id": cv_id,
        "skill": request.skill,
        "status": request.status,
        "completion_percent": completion_percent(current_roadmap),
        "roadmap_version": current_roadmap.version,
    }


@app.post("/roadmaps/{cv_id}/reassess")
def start_reassessment(cv_id: int):
    """Start a new assessment on the skills of the latest roadmap.

    Answer it with POST /flows/{flow_id}/answer, then call
    POST /roadmaps/{cv_id}/reassess/{flow_id}/apply to get the new roadmap.
    """

    current_roadmap = get_latest_roadmap(cv_id)

    if current_roadmap is None:
        raise HTTPException(
            status_code=404,
            detail="No roadmap found for this CV.",
        )

    targets = [item.key for item in current_roadmap.all_items()]

    with http_errors():
        session = start_session(targets, cv_id=cv_id)

    if session.finished:
        raise HTTPException(
            status_code=409,
            detail="No skill in this roadmap has assessment questions.",
        )

    flow_id = uuid.uuid4().hex
    flow = Flow(
        cv_id=cv_id,
        analysis=GapAnalysisResult(
            cv_id=cv_id,
            job_title=current_roadmap.target_career,
        ),
        session=session,
        kind="reassessment",
    )
    save_flow(flow_id, cv_id, flow.model_dump(mode="json"))

    return {
        "flow_id": flow_id,
        "question": public(next_question(session)),
    }


@app.post("/roadmaps/{cv_id}/reassess/{flow_id}/apply")
def apply_reassessment(cv_id: int, flow_id: str):
    """Build a new roadmap version from a reassessment flow."""

    flow = get_flow(flow_id)

    if flow.cv_id != cv_id:
        raise HTTPException(status_code=404, detail="Unknown flow_id.")

    if flow.kind != "reassessment":
        raise HTTPException(
            status_code=409,
            detail="This flow is not a reassessment.",
        )

    if not flow.session.finished:
        raise HTTPException(
            status_code=409,
            detail="Finish the reassessment questions before applying it.",
        )

    if flow.roadmap_version is not None:
        raise HTTPException(
            status_code=409,
            detail=f"This reassessment was already applied (roadmap v{flow.roadmap_version}).",
        )

    result = reassessment_from_session(flow.session)

    if not result.skill_updates and not result.new_gaps:
        raise HTTPException(
            status_code=409,
            detail="No skill has a confirmed result, so the roadmap would not change.",
        )

    current_roadmap = get_latest_roadmap(cv_id)

    if current_roadmap is None:
        raise HTTPException(
            status_code=404,
            detail="No roadmap found for this CV.",
        )

    with http_errors():
        new_roadmap = replan(current_roadmap, result)

    with Session(get_engine()) as session:
        save_roadmap(new_roadmap, session)

        flow.roadmap_version = new_roadmap.version
        save_flow(flow_id, cv_id, flow.model_dump(mode="json"), session)

        add_memory_event(
            MemoryEvent(
                cv_id=cv_id,
                event_type="roadmap_updated",
                details={
                    "version": new_roadmap.version,
                    "reassessment_flow": flow_id,
                },
            ),
            session,
        )

        session.commit()

    return new_roadmap


@app.get("/memory/{cv_id}")
def user_memory(cv_id: int):
    """What the system remembers about this user, and the history of events."""

    memory = get_memory(cv_id)

    if memory is None:
        raise HTTPException(status_code=404, detail="Nothing is remembered for this CV yet.")

    return {"memory": memory, "history": get_memory_history(cv_id)}


class RAGRequest(BaseModel):
    cv_id: int
    question: str = Field(min_length=3, max_length=5000)


@app.post("/rag/ask")
async def ask_rag(request: RAGRequest):
    with http_errors():
        return await run_in_threadpool(
            build_rag_context,
            request.cv_id,
            request.question,
        )


# ---------------------------------------------------------------------------
# Agent orchestrator (Milestone 11) - see orchestrator/orchestrator.py
# ---------------------------------------------------------------------------


@app.get("/orchestrator/agents")
def orchestrator_agents():
    """The system's agents, services and storage (module, entry point, responsibility)."""

    return {
        kind.value: [c for c in COMPONENTS if c.kind == kind]
        for kind in Kind
    }


@app.get("/orchestrator/{cv_id}/next")
def orchestrator_next(cv_id: int):
    """Which agent should run next for this user, and why."""

    state = collect_state(cv_id)
    decision = decide(state)
    body = {"state": state, "decision": decision, "assistant": "/rag/ask"}

    if decision.agent == Agent.ASSESSMENT:
        body["question"] = public(next_question(get_flow(decision.flow_id).session))

    return body


class OrchestratorRunRequest(BaseModel):
    # Optional: analyze this career, or this job description, instead of
    # letting career_discovery_agent pick the best supported career.
    career_id: str | None = None
    job_description: str | None = Field(default=None, min_length=20, max_length=20_000)
    hours_per_week: float = Field(default=8.0, gt=0, le=80)


def step(agent: Agent, action: str) -> dict:
    return {"agent": agent.value, "action": action}


def run_career_and_gap_agents(cv_id: int, request: OrchestratorRunRequest) -> list[dict]:
    """career_discovery_agent -> gap_agent (+ knowledge_agent) -> assessment_session."""

    trace = []

    if request.job_description:
        started = gap(GapRequest(cv_id=cv_id, job_description=request.job_description))
        source = "the pasted job description"

    else:
        career_id = request.career_id

        if career_id is None:
            from module2.cv_career_recommendation import get_career_recommendations

            with http_errors():
                recommendations = get_career_recommendations(cv_id, 10).recommendations

            supported = [r for r in recommendations if r.assessment_supported]

            if not supported:
                raise HTTPException(
                    status_code=409,
                    detail=(
                        "None of the top careers is supported by the assessment yet. "
                        "Send a career_id or a job_description instead."
                    ),
                )

            best = supported[0]
            career_id = best.career_id
            trace.append(step(
                Agent.CAREER,
                f"discover_careers(): picked '{best.title}' "
                f"({best.match_percentage:g}% match), the best supported career",
            ))

        started = gap_from_career(CareerGapRequest(cv_id=cv_id, career_id=career_id))
        source = f"'{started['analysis'].job_title}'"

    analysis = started["analysis"]
    targets = collect_assessment_targets(analysis)

    trace.append(step(
        Agent.GAP,
        f"run_gap_analysis() on {source}: {len(analysis.skill_gaps)} skill gaps, "
        f"{len(analysis.root_cause_hypotheses)} suspected root causes from knowledge_agent, "
        f"{len(analysis.skills_to_verify)} skills to verify",
    ))
    trace.append(step(
        Agent.ASSESSMENT,
        f"start_session(): {len(targets)} concepts to assess",
    ))

    return trace


@app.post("/orchestrator/{cv_id}/run")
def orchestrator_run(cv_id: int, request: OrchestratorRunRequest):
    """Run the automatic steps until the user is needed.

    Stops at: CV upload, assessment questions, or learning progress.
    Returns the trace of what ran and the next decision.
    """

    trace = []

    # The user chose a career or pasted a job: start that analysis now,
    # even if a roadmap is already in progress.
    if request.career_id or request.job_description:
        trace += run_career_and_gap_agents(cv_id, request)

    for _ in range(5):  # safety limit: the pipeline has at most 4 automatic steps
        state = collect_state(cv_id)
        decision = decide(state)

        if decision.needs_user_input:
            break

        if decision.agent == Agent.CAREER:
            trace += run_career_and_gap_agents(cv_id, request)

        elif decision.agent == Agent.ROADMAP:
            new_roadmap = roadmap(
                decision.flow_id,
                RoadmapRequest(hours_per_week=request.hours_per_week),
            )
            trace.append(step(
                Agent.ROADMAP,
                f"generate_roadmap(): v{new_roadmap.version}, "
                f"{len(new_roadmap.all_items())} skills, {new_roadmap.total_weeks} weeks",
            ))

        elif decision.agent == Agent.PROGRESS:
            new_roadmap = apply_reassessment(cv_id, decision.flow_id)
            trace.append(step(
                Agent.PROGRESS,
                f"replan(): applied the reassessment, roadmap v{new_roadmap.version}",
            ))

    body = {"trace": trace, "state": state, "decision": decision, "assistant": "/rag/ask"}

    if decision.agent == Agent.ASSESSMENT:
        body["question"] = public(next_question(get_flow(decision.flow_id).session))

    return body