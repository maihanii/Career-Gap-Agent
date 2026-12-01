
"""One API for the whole flow: CV -> careers -> gap -> assessment -> roadmap."""

import uuid

import openai
from fastapi import HTTPException
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from module1.api import app
from module4.root_cause import collect_assessment_targets
from module4.schemas import GapAnalysisResult
from module5.assessment_session import next_question, start_session, submit_answer
from module5.schemas import AssessmentSession, Question
from module5.validator import apply_results, build_report
from module6.gap_adapter import roadmap_inputs
from module6.roadmap_agent import generate_roadmap
from module6.schemas import UserConstraints


class Flow(BaseModel):
    """Everything one user run needs between requests."""

    cv_id: int
    analysis: GapAnalysisResult
    session: AssessmentSession


FLOWS: dict[str, Flow] = {}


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


def get_flow(flow_id: str) -> Flow:
    flow = FLOWS.get(flow_id)

    if flow is None:
        raise HTTPException(status_code=404, detail="Unknown flow_id.")

    return flow


@app.get("/careers/{cv_id}")
async def careers(cv_id: int, top_n: int = 5):
    from module2.career_vector_store import get_career_collection
    from module2.cv_career_recommendation import get_career_recommendations

    try:
        await run_in_threadpool(get_career_collection)

        return await run_in_threadpool(
            get_career_recommendations, cv_id, top_n
        )

    except ValueError as error:
        raise HTTPException(status_code=404, detail=str(error))

    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error))


class GapRequest(BaseModel):
    cv_id: int
    job_description: str = Field(min_length=20, max_length=20_000)
    feedback: list[str] = Field(default_factory=list)


@app.post("/gap")
async def gap(request: GapRequest):
    from module4.gap_agent import analyze_job_gap

    try:
        analysis = await run_in_threadpool(
            analyze_job_gap,
            request.cv_id,
            request.job_description,
            request.feedback,
        )

    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error))

    except RuntimeError as error:
        raise HTTPException(status_code=503, detail=str(error))

    except openai.APITimeoutError:
        raise HTTPException(
            status_code=504,
            detail="The LLM did not answer in time. Try again.",
        )

    except openai.APIError as error:
        raise HTTPException(
            status_code=502,
            detail=f"The LLM request failed: {error.__class__.__name__}.",
        )

    session = start_session(
        collect_assessment_targets(analysis),
        cv_id=request.cv_id,
    )

    flow_id = uuid.uuid4().hex

    FLOWS[flow_id] = Flow(
        cv_id=request.cv_id,
        analysis=analysis,
        session=session,
    )

    return {
        "flow_id": flow_id,
        "analysis": analysis,
        "question": public(next_question(session)),
    }


class AnswerRequest(BaseModel):
    question_id: str
    chosen_index: int | None = None


@app.post("/flows/{flow_id}/answer")
async def answer(flow_id: str, request: AnswerRequest):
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

        body["report"] = build_report(updated, flow.session)

    return body


class RoadmapRequest(BaseModel):
    hours_per_week: float = Field(default=8.0, gt=0, le=80)


@app.post("/flows/{flow_id}/roadmap")
async def roadmap(flow_id: str, request: RoadmapRequest):
    flow = get_flow(flow_id)
    report = None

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

    return generate_roadmap(
        gaps=gaps,
        known_skills=known,
        cv_id=flow.cv_id,
        target_career=flow.analysis.job_title or "Target job",
        constraints=UserConstraints(
            hours_per_week=request.hours_per_week
        ),
    )
