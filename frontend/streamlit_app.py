"""Streamlit front end for the Career Gap Agent API.

Start the API first, then the front end:
    uvicorn app.main:app
    streamlit run frontend/streamlit_app.py

Settings (environment, module1/.env, or .streamlit/secrets.toml):
    API_URL  default http://127.0.0.1:8000
    API_KEY  the same key the API checks in X-API-Key
"""

import os
from pathlib import Path

import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / "module1" / ".env")

STATUS_WEIGHT = {"todo": 0.0, "in_progress": 0.5, "done": 1.0}
STATUS_LABELS = {"todo": "To do", "in_progress": "In progress", "done": "Done"}
DONT_KNOW = -1
LONG_TIMEOUT = 900 

st.set_page_config(page_title="Career Gap Agent", page_icon="🎯", layout="wide")

state = st.session_state

DEFAULTS = {
    "cv_id": None,
    "flow_id": None,
    "flow_kind": None,
    "question": None,
    "last_correct": None,
    "analysis": None,
    "report": None,
    "roadmap": None,
    "careers": None,
    "trace": None,
    "chat": [],
    "flash": None,
    "flash_error": None,
}

for name, value in DEFAULTS.items():
    if name not in state:
        state[name] = value


def setting(name: str, default: str = "") -> str:
    try:
        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:  # no secrets.toml
        pass

    return os.getenv(name, default)


class ApiError(Exception):
    pass


def api(method: str, path: str, timeout: int = 120, **kwargs):
    url = state.api_url.rstrip("/") + path

    try:
        response = requests.request(
            method,
            url,
            headers={"X-API-Key": state.api_key},
            timeout=timeout,
            **kwargs,
        )
    except requests.RequestException as error:
        raise ApiError(
            f"Cannot reach the API at {state.api_url} ({error.__class__.__name__}). "
            "Is `uvicorn app.main:app` running?"
        ) from None

    if response.status_code >= 400:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text

        raise ApiError(f"{response.status_code}: {detail}")

    return response.json() if response.content else None


def call(method: str, path: str, spinner: str = "Working...", **kwargs):
    """Call the API and show the error on the page instead of raising."""

    try:
        with st.spinner(spinner):
            return api(method, path, **kwargs)
    except ApiError as error:
        st.error(str(error))
        return None


def text(*parts) -> str:
    return " ".join(str(p) for p in parts if p)


def load_roadmap(cv_id: int):
    try:
        return api("GET", f"/roadmaps/{cv_id}")
    except ApiError:
        return None


def resume_assessment(cv_id: int) -> None:
    """If the orchestrator says an assessment is running, continue it."""

    try:
        body = api("GET", f"/orchestrator/{cv_id}/next")
    except ApiError:
        return

    decision = body["decision"]

    if decision["agent"] == "assessment_session":
        state.flow_id = decision["flow_id"]
        state.flow_kind = body["state"].get("flow_kind") or "gap"
        state.question = body.get("question")


def select_cv(cv_id: int) -> None:
    state.cv_id = cv_id

    for name in ("flow_id", "flow_kind", "question", "last_correct", "analysis",
                 "report", "careers", "trace"):
        state[name] = None

    state.chat = []
    state.roadmap = load_roadmap(cv_id)
    resume_assessment(cv_id)


def start_flow(result, kind: str = "gap") -> None:
    if not result:
        return

    state.flow_id = result["flow_id"]
    state.flow_kind = kind
    state.question = result.get("question")
    state.last_correct = None
    state.report = None

    if result.get("analysis"):
        state.analysis = result["analysis"]

    if state.question:
        state.flash = "Started: open the **4 · Assessment** tab to answer the questions."
    else:
        state.flash = "Nothing to assess: open the **4 · Assessment** tab to build the roadmap."

    st.rerun()


def completion(roadmap: dict) -> float:
    items = [item for phase in roadmap["phases"] for item in phase["items"]]
    total = sum(item["est_hours"] for item in items)

    if total == 0:
        return 100.0 if roadmap.get("completed_skills") else 0.0

    done = sum(item["est_hours"] * STATUS_WEIGHT[item["status"]] for item in items)

    return round(100 * done / total, 1)


def update_status(item_key: str, widget_key: str) -> None:
    status = state[widget_key]

    try:
        api("PATCH", f"/roadmaps/{state.cv_id}/progress",
            json={"skill": item_key, "status": status})
    except ApiError as error:
        state.flash_error = f"Could not save the progress: {error}"
        return

    for phase in state.roadmap["phases"]:
        for item in phase["items"]:
            if item["key"] == item_key:
                item["status"] = status


def show_profile(data: dict) -> None:
    info = data.get("personal_info") or {}
    st.subheader(info.get("name") or "Profile")

    if data.get("professional_summary"):
        st.write(data["professional_summary"])

    left, right = st.columns(2)

    with left:
        st.markdown("**Skills**")
        st.write(", ".join(data.get("all_skills") or []) or "—")

        dropped = (data.get("validation") or {}).get("dropped_skills") or []

        if dropped:
            st.caption("Removed because the CV text does not mention them: " + ", ".join(dropped))

    with right:
        st.markdown("**Education**")
        for item in data.get("education") or []:
            st.write("- " + text(item.get("degree"), item.get("field_of_study"),
                                 "—", item.get("institution")))

        st.markdown("**Experience**")
        for item in data.get("experience") or []:
            dates = text(item.get("start_date"), "–", item.get("end_date"))
            st.write("- " + text(item.get("job_title"), "@", item.get("company"), f"({dates})"))

    projects = data.get("projects") or []

    if projects:
        with st.expander(f"Projects ({len(projects)})"):
            for project in projects:
                st.markdown(f"**{project.get('name') or 'Project'}**: {project.get('description') or ''}")
                if project.get("technologies"):
                    st.caption(", ".join(project["technologies"]))

    with st.expander("Full extracted data (JSON)"):
        st.json(data)


def show_analysis(analysis: dict) -> None:
    st.subheader(f"Gap analysis: {analysis.get('job_title') or 'Target job'}")

    left, right = st.columns(2)
    left.markdown("**Matched skills**")
    left.write(", ".join(analysis.get("matched_skills") or []) or "—")

    to_verify = analysis.get("skills_to_verify") or []
    right.markdown("**Claimed only (no project or job behind them)**")
    right.write(", ".join(to_verify) or "—")

    gaps = analysis.get("skill_gaps") or []

    if gaps:
        st.markdown("**Skill gaps**")
        st.dataframe(
            [{"Skill": g["skill"], "Type": g["requirement_type"], "Status": g["status"]}
             for g in gaps],
            hide_index=True,
        )

    experience = analysis.get("experience_gap")

    if experience:
        user_years = experience.get("user_years")
        st.warning(
            f"Experience: the job asks for {experience['required_years']:g} years, "
            f"the CV shows {'unknown' if user_years is None else f'{user_years:g}'}."
        )

    for reason in analysis.get("confirmed_reasons") or []:
        st.error(f"Confirmed reason (company feedback): {reason}")

    factors = analysis.get("potential_factors") or []

    if factors:
        with st.expander(f"Potential factors, not confirmed ({len(factors)})"):
            for factor in factors:
                st.write(f"- {factor}")

    hypotheses = analysis.get("root_cause_hypotheses") or []

    if hypotheses:
        with st.expander(f"Suspected root causes ({len(hypotheses)}), to be checked by the assessment"):
            for h in hypotheses:
                names = ", ".join(c["concept_name"] for c in h["candidates"][:4])
                st.write(f"- **{h['gap_skill']}** ({h['gap_kind']}): {names}")


def show_report(result: dict) -> None:
    report = result["report"]
    st.subheader(f"Assessment report · {report['questions_asked']} questions")

    gaps = report["knowledge_gaps"]

    if gaps:
        st.markdown("**Validated knowledge gaps**")
        st.dataframe(
            [{
                "Concept": g["concept_name"],
                "Score": f"{g['correct']}/{g['asked']}",
                "Confidence %": g["confidence"],
                "Explains": ", ".join(g["explains"]),
            } for g in gaps],
            hide_index=True,
        )
    else:
        st.success("No knowledge gap was confirmed.")

    if report["cleared_concepts"]:
        st.markdown("**You know:** " + ", ".join(report["cleared_concepts"]))

    if report["untested_concepts"]:
        st.caption("Not tested (no evidence either way): " + ", ".join(report["untested_concepts"]))

    changes = result.get("confidence_changes") or {}

    if changes:
        st.markdown("**Confidence before → after**")
        columns = st.columns(min(len(changes), 4))

        for index, (name, change) in enumerate(changes.items()):
            columns[index % len(columns)].metric(
                name,
                f"{change['after']:g}%",
                delta=f"{change['after'] - change['before']:+.1f}",
            )


with st.sidebar:
    st.title("🎯 Career Gap Agent")
    st.text_input("API URL", value=setting("API_URL", "http://127.0.0.1:8000"), key="api_url")
    st.text_input("API key", value=setting("API_KEY"), type="password", key="api_key")

    if st.button("Check the system (and warm up)"):
        try:
            with st.spinner("Checking, and loading the model if needed..."):
                response = requests.get(
                    state.api_url.rstrip("/") + "/health/ready",
                    params={"warm": "true"},
                    headers={"X-API-Key": state.api_key},
                    timeout=LONG_TIMEOUT,
                )

            try:
                checks = response.json().get("checks")
            except ValueError:
                checks = None

            if checks:
                for check, ok in checks.items():
                    st.write(("✅ " if ok else "❌ ") + check)
            elif response.status_code == 401:
                st.error("The API key is wrong (check API_KEY in module1/.env).")
            else:
                st.success("✅ The API is running.")
        except requests.RequestException:
            st.error("The API is not running.")

    st.divider()

    try:
        cvs = api("GET", "/cv", params={"limit": 100})
    except ApiError as error:
        st.error(str(error))
        st.stop()

    if cvs:
        ids = [cv["id"] for cv in cvs]
        labels = {cv["id"]: f"#{cv['id']} · {cv['filename']}" for cv in cvs}
        index = ids.index(state.cv_id) if state.cv_id in ids else None
        chosen = st.selectbox("Active CV", ids, index=index, format_func=labels.get, placeholder="Upload a CV or pick a saved one")

        if chosen is not None and chosen != state.cv_id:
            select_cv(chosen)
    else:
        st.info("No CV yet: upload one in the first tab.")

    st.caption("Career data: ESCO, European Commission.")


# The message box is always created, even when empty, so the tabs below
# keep the same position and Streamlit does not jump back to the first tab.
messages = st.container()

if state.flash:
    messages.success(state.flash)
    state.flash = None

if state.flash_error:
    messages.error(state.flash_error)
    state.flash_error = None

tabs = st.tabs([
    "1 · CV",
    "2 · Careers",
    "3 · Job analysis",
    "4 · Assessment",
    "5 · Roadmap",
    "6 · Assistant",
    "🤖 Orchestrator",
])


def need_cv() -> bool:
    if state.cv_id is None:
        st.info("Upload or select a CV first.")
        return True
    return False


with tabs[0]:
    st.header("Upload a CV")
    upload = st.file_uploader("PDF, DOCX or TXT (max 5 MB)", type=["pdf", "docx", "txt"])

    if upload is not None and st.button("Upload and analyze", type="primary"):
        result = call(
            "POST",
            "/cv/upload",
            "Reading the CV with the LLM...",
            timeout=LONG_TIMEOUT,
            files={"file": (upload.name, upload.getvalue(),
                            upload.type or "application/octet-stream")},
        )

        if result:
            select_cv(result["profile"]["id"])
            state.flash = f"CV #{result['profile']['id']} saved. Next: **2 · Careers**."
            st.rerun()

    if state.cv_id is not None:
        st.divider()
        profile = call("GET", f"/cv/{state.cv_id}")

        if profile:
            show_profile(profile["extracted_data"])


with tabs[1]:
    st.header("Career discovery")

    if not need_cv():
        top_n = st.slider("How many careers", 3, 20, 5)

        if st.button("Find careers", type="primary"):
            state.careers = call(
                "GET",
                f"/careers/{state.cv_id}",
                "Matching your profile with about 3,000 ESCO careers "
                "(the first run loads the embedding model)...",
                timeout=LONG_TIMEOUT,
                params={"top_n": top_n},
            )

        for career in (state.careers or {}).get("recommendations", []):
            with st.container(border=True):
                title_col, score_col = st.columns([4, 1])
                title_col.subheader(career["title"].capitalize())
                score_col.metric("Match", f"{career['match_percentage']:.0f}%")
                st.write(career["explanation"])

                matched = career["matched_required_skills"]
                missing = career["missing_required_skills"]

                if matched:
                    st.caption("✅ " + ", ".join(matched[:8]))
                if missing:
                    st.caption("➕ To learn: " + ", ".join(missing[:8]))

                if career["assessment_supported"]:
                    if st.button("Analyze this career", key=f"gap_{career['career_id']}"):
                        start_flow(call(
                            "POST",
                            "/gap/career",
                            "Analyzing the gap with the knowledge graph...",
                            timeout=LONG_TIMEOUT,
                            json={"cv_id": state.cv_id, "career_id": career["career_id"]},
                        ))
                else:
                    st.caption("The assessment and roadmap do not cover this career yet.")


with tabs[2]:
    st.header("Analyze a job description")

    if not need_cv():
        job_description = st.text_area("Paste the job description", height=220)
        feedback = st.text_area(
            "Rejection feedback from the company (optional, one per line)",
            height=80,
            help="Only what the company actually said. Nothing is invented.",
        )

        if st.button("Analyze the job", type="primary"):
            if len(job_description.strip()) < 20:
                st.warning("The job description is too short.")
            else:
                start_flow(call(
                    "POST",
                    "/gap",
                    "Reading the job description with the LLM...",
                    timeout=LONG_TIMEOUT,
                    json={
                        "cv_id": state.cv_id,
                        "job_description": job_description,
                        "feedback": [line.strip() for line in feedback.splitlines() if line.strip()],
                    },
                ))

        if state.analysis:
            st.divider()
            show_analysis(state.analysis)


with tabs[3]:
    st.header("Adaptive assessment")

    if need_cv():
        pass

    elif state.flow_id is None:
        st.info("Start from **2 · Careers** or **3 · Job analysis**, or run the orchestrator.")

        if state.report:
            show_report(state.report)

    else:
        if state.flow_kind == "reassessment":
            st.caption("Reassessment of your roadmap skills")
        elif state.analysis:
            with st.expander("Gap analysis behind this assessment"):
                show_analysis(state.analysis)

        if state.last_correct == "skipped":
            st.info("➖ Skipped: counted as not known yet")
        elif state.last_correct is True:
            st.success("✅ Correct")
        elif state.last_correct is False:
            st.error("❌ Wrong")

        question = state.question

        if question:
            st.subheader(question["text"])
            options = question["options"]

            choice = st.radio(
                "Your answer",
                list(range(len(options))) + [DONT_KNOW],
                index=None,
                format_func=lambda i: "I don't know" if i == DONT_KNOW else options[i],
                key=f"answer_{question['question_id']}",
            )

            if st.button("Submit answer", type="primary", disabled=choice is None):
                result = call(
                    "POST",
                    f"/flows/{state.flow_id}/answer",
                    json={
                        "question_id": question["question_id"],
                        "chosen_index": None if choice == DONT_KNOW else choice,
                    },
                )

                if result:
                    state.last_correct = "skipped" if choice == DONT_KNOW else result["correct"]
                    state.question = result["question"]

                    if "report" in result:
                        state.report = result

                    st.rerun()

        else:
            st.success("The assessment is finished.")

            if state.report:
                show_report(state.report)

            new_roadmap = None

            if state.flow_kind == "reassessment":
                if st.button("Apply the reassessment (new roadmap version)", type="primary"):
                    new_roadmap = call(
                        "POST",
                        f"/roadmaps/{state.cv_id}/reassess/{state.flow_id}/apply",
                        "Replanning...",
                    )
            else:
                hours = st.slider("Hours per week you can study", 2, 40, 8)

                if st.button("Build my roadmap", type="primary"):
                    new_roadmap = call(
                        "POST",
                        f"/flows/{state.flow_id}/roadmap",
                        "Building the roadmap...",
                        json={"hours_per_week": hours},
                    )

            if new_roadmap:
                state.roadmap = new_roadmap
                state.flow_id = None  # this flow is done; avoids a duplicate roadmap
                state.flash = f"Roadmap v{new_roadmap['version']} is ready: open **5 · Roadmap**."
                st.rerun()


with tabs[4]:
    st.header("Personalized roadmap")

    if need_cv():
        pass

    elif state.roadmap is None:
        st.info("No roadmap yet. Finish an assessment first.")

        if st.button("Reload"):
            state.roadmap = load_roadmap(state.cv_id)
            st.rerun()

    else:
        roadmap = state.roadmap
        items = [item for phase in roadmap["phases"] for item in phase["items"]]

        st.subheader(f"{roadmap['target_career']} · version {roadmap['version']}")

        percent = completion(roadmap)
        a, b, c = st.columns(3)
        a.metric("Completed", f"{percent:g}%")
        b.metric("Total hours", f"{roadmap['total_hours']:g}")
        c.metric("Weeks", roadmap["total_weeks"])
        st.progress(min(percent / 100, 1.0))

        for warning in roadmap.get("warnings") or []:
            st.warning(warning)

        if not items:
            st.success("Nothing left to learn for this target. Goal reached 🎉")

        first_open = next(
            (p["order"] for p in roadmap["phases"]
             if any(i["status"] != "done" for i in p["items"])),
            None,
        )

        for phase in roadmap["phases"]:
            label = (f"{phase['title']} · weeks {phase['start_week']}–{phase['end_week']}"
                     f" · {phase['est_hours']:g} h")

            with st.expander(label, expanded=phase["order"] == first_open):
                for item in phase["items"]:
                    info_col, status_col = st.columns([4, 1])

                    with info_col:
                        tag = "prerequisite" if item["is_prerequisite"] else (item["importance"] or "")
                        st.markdown(
                            f"**{item['skill']}** · {item['current_level']} → {item['target_level']}"
                            f" · {item['est_hours']:g} h · _{tag}_"
                        )
                        st.caption(item["reason"])

                        for resource in item["resources"]:
                            name = (f"[{resource['title']}]({resource['url']})"
                                    if resource.get("url") else resource["title"])
                            st.markdown(
                                f"- {name} · {resource['provider']} · {resource['level']}"
                                f" · {resource['est_hours']:g} h"
                            )

                        if item["needs_resources"]:
                            st.caption("No resource in the catalog yet: hours are an estimate.")

                    widget_key = f"status_{roadmap['version']}_{item['key']}"
                    status_col.selectbox(
                        "Status",
                        list(STATUS_LABELS),
                        index=list(STATUS_LABELS).index(item["status"]),
                        format_func=STATUS_LABELS.get,
                        key=widget_key,
                        on_change=update_status,
                        args=(item["key"], widget_key),
                    )

                st.caption("Checkpoint: " + phase["checkpoint"])

        st.divider()

        if st.button("Reassess my roadmap skills"):
            start_flow(call("POST", f"/roadmaps/{state.cv_id}/reassess"), kind="reassessment")


with tabs[5]:
    st.header("Learning assistant (RAG)")

    if not need_cv():
        for message in state.chat:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

                if message.get("sources"):
                    with st.expander("Sources"):
                        for source in message["sources"]:
                            st.markdown(f"- **{source['title']}** · {source['source']}")

        with st.form("ask", clear_on_submit=True):
            question_text = st.text_input("Ask about your gaps, your roadmap or a concept")
            asked = st.form_submit_button("Ask")

        if asked and len(question_text.strip()) >= 3:
            state.chat.append({"role": "user", "content": question_text})
            answer = call(
                "POST",
                "/rag/ask",
                "Retrieving and answering...",
                timeout=LONG_TIMEOUT,
                json={"cv_id": state.cv_id, "question": question_text},
            )

            if answer:
                state.chat.append({
                    "role": "assistant",
                    "content": answer["answer"],
                    "sources": answer["sources"],
                })

            st.rerun()


with tabs[6]:
    st.header("Agent orchestrator")

    if not need_cv():
        try:
            nxt = api("GET", f"/orchestrator/{state.cv_id}/next")
        except ApiError as error:
            st.error(str(error))
            nxt = None

        if nxt:
            decision = nxt["decision"]

            with st.container(border=True):
                st.markdown(f"**Next step:** `{decision['agent']}` ({decision['kind']})")
                st.write(decision["action"])
                st.caption(f"Why: {decision['reason']}  ·  {decision['method']} {decision['endpoint']}")

            with st.expander("What the orchestrator knows about this user"):
                st.json(nxt["state"])

        st.markdown("**Run the automatic steps** (stops when you are needed)")
        found = [c for c in (state.careers or {}).get("recommendations", []) if c["assessment_supported"]]
        titles = {c["career_id"]: c["title"].capitalize() for c in found}
        career_id = st.selectbox(
            "Career (optional: otherwise the best supported career is picked)",
            [""] + list(titles),
            format_func=lambda cid: titles.get(cid, "Let the system pick"),
        )
        if not found:
            st.caption("Run **Find careers** in the Careers tab first to choose a career by name here.")
        job_text = st.text_area("Or a job description (optional)", height=100)
        hours = st.slider("Hours per week", 2, 40, 8, key="orchestrator_hours")

        if st.button("Run", type="primary"):
            body = {"hours_per_week": hours}

            if career_id.strip():
                body["career_id"] = career_id.strip()
            if len(job_text.strip()) >= 20:
                body["job_description"] = job_text.strip()

            result = call(
                "POST",
                f"/orchestrator/{state.cv_id}/run",
                "Agents are working...",
                timeout=LONG_TIMEOUT,
                json=body,
            )

            if result:
                state.trace = result["trace"]
                decision = result["decision"]

                if decision["agent"] == "assessment_session":
                    state.flow_id = decision["flow_id"]
                    state.flow_kind = result["state"].get("flow_kind") or "gap"
                    state.question = result.get("question")
                    state.last_correct = None

                state.roadmap = load_roadmap(state.cv_id)
                state.flash = f"Orchestrator stopped at: {decision['action']}"
                st.rerun()

        if state.trace:
            st.markdown("**Last run**")
            for number, step in enumerate(state.trace, start=1):
                st.write(f"{number}. `{step['agent']}`: {step['action']}")

        with st.expander("Memory and event history"):
            try:
                memory = api("GET", f"/memory/{state.cv_id}")
                st.json(memory["memory"])
                st.dataframe(
                    [{"When": e["created_at"][:19].replace("T", " "),
                      "Event": e["event_type"]} for e in memory["history"]],
                    hide_index=True,
                )
            except ApiError:
                st.caption("Nothing remembered yet.")