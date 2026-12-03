# Career Gap Agent

An AI-powered career guidance system that analyzes CVs, recommends suitable careers, identifies missing skills and knowledge gaps, evaluates users through adaptive assessments, and generates personalized learning roadmaps.

## Modules

- **module1**: CV parsing, extraction, and profile storage (FastAPI + PostgreSQL + LLM).
- **module2**: Career discovery and matching (ESCO + embeddings + ChromaDB).
- **module3**: Knowledge graph of concepts and prerequisites.
- **module4**: Job gap analysis and hidden knowledge gap detection.
- **module5**: Adaptive assessment and evaluation.
- **module6**: Personalized learning roadmaps, resource recommendations, and progress tracking.
- **RAG_module7**: Retrieval-Augmented Generation (RAG), knowledge retrieval, and user memory.

## Setup

1. Install Python 3.11 or newer.
2. Clone the repository.
3. Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   ```

4. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

5. Copy `module1/.env.example` to `module1/.env` and configure the required environment variables.
6. Start PostgreSQL and configure `DATABASE_URL`.
7. Get the career vector database folder `module2/chroma_db_rebuilt/` from the team
   (it is not in git because of its size). `/careers` needs it; `/rag/ask` still works
   without it, using the knowledge base and the knowledge graph only.

8. Put the assessment question bank at `module5/data/question_bank.json`
   (or set `QUESTION_BANK_PATH` in `module1/.env`). Without it, `/gap` returns 503.

## Run

Start the full API (CV upload, careers, gap analysis, assessment, roadmap, RAG):

```bash
python -m uvicorn app.main:app --reload
```

Note: `module1.api:app` starts the CV endpoints only.

Run the roadmap demo:

```bash
python -m module6.demo <cv_id>
```

## API Documentation

After starting the API, interactive documentation is available at:

- Swagger UI: `http://127.0.0.1:8000/docs`
- ReDoc: `http://127.0.0.1:8000/redoc`

## Tests

Run the complete test suite:

```bash
pytest -q
```

## Data Sources

Career data is based on ESCO (European Skills, Competences, Qualifications and Occupations) by the European Commission. Please credit ESCO as the data source.

## Agent orchestrator

`orchestrator/orchestrator.py` coordinates the project's agents. Each agent is an existing module:

| Agent | Module | Entry point | Responsibility |
|---|---|---|---|
| profile_agent | `module1/profile_agent.py` | `build_profile()` | CV -> validated, normalized profile |
| career_discovery_agent | `module2/career_discovery_agent.py` | `discover_careers()` | Rank and explain matching careers |
| gap_agent | `module4/gap_agent.py` | `run_gap_analysis()` | Job analysis + hidden knowledge gaps (uses `module3/knowledge_agent.py` through `module4/root_cause.py`) |
| assessment_agent | `module5/assessment_session.py` | `start_session()`, `submit_answer()` | Adaptive questions that validate or reject suspected gaps |
| roadmap_agent | `module6/roadmap_agent.py` | `generate_roadmap()` | Prerequisite-ordered personalized roadmap |
| progress_agent | `module6/progress.py` | `mark_progress()`, `replan()` | Progress, reassessment, replanning |
| memory_agent | `RAG_module7/memory_agent.py` | `retrieve_memory()` | User target, skills, gaps and assessments |

The orchestrator reads the user's state (CV, memory, latest assessment, latest roadmap)
and decides which agent runs next, with an explicit reason (`decide()`, rule-based and unit-tested).
The RAG assistant (`POST /rag/ask`) is available at every step.

- `GET /orchestrator/agents` - the agents and their modules.
- `GET /orchestrator/{cv_id}/next` - the next agent, the reason and the endpoint to call.
- `POST /orchestrator/{cv_id}/run` - runs the automatic agents in order
  (career discovery -> gap -> assessment start, roadmap, apply reassessment)
  and stops when the user is needed (CV upload, answering questions, learning).
  Optional body: `{"career_id": "...", "job_description": "...", "hours_per_week": 8}`.