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
- **orchestrator**: Decides which agent or service runs next for a user (see below).
- **app**: The FastAPI application that connects all modules (`app/main.py`).

## Setup

1. Install Python 3.12 or newer (NumPy 2.5 does not support 3.11).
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

8. The assessment question bank is included at `module5/data/question_bank.json`
   (6,992 questions). To use another file, set `QUESTION_BANK_PATH` in `module1/.env`.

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

## Orchestrator

`orchestrator/orchestrator.py` decides which part of the system runs next for a user.

**Agents** (analyze or decide)

| Agent | Module | Entry point |
|---|---|---|
| profile_agent | `module1/profile_agent.py` | `build_profile()` |
| career_discovery_agent | `module2/career_discovery_agent.py` | `discover_careers()` |
| gap_agent | `module4/gap_agent.py` | `run_gap_analysis()` - job analysis + hidden gaps |
| knowledge_agent | `module3/knowledge_agent.py` | `get_root_cause_candidates()` - used by gap_agent |
| roadmap_agent | `module6/roadmap_agent.py` | `generate_roadmap()` |
| rag_assistant | `RAG_module7/rag_pipeline.py` | `build_rag_context()` - `POST /rag/ask`, any step |

**Services** (run a process with the user): `module5/assessment_session.py` (adaptive assessment),
`module6/progress.py` (progress, reassessment, replanning).

**Storage** (state the orchestrator reads): memory (`RAG_module7/memory_store.py`),
assessment flows (`module5/assessment_store.py`), CV profiles (`module1/database.py`).

The routing rules are in `decide()` (rule-based and unit-tested).

- `GET /orchestrator/agents` - agents, services and storage with their modules.
- `GET /orchestrator/{cv_id}/next` - the next step, the reason and the endpoint to call.
- `GET /memory/{cv_id}` - what the system remembers about the user, and the event history.
- `POST /orchestrator/{cv_id}/run` - runs the automatic steps
  (career discovery -> gap -> assessment start, roadmap, apply reassessment)
  and stops when the user is needed (CV upload, answering questions, learning).
  Optional body: `{"career_id": "...", "job_description": "...", "hours_per_week": 8}`.

## API Documentation

After starting the API, interactive documentation is available at:

- Swagger UI: `http://127.0.0.1:8000/docs`
- ReDoc: `http://127.0.0.1:8000/redoc`

## Tests

Fast tests (no embedding model, ChromaDB or LLM needed; uses a temporary SQLite database):

```bash
pytest -q
```

Slow integration tests (need the embedding model, ChromaDB and the question bank):

```bash
pytest -q -m integration
```

## Data Sources

Career data is based on ESCO (European Skills, Competences, Qualifications and Occupations) by the European Commission. Please credit ESCO as the data source.