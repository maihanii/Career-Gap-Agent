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
7. Ensure the career vector database and knowledge graph data are available in their expected project paths.

## Run

Start the API:

```bash
python -m uvicorn module1.api:app --reload
```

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