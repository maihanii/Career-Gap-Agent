# Career Gap Agent

An AI career system. It reads a CV, suggests suitable careers, finds the skills
the user is missing, tests the underlying fundamentals, and builds a
personalized learning roadmap.

## Modules
- **module1**: CV parsing and profile storage (FastAPI + Postgres + LLM)
- **module2**: Career discovery (ESCO + embeddings + ChromaDB)
- **module3**: Knowledge graph of concepts and prerequisites
- **module4**: Gap analysis (job gaps and hidden knowledge gaps)
- **module5**: Adaptive assessment
- **module6**: Learning roadmap and progress tracking

## Setup
1. Install Python 3.11 or newer.
2. Create and activate a virtual environment: `python -m venv .venv`
3. Install dependencies: `pip install -r requirements.txt`
4. Copy `module1/.env.example` to `module1/.env` and fill in the values.
5. Start Postgres and set its connection URL in `DATABASE_URL`.

## Run
- API: `uvicorn module1.api:app --reload`
- Full roadmap demo: `python -m module6.demo <cv_id>`

## Tests
`pytest`

## Data
Career data comes from ESCO (European Commission). Please credit ESCO as the
data source.