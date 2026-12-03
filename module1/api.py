"""FastAPI application for CV upload and profile management."""

import os
import tempfile
import logging
from contextlib import asynccontextmanager
from starlette.concurrency import run_in_threadpool
import secrets

import openai
from fastapi import FastAPI, UploadFile, File, HTTPException, Request, Query, Security
from fastapi.security import APIKeyHeader
from fastapi.responses import JSONResponse

from module1.database import (
    initialize_database,
    get_cv,
    get_all_cvs,
    update_cv,
    delete_cv
)

from module1.profile_agent import process_cv_file
from module1.schemas import CVSchema

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MAX_FILE_SIZE = 5 * 1024 * 1024  # 5 MB
ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt"}

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize the database when the API starts."""

    initialize_database()
    logger.info("Database initialized successfully.")

    yield

# Declares the X-API-Key header in the OpenAPI schema, so Swagger (/docs) shows
# an "Authorize" button and sends the key. The check itself is the middleware below.
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)

app = FastAPI(
    title="Career Gap Agent API",
    description="API for uploading CVs and managing extracted profiles.",
    version="1.0.0",
    lifespan=lifespan,
    dependencies=[Security(api_key_header)],
)


PUBLIC_PATHS = {"/health", "/docs", "/openapi.json", "/redoc"}


@app.middleware("http")
async def require_api_key(request: Request, call_next):
    """Every endpoint except /health and the docs needs the X-API-Key header."""

    if request.url.path in PUBLIC_PATHS or os.getenv("AUTH_DISABLED") == "1":
        return await call_next(request)

    expected = os.getenv("API_KEY", "")
    given = request.headers.get("X-API-Key", "")

    if not expected or not secrets.compare_digest(
        given.encode("utf-8"), expected.encode("utf-8")
    ):
        return JSONResponse(status_code=401, content={"detail": "Invalid API key."})

    return await call_next(request)


@app.get("/health")
def health_check():
    return {"status": "ok"}

@app.post("/cv/upload", status_code=201)
async def upload_cv(file: UploadFile = File(...)):
    """Upload a CV, extract its information, and save the profile."""

    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="No filename was provided."
        )

    original_filename = file.filename.replace("\\", "/").split("/")[-1]
    extension = os.path.splitext(original_filename)[1].lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file type. Upload PDF, DOCX, or TXT."
        )

    file_content = await file.read(MAX_FILE_SIZE + 1)

    if not file_content:
        raise HTTPException(
            status_code=400,
            detail="The uploaded file is empty."
        )

    if len(file_content) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="File size exceeds the 5 MB limit."
        )

    temp_file_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            suffix=extension,
            delete=False
        ) as temp_file:

            temp_file.write(file_content)
            temp_file_path = temp_file.name

        logger.info("Processing uploaded CV: %s", original_filename)

        profile = await run_in_threadpool(
            process_cv_file,
            temp_file_path,
            original_filename
        )

        logger.info(
            "CV processed successfully. ID: %s",
            profile["id"]
        )

        return {
            "message": "CV uploaded and processed successfully.",
            "profile": profile
        }

    except openai.APITimeoutError as error:
        logger.warning("LLM timeout while processing CV")

        raise HTTPException(
            status_code=504,
            detail="The LLM did not answer in time. Try again."
        ) from error

    except openai.APIError as error:
        logger.warning("LLM error while processing CV: %s", error.__class__.__name__)

        raise HTTPException(
            status_code=502,
            detail=f"The LLM request failed: {error.__class__.__name__}."
        ) from error

    except ValueError as error:
        logger.warning("CV validation error: %s", error)

        raise HTTPException(
            status_code=422,
            detail=str(error)
        ) from error

    except Exception:
        logger.exception("Error while processing CV")

        raise HTTPException(
            status_code=500,
            detail="An error occurred while processing the CV."
        ) from None

    finally:
        if temp_file_path and os.path.exists(temp_file_path):
            os.remove(temp_file_path)

        await file.close()


@app.get("/cv")
async def list_cvs(
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
):
    """Return a page of saved CV summaries."""

    try:
        return await run_in_threadpool(get_all_cvs, limit, offset)

    except Exception:
        logger.exception("Could not retrieve CV profiles")

        raise HTTPException(
            status_code=500,
            detail="Could not retrieve CV profiles."
        ) from None

@app.get("/cv/{cv_id}")
async def get_cv_by_id(cv_id: int):
    """Return one saved CV profile by its ID."""

    try:
        profile = await run_in_threadpool(get_cv, cv_id)

        if profile is None:
            raise HTTPException(
                status_code=404,
                detail="CV profile not found."
            )

        return profile

    except HTTPException:
        raise

    except Exception:
        logger.exception("Could not retrieve CV ID: %s", cv_id)

        raise HTTPException(
            status_code=500,
            detail="Could not retrieve the CV profile."
        ) from None


@app.put("/cv/{cv_id}")
async def update_cv_profile(cv_id: int, profile_data: CVSchema):
    """Update an existing CV profile."""

    try:
        updated_data = profile_data.model_dump(mode="json")

        result = await run_in_threadpool(
            update_cv,
            cv_id,
            updated_data
        )

        if result is None:
            raise HTTPException(
                status_code=404,
                detail="CV profile not found."
            )

        return {
            "message": "CV profile updated successfully.",
            "profile": result
        }

    except HTTPException:
        raise

    except Exception:
        logger.exception("Could not update CV ID: %s", cv_id)

        raise HTTPException(
            status_code=500,
            detail="Could not update the CV profile."
        ) from None


@app.delete("/cv/{cv_id}")
async def delete_cv_profile(cv_id: int):
    """Delete an existing CV profile."""

    try:
        result = await run_in_threadpool(delete_cv, cv_id)

        if not result:
            raise HTTPException(
                status_code=404,
                detail="CV profile not found."
            )

        return {
            "message": "CV profile deleted successfully.",
            "id": cv_id
        }

    except HTTPException:
        raise

    except Exception:
        logger.exception("Could not delete CV ID: %s", cv_id)

        raise HTTPException(
            status_code=500,
            detail="Could not delete the CV profile."
        ) from None