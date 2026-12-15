import asyncio
import sys
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from enterprise_rag.DB.pool import create_connection_pool
from enterprise_rag.ingestion.ingestion import ingest_s3_bucket
from enterprise_rag.scripts.upload_doc import upload_pdfs_from_source


class LocalPDFUploadRequest(BaseModel):
    source_path: str = Field(
        ...,
        description="Local path to a PDF file or a directory containing PDF files.",
    )
    s3_prefix: str = Field(
        default="documents",
        description="Optional S3 key prefix (default: 'documents').",
    )
    bucket_name: str | None = Field(
        default=None,
        description="Optional S3 bucket name override (defaults to S3_BUCKET from .env).",
    )


class UploadedPDFResponse(BaseModel):
    file_name: str
    title: str
    file_path: str
    size_bytes: int
    content_type: str
    s3_bucket: str
    s3_key: str
    uploaded: bool


class LocalPDFUploadResponse(BaseModel):
    uploaded_count: int
    files: list[UploadedPDFResponse]


class S3IngestionRequest(BaseModel):
    bucket_name: str | None = Field(
        default=None,
        description="Optional S3 bucket name override (defaults to S3_BUCKET from .env).",
    )
    s3_prefix: str = Field(
        default="",
        description="Optional S3 key prefix to filter PDFs (defaults to '' to load all PDFs in the bucket).",
    )
    s3_keys: list[str] | None = Field(
        default=None,
        description="Optional explicit list of S3 object keys to ingest instead of listing by prefix.",
    )
    chunk_size: int = Field(
        default=1000,
        ge=1,
        description="Maximum character size of each text chunk.",
    )
    chunk_overlap: int = Field(
        default=200,
        ge=0,
        description="Character overlap between consecutive chunks.",
    )


class IngestedPDFResponse(BaseModel):
    file_name: str
    title: str
    s3_bucket: str
    s3_key: str
    size_bytes: int
    page_count: int
    chunk_count: int


class S3IngestionResponse(BaseModel):
    ingested_count: int
    total_pages: int
    total_chunks: int
    files: list[IngestedPDFResponse]


@asynccontextmanager
async def lifespan(app: FastAPI):
    pool = create_connection_pool()

    await pool.open(wait=True)

    app.state.db_pool = pool

    try:
        yield

    finally:
        await pool.close()


app = FastAPI(lifespan=lifespan)


@app.get("/health/db")
async def database_health(request: Request):

    try:
        async with request.app.state.db_pool.connection() as conn:

            result = await conn.execute("""
                SELECT
                    current_database() AS database,
                    current_user AS username,
                    NOW() AS server_time
                """)

            return {"status": "connected", "database": await result.fetchone()}

    except Exception as e:
        raise HTTPException(
            status_code=503, detail=f"Database connection failed: {str(e)}"
        )


@app.post("/documents/upload", response_model=LocalPDFUploadResponse)
async def upload_local_pdfs(payload: LocalPDFUploadRequest):
    """Temporary endpoint to upload local PDF file(s) or a directory of PDFs to S3."""
    try:
        uploaded_pdfs = await run_in_threadpool(
            upload_pdfs_from_source,
            source=payload.source_path,
            s3_prefix=payload.s3_prefix,
            bucket_name=payload.bucket_name,
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to upload PDF(s) to S3: {str(e)}"
        )

    return LocalPDFUploadResponse(
        uploaded_count=len(uploaded_pdfs),
        files=[
            UploadedPDFResponse(
                file_name=item.pdf.file_name,
                title=item.pdf.title,
                file_path=str(item.pdf.file_path),
                size_bytes=item.pdf.size_bytes,
                content_type=item.pdf.content_type,
                s3_bucket=item.s3_bucket,
                s3_key=item.s3_key,
                uploaded=item.uploaded,
            )
            for item in uploaded_pdfs
        ],
    )


@app.post("/documents/ingest", response_model=S3IngestionResponse)
async def ingest_s3_pdfs(payload: S3IngestionRequest | None = None):
    """Load PDFs from the S3 bucket and pass them to the ingestion pipeline."""
    request_payload = payload or S3IngestionRequest()
    try:
        ingested_pdfs = await run_in_threadpool(
            ingest_s3_bucket,
            bucket_name=request_payload.bucket_name,
            s3_prefix=request_payload.s3_prefix,
            s3_keys=request_payload.s3_keys,
            chunk_size=request_payload.chunk_size,
            chunk_overlap=request_payload.chunk_overlap,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to ingest PDF(s) from S3: {str(e)}"
        )

    return S3IngestionResponse(
        ingested_count=len(ingested_pdfs),
        total_pages=sum(item.page_count for item in ingested_pdfs),
        total_chunks=sum(item.chunk_count for item in ingested_pdfs),
        files=[
            IngestedPDFResponse(
                file_name=item.file_name,
                title=item.title,
                s3_bucket=item.s3_bucket,
                s3_key=item.s3_key,
                size_bytes=item.size_bytes,
                page_count=item.page_count,
                chunk_count=item.chunk_count,
            )
            for item in ingested_pdfs
        ],
    )


def run_server(host: str = "127.0.0.1", port: int = 8000) -> None:
    """Run the FastAPI server with a psycopg-compatible event loop on Windows."""
    import uvicorn

    config = uvicorn.Config(app, host=host, port=port)
    server = uvicorn.Server(config)

    if sys.platform == "win32":
        asyncio.run(server.serve(), loop_factory=asyncio.SelectorEventLoop)
    else:
        asyncio.run(server.serve())


if __name__ == "__main__":
    run_server()
