import logging
logging.basicConfig(level=logging.INFO)


from datetime import datetime, timezone
import hashlib
import tempfile
import os
import traceback
import uuid

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, FastAPI, BackgroundTasks, status
from pydantic_models import ChatRequest, ChatResponse, FinancialFilingMetadata
from graph import app as langgraph_app
from retriever import build_financial_nodes, index
from langchain_core.messages import HumanMessage

# Initialize FastAPI app
router = APIRouter()
app = FastAPI(title="CRAG Pipeline API")
app.include_router(router)
ingestion_jobs: dict[str, dict] = {}


def get_filing_metadata(
    company: str = Form(...),
    filing_date: int = Form(...),
    sector: str = Form(...),
    doc_id: str | None = Form(default=None),
) -> FinancialFilingMetadata:
    return FinancialFilingMetadata(
        company=company,
        filing_date=filing_date,
        sector=sector,
        doc_id=doc_id,
    )


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()

def process_filing_job(
    job_id: str,
    tmp_path: str,
    meta: FinancialFilingMetadata,
    source_filename: str,
    file_sha256: str,
) -> None:
    ingestion_jobs[job_id]["status"] = "processing"
    ingestion_jobs[job_id]["started_at"] = _now_iso()

    try:
        doc_id, nodes = build_financial_nodes(
          pdf_path=tmp_path,
          meta=meta,
          source_filename=source_filename,
          file_sha256=file_sha256,
        )
        
        index.insert_nodes(nodes)

        ingestion_jobs[job_id].update(
            {
                "status": "completed",
                "doc_id": doc_id,
                "chunks_added": len(nodes),
                "completed_at": _now_iso(),
            }
        )
    except Exception as exc:
        ingestion_jobs[job_id].update(
            {
                "status": "failed",
                "error": str(exc),
                "traceback": traceback.format_exc(),
                "completed_at": _now_iso(),
            }
        )
    finally:
        # Clean up temp file only after background processing finishes
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


@router.get("/jobs/{job_id}")
async def get_filing_job_status(job_id: str):
    job = ingestion_jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Ingestion job not found.")
    return job


@router.post("/upload", status_code=status.HTTP_202_ACCEPTED)
async def upload_financial_report(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    meta: FinancialFilingMetadata = Depends(get_filing_metadata),
):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF financial reports are supported.")

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    file_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    job_id = str(uuid.uuid4())

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(raw_bytes)
        tmp_path = tmp.name

    ingestion_jobs[job_id] = {
        "job_id": job_id,
        "status": "queued",
        "filename": file.filename,
        "metadata": {
            "company": meta.company,
            "filing_date": meta.filing_date,
            "sector": meta.sector,
        },
        "created_at": _now_iso(),
    }

    background_tasks.add_task(
        process_filing_job,
        job_id=job_id,
        tmp_path=tmp_path,
        meta=meta,
        source_filename=file.filename,
        file_sha256=file_sha256,
    )

    return {
        "job_id": job_id,
        "status": "queued",
        "filename": file.filename,
    }



@app.post("/ask", response_model=ChatResponse)
async def ask_question(req: ChatRequest):
  try:
    # Prepare the initial state dictionary for your LangGraph app
    thread_id = req.thread_id or str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}


    initial_state = {
        "messages": [HumanMessage(content=req.message)],
        "docs": [],
        "good_docs": [],
        "verdict": "",
        "reason": "",
        "strips": [],
        "kept_strips": [],
        "refined_context": "",
        "web_docs": [],
        # "answer": "",
    }

    # If your LangGraph app supports asynchronous execution natively:
    res = await langgraph_app.ainvoke(initial_state, config=config)

    # If your langgraph_app.invoke is synchronous, wrap it or call directly:
    # res = langgraph_app.invoke(initial_state)
    return ChatResponse(
        response=res["messages"][-1].content,
        thread_id=thread_id
    )
    # return {"answer": res.get("answer", "")}

  except Exception as e:
    raise HTTPException(status_code=500, detail=str(e))