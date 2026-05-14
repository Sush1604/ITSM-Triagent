"""
app.py — FastAPI server connecting the React frontend to the ML pipeline.

Endpoints:
  POST /predict        — single ticket JSON body
  POST /predict-batch  — multipart CSV/XLSX upload (matches ITSMApp.jsx)
  GET  /health         — liveness probe
"""

import io, os
import numpy as np
import pandas as pd
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional

from config import MODEL_DIR, EMBED_CACHE, TEXT_CACHE, FRONTEND_COL_MAP
from model_store import models
from predictor import predict_ticket, predict_batch

# ── App setup ─────────────────────────────────────────────────────────────────
app = FastAPI(title="ITSM Triage API", version="1.0")

# Allow the React dev server (localhost:3000 / 5173) and any Netlify/Vercel URL.
# Tighten ALLOWED_ORIGINS in production.
ALLOWED_ORIGINS = os.getenv(
    "ALLOWED_ORIGINS",
    "http://localhost:3000,http://localhost:5173,http://localhost:5174"
).split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Startup: load models ──────────────────────────────────────────────────────
@app.on_event("startup")
def startup():
    if not os.path.exists(os.path.join(MODEL_DIR, "clf_cat.pkl")):
        raise RuntimeError(
            "Models not found. Run `python train.py` first to build and save the models."
        )
    models.load()

    # Rebuild FAISS index from cached embeddings + training data
    if os.path.exists(EMBED_CACHE):
        from data_pipeline import build_dataframe
        from embeddings import get_or_build_embeddings
        df  = build_dataframe()
        emb = get_or_build_embeddings(df["text_combined"].values)
        models.build_rag_index(df, emb)


# ── Health ────────────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {"status": "ok", "models_loaded": models.clf_cat is not None}


# ── Single ticket ─────────────────────────────────────────────────────────────
class TicketRequest(BaseModel):
    description:  str
    user_name:    Optional[str] = "Unknown"
    location:     Optional[str] = "Unknown"
    priority:     Optional[str] = "Unknown"
    sla_breached: Optional[int] = 0
    contact_type: Optional[str] = "Unknown"
    caller_id:    Optional[str] = "Unknown"
    use_groq:     Optional[bool] = True


@app.post("/predict")
def predict(req: TicketRequest):
    if not req.description.strip():
        raise HTTPException(status_code=400, detail="description is required")
    return predict_ticket(
        description  = req.description,
        user_name    = req.user_name,
        location     = req.location,
        priority     = req.priority,
        sla_breached = req.sla_breached,
        contact_type = req.contact_type,
        caller_id    = req.caller_id,
        use_groq     = req.use_groq,
    )


# ── Batch upload (matches ITSMApp.jsx file drag-and-drop) ─────────────────────
@app.post("/predict-batch")
async def predict_batch_upload(
    file:     UploadFile = File(...),
    use_genai: str = Form(default="true"),
):
    """
    Accepts .csv, .xlsx, .xls uploaded by the React frontend.
    Required column: description (or 'Short description').
    Optional: contact_type, location, caller_id.
    Returns a JSON list matching the shape expected by ITSMApp.jsx.
    """
    use_groq = use_genai.lower() == "true"

    content  = await file.read()
    fname    = file.filename.lower()

    try:
        if fname.endswith(".csv"):
            df = pd.read_csv(io.BytesIO(content))
        elif fname.endswith((".xlsx", ".xls")):
            df = pd.read_excel(io.BytesIO(content), engine="openpyxl")
        else:
            raise HTTPException(status_code=400, detail="Unsupported file type. Use .csv or .xlsx")
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Could not parse file: {e}")

    # Normalize column names
    df.columns = df.columns.str.strip()

    # Accept either 'description' or 'Short description'
    if "description" not in df.columns and "Short description" in df.columns:
        df = df.rename(columns={"Short description": "description"})
    if "description" not in df.columns:
        raise HTTPException(
            status_code=422,
            detail="File must contain a 'description' column (or 'Short description')."
        )

    # Rename optional cols if needed
    col_renames = {
        "Location": "location",
        "Opened by": "caller_id",
        "Priority": "priority",
    }
    df = df.rename(columns={k: v for k, v in col_renames.items() if k in df.columns})

    rows = df.to_dict(orient="records")
    if len(rows) == 0:
        raise HTTPException(status_code=422, detail="File contains no rows.")

    results = predict_batch(rows, use_groq=use_groq)
    return results