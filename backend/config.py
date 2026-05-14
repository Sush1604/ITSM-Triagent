"""
config.py — Central configuration for the ITSM triage backend.
All constants, paths and tunable hyper-parameters live here.
"""
import os

# ── Data paths ────────────────────────────────────────────────────────────────
FILE_STEM  = os.getenv("ITSM_FILE_STEM", "anonymised_incidents4_cleaned")
DATA_DIR   = os.getenv("ITSM_DATA_DIR",  "./data")       # put your Excel/CSV here
CACHE_DIR  = os.getenv("ITSM_CACHE_DIR", "./cache")      # embeddings, FAISS index
MODEL_DIR  = os.getenv("ITSM_MODEL_DIR", "./models")     # saved sklearn models

os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# ── Groq ──────────────────────────────────────────────────────────────────────
GROQ_API_KEY   = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL     = os.getenv("GROQ_MODEL",   "llama-3.1-8b-instant")
GROQ_RPM_SLEEP = 1.0      # seconds between calls (free tier = 30 RPM)

# ── Embedding ─────────────────────────────────────────────────────────────────
EMBEDDING_MODEL = "sentence-transformers/all-mpnet-base-v2"
EXPECTED_DIM    = 768
EMBED_CACHE     = os.path.join(CACHE_DIR, "embeddings_mpnet.npy")
TEXT_CACHE      = os.path.join(CACHE_DIR, "texts_mpnet.npy")

# ── Dataset column names ──────────────────────────────────────────────────────
COL_NUMBER       = "Number"
COL_DESCRIPTION  = "Short description"
COL_DESC_LONG    = "Description"
COL_CATEGORY     = "Category"
COL_SUBCATEGORY  = "Subcategory"
COL_DURATION     = "Duration"
COL_OPENED       = "Opened"
COL_RESOLVED     = "Resolved"
COL_PRIORITY     = "Priority"
COL_ASSIGN_GROUP = "Assignment group"
COL_LOCATION     = "Location"
COL_SLA_BREACHED = "Overall SLA Breached"
COL_OPENED_BY    = "Opened by"
COL_ASSIGNED_TO  = "Assigned to"
COL_WORK_NOTES   = "Work notes"

# ── Duration bucketing ────────────────────────────────────────────────────────
BUS_HOURS_PER_DAY = 8
BH_THRESHOLDS     = [8, 24]      # [1 business day, 3 business days]
BUCKET_LABELS     = ["Same-Day", "Within3Days", "LongTail"]
BUCKET_RANGES     = {
    "Same-Day":    (0,  BH_THRESHOLDS[0]),
    "Within3Days": (BH_THRESHOLDS[0], BH_THRESHOLDS[1]),
    "LongTail":    (BH_THRESHOLDS[1], 9999),
}

# ── ML hyper-parameters ───────────────────────────────────────────────────────
RANDOM_STATE = 42
N_CLUSTERS   = 30
N_PCA        = 64       # PCA components for duration model
RAG_TOP_K    = 20
RAG_CHUNK_SIZE = 5

# ── Priority mapping ──────────────────────────────────────────────────────────
PRIORITY_MAP = {
    "1 - critical": 4, "critical": 4,
    "1 - high": 3, "2 - high": 3, "high": 3,
    "2 - medium": 2, "3 - moderate": 2, "moderate": 2, "medium": 2,
    "4 - low": 1, "5 - planning": 1, "low": 1, "planning": 1,
}

CAT_NORM = {
    "inquiry": "Inquiry / Help",
    "inquiry / help": "Inquiry / Help",
    "inquiry/help": "Inquiry / Help",
}

# ── Domain phrase regexes ─────────────────────────────────────────────────────
PHRASE_SLOW_RE = r"migrat|deploy|infrastructure|database|server.down|outage|escalat|compliance"
PHRASE_FAST_RE = r"password.reset|icon|shortcut|print|access.request|vpn.connect|reset"

# ── Frontend → Backend field mapping ─────────────────────────────────────────
# The JSX sends these column names in the uploaded CSV/XLSX.
# Map them to the internal column names the pipeline expects.
FRONTEND_COL_MAP = {
    "description":  COL_DESCRIPTION,
    "contact_type": "contact_type",   # extra field, stored but not used in ML
    "location":     COL_LOCATION,
    "caller_id":    COL_OPENED_BY,
}

# ── Frontend duration-bucket → resolution-time label mapping ─────────────────
# The JSX uses Quick/Normal/Slow/Lengthy; map from the model's bucket labels.
BUCKET_TO_RESOLUTION = {
    "Same-Day":    "Quick",
    "Within3Days": "Normal",
    "LongTail":    "Lengthy",
}