"""
model_store.py — Singleton that loads all trained artefacts once at startup.

Usage:
    from model_store import models
    clf = models.clf_cat
"""
import os, pickle
import numpy as np
import faiss
from dataclasses import dataclass, field
from typing import Any, Dict

from config import MODEL_DIR, EXPECTED_DIM, BUCKET_LABELS, BUCKET_RANGES, BH_THRESHOLDS
from embeddings import get_or_build_embeddings


def _load(name: str) -> Any:
    path = os.path.join(MODEL_DIR, name)
    with open(path, "rb") as f:
        return pickle.load(f)


@dataclass
class ModelStore:
    # Classifiers
    clf_cat:       Any = None
    subcat_models: Dict = field(default_factory=dict)
    subcat_le:     Dict = field(default_factory=dict)
    clf_grp:       Any = None
    le_grp_clf:    Any = None

    # Duration models
    reg_dur:       Any = None
    ordinal_clfs:  list = field(default_factory=list)
    dur_scaler:    Any = None
    pca_dur:       Any = None
    le_dur:        Any = None
    dur_ensemble_w: float = 0.6
    reg_meta:      Dict = field(default_factory=dict)
    dur_feats:     list = field(default_factory=list)

    # Preprocessing
    km:            Any = None
    cat_scaler:    Any = None
    le_grp:        Any = None
    le_asgn:       Any = None
    le_cat:        Any = None
    le_sub:        Any = None
    le_loc:        Any = None

    # Lookup tables
    group_stats:   Dict = field(default_factory=dict)

    # FAISS index + RAG records (built from training data)
    rag_index:     Any = None
    rag_records:   list = field(default_factory=list)

    # Derived constants
    LOG_THRESHOLDS: Any = None
    sigma:          float = 1.0

    def load(self):
        print("Loading model artefacts…")
        self.clf_cat        = _load("clf_cat.pkl")
        self.subcat_models  = _load("subcat_models.pkl")
        self.subcat_le      = _load("subcat_le.pkl")
        self.clf_grp        = _load("clf_grp.pkl")
        self.le_grp_clf     = _load("le_grp_clf.pkl")
        self.reg_dur        = _load("reg_dur.pkl")
        self.ordinal_clfs   = _load("ordinal_clfs.pkl")
        self.dur_scaler     = _load("dur_scaler.pkl")
        self.pca_dur        = _load("pca_dur.pkl")
        self.le_dur         = _load("le_dur.pkl")
        self.dur_ensemble_w = _load("dur_ensemble_w.pkl")
        self.reg_meta       = _load("reg_meta.pkl")
        self.dur_feats      = _load("dur_feats.pkl")
        self.km             = _load("km.pkl")
        self.cat_scaler     = _load("cat_scaler.pkl")
        self.le_grp         = _load("le_grp.pkl")
        self.le_asgn        = _load("le_asgn.pkl")
        self.le_cat         = _load("le_cat.pkl")
        self.le_sub         = _load("le_sub.pkl")
        self.le_loc         = _load("le_loc.pkl")
        self.group_stats    = _load("group_stats.pkl")

        meta = self.reg_meta
        self.sigma          = float(meta["sigma"])
        self.LOG_THRESHOLDS = meta["log_thresholds"]
        print("Artefacts loaded.")

    def build_rag_index(self, df, embeddings: np.ndarray):
        """Build FAISS cosine-similarity index over training embeddings."""
        from config import COL_CATEGORY, COL_SUBCATEGORY, COL_PRIORITY, COL_ASSIGN_GROUP
        import pandas as pd

        emb_norm = embeddings.astype("float32").copy()
        faiss.normalize_L2(emb_norm)
        idx = faiss.IndexFlatIP(EXPECTED_DIM)
        idx.add(emb_norm)
        self.rag_index = idx

        self.rag_records = []
        for _, row in df.iterrows():
            self.rag_records.append({
                "desc":     str(row.get("Short description", ""))[:100],
                "cat":      str(row.get(COL_CATEGORY, "")),
                "subcat":   str(row.get(COL_SUBCATEGORY, "")),
                "priority": str(row.get(COL_PRIORITY, "Unknown")),
                "group":    str(row.get(COL_ASSIGN_GROUP, "Unknown")),
                "dur_h":    round(float(row["duration_h"]), 1) if pd.notna(row.get("duration_h")) else None,
                "bucket":   str(row["duration_bucket"]) if pd.notna(row.get("duration_bucket")) else None,
                "sla":      int(row.get("sla_breached", 0)),
            })
        print(f"RAG index built: {idx.ntotal:,} vectors.")


# ── Singleton ─────────────────────────────────────────────────────────────────
models = ModelStore()