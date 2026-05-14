"""
data_pipeline.py — Load raw data, compute business-hours duration, feature-engineer.

Usage (called once during training / model-build):
    from data_pipeline import build_dataframe
    df = build_dataframe()
"""

import os, re, warnings
import numpy as np
import pandas as pd
from config import (
    FILE_STEM, DATA_DIR,
    COL_NUMBER, COL_DESCRIPTION, COL_DESC_LONG, COL_CATEGORY, COL_SUBCATEGORY,
    COL_DURATION, COL_OPENED, COL_RESOLVED, COL_PRIORITY, COL_ASSIGN_GROUP,
    COL_LOCATION, COL_SLA_BREACHED, COL_OPENED_BY, COL_ASSIGNED_TO, COL_WORK_NOTES,
    PRIORITY_MAP, CAT_NORM, PHRASE_SLOW_RE, PHRASE_FAST_RE,
    BH_THRESHOLDS, BUCKET_LABELS, BUCKET_RANGES,
)

warnings.filterwarnings("ignore")


# ── Helpers ───────────────────────────────────────────────────────────────────

def find_file(stem: str, root: str) -> str:
    for ext in [".xlsx", ".xls", ".csv"]:
        p = os.path.join(root, stem + ext)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"Cannot find '{stem}' in {root}")


def clean_text(t: str) -> str:
    t = str(t).lower()
    t = re.sub(r"[^a-z0-9\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def business_hours(opened_series, resolved_series) -> np.ndarray:
    """Vectorised business-hours calculation (Mon-Fri 09:00-17:00, 8h/day)."""
    WORK_START, WORK_END = 9, 17
    results = []
    for opened, resolved in zip(opened_series, resolved_series):
        try:
            if pd.isna(opened) or pd.isna(resolved) or resolved <= opened:
                results.append(np.nan)
                continue
            total_bh, cur = 0.0, opened
            while cur < resolved:
                if cur.weekday() >= 5:
                    days_to_mon = 7 - cur.weekday()
                    cur = (cur + pd.Timedelta(days=days_to_mon)).replace(
                        hour=WORK_START, minute=0, second=0, microsecond=0)
                    continue
                if cur.hour >= WORK_END:
                    cur = (cur + pd.Timedelta(days=1)).replace(
                        hour=WORK_START, minute=0, second=0, microsecond=0)
                    continue
                if cur.hour < WORK_START:
                    cur = cur.replace(hour=WORK_START, minute=0, second=0, microsecond=0)
                    continue
                day_end    = cur.replace(hour=WORK_END, minute=0, second=0, microsecond=0)
                period_end = min(resolved, day_end)
                total_bh  += (period_end - cur).total_seconds() / 3600
                cur = period_end
            results.append(round(total_bh, 4))
        except Exception:
            results.append(np.nan)
    return np.array(results)


def assign_bh_bucket(bh: float) -> str:
    if pd.isna(bh):
        return np.nan
    if bh <= BH_THRESHOLDS[0]:
        return "Same-Day"
    if bh <= BH_THRESHOLDS[1]:
        return "Within3Days"
    return "LongTail"


# ── Main pipeline ─────────────────────────────────────────────────────────────

def build_dataframe(file_path: str = None) -> pd.DataFrame:
    """
    Load the raw incidents file, clean and feature-engineer it.
    Returns the full DataFrame ready for embedding + model training.
    """
    fpath = file_path or find_file(FILE_STEM, DATA_DIR)
    df_raw = (
        pd.read_csv(fpath)
        if fpath.endswith(".csv")
        else pd.read_excel(fpath, engine="openpyxl")
    )
    print(f"Loaded {df_raw.shape[0]:,} rows × {df_raw.shape[1]} cols from {fpath}")

    df = df_raw.copy()
    df.columns = df.columns.str.strip()

    # Drop rows with no ticket number
    if COL_NUMBER in df.columns:
        df = df[df[COL_NUMBER].notna()]
        df = df[df[COL_NUMBER].astype(str).str.strip() != ""].reset_index(drop=True)

    # ── Text features ─────────────────────────────────────────────────────────
    sd = df[COL_DESCRIPTION].fillna("").apply(clean_text) if COL_DESCRIPTION in df.columns else pd.Series([""] * len(df))
    ld = df[COL_DESC_LONG].fillna("").apply(clean_text)   if COL_DESC_LONG   in df.columns else pd.Series([""] * len(df))
    df["text_combined"] = (sd + " " + ld.str[:200]).str.strip()

    df["has_description"] = (df[COL_DESCRIPTION].fillna("").str.strip().str.len() > 10).astype(int)
    df["has_long_desc"]   = (df[COL_DESC_LONG].fillna("").str.strip().str.len() > 20).astype(int)
    df["has_work_notes"]  = (df[COL_WORK_NOTES].fillna("").str.strip().str.len() > 10).astype(int) \
                             if COL_WORK_NOTES in df.columns else 0
    df["desc_len_log"]    = np.log1p(df["text_combined"].str.len())
    df["wn_len_log"]      = np.log1p(df[COL_WORK_NOTES].fillna("").str.len()) \
                             if COL_WORK_NOTES in df.columns else 0.0

    df["phrase_slow"] = df["text_combined"].str.contains(PHRASE_SLOW_RE, regex=True, na=False).astype(int)
    df["phrase_fast"] = df["text_combined"].str.contains(PHRASE_FAST_RE, regex=True, na=False).astype(int)

    # ── Category normalisation ────────────────────────────────────────────────
    for col in [COL_CATEGORY, COL_SUBCATEGORY]:
        df[col] = df[col].fillna("Unknown").astype(str).str.strip()
    df[COL_CATEGORY] = df[COL_CATEGORY].apply(lambda x: CAT_NORM.get(x.lower(), x))
    df = df[~df[COL_CATEGORY].isin(["", "?", "nan", "Unknown"])]
    df = df[~df[COL_SUBCATEGORY].isin(["", "?", "nan"])].reset_index(drop=True)

    # ── Business-hours duration ───────────────────────────────────────────────
    opened_dt   = pd.to_datetime(df[COL_OPENED],   errors="coerce")
    resolved_dt = pd.to_datetime(df[COL_RESOLVED],  errors="coerce")
    df["opened_dt"]   = opened_dt
    df["resolved_dt"] = resolved_dt
    df["bh_duration_h"] = business_hours(opened_dt, resolved_dt)

    if COL_DURATION in df.columns:
        df["wc_duration_h"] = pd.to_numeric(df[COL_DURATION], errors="coerce") / 3600
    else:
        df["wc_duration_h"] = (resolved_dt - opened_dt).dt.total_seconds() / 3600

    df["duration_h"]      = df["bh_duration_h"].where(df["bh_duration_h"] >= (1 / 60))
    df["duration_bucket"] = df["duration_h"].apply(assign_bh_bucket)
    df["log_dur"]         = np.where(df["duration_h"].notna(), np.log1p(df["duration_h"]), np.nan)

    # ── Priority / SLA ────────────────────────────────────────────────────────
    raw_pri = df[COL_PRIORITY].fillna("3 - moderate").astype(str).str.strip().str.lower() \
              if COL_PRIORITY in df.columns else pd.Series(["3 - moderate"] * len(df))
    df["priority_num"]   = raw_pri.map(PRIORITY_MAP).fillna(2).astype(int)
    df["severity_score"] = df["priority_num"] ** 2
    df["sla_breached"]   = pd.to_numeric(
        df[COL_SLA_BREACHED] if COL_SLA_BREACHED in df.columns else 0,
        errors="coerce").fillna(0).astype(int)

    # ── Metadata ──────────────────────────────────────────────────────────────
    for col in [COL_ASSIGN_GROUP, COL_LOCATION, COL_OPENED_BY]:
        df[col] = df[col].fillna("Unknown").astype(str).str.strip() \
                  if col in df.columns else "Unknown"
    df[COL_ASSIGNED_TO] = df[COL_ASSIGNED_TO].fillna("Unknown").astype(str).str.strip() \
                           if COL_ASSIGNED_TO in df.columns else "Unknown"

    # ── Time features ─────────────────────────────────────────────────────────
    df["open_hour"] = opened_dt.dt.hour.fillna(12).astype(int)
    df["open_dow"]  = opened_dt.dt.dayofweek.fillna(2).astype(int)
    df["is_weekend"] = (df["open_dow"] >= 5).astype(int)
    df["hour_bin"]   = pd.cut(df["open_hour"], bins=[-1, 6, 12, 17, 23],
                               labels=[0, 1, 2, 3]).astype(int)

    print(f"Rows: {len(df):,} | Categories: {df[COL_CATEGORY].nunique()} "
          f"| Valid BH duration: {df['duration_h'].notna().sum():,}")
    return df