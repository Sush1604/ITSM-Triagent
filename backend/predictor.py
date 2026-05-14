import re, time, json, datetime
import numpy as np
from scipy.stats import norm as sp_norm

from config import (
    PRIORITY_MAP, PHRASE_SLOW_RE, PHRASE_FAST_RE,
    BUCKET_LABELS, BUCKET_RANGES, BH_THRESHOLDS,
    COL_ASSIGN_GROUP, COL_CATEGORY, COL_SUBCATEGORY,
    COL_ASSIGNED_TO, COL_LOCATION,
    GROQ_API_KEY, GROQ_MODEL, GROQ_RPM_SLEEP,
    RAG_TOP_K,
)
from data_pipeline import clean_text
from embeddings import encode_single
from model_store import models
import faiss


_last_groq_call = 0.0


# ── FIX 1: Correct bucket → frontend resolution time mapping ─────────────────
# Frontend TIME_COLOR / TIME_ICON keys are: Quick / Normal / Slow / Lengthy
# Our bucket labels are:  Same-Day / Within3Days / LongTail
BUCKET_TO_RESOLUTION = {
    "Same-Day":    "Quick",    # resolved within 1 business day
    "Within3Days": "Normal",   # 1–3 business days
    "LongTail":    "Lengthy",  # over 3 business days
    # Legacy 5-bucket labels (backward compat)
    "B1-Fastest":  "Quick",
    "B2-Fast":     "Quick",
    "B3-Medium":   "Normal",
    "B4-Slow":     "Slow",
    "B5-Slowest":  "Lengthy",
}


# ── FIX 2: Phrase-aware impact/urgency heuristic ─────────────────────────────
# Previously: only used priority number → all P3 tickets got Medium/Medium
# Now: also checks text signals → "server down", "all users" → High impact
CRITICAL_PHRASES = re.compile(
    r"outage|all users|production down|server.?down|critical|"
    r"no one can|complete.?failure|cannot.?access|system.?down",
    re.I
)
HIGH_PHRASES = re.compile(
    r"vpn|certificate|firewall|database|escalat|compliance|"
    r"migration|deploy|infrastructure|multiple users|several users",
    re.I
)
LOW_PHRASES = re.compile(
    r"password.?reset|icon|shortcut|how.?to|question|access.?request|"
    r"training|documentation|change.?my|update.?my",
    re.I
)


def _smart_impact_urgency(description: str, priority_num: int):
    """
    FIX 2: Derive impact + urgency from BOTH priority AND description text.
    Priority alone maps most tickets to Medium — this adds text signal.
    """
    desc_lower = description.lower()

    # Text-based severity boost
    if CRITICAL_PHRASES.search(desc_lower):
        text_severity = 4   # critical
    elif HIGH_PHRASES.search(desc_lower):
        text_severity = 3   # high
    elif LOW_PHRASES.search(desc_lower):
        text_severity = 1   # low
    else:
        text_severity = priority_num  # neutral — fall back to priority

    # Combine: take max of priority and text severity
    effective = max(priority_num, text_severity)

    if effective >= 4:
        return "1 - High", "1 - High"
    if effective == 3:
        return "1 - High", "2 - Medium"
    if effective == 2:
        return "2 - Medium", "2 - Medium"
    return "3 - Low", "3 - Low"


# ── Duration helpers (unchanged) ──────────────────────────────────────────────

def _reg_proba(X: np.ndarray) -> np.ndarray:
    pred = models.reg_dur.predict(X).reshape(-1, 1)
    thr  = np.concatenate([[-np.inf], models.LOG_THRESHOLDS, [np.inf]])
    p    = np.diff(sp_norm.cdf(thr[None, :], loc=pred, scale=models.sigma), axis=1)
    p    = np.clip(p, 1e-9, None)
    return p / p.sum(axis=1, keepdims=True)


def _ordinal_proba(X: np.ndarray) -> np.ndarray:
    n   = len(BUCKET_LABELS)
    thr = np.column_stack([c.predict_proba(X)[:, 1] for c in models.ordinal_clfs])
    p   = np.zeros((len(X), n))
    p[:, 0] = 1 - thr[:, 0]
    for k in range(1, n - 1):
        p[:, k] = thr[:, k - 1] - thr[:, k]
    p[:, -1] = thr[:, -1]
    p = np.clip(p, 0, None)
    return p / p.sum(axis=1, keepdims=True)


def _ml_dur_proba(X: np.ndarray) -> np.ndarray:
    w = models.dur_ensemble_w
    return w * _ordinal_proba(X) + (1 - w) * _reg_proba(X)


def _build_dur_features(
    emb_1row, category, subcategory, assignment_group,
    assigned_to, location, priority_num, sla_breached,
    open_hour, open_dow, text_dict,
) -> np.ndarray:
    gs         = models.group_stats
    cluster_id = int(models.km.predict(emb_1row)[0])
    asgn_med   = float(gs["asgn_med_bh"].get(assigned_to,   gs["global_med"]))
    grp_med    = float(gs["group_med_bh"].get(assignment_group, gs["global_med"]))
    loc_med    = float(gs["loc_med_bh"].get(location, gs["global_med"]))
    cg_med     = float(gs["catgrp_med"].get(str((category, assignment_group)), grp_med))
    ag_med     = float(gs["asgngrp_med"].get(str((assigned_to, assignment_group)), asgn_med))
    cl_med     = float(gs["cluster_med_bh"].get(cluster_id, gs["global_med"]))

    def _enc(le, val):
        return le.transform([val])[0] if val in le.classes_ else 0

    struct = np.array([[
        _enc(models.le_grp,  assignment_group),
        _enc(models.le_asgn, assigned_to),
        _enc(models.le_cat,  category),
        _enc(models.le_sub,  subcategory),
        _enc(models.le_loc,  location),
        asgn_med, grp_med, loc_med, cg_med, ag_med, cl_med,
        priority_num, priority_num ** 2, sla_breached,
        open_hour, open_dow, int(open_dow >= 5),
        int(np.searchsorted([6, 12, 17], open_hour)),  # hour_bin
        sla_breached * priority_num,
        sla_breached * open_dow,
        priority_num * open_hour,
        sla_breached * int(open_dow >= 5),
        text_dict.get("has_description", 1),
        text_dict.get("has_long_desc",   0),
        text_dict.get("has_work_notes",  0),
        text_dict.get("desc_len_log",    0),
        text_dict.get("wn_len_log",      0),
        text_dict.get("phrase_slow",     0),
        text_dict.get("phrase_fast",     0),
        cluster_id,
    ]], dtype=float)

    emb_pca = models.pca_dur.transform(emb_1row)
    return np.hstack([models.dur_scaler.transform(struct), emb_pca])


# ── RAG retrieval (unchanged) ─────────────────────────────────────────────────

def _retrieve_similar(query_emb: np.ndarray, top_k: int = RAG_TOP_K) -> list:
    q = query_emb.astype("float32").copy()
    faiss.normalize_L2(q)
    scores, indices = models.rag_index.search(q, top_k + 5)
    results = []
    for idx, score in zip(indices[0], scores[0]):
        r = models.rag_records[idx]
        if r["bucket"] is not None:
            results.append({**r, "similarity": round(float(score), 3)})
        if len(results) == top_k:
            break
    return results


def _duration_aware_rerank(similar, ml_log_h: float, top_k: int = 10) -> list:
    ml_bh = float(np.expm1(ml_log_h))
    scored = []
    for t in similar:
        if t["dur_h"] is None:
            continue
        ratio     = max(t["dur_h"], ml_bh) / (min(t["dur_h"], ml_bh) + 0.1)
        dur_score = 1.0 / (1.0 + float(np.log1p(ratio)))
        combined  = 0.6 * t["similarity"] + 0.4 * dur_score
        scored.append({**t, "combined_score": round(combined, 3)})
    scored.sort(key=lambda x: -x["combined_score"])
    return scored[:top_k]


# ── Groq duration adjuster (unchanged) ───────────────────────────────────────

BUCKET_RANGES_STR = "\n".join(
    f"  {lbl}: {lo:.0f} to {hi if hi < 9000 else 'inf'} business hours"
    for lbl, (lo, hi) in BUCKET_RANGES.items()
)

GROQ_SYSTEM = (
    "You are an ITSM triage assistant that REFINES ML model predictions.\n\n"
    "The ML model has already predicted a duration bucket. Your job is to decide:\n"
    "  KEEP  - the ML prediction looks correct given the evidence\n"
    "  UP    - increase by one bucket (ticket will take longer than ML thinks)\n"
    "  DOWN  - decrease by one bucket (ticket will resolve faster than ML thinks)\n\n"
    "BUCKET DEFINITIONS (business hours = Mon-Fri 09:00-17:00):\n"
    + BUCKET_RANGES_STR
    + "\n\nBase your adjustment on concrete evidence from similar tickets or description text.\n"
    "Return ONLY valid JSON. No markdown."
)

GROQ_PROMPT_TMPL = (
    "=== NEW TICKET ===\n"
    'Description: "{description}"\n'
    "User: {user_name} | Location: {location} | Priority: {priority}\n"
    "Text signals: {text_signals}\n\n"
    "=== ML MODEL PREDICTION ===\n"
    "Predicted bucket     : {ml_bucket}\n"
    "Predicted BH hours   : {ml_bh_h:.1f} business hours (log={ml_log_h:.2f})\n"
    "Bucket probabilities : {ml_proba}\n"
    "Duration signals     : {dur_signals}\n\n"
    "=== {n_similar} SIMILAR RESOLVED TICKETS (duration-aware ranking) ===\n"
    "{rag_ctx}\n\n"
    "=== YOUR TASK ===\n"
    "Should the ML prediction of '{ml_bucket}' be adjusted?\n"
    "Return this JSON:\n"
    "{{\n"
    '  "adjustment": "KEEP or UP or DOWN",\n'
    '  "final_bucket": "Same-Day or Within3Days or LongTail",\n'
    '  "confidence": 0.0,\n'
    '  "reasoning": "one sentence citing specific evidence"\n'
    "}}"
)


def _fmt_proba(classes, proba, n=3):
    return "  ".join(
        f"{c}({p*100:.0f}%)"
        for c, p in sorted(zip(classes, proba), key=lambda x: -x[1])[:n]
    )


def _groq_adjust(
    description, query_emb, ml_bucket, ml_proba, ml_log_h,
    user_name="Unknown", location="Unknown", priority="Unknown",
    text_signals="", dur_signals="", retries=2,
):
    global _last_groq_call
    if not GROQ_API_KEY:
        return None
    try:
        from groq import Groq
    except ImportError:
        return None

    client  = Groq(api_key=GROQ_API_KEY)
    elapsed = time.time() - _last_groq_call
    if elapsed < GROQ_RPM_SLEEP:
        time.sleep(GROQ_RPM_SLEEP - elapsed)

    similar_raw = _retrieve_similar(query_emb, top_k=RAG_TOP_K)
    similar     = _duration_aware_rerank(similar_raw, ml_log_h, top_k=10)
    rag_lines   = [
        f"{i:2}. [{t['cat']}/{t['subcat']}] {t['group']} "
        f"-> {t['bucket']} ({t['dur_h']:.1f} BH) "
        f"sem:{t['similarity']:.2f}  '{t['desc'][:65]}'"
        for i, t in enumerate(similar, 1)
    ]
    rag_ctx  = "\n".join(rag_lines) or "No similar resolved tickets found."
    ml_bh_h  = float(np.expm1(ml_log_h))
    prompt   = GROQ_PROMPT_TMPL.format(
        description=description[:300], user_name=user_name,
        location=location, priority=priority,
        text_signals=text_signals, dur_signals=dur_signals,
        ml_bucket=ml_bucket, ml_log_h=ml_log_h, ml_bh_h=ml_bh_h,
        ml_proba=_fmt_proba(models.le_dur.classes_, ml_proba),
        n_similar=len(similar), rag_ctx=rag_ctx,
    )

    for attempt in range(retries + 1):
        try:
            _last_groq_call = time.time()
            resp = client.chat.completions.create(
                model=GROQ_MODEL,
                messages=[
                    {"role": "system", "content": GROQ_SYSTEM},
                    {"role": "user",   "content": prompt},
                ],
                temperature=0.05, max_tokens=250,
            )
            raw = resp.choices[0].message.content.strip()
            raw = re.sub(r"^```[a-z]*\n?", "", raw)
            raw = re.sub(r"\n?```$", "", raw).strip()
            result = json.loads(raw)
            result["rag_n"]    = len(similar)
            result["rag_used"] = [t["bucket"] for t in similar[:5]]
            return result
        except Exception as e:
            if attempt < retries:
                time.sleep(2 ** (attempt + 1))
            else:
                print(f"Groq adjust failed: {e}")
                return None


# ── FIX 3: Groq enrichment with better fallback confidence values ─────────────

GROQ_ENRICH_SYSTEM = (
    "You are an ITSM triage assistant. Given a ticket description and ML predictions, "
    "return ONLY a valid JSON object (no markdown) with these exact keys:\n"
    '  "impact": "1 - High" or "2 - Medium" or "3 - Low"\n'
    '  "urgency": "1 - High" or "2 - Medium" or "3 - Low"\n'
    '  "impact_confidence": float 0-1\n'
    '  "urgency_confidence": float 0-1\n'
    '  "impact_reason": short sentence\n'
    '  "urgency_reason": short sentence\n'
    '  "time_reason": short sentence explaining the resolution time bucket\n'
    '  "instant_fix": one actionable fix step (or empty string if not applicable)\n'
    '  "genai_override": true if you changed impact/urgency from ML, else false\n'
)


def _groq_enrich(description, ml_impact, ml_urgency, category, subcategory,
                 resolution_bucket, retries=2):
    global _last_groq_call
    if not GROQ_API_KEY:
        return None
    try:
        from groq import Groq
    except ImportError:
        return None

    client  = Groq(api_key=GROQ_API_KEY)
    elapsed = time.time() - _last_groq_call
    if elapsed < GROQ_RPM_SLEEP:
        time.sleep(GROQ_RPM_SLEEP - elapsed)

    prompt = (
        f'Ticket: "{description[:300]}"\n'
        f"ML predicted category: {category}, subcategory: {subcategory}\n"
        f"ML predicted impact: {ml_impact}, urgency: {ml_urgency}\n"
        f"Resolution bucket: {resolution_bucket}\n"
        "Provide the JSON enrichment."
    )
    for attempt in range(retries + 1):
        try:
            _last_groq_call = time.time()
            resp = client.chat.completions.create(
                model=GROQ_MODEL,
                messages=[
                    {"role": "system", "content": GROQ_ENRICH_SYSTEM},
                    {"role": "user",   "content": prompt},
                ],
                temperature=0.05, max_tokens=350,
            )
            raw = resp.choices[0].message.content.strip()
            raw = re.sub(r"^```[a-z]*\n?", "", raw)
            raw = re.sub(r"\n?```$", "", raw).strip()
            return json.loads(raw)
        except Exception as e:
            if attempt < retries:
                time.sleep(2 ** (attempt + 1))
            else:
                print(f"Groq enrich failed: {e}")
                return None


# ── Main predict function ─────────────────────────────────────────────────────

def predict_ticket(
    description:  str,
    user_name:    str = "Unknown",
    location:     str = "Unknown",
    priority:     str = "Unknown",
    sla_breached: int = 0,
    open_hour:    int = None,
    open_dow:     int = None,
    use_groq:     bool = True,
    contact_type: str = "Unknown",
    caller_id:    str = "Unknown",
) -> dict:
    now = datetime.datetime.now()
    if open_hour is None: open_hour = now.hour
    if open_dow  is None: open_dow  = now.weekday()

    text = clean_text(description)
    emb  = encode_single(text)

    text_dict = {
        "has_description": int(len(description.strip()) > 10),
        "has_long_desc":   0,
        "has_work_notes":  0,
        "desc_len_log":    float(np.log1p(len(text))),
        "wn_len_log":      0.0,
        "phrase_slow":     int(bool(re.search(PHRASE_SLOW_RE, text))),
        "phrase_fast":     int(bool(re.search(PHRASE_FAST_RE, text))),
    }
    text_signals = (
        f"phrase_slow={'yes' if text_dict['phrase_slow'] else 'no'} | "
        f"phrase_fast={'yes' if text_dict['phrase_fast'] else 'no'} | "
        f"desc_len={len(description)}"
    )

    # ── ML Category ───────────────────────────────────────────────────────────
    gs         = models.group_stats
    cluster_id = int(models.km.predict(emb)[0])
    cl_med     = float(gs["cluster_med_bh"].get(cluster_id, gs["global_med"]))
    grp_med    = float(gs["global_med"])
    X_inf_aug  = models.cat_scaler.transform(
        np.array([[cluster_id, cl_med, grp_med]]))
    X_aug      = np.hstack([emb, X_inf_aug])

    ml_cat_p  = models.clf_cat.predict_proba(X_aug)[0]
    pred_cat  = models.clf_cat.classes_[np.argmax(ml_cat_p)]

    # ── ML Subcategory ────────────────────────────────────────────────────────
    pred_sub = "Unknown"
    if pred_cat in models.subcat_models:
        ml_sub_p = models.subcat_models[pred_cat].predict_proba(X_aug)[0]
        pred_sub = models.subcat_le[pred_cat].classes_[np.argmax(ml_sub_p)]

    # ── ML Assignment Group ───────────────────────────────────────────────────
    pred_grp = "Unknown"
    grp_conf = 0.0
    if models.clf_grp and hasattr(models.clf_grp, "predict_proba"):
        ml_grp_p = models.clf_grp.predict_proba(X_aug)[0]
        pred_grp = models.le_grp_clf.classes_[np.argmax(ml_grp_p)]
        grp_conf = float(ml_grp_p.max())

    # ── ML Duration ───────────────────────────────────────────────────────────
    pri_num = PRIORITY_MAP.get(str(priority).strip().lower(), 2)
    Xd      = _build_dur_features(
        emb, pred_cat, pred_sub, pred_grp, "Unknown",
        location, pri_num, sla_breached, open_hour, open_dow, text_dict)
    ml_dur_p    = _ml_dur_proba(Xd)[0]
    ml_pred_dur = models.le_dur.classes_[np.argmax(ml_dur_p)]
    ml_log_h    = float(models.reg_dur.predict(Xd)[0])
    ml_bh_h     = float(np.expm1(ml_log_h))

    dur_signals = (
        f"loc_med={gs['loc_med_bh'].get(location, gs['global_med']):.1f}BH | "
        f"cluster_med={cl_med:.1f}BH"
    )

    # ── Groq duration adjuster ────────────────────────────────────────────────
    final_bucket    = ml_pred_dur
    groq_adjustment = "ML-only"
    reasoning       = "Groq not called"
    groq_res        = None

    if use_groq and models.rag_index is not None:
        groq_res = _groq_adjust(
            description=description, query_emb=emb,
            ml_bucket=ml_pred_dur, ml_proba=ml_dur_p, ml_log_h=ml_log_h,
            user_name=user_name, location=location, priority=priority,
            text_signals=text_signals, dur_signals=dur_signals)
        if groq_res:
            adj    = groq_res.get("adjustment", "KEEP")
            ml_idx = BUCKET_LABELS.index(ml_pred_dur) if ml_pred_dur in BUCKET_LABELS else 1
            if adj == "UP":
                final_bucket = BUCKET_LABELS[min(ml_idx + 1, len(BUCKET_LABELS) - 1)]
            elif adj == "DOWN":
                final_bucket = BUCKET_LABELS[max(ml_idx - 1, 0)]
            groq_adjustment = adj
            reasoning       = groq_res.get("reasoning", "")

    # FIX 1: map bucket → frontend resolution time label
    resolution_time = BUCKET_TO_RESOLUTION.get(final_bucket, "Normal")

    # ── FIX 2: phrase-aware impact/urgency ────────────────────────────────────
    ml_impact, ml_urgency = _smart_impact_urgency(description, pri_num)
    impact, urgency       = ml_impact, ml_urgency
    impact_conf           = 0.70
    urgency_conf          = 0.70
    impact_reason = urgency_reason = time_reason = instant_fix = ""
    genai_override = False

    if use_groq:
        enrich = _groq_enrich(description, ml_impact, ml_urgency,
                               pred_cat, pred_sub, resolution_time)
        if enrich:
            impact         = enrich.get("impact",              ml_impact)
            urgency        = enrich.get("urgency",             ml_urgency)
            # FIX 3: pull confidence values that Groq now returns
            impact_conf    = float(enrich.get("impact_confidence",  impact_conf))
            urgency_conf   = float(enrich.get("urgency_confidence", urgency_conf))
            impact_reason  = enrich.get("impact_reason",  "")
            urgency_reason = enrich.get("urgency_reason", "")
            time_reason    = enrich.get("time_reason",    "")
            instant_fix    = enrich.get("instant_fix",    "")
            genai_override = bool(enrich.get("genai_override", False))

    return {
        # Input fields echoed back
        "description":   description,
        "contact_type":  contact_type,
        "location":      location,
        "caller_id":     caller_id,
        # ML predictions
        "predicted_category":    pred_cat,
        "predicted_subcategory": pred_sub,
        "ml_impact":             ml_impact,
        "ml_urgency":            ml_urgency,
        "impact_confidence":     round(impact_conf, 2),
        "urgency_confidence":    round(urgency_conf, 2),
        # Final (possibly Groq-overridden)
        "impact":  impact,
        "urgency": urgency,
        # FIX 1: resolution time now correctly maps bucket → Quick/Normal/Slow/Lengthy
        "predicted_resolution_time":   resolution_time,
        "predicted_assignment_group":  pred_grp,
        "assignment_group_confidence": round(grp_conf, 2),
        # Reasons & fix
        "impact_reason":  impact_reason,
        "urgency_reason": urgency_reason,
        "time_reason":    time_reason,
        "instant_fix":    instant_fix,
        "genai_override": genai_override,
        # Duration detail
        "duration_bucket":  final_bucket,
        "ml_duration":      ml_pred_dur,
        "predicted_bh_h":   round(ml_bh_h, 1),
        "groq_adjustment":  groq_adjustment,
        "reasoning":        reasoning,
        "ml_dur_proba":     dict(zip(models.le_dur.classes_, ml_dur_p.round(3).tolist())),
    }


from concurrent.futures import ThreadPoolExecutor, as_completed


def predict_batch(rows: list, use_groq: bool = True) -> list:
    """Process tickets in parallel threads."""
    max_workers = 5 if use_groq else 10

    def process_row(row):
        desc = str(row.get("description", ""))
        if not desc.strip():
            return None
        return predict_ticket(
            description  = desc,
            user_name    = str(row.get("caller_id",    "Unknown")),
            location     = str(row.get("location",     "Unknown")),
            priority     = str(row.get("priority",     "Unknown")),
            contact_type = str(row.get("contact_type", "Unknown")),
            caller_id    = str(row.get("caller_id",    "Unknown")),
            use_groq     = use_groq,
        )

    results = [None] * len(rows)
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_idx = {executor.submit(process_row, row): i
                         for i, row in enumerate(rows)}
        for future in as_completed(future_to_idx):
            idx = future_to_idx[future]
            try:
                results[idx] = future.result()
            except Exception as e:
                print(f"Row {idx} failed: {e}")
                results[idx] = None

    return [r for r in results if r is not None]