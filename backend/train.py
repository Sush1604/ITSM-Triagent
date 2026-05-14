"""
train.py — Build all ML models and serialize them to disk.

Run once (or whenever the training data changes):
    python train.py

Saved artefacts (in MODEL_DIR):
    models/
      clf_cat.pkl          – Category classifier (CalibratedSVC)
      subcat_models.pkl    – Per-category Subcategory classifiers
      subcat_le.pkl        – Label encoders for each subcategory model
      clf_grp.pkl          – Assignment-Group classifier
      le_grp_clf.pkl       – Label encoder for assignment group
      reg_dur.pkl          – Log-BH regression head (HistGBR)
      ordinal_clfs.pkl     – Ordinal decomposition classifiers
      dur_scaler.pkl       – StandardScaler for structured duration features
      pca_dur.pkl          – PCA transformer for embedding features
      km.pkl               – MiniBatchKMeans cluster model
      cat_scaler.pkl       – StandardScaler for augmented category embeddings
      le_dur.pkl           – LabelEncoder for duration buckets
      le_grp.pkl / le_asgn.pkl / le_cat.pkl / le_sub.pkl / le_loc.pkl
      group_stats.pkl      – Dict of medians (group, assignee, cluster, …)
      dur_ensemble_w.pkl   – Best ordinal weight scalar
"""

import os, pickle, numpy as np
import pandas as pd
from scipy.stats import norm as sp_norm
from sklearn.calibration import CalibratedClassifierCV
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.model_selection import (
    StratifiedKFold, cross_val_score, train_test_split,
)
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import LinearSVC

from config import (
    MODEL_DIR, RANDOM_STATE, N_CLUSTERS, N_PCA,
    COL_CATEGORY, COL_SUBCATEGORY, COL_ASSIGN_GROUP, COL_ASSIGNED_TO,
    COL_LOCATION, BUCKET_LABELS, BH_THRESHOLDS,
    EMBED_CACHE, TEXT_CACHE,
)
from data_pipeline import build_dataframe
from embeddings import get_or_build_embeddings


DUR_FEATS = [
    "grp_enc", "asgn_enc", "cat_enc", "sub_enc", "loc_enc",
    "asgn_med_bh", "group_med_bh", "loc_med_bh", "catgrp_med_bh", "asgngrp_med_bh",
    "cluster_med_bh",
    "priority_num", "severity_score", "sla_breached",
    "open_hour", "open_dow", "is_weekend", "hour_bin",
    "sla_x_priority", "sla_x_dow", "priority_x_hour", "sla_x_weekend",
    "has_description", "has_long_desc", "has_work_notes",
    "desc_len_log", "wn_len_log",
    "phrase_slow", "phrase_fast",
    "ticket_cluster",
]


def _save(obj, name: str):
    path = os.path.join(MODEL_DIR, name)
    with open(path, "wb") as f:
        pickle.dump(obj, f)
    print(f"  Saved → {path}")


def engineer_features(df: pd.DataFrame, embeddings: np.ndarray):
    """Add group-stat and interaction columns in-place. Returns label encoders."""
    global_med = df["duration_h"].median()

    asgn_med_bh  = df[df["duration_h"].notna()].groupby(COL_ASSIGNED_TO)["duration_h"].median()
    group_med_bh = df[df["duration_h"].notna()].groupby(COL_ASSIGN_GROUP)["duration_h"].median()
    loc_med_bh   = df[df["duration_h"].notna()].groupby(COL_LOCATION)["duration_h"].median()
    catgrp_med   = (df[df["duration_h"].notna()]
                    .groupby([COL_CATEGORY, COL_ASSIGN_GROUP])["duration_h"].median())
    asgngrp_med  = (df[df["duration_h"].notna()]
                    .groupby([COL_ASSIGNED_TO, COL_ASSIGN_GROUP])["duration_h"].median())

    df["asgn_med_bh"]    = df[COL_ASSIGNED_TO].map(asgn_med_bh).fillna(global_med)
    df["group_med_bh"]   = df[COL_ASSIGN_GROUP].map(group_med_bh).fillna(global_med)
    df["loc_med_bh"]     = df[COL_LOCATION].map(loc_med_bh).fillna(global_med)
    df["catgrp_key"]     = list(zip(df[COL_CATEGORY], df[COL_ASSIGN_GROUP]))
    df["catgrp_med_bh"]  = df["catgrp_key"].map(catgrp_med).fillna(df["group_med_bh"])
    df.drop(columns=["catgrp_key"], inplace=True)
    df["asgngrp_key"]    = list(zip(df[COL_ASSIGNED_TO], df[COL_ASSIGN_GROUP]))
    df["asgngrp_med_bh"] = df["asgngrp_key"].map(asgngrp_med).fillna(df["asgn_med_bh"])
    df.drop(columns=["asgngrp_key"], inplace=True)

    km = MiniBatchKMeans(n_clusters=N_CLUSTERS, random_state=RANDOM_STATE, n_init=5)
    df["ticket_cluster"] = km.fit_predict(embeddings).astype(int)
    cluster_med_bh = df[df["duration_h"].notna()].groupby("ticket_cluster")["duration_h"].median()
    df["cluster_med_bh"] = df["ticket_cluster"].map(cluster_med_bh).fillna(global_med)

    df["sla_x_priority"]  = df["sla_breached"] * df["priority_num"]
    df["sla_x_dow"]       = df["sla_breached"] * df["open_dow"]
    df["priority_x_hour"] = df["priority_num"] * df["open_hour"]
    df["sla_x_weekend"]   = df["sla_breached"] * df["is_weekend"]

    le_grp  = LabelEncoder().fit(df[COL_ASSIGN_GROUP])
    le_asgn = LabelEncoder().fit(df[COL_ASSIGNED_TO])
    le_cat  = LabelEncoder().fit(df[COL_CATEGORY])
    le_sub  = LabelEncoder().fit(df[COL_SUBCATEGORY])
    le_loc  = LabelEncoder().fit(df[COL_LOCATION])

    df["grp_enc"]  = le_grp.transform(df[COL_ASSIGN_GROUP])
    df["asgn_enc"] = le_asgn.transform(df[COL_ASSIGNED_TO])
    df["cat_enc"]  = le_cat.transform(df[COL_CATEGORY])
    df["sub_enc"]  = le_sub.transform(df[COL_SUBCATEGORY])
    df["loc_enc"]  = le_loc.transform(df[COL_LOCATION])

    group_stats = {
        "global_med":    float(global_med),
        "asgn_med_bh":   asgn_med_bh.to_dict(),
        "group_med_bh":  group_med_bh.to_dict(),
        "loc_med_bh":    loc_med_bh.to_dict(),
        "catgrp_med":    {str(k): float(v) for k, v in catgrp_med.items()},
        "asgngrp_med":   {str(k): float(v) for k, v in asgngrp_med.items()},
        "cluster_med_bh": cluster_med_bh.to_dict(),
    }

    return km, le_grp, le_asgn, le_cat, le_sub, le_loc, group_stats


def train():
    print("=" * 62)
    print("  Building ITSM ML models")
    print("=" * 62)

    df = build_dataframe()
    embeddings = get_or_build_embeddings(df["text_combined"].values)

    km, le_grp, le_asgn, le_cat, le_sub, le_loc, group_stats = \
        engineer_features(df, embeddings)

    global_med = group_stats["global_med"]

    # ── Shared augmented feature matrix ──────────────────────────────────────
    cluster_extra = df[["ticket_cluster", "cluster_med_bh", "group_med_bh"]].values.astype(float)
    cat_scaler    = StandardScaler().fit(cluster_extra)
    embeddings_aug = np.hstack([embeddings, cat_scaler.transform(cluster_extra)])

    # ── Model A: Category ─────────────────────────────────────────────────────
    print("\n[A] Category classifier…")
    y_cat    = df[COL_CATEGORY].values
    cnt      = pd.Series(y_cat).value_counts()
    mask_cat = pd.Series(y_cat).isin(cnt[cnt >= 5].index).values
    Xc, yc   = embeddings_aug[mask_cat], y_cat[mask_cat]
    Xtr_c, Xte_c, ytr_c, yte_c = train_test_split(
        Xc, yc, test_size=0.2, random_state=RANDOM_STATE, stratify=yc)

    best_acc_c, best_C_c = 0, 0.1
    for C_val in [0.05, 0.1, 0.5, 1.0]:
        s = cross_val_score(
            LinearSVC(C=C_val, max_iter=3000, class_weight="balanced", random_state=RANDOM_STATE),
            Xtr_c, ytr_c,
            cv=StratifiedKFold(3, shuffle=True, random_state=RANDOM_STATE),
            scoring="accuracy", n_jobs=-1)
        if s.mean() > best_acc_c:
            best_acc_c, best_C_c = s.mean(), C_val

    clf_cat = CalibratedClassifierCV(
        LinearSVC(C=best_C_c, max_iter=3000, class_weight="balanced", random_state=RANDOM_STATE), cv=3)
    clf_cat.fit(Xtr_c, ytr_c)
    print(f"   Category accuracy: {accuracy_score(yte_c, clf_cat.predict(Xte_c)):.4f}")

    # ── Model B: Subcategory ──────────────────────────────────────────────────
    print("\n[B] Subcategory classifiers…")
    subcat_models, subcat_le = {}, {}
    df_m = df[mask_cat].reset_index(drop=True)
    for cat in sorted(df[COL_CATEGORY].unique()):
        m   = (df_m[COL_CATEGORY] == cat).values
        Xc2 = Xc[m]
        ys  = df_m.loc[m, COL_SUBCATEGORY].values
        if len(ys) < 20: continue
        sc   = pd.Series(ys).value_counts()
        keep = pd.Series(ys).isin(sc[sc >= 10].index).values
        Xc2, ys = Xc2[keep], ys[keep]
        if len(np.unique(ys)) < 2: continue
        le_s = LabelEncoder().fit(ys)
        ye   = le_s.transform(ys)
        min_c = pd.Series(ye).value_counts().min()
        Xt2, Xv2, yt2, yv2 = train_test_split(
            Xc2, ye, test_size=0.2, random_state=RANDOM_STATE,
            stratify=ye if min_c >= 2 else None)
        clf_s = CalibratedClassifierCV(
            LinearSVC(C=0.1, max_iter=5000, class_weight="balanced", random_state=RANDOM_STATE),
            cv=min(3, min_c if min_c >= 2 else 2))
        clf_s.fit(Xt2, yt2)
        subcat_models[cat] = clf_s
        subcat_le[cat]     = le_s
    print(f"   Subcategory classifiers trained: {len(subcat_models)}")

    # ── Model C: Duration ─────────────────────────────────────────────────────
    print("\n[C] Duration regression + ordinal ensemble…")
    dur_mask = df["duration_h"].notna() & df["duration_bucket"].notna()
    df_d     = df[dur_mask].reset_index(drop=True)
    emb_d    = embeddings[dur_mask.values]

    N_PCA_actual = min(N_PCA, emb_d.shape[1], len(df_d) - 1)
    pca_dur  = PCA(n_components=N_PCA_actual, random_state=RANDOM_STATE)
    emb_pca  = pca_dur.fit_transform(emb_d)
    struct_d = df_d[DUR_FEATS].values.astype(float)
    dur_scaler = StandardScaler().fit(struct_d)
    X_dur    = np.hstack([dur_scaler.transform(struct_d), emb_pca])

    le_dur   = LabelEncoder().fit(BUCKET_LABELS)
    log_bh   = np.log1p(df_d["duration_h"].values.astype(float))
    y_dur_cls= le_dur.transform(df_d["duration_bucket"].astype(str))
    n_bkts   = len(BUCKET_LABELS)
    import numpy as _np
    LOG_THRESHOLDS = _np.log1p(BH_THRESHOLDS)

    idx_all = np.arange(len(df_d))
    idx_tr, idx_te = train_test_split(
        idx_all, test_size=0.2, random_state=RANDOM_STATE, stratify=y_dur_cls)
    Xtr_d, Xte_d     = X_dur[idx_tr], X_dur[idx_te]
    ytr_cls, yte_cls  = y_dur_cls[idx_tr], y_dur_cls[idx_te]
    ytr_log, yte_log  = log_bh[idx_tr], log_bh[idx_te]

    reg_dur = HistGradientBoostingRegressor(
        max_iter=500, learning_rate=0.04, max_depth=6, min_samples_leaf=15,
        l2_regularization=0.05, random_state=RANDOM_STATE,
        early_stopping=True, validation_fraction=0.1, n_iter_no_change=25)
    reg_dur.fit(Xtr_d, ytr_log)
    sigma = np.std(reg_dur.predict(Xtr_d)) * 0.5

    def reg_proba(X):
        pred = reg_dur.predict(X).reshape(-1, 1)
        thr  = np.concatenate([[-np.inf], LOG_THRESHOLDS, [np.inf]])
        p    = np.diff(sp_norm.cdf(thr[None, :], loc=pred, scale=sigma), axis=1)
        p    = np.clip(p, 1e-9, None)
        return p / p.sum(axis=1, keepdims=True)

    ordinal_clfs = []
    for k in range(n_bkts - 1):
        clf_k = HistGradientBoostingClassifier(
            max_iter=400, learning_rate=0.04, max_depth=5, min_samples_leaf=20,
            l2_regularization=0.05, random_state=RANDOM_STATE,
            early_stopping=True, validation_fraction=0.1, n_iter_no_change=20)
        clf_k.fit(Xtr_d, (ytr_cls > k).astype(int))
        ordinal_clfs.append(clf_k)

    def ordinal_proba(X):
        thr = np.column_stack([c.predict_proba(X)[:, 1] for c in ordinal_clfs])
        p   = np.zeros((len(X), n_bkts))
        p[:, 0] = 1 - thr[:, 0]
        for k in range(1, n_bkts - 1): p[:, k] = thr[:, k - 1] - thr[:, k]
        p[:, -1] = thr[:, -1]
        p = np.clip(p, 0, None)
        return p / p.sum(axis=1, keepdims=True)

    best_w, best_va = 0.6, 0
    op_tr, rp_tr = ordinal_proba(Xtr_d), reg_proba(Xtr_d)
    for w in np.arange(0.3, 1.0, 0.05):
        va = accuracy_score(ytr_cls, (w * op_tr + (1 - w) * rp_tr).argmax(axis=1))
        if va > best_va:
            best_va, best_w = va, w
    dur_ensemble_w = float(best_w)

    yp_cls = (dur_ensemble_w * ordinal_proba(Xte_d) + (1 - dur_ensemble_w) * reg_proba(Xte_d)).argmax(axis=1)
    print(f"   Duration accuracy: {accuracy_score(yte_cls, yp_cls):.4f}  (ordinal weight={dur_ensemble_w:.2f})")

    # ── Model D: Assignment Group ─────────────────────────────────────────────
    print("\n[D] Assignment Group classifier…")
    y_grp    = df[COL_ASSIGN_GROUP].values
    cnt_grp  = pd.Series(y_grp).value_counts()
    mask_grp = pd.Series(y_grp).isin(cnt_grp[cnt_grp >= 5].index).values
    Xg, yg   = embeddings_aug[mask_grp], y_grp[mask_grp]
    Xtr_g, Xte_g, ytr_g, yte_g = train_test_split(
        Xg, yg, test_size=0.2, random_state=RANDOM_STATE, stratify=yg)
    best_acc_g, best_C_g = 0, 0.1
    for C_val in [0.05, 0.1, 0.5, 1.0]:
        s = cross_val_score(
            LinearSVC(C=C_val, max_iter=3000, class_weight="balanced", random_state=RANDOM_STATE),
            Xtr_g, ytr_g,
            cv=StratifiedKFold(3, shuffle=True, random_state=RANDOM_STATE),
            scoring="accuracy", n_jobs=-1)
        if s.mean() > best_acc_g:
            best_acc_g, best_C_g = s.mean(), C_val
    le_grp_clf = LabelEncoder().fit(yg)
    clf_grp = CalibratedClassifierCV(
        LinearSVC(C=best_C_g, max_iter=3000, class_weight="balanced", random_state=RANDOM_STATE), cv=3)
    clf_grp.fit(Xtr_g, ytr_g)
    print(f"   Assignment Group accuracy: {accuracy_score(yte_g, clf_grp.predict(Xte_g)):.4f}")

    # ── Serialize ─────────────────────────────────────────────────────────────
    print("\nSaving artefacts…")
    _save(clf_cat,       "clf_cat.pkl")
    _save(subcat_models, "subcat_models.pkl")
    _save(subcat_le,     "subcat_le.pkl")
    _save(clf_grp,       "clf_grp.pkl")
    _save(le_grp_clf,    "le_grp_clf.pkl")
    _save(reg_dur,       "reg_dur.pkl")
    _save(ordinal_clfs,  "ordinal_clfs.pkl")
    _save(dur_scaler,    "dur_scaler.pkl")
    _save(pca_dur,       "pca_dur.pkl")
    _save(km,            "km.pkl")
    _save(cat_scaler,    "cat_scaler.pkl")
    _save(le_dur,        "le_dur.pkl")
    _save(le_grp,        "le_grp.pkl")
    _save(le_asgn,       "le_asgn.pkl")
    _save(le_cat,        "le_cat.pkl")
    _save(le_sub,        "le_sub.pkl")
    _save(le_loc,        "le_loc.pkl")
    _save(group_stats,   "group_stats.pkl")
    _save(dur_ensemble_w, "dur_ensemble_w.pkl")
    _save({"sigma": sigma, "log_thresholds": LOG_THRESHOLDS}, "reg_meta.pkl")
    _save(DUR_FEATS,     "dur_feats.pkl")
    print("\nAll artefacts saved. Training complete.")


if __name__ == "__main__":
    train()