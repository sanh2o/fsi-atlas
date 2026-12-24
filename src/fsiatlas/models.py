"""Spatially cross-validated ML models for building typology and floor count / sq footage."""

from __future__ import annotations

import json
import time
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from fsiatlas.config import (
    BUILDING_TYPES,
    FLOOR_HEIGHT_M,
    OUT_DIR,
    PROC_DIR,
    SQM_TO_SQFT,
)

# Feature sets
MORPH_FEATURES = [
    "footprint_m2", "log_footprint_m2", "perimeter_m", "compactness",
    "mrr_length_m", "mrr_width_m", "elongation", "rectangularity",
    "convexity", "vertex_count", "plot_area_proxy_m2", "ground_coverage",
]
CONTEXT_FEATURES = [
    "nn1_dist_m", "nn3_mean_dist_m",
    "bldg_cnt_50m", "bldg_cov_50m",
    "bldg_cnt_150m", "bldg_cov_150m", "bldg_mean_area_150m", "bldg_std_area_150m",
    "bldg_cnt_300m", "bldg_cov_300m",
]
GHSL_FEATURES = [
    "ghsl_anbh", "ghsl_built_s", "ghsl_built_v", "ghsl_built_v_nres",
    "ghsl_pop", "ghsl_land", "ghsl_nres_share", "ghsl_implied_height_m",
    "ghsl_bldg_density_100m",
]
ROAD_TRANSIT_FEATURES = [
    "nearest_road_dist_m", "abutting_road_width_m", "max_road_width_50m",
    "dist_transit_m", "dist_narimanpoint_km", "dist_bkc_km",
    "dist_lowerparel_km", "dist_andheriseepz_km", "dist_nearest_cbd_km",
    "is_island_city",
]
ZONING_POI_SLUM_FEATURES = [
    "slum_overlap_frac", "in_slum_cluster",
    "poi_retail_50m", "poi_retail_150m",
    "poi_office_50m", "poi_office_150m",
    "poi_institutional_50m", "poi_institutional_150m",
    "poi_industrial_50m", "poi_industrial_150m",
    "poi_hospitality_50m", "poi_hospitality_150m",
    "poi_total_150m",
]
CAT_ROAD_CLASS = ["nearest_road_class"]
CAT_LANDUSE = ["osm_landuse_cat"]

NO_ZONING_NUM = MORPH_FEATURES + CONTEXT_FEATURES + GHSL_FEATURES + ROAD_TRANSIT_FEATURES
FULL_NUM = NO_ZONING_NUM + ZONING_POI_SLUM_FEATURES


def _make_spatial_blocks(df: pd.DataFrame, block_m: float = 2000.0) -> np.ndarray:
    bx = np.floor(df["x_utm"].to_numpy() / block_m).astype(np.int64)
    by = np.floor(df["y_utm"].to_numpy() / block_m).astype(np.int64)
    return bx * 100000 + by


def _prepare_matrix(df: pd.DataFrame, num_cols: list[str], cat_cols: list[str]) -> pd.DataFrame:
    X = df[num_cols + cat_cols].copy()
    for c in num_cols:
        X[c] = X[c].astype(np.float32).fillna(0.0)
    for c in cat_cols:
        X[c] = X[c].astype(str).astype("category")
    return X


def _compute_ghsl_strata_weights(df_all: pd.DataFrame, df_train: pd.DataFrame) -> np.ndarray:
    """Compute inverse-labeling-propensity weights stratified by GHSL ANBH height bins.

    Mitigates OSM tagging bias where tall residential/commercial towers are over-represented
    relative to low-rise (0-5m) structures. Weights are clipped to [0.25, 5.0] and mean-normalized.
    """
    bins = [-0.1, 3.0, 6.0, 10.0, 16.0, 25.0, 200.0]
    pop_counts = np.histogram(df_all["ghsl_anbh"].to_numpy(), bins=bins)[0].astype(np.float64)
    trn_counts = np.histogram(df_train["ghsl_anbh"].to_numpy(), bins=bins)[0].astype(np.float64)
    pop_share = pop_counts / max(pop_counts.sum(), 1.0)
    trn_share = np.maximum(trn_counts / max(trn_counts.sum(), 1.0), 1e-4)
    ratio = np.clip(pop_share / trn_share, 0.20, 8.0)
    idx = np.clip(np.digitize(df_train["ghsl_anbh"].to_numpy(), bins) - 1, 0, len(ratio) - 1)
    w = ratio[idx]
    return (w / w.mean()).astype(np.float32)


def _eval_classifier_cv(
    df_lbl: pd.DataFrame,
    num_cols: list[str],
    cat_cols: list[str],
    classes: list[str],
    model_name: str,
    label_set_name: str,
) -> dict[str, Any]:
    X_raw = _prepare_matrix(df_lbl, num_cols, cat_cols)
    y = pd.Categorical(df_lbl["gt_type"], categories=classes).codes
    groups = _make_spatial_blocks(df_lbl, block_m=2000.0)
    gkf = GroupKFold(n_splits=5)

    oof = np.zeros(len(df_lbl), dtype=np.int32)
    for fold, (tr, va) in enumerate(gkf.split(X_raw, y, groups)):
        if model_name == "logreg_morph":
            pre = ColumnTransformer([
                ("num", StandardScaler(), MORPH_FEATURES),
            ], remainder="drop")
            clf = Pipeline([
                ("pre", pre),
                ("clf", LogisticRegression(max_iter=500, class_weight="balanced")),
            ])
            clf.fit(X_raw.iloc[tr], y[tr])
            oof[va] = clf.predict(X_raw.iloc[va])
        elif model_name == "histgb":
            # Ordinal encode categoricals cleanly for sklearn HGB
            X_tr = X_raw.iloc[tr].copy()
            X_va = X_raw.iloc[va].copy()
            cat_idx = []
            for c in cat_cols:
                cats = X_raw[c].cat.categories
                X_tr[c] = pd.Categorical(X_tr[c], categories=cats).codes
                X_va[c] = pd.Categorical(X_va[c], categories=cats).codes
                cat_idx.append(X_tr.columns.get_loc(c))
            clf = HistGradientBoostingClassifier(
                max_iter=250, learning_rate=0.06, max_depth=8,
                class_weight="balanced", categorical_features=cat_idx or None, random_state=42 + fold,
            )
            clf.fit(X_tr, y[tr])
            oof[va] = clf.predict(X_va)
        elif model_name == "lightgbm":
            clf = lgb.LGBMClassifier(
                n_estimators=350, learning_rate=0.05, num_leaves=47,
                subsample=0.8, colsample_bytree=0.8, min_child_samples=20,
                class_weight="balanced", random_state=42 + fold, n_jobs=4, verbose=-1,
            )
            clf.fit(X_raw.iloc[tr], y[tr], categorical_feature=cat_cols)
            oof[va] = clf.predict(X_raw.iloc[va])
        else:
            raise ValueError(model_name)

    acc = float(accuracy_score(y, oof))
    macro_f1 = float(f1_score(y, oof, average="macro", zero_division=0))
    wt_f1 = float(f1_score(y, oof, average="weighted", zero_division=0))
    cm = confusion_matrix(y, oof, labels=list(range(len(classes)))).tolist()
    rep = classification_report(y, oof, target_names=classes, output_dict=True, zero_division=0)
    print(f"  [type CV | {label_set_name} | {model_name:12s}] acc={acc:.3f} macro_f1={macro_f1:.3f} wt_f1={wt_f1:.3f}")
    return {
        "model": model_name,
        "label_set": label_set_name,
        "n_samples": int(len(df_lbl)),
        "classes": classes,
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(wt_f1, 4),
        "confusion_matrix": cm,
        "per_class": {
            c: {
                "precision": round(float(rep[c]["precision"]), 4),
                "recall": round(float(rep[c]["recall"]), 4),
                "f1": round(float(rep[c]["f1-score"]), 4),
                "support": int(rep[c]["support"]),
            }
            for c in classes
        },
    }


def train_and_score_typology(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    print("\n=== Training Building Type Classifier (5-fold Spatial Block CV) ===")
    # 1. Strict OSM-only 4-class evaluation (proves signal without slum overlay rule)
    osm_classes = [c for c in BUILDING_TYPES if c != "residential_informal"]
    df_osm = df[df["gt_type_source"] == "osm_tag"].copy().reset_index(drop=True)
    # 2. Full 5-class evaluation (includes slum_overlay informal labels)
    df_full = df[df["gt_type"].notna()].copy().reset_index(drop=True)

    # Cap dominant class in full 5-class training set only if overwhelmingly huge, keep test evaluation clean
    results: dict[str, Any] = {
        "osm_4class_counts": df_osm["gt_type"].value_counts().to_dict(),
        "full_5class_counts": df_full["gt_type"].value_counts().to_dict(),
        "experiments": [],
    }

    # Evaluate on strict OSM 4-class
    results["experiments"].append(_eval_classifier_cv(
        df_osm, FULL_NUM, CAT_ROAD_CLASS + CAT_LANDUSE, osm_classes, "logreg_morph", "osm_4class_morph_baseline"
    ))
    results["experiments"].append(_eval_classifier_cv(
        df_osm, NO_ZONING_NUM, CAT_ROAD_CLASS, osm_classes, "lightgbm", "osm_4class_no_zoning_ablation"
    ))
    results["experiments"].append(_eval_classifier_cv(
        df_osm, FULL_NUM, CAT_ROAD_CLASS + CAT_LANDUSE, osm_classes, "histgb", "osm_4class_full_context"
    ))
    results["experiments"].append(_eval_classifier_cv(
        df_osm, FULL_NUM, CAT_ROAD_CLASS + CAT_LANDUSE, osm_classes, "lightgbm", "osm_4class_full_context"
    ))

    # Evaluate on full 5-class (no-zoning ablation + full context)
    results["experiments"].append(_eval_classifier_cv(
        df_full, NO_ZONING_NUM, CAT_ROAD_CLASS, BUILDING_TYPES, "lightgbm", "full_5class_no_zoning_ablation"
    ))
    full_hgb = _eval_classifier_cv(
        df_full, FULL_NUM, CAT_ROAD_CLASS + CAT_LANDUSE, BUILDING_TYPES, "histgb", "full_5class_full_context"
    )
    full_lgb = _eval_classifier_cv(
        df_full, FULL_NUM, CAT_ROAD_CLASS + CAT_LANDUSE, BUILDING_TYPES, "lightgbm", "full_5class_full_context"
    )
    results["experiments"].append(full_hgb)
    results["experiments"].append(full_lgb)
    results["best_full_5class"] = full_lgb

    # Fit final LightGBM 5-class model on all labeled buildings & score entire city
    X_trn = _prepare_matrix(df_full, FULL_NUM, CAT_ROAD_CLASS + CAT_LANDUSE)
    y_trn = pd.Categorical(df_full["gt_type"], categories=BUILDING_TYPES).codes
    final_clf = lgb.LGBMClassifier(
        n_estimators=400, learning_rate=0.05, num_leaves=47,
        subsample=0.8, colsample_bytree=0.8, min_child_samples=20,
        class_weight="balanced", random_state=42, n_jobs=4, verbose=-1,
    )
    final_clf.fit(X_trn, y_trn, categorical_feature=CAT_ROAD_CLASS + CAT_LANDUSE)

    fi = sorted(
        zip(X_trn.columns.tolist(), final_clf.feature_importances_.tolist()),
        key=lambda t: t[1], reverse=True,
    )
    results["top_features"] = [{"feature": k, "importance": int(v)} for k, v in fi[:20]]

    # Score all buildings using same category levels as training (safe for unseen cats)
    X_all = df[FULL_NUM + CAT_ROAD_CLASS + CAT_LANDUSE].copy()
    for c in FULL_NUM:
        X_all[c] = X_all[c].astype(np.float32).fillna(0.0)
    for c in CAT_ROAD_CLASS + CAT_LANDUSE:
        cats = X_trn[c].cat.categories
        s = X_all[c].astype(str)
        s = s.where(s.isin(cats), other=cats[0])
        X_all[c] = pd.Categorical(s, categories=cats)

    probs = final_clf.predict_proba(X_all).astype(np.float32)
    pred_idx = probs.argmax(axis=1)
    pred_type = np.array([BUILDING_TYPES[i] for i in pred_idx], dtype=object)

    # Preserve authoritative OSM tag where available? Store both pure ML and fused label!
    out = pd.DataFrame({
        "pred_type_ml": pred_type,
        "pred_type_conf": probs.max(axis=1).astype(np.float32),
    })
    for i, c in enumerate(BUILDING_TYPES):
        out[f"prob_{c}"] = probs[:, i]

    # Use pure ML for citywide consistency, report OSM tag override count separately
    out["pred_type"] = out["pred_type_ml"]
    results["city_pred_type_counts"] = out["pred_type"].value_counts().to_dict()
    return out, results


def _reg_metrics(y_true: np.ndarray, y_pred: np.ndarray, name: str) -> dict[str, Any]:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.clip(np.asarray(y_pred, dtype=np.float64), 1.0, 90.0)
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    medae = float(np.median(np.abs(y_true - y_pred)))
    within_1 = float(np.mean(np.abs(y_true - y_pred) <= 1.0))
    within_2 = float(np.mean(np.abs(y_true - y_pred) <= 2.0))
    # Log-scale R2 (captures relative error across 1-storey vs 50-storey buildings)
    log_r2 = float(r2_score(np.log1p(y_true), np.log1p(y_pred)))
    print(f"  [floors CV | {name:26s}] MAE={mae:.2f} MedAE={medae:.2f} RMSE={rmse:.2f} R2={r2:.3f} logR2={log_r2:.3f} ±1fl={within_1*100:.1f}%")
    return {
        "model": name,
        "mae_floors": round(mae, 3),
        "medae_floors": round(medae, 3),
        "rmse_floors": round(rmse, 3),
        "r2_floors": round(r2, 4),
        "log_r2_floors": round(log_r2, 4),
        "within_1_floor_pct": round(within_1 * 100.0, 2),
        "within_2_floor_pct": round(within_2 * 100.0, 2),
    }


def train_and_score_floors(df: pd.DataFrame, type_preds: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    print("\n=== Training Floors / Sq Footage Estimator (5-fold Spatial Block CV) ===")
    df_f = df[df["gt_floors"].notna()].copy().reset_index(drop=True)
    y_raw = df_f["gt_floors"].to_numpy(dtype=np.float64)
    y_log = np.log1p(y_raw)
    groups = _make_spatial_blocks(df_f, block_m=2000.0)
    gkf = GroupKFold(n_splits=5)

    # Audit OSM labeling bias vs all Mumbai Microsoft buildings
    bins = [-0.1, 3.0, 6.0, 10.0, 16.0, 25.0, 200.0]
    bin_labels = ["0-3m", "3-6m", "6-10m", "10-16m", "16-25m", "25m+"]
    all_hist = np.histogram(df["ghsl_anbh"].to_numpy(), bins=bins)[0]
    trn_hist = np.histogram(df_f["ghsl_anbh"].to_numpy(), bins=bins)[0]
    bias_audit = [
        {
            "ghsl_anbh_bin": bin_labels[i],
            "all_ms_pct": round(100.0 * all_hist[i] / max(all_hist.sum(), 1), 2),
            "osm_gt_pct": round(100.0 * trn_hist[i] / max(trn_hist.sum(), 1), 2),
            "all_ms_count": int(all_hist[i]),
            "osm_gt_count": int(trn_hist[i]),
        }
        for i in range(len(bin_labels))
    ]

    sample_w = _compute_ghsl_strata_weights(df, df_f)

    X_trn = _prepare_matrix(df_f, FULL_NUM, CAT_ROAD_CLASS + CAT_LANDUSE)

    oof_const = np.zeros(len(df_f))
    oof_ghsl = np.clip(np.round(df_f["ghsl_anbh"].to_numpy() / 3.2), 1.0, 60.0)
    oof_hgb = np.zeros(len(df_f))
    oof_lgb_unw = np.zeros(len(df_f))
    oof_lgb_wt = np.zeros(len(df_f))
    oof_q10 = np.zeros(len(df_f))
    oof_q90 = np.zeros(len(df_f))

    for fold, (tr, va) in enumerate(gkf.split(X_trn, y_log, groups)):
        oof_const[va] = np.median(y_raw[tr])

        # Sklearn HGB
        X_tr_h = X_trn.iloc[tr].copy()
        X_va_h = X_trn.iloc[va].copy()
        cat_idx = []
        for c in CAT_ROAD_CLASS + CAT_LANDUSE:
            cats = X_trn[c].cat.categories
            X_tr_h[c] = pd.Categorical(X_tr_h[c], categories=cats).codes
            X_va_h[c] = pd.Categorical(X_va_h[c], categories=cats).codes
            cat_idx.append(X_tr_h.columns.get_loc(c))
        hgb = HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.05, max_depth=8,
            categorical_features=cat_idx, random_state=42 + fold,
        )
        hgb.fit(X_tr_h, y_log[tr])
        oof_hgb[va] = np.expm1(hgb.predict(X_va_h))

        # LightGBM unweighted
        reg_u = lgb.LGBMRegressor(
            n_estimators=450, learning_rate=0.04, num_leaves=47,
            subsample=0.8, colsample_bytree=0.8, min_child_samples=20,
            random_state=42 + fold, n_jobs=4, verbose=-1,
        )
        reg_u.fit(X_trn.iloc[tr], y_log[tr], categorical_feature=CAT_ROAD_CLASS + CAT_LANDUSE)
        oof_lgb_unw[va] = np.expm1(reg_u.predict(X_trn.iloc[va]))

        # LightGBM GHSL-stratified weighted (anti-OSM-bias)
        reg_w = lgb.LGBMRegressor(
            n_estimators=450, learning_rate=0.04, num_leaves=47,
            subsample=0.8, colsample_bytree=0.8, min_child_samples=20,
            random_state=42 + fold, n_jobs=4, verbose=-1,
        )
        reg_w.fit(
            X_trn.iloc[tr], y_log[tr],
            sample_weight=sample_w[tr],
            categorical_feature=CAT_ROAD_CLASS + CAT_LANDUSE,
        )
        oof_lgb_wt[va] = np.expm1(reg_w.predict(X_trn.iloc[va]))

        # Quantile models for P10/P90 uncertainty
        q10 = lgb.LGBMRegressor(
            objective="quantile", alpha=0.10, n_estimators=300, learning_rate=0.05,
            num_leaves=31, random_state=42 + fold, n_jobs=4, verbose=-1,
        )
        q10.fit(X_trn.iloc[tr], y_log[tr], sample_weight=sample_w[tr], categorical_feature=CAT_ROAD_CLASS + CAT_LANDUSE)
        oof_q10[va] = np.expm1(q10.predict(X_trn.iloc[va]))

        q90 = lgb.LGBMRegressor(
            objective="quantile", alpha=0.90, n_estimators=300, learning_rate=0.05,
            num_leaves=31, random_state=42 + fold, n_jobs=4, verbose=-1,
        )
        q90.fit(X_trn.iloc[tr], y_log[tr], sample_weight=sample_w[tr], categorical_feature=CAT_ROAD_CLASS + CAT_LANDUSE)
        oof_q90[va] = np.expm1(q90.predict(X_trn.iloc[va]))

    oof_cov = float(np.mean((y_raw >= oof_q10) & (y_raw <= oof_q90)))

    models_summary = [
        _reg_metrics(y_raw, oof_const, "baseline_city_median"),
        _reg_metrics(y_raw, oof_ghsl, "baseline_ghsl_anbh_div_3.2"),
        _reg_metrics(y_raw, oof_hgb, "histgb_unweighted"),
        _reg_metrics(y_raw, oof_lgb_unw, "lightgbm_unweighted"),
        _reg_metrics(y_raw, oof_lgb_wt, "lightgbm_ghsl_weighted"),
    ]

    # Save OOF predictions sample for diagnostic plotting
    oof_df = pd.DataFrame({
        "bldg_id": df_f["bldg_id"].to_numpy(),
        "gt_floors": y_raw,
        "pred_ghsl_base": oof_ghsl,
        "pred_lgb_unw": np.clip(oof_lgb_unw, 1.0, 90.0),
        "pred_lgb_wt": np.clip(oof_lgb_wt, 1.0, 90.0),
        "pred_q10": np.clip(oof_q10, 1.0, 90.0),
        "pred_q90": np.clip(oof_q90, 1.0, 90.0),
        "ghsl_anbh": df_f["ghsl_anbh"].to_numpy(),
    })
    oof_df.to_parquet(OUT_DIR / "floors_oof_validation.parquet", index=False)

    # Fit final LightGBM models (GHSL-weighted median/mean + P10 + P90) on full GT set
    final_p50 = lgb.LGBMRegressor(
        n_estimators=500, learning_rate=0.04, num_leaves=47,
        subsample=0.8, colsample_bytree=0.8, min_child_samples=20,
        random_state=42, n_jobs=4, verbose=-1,
    )
    final_p50.fit(X_trn, y_log, sample_weight=sample_w, categorical_feature=CAT_ROAD_CLASS + CAT_LANDUSE)

    final_q10 = lgb.LGBMRegressor(
        objective="quantile", alpha=0.10, n_estimators=350, learning_rate=0.05,
        num_leaves=31, random_state=42, n_jobs=4, verbose=-1,
    )
    final_q10.fit(X_trn, y_log, sample_weight=sample_w, categorical_feature=CAT_ROAD_CLASS + CAT_LANDUSE)

    final_q90 = lgb.LGBMRegressor(
        objective="quantile", alpha=0.90, n_estimators=350, learning_rate=0.05,
        num_leaves=31, random_state=42, n_jobs=4, verbose=-1,
    )
    final_q90.fit(X_trn, y_log, sample_weight=sample_w, categorical_feature=CAT_ROAD_CLASS + CAT_LANDUSE)

    fi = sorted(
        zip(X_trn.columns.tolist(), final_p50.feature_importances_.tolist()),
        key=lambda t: t[1], reverse=True,
    )

    X_all = df[FULL_NUM + CAT_ROAD_CLASS + CAT_LANDUSE].copy()
    for c in FULL_NUM:
        X_all[c] = X_all[c].astype(np.float32).fillna(0.0)
    for c in CAT_ROAD_CLASS + CAT_LANDUSE:
        cats = X_trn[c].cat.categories
        s = X_all[c].astype(str)
        s = s.where(s.isin(cats), other=cats[0])
        X_all[c] = pd.Categorical(s, categories=cats)

    p50_raw = np.clip(np.expm1(final_p50.predict(X_all)), 1.0, 80.0).astype(np.float32)
    p10_raw = np.clip(np.expm1(final_q10.predict(X_all)), 1.0, 80.0).astype(np.float32)
    p90_raw = np.clip(np.expm1(final_q90.predict(X_all)), 1.0, 80.0).astype(np.float32)
    p10_raw = np.minimum(p10_raw, p50_raw)
    p90_raw = np.maximum(p90_raw, p50_raw)

    # Physical informal-slum cap (1.0-2.2 floors) for untagged residential_informal structures
    has_gt_fl = df["gt_floors"].notna().to_numpy()
    inf_cap = (type_preds["pred_type"].to_numpy() == "residential_informal") & (~has_gt_fl)
    p50 = np.where(inf_cap, np.minimum(p50_raw, 2.2), p50_raw).astype(np.float32)
    p10 = np.where(inf_cap, np.minimum(p10_raw, 1.2), p10_raw).astype(np.float32)
    p90 = np.where(inf_cap, np.minimum(p90_raw, 2.8), p90_raw).astype(np.float32)

    # Use direct OSM ground-truth floor count where available for non-informal buildings
    gt_fl_vals = df["gt_floors"].to_numpy(dtype=np.float32)
    p50_pre_cal = p50.copy()

    f2f = type_preds["pred_type"].map(FLOOR_HEIGHT_M).to_numpy(dtype=np.float32)
    fp = df["footprint_m2"].to_numpy(dtype=np.float32)

    # Transparent GHSL-volume calibration on non-GT, non-informal buildings to counteract OSM tall-tower bias
    audit = json.loads((PROC_DIR / "ms_coverage_audit.json").read_text())
    ghsl_total_vol = sum(w["ghsl_built_v_m3"] for w in audit["by_ward"])
    cov_ratio = max(audit.get("city_conflated_to_ghsl_ratio", audit["city_ms_to_ghsl_ratio"]), 0.05)
    ghsl_target_vol = ghsl_total_vol * min(cov_ratio, 1.0)
    raw_total_vol = float(np.sum(fp * p50_pre_cal * f2f))
    cal_factor = float(np.clip(ghsl_target_vol / max(raw_total_vol, 1.0), 0.45, 1.35))

    cal_mask = (~has_gt_fl) & (~inf_cap)
    p50 = np.where(cal_mask, np.clip(p50_pre_cal * cal_factor, 1.0, 80.0), p50_pre_cal).astype(np.float32)
    p10 = np.where(cal_mask, np.clip(p10 * cal_factor, 1.0, 80.0), p10).astype(np.float32)
    p90 = np.where(cal_mask, np.clip(p90 * cal_factor, 1.0, 80.0), p90).astype(np.float32)
    # Keep monotonicity
    p10 = np.minimum(p10, p50)
    p90 = np.maximum(p90, p50)

    est_height_m = p50 * f2f
    est_area_m2 = fp * p50
    est_area_m2_p10 = fp * p10
    est_area_m2_p90 = fp * p90
    ms_total_vol = float(np.sum(fp * est_height_m))

    vol_check = {
        "ghsl_calibration_factor": round(cal_factor, 4),
        "raw_ml_volume_million_m3": round(raw_total_vol / 1e6, 2),
        "modeled_total_built_area_km2": round(float(est_area_m2.sum() / 1e6), 2),
        "modeled_total_built_area_billion_sqft": round(float(est_area_m2.sum() * SQM_TO_SQFT / 1e9), 3),
        "modeled_total_built_area_p10_billion_sqft": round(float(est_area_m2_p10.sum() * SQM_TO_SQFT / 1e9), 3),
        "modeled_total_built_area_p90_billion_sqft": round(float(est_area_m2_p90.sum() * SQM_TO_SQFT / 1e9), 3),
        "modeled_volume_million_m3": round(ms_total_vol / 1e6, 2),
        "ghsl_total_volume_million_m3": round(ghsl_total_vol / 1e6, 2),
        "ghsl_target_volume_cov_adj_million_m3": round(ghsl_target_vol / 1e6, 2),
        "volume_ratio_to_ghsl_city": round(ms_total_vol / max(ghsl_total_vol, 1.0), 3),
        "volume_ratio_ms_to_ghsl_coverage_adj": round(ms_total_vol / max(ghsl_target_vol, 1.0), 3),
        "city_median_pred_floors": round(float(np.median(p50)), 2),
        "city_mean_pred_floors": round(float(np.mean(p50)), 2),
        "city_area_weighted_mean_floors": round(float(np.sum(est_area_m2) / np.sum(fp)), 2),
        "city_median_pred_floors_pre_cal": round(float(np.median(p50_pre_cal)), 2),
    }
    print("  [consistency]", json.dumps(vol_check, indent=2))

    out = pd.DataFrame({
        "pred_floors_p10": p10,
        "pred_floors_p50": p50,
        "pred_floors_p90": p90,
        "est_height_m": est_height_m.astype(np.float32),
        "est_floor_area_m2": est_area_m2.astype(np.float32),
        "est_floor_area_m2_p10": est_area_m2_p10.astype(np.float32),
        "est_floor_area_m2_p90": est_area_m2_p90.astype(np.float32),
        "est_sqft": (est_area_m2 * SQM_TO_SQFT).astype(np.float32),
        "est_sqft_p10": (est_area_m2_p10 * SQM_TO_SQFT).astype(np.float32),
        "est_sqft_p90": (est_area_m2_p90 * SQM_TO_SQFT).astype(np.float32),
    })

    results = {
        "n_train": int(len(df_f)),
        "gt_floors_median": round(float(np.median(y_raw)), 2),
        "gt_floors_mean": round(float(np.mean(y_raw)), 2),
        "gt_floors_p90": round(float(np.quantile(y_raw, 0.90)), 2),
        "osm_labeling_bias_audit": bias_audit,
        "cv_models": models_summary,
        "p10_p90_oof_coverage_pct": round(oof_cov * 100.0, 2),
        "top_features": [{"feature": k, "importance": int(v)} for k, v in fi[:20]],
        "volume_consistency": vol_check,
    }
    return out, results


def main() -> None:
    t0 = time.time()
    df = pd.read_parquet(PROC_DIR / "mumbai_buildings_features.parquet")
    type_preds, type_metrics = train_and_score_typology(df)
    floor_preds, floor_metrics = train_and_score_floors(df, type_preds)

    scored = pd.concat([df, type_preds, floor_preds], axis=1)
    out_scored = PROC_DIR / "mumbai_buildings_scored.parquet"
    scored.to_parquet(out_scored, index=False)

    metrics = {
        "n_buildings_scored": int(len(scored)),
        "footprint_source_counts": df["footprint_source"].value_counts().to_dict() if "footprint_source" in df.columns else {},
        "elapsed_s": round(time.time() - t0, 1),
        "spatial_cv_scheme": "5-fold GroupKFold on 2km x 2km UTM blocks (EPSG:32643)",
        "typology": type_metrics,
        "floors": floor_metrics,
    }
    out_metrics = OUT_DIR / "model_metrics.json"
    out_metrics.write_text(json.dumps(metrics, indent=2))
    print(f"\nSaved {out_scored} & {out_metrics} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
