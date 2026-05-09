# -*- coding: utf-8 -*-
# ============================================================
# SmartWarehouse 최종 통합 코드 (코드 설명 통합본)
# - 기반: smart_warehouse_v17_optimal (가장 낮은 OOF/LB)
# - 보완: SmartWareHouse_0430의 dtype 안정화, OOF calibration, timeslot alpha
# - 참고: 실행I의 hard fold / clipping 분석을 진단 파일로 반영
#
# 개발 환경
#   OS      : Windows 11 Home
#   Python  : 3.14.0
#   lightgbm: 4.3.0
#   xgboost : 2.0.3
#   catboost: 1.2.5
#   torch   : 2.2.2
#   sklearn : 1.4.2
#   optuna  : 3.6.1
#   numpy   : 1.26.4
#   pandas  : 2.2.2
# ============================================================

import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
import catboost as cb

try:
    import optuna
    OPTUNA_AVAILABLE = True
except Exception:
    optuna = None
    OPTUNA_AVAILABLE = False

from sklearn.model_selection import StratifiedGroupKFold, GroupKFold
from sklearn.metrics import mean_absolute_error
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn

warnings.filterwarnings("ignore")
if OPTUNA_AVAILABLE:
    optuna.logging.set_verbosity(optuna.logging.WARNING)


# ════════════════════════════════════════════════════════════════
# Configuration
# ════════════════════════════════════════════════════════════════
SEED = 42
N_FOLDS = 5
USE_LOG_TARGET = True

USE_OPTUNA_HPO = True
OPTUNA_TRIALS = 20
OPTUNA_SAMPLE_FRAC = 0.4

USE_STAGE2 = True
BLEND_ALPHA_STEP = 0.01
CLIP_Q = 0.995

ENABLE_TIMESLOT_ALPHA_SEARCH = True
TIMESLOT_ALPHA_STEP = 0.02
TIMESLOT_ALPHA_SMOOTH_TO_GLOBAL = 0.20
ENABLE_GLOBAL_CALIBRATION_SEARCH = True

P_GRID = [1.0, 1.5, 2.0, 3.0, 4.0]
LGB_SEEDS = [SEED, SEED + 100]

USE_AUTOENCODER = True
USE_TARGET_ENCODING = True
USE_SAMPLE_WEIGHT = True
USE_DOMAIN_CLIP = True
USE_MISSING_MASK = True

SW_HIGH_Q = 0.90
SW_HIGH_MULT = 1.25
SW_TS_EDGE_MULT = 1.10

AE_LATENT_DIM = 32
AE_HIDDEN_DIM = 256
AE_EPOCHS_MAX = 30
AE_ES_PATIENCE = 5
AE_BATCH_SIZE = 4096
AE_LR = 1e-3
AE_WEIGHT_DECAY = 3e-5
AE_DROPOUT = 0.0
AE_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TE_SMOOTHING = 20

RATIO_KEYWORDS = ["ratio", "utilization", "efficiency", "pct", "percent", "share"]
NONNEG_KEYWORDS = [
    "count", "cnt", "num", "minutes", "min", "hour", "distance",
    "delay", "inflow", "order", "robot", "battery", "density",
    "area", "weight", "pressure", "risk", "wait", "trip",
]

TARGET = "avg_delay_minutes_next_30m"
ID_COLS = ["ID", "layout_id", "scenario_id"]

PRED_LAG_COLS = [
    "pred_lag1", "pred_lag2", "pred_lag3",
    "pred_diff1", "pred_diff2",
    "pred_roll3_mean", "pred_roll5_mean",
    "pred_ewm3", "pred_lag1_log",
]


# ════════════════════════════════════════════════════════════════
# Helpers
# ════════════════════════════════════════════════════════════════
def elapsed(start):
    s = int(time.time() - start)
    return f"{s // 60}m {s % 60:02d}s"


def section(title):
    print(f"\n{'=' * 60}\n  {title}\n{'=' * 60}")


def to_train_target(y):
    # 지연 시간의 분포가 치우쳐 있어 log1p 변환 적용 → 학습 안정성 향상
    return np.log1p(y) if USE_LOG_TARGET else y


def from_train_pred(p):
    # 예측 후 expm1으로 원래 단위(분)로 복원
    return np.expm1(p) if USE_LOG_TARGET else p


def mae(y_true, y_pred):
    return mean_absolute_error(y_true, y_pred)


def _resolve_data_dir() -> Path:
    """
    데이터 경로 탐색 (상대 경로만 사용 — 대회 제출 규칙 준수)
    우선순위:
    1. ./data/train.csv
    2. ./train.csv
    """
    candidates = [Path("./data"), Path(".")]
    for data_dir in candidates:
        if (
            (data_dir / "train.csv").is_file()
            and (data_dir / "test.csv").is_file()
            and (data_dir / "layout_info.csv").is_file()
        ):
            return data_dir
    raise FileNotFoundError(
        "train.csv, test.csv, layout_info.csv를 ./data 폴더 또는 현재 폴더에 넣어주세요."
    )


def _powerset_models():
    return [
        ["lgb"], ["xgb"], ["cat"],
        ["lgb", "xgb"], ["lgb", "cat"], ["xgb", "cat"],
        ["lgb", "xgb", "cat"],
    ]


def ensemble_pred(oof_by, maes_by, models, p):
    # power-weighted ensemble: 성능 좋은 모델에 더 높은 가중치 부여
    w = {m: 1.0 / (maes_by[m] ** p) for m in models}
    ws = sum(w.values())
    return sum(w[m] * oof_by[m] for m in models) / ws


def apply_scale_bias_clip(pred, scale=1.0, bias=0.0, clip_q=None):
    pred = np.asarray(pred, dtype=np.float64) * scale + bias
    pred = np.clip(pred, 0.0, None)
    upper = None
    if clip_q is not None:
        upper = float(np.percentile(pred, clip_q))
        pred = np.clip(pred, 0.0, upper)
    return pred, upper


def search_global_calibration(oof_pred, y_true):
    """
    [ 앙상블 & 후처리 — Global Calibration ]
    OOF MAE 기준으로만 scale/bias/clip을 선택한다.
    Public LB 직접 튜닝 금지 → OOF MAE가 개선될 때만 적용
    """
    scales = np.arange(0.94, 1.061, 0.005)
    biases = np.arange(-1.0, 1.01, 0.25)
    clip_qs = [97.5, 98.0, 98.5, 99.0, 99.5, None]

    best_score = float("inf")
    best_params = {"scale": 1.0, "bias": 0.0, "clip_q": None, "clip_upper": None}
    rows = []

    for scale in scales:
        for bias in biases:
            for clip_q in clip_qs:
                pred, upper = apply_scale_bias_clip(oof_pred, scale, bias, clip_q)
                score = mae(y_true, pred)
                rows.append({
                    "scale": float(scale), "bias": float(bias),
                    "clip_q": clip_q, "clip_upper": upper, "mae": float(score),
                })
                if score < best_score:
                    best_score = float(score)
                    best_params = {
                        "scale": float(scale), "bias": float(bias),
                        "clip_q": clip_q, "clip_upper": upper,
                    }

    calib_df = pd.DataFrame(rows).sort_values("mae")
    return best_params, best_score, calib_df


def encode_remaining_objects(train_df, test_df, exclude=("ID",)):
    """
    [ 결측값 및 전처리 ]
    train/test를 합쳐서 factorize 후 분리 → 인코딩 일관성 확보
    layout_type 등 남은 문자열 컬럼을 숫자 인코딩
    """
    common = train_df.columns.intersection(test_df.columns)
    for c in common:
        if c in exclude:
            continue
        if (not pd.api.types.is_numeric_dtype(train_df[c])) or (not pd.api.types.is_numeric_dtype(test_df[c])):
            combined = pd.concat([train_df[c], test_df[c]], axis=0).astype(str).fillna("missing")
            codes, _ = pd.factorize(combined)
            train_df[c] = codes[:len(train_df)].astype(np.int32)
            test_df[c] = codes[len(train_df):].astype(np.int32)
    return train_df, test_df


def assert_numeric_features(df, feature_cols, name):
    bad = [c for c in feature_cols if not pd.api.types.is_numeric_dtype(df[c])]
    if bad:
        raise ValueError(f"{name}에 숫자가 아닌 feature가 있습니다: {bad[:20]}")


def build_sample_weight(df):
    """
    [ 샘플 가중치 ]
    · 지연이 큰 샘플(상위 10%)에 가중치 ×1.25 부여
    · 타임슬롯 edge(0~2, 22~24)에 가중치 ×1.10 부여
    · 극단적인 지연 시나리오와 교대 초반·후반 시간대 학습을 강화하기 위한 목적
    """
    w = np.ones(len(df), dtype=np.float64)
    if not USE_SAMPLE_WEIGHT or TARGET not in df.columns:
        return w
    y = df[TARGET].to_numpy(dtype=np.float64)
    q_thr = float(np.quantile(y, SW_HIGH_Q))
    w[y >= q_thr] *= SW_HIGH_MULT
    if "timeslot" in df.columns:
        ts = df["timeslot"].to_numpy(dtype=np.int64)
        w[(ts <= 2) | (ts >= 22)] *= SW_TS_EDGE_MULT
    return w


# ════════════════════════════════════════════════════════════════
# AutoEncoder 잠재 피처 추출
#   · 수치형 피처 전체를 AutoEncoder 입력으로 사용
#   · 구조: Input(~300) → Hidden(256) → Latent(32) → Hidden(256) → Reconstruction Output
#   · MSE 재구성 손실로 피처 간 비선형 관계를 압축 학습
#   · fold별로 AutoEncoder를 별도 학습하여 validation embedding 생성 (Data Leak 방지)
#   · 생성된 ae_z0 ~ ae_z31 32개 잠재 피처를 Stage 1 학습 피처에 추가
#   · Early Stopping (patience=5) + StandardScaler 정규화 적용
#   · test에는 전체 fold AutoEncoder의 평균 embedding을 적용
# ════════════════════════════════════════════════════════════════
class TabularAutoEncoder(nn.Module):
    def __init__(self, n_in, hidden, latent, dropout=0.0):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(n_in, hidden), nn.ReLU(inplace=True),
            nn.Dropout(p=dropout), nn.Linear(hidden, latent),
        )
        self.dec = nn.Sequential(
            nn.Linear(latent, hidden), nn.ReLU(inplace=True),
            nn.Dropout(p=dropout), nn.Linear(hidden, n_in),
        )

    def forward(self, x):
        z = self.enc(x)
        return self.dec(z), z


def ae_prepare_matrix(df, cols, medians):
    X = df[cols].to_numpy(dtype=np.float64)
    for j, col in enumerate(cols):
        m = float(medians[col])
        v = X[:, j]
        v[~np.isfinite(v)] = m
        v[np.isnan(v)] = m
    return X


def ae_train_fold(X_tr, X_va, device, seed):
    torch.manual_seed(seed)
    n_in = X_tr.shape[1]
    model = TabularAutoEncoder(n_in, AE_HIDDEN_DIM, AE_LATENT_DIM, AE_DROPOUT).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=AE_LR, weight_decay=AE_WEIGHT_DECAY)
    scaler = StandardScaler()
    tr_t = torch.from_numpy(scaler.fit_transform(X_tr)).float().to(device)
    va_t = torch.from_numpy(scaler.transform(X_va)).float().to(device)

    best_val, best_state, no_improve = float("inf"), None, 0
    for _ in range(AE_EPOCHS_MAX):
        model.train()
        perm = torch.randperm(tr_t.shape[0], device=device)
        for i in range(0, len(perm), AE_BATCH_SIZE):
            xb = tr_t[perm[i: i + AE_BATCH_SIZE]]
            opt.zero_grad(set_to_none=True)
            xh, _ = model(xb)
            nn.functional.mse_loss(xh, xb).backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            val_loss = float(nn.functional.mse_loss(model(va_t)[0], va_t).item())
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= AE_ES_PATIENCE:
                break

    if best_state:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    with torch.no_grad():
        z_va = model(va_t)[1].cpu().numpy()
    return scaler, {k: v.cpu().clone() for k, v in model.state_dict().items()}, z_va


def ae_encode(X_scaled, state_dict, device):
    n_in = X_scaled.shape[1]
    model = TabularAutoEncoder(n_in, AE_HIDDEN_DIM, AE_LATENT_DIM, AE_DROPOUT).to(device)
    model.load_state_dict({k: v.to(device) for k, v in state_dict.items()})
    model.eval()
    xt = torch.from_numpy(X_scaled).float().to(device)
    out = []
    with torch.no_grad():
        for i in range(0, len(xt), AE_BATCH_SIZE):
            out.append(model(xt[i: i + AE_BATCH_SIZE])[1].cpu().numpy())
    return np.vstack(out)


# ════════════════════════════════════════════════════════════════
# 피처 엔지니어링
#   · robot_efficiency, risk_index, bottle_neck, order_pressure 등 도메인 기반 파생 피처 생성
#   · scenario_id 기준 시계열 피처:
#     lag 1·2·3, 1차·2차 차분, rolling window 3·5·10 (mean/std), EWM(alpha=0.3)
#   · 시나리오 전체의 mean/max/min/std를 집계하여 각 행에 병합
#   · 현재값 / 시나리오 평균(rel_to_scen), 시나리오 내 분위수 rank 피처 추가
#   · 시나리오 진행 비율(row_frac_in_scen), timeslot 순환 인코딩(ts_sin, ts_cos) 추가
#   · congestion × pack_utilization 등 주요 피처 간 곱 상호작용 피처 생성
# ════════════════════════════════════════════════════════════════
SCENARIO_AGG_COLS = [
    "congestion_score", "order_inflow_15m", "battery_mean", "pack_utilization",
    "avg_trip_distance", "low_battery_ratio", "max_zone_density", "sku_concentration",
    "robot_idle", "outbound_truck_wait_min", "order_per_station", "robot_efficiency",
    "order_pressure", "risk_index", "battery_risk", "battery_cv",
    "zone_dispersion", "avg_items_per_order", "cold_chain_ratio",
    "manual_override_ratio", "robot_total", "battery_std",
    "bottle_neck", "trip_congestion", "pack_order_ratio", "robot_per_station",
]

TS_COLS = [
    "order_inflow_15m", "robot_active", "robot_total",
    "pack_utilization", "congestion_score", "avg_trip_distance",
    "low_battery_ratio", "outbound_truck_wait_min",
    "order_per_station", "robot_efficiency",
]

EWM_CORE_COLS = ["order_inflow_15m", "congestion_score", "pack_utilization"]
ROLL_WINDOWS = (3, 5, 10)


def add_missing_indicators(df):
    # 결측값이 있는 컬럼에 _isna 결측 여부 피처 추가
    miss = [c for c in df.columns if c not in ID_COLS + [TARGET] and df[c].isnull().any()]
    for c in miss:
        df[f"{c}_isna"] = df[c].isnull().astype(np.int8)
    return df


def handle_missing(df):
    # 같은 scenario_id 안에서 forward fill → backward fill → 컬럼 중앙값으로 대체
    cols = [c for c in df.columns if df[c].isnull().any() and c not in ID_COLS + [TARGET]]
    if cols:
        df[cols] = df.groupby("scenario_id")[cols].ffill()
        df[cols] = df.groupby("scenario_id")[cols].bfill()
        df[cols] = df[cols].fillna(df[cols].median())
    return df


def clip_domain(df):
    # ratio/efficiency 계열: 0~1 clip / 음수 불가 컬럼: 하한 0 clip
    for c in df.columns:
        if c in ID_COLS + [TARGET] or not pd.api.types.is_numeric_dtype(df[c]):
            continue
        lc = c.lower()
        if any(k in lc for k in RATIO_KEYWORDS):
            df[c] = df[c].clip(0.0, 1.0)
        elif any(k in lc for k in NONNEG_KEYWORDS):
            df[c] = df[c].clip(lower=0.0)
    return df


def add_basic_features(df):
    df["timeslot"] = df.groupby("scenario_id").cumcount()
    df["robot_efficiency"] = df["robot_active"] / (df["robot_total"] + 1e-6)
    df["robot_density"] = df["robot_total"] / (df["floor_area_sqm"] + 1e-6)
    df["order_per_station"] = df["order_inflow_15m"] / (df["pack_station_count"] + 1e-6)
    df["robot_per_station"] = df["robot_active"] / (df["pack_station_count"] + 1e-6)
    df["cumulative_orders"] = df.groupby("scenario_id")["order_inflow_15m"].cumsum()
    df["order_pressure"] = df["cumulative_orders"] / (df["pack_station_count"] + 1e-6)

    if "congestion_score" in df.columns:
        df["risk_index"] = df["congestion_score"] * (1 - df["robot_efficiency"])
        df["bottle_neck"] = df["order_per_station"] * df["congestion_score"]
    if "low_battery_ratio" in df.columns:
        df["battery_risk"] = df["low_battery_ratio"] * df["robot_total"]
    if "battery_mean" in df.columns and "battery_std" in df.columns:
        df["battery_cv"] = df["battery_std"] / (df["battery_mean"] + 1e-6)
    if "avg_trip_distance" in df.columns:
        df["trip_per_robot"] = df["avg_trip_distance"] / (df["robot_active"] + 1e-6)
        df["trip_congestion"] = df["avg_trip_distance"] * df.get("congestion_score", 0)
    if "pack_utilization" in df.columns:
        df["pack_order_ratio"] = df["pack_utilization"] / (df["order_per_station"] + 1e-6)
    return df


def add_timeseries_features(df):
    scen = df["scenario_id"]
    for col in TS_COLS:
        if col not in df.columns:
            continue
        g = df.groupby("scenario_id")[col]
        for lag_n in (1, 2, 3):
            df[f"{col}_lag{lag_n}"] = g.shift(lag_n)
        s1, s2, s3 = g.shift(1), g.shift(2), g.shift(3)
        df[f"{col}_diff1"] = s1 - s2
        df[f"{col}_diff2"] = s2 - s3

        for w in ROLL_WINDOWS:
            roll = s1.groupby(scen).rolling(window=w, min_periods=1)
            df[f"{col}_roll{w}_mean"] = roll.mean().reset_index(level=0, drop=True)
            df[f"{col}_roll{w}_std"] = roll.std().reset_index(level=0, drop=True).fillna(0.0)

        if col in EWM_CORE_COLS:
            df[f"{col}_ewm_mean"] = (
                s1.groupby(scen).ewm(alpha=0.3, adjust=False)
                .mean().reset_index(level=0, drop=True)
            )

    lag_cols = [c for c in df.columns if ("_lag" in c or "_diff" in c) and c not in ID_COLS]
    if lag_cols:
        df[lag_cols] = df.groupby("scenario_id")[lag_cols].ffill()
        for c in lag_cols:
            base = c.split("_lag")[0].split("_diff")[0]
            if base in df.columns:
                df[c] = df[c].fillna(df.groupby("scenario_id")[base].transform("mean"))
        df[lag_cols] = df[lag_cols].fillna(df[lag_cols].median())
    return df


def add_interaction_features(df):
    pairs = [
        ("congestion_score", "pack_utilization", "cong_x_pack"),
        ("congestion_score", "avg_trip_distance", "cong_x_trip"),
        ("order_per_station", "congestion_score", "ops_x_cong"),
        ("order_per_station", "pack_utilization", "ops_x_pack"),
    ]
    for a, b, name in pairs:
        if a in df.columns and b in df.columns:
            df[name] = df[a] * df[b]
    if "low_battery_ratio" in df.columns and "robot_efficiency" in df.columns:
        df["lowbat_x_eff"] = df["low_battery_ratio"] * (1 - df["robot_efficiency"])

    if "timeslot" in df.columns:
        for col in ["congestion_score", "pack_utilization", "order_per_station", "low_battery_ratio"]:
            if col in df.columns:
                df[f"ts_x_{col}"] = df["timeslot"] * df[col]

    # 시나리오 전체 집계 → 각 행에 병합
    present = [c for c in SCENARIO_AGG_COLS if c in df.columns]
    if present:
        stats = df.groupby("scenario_id")[present].agg(["mean", "max", "min", "std"])
        stats.columns = [f"{c}_scen_{s}" for c, s in stats.columns]
        stats = stats.reset_index()
        df = df.merge(stats, on="scenario_id", how="left")

    scen_pairs = [
        ("congestion_score_scen_mean", "pack_utilization_scen_mean", "cong_pack_interaction"),
        ("avg_trip_distance_scen_mean", "congestion_score_scen_mean", "trip_cong_interaction"),
        ("pack_utilization_scen_mean", "avg_trip_distance_scen_mean", "pack_trip_interaction"),
        ("low_battery_ratio_scen_mean", "congestion_score_scen_mean", "battery_cong_interaction"),
        ("max_zone_density_scen_mean", "congestion_score_scen_mean", "density_cong_interaction"),
    ]
    for a, b, name in scen_pairs:
        if a in df.columns and b in df.columns:
            df[name] = df[a] * df[b]
    if "low_battery_ratio_scen_mean" in df.columns and "robot_efficiency_scen_mean" in df.columns:
        df["battery_efficiency_risk"] = (
            df["low_battery_ratio_scen_mean"] * (1 - df["robot_efficiency_scen_mean"])
        )

    for col in ["congestion_score", "order_per_station", "pack_utilization", "avg_trip_distance"]:
        sm = f"{col}_scen_mean"
        if col in df.columns and sm in df.columns:
            df[f"{col}_rel_to_scen"] = df[col] / (df[sm] + 1e-6)
    for col in ["congestion_score", "order_per_station", "pack_utilization"]:
        if col in df.columns:
            df[f"{col}_scen_rank"] = df.groupby("scenario_id")[col].rank(pct=True)
    return df


def add_extra_features(df):
    gsz = df.groupby("scenario_id")["scenario_id"].transform("size")
    gpos = df.groupby("scenario_id").cumcount()
    df["row_frac_in_scen"] = (gpos + 1) / (gsz + 1e-6)  # 시나리오 진행 비율
    if "order_inflow_15m" in df.columns:
        df["sqrt_order_inflow"] = np.sqrt(np.maximum(df["order_inflow_15m"].astype(np.float64), 0.0))
    if "robot_total" in df.columns:
        df["sqrt_robot_total"] = np.sqrt(np.maximum(df["robot_total"].astype(np.float64), 0.0))
    if "timeslot" in df.columns:
        ang = 2 * np.pi * df["timeslot"].astype(np.float64) / 24.0
        df["ts_sin"] = np.sin(ang)  # timeslot 순환 인코딩
        df["ts_cos"] = np.cos(ang)
    return df


def preprocess_all(df, layout_df):
    df = df.merge(layout_df, on="layout_id", how="left")
    df = df.sort_values(["scenario_id", "ID"]).reset_index(drop=True)
    if USE_MISSING_MASK:
        df = add_missing_indicators(df)
    df = handle_missing(df)
    df = add_basic_features(df)
    df = add_timeseries_features(df)
    df = add_interaction_features(df)
    df = add_extra_features(df)
    if USE_DOMAIN_CLIP:
        df = clip_domain(df)
    if "layout_type" in df.columns and not pd.api.types.is_numeric_dtype(df["layout_type"]):
        df["layout_type"] = pd.factorize(df["layout_type"].astype(str).fillna("missing"))[0].astype(np.int32)
    for _c in df.columns:
        if _c not in ID_COLS + [TARGET] and not pd.api.types.is_numeric_dtype(df[_c]):
            df[_c] = pd.factorize(df[_c].astype(str).fillna("missing"))[0].astype(np.int32)
    return df


# ════════════════════════════════════════════════════════════════
# Stage 2용 Pred-lag 피처
#   · Stage 1의 OOF 예측값을 다시 시계열 피처로 변환하여 추가
#   · 추가 피처 9개: pred_lag1/2/3, pred_diff1/2, pred_roll3_mean,
#     pred_roll5_mean, pred_ewm3, pred_lag1_log
#   · 이전 시점의 예측 지연 흐름을 Stage 2 모델이 다시 학습
# ════════════════════════════════════════════════════════════════
def add_pred_lag_features(df, pred_vec, gm):
    df = df.sort_values(["scenario_id", "ID"]).reset_index(drop=True)
    p = np.asarray(pred_vec, dtype=np.float64)
    df["_pred"] = p
    g = df.groupby("scenario_id")["_pred"]
    s1, s2, s3 = g.shift(1), g.shift(2), g.shift(3)
    df["pred_lag1"] = s1
    df["pred_lag2"] = s2
    df["pred_lag3"] = s3
    df["pred_diff1"] = (s1 - s2).fillna(0.0)
    df["pred_diff2"] = (s2 - s3).fillna(0.0)
    df["pred_roll3_mean"] = g.transform(lambda x: x.shift(1).rolling(3, min_periods=1).mean())
    df["pred_roll5_mean"] = g.transform(lambda x: x.shift(1).rolling(5, min_periods=1).mean())
    df["pred_ewm3"] = g.transform(lambda x: x.shift(1).ewm(alpha=0.3, adjust=False).mean())
    df["pred_lag1_log"] = np.log1p(np.maximum(df["pred_lag1"].fillna(gm).astype(np.float64), 0.0))
    for c in ["pred_lag1", "pred_lag2", "pred_lag3", "pred_roll3_mean", "pred_roll5_mean", "pred_ewm3"]:
        df[c] = df[c].fillna(gm)
    df.drop(columns=["_pred"], inplace=True)
    return df


# ════════════════════════════════════════════════════════════════
# Target Encoding
#   · layout_id, timeslot, layout_type 및 교차 조합에 대해 타겟 인코딩 적용
#   · GroupKFold OOF 방식으로 검증 폴드의 타겟 정보가 인코딩에 포함되지 않도록 처리
#   · Smoothing=20을 적용하여 희소 카테고리의 과적합 방지
#   · test에는 전체 학습 데이터 기준으로 계산한 인코딩 값을 적용
# ════════════════════════════════════════════════════════════════
def apply_target_encoding(train_df, test_df, kf, groups, global_mean):
    te_cols = [c for c in ["layout_id", "timeslot", "layout_type"] if c in train_df.columns]
    te_pairs = [(a, b) for i, a in enumerate(te_cols) for b in te_cols[i + 1:]]

    def _te(col_name, tr_key, te_key):
        te_col = f"{col_name}_te"
        train_df[te_col] = np.nan
        for tr_idx, va_idx in kf.split(train_df, train_df[TARGET], groups=groups):
            tr = train_df.iloc[tr_idx]
            st = tr.groupby(tr_key.iloc[tr_idx])[TARGET].agg(["mean", "count"])
            smooth = (st["count"] * st["mean"] + TE_SMOOTHING * global_mean) / (st["count"] + TE_SMOOTHING)
            train_df.loc[train_df.index[va_idx], te_col] = tr_key.iloc[va_idx].map(smooth).fillna(global_mean)
        st_full = train_df.groupby(tr_key)[TARGET].agg(["mean", "count"])
        smooth_full = (st_full["count"] * st_full["mean"] + TE_SMOOTHING * global_mean) / (st_full["count"] + TE_SMOOTHING)
        test_df[te_col] = te_key.map(smooth_full).fillna(global_mean)

    for col in te_cols:
        _te(col, train_df[col], test_df[col])
    for a, b in te_pairs:
        name = f"{a}_X_{b}"
        _te(name, train_df[a].astype(str) + "_" + train_df[b].astype(str),
            test_df[a].astype(str) + "_" + test_df[b].astype(str))


# ════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════
def main():
    T0 = time.time()

    # ────────────────────────────────────────────────────────────
    # [1] 데이터 로드
    #   · train.csv, test.csv, layout_info.csv를 불러옴
    #   · layout_id 기준으로 layout_info를 train/test에 병합
    #   · scenario_id, ID 기준으로 정렬하여 시나리오별 시간 순서를 유지
    # ────────────────────────────────────────────────────────────
    section("데이터 로드")
    data_dir = _resolve_data_dir()
    print(f"  data: {data_dir}")
    t0 = time.time()
    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv")
    layout = pd.read_csv(data_dir / "layout_info.csv")
    print(f"  train {len(train):,} / test {len(test):,}  ({elapsed(t0)})")

    # ────────────────────────────────────────────────────────────
    # [2] 결측값 및 전처리 / 피처 엔지니어링
    #   · 결측값이 있는 컬럼에 _isna 결측 여부 피처를 추가
    #   · 같은 scenario_id 안에서 forward fill, backward fill 적용
    #   · 남은 결측값은 컬럼 중앙값으로 대체
    #   · ratio/efficiency 계열 컬럼은 0~1로 clip, 음수 불가 컬럼은 하한 0으로 clip
    #   · layout_type 등 문자열 컬럼을 숫자형으로 변환하여 모델 입력 오류를 방지
    #   · train/test를 합쳐서 factorize 후 분리하여 인코딩 일관성 확보
    # ────────────────────────────────────────────────────────────
    section("전처리")
    t0 = time.time()
    train = preprocess_all(train, layout)
    test = preprocess_all(test, layout)
    train, test = encode_remaining_objects(train, test, exclude=("ID",))
    print(f"  완료 ({elapsed(t0)})")

    # ────────────────────────────────────────────────────────────
    # [3] Target Encoding
    # ────────────────────────────────────────────────────────────
    if USE_TARGET_ENCODING:
        section("Target Encoding")
        t0 = time.time()
        global_mean = float(train[TARGET].mean())
        kf_te = GroupKFold(n_splits=N_FOLDS)
        apply_target_encoding(train, test, kf_te, train["scenario_id"], global_mean)
        print(f"  완료 ({elapsed(t0)})")
    else:
        global_mean = float(train[TARGET].mean())

    # ────────────────────────────────────────────────────────────
    # [4] 타겟 설계 & 피처 컬럼 구성
    #   · 예측 대상: avg_delay_minutes_next_30m
    #   · 지연 시간의 분포가 치우쳐 있어 log1p 변환을 적용하여 학습
    #   · 모델은 log 변환된 타겟을 학습하고, 예측 후 expm1으로 원래 단위로 복원
    #   · 검증 성능은 실제 지연 시간 기준 MAE로 계산
    # ────────────────────────────────────────────────────────────
    feature_cols_s1_base = [c for c in train.columns if c not in ID_COLS + [TARGET]]
    ae_input_cols = [c for c in feature_cols_s1_base if pd.api.types.is_numeric_dtype(train[c])]
    AE_COLS = [f"ae_z{i}" for i in range(AE_LATENT_DIM)] if USE_AUTOENCODER else []
    if USE_AUTOENCODER:
        for c in AE_COLS:
            train[c] = 0.0
            test[c] = 0.0
        feature_cols_s1 = feature_cols_s1_base + AE_COLS
    else:
        feature_cols_s1 = list(feature_cols_s1_base)

    assert_numeric_features(train, feature_cols_s1_base, "train stage1 base")
    assert_numeric_features(test, feature_cols_s1_base, "test stage1 base")
    print(f"  피처 수: {len(feature_cols_s1)} (base={len(feature_cols_s1_base)}, AE={len(AE_COLS)})")

    # ────────────────────────────────────────────────────────────
    # [5] 샘플 가중치 / 교차 검증 전략
    #   · StratifiedGroupKFold (5-fold, shuffle=True, seed=42) 사용
    #   · Group 기준: scenario_id → 같은 시나리오의 행이 반드시 같은 fold에 배치
    #   · Stratify 기준: 시나리오 평균 타겟의 10분위 → fold별 지연 분포를 균등하게 배분
    #   · 목적: 시나리오 간 데이터 누수 방지 및 fold별 타겟 편차 최소화
    # ────────────────────────────────────────────────────────────
    y_all = to_train_target(train[TARGET].values)
    y_raw = train[TARGET].values
    groups = train["scenario_id"].values
    sw_all = build_sample_weight(train)

    _scen_mean = train.groupby("scenario_id")[TARGET].transform("mean")
    try:
        y_strat = pd.qcut(_scen_mean, q=10, labels=False, duplicates="drop")
        y_strat = pd.Series(y_strat).fillna(0).astype(np.int64).values
    except Exception:
        y_strat = np.zeros(len(train), dtype=np.int64)

    try:
        kf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
        _ = list(kf.split(train, y_strat, groups=groups))
        print(f"  CV: StratifiedGroupKFold ({N_FOLDS}-fold)")
    except Exception:
        kf = GroupKFold(n_splits=N_FOLDS)
        y_strat = y_all
        print(f"  CV: GroupKFold ({N_FOLDS}-fold)")

    # ────────────────────────────────────────────────────────────
    # [6] Optuna HPO
    #   · LightGBM 하이퍼파라미터를 Optuna TPESampler(seed=42)로 자동 탐색
    #   · 전체 학습 데이터의 40%를 샘플링하여 20 trials 탐색으로 속도 확보
    #   · 탐색 파라미터: learning_rate, max_depth, num_leaves, min_child_samples,
    #     subsample, colsample_bytree, reg_alpha, reg_lambda (총 8개)
    #   · 탐색된 최적 파라미터를 LightGBM / XGBoost / CatBoost에 공통 적용
    # ────────────────────────────────────────────────────────────
    if USE_OPTUNA_HPO and OPTUNA_AVAILABLE:
        section(f"Optuna LightGBM 최적화 ({OPTUNA_TRIALS} trials)")
        rng = np.random.default_rng(SEED)
        sample_scens = train["scenario_id"].unique()
        sample_scens = rng.choice(sample_scens, size=int(len(sample_scens) * OPTUNA_SAMPLE_FRAC), replace=False)
        sample_mask = train["scenario_id"].isin(sample_scens)
        train_sample = train[sample_mask].reset_index(drop=True)
        y_sample = to_train_target(train_sample[TARGET])
        sample_kf = GroupKFold(n_splits=3)
        sample_folds = list(sample_kf.split(train_sample, y_sample, groups=train_sample["scenario_id"]))

        def lgb_objective(trial):
            params = dict(
                objective="regression_l1",
                n_estimators=2000,
                learning_rate=trial.suggest_float("learning_rate", 0.005, 0.03, log=True),
                max_depth=trial.suggest_int("max_depth", 5, 12),
                num_leaves=trial.suggest_int("num_leaves", 63, 2047),
                min_child_samples=trial.suggest_int("min_child_samples", 20, 100),
                subsample=trial.suggest_float("subsample", 0.6, 0.9),
                subsample_freq=1,
                colsample_bytree=trial.suggest_float("colsample_bytree", 0.3, 0.8),
                reg_alpha=trial.suggest_float("reg_alpha", 0.0, 1.0),
                reg_lambda=trial.suggest_float("reg_lambda", 0.5, 10.0),
                random_state=SEED, verbose=-1,
            )
            tr_idx, val_idx = sample_folds[0]
            X_tr = train_sample.iloc[tr_idx][feature_cols_s1_base].replace([np.inf, -np.inf], np.nan)
            y_tr = y_sample.iloc[tr_idx]
            X_val = train_sample.iloc[val_idx][feature_cols_s1_base].replace([np.inf, -np.inf], np.nan)
            y_val_raw = train_sample.iloc[val_idx][TARGET]
            m = lgb.LGBMRegressor(**params)
            m.fit(X_tr, y_tr, eval_set=[(X_val, y_sample.iloc[val_idx])],
                  eval_metric="mae",
                  callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(-1)])
            return mae(y_val_raw, from_train_pred(m.predict(X_val)))

        optuna_start = time.time()
        study = optuna.create_study(direction="minimize",
                                    sampler=optuna.samplers.TPESampler(seed=SEED))

        def optuna_cb(study, trial):
            print(f"  trial {trial.number + 1:>2}/{OPTUNA_TRIALS}"
                  f"  MAE {trial.value:.4f}  best {study.best_value:.4f}"
                  f"  {elapsed(optuna_start)}", flush=True)

        study.optimize(lgb_objective, n_trials=OPTUNA_TRIALS, callbacks=[optuna_cb])
        best_hp = study.best_params
        print(f"\n  최적 파라미터: {best_hp}")
        print(f"  Optuna 소요: {elapsed(optuna_start)}")
    else:
        best_hp = dict(
            learning_rate=0.01, max_depth=10, num_leaves=2047,
            min_child_samples=60, subsample=0.75,
            colsample_bytree=0.5, reg_alpha=0.3, reg_lambda=5.0,
        )

    # ────────────────────────────────────────────────────────────
    # [7] Stage 1 학습 (AutoEncoder 잠재 피처 추출 포함)
    #   · 5-Fold StratifiedGroupKFold 사용
    #   · 모델 구성: LightGBM 2개 seed(42, 142), XGBoost, CatBoost
    #   · 각 fold에서 AutoEncoder를 학습하여 잠재 피처 생성 후 모델 학습
    #   · 각 모델의 OOF MAE를 계산한 뒤 power-weighted ensemble 적용
    #   · 앙상블 가중치: weight(m) = 1 / MAE(m)^p, p ∈ {1.0, 1.5, 2.0, 3.0, 4.0}
    #   · LGB / XGB / CAT 7가지 조합 전수 탐색 → OOF MAE 최저 조합 선택
    # ────────────────────────────────────────────────────────────
    lgb_params = dict(
        objective="regression_l1",
        n_estimators=25000,
        learning_rate=best_hp.get("learning_rate", 0.01),
        max_depth=best_hp.get("max_depth", -1),
        num_leaves=best_hp.get("num_leaves", 2047),
        min_child_samples=best_hp.get("min_child_samples", 60),
        subsample=best_hp.get("subsample", 0.75),
        subsample_freq=1,
        colsample_bytree=best_hp.get("colsample_bytree", 0.5),
        reg_alpha=best_hp.get("reg_alpha", 0.3),
        reg_lambda=best_hp.get("reg_lambda", 5.0),
        random_state=SEED, verbose=-1,
    )

    xgb_params = dict(
        objective="reg:absoluteerror",
        n_estimators=20000,
        learning_rate=min(best_hp.get("learning_rate", 0.015) * 1.2, 0.03),
        max_depth=min(best_hp.get("max_depth", 10), 10),
        subsample=best_hp.get("subsample", 0.75),
        colsample_bytree=best_hp.get("colsample_bytree", 0.5),
        colsample_bynode=0.5,
        reg_alpha=best_hp.get("reg_alpha", 0.3),
        reg_lambda=max(best_hp.get("reg_lambda", 3.0), 2.0),
        random_state=SEED, tree_method="hist",
        eval_metric="mae", early_stopping_rounds=500, verbosity=0,
    )

    cat_params = dict(
        iterations=20000,
        learning_rate=min(best_hp.get("learning_rate", 0.015) * 1.2, 0.03),
        depth=min(best_hp.get("max_depth", 10), 10),
        l2_leaf_reg=5.0, bootstrap_type="MVS",
        subsample=best_hp.get("subsample", 0.75),
        colsample_bylevel=best_hp.get("colsample_bytree", 0.5),
        loss_function="MAE", eval_metric="MAE",
        random_seed=SEED, task_type="CPU", early_stopping_rounds=500,
    )

    section(f"Stage 1 학습 (LGB x{len(LGB_SEEDS)} seeds + XGB + CAT)")
    t0 = time.time()
    oof_s1_lgb = np.zeros(len(train))
    oof_s1_xgb = np.zeros(len(train))
    oof_s1_cat = np.zeros(len(train))
    models_s1_lgb, models_s1_xgb, models_s1_cat = [], [], []
    ae_fold_artifacts = []

    for fold, (tr_idx, va_idx) in enumerate(kf.split(train, y_strat, groups=groups), 1):
        print(f"\n  ── Fold {fold}/{N_FOLDS} ──")
        tr_df = train.iloc[tr_idx].copy()
        va_df = train.iloc[va_idx].copy()

        if USE_AUTOENCODER:
            med = tr_df[ae_input_cols].median()
            X_ae_tr = ae_prepare_matrix(tr_df, ae_input_cols, med)
            X_ae_va = ae_prepare_matrix(va_df, ae_input_cols, med)
            sc, sd, z_va = ae_train_fold(X_ae_tr, X_ae_va, AE_DEVICE, SEED + fold)
            train.loc[train.index[va_idx], AE_COLS] = z_va
            va_df[AE_COLS] = z_va
            ae_fold_artifacts.append((sc, sd))
            print(f"    AE: val embedding {z_va.shape}")

        X_tr = tr_df[feature_cols_s1]
        X_va = va_df[feature_cols_s1]
        y_tr = y_all[tr_idx]
        sw_tr = sw_all[tr_idx]

        lgb_preds = []
        for rs in LGB_SEEDS:
            lp = {**lgb_params, "random_state": rs}
            m = lgb.LGBMRegressor(**lp)
            m.fit(X_tr, y_tr, sample_weight=sw_tr,
                  eval_set=[(X_va, y_all[va_idx])], eval_metric="mae",
                  callbacks=[lgb.early_stopping(300, verbose=False), lgb.log_evaluation(-1)])
            lgb_preds.append(from_train_pred(m.predict(X_va)))
            models_s1_lgb.append(m)
        oof_s1_lgb[va_idx] = np.mean(lgb_preds, axis=0)

        try:
            m_xgb = xgb.XGBRegressor(**xgb_params)
            m_xgb.fit(X_tr, y_tr, sample_weight=sw_tr,
                      eval_set=[(X_va, y_all[va_idx])], verbose=False)
        except Exception:
            xgb_fb = dict(xgb_params)
            xgb_fb["objective"] = "reg:squarederror"
            m_xgb = xgb.XGBRegressor(**xgb_fb)
            m_xgb.fit(X_tr, y_tr, sample_weight=sw_tr,
                      eval_set=[(X_va, y_all[va_idx])], verbose=False)
        oof_s1_xgb[va_idx] = from_train_pred(m_xgb.predict(X_va))
        models_s1_xgb.append(m_xgb)

        m_cat = cb.CatBoostRegressor(**cat_params)
        m_cat.fit(X_tr, y_tr, sample_weight=sw_tr,
                  eval_set=(X_va, y_all[va_idx]),
                  verbose=max(1, cat_params["iterations"] // 5), use_best_model=True)
        oof_s1_cat[va_idx] = from_train_pred(m_cat.predict(X_va))
        models_s1_cat.append(m_cat)

        avg3 = (oof_s1_lgb[va_idx] + oof_s1_xgb[va_idx] + oof_s1_cat[va_idx]) / 3
        print(f"    Fold {fold} MAE: LGB={mae(y_raw[va_idx], oof_s1_lgb[va_idx]):.4f}"
              f"  XGB={mae(y_raw[va_idx], oof_s1_xgb[va_idx]):.4f}"
              f"  CAT={mae(y_raw[va_idx], oof_s1_cat[va_idx]):.4f}"
              f"  AVG={mae(y_raw[va_idx], avg3):.4f}")

    mae_s1 = {"lgb": mae(y_raw, oof_s1_lgb), "xgb": mae(y_raw, oof_s1_xgb), "cat": mae(y_raw, oof_s1_cat)}
    oof_s1_by = {"lgb": oof_s1_lgb, "xgb": oof_s1_xgb, "cat": oof_s1_cat}
    print(f"\n  S1 OOF: LGB={mae_s1['lgb']:.4f}  XGB={mae_s1['xgb']:.4f}  CAT={mae_s1['cat']:.4f}")

    best_s1_models, best_s1_p, best_s1_mae = None, None, float("inf")
    for models in _powerset_models():
        for p in P_GRID:
            pred = ensemble_pred(oof_s1_by, mae_s1, models, p)
            m_val = mae(y_raw, pred)
            if m_val < best_s1_mae:
                best_s1_mae, best_s1_models, best_s1_p = m_val, list(models), p

    w_s1 = {m: 1.0 / (mae_s1[m] ** best_s1_p) for m in best_s1_models}
    ws_s1 = sum(w_s1.values())
    oof_s1 = sum(w_s1[m] * oof_s1_by[m] for m in best_s1_models) / ws_s1
    print(f"  ★ S1 Ensemble: {best_s1_models} p={best_s1_p}  OOF MAE={best_s1_mae:.6f}  ({elapsed(t0)})")

    if USE_AUTOENCODER and ae_fold_artifacts:
        med_te = train[ae_input_cols].median()
        X_te_raw = ae_prepare_matrix(test, ae_input_cols, med_te)
        z_folds = [ae_encode(sc.transform(X_te_raw), sd, AE_DEVICE) for sc, sd in ae_fold_artifacts]
        z_mean = np.mean(z_folds, axis=0)
        for i, c in enumerate(AE_COLS):
            test[c] = z_mean[:, i]

    # ────────────────────────────────────────────────────────────
    # [8] Stage 2 학습 (Pred-lag Stacking)
    #   · Stage 1의 OOF 예측값을 다시 시계열 피처로 변환하여 추가
    #   · 이전 시점의 예측 지연 흐름을 Stage 2 모델이 다시 학습
    #   · Stage 2에서도 LightGBM, XGBoost, CatBoost를 동일한 fold 구조로 학습
    #   · Stage 2 OOF 기준으로 다시 power-weighted ensemble 적용
    # ────────────────────────────────────────────────────────────
    if USE_STAGE2:
        section("Stage 2 — Pred-lag stack")
        t0 = time.time()
        train = add_pred_lag_features(train, oof_s1, global_mean)
        feature_cols_s2 = feature_cols_s1 + PRED_LAG_COLS
        print(f"  S2 피처: {len(feature_cols_s2)} (+pred_lag {len(PRED_LAG_COLS)})")

        lgb_params_s2 = dict(
            objective="regression_l1", n_estimators=12000, learning_rate=0.02,
            max_depth=-1, num_leaves=511, min_child_samples=80,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.65,
            reg_alpha=0.15, reg_lambda=4.0, random_state=SEED, verbose=-1,
        )
        xgb_params_s2 = dict(
            objective="reg:absoluteerror", n_estimators=8000, learning_rate=0.02,
            max_depth=6, subsample=0.8, colsample_bytree=0.65, colsample_bynode=0.5,
            reg_alpha=0.15, reg_lambda=2.5, random_state=SEED, tree_method="hist",
            eval_metric="mae", early_stopping_rounds=120, verbosity=0,
        )
        cat_params_s2 = dict(
            iterations=8000, learning_rate=0.02, depth=6, l2_leaf_reg=4.0,
            bootstrap_type="MVS", subsample=0.8, colsample_bylevel=0.65,
            loss_function="MAE", eval_metric="MAE",
            random_seed=SEED, task_type="CPU", early_stopping_rounds=120,
        )

        oof_s2_lgb = np.zeros(len(train))
        oof_s2_xgb = np.zeros(len(train))
        oof_s2_cat = np.zeros(len(train))
        models_s2_lgb, models_s2_xgb, models_s2_cat = [], [], []

        for fold, (tr_idx, va_idx) in enumerate(kf.split(train, y_strat, groups=groups), 1):
            print(f"\n  ── S2 Fold {fold}/{N_FOLDS} ──")
            tr_df = train.iloc[tr_idx]
            va_df = train.iloc[va_idx]
            X_tr = tr_df[feature_cols_s2].replace([np.inf, -np.inf], np.nan)
            X_va = va_df[feature_cols_s2].replace([np.inf, -np.inf], np.nan)
            assert_numeric_features(X_tr, X_tr.columns, "Stage2 X_tr")
            assert_numeric_features(X_va, X_va.columns, "Stage2 X_va")
            y_tr = y_all[tr_idx]
            y_va = y_all[va_idx]
            sw_tr = sw_all[tr_idx]

            m_lgb = lgb.LGBMRegressor(**lgb_params_s2)
            m_lgb.fit(X_tr, y_tr, sample_weight=sw_tr,
                      eval_set=[(X_va, y_va)], eval_metric="mae",
                      callbacks=[lgb.early_stopping(120, verbose=False), lgb.log_evaluation(-1)])
            oof_s2_lgb[va_idx] = from_train_pred(m_lgb.predict(X_va))
            models_s2_lgb.append(m_lgb)

            try:
                m_xgb = xgb.XGBRegressor(**xgb_params_s2)
                m_xgb.fit(X_tr, y_tr, sample_weight=sw_tr, eval_set=[(X_va, y_va)], verbose=False)
            except Exception:
                xgb_fb = dict(xgb_params_s2)
                xgb_fb["objective"] = "reg:squarederror"
                m_xgb = xgb.XGBRegressor(**xgb_fb)
                m_xgb.fit(X_tr, y_tr, sample_weight=sw_tr, eval_set=[(X_va, y_va)], verbose=False)
            oof_s2_xgb[va_idx] = from_train_pred(m_xgb.predict(X_va))
            models_s2_xgb.append(m_xgb)

            m_cat = cb.CatBoostRegressor(**cat_params_s2)
            m_cat.fit(X_tr, y_tr, sample_weight=sw_tr,
                      eval_set=(X_va, y_va), verbose=False, use_best_model=True)
            oof_s2_cat[va_idx] = from_train_pred(m_cat.predict(X_va))
            models_s2_cat.append(m_cat)

            avg3 = (oof_s2_lgb[va_idx] + oof_s2_xgb[va_idx] + oof_s2_cat[va_idx]) / 3
            print(f"    LGB={mae(y_raw[va_idx], oof_s2_lgb[va_idx]):.4f}"
                  f"  XGB={mae(y_raw[va_idx], oof_s2_xgb[va_idx]):.4f}"
                  f"  CAT={mae(y_raw[va_idx], oof_s2_cat[va_idx]):.4f}"
                  f"  AVG={mae(y_raw[va_idx], avg3):.4f}")

        mae_s2 = {"lgb": mae(y_raw, oof_s2_lgb), "xgb": mae(y_raw, oof_s2_xgb), "cat": mae(y_raw, oof_s2_cat)}
        oof_s2_by = {"lgb": oof_s2_lgb, "xgb": oof_s2_xgb, "cat": oof_s2_cat}
        print(f"\n  S2 OOF: LGB={mae_s2['lgb']:.4f}  XGB={mae_s2['xgb']:.4f}  CAT={mae_s2['cat']:.4f}")

        best_s2_models, best_s2_p, best_s2_mae = None, None, float("inf")
        for models in _powerset_models():
            for p in P_GRID:
                pred = ensemble_pred(oof_s2_by, mae_s2, models, p)
                m_val = mae(y_raw, pred)
                if m_val < best_s2_mae:
                    best_s2_mae, best_s2_models, best_s2_p = m_val, list(models), p

        w_s2 = {m: 1.0 / (mae_s2[m] ** best_s2_p) for m in best_s2_models}
        ws_s2 = sum(w_s2.values())
        oof_s2 = sum(w_s2[m] * oof_s2_by[m] for m in best_s2_models) / ws_s2
        print(f"  ★ S2 Ensemble: {best_s2_models} p={best_s2_p}  OOF MAE={best_s2_mae:.6f}  ({elapsed(t0)})")
        print(f"\n  S1 → S2 개선: {best_s1_mae - best_s2_mae:.6f}")

    # ────────────────────────────────────────────────────────────
    # [9] 앙상블 & 후처리 (Blending / Timeslot Alpha / Global Calibration)
    #   · Stage 1 / Stage 2 예측을 alpha로 blending (alpha 0~1 자동 탐색, step=0.01)
    #   · 타임슬롯별 최적 alpha를 개별 탐색하여 적용 (smooth_to_global=0.20으로 과적합 방지)
    #   · Global Calibration: scale / bias / clip_q 조합 탐색
    #     OOF MAE가 개선될 때만 적용 (Public LB 직접 튜닝 금지)
    #   · train target의 상위 99.5% 기준으로 최종 예측값 clipping
    # ────────────────────────────────────────────────────────────
    section("Blending + Clipping")
    if USE_STAGE2:
        best_alpha, best_blend_mae = 0.0, mae(y_raw, oof_s2)
        for alpha in np.arange(0.0, 1.01, BLEND_ALPHA_STEP):
            blend = alpha * oof_s1 + (1.0 - alpha) * oof_s2
            m_val = mae(y_raw, blend)
            if m_val < best_blend_mae:
                best_blend_mae, best_alpha = m_val, float(alpha)
        oof_blend = best_alpha * oof_s1 + (1.0 - best_alpha) * oof_s2
    else:
        best_alpha = 1.0
        oof_blend = oof_s1.copy()
        best_blend_mae = best_s1_mae

    clip_hi = float(np.percentile(y_raw, 100 * CLIP_Q))
    oof_final = np.clip(oof_blend, 0.0, clip_hi)
    final_mae = mae(y_raw, oof_final)

    FINAL_METHOD = "global_alpha"
    ts_alpha_map = {}

    if USE_STAGE2 and ENABLE_TIMESLOT_ALPHA_SEARCH and "timeslot" in train.columns:
        ts_arr = train["timeslot"].values
        ts_oof_blend = np.zeros(len(train), dtype=np.float64)
        alpha_grid_ts = np.arange(0.0, 1.0 + 1e-12, TIMESLOT_ALPHA_STEP)

        for ts in np.unique(ts_arr):
            idx = ts_arr == ts
            best_a = best_alpha
            best_m = float("inf")
            for a in alpha_grid_ts:
                pred_ts = a * oof_s1[idx] + (1.0 - a) * oof_s2[idx]
                m_ts = np.mean(np.abs(y_raw[idx] - pred_ts))
                if m_ts < best_m:
                    best_m = m_ts
                    best_a = float(a)

            a_smooth = (
                (1.0 - TIMESLOT_ALPHA_SMOOTH_TO_GLOBAL) * best_a
                + TIMESLOT_ALPHA_SMOOTH_TO_GLOBAL * best_alpha
            )
            ts_alpha_map[int(ts)] = float(a_smooth)
            ts_oof_blend[idx] = a_smooth * oof_s1[idx] + (1.0 - a_smooth) * oof_s2[idx]

        ts_oof_final = np.clip(ts_oof_blend, 0.0, clip_hi)
        ts_mae = mae(y_raw, ts_oof_final)
        print(f"  timeslot_alpha MAE={ts_mae:.6f}")

        if ts_mae < final_mae:
            oof_blend = ts_oof_blend
            oof_final = ts_oof_final
            final_mae = ts_mae
            FINAL_METHOD = "timeslot_alpha"

    calib_params = {"scale": 1.0, "bias": 0.0, "clip_q": None, "clip_upper": None}
    USE_CALIBRATION = False

    if ENABLE_GLOBAL_CALIBRATION_SEARCH:
        cand_params, cand_mae, calib_df = search_global_calibration(oof_final, y_raw)
        print(f"  calibration candidate MAE={cand_mae:.6f} params={cand_params}")
        if cand_mae < final_mae:
            oof_final, _ = apply_scale_bias_clip(
                oof_final, cand_params["scale"], cand_params["bias"], cand_params["clip_q"],
            )
            final_mae = cand_mae
            calib_params = cand_params
            USE_CALIBRATION = True

    print(f"  blend alpha={best_alpha:.2f} (S1 weight)")
    print(f"  clip_q={CLIP_Q} (hi={clip_hi:.2f})")
    print(f"  FINAL_METHOD={FINAL_METHOD}")
    print(f"  USE_CALIBRATION={USE_CALIBRATION}  calib_params={calib_params}")
    print(f"\n  ▶ S1 OOF MAE:  {best_s1_mae:.6f}")
    if USE_STAGE2:
        print(f"  ▶ S2 OOF MAE:  {best_s2_mae:.6f}")
    print(f"  ▶ Blend MAE:   {best_blend_mae:.6f}")
    print(f"  ★★ FINAL OOF MAE: {final_mae:.6f}")

    # ────────────────────────────────────────────────────────────
    # [10] Test 예측 및 제출 파일 생성
    #   · test 데이터를 scenario_id, ID 기준으로 정렬
    #   · Stage 1 test 예측값으로 pred-lag 피처를 생성하여 Stage 2 예측 수행
    #   · Stage 1 / Stage 2 예측을 blending하여 최종 예측값 생성
    #   · 최종 예측값을 submission_v17_hybrid_best_combo.csv로 저장
    #   · OOF 예측값 및 절대 오차를 oof_v17_hybrid_best_combo.csv로 저장 (진단용)
    # ────────────────────────────────────────────────────────────
    section("Test 예측 + 제출")
    test = test.sort_values(["scenario_id", "ID"]).reset_index(drop=True)

    X_test_s1 = test[feature_cols_s1].replace([np.inf, -np.inf], np.nan)
    p_lgb = np.mean([from_train_pred(m.predict(X_test_s1)) for m in models_s1_lgb], axis=0)
    p_xgb = np.mean([from_train_pred(m.predict(X_test_s1)) for m in models_s1_xgb], axis=0)
    p_cat = np.mean([from_train_pred(m.predict(X_test_s1)) for m in models_s1_cat], axis=0)
    pred_s1 = sum(w_s1[m] * {"lgb": p_lgb, "xgb": p_xgb, "cat": p_cat}[m] for m in best_s1_models) / ws_s1
    print(f"  S1 test: mean={pred_s1.mean():.2f}  std={pred_s1.std():.2f}")

    if USE_STAGE2:
        test = add_pred_lag_features(test, pred_s1, global_mean)
        X_test_s2 = test[feature_cols_s2].replace([np.inf, -np.inf], np.nan)
        p2_lgb = np.mean([from_train_pred(m.predict(X_test_s2)) for m in models_s2_lgb], axis=0)
        p2_xgb = np.mean([from_train_pred(m.predict(X_test_s2)) for m in models_s2_xgb], axis=0)
        p2_cat = np.mean([from_train_pred(m.predict(X_test_s2)) for m in models_s2_cat], axis=0)
        pred_s2 = sum(w_s2[m] * {"lgb": p2_lgb, "xgb": p2_xgb, "cat": p2_cat}[m] for m in best_s2_models) / ws_s2
        print(f"  S2 test: mean={pred_s2.mean():.2f}  std={pred_s2.std():.2f}")
        if FINAL_METHOD == "timeslot_alpha" and len(ts_alpha_map) > 0 and "timeslot" in test.columns:
            test_alpha = test["timeslot"].map(ts_alpha_map).fillna(best_alpha).values.astype(float)
            pred_blend = test_alpha * pred_s1 + (1.0 - test_alpha) * pred_s2
        else:
            pred_blend = best_alpha * pred_s1 + (1.0 - best_alpha) * pred_s2
    else:
        pred_blend = pred_s1

    pred_final = np.clip(pred_blend, 0.0, clip_hi)
    if USE_CALIBRATION:
        pred_final, _ = apply_scale_bias_clip(
            pred_final, calib_params["scale"], calib_params["bias"], calib_params["clip_q"],
        )

    sub = pd.DataFrame({"ID": test["ID"], TARGET: pred_final})
    save_path = Path("./submission_v17_hybrid_best_combo.csv")
    sub.to_csv(save_path, index=False)

    oof_path = Path("./oof_v17_hybrid_best_combo.csv")
    pd.DataFrame({
        "ID": train["ID"].values,
        "y_true": y_raw,
        "oof_pred": oof_final,
        "abs_error": np.abs(y_raw - oof_final),
    }).to_csv(oof_path, index=False)

    print(f"\n  ▶ 저장: {save_path}")
    print(f"  ▶ OOF 저장: {oof_path}")
    print(f"  ▶ 전체 소요: {elapsed(T0)}")
    print(f"\n  ★★ FINAL OOF MAE: {final_mae:.6f}")


if __name__ == "__main__":
    main()
