# -*- coding: utf-8 -*-
# data_processing.py
from __future__ import annotations
import os
import hashlib
import pickle
import datetime as dt
from typing import Tuple, List, Dict, Optional

import numpy as np
import pandas as pd


# =========================
# 目录与缓存工具
# =========================
def ensure_dirs(*dirs: str) -> None:
    for d in dirs:
        os.makedirs(d, exist_ok=True)


def _df_fingerprint(df: pd.DataFrame, n: int = 1000) -> str:
    """
    用前 n 行（或全量）生成数据指纹，帮助验证缓存一致性。
    """
    head = df.head(n).to_csv(index=False).encode("utf-8")
    return hashlib.md5(head).hexdigest()


def save_pickle(obj, path: str) -> None:
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def load_pickle(path: str):
    with open(path, "rb") as f:
        return pickle.load(f)


# =========================
# 基础处理
# =========================
def load_raw_feather(path: str) -> pd.DataFrame:
    df = pd.read_feather(path)
    # 统一时间列：保持与后续函数兼容
    if "ts" not in df.columns and "date_time" in df.columns:
        df["ts"] = pd.to_datetime(df["date_time"].astype(str), format="%Y%m%d%H%M%S%f")
    elif "ts" in df.columns and not np.issubdtype(df["ts"].dtype, np.datetime64):
        df["ts"] = pd.to_datetime(df["ts"])
    return df


def time_filter(df: pd.DataFrame,
                start_time: dt.time = dt.time(9, 40),
                end_time: dt.time = dt.time(14, 50)) -> pd.DataFrame:
    """
    仅保留 [start_time, end_time] 内的记录。先做过滤，避免跨边界特征污染。
    """
    t = df["ts"].dt.time
    mask = (t >= start_time) & (t <= end_time)
    df.loc[mask].copy()
    df_filtered = df[df['ts'].astype(str).str.endswith('.400')].copy()
    return df_filtered


def split_by_symbol(df: pd.DataFrame,
                    high_vol_syms: List[str]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    all_syms = df["symbol"].unique().tolist()
    low_vol_syms = [s for s in all_syms if s not in high_vol_syms]
    df_high = df[df["symbol"].isin(high_vol_syms)].copy()
    df_low = df[df["symbol"].isin(low_vol_syms)].copy()
    return df_high, df_low


def train_test_split_by_time(df: pd.DataFrame,
                             split_ratio: float = 0.8,
                             embargo_days: int = 1) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    按日期进行时间切分：train | GAP(embargo) | test
    """
    df_tmp = df.copy()
    all_dates = df_tmp["ts"].dt.floor("D").unique()
    train_days = int(len(all_dates) * split_ratio)

    df_tmp["date"] = pd.to_datetime(df_tmp["ts"]).dt.normalize()

    train_dates = pd.to_datetime(all_dates).normalize()[:train_days]
    test_dates = pd.to_datetime(all_dates).normalize()[train_days + embargo_days:]

    df_train = df_tmp.loc[df_tmp["date"].isin(train_dates)].copy()
    df_test = df_tmp.loc[df_tmp["date"].isin(test_dates)].copy()
    return df_train, df_test


# =========================
# 特征工程
# =========================
def as_ticks(prices: np.ndarray, tick: float = 0.2) -> np.ndarray:
    return np.rint(prices / tick).astype(np.int32)


def _get_level_arrays(df: pd.DataFrame, n: int, side: str, field: str) -> np.ndarray:
    cols = [f"{side}_{field}_{i}" for i in range(1, n + 1)]
    return np.column_stack([df[c].to_numpy() for c in cols])


def _safe_div(a, b, eps=1e-12):
    return a / (b + eps)


def calc_compute_mlofi(df: pd.DataFrame, n_levels: int = 5, tick: float = 0.2):
    """
    事件级 MLOFI。仅依赖当前与上一个事件（同 symbol、同日）。
    """
    df_temp = df.copy()
    df_temp["date"] = df_temp["ts"].dt.date

    bp = _get_level_arrays(df_temp, n_levels, "bid", "price")
    ap = _get_level_arrays(df_temp, n_levels, "ask", "price")
    bv = _get_level_arrays(df_temp, n_levels, "bid", "volume").astype(np.float32)
    av = _get_level_arrays(df_temp, n_levels, "ask", "volume").astype(np.float32)

    bp_i = as_ticks(bp, tick)
    ap_i = as_ticks(ap, tick)

    group_keys = ["symbol", "date"]

    # 上一时刻的挂单量
    bv_cols = [f"bid_volume_{i}" for i in range(1, n_levels + 1)]
    av_cols = [f"ask_volume_{i}" for i in range(1, n_levels + 1)]
    bv_prev = df_temp.groupby(group_keys)[bv_cols].shift(1).fillna(df_temp[bv_cols]).to_numpy()
    av_prev = df_temp.groupby(group_keys)[av_cols].shift(1).fillna(df_temp[av_cols]).to_numpy()

    # 上一时刻的价格（tick）
    for i in range(1, n_levels + 1):
        df_temp[f"bp_i_{i}"] = as_ticks(df_temp[f"bid_price_{i}"], tick)
        df_temp[f"ap_i_{i}"] = as_ticks(df_temp[f"ask_price_{i}"], tick)
    bpi_cols = [f"bp_i_{i}" for i in range(1, n_levels + 1)]
    api_cols = [f"ap_i_{i}" for i in range(1, n_levels + 1)]
    bp_prev_i = df_temp.groupby(group_keys)[bpi_cols].shift(1).fillna(df_temp[bpi_cols]).to_numpy()
    ap_prev_i = df_temp.groupby(group_keys)[api_cols].shift(1).fillna(df_temp[api_cols]).to_numpy()

    I_b_up = (bp_i > bp_prev_i)
    I_b_eq = (bp_i == bp_prev_i)
    I_b_dn = (bp_i < bp_prev_i)

    I_a_up = (ap_i > ap_prev_i)
    I_a_eq = (ap_i == ap_prev_i)
    I_a_dn = (ap_i < ap_prev_i)

    OFb = I_b_up * bv + I_b_eq * (bv - bv_prev) - I_b_dn * bv_prev
    OFa = (-1) * I_a_up * av_prev + I_a_eq * (av - av_prev) + I_a_dn * av
    OFI = OFb - OFa
    return OFb, OFa, OFI


def clac_orderbook_slope(df: pd.DataFrame, n_levels: int = 5):
    """
    买卖方斜率（DE, SE），用于刻画簿面浓度梯度。
    """
    bp = _get_level_arrays(df, n_levels, "bid", "price")
    ap = _get_level_arrays(df, n_levels, "ask", "price")
    bv = _get_level_arrays(df, n_levels, "bid", "volume").astype(np.float32)
    av = _get_level_arrays(df, n_levels, "ask", "volume").astype(np.float32)
    p0 = df["midp"].to_numpy()

    log_bv = np.log1p(bv)
    log_av = np.log1p(av)

    # 买一相对中价
    bp1, bv1 = bp[:, 0], bv[:, 0]
    slope1_b = _safe_div(bv1, np.abs(bp1 - p0) - 1)

    numer_b = _safe_div(log_bv[:, 1:], log_bv[:, :-1]) - 1
    denom_b = np.abs(_safe_div(bp[:, 1:], bp[:, :-1]) - 1)
    sum_term_b = np.sum(_safe_div(numer_b, denom_b), axis=1)
    DE = (slope1_b + sum_term_b) / len(bp1)

    # 卖一相对中价
    ap1, av1 = ap[:, 0], av[:, 0]
    slope1_a = _safe_div(av1, np.abs(ap1 - p0) - 1)
    numer_a = _safe_div(log_av[:, 1:], log_av[:, :-1]) - 1
    denom_a = np.abs(_safe_div(ap[:, 1:], ap[:, :-1]) - 1)
    sum_term_a = np.sum(_safe_div(numer_a, denom_a), axis=1)
    SE = (slope1_a + sum_term_a) / len(ap1)

    return DE, SE


def calc_open_interest_diff(df: pd.DataFrame):
    """
    持仓量变化 OID（跨日重置为0），避免跨日差分带入异动。
    """
    df_temp = df.copy()
    df_temp["date"] = df_temp["ts"].dt.date
    oi_prev = df_temp.groupby(["symbol", "date"])["open_interest"].shift(1)
    oi_prev = oi_prev.fillna(df_temp["open_interest"])
    OID = (df_temp["open_interest"] - oi_prev).to_numpy()
    return OID


def forming_train_and_label(
    df: pd.DataFrame,
    n_levels: int = 5,
    tick: float = 0.2,
    label_shift: int = 2,
    agg_n: int = 0,
    feature_set: str = "base",  
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    输入已经按时间过滤 & 分组 & 时间切分后的 df，计算特征与标签。
    """
    df_processed = df.copy()
    if "ts" not in df_processed.columns and "date_time" in df_processed.columns:
        df_processed["ts"] = pd.to_datetime(df_processed["date_time"].astype(str), format="%Y%m%d%H%M%S%f")

    # 1) 特征
    OFb, OFa, OFI = calc_compute_mlofi(df_processed, n_levels=n_levels, tick=tick)
    DE, SE = clac_orderbook_slope(df_processed, n_levels=n_levels)
    OID = calc_open_interest_diff(df_processed)

    features_df = df_processed[["ts", "symbol"]].copy()
    for i in range(n_levels):
        features_df[f"F_OFb_level_{i+1}"] = OFb[:, i]
        features_df[f"F_OFa_level_{i+1}"] = OFa[:, i]
        features_df[f"F_OFI_level_{i+1}"] = OFI[:, i]
    # features_df["DE"] = DE
    # features_df["SE"] = SE
    features_df["F_OID"] = OID

    # 2) 标签：未来 label_shift 步
    shifted_target = df_processed["target"].shift(-label_shift)
    features_df["label"] = shifted_target

    # 3) 聚合
    if agg_n <= 0:
        final_df = features_df.dropna(subset=["label"]).copy()
        final_df.set_index("ts", inplace=True)
    else:
        tmp = features_df.copy()
        tmp["date"] = df_processed["ts"].dt.date

        def _add_block_id(g: pd.DataFrame) -> pd.DataFrame:
            x = g.copy()
            x["block_id"] = np.arange(len(x)) // agg_n
            return x

        tmp = tmp.groupby(["symbol", "date"], sort=False, group_keys=False).apply(_add_block_id)

        ofi_cols = [f"F_OFI_level_{i+1}" for i in range(n_levels)]
        last_cols = (
            [f"F_OFb_level_{i+1}" for i in range(n_levels)] +
            [f"F_OFa_level_{i+1}" for i in range(n_levels)] +
            ["F_OID", "ts", "label"]
            # + ["DE", "SE"]  
        )

        g = tmp.groupby(["symbol", "date", "block_id"], sort=False)

        ofi_agg = g[ofi_cols].sum().astype(float)
        last_agg = g[last_cols].last()

        final_df = pd.concat([last_agg, ofi_agg], axis=1)
        final_df = final_df.dropna(subset=["label"])
        final_df = final_df.reset_index(drop=True).set_index("ts")

    feature_columns = (
        [f"F_OFb_level_{i+1}" for i in range(n_levels)] +
        [f"F_OFa_level_{i+1}" for i in range(n_levels)] +
        [f"F_OFI_level_{i+1}" for i in range(n_levels)] +
        ["F_OID"]
        # + ["DE", "SE"] 
    )

    X_final = final_df[feature_columns].copy()
    y_final = final_df["label"].copy()

    return X_final, y_final


# =========================
# 缓存接口
# =========================
def cache_paths(cache_dir: str,
                split_name: str,
                bucket_name: str) -> Tuple[str, str, str]:
    """
    生成缓存文件路径：(X.pkl, y.pkl, meta.pkl)
    """
    X_p = os.path.join(cache_dir, f"X_{bucket_name}_{split_name}.pkl")
    y_p = os.path.join(cache_dir, f"y_{bucket_name}_{split_name}.pkl")
    m_p = os.path.join(cache_dir, f"meta_{bucket_name}_{split_name}.pkl")
    return X_p, y_p, m_p


def write_cache(X: pd.DataFrame,
                y: pd.Series,
                meta: Dict,
                cache_dir: str,
                split_name: str,
                bucket_name: str) -> None:
    ensure_dirs(cache_dir)
    X_p, y_p, m_p = cache_paths(cache_dir, split_name, bucket_name)
    save_pickle(X, X_p)
    save_pickle(y, y_p)
    save_pickle(meta, m_p)


def read_cache_if_valid(cache_dir: str,
                        split_name: str,
                        bucket_name: str,
                        expected_fingerprint: Optional[str]) -> Optional[Tuple[pd.DataFrame, pd.Series, Dict]]:
    X_p, y_p, m_p = cache_paths(cache_dir, split_name, bucket_name)
    if not (os.path.exists(X_p) and os.path.exists(y_p) and os.path.exists(m_p)):
        return None
    try:
        X = load_pickle(X_p)
        y = load_pickle(y_p)
        meta = load_pickle(m_p)
        if expected_fingerprint is not None and meta.get("fingerprint") != expected_fingerprint:
            return None
        return X, y, meta
    except Exception:
        return None


# =========================
# 总结打印
# =========================
def summarize_dataset(name: str, X: pd.DataFrame, y: pd.Series) -> str:
    return (
        f"[{name}] rows={len(X):,}  cols={X.shape[1]}  "
        f"start={X.index.min()}  end={X.index.max()}"
    )


