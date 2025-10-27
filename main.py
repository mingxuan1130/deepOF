# main.py
from __future__ import annotations
import os
import json
import datetime as dt
from pathlib import Path
import argparse
import math

import torch
import torch.optim as optim
import pandas as pd

from data_processing import (
    ensure_dirs, load_raw_feather, time_filter, split_by_symbol,
    train_test_split_by_time, forming_train_and_label,
    _df_fingerprint, write_cache, read_cache_if_valid,
    summarize_dataset,
)

from rolling_window_dataset import (
    RollingWindowDataset, WindowSpec, make_loader, generate_training_windows
)

from model import build_model
from loss import CorrMSELoss
from trainer import Trainer

# =========================
# 全局参数
# =========================
RAW_PATH = "/root/autodl-tmp/data/高频数据/hft_index.feather"
LOG_DIR = "./logs_grid_v2"
CACHE_DIR = "./cache"
MODEL_SAVE_DIRECTORY = "./trained_models"

# 特征工程
N_LEVELS = 5
TICK = 0.2
LABEL_SHIFT = 2
AGG_N = 0

# 时间切分
SPLIT_RATIO = 0.7
EMBARGO_DAYS = 1

# 合约划分
HIGH_VOL_SYMS = ['IC2202', 'IC2203', 'IC2205', 'IC2210', 'IC2211']

# 序列/样本参数（many-to-one）
GAP = 0
T_OUT = 1
STEP = 30

# 训练集上的 rolling-window 切片规格（注意 WindowSpec 需要 stride）
WIN_TRAIN_LEN = 50_000
WIN_CV_LEN = 10_000
WIN_TEST_LEN = 10_000
WIN_STRIDE = 10_000

# 在 test_part 上做 “训练→预测”的滚动：cv_len=0
TESTPART_TRAIN_LEN = 50_000
TESTPART_TEST_LEN = 10_000
TESTPART_STRIDE = 10_000

# DataLoader
BATCH_SIZE = 128
NUM_WORKERS = 4
PIN_MEMORY = True
PERSISTENT_WORKERS = True

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE = torch.float32

# 训练参数
EPOCHS = 50
MSE_ALPHA = 0.3
TAIL_Q = 0.1
TAIL_BY = "rank"         # 横截面尾部按 rank 选，鲁棒
GRAD_ACCUM_STEPS = 8     # 有效 batch = BATCH_SIZE * GRAD_ACCUM_STEPS
EARLY_STOP_PATIENCE = 5


# =========================
# 实用函数
# =========================
def assemble_model_df(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    df = X.copy()
    df["label"] = y.values
    if "ts" in df.columns:
        df = df.sort_values("ts")
    return df.reset_index(drop=True)


def loader_enough(loader, *, min_batches: int = 3, min_samples: int = 1024) -> bool:
    try:
        n_batches = len(loader)
    except Exception:
        return False
    n_samples = len(getattr(loader, "dataset", [])) if hasattr(loader, "dataset") else 0
    return (n_batches >= min_batches) and (n_samples >= min_samples)


def _run_pipeline_and_get_parts() -> tuple[dict, dict]:
    """
    跑你原有的数据处理/缓存链路，返回：
      - model_ready: { (bucket, split): df_model }
      - feat_cols_map: { (bucket, split): [feature_cols] }
    """
    ensure_dirs(LOG_DIR, CACHE_DIR, MODEL_SAVE_DIRECTORY)

    # 1) 读取原始数据
    df_raw = load_raw_feather(RAW_PATH)
    df_raw = time_filter(df_raw)   
    df_high, df_low = split_by_symbol(df_raw, HIGH_VOL_SYMS)

    # 2) 时间切分（train/test）
    df_train_high, df_test_high = train_test_split_by_time(df_high, split_ratio=SPLIT_RATIO, embargo_days=EMBARGO_DAYS)
    df_train_low,  df_test_low  = train_test_split_by_time(df_low,  split_ratio=SPLIT_RATIO, embargo_days=EMBARGO_DAYS)


    # 基于数据指纹的缓存，避免重复算特征
    fp_high = _df_fingerprint(df_high)
    fp_low  = _df_fingerprint(df_low)

    jobs = [
        ("high", "train", df_train_high, fp_high),
        ("high", "test",  df_test_high,  fp_high),
        ("low",  "train", df_train_low,  fp_low),
        ("low",  "test",  df_test_low,   fp_low),
    ]

    # build data ready for model to use 
    model_ready = {}
    feat_cols_map = {}
    for bucket, split, df_part, fp in jobs:
        cached = read_cache_if_valid(CACHE_DIR, split, bucket, expected_fingerprint=fp)
        if cached is None:
            print(f"生成特征 -> {bucket}-{split}")
            X, y = forming_train_and_label(
                df_part, n_levels=N_LEVELS, tick=TICK,
                label_shift=LABEL_SHIFT, agg_n=AGG_N
            )
            meta = {"fingerprint": fp}
            write_cache(X, y, meta, CACHE_DIR, split, bucket)
        else:
            X, y, meta = cached
            print(f"检测到缓存 -> {bucket}-{split}")

        df_model = assemble_model_df(X, y)
        model_ready[(bucket, split)] = df_model
        feat_cols_map[(bucket, split)] = list(X.columns)
        print(summarize_dataset(f"{bucket}-{split}", X, y))

    return model_ready, feat_cols_map


def _train_one_window(win_train_df, win_cv_df, win_test_df, feat_cols, run_tag: str) -> dict:
    """
    在一个具体的 rolling window 上训练 + 选最佳 + 测试。
    返回 {'best_cv_ic', 'test_metrics': {...}}
    """
    # —— 构建 Dataset/DataLoader（RollingWindowDataset 会构造 [N, T_in, F]） ——
    train_set = RollingWindowDataset(
        win_train_df, T_in=T_IN, gap=GAP, T_out=T_OUT, step=STEP,
        feature_cols=feat_cols, target_col="target", time_col="ts",
        dropna_windows=True, device=torch.device("cpu"), dtype=DTYPE
    )
    cv_set = RollingWindowDataset(
        win_cv_df, T_in=T_IN, gap=GAP, T_out=T_OUT, step=STEP,
        feature_cols=feat_cols, target_col="target", time_col="ts",
        dropna_windows=True, device=torch.device("cpu"), dtype=DTYPE
    )
    test_set = RollingWindowDataset(
        win_test_df, T_in=T_IN, gap=GAP, T_out=T_OUT, step=STEP,
        feature_cols=feat_cols, target_col="target", time_col="ts",
        dropna_windows=True, device=torch.device("cpu"), dtype=DTYPE
    )

    train_loader = make_loader(train_set, batch_size=BATCH_SIZE, shuffle=True,  num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)
    cv_loader    = make_loader(cv_set,    batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)
    test_loader  = make_loader(test_set,  batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)

    if not loader_enough(train_loader, min_batches=3, min_samples=1024):
        print(f"  [{run_tag}] train_loader 过小，跳过该窗口。 (batches={len(train_loader)}, samples={len(train_loader.dataset)})")
        return {"best_cv_ic": float("nan"), "test_metrics": {}}

    # —— 模型 / 优化器 / 损失（传入 weight_decay） ——
    model = build_model(T=T_IN, n_features=len(feat_cols), lstm_units=64, device=DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    loss_fn = CorrMSELoss(alpha=MSE_ALPHA)
    trainer = Trainer(model, optimizer, loss_fn, device=DEVICE, amp=True, grad_clip=1.0, num_epoch=EPOCHS, grad_accum_steps=GRAD_ACCUM_STEPS)

    # —— 训练 + 以 CV-IC 早停/选最佳 —— 
    best_cv_ic = -1e9
    best_state = None
    no_improve = 0

    for epoch in range(1, EPOCHS + 1):
        tr = trainer.train_one_epoch(train_loader)
        if len(cv_loader) > 0:
            cv = trainer.evaluate(cv_loader, tail_topq=TAIL_Q, tail_by=TAIL_BY)
        else:
            cv = {"loss": float("nan"), "cv_ic": float("nan"), "cv_ric": float("nan"), "mse": float("nan")}

        improved = (pd.notna(cv["cv_ic"]) and cv["cv_ic"] > best_cv_ic + 1e-12)
        if improved:
            best_cv_ic = cv["cv_ic"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if no_improve >= EARLY_STOP_PATIENCE:
            print(f"  [{run_tag}] early stop at epoch {epoch} (best cv_ic={best_cv_ic:.4f})")
            break

    # —— 用最佳状态在 window-test 上评估 —— 
    if best_state is not None:
        model.load_state_dict(best_state)
    if len(test_loader) > 0:
        te = trainer.evaluate(test_loader, tail_topq=TAIL_Q, tail_by=TAIL_BY)
        # 一些实现里 ic 在返回字典里叫 cv_ic
        test_ic = float(te.get("cv_ic", float("nan")))
        out_metrics = {
            "loss": float(te.get("loss", float("nan"))),
            "ic": test_ic,
            "ric": float(te.get("cv_ric", float("nan"))),
            "sep_ce": float(te.get("sep_ce", float("nan"))),
            "ce_top": float(te.get("ce_top", float("nan"))),
            "ce_bot": float(te.get("ce_bot", float("nan"))),
        }
    else:
        out_metrics = {}

    return {"best_cv_ic": float(best_cv_ic), "test_metrics": out_metrics}


def _run_once(seq_len: int, lr: float, weight_decay: float, results_csv: Path) -> None:
    """
    执行一次 (seq_len, lr, weight_decay) 的整套流程（训练集 rolling windows + 测试集 rolling）。
    将关键结果追加到 results_csv。
    """
    global T_IN, LR, WEIGHT_DECAY
    T_IN, LR, WEIGHT_DECAY = seq_len, lr, weight_decay

    run_name = f"seq{seq_len}_lr{lr}_wd{weight_decay}"
    print(f"\n==== RUN {run_name} ====")

    # 为该组合准备独立子目录，避免覆盖
    log_dir = Path(LOG_DIR) / run_name
    model_dir = Path(MODEL_SAVE_DIRECTORY) / run_name
    ensure_dirs(str(log_dir), CACHE_DIR, str(model_dir))

    # —— 跑数据处理链路 ——
    model_ready, feat_cols_map = _run_pipeline_and_get_parts()

    # 用 high 桶做训练/选择
    df_train_part = model_ready[("high", "train")]
    df_test_part  = model_ready[("high", "test")]
    feat_cols_train = feat_cols_map[("high", "train")]
    feat_cols_test  = feat_cols_map[("high", "test")]

    # 训练集部分 rolling windows
    spec_train = WindowSpec(train_len=WIN_TRAIN_LEN, cv_len=WIN_CV_LEN, test_len=WIN_TEST_LEN, stride=WIN_STRIDE)
    train_windows = generate_training_windows(df_train_part, spec_train)
    print(f"[TrainPart] 生成 {len(train_windows)} 个窗口。")

    # 遍历训练窗口：训练并记录
    best_overall_cv_ic = -1e9
    for i, (win_tr_df, win_cv_df, win_te_df) in enumerate(train_windows, start=1):
        print(f"[Window {i}] rows: train={len(win_tr_df)}, cv={len(win_cv_df)}, test={len(win_te_df)}")
        tag = f"Window {i}"
        res = _train_one_window(win_tr_df, win_cv_df, win_te_df, feat_cols_train, tag)
        best_overall_cv_ic = max(best_overall_cv_ic, res.get("best_cv_ic", float("-inf")))

    # ===== TestPart Rolling（cv_len=0，仅训练→预测） =====
    T_test = len(df_test_part)
    if T_test >= (TESTPART_TRAIN_LEN + TESTPART_TEST_LEN):
        spec_testpart = WindowSpec(train_len=TESTPART_TRAIN_LEN, cv_len=0, test_len=TESTPART_TEST_LEN, stride=TESTPART_STRIDE)
    else:
        train_len = max(1, int(T_test * 0.8))
        test_len = max(1, T_test - train_len)
        spec_testpart = WindowSpec(train_len=train_len, cv_len=0, test_len=test_len, stride=test_len)

    testpart_windows = generate_training_windows(df_test_part, spec_testpart, keep_tail=True)
    print(f"[TestPart Rolling] 生成 {len(testpart_windows)} 个窗口（cv_len=0，仅训练→预测）。")

    # 测试滚动部分，仅记录第一个窗口的测试指标做 summary
    collected_tests = []
    for j, (win_tr_df, _empty_cv, win_te_df) in enumerate(testpart_windows, start=1):
        print(f"[TestPart Window {j}] rows: train={len(win_tr_df)}, test={len(win_te_df)}")
        tag = f"TestPart {j}"
        res = _train_one_window(win_tr_df, pd.DataFrame().iloc[0:0], win_te_df, feat_cols_test, tag)
        collected_tests.append(res["test_metrics"])

    # 聚合 test 指标
    def _nanmean(vals):
        s = pd.Series(vals, dtype=float)
        return float(s.dropna().mean()) if s.dropna().size > 0 else float("nan")

    test_ic_mean = _nanmean([m.get("ic", float("nan")) for m in collected_tests if isinstance(m, dict)])
    test_ric_mean = _nanmean([m.get("ric", float("nan")) for m in collected_tests if isinstance(m, dict)])
    sep_ce_mean = _nanmean([m.get("sep_ce", float("nan")) for m in collected_tests if isinstance(m, dict)])
    ce_top_mean = _nanmean([m.get("ce_top", float("nan")) for m in collected_tests if isinstance(m, dict)])
    ce_bot_mean = _nanmean([m.get("ce_bot", float("nan")) for m in collected_tests if isinstance(m, dict)])

    # 结果写入 CSV
    header_needed = not results_csv.exists()
    with open(results_csv, "a", encoding="utf-8") as f:
        if header_needed:
            f.write("seq_len,lr,weight_decay,best_cv_ic,test_ic_mean,test_ric_mean,sep_ce_mean,ce_top_mean,ce_bot_mean,log_dir,model_dir\n")
        f.write(f"{seq_len},{lr},{weight_decay},{best_overall_cv_ic},{test_ic_mean},{test_ric_mean},{sep_ce_mean},{ce_top_mean},{ce_bot_mean},{str(log_dir)},{str(model_dir)}\n")

    print(f"[{run_name}] DONE | best_cv_ic={best_overall_cv_ic:.6f} test_ic_mean={test_ic_mean:.6f}")


def grid_search() -> None:
    seq_lens = [32, 64, 128]
    lrs = [1e-3, 3e-4]
    wds = [0.0, 1e-4]

    results_csv = Path("results_grid.csv")
    for s in seq_lens:
        for lr in lrs:
            for wd in wds:
                try:
                    _run_once(s, lr, wd, results_csv)
                except Exception as e:
                    print(f"[grid] 组合失败: seq={s}, lr={lr}, wd={wd} | {e}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--grid", action="store_true", help="启用网格搜索")
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    args = parser.parse_args()

    if args.grid:
        grid_search()
        return

    # 单次运行
    seq_len = args.seq_len if args.seq_len is not None else T_IN
    lr = args.lr if args.lr is not None else LR
    wd = args.weight_decay if args.weight_decay is not None else WEIGHT_DECAY
    _run_once(seq_len, lr, wd, Path("results_grid.csv"))


if __name__ == "__main__":
    main()
