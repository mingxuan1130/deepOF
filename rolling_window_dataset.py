from __future__ import annotations
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict

from pandas.core.series import Dtype
import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np


# ========= 滑窗构造 =========
def build_windows_unfold(X: torch.Tensor,
                         y: torch.Tensor,
                         T_in: int,
                         gap: int,
                         T_out: int,
                         step: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    X: [T, F], y: [T, Ty] or [T]
    返回:
      Xw: [N, T_in, F]
      yw: [N, T_out] or [N, T_out, Ty]
      starts: [N]
    """
    assert X.dim() == 2, "X must be [T, F]"
    if y.dim() == 1:
        y = y.unsqueeze(-1)
    T = X.shape[0]
    max_start = T - (T_in + gap + T_out)
    if max_start < 0:
        return None, None, None

    starts = torch.arange(0, max_start + 1, step)
    idx_x = starts.unsqueeze(1) + torch.arange(T_in).unsqueeze(0)                    # [N, T_in]
    idx_y = (starts + T_in + gap).unsqueeze(1) + torch.arange(T_out).unsqueeze(0)    # [N, T_out]

    Xw = X[idx_x]         # [N, T_in, F]
    yw = y[idx_y]         # [N, T_out, Ty]
    if y.shape[1] == 1:
        yw = yw.squeeze(-1)  # [N, T_out]
    return Xw, yw, starts


@dataclass
class WindowSpec:
    """一个 rolling window 内部的 train/cv/test 长度（按“行数/样本数”计）和滑动步长。"""
    train_len: int
    cv_len: int
    test_len: int
    stride: int  # 窗口在整体序列上的滚动步长（按行数/样本数）


def make_rolling_slices_indexed(T_total: int,
                                spec: WindowSpec) -> List[Tuple[slice, slice, slice]]:
    """
    生成若干 (train_slice, cv_slice, test_slice)，允许 cv_len 或 test_len 为 0。
    """
    assert spec.train_len >= 1, "train_len 必须 > 0"
    assert spec.cv_len >= 0 and spec.test_len >= 0
    win_total = spec.train_len + spec.cv_len + spec.test_len
    assert win_total >= 1, "窗口总长度必须 > 0"
    splits = []
    start = 0
    while start + win_total <= T_total:
        tr = slice(start, start + spec.train_len)
        cv = slice(start + spec.train_len, start + spec.train_len + spec.cv_len) if spec.cv_len > 0 else slice(0, 0)
        te = slice(start + spec.train_len + spec.cv_len, start + win_total) if spec.test_len > 0 else slice(0, 0)
        splits.append((tr, cv, te))
        start += spec.stride
    return splits


# ========= Dataset / DataLoader =========
class RollingWindowDataset(Dataset):
    """
    针对单个连续时间段的数据
    - 若传入 feature_cols，则严格使用；否则自动找以 'F_' 开头的特征列。
    - 标签列固定 'target'。
    - 通过 build_windows_unfold 生成 [N, T_in, F] / [N, T_out]。
    - step 控制样本产生频率（固定采样频率下可视作预测间隔）。
    """
    def __init__(self,
                 df: pd.DataFrame,
                 T_in: int,
                 gap: int,
                 T_out: int,
                 step: int,
                 feature_cols: Optional[List[str]] = None,
                 target_col: str = "target",
                 time_col: str = "ts",
                 dropna_windows: bool = True,
                 device: torch.device = torch.device("cpu"),
                 dtype: torch.dtype = torch.float32):
        super().__init__()
        assert target_col in df.columns, f"缺少标签列 '{target_col}'"
        self.time_index = pd.Index(df[time_col] if time_col in df.columns else df.index)

        if feature_cols is None:
            feature_cols = [c for c in df.columns if c.startswith("F_")]
            assert len(feature_cols) > 0, "未传 feature_cols 且未找到 'F_' 特征列"
        else:
            for c in feature_cols:
                assert c in df.columns, f"feature 列 '{c}' 不在 DataFrame 中"

        X_np = df[feature_cols].to_numpy(dtype=np.float32)
        y_np = df[target_col].to_numpy(dtype=np.float32).reshape(-1, 1)

        X = torch.from_numpy(X_np)
        y = torch.from_numpy(y_np)

        Xw, yw, starts = build_windows_unfold(X, y, T_in, gap, T_out, step)
        if Xw is None:
            self.Xw = torch.empty((0, T_in, X.shape[1]), dtype=dtype)
            self.yw = torch.empty((0, T_out), dtype=dtype, device=device) 
            self.starts = torch.empty((0,), dtype=torch.long)
            self.times = []
        else:
            if dropna_windows:
                # Xw: [N, T_in, F] -> [N, T_in*F] 后再 any(dim=1)
                mask_x = ~torch.isnan(Xw).reshape(Xw.size(0), -1).any(dim=1)
                # yw 可能是 [N, T_out] 或 [N, T_out, Ty]
                if yw.ndim == 3:
                    mask_y = ~torch.isnan(yw).reshape(yw.size(0), -1).any(dim=1)
                else:  # [N, T_out]
                    mask_y = ~torch.isnan(yw).any(dim=1)
                mask = mask_x & mask_y
                Xw, yw, starts = Xw[mask], yw[mask], starts[mask]

            self.Xw = Xw.to(device=device, dtype=dtype)
            self.yw = yw.to(device=device, dtype=dtype)
            self.starts = starts.to(device=device)
            ts = pd.to_datetime(self.time_index[self.starts.numpy()])
            self.times = torch.from_numpy(ts.view('int64'))

        self.feature_cols = feature_cols
        self.target_col = target_col
        self.T_in, self.gap, self.T_out, self.step = T_in, gap, T_out, step

    def __len__(self):
        return self.Xw.shape[0]

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {"x": self.Xw[idx], "y": self.yw[idx], "t0": self.times[idx]}


def make_loader(dataset: Dataset,
                batch_size: int,
                shuffle: bool,
                num_workers: int = 4,
                pin_memory: bool = True) -> DataLoader:
    return DataLoader(dataset,
                      batch_size=batch_size,
                      shuffle=shuffle,
                      num_workers=num_workers,
                      pin_memory=pin_memory)


# ========= 在“训练集部分”上生成多个 rolling windows =========
def generate_training_windows(df_train_part: pd.DataFrame,
                              spec: WindowSpec,
                              *,
                              keep_tail: bool = False) -> List[Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]]:
    """
    返回若干 (train_df, cv_df, test_df)。允许 cv 或 test 为“空窗口”（len==0）。
    """
    T = len(df_train_part)
    splits = make_rolling_slices_indexed(T, spec)
    out = []
    for tr, cv, te in splits:
        tr_df = df_train_part.iloc[tr]
        cv_df = df_train_part.iloc[cv] if (cv.stop - cv.start) > 0 else df_train_part.iloc[0:0]
        te_df = df_train_part.iloc[te] if (te.stop - te.start) > 0 else df_train_part.iloc[0:0]
        out.append((tr_df, cv_df, te_df))

    if keep_tail and (len(splits) == 0) and T > 0:
        train_len = min(spec.train_len, T)
        cv_len = min(spec.cv_len, max(0, T - train_len))
        test_len = min(spec.test_len, max(0, T - train_len - cv_len))
        tr = slice(0, train_len)
        cv = slice(train_len, train_len + cv_len) if cv_len > 0 else slice(0, 0)
        te = slice(train_len + cv_len, train_len + cv_len + test_len) if test_len > 0 else slice(0, 0)
        tr_df = df_train_part.iloc[tr]
        cv_df = df_train_part.iloc[cv] if cv_len > 0 else df_train_part.iloc[0:0]
        te_df = df_train_part.iloc[te] if test_len > 0 else df_train_part.iloc[0:0]
        out.append((tr_df, cv_df, te_df))

    return out

