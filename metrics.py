from __future__ import annotations
import torch
import pandas as pd


@torch.no_grad()
def ic_pearson(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> float:
    """
    计算 batch 内 Pearson IC（越高越好）
    """
    p = pred.view(pred.size(0), -1).squeeze(-1)
    y = target.view(target.size(0), -1).squeeze(-1)
    p = p - p.mean()
    y = y - y.mean()
    denom = (p.std(unbiased=False) + eps) * (y.std(unbiased=False) + eps)
    return float((p * y).mean() / denom)

@torch.no_grad()
def tail_metrics(pred: torch.Tensor,
                 target: torch.Tensor,
                 topq: float = 0.1,
                 by: str = "pred") -> dict:
    """
    评估“极端区间”的条件表现。
    - by='pred'：以预测值分位选尾部
    - by='target'：以真实值分位选尾部
    输出：
      - ic_top / ic_bot：上下尾部区间的 Pearson
      - ce_top / ce_bot：上下尾部区间的 E[target]
      - sep_ce：E[target | top] - E[target | bottom]
    """
    p = pred.view(pred.size(0), -1).squeeze(-1).detach().cpu()
    y = target.view(target.size(0), -1).squeeze(-1).detach().cpu()

    ref = p if by == "pred" else y
    q_top = torch.quantile(ref, 1.0 - topq)
    q_bot = torch.quantile(ref, topq)

    top_mask = ref >= q_top
    bot_mask = ref <= q_bot

    def _ic(a, b):
        a = a - a.mean()
        b = b - b.mean()
        denom = (a.std(unbiased=False) + 1e-8) * (b.std(unbiased=False) + 1e-8)
        return float((a * b).mean() / denom)

    ic_top = _ic(p[top_mask], y[top_mask]) if top_mask.any() else float("nan")
    ic_bot = _ic(p[bot_mask], y[bot_mask]) if bot_mask.any() else float("nan")

    ce_top = float(y[top_mask].mean()) if top_mask.any() else float("nan")
    ce_bot = float(y[bot_mask].mean()) if bot_mask.any() else float("nan")

    return {
        "ic_top": ic_top,
        "ic_bot": ic_bot,
        "ce_top": ce_top,
        "ce_bot": ce_bot,
        "sep_ce": (ce_top - ce_bot) if (top_mask.any() and bot_mask.any()) else float("nan"),
        "count_top": int(top_mask.sum()),
        "count_bot": int(bot_mask.sum()),
    }

# -----------------------------------------
# 按 timestamp 横截面聚合（去重叠）
# -----------------------------------------
@torch.no_grad()
def _cs_zscore_(x: torch.Tensor, idx: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    对每个 timestamp 分组做横截面 z-score（原地返回新张量）。
    x: [N], idx: [N] 的整型分组（timestamp 编号）
    """
    x = x.clone()
    for t in torch.unique(idx):
        m = (idx == t)
        if m.sum() < 2:
            continue
        xm = x[m]
        mu = xm.mean()
        sd = xm.std(unbiased=False)
        if sd < eps:
            sd = torch.tensor(1.0, device=x.device, dtype=x.dtype)
        x[m] = (xm - mu) / sd
    return x

@torch.no_grad()
def _pearson(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-8) -> float:
    a = a - a.mean()
    b = b - b.mean()
    denom = (a.std(unbiased=False) + eps) * (b.std(unbiased=False) + eps)
    return float((a * b).mean() / denom)

@torch.no_grad()
def _spearman(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-8) -> float:
    """
    用秩（argsort().argsort()）后再做 Pearson，等价于 Spearman。
    """
    ar = a.argsort().argsort().float()
    br = b.argsort().argsort().float()
    return _pearson(ar, br, eps=eps)

@torch.no_grad()
def ic_cs_by_timestamp(pred: torch.Tensor,
                       target: torch.Tensor,
                       ts_idx: torch.Tensor,
                       zscore: bool = True) -> dict:
    """
    横截面 Pearson-IC：对每个 timestamp 先横截面 z-score，
    再按 timestamp 算一次 IC，最后等权平均（避免重复/样本不均）。
    返回 {'ic_mean', 'ic_std', 'n_ts'}
    """
    p = pred.view(pred.size(0), -1).squeeze(-1)
    y = target.view(target.size(0), -1).squeeze(-1)
    idx = ts_idx.view(-1).to(p.device)

    if zscore:
        p = _cs_zscore_(p, idx)
        y = _cs_zscore_(y, idx)

    ics = []
    for t in torch.unique(idx):
        m = (idx == t)
        if m.sum() >= 2:
            ics.append(_pearson(p[m], y[m]))
    if len(ics) == 0:
        return {"ic_mean": float("nan"), "ic_std": float("nan"), "n_ts": 0}
    ics_t = torch.tensor(ics, dtype=p.dtype, device=p.device)
    return {"ic_mean": float(ics_t.mean().item()),
            "ic_std": float(ics_t.std(unbiased=False).item()),
            "n_ts": len(ics)}

@torch.no_grad()
def rank_ic_cs_by_timestamp(pred: torch.Tensor,
                            target: torch.Tensor,
                            ts_idx: torch.Tensor,
                            zscore: bool = True) -> dict:
    """
    横截面 Rank-IC（Spearman）：同上，但先转秩。
    返回 {'ric_mean', 'ric_std', 'n_ts'}
    """
    p = pred.view(pred.size(0), -1).squeeze(-1)
    y = target.view(target.size(0), -1).squeeze(-1)
    idx = ts_idx.view(-1).to(p.device)

    if zscore:
        p = _cs_zscore_(p, idx)
        y = _cs_zscore_(y, idx)

    rics = []
    for t in torch.unique(idx):
        m = (idx == t)
        if m.sum() >= 2:
            rics.append(_spearman(p[m], y[m]))
    if len(rics) == 0:
        return {"ric_mean": float("nan"), "ric_std": float("nan"), "n_ts": 0}
    rics_t = torch.tensor(rics, dtype=p.dtype, device=p.device)
    return {"ric_mean": float(rics_t.mean().item()),
            "ric_std": float(rics_t.std(unbiased=False).item()),
            "n_ts": len(rics)}

@torch.no_grad()
def tail_metrics_cs(pred: torch.Tensor,
                    target: torch.Tensor,
                    ts_idx: torch.Tensor,
                    topq: float = 0.1,
                    by: str = "pred",
                    zscore: bool = True) -> dict:
    """
    “尾部分组”指标（按 timestamp 横截面，最后对 timestamp 等权平均）。
    - 每个 timestamp 内：可选 zscore，按分位取 top/bottom，算 ic/ce
    - 最终对各 timestamp 的度量等权平均，避免样本不均权重偏置
    返回均值与计数（有效 timestamp 数）
    """
    p = pred.view(pred.size(0), -1).squeeze(-1)
    y = target.view(target.size(0), -1).squeeze(-1)
    idx = ts_idx.view(-1).to(p.device)

    if zscore:
        p = _cs_zscore_(p, idx)
        y = _cs_zscore_(y, idx)

    ic_top_list, ic_bot_list = [], []
    ce_top_list, ce_bot_list = [], []
    n_top, n_bot, n_eff = 0, 0, 0

    for t in torch.unique(idx):
        m = (idx == t)
        if m.sum() < 3:
            continue
        n_eff += 1

        pt = p[m]
        yt = y[m]
        ref = pt if by == "pred" else yt

        q_top = torch.quantile(ref, 1.0 - topq)
        q_bot = torch.quantile(ref, topq)

        top_mask = ref >= q_top
        bot_mask = ref <= q_bot

        if top_mask.any():
            ic_top_list.append(_pearson(pt[top_mask], yt[top_mask]))
            ce_top_list.append(float(yt[top_mask].mean().item()))
            n_top += int(top_mask.sum().item())
        if bot_mask.any():
            ic_bot_list.append(_pearson(pt[bot_mask], yt[bot_mask]))
            ce_bot_list.append(float(yt[bot_mask].mean().item()))
            n_bot += int(bot_mask.sum().item())

    def _m(v): 
        return float(torch.tensor(v).mean().item()) if len(v) else float("nan")

    ce_top_mean = _m(ce_top_list)
    ce_bot_mean = _m(ce_bot_list)

    return {
        "ic_top": _m(ic_top_list),
        "ic_bot": _m(ic_bot_list),
        "ce_top": ce_top_mean,
        "ce_bot": ce_bot_mean,
        "sep_ce": (ce_top_mean - ce_bot_mean) if (len(ce_top_list) and len(ce_bot_list)) else float("nan"),
        "count_top": n_top,
        "count_bot": n_bot,
        "n_ts": n_eff,
    }
