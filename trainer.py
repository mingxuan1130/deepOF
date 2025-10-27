# trainer.py
from __future__ import annotations
import torch
from torch.cuda.amp import autocast, GradScaler
from typing import Dict, Any, Optional, Tuple
from torch.optim import lr_scheduler

from metrics import ic_pearson

class Trainer:
    def __init__(self,
                 model: torch.nn.Module,
                 optimizer: torch.optim.Optimizer,
                 loss_fn: torch.nn.Module,
                 device: torch.device,
                 amp: bool = True,
                 grad_clip: Optional[float] = 1.0,
                 num_epoch: int = 1,
                 grad_accum_steps: int = 1):
        self.model = model.to(device)
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.device = device
        self.amp = amp
        self.scaler = GradScaler(enabled=amp)
        self.grad_clip = grad_clip
        self.num_epoch = num_epoch
        self.grad_accum_steps = max(1, int(grad_accum_steps))

        self.scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None

    def setup_scheduler(self, train_loader, warmup_ratio: float = 0.1, eta_min: float = 1e-6, start_factor: float = 0.0):
        batches_per_epoch = max(0, len(train_loader))
        total_steps = self.num_epoch * batches_per_epoch
        if total_steps < 4 or batches_per_epoch < 2:
            self.scheduler = None
            return

        warmup_steps = max(2, int(total_steps * warmup_ratio))
        warmup_steps = min(warmup_steps, total_steps - 1)
        cosine_steps = max(1, total_steps - warmup_steps)

        warmup = lr_scheduler.LinearLR(self.optimizer, start_factor=start_factor, end_factor=1.0, total_iters=warmup_steps)
        cosine = lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=cosine_steps, eta_min=eta_min)
        self.scheduler = lr_scheduler.SequentialLR(self.optimizer, schedulers=[warmup, cosine], milestones=[warmup_steps])

    def _move(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        x = batch["x"].to(self.device, non_blocking=True)
        y = batch["y"].to(self.device, non_blocking=True)
        out = {"x": x, "y": y}
        # 可选的时间戳索引
        if "ts_idx" in batch:
            out["ts_idx"] = batch["ts_idx"].to(self.device, non_blocking=True)
        return out

    def train_one_epoch(self, loader) -> Dict[str, Any]:
        self.model.train()
        total_loss, total_ic, total_mse, total_corr = 0.0, 0.0, 0.0, 0.0
        n = 0

        self.optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(loader, start=1):
            batch = self._move(batch)
            x, y = batch["x"], batch["y"]

            with autocast(enabled=self.amp):
                pred = self.model(x)                       # [B, 1]
                mse, corr, loss = self.loss_fn(pred, y)   

            # 梯度累积
            loss_to_scale = loss / self.grad_accum_steps
            self.scaler.scale(loss_to_scale).backward()

            if (step % self.grad_accum_steps) == 0:
                if self.grad_clip is not None:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)
                if self.scheduler is not None:
                    self.scheduler.step()

            B = x.size(0)
            total_loss += float(loss.detach()) * B
            total_ic   += ic_pearson(pred.detach(), y.detach()) * B
            total_mse  += float(mse.detach()) * B
            total_corr += float(corr.detach()) * B
            n          += B

        return {
            "loss": total_loss / max(n, 1),
            "ic":   total_ic   / max(n, 1),
            "mse":  total_mse  / max(n, 1),
            "corr": total_corr / max(n, 1),
        }

    @torch.no_grad()
    def evaluate(self, loader, tail_topq: float = 0.1, tail_by: str = "pred") -> Dict[str, Any]:
        """
        按 timestamp 横截面聚合（去重叠、等权时间平均）：
          - cv_ic  : 每个 timestamp 内 Pearson(pred, target)，再对时间做均值
          - cv_ric : 先 rank，再做 Pearson（等价 Spearman），对时间做均值
          - tail   : 每个 timestamp 内按 pred/rank 选 top/bot，再对时间做均值
        """
        self.model.eval()
        preds, tgts, ts_idx_all = [], [], []
        total_loss, total_mse, total_corr, n = 0.0, 0.0, 0.0, 0

        for batch in loader:
            b = self._move(batch)
            x, y = b["x"], b["y"]
            pred = self.model(x)
            mse, corr, loss = self.loss_fn(pred, y)

            preds.append(pred.detach().view(-1))
            tgts.append(y.detach().view(-1))
            ts_idx_all.append(torch.zeros_like(pred.detach().view(-1), dtype=torch.long))

            B = x.size(0)
            total_loss += float(loss) * B
            total_mse  += float(mse)  * B
            total_corr += float(corr) * B
            n          += B

        if n == 0:
            return {
                "loss": float("nan"), "mse": float("nan"), "corr": float("nan"),
                "cv_ic": float("nan"), "cv_ric": float("nan"),
                "sep_ce": float("nan"), "ce_top": float("nan"), "ce_bot": float("nan"),
                "count_top": 0, "count_bot": 0
            }

        p = torch.cat(preds, dim=0).cpu()
        y = torch.cat(tgts,  dim=0).cpu()
        ts = torch.cat(ts_idx_all, dim=0).cpu().long()

        # ---- 按 timestamp 计算横截面 Pearson & Rank(IC) ----
        unique_ts = torch.unique(ts)
        cs_ic_vals  = []
        cs_ric_vals = []

        for t in unique_ts.tolist():
            mask = (ts == t)
            if mask.sum() < 2:
                continue
            p_t = p[mask]
            y_t = y[mask]

            # Pearson
            p0 = p_t - p_t.mean()
            y0 = y_t - y_t.mean()
            denom = (p0.std(unbiased=False) + 1e-8) * (y0.std(unbiased=False) + 1e-8)
            cs_ic_vals.append(float((p0 * y0).mean() / denom))

            # Rank(IC)=Spearman：对 rank 后做 Pearson
            pr = p_t.argsort().argsort().float()
            yr = y_t.argsort().argsort().float()
            pr0 = pr - pr.mean()
            yr0 = yr - yr.mean()
            denom_r = (pr0.std(unbiased=False) + 1e-8) * (yr0.std(unbiased=False) + 1e-8)
            cs_ric_vals.append(float((pr0 * yr0).mean() / denom_r))

        cv_ic  = float(sum(cs_ic_vals)  / max(1, len(cs_ic_vals)))
        cv_ric = float(sum(cs_ric_vals) / max(1, len(cs_ric_vals)))

        # ---- 横截面尾部：每个 timestamp 内选 top/bot，再等权平均 ----
        topq = float(tail_topq)
        by_pred_rank = (tail_by == "pred" or tail_by == "rank")
        ce_top_vals, ce_bot_vals = [], []
        cnt_top, cnt_bot = 0, 0

        for t in unique_ts.tolist():
            mask = (ts == t)
            m = int(mask.sum())
            if m == 0:
                continue
            p_t = p[mask]
            y_t = y[mask]

            ref = p_t
            if by_pred_rank:
                # 先 rank，再按分位
                ref = p_t.argsort().argsort().float()

            k_top = max(1, int(m * (1.0 - topq)))
            k_bot = max(1, int(m * topq))

            # 用分位避免极端数值
            q_top = torch.quantile(ref, 1.0 - topq)
            q_bot = torch.quantile(ref, topq)

            top_mask = (ref >= q_top)
            bot_mask = (ref <= q_bot)

            if top_mask.any():
                ce_top_vals.append(float(y_t[top_mask].mean()))
                cnt_top += int(top_mask.sum())
            if bot_mask.any():
                ce_bot_vals.append(float(y_t[bot_mask].mean()))
                cnt_bot += int(bot_mask.sum())

        ce_top = float(sum(ce_top_vals) / max(1, len(ce_top_vals))) if ce_top_vals else float("nan")
        ce_bot = float(sum(ce_bot_vals) / max(1, len(ce_bot_vals))) if ce_bot_vals else float("nan")
        sep_ce = (ce_top - ce_bot) if (ce_top_vals and ce_bot_vals) else float("nan")

        return {
            "loss": total_loss / n,
            "mse":  total_mse  / n,
            "corr": total_corr / n,
            "cv_ic":  cv_ic,
            "cv_ric": cv_ric,
            "sep_ce": sep_ce,
            "ce_top": ce_top,
            "ce_bot": ce_bot,
            "count_top": cnt_top,
            "count_bot": cnt_bot,
        }
