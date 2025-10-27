import torch
import torch.nn as nn

class CorrMSELoss(nn.Module):
    """
    loss = alpha * MSE + (1 - alpha) * (1 - PearsonCorr)
    说明：PearsonCorr 取 batch 内样本计算。
    """
    def __init__(self, alpha: float = 0.1, eps: float = 1e-8):
        super().__init__()
        self.alpha = alpha
        self.eps = eps
        self.mse = nn.MSELoss()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # 形状对齐到 [N]
        pred = pred.view(pred.size(0), -1).squeeze(-1)
        target = target.view(target.size(0), -1).squeeze(-1)

        mse = self.mse(pred, target)

        pred_c = pred - pred.mean(dim=0, keepdim=True)
        tgt_c  = target - target.mean(dim=0, keepdim=True)
        cov = (pred_c * tgt_c).mean(dim=0)
        std_pred = pred_c.std(dim=0) + self.eps
        std_tgt  = tgt_c.std(dim=0) + self.eps
        corr = cov / (std_pred * std_tgt)

        # corr 可能是标量或小向量（当 T_out>1），这里取均值
        corr = corr.mean()
        loss = self.alpha * mse + (1.0 - self.alpha) * (1.0 - corr)
        return mse, corr, loss
