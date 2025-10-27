# -*- coding: utf-8 -*-
# models/cnn_inception_lstm.py
from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class CNNInceptionLSTM(nn.Module):
    """
    PyTorch 版的 CNN + Inception + LSTM 回归模型
    输入:  x 形状 [B, T, F]
    输出:  y 形状 [B, 1]
    """
    def __init__(self, T: int, n_features: int, lstm_units: int = 64, bn_momentum_keras: float = 0.6):
        super().__init__()
        self.T = T
        self.n_features = n_features
        self.lstm_units = lstm_units

        # Keras 的 BatchNorm(momentum=0.6) ≈ PyTorch momentum=1-0.6=0.4
        bn_momentum = 1.0 - bn_momentum_keras

        # ---- CNN block 1 ----
        # Conv over feature axis: (1, 2) stride (1, 2)  -> 宽度减半
        self.conv_feat_1 = nn.Conv2d(1, 32, kernel_size=(1, 2), stride=(1, 2), padding=0)
        self.act1 = nn.LeakyReLU(0.01, inplace=True)

        # 时间卷积 (4,1) with "same" padding -> pad=(2,0)
        self.conv_time_1a = nn.Conv2d(32, 32, kernel_size=(4, 1), padding=(2, 0))
        self.conv_time_1b = nn.Conv2d(32, 32, kernel_size=(4, 1), padding=(2, 0))
        self.act2 = nn.LeakyReLU(0.01, inplace=True)
        self.act3 = nn.LeakyReLU(0.01, inplace=True)
        self.bn1 = nn.BatchNorm2d(32, momentum=bn_momentum)

        # ---- CNN block 2 ----
        # 计算 conv_feat_2 的 kernel 宽度：等于当前特征宽度 = floor(n_features/2)
        current_width = max(1, n_features // 2)
        self.conv_feat_2 = nn.Conv2d(32, 32, kernel_size=(1, current_width), padding=0)
        self.act4 = nn.LeakyReLU(0.01, inplace=True)

        self.conv_time_2a = nn.Conv2d(32, 32, kernel_size=(4, 1), padding=(2, 0))
        self.conv_time_2b = nn.Conv2d(32, 32, kernel_size=(4, 1), padding=(2, 0))
        self.act5 = nn.LeakyReLU(0.01, inplace=True)
        self.act6 = nn.LeakyReLU(0.01, inplace=True)
        self.bn2 = nn.BatchNorm2d(32, momentum=bn_momentum)

        # ---- Inception block（3 个分支，最后在 channel 维拼接）----
        # branch 1: 1x1 -> 3x1
        self.in1_1x1 = nn.Conv2d(32, 64, kernel_size=(1, 1), padding=0)
        self.in1_3x1 = nn.Conv2d(64, 64, kernel_size=(3, 1), padding=(1, 0))
        self.in1_bn = nn.BatchNorm2d(64, momentum=bn_momentum)

        # branch 2: 1x1 -> 5x1
        self.in2_1x1 = nn.Conv2d(32, 64, kernel_size=(1, 1), padding=0)
        self.in2_5x1 = nn.Conv2d(64, 64, kernel_size=(5, 1), padding=(2, 0))
        self.in2_bn = nn.BatchNorm2d(64, momentum=bn_momentum)

        # branch 3: MaxPool(3x1, stride=1, same) -> 1x1
        self.pool3 = nn.MaxPool2d(kernel_size=(3, 1), stride=(1, 1), padding=(1, 0))
        self.in3_1x1 = nn.Conv2d(32, 64, kernel_size=(1, 1), padding=0)
        self.in3_bn = nn.BatchNorm2d(64, momentum=bn_momentum)

        # ---- LSTM ----
        # Inception 输出通道数: 64 * 3 = 192；宽度已被压成 1；时间维仍为 T
        self.lstm = nn.LSTM(input_size=192, hidden_size=lstm_units, batch_first=True)
        self.dropout = nn.Dropout(p=0.2)

        # ---- 输出 ----
        self.fc = nn.Linear(lstm_units, 1)

        # 初始化
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, a=0.01, mode='fan_out', nonlinearity='leaky_relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, T, F]
        return: [B, 1]
        """
        # -> [B, 1, T, F]
        x = x.unsqueeze(1)

        # CNN block 1
        x = self.act1(self.conv_feat_1(x))
        x = self.act2(self.conv_time_1a(x))
        x = self.act3(self.conv_time_1b(x))
        x = self.bn1(x)

        # CNN block 2
        x = self.act4(self.conv_feat_2(x))   # 压扁特征宽度到 1
        x = self.act5(self.conv_time_2a(x))
        x = self.act6(self.conv_time_2b(x))
        x = self.bn2(x)                      # [B, 32, T, 1]

        # Inception branches（沿时间维卷积，不改变 T；宽度保持为 1）
        b1 = F.leaky_relu(self.in1_1x1(x), negative_slope=0.01, inplace=True)
        b1 = F.leaky_relu(self.in1_3x1(b1), negative_slope=0.01, inplace=True)
        b1 = self.in1_bn(b1)

        b2 = F.leaky_relu(self.in2_1x1(x), negative_slope=0.01, inplace=True)
        b2 = F.leaky_relu(self.in2_5x1(b2), negative_slope=0.01, inplace=True)
        b2 = self.in2_bn(b2)

        b3 = self.pool3(x)
        b3 = F.leaky_relu(self.in3_1x1(b3), negative_slope=0.01, inplace=True)
        b3 = self.in3_bn(b3)

        x = torch.cat([b1, b2, b3], dim=1)   # [B, 192, T, 1]

        # -> LSTM: [B, T, 192]
        x = x.squeeze(-1).permute(0, 2, 1)

        # LSTM + Dropout
        x, _ = self.lstm(x)                  # [B, T, lstm_units]
        x = x[:, -1, :]                      # 取最后时刻（与 Keras LSTM 默认 return_sequences=False 对齐）
        x = self.dropout(x)

        # 回归输出
        out = self.fc(x)                     # [B, 1]
        return out


def build_model(T: int, n_features: int, lstm_units: int = 64, device: torch.device = torch.device("cpu")) -> CNNInceptionLSTM:
    """
    创建并放到 device。loss/optimizer 在训练脚本里定义。
    """
    model = CNNInceptionLSTM(T=T, n_features=n_features, lstm_units=lstm_units)
    return model.to(device)
