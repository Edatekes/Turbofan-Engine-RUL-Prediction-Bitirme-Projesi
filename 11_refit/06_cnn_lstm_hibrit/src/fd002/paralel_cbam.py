"""Approved hybrid models: only first CNN convolution has ReLU."""

import torch
from common import SENSORS
from torch import nn
from torch.nn import functional as F

FAMILY = "paralel_cbam"
ARCHS = [FAMILY]


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv1d(len(SENSORS), 16, 5)
        self.conv2 = nn.Conv1d(16, 32, 3)

    def forward(self, x):
        x = F.relu(self.conv1(F.pad(x, (4, 0))))
        return self.conv2(F.pad(x, (2, 0)))


class FRM(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.mlp = nn.Sequential(
            nn.Linear(d, d // 4), nn.ReLU(), nn.Linear(d // 4, d), nn.Sigmoid()
        )

    def forward(self, x):
        return x * self.mlp(self.pool(x).squeeze(-1)).unsqueeze(-1)


class CBAM(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(32, 8, bias=False), nn.ReLU(), nn.Linear(8, 32, bias=False)
        )
        self.temporal = nn.Conv1d(2, 1, 3, padding=1, bias=False)

    def forward(self, x):
        x = x * torch.sigmoid(self.mlp(x.mean(-1)) + self.mlp(x.amax(-1))).unsqueeze(-1)
        return x * torch.sigmoid(
            self.temporal(torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], 1))
        )


class Model(nn.Module):
    def __init__(self, recipe):
        super().__init__()
        h = recipe["hidden"]
        self.cnn = CNN()
        self.lstm = nn.LSTM(
            32 if FAMILY == "sirali" else len(SENSORS),
            h,
            batch_first=True,
            num_layers=1,
            bidirectional=False,
            dropout=0.0,
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.flatten = nn.Flatten(start_dim=1)
        self.dropout = nn.Dropout(0.3)
        self.head = nn.Linear(h if FAMILY == "sirali" else 32 + h, 1)
        # Extra blocks do not shift shared branch/head initialization or dropout RNG.
        with torch.random.fork_rng(devices=[]):
            self.frm = FRM(32 + h) if FAMILY == "paralel_frm" else nn.Identity()
            self.cbam = CBAM() if FAMILY == "paralel_cbam" else nn.Identity()

    def forward(self, x):
        assert x.ndim == 3 and tuple(x.shape[1:]) == (40, len(SENSORS))
        c = self.cnn(x.transpose(1, 2))
        if FAMILY == "sirali":
            _, (h, _) = self.lstm(c.transpose(1, 2))
            z = h[-1]
        else:
            l, _ = self.lstm(x)
            z = torch.cat([self.cbam(c), l.transpose(1, 2)], dim=1)
            z = self.flatten(self.pool(self.frm(z)))
        return self.head(self.dropout(z)).squeeze(-1)


def optimizer(model, recipe):
    return torch.optim.Adagrad(
        model.parameters(),
        lr=recipe["lr"],
        weight_decay=recipe["weight_decay"],
        lr_decay=0.0,
        initial_accumulator_value=0.1,
        eps=1e-7,
    )
