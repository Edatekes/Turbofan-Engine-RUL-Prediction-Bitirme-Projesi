"""Four CNN readouts, without LSTM. Input B,T=40,F=len(SENSORS)."""

import torch
from common import SENSORS
from torch import nn
from torch.nn import functional as F

ARCHS = [
    "cnn_flatten",
    "cnn_self_attention_flatten",
    "cnn_self_attention_pooling",
    "cnn_self_attention_last",
]


class Model(nn.Module):
    def __init__(self, architecture):
        super().__init__()
        if architecture not in ARCHS:
            raise ValueError(architecture)
        self.architecture = architecture
        self.convs = nn.ModuleList(
            [nn.Conv1d(len(SENSORS), 16, 5), nn.Conv1d(16, 16, 3), nn.Conv1d(16, 16, 3)]
        )
        # Create common head before attention so matched seeds give matched CNN
        # initialization; flatten models also have matching initial dense weights.
        self.dense = nn.Linear(16 if architecture in ARCHS[2:] else 640, 16)
        self.dropout = nn.Dropout(0.2)
        self.output = nn.Linear(16, 1)
        if architecture != ARCHS[0]:
            self.attention = nn.MultiheadAttention(16, 2, dropout=0.0, batch_first=True)
            self.norm = nn.LayerNorm(16, eps=1e-5)
        if architecture == ARCHS[2]:
            self.pool_score = nn.Linear(16, 1)

    def features(self, x):
        if x.ndim != 3 or tuple(x.shape[1:]) != (40, len(SENSORS)):
            raise ValueError("Expected (batch,40,len(SENSORS))")
        z = x.transpose(1, 2)
        for conv in self.convs:
            z = torch.relu(conv(F.pad(z, (conv.kernel_size[0] - 1, 0))))
        z = z.transpose(1, 2)  # B,40,16
        if self.architecture != ARCHS[0]:
            # Explicit attention weights path is deterministic on CPU.
            a, _ = self.attention(z, z, z, need_weights=True)
            z = self.norm(z + a)
        return z

    def forward(self, x, return_pool_weights=False):
        z = self.features(x)
        alpha = None
        if self.architecture == ARCHS[2]:
            alpha = torch.softmax(self.pool_score(z).squeeze(-1), dim=1)
            z = (z * alpha.unsqueeze(-1)).sum(dim=1)
        elif self.architecture == ARCHS[3]:
            z = z[:, -1, :]
        else:
            z = z.reshape(len(z), 640)
        out = self.output(self.dropout(torch.relu(self.dense(z)))).squeeze(-1)
        return (out, alpha) if return_pool_weights else out


def optimizer(model, lr):
    decay = [p for p in model.parameters() if p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.ndim < 2]
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.001}, {"params": no_decay, "weight_decay": 0.0}],
        lr=lr,
        betas=(0.9, 0.999),
        eps=1e-8,
    )
