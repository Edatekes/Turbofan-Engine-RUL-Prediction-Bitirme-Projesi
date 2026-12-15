from torch import nn
from torch.nn import functional as F


class GRURegressor(nn.Module):
    def __init__(self, n_features, recipe):
        super().__init__()
        width = recipe["width"]
        self.dropout = nn.Dropout(recipe["dropout"])
        self.recurrent = nn.GRU(n_features, width, batch_first=True)
        self.head = nn.Linear(width, 1)

    def forward(self, x):
        _, hidden = self.recurrent(x)
        return F.softplus(self.head(self.dropout(hidden[-1])).squeeze(-1))


def optimizer_groups(model, decay):
    return [
        {"params": [p for p in model.parameters() if p.ndim >= 2], "weight_decay": decay},
        {"params": [p for p in model.parameters() if p.ndim < 2], "weight_decay": 0.0},
    ]
