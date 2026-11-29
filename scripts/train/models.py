"""Model architectures (DNN, 1-D CNN, CNN-LSTM)."""

from typing import Any, Dict, Type

import torch
import torch.nn as nn
import torch.optim as optim

ACTIVATIONS: Dict[str, Type[nn.Module]] = {"ReLU": nn.ReLU, "LeakyReLU": nn.LeakyReLU, "Tanh": nn.Tanh}
ARCH_OF = {"DNN": "DNN", "CNN": "CNN", "CNN-LSTM": "CNN-LSTM"}


class DNN(nn.Module):
    def __init__(self, input_dim, hidden_layers, hidden_units, activation, output_dim):
        super().__init__()
        layers, in_features = [], input_dim
        for _ in range(hidden_layers):
            layers += [nn.Linear(in_features, hidden_units), activation()]
            in_features = hidden_units
        layers.append(nn.Linear(in_features, output_dim))
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)


def _convs(num_filters: int, num_conv_layers: int) -> nn.ModuleList:
    return nn.ModuleList([
        nn.Conv1d(1 if i == 0 else num_filters, num_filters, kernel_size=3, padding=1)
        for i in range(num_conv_layers)])


class CNN(nn.Module):
    def __init__(self, input_dim, num_filters, fc_units, dropout, num_conv_layers, output_dim):
        super().__init__()
        self.convs = _convs(num_filters, num_conv_layers)
        self.fc = nn.Linear(num_filters * input_dim, fc_units)
        self.output = nn.Linear(fc_units, output_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = x.unsqueeze(1)  # [B, 1, features]
        for conv in self.convs: x = torch.relu(conv(x))
        x = x.reshape(x.size(0), -1)
        return self.output(self.dropout(torch.relu(self.fc(x))))


class CNN_LSTM(nn.Module):
    def __init__(self, input_dim, num_filters, lstm_hidden, num_layers, fc_units, dropout,
                 num_conv_layers, output_dim):
        super().__init__()
        self.convs = _convs(num_filters, num_conv_layers)
        self.lstm = nn.LSTM(num_filters, lstm_hidden, num_layers=num_layers, batch_first=True)
        self.fc = nn.Linear(lstm_hidden, fc_units)
        self.output = nn.Linear(fc_units, output_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = x.unsqueeze(1)
        for conv in self.convs: x = torch.relu(conv(x))
        x, _ = self.lstm(x.permute(0, 2, 1))  # [B, seq=features, channels]
        return self.output(self.dropout(torch.relu(self.fc(x[:, -1, :]))))


def build_model(name: str, params: Dict[str, Any], input_dim: int, output_dim: int) -> nn.Module:
    """Instantiate ``name`` from a hyper-parameter dict (extra keys such as lr/batch_size are ignored)."""
    arch = ARCH_OF.get(name)
    if arch is None:
        raise ValueError(f"Unknown model {name!r}; choose from {sorted(ARCH_OF)}")
    p = params
    if arch == "DNN":
        return DNN(input_dim, p["hidden_layers"], p["hidden_units"], ACTIVATIONS[p["activation"]], output_dim)
    if arch == "CNN":
        return CNN(input_dim, p["num_filters"], p["fc_units"], p["dropout"], p["num_conv_layers"], output_dim)
    return CNN_LSTM(input_dim, p["num_filters"], p["lstm_hidden"], p["num_layers"], p["fc_units"],
                    p["dropout"], p["num_conv_layers"], output_dim)


def build_optimizer(model: nn.Module, name: str, lr: float) -> optim.Optimizer:
    opts = {"Adam": optim.Adam, "SGD": optim.SGD, "RMSprop": optim.RMSprop}
    if name not in opts: raise ValueError(f"Unknown optimizer {name!r}; choose from {sorted(opts)}")
    return opts[name](model.parameters(), lr=lr)