"""Sequence models for RUL prediction."""
import torch.nn as nn


class GRUReg(nn.Module):
    """GRU over a window of sensor readings, then a linear layer to predict RUL."""

    def __init__(self, n_features, hidden=64, layers=1, dropout=0.0):
        super().__init__()
        self.gru = nn.GRU(n_features, hidden, num_layers=layers, batch_first=True,
                          dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):                 # x: (batch, window, n_features)
        out, _ = self.gru(x)              # out: (batch, window, hidden)
        return self.head(out[:, -1]).squeeze(-1)   # use the last time step


class LSTMReg(nn.Module):
    """LSTM over a window of sensor readings, then a linear layer to predict RUL."""

    def __init__(self, n_features, hidden=64, layers=1, dropout=0.0):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, num_layers=layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):                 # x: (batch, window, n_features)
        out, _ = self.lstm(x)
        return self.head(out[:, -1]).squeeze(-1)


class CNN1DReg(nn.Module):
    """1D convolutions slide over the 30 time steps and look for local patterns."""

    def __init__(self, n_features, window=30, channels=32, kernel=5, dropout=0.1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(n_features, channels, kernel, padding=kernel // 2), nn.ReLU(),
            nn.Conv1d(channels, channels, kernel, padding=kernel // 2), nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Flatten(), nn.Dropout(dropout),
            nn.Linear(channels * window, 64), nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x):                 # x: (batch, window, n_features)
        z = self.conv(x.transpose(1, 2))  # Conv1d wants (batch, features, window)
        return self.head(z).squeeze(-1)