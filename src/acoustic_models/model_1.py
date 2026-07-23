import torch
import torch.nn as nn

class AcousticModel1(nn.Module):
    """Simple CNN-LSTM Acoustic Model"""
    def __init__(self, n_mels=80, num_classes=30):
        super().__init__()
        self.conv = nn.Conv1d(n_mels, 128, kernel_size=3, padding=1)
        self.lstm = nn.LSTM(128, 256, num_layers=2, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        # x shape: (batch, n_mels, time)
        x = torch.relu(self.conv(x))
        x = x.transpose(1, 2)  # (batch, time, channels)
        out, _ = self.lstm(x)
        logits = self.fc(out)
        return logits


class AcousticModel2(nn.Module):
    """Alternative Deep Acoustic Model"""
    def __init__(self, n_mels=80, num_classes=30):
        super().__init__()
        self.fc_in = nn.Linear(n_mels, 256)
        self.gru = nn.GRU(256, 256, num_layers=3, batch_first=True, bidirectional=True)
        self.fc_out = nn.Linear(512, num_classes)

    def forward(self, x):
        x = x.transpose(1, 2)
        x = torch.relu(self.fc_in(x))
        out, _ = self.gru(x)
        logits = self.fc_out(out)
        return logits