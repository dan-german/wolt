import torch
from torch import nn
from torch.nn import functional as F
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tagger.data import BIOS  # noqa: E402


class Tagger(nn.Module):
    def __init__(
        self,
        vocab_n: int,
        label_n=len(BIOS),
        word_dim=8,
        hidden=64,
        dropout=0.3,
        window=5,
    ):
        super().__init__()
        self.window = window
        self.word_embedding = nn.Embedding(vocab_n, word_dim,
                                           padding_idx=0)
        self.fc = nn.Linear(word_dim * (window * 2 + 1), hidden)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, label_n)

    def forward(self, word_ids):
        x = self.word_embedding(word_ids)
        padded = F.pad(x, (0, 0, self.window, self.window))
        windows = [
            padded[:, index:index + x.size(1)]
            for index in range(self.window * 2 + 1)
        ]
        x = torch.cat(windows, dim=-1)
        x = F.relu(self.fc(x))
        x = self.dropout(x)
        return self.head(x)