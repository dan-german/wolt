import argparse
import json
import random
import sys
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tagger.data import BIOS, Datapoint  # noqa: E402
from tagger.model import Tagger  # noqa: E402


ROOT = Path(__file__).resolve().parent
PAD_VAL = -1


class TaggerDataset(Dataset):
    def __init__(
        self,
        datapoints: list[Datapoint],
        word2id: dict[str, int],
        bio_map: dict[str, int],
        word_dropout: float,
        rng: random.Random | None = None,
    ):
        self.datapoints = datapoints
        self.word2id = word2id
        self.word_dropout = word_dropout
        self.bio2id = bio_map
        self.rng = rng or random.Random()

    def __len__(self) -> int:
        return len(self.datapoints)

    def __getitem__(self, i: int) -> tuple[Tensor, Tensor]:
        datapoint = self.datapoints[i]
        word_ids, labels = [], []
        for tok, bio in zip(datapoint.tokens, datapoint.label):
            word_id = encode(tok, self.word2id)
            if bio != "O" and self.rng.random() < self.word_dropout:
                word_id = self.word2id["<unk>"]
            word_ids.append(word_id)
            labels.append(self.bio2id[bio])
        return torch.tensor(word_ids), torch.tensor(labels)


def encode(word: str, word2id: dict[str, int]) -> int:
    return word2id.get(word.lower(), word2id["<unk>"])


def build_word2id(datapoints: list[Datapoint]) -> dict[str, int]:
    word2id = {"<pad>": 0, "<unk>": 1}
    tokens = (tok.lower() for d in datapoints for tok in d.tokens)
    for token in tokens:
        word2id.setdefault(token, len(word2id))
    return word2id


def load_datapoints() -> list[Datapoint]:
    with (ROOT / "data.jsonl").open(encoding="utf-8") as f:
        return [Datapoint.from_dict(json.loads(line)) for line in f]


def train_test_split(
    datapoints: list[Datapoint],
    test_size: float = 0.2,
) -> tuple[list[Datapoint], list[Datapoint]]:
    split_idx = int(len(datapoints) * (1 - test_size))
    return datapoints[:split_idx], datapoints[split_idx:]


def collate(batch: list[tuple[Tensor, Tensor]]) -> tuple[Tensor, Tensor]:
    """pad a batch to its longest sequence (word ids 0, labels PAD_VAL)"""
    word_ids = pad_sequence([w for w, _ in batch],
                            batch_first=True, padding_value=0).long()
    bio_ids = pad_sequence([b for _, b in batch],
                           batch_first=True, padding_value=PAD_VAL).long()
    return word_ids, bio_ids


def token_accuracy(model, dataset: Dataset) -> float:
    model.eval()
    correct = 0
    total = 0
    loader = DataLoader(dataset, batch_size=32, collate_fn=collate)
    with torch.no_grad():
        for word_ids, tags in loader:
            logits = model(word_ids)
            pred = logits.argmax(dim=-1)
            mask = tags != PAD_VAL
            correct += (pred[mask] == tags[mask]).sum().item()
            total += mask.sum().item()
    return correct / max(total, 1)


def train(word_dropout: float = 0.0, epochs: int = 20, save=False) -> tuple[Tagger, dict]:
    train_data, test_data = train_test_split(load_datapoints())
    word2id = build_word2id(train_data)
    bio2id = {label: i for i, label in enumerate(BIOS)}
    train_dataset = TaggerDataset(
        train_data, word2id, bio2id, word_dropout=word_dropout)
    test_dataset = TaggerDataset(
        test_data, word2id, bio2id, word_dropout=0.0)

    model = Tagger(len(word2id), len(bio2id))
    optim = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss(ignore_index=PAD_VAL)
    loader = DataLoader(train_dataset, batch_size=32, collate_fn=collate)

    print(
        f"vocab: {len(word2id)} train: {len(train_data)} test: {len(test_data)}")

    for e in range(epochs):
        model.train()
        for sentences, labels in loader:
            logits = model(sentences)
            loss = loss_fn(logits.reshape(-1, len(BIOS)), labels.reshape(-1))
            optim.zero_grad()
            loss.backward()
            optim.step()

        print(f"EPOCH: {e}, ACC: {token_accuracy(model, test_dataset):0.4f}")

    if save:
        Path(ROOT / "model").mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), ROOT / "model/model.pt")
        (ROOT / "model/word2id.json").write_text(json.dumps(word2id), encoding="utf-8")
        (ROOT / "model/labels.json").write_text(json.dumps(BIOS), encoding="utf-8")

    return model, word2id


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--word-dropout", type=float, default=0.2)
    args = parser.parse_args()
    train(word_dropout=args.word_dropout, epochs=args.epochs, save=True)


if __name__ == "__main__":
    main()
