import json
import sys

from functools import lru_cache
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.analyzer import Query, tokenize, EXTRA_CUES  # noqa: E402
from tagger.model import Tagger  # noqa: E402
from tagger.train import BIOS  # noqa: E402


ROOT = Path(__file__).resolve().parent


def decode(words: list[str], bios: list[str]) -> Query:
    query = Query([], [], [])
    role, buf = None, []
    prev_word = ""

    # sentinel closes the last span
    for word, bio in zip(words + [""], bios + ["O"]):
        # if we're inside a span, collect the word into the buff
        if bio.startswith("I-") and bio[2:] == role:
            buf.append(word)
            prev_word = word
            continue

        if role:
            if role == "SUBJECT":
                query.subject.extend(buf)
            elif role == "ADDITION":
                query.additions.append(" ".join(buf))
            elif role == "REMOVAL":
                query.removals.append(" ".join(buf))

        if bio != "O":
            role = bio[2:]
            buf = [prev_word, word] if (
                # add prev_word to be an addition if it's prefixed with {extra/double/more}
                role == "ADDITION" and prev_word in EXTRA_CUES) else [word]
        else:
            role, buf = None, []
        prev_word = word

    return query


@lru_cache(maxsize=1)
def load_model():
    root = ROOT / "model"
    word2id: dict[str, int] = json.loads((root / "word2id.json").read_text())
    label_names: list[str] = json.loads((root / "labels.json").read_text())

    model = Tagger(len(word2id))
    model.load_state_dict(torch.load(root / "model.pt"))
    model.eval()
    return model, word2id, label_names


def predict(texts: list[str], model: Tagger, word2id: dict[str, int]):
    toks_batch = [tokenize(text, punctuation=True) for text in texts]
    id_batch = [
        torch.tensor(
            [word2id.get(tok, word2id["<unk>"]) for tok in toks],
            dtype=torch.long
        )
        for toks in toks_batch
    ]
    ids = pad_sequence(id_batch, batch_first=True, padding_value=0)

    with torch.inference_mode():
        logits = model(ids)  # (batch, toks, labels)

    predictions = logits.argmax(-1)  # (batch, tokens)

    results = []
    for toks, predicted in zip(toks_batch, predictions):
        tags = [BIOS[i] for i in predicted[:len(toks)].tolist()]
        results.append((toks, tags, decode(toks, tags)))
    return results


def run(text: str) -> Query:
    model, word2id, _ = load_model()
    return predict([text], model, word2id)[0][2]
