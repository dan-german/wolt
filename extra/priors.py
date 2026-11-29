
import sys
from collections import Counter
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import tagger.train as train  # noqa: E402
from tagger.model import BIOS  # noqa: E402
from tagger.runner import load_model  # noqa: E402
from src.analyzer import tokenize  # noqa: E402

FRAME = "burger with no tomato and {}"
WORDS = ["fanta", "tofu", "pepsi", "cheddar",
         "mozzarella", "pickles", "zzz", "fries", "onion", "cola"]
SEED = 1234

ADD = [BIOS.index("B-ADDITION"), BIOS.index("I-ADDITION")]
REM = [BIOS.index("B-REMOVAL"), BIOS.index("I-REMOVAL")]


def training_priors(words: list[str]) -> dict[str, tuple[int, int, int]]:
    """count (addition, removal, subject) span starts per word"""
    add, rem, subj = Counter(), Counter(), Counter()
    for datapoint in train.load_datapoints():
        for token, label in zip(datapoint.tokens, datapoint.label):
            if label == "B-ADDITION":
                add[token] += 1
            elif label == "B-REMOVAL":
                rem[token] += 1
            elif label == "B-SUBJECT":
                subj[token] += 1
    return {word: (add[word], rem[word], subj[word]) for word in words}


def show_priors(priors: dict[str, tuple[int, int, int]]) -> None:
    print("\ntraining priors (tagger/data.jsonl, span starts)")
    print(f"{'word':12} {'add':>5} {'rem':>5} {'subj':>5} {'add share':>10}")
    for word, (add, rem, subj) in priors.items():
        share = f"{add / (add + rem):.3f}" if add + rem else "n/a"
        print(f"{word:12} {add:5} {rem:5} {subj:5} {share:>10}")


# margin = p(addition) - p(removal) at the final tokenr positive means the model prefers addition.
def probe(label: str, model, word2id: dict[str, int]) -> None:
    model.eval()
    texts = [FRAME.format(word) for word in WORDS]
    toks_batch = [tokenize(text, punctuation=True) for text in texts]
    ids = pad_sequence(
        [
            torch.tensor(
                [word2id.get(token, word2id["<unk>"]) for token in toks],
                dtype=torch.long
            )
            for toks in toks_batch
        ],
        batch_first=True,
        padding_value=0,
    )

    with torch.inference_mode():
        logits = model(ids)

    print(f"\n{label}")
    print(f"frame: {FRAME!r}")
    print(f"{'word':12} {'in vocab':>9} {'P(add)':>7} {'P(rem)':>7} "
          f"{'margin':>7}  argmax")
    for word, toks, row in zip(WORDS, toks_batch, logits):
        probs = row[len(toks) - 1].softmax(-1)
        p_add = probs[ADD].sum().item()
        p_rem = probs[REM].sum().item()
        print(
            f"{word:12} {str(word in word2id):>9}"
            f" {p_add:7.3f} {p_rem:7.3f} {p_add - p_rem:+7.3f}"
            f"  {BIOS[int(probs.argmax())]}"
        )


def test_accuracy(model, word2id: dict[str, int]) -> float:
    _, test_data = train.train_test_split(train.load_datapoints())
    bio2id = {label: index for index, label in enumerate(BIOS)}
    dataset = train.TaggerDataset(test_data, word2id, bio2id, word_dropout=0.0)
    return train.token_accuracy(model, dataset)


# with word_dropout=1.0, our words are still present word2id, but their embeddings remain random.
def main() -> None:
    show_priors(training_priors(WORDS))

    model, word2id, _ = load_model()
    probe("saved model (word-aware)", model, word2id)

    for word_dropout in (0.0, 1.0):
        torch.manual_seed(SEED)
        model, word2id = train.train(
            word_dropout=word_dropout, epochs=20, save=False)
        probe(f"trained with word_dropout={word_dropout}", model, word2id)
        print(f"test token accuracy: {test_accuracy(model, word2id):.4f}")


if __name__ == "__main__":
    main()
