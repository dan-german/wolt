"""export the tagger weights for the static web app """
import gzip
import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "tagger" / "model"
OUTPUT = ROOT / "web" / "public" / "data" / "tagger.json.gz"


def flat(tensor: torch.Tensor) -> list[float]:
    return tensor.detach().cpu().reshape(-1).tolist()


def main() -> None:
    state = torch.load(MODEL_DIR / "model.pt")
    word2id = json.loads((MODEL_DIR / "word2id.json").read_text())
    labels = json.loads((MODEL_DIR / "labels.json").read_text())

    word_dim = state["word_embedding.weight"].shape[1]
    hidden = state["fc.weight"].shape[0]
    window = (state["fc.weight"].shape[1] // word_dim - 1) // 2

    payload = {
        "window": window,
        "word_dim": word_dim,
        "hidden": hidden,
        "labels": labels,
        "word2id": word2id,
        "embedding": flat(state["word_embedding.weight"]),
        "fc_weight": flat(state["fc.weight"]),
        "fc_bias": flat(state["fc.bias"]),
        "head_weight": flat(state["head.weight"]),
        "head_bias": flat(state["head.bias"]),
    }

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    raw = gzip.compress(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()
    )
    OUTPUT.write_bytes(raw)

    print(
        f"wrote {OUTPUT}"
        f" ({len(raw) / 1e6:.2f} MB, {word_dim}d, {hidden} hidden,"
        f" ±{window} window, {len(word2id):,} words)"
    )


if __name__ == "__main__":
    main()
