"""
export the read-only search index for the static web app.
"""
import gzip
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import loader  # noqa: E402
from src.index import Index, build_index  # noqa: E402

OUTPUT = ROOT / "web" / "public" / "data" / "index.json.gz"


def flatten(index: Index, dishes: dict) -> dict:
    """Convert the in-memory index into the flat web schema."""
    dish_ids = list(dishes)
    doc_ix = {dish_id: doc_id for doc_id, dish_id in enumerate(dish_ids)}

    tokens = set(index.dish_postings)
    for option_index in (index.additions, index.removals):
        for key in option_index.by_key:
            tokens.update(key)
    tokens = sorted(tokens)
    token_ix = {token: token_id for token_id, token in enumerate(tokens)}

    names: dict[str, int] = {}
    name_list: list[str] = []

    def name_id(name: str) -> int:
        if name not in names:
            names[name] = len(name_list)
            name_list.append(name)
        return names[name]

    postings = []
    for token in tokens:
        flat = []
        for dish_id, tf in index.dish_postings.get(token, {}).items():
            flat.append(doc_ix[dish_id])
            flat.append(tf)
        postings.append(flat)

    def option_tables(option_index):
        keys = list(option_index.by_key)
        key_ix = {key: key_id for key_id, key in enumerate(keys)}
        key_tokens = [[token_ix[token] for token in key] for key in keys]
        by_key = [
            sorted(doc_ix[dish_id] for dish_id in option_index.by_key[key])
            for key in keys
        ]
        by_token = [[] for _ in tokens]
        for key_id, key in enumerate(keys):
            for token in key:
                by_token[token_ix[token]].append(key_id)
        return key_ix, key_tokens, by_token, by_key

    add_ix, add_keys, add_by_token, add_by_key = option_tables(index.additions)
    rem_ix, rem_keys, rem_by_token, rem_by_key = option_tables(index.removals)

    doc_add = []
    doc_rem = []
    for dish_id in dish_ids:
        dish = dishes[dish_id]
        info = index.doc_info[dish_id]
        doc_add.append([
            [add_ix[key], name_id(
                dish.option_groups[group_id].options[option_id].name)]
            for key, (group_id, option_id) in info.additions.items()
        ])
        doc_rem.append([
            [rem_ix[key], name_id(
                dish.option_groups[group_id].options[option_id].name)]
            for key, (group_id, option_id) in info.removals.items()
        ])

    return {
        "version": 1,
        "scope": "all",
        "n": len(dish_ids),
        "avgdl": index.avgdl,
        "tokens": tokens,
        "postings": postings,
        "dl": [index.doc_info[dish_id].length for dish_id in dish_ids],
        "dishes": [
            [dishes[dish_id].name, dishes[dish_id].restaurant,
             dishes[dish_id].city]
            for dish_id in dish_ids
        ],
        "names": name_list,
        "doc_add": doc_add,
        "doc_rem": doc_rem,
        "add_keys": add_keys,
        "add_by_token": add_by_token,
        "add_by_key": add_by_key,
        "rem_keys": rem_keys,
        "rem_by_token": rem_by_token,
        "rem_by_key": rem_by_key,
    }


def main() -> None:
    print("loading dishes...")
    dishes = loader.load_dishes()

    print(f"building index for {len(dishes):,} dishes...")
    index = build_index(dishes)

    print("flattening...")
    payload = flatten(index, dishes)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    raw = gzip.compress(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()
    )
    OUTPUT.write_bytes(raw)

    print(
        f"wrote {OUTPUT}"
        f" ({len(raw) / 1e6:.1f} MB, {payload['n']:,} docs,"
        f" {len(payload['tokens']):,} tokens,"
        f" {len(payload['add_keys']):,} add keys,"
        f" {len(payload['rem_keys']):,} rem keys)"
    )


if __name__ == "__main__":
    main()
