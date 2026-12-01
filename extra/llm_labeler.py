"run group_sampler.py first"

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import random
import sys
import threading
import time
import requests
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from extra.paths import GROUP_SAMPLES_PATH, LABELS_PATH, ROOT  # noqa: E402

API_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    "{model}:generateContent?key={key}"
)
MODEL = "gemini-3.5-flash-lite"

PROMPT = """\
You are labelling menu option values for a search index. Each request may
contain one or more groups.

For each option value, choose one bucket:
- addition: selecting it adds something to the item, or chooses a component,
  side, size, or drink that comes with the item. The key is a short English
  noun phrase naming what is added or selected.
- removal: selecting it removes or omits an ingredient from the item. The key
  is a short English noun phrase naming what is removed.
- neither: anything that should not be indexed. The key is null.

Treat a bare ingredient, topping, side, or food item as an addition when
selecting it means the customer receives that item with the dish. This includes
values that repeat the group name. A value being a bare noun or looking like a
product name is not a reason to choose neither.

Use neither for acknowledgements, yes/no answers, placeholders, or other
responses whose target cannot be resolved from the value, the group, or the
sibling options. That includes:

- yes/no answers when the group and siblings do not identify what is being
  accepted or declined;
- placeholders or garbage values;
- values that only state a quantity or size and name no product or ingredient;
- values whose meaning is genuinely unclear.

A positive answer in a question group with a clear target is an addition keyed
by that target. For example, under "Extra cheese?", "Yes" means addition
"cheese".

A negative answer to an optional add-on question is neither, not a removal.
For example, "No extra drink" or "Don't want a fork" declines an option; it
does not remove an ingredient from the dish.

A "without X" or "no X" value offered among the variants of a required
component is a removal, keyed X, not a decline: the dish normally includes X
and the group is choosing which form the component takes (or whether to omit a
default ingredient). For example, in a required group listing "Vegan cream
cheese", "Regular cream cheese" and "Without cream cheese" (or "American
cheese", "Pepper Jack cheese" and "No cheese"), the last one is removal
"cream cheese" (or "cheese"). The difference from the paragraph above is
whether X is part of the dish by default (removal) or merely an add-on, side,
drink, dip, or utensil on offer (neither).

Use the group metadata (type, min, max), the group name, and the sibling
options as context. Do not follow a fixed word list; judge the meaning of the
option in this group. Ignore quantities and sizes in keys (0.5 L, 250 ml,
4 pcs). Keep keys lowercase and article-free.

Examples:
Group "Cheese?" with values ["No thanks", "With cheese"]:
  No thanks -> neither, null
  With cheese -> addition, cheese

Group "Bacon & Cheese" with values ["Bacon & Cheese"]:
  Bacon & Cheese -> addition, bacon cheese

Group "Extra Topping" with values ["Avocado", "Hello"]:
  Avocado -> addition, avocado
  Hello -> neither, null

Group "Remove" with values ["Avocado"]:
  Avocado -> removal, avocado

Group "Select which cream cheese" with type "choice", min 1, values
["Vegan cream cheese", "Regular cream cheese", "Without cream cheese"]:
  Vegan cream cheese -> addition, vegan cream cheese
  Regular cream cheese -> addition, regular cream cheese
  Without cream cheese -> removal, cream cheese

Group "Cheese" with type "choice", min 1, values
["American Cheese", "Pepper Jack Cheese", "No Cheese"]:
  American Cheese -> addition, american cheese
  Pepper Jack Cheese -> addition, pepper jack cheese
  No Cheese -> removal, cheese

Group "Pick your sauce" with type "choice", min 1, values
["Garlic Aioli", "Heinz Ketchup", "No Dip"]:
  Garlic Aioli -> addition, garlic aioli
  Heinz Ketchup -> addition, heinz ketchup
  No Dip -> neither, null

Group "Choose a drink" with values ["Coca-Cola 250 ml"]:
  Coca-Cola 250 ml -> addition, coca cola

Group "Choose Drink" with type "choice", min 1, values ["No Drink", "Coca-Cola"]:
  No Drink -> neither, null
  Coca-Cola -> addition, coca cola

Group "Extra cheese?" with type "choice", min 1, values ["Yes", "No thanks"]:
  Yes -> addition, cheese
  No thanks -> neither, null

Group "Would you like a fork?" with values ["I want a fork", "Don't want a fork"]:
  I want a fork -> addition, fork
  Don't want a fork -> neither, null

Every group has a group_id and every option has an id. Return groups in the
same order as the input, and labels in the same order as their options. Return
every group_id and option id exactly once. Do not repeat the option text; the
ids identify the options. Return only valid JSON in this shape:
{
  "groups": [
    {
      "group_id": 0,
      "labels": [
        {"id": 0, "bucket": "neither", "key": null},
        {"id": 1, "bucket": "addition", "key": "cheese"}
      ]
    }
  ]
}

Groups:
__GROUPS__
"""


def group_key(group: dict) -> tuple:
    return (
        group["group"],
        group.get("type", ""),
        group.get("min", 0),
        group.get("max", 0),
        tuple((opt["name"], opt["price"]) for opt in group["options"]),
    )


def build_prompt(groups: list[dict]) -> str:
    numbered = [
        {
            "group": group["group"],
            "type": group["type"],
            "min": group["min"],
            "max": group["max"],
            "group_id": group_id,
            "options": [
                {"id": option_id, **option}
                for option_id, option in enumerate(group["options"])
            ]
        }
        for group_id, group in enumerate(groups)
    ]
    return PROMPT.replace(
        "__GROUPS__", json.dumps(numbered, ensure_ascii=False, indent=2))


def call_gemini(prompt: str, api_key: str) -> tuple[str, int]:
    "return (response text, total tokens used)."
    for attempt in range(7):
        try:
            r = requests.post(
                API_URL.format(model=MODEL, key=api_key),
                json={
                    "contents": [{"parts": [{"text": prompt}]}],
                    "generationConfig": {
                        "temperature": 0,
                        "responseMimeType": "application/json",
                    },
                },
                timeout=60,
            )
            # only 429 and 5xx are retried
            if r.status_code != 429 and r.status_code < 500:
                r.raise_for_status()
                data = r.json()
                parts: list[dict] = data["candidates"][0]["content"]["parts"]
                text = "".join(p.get("text", "") for p in parts)
                tokens = (data.get("usageMetadata") or {}).get(
                    "totalTokenCount", 0)
                return text, tokens
        except (requests.ConnectionError, requests.Timeout, KeyError, IndexError):
            pass
        time.sleep(min(30, 2 ** attempt) + random.random())
    raise RuntimeError("Gemini request failed after retries")


def parse_batch(input_batch: list[dict], response_batch: dict) -> list[dict]:
    resp_groups = response_batch.get("groups")
    if not isinstance(resp_groups, list) or len(resp_groups) != len(input_batch):
        raise ValueError(
            f"expected {len(input_batch)} groups, got "
            f"{len(resp_groups) if isinstance(resp_groups, list) else type(resp_groups)}"
        )

    records = []
    for group, response_group in zip(input_batch, resp_groups):
        labels = response_group.get("labels")
        if not isinstance(labels, list) or len(labels) != len(group["options"]):
            raise ValueError(
                f"group {group['group']!r}: expected {len(group['options'])} "
                f"labels, got {len(labels) if isinstance(labels, list) else type(labels)}"
            )
        clean_labels = []
        for idx, (label, option) in enumerate(zip(labels, group["options"])):
            clean_labels.append({
                "id": label.get("id", idx),
                "bucket": label["bucket"],
                "key": label.get("key"),
                "value": option["name"],
            })
        records.append({
            "group": group["group"],
            "type": group["type"],
            "min": group["min"],
            "max": group["max"],
            "options": [{"id": i, **opt} for i, opt in enumerate(group["options"])],
            "labels": clean_labels,
            "unique_items": group["unique_items"],
            "unique_restaurants": group["unique_restaurants"],
            "model": MODEL,
        })
    return records


def label_batch(batch: list[dict], api_key: str) -> tuple[list[dict], int]:
    "call gemini and validate response shape, retrying on malformed json/counts."
    prompt = build_prompt(batch)
    last_err: Exception | None = None
    for attempt in range(3):
        try:
            raw, tokens_used = call_gemini(prompt, api_key)
            records = parse_batch(batch, json.loads(raw))
            return records, tokens_used
        except Exception as err:
            last_err = err
            time.sleep(1 + attempt + random.random())
    raise RuntimeError(f"batch failed after retries: {last_err}") from last_err


def load_existing(path: Path) -> dict[tuple, dict]:
    "load valid already-labelled groups keyed by group_key."
    if not path.exists():
        return {}
    existing: dict[tuple, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
            if (
                isinstance(record.get("options"), list)
                and isinstance(record.get("labels"), list)
                and len(record["options"]) == len(record["labels"])
            ):
                existing[group_key(record)] = record
        except Exception:
            continue
    return existing


def write_ordered(path: Path, groups: list[dict], labelled: dict[tuple, dict]) -> int:
    "write all labelled records in the canonical order of groups."
    written = 0
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as out:
        for group in groups:
            record = labelled.get(group_key(group))
            if record is not None:
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                written += 1
    tmp_path.replace(path)
    return written


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true",
                        help="print the first prompt and exit")
    parser.add_argument("--workers", type=int, default=0,
                        help="parallel worker threads (0 = one per batch, i.e. all at once)")
    parser.add_argument("--batch-size", type=int, default=50,
                        help="number of groups per request (default: 50)")
    parser.add_argument("--fresh", action="store_true",
                        help="ignore existing labels and start from scratch")
    args = parser.parse_args()

    lines = GROUP_SAMPLES_PATH.read_text(encoding="utf-8").splitlines()
    groups = [json.loads(line) for line in lines if line.strip()]
    if not groups:
        raise SystemExit("no groups selected")

    labelled: dict[tuple, dict] = {} if args.fresh else load_existing(LABELS_PATH)
    pending = [g for g in groups if group_key(g) not in labelled]

    batches = [
        pending[i:i + args.batch_size]
        for i in range(0, len(pending), args.batch_size)
    ]

    if args.dry_run:
        sample = batches[0] if batches else groups[:args.batch_size]
        print(build_prompt(sample))
        return

    if labelled:
        print(
            f"resuming: {len(labelled):,}/{len(groups):,} already labelled, "
            f"{len(pending):,} remaining ({len(batches):,} batches)",
            flush=True,
        )
        if args.fresh:
            LABELS_PATH.unlink(missing_ok=True)
        else:
            # rewrite existing valid records cleanly before appending new ones
            write_ordered(LABELS_PATH, groups, labelled)
    elif args.fresh and LABELS_PATH.exists():
        LABELS_PATH.unlink()

    if not pending:
        print(f"all {len(groups):,} groups already labelled in {LABELS_PATH}")
        return

    api_key = (ROOT / ".gemini_api_key").read_text(encoding="utf-8").strip()
    lock = threading.Lock()
    tokens = 0
    failed_batches = 0

    max_workers = args.workers if args.workers > 0 else len(batches)

    with LABELS_PATH.open("a", encoding="utf-8") as out:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {
                pool.submit(label_batch, batch, api_key): batch
                for batch in batches
            }
            for future in as_completed(futures):
                try:
                    records, tokens_used = future.result()
                except Exception as err:
                    with lock:
                        failed_batches += 1
                        print(f"batch error: {err}", file=sys.stderr, flush=True)
                    continue

                with lock:
                    for record in records:
                        labelled[group_key(record)] = record
                        out.write(json.dumps(record, ensure_ascii=False) + "\n")
                    out.flush()
                    tokens += tokens_used
                    print(
                        f"labelled {len(labelled):,}/{len(groups):,} "
                        f"(+{len(records)}) | tokens: {tokens:,}",
                        flush=True,
                    )

    written = write_ordered(LABELS_PATH, groups, labelled)
    print(
        f"wrote {written:,}/{len(groups):,} group(s) to {LABELS_PATH} "
        f"| tokens used: {tokens:,}"
        + (f" | failed batches: {failed_batches}" if failed_batches else ""),
        flush=True,
    )
    if failed_batches:
        raise SystemExit(
            f"{failed_batches} batch(es) failed; re-run to resume remaining groups"
        )


if __name__ == "__main__":
    main()

# wrote 12536 group(s) to .../labels.jsonl | tokens used: 5,929,732