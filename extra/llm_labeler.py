"run group_sampler.py first"

import argparse
import json
import random
import sys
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


def call_gemini(prompt: str) -> tuple[str, int]:
    "return (response text, total tokens used)."
    key = (ROOT / ".gemini_api_key").read_text(encoding="utf-8").strip()
    for attempt in range(5):
        try:
            r = requests.post(
                API_URL.format(model=MODEL, key=key),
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
        except (requests.ConnectionError, requests.Timeout):
            pass
        time.sleep(2 ** attempt + random.random())
    raise RuntimeError("Gemini request failed after retries")


def parse_batch(input_batch: list[dict], response_batch: dict) -> list[dict]:
    records = []
    for group, response_group in zip(input_batch, response_batch["groups"]):
        labels = response_group["labels"]
        for label, option in zip(labels, group["options"]):
            label["value"] = option["name"]
        records.append({
            "group": group["group"],
            "type": group["type"],
            "min": group["min"],
            "max": group["max"],
            "options": [{"id": i, **opt} for i, opt in enumerate(group["options"])],
            "labels": labels,
            "unique_items": group["unique_items"],
            "unique_restaurants": group["unique_restaurants"],
            "model": MODEL,
        })
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true",
                        help="print the first prompt and exit")
    args = parser.parse_args()

    lines = GROUP_SAMPLES_PATH.read_text(encoding="utf-8").splitlines()
    groups = [json.loads(line) for line in lines]
    if not groups:
        raise SystemExit("no groups selected")

    batch_size = 50
    batches = [groups[i:i + batch_size]
               for i in range(0, len(groups), batch_size)]

    if args.dry_run:
        print(build_prompt(batches[0]))
        return

    results, tokens = [], 0
    for batch in batches:
        raw, tokens_used = call_gemini(build_prompt(batch))
        records = parse_batch(batch, json.loads(raw))
        results.extend(records)
        tokens += tokens_used
        print(f"labelled {len(results)}/{len(groups)}", flush=True)

    out_path = LABELS_PATH
    with out_path.open("w", encoding="utf-8") as out:
        for record in results:
            out.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(
        f"wrote {len(results)} group(s) to {out_path} | tokens used: {tokens:,}")


if __name__ == "__main__":
    main()

# wrote 12536 group(s) to .../labels.jsonl | tokens used: 5,929,732