import argparse

from src import loader
from src.index import build_index
from src.search import search
from tagger.runner import run


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("query", nargs="+")
    parser.add_argument(
        "--limit",
        type=int,
        default=20,
        help="maximum number of results (default: 20)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    query_text = " ".join(args.query)
    query = run(query_text)
    print(query)

    if not query.subject and not query.additions and not query.removals:
        raise SystemExit("query must contain a subject or a modifier")

    dishes = loader.load_dishes()
    index = build_index(dishes)
    results = search(
        dishes,
        index,
        query,
        limit=args.limit,
    )

    print(f"query: {query_text}")
    print(f"found: {len(results)}")

    if not results:
        print("no matching dishes")
        return

    for position, result in enumerate(results, 1):
        print(f"\n[{position}] {result}")


if __name__ == "__main__":
    main()
