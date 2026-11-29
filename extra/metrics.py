from collections import Counter

BUCKETS = ("addition", "removal", "neither")
INDEXED_BUCKETS = ("addition", "removal")


def safe_div(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def row_total(confusion: Counter, expected: str) -> int:
    return sum(confusion[(expected, classified)] for classified in BUCKETS)


def column_total(confusion: Counter, classified: str) -> int:
    return sum(confusion[(expected, classified)] for expected in BUCKETS)


def bucket_metrics(confusion: Counter, bucket: str) -> dict:
    tp = confusion[(bucket, bucket)]
    fp = column_total(confusion, bucket) - tp
    fn = row_total(confusion, bucket) - tp
    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    f1 = safe_div(2 * precision * recall, precision + recall)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def score_confusion(confusion: Counter) -> dict:
    total = sum(confusion.values())
    accuracy = safe_div(
        sum(confusion[(bucket, bucket)] for bucket in BUCKETS), total)
    metrics = {
        bucket: bucket_metrics(confusion, bucket) for bucket in BUCKETS
    }
    indexed = sum(column_total(confusion, bucket)
                  for bucket in INDEXED_BUCKETS)
    correct = sum(confusion[(bucket, bucket)] for bucket in INDEXED_BUCKETS)
    return {
        "accuracy": accuracy,
        "metrics": metrics,
        "false_index_rate": safe_div(indexed - correct, indexed),
    }
