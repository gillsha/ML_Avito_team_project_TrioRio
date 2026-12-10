"""Post-evaluation diagnostics on saved TrioRio rankings. Python 3.13, NumPy 2.4.6.
Run python diagnostics.py path/to/TrioRio_AVITO_Final_revised.zip path/to/FAR-Trans
The second path must contain the four official CSVs. No inference, model selection or file writes.
"""
import argparse
import csv
import hashlib
import io
import json
import math
from collections import defaultdict, Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np


EVIDENCE = "evidence/AVITO_run/outputs/"
PROTOCOL_SHA = "ed65b0fe223f6c0821d98e7a6bd4fa2cc419d1485d69bab4c49b090348e84b76"
CSV_SHA = "cd7ac8e5b8dd1c85622d9d0dfedd122c50fb5e65069e99a61230f6568377d731"


def check(condition, detail):
    if not condition:
        raise ValueError(detail)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def load_truth(data, protocol, users):
    for name, digest in protocol["source_sha256"].items():
        check(sha((data / name).read_bytes()) == digest, f"Source checksum mismatch for {name}")
    cut = protocol["cutoff"]
    assets = {r["ISIN"] for r in read_csv(data / "asset_information.csv") if r["timestamp"][:10] < cut}
    assets &= {r["ISIN"] for r in read_csv(data / "close_prices.csv")
               if r["timestamp"][:10] < cut and float(r["closePrice"]) > 0}
    check(len(assets) == protocol["eligible_assets"], "Eligible asset count")
    truth = {uid: set() for uid in users}
    buyers = defaultdict(set)
    history = defaultdict(set)
    for row in read_csv(data / "transactions.csv"):
        uid, isin, day = row["customerID"], row["ISIN"], row["timestamp"][:10]
        if int(row["transactionID"]) < 0 or row["transactionType"] != "Buy" or isin not in assets:
            continue
        # Sets remove duplicate purchases for each user and duplicate buyers for each asset.
        if day < cut:
            buyers[isin].add(uid)
            if uid in truth:
                history[uid].add(isin)
        elif day < protocol["end_exclusive"] and uid in truth:
            truth[uid].add(isin)
    check(all(history[u] for u in users), "Empty user history")
    check(sum(map(bool, truth.values())) == protocol["nonempty_truth"], "Buyer count")
    order = sorted(assets, key=lambda isin: (-len(buyers[isin]), isin))
    return truth, history, assets, order[:50]


def rankings(blob, methods, users, assets, single=False):
    rows = csv.reader(io.StringIO(blob.decode("utf-8-sig"), newline=""))
    check(next(rows) == ["method", "user_id", "rank", "ISIN"], "CSV header")
    result = {m: {uid: [None] * 10 for uid in users} for m in methods}
    for n, (method, uid, rank, isin) in enumerate(rows, 2):
        if method not in result:
            check(not single, f"Unexpected method on line {n}")
            continue
        check(uid in result[method] and isin in assets, f"Invalid ID on line {n}")
        check(rank in {str(r) for r in range(1, 11)}, f"Invalid rank on line {n}")
        seq = result[method][uid]
        pos = int(rank) - 1
        check(seq[pos] is None and isin not in seq, f"Duplicate on line {n}")
        seq[pos] = isin
    for method, by_user in result.items():
        check(all(None not in r for r in by_user.values()), f"Incomplete Top 10 for {method}")
    return result


def ndcg(seq, labels):
    weights = [1 / math.log2(i + 2) for i in range(10)]
    if not labels:
        return 0.0
    return sum(w for w, a in zip(weights, seq) if a in labels) / sum(weights[:len(labels)])


def contrast(x, y):
    differences = np.asarray(x) - np.asarray(y)
    rng = np.random.default_rng(42)
    means = np.concatenate([rng.choice(differences, (100, len(differences))).mean(axis=1)
                            for _ in range(100)])
    return dict(mean_delta=float(differences.mean()),
                percentile_95=np.quantile(means, [0.025, 0.975]).tolist(),
                better=int((differences > 0).sum()), worse=int((differences < 0).sum()),
                tied=int((differences == 0).sum()))


def analyze(z, data):
    with ZipFile(io.BytesIO(z.read("FAR_Trans_AVITO_Final.zip"))) as ref:
        p = ref.read("FAR_Trans_AVITO_Final/protocol.json")
        check(sha(p) == PROTOCOL_SHA, "Protocol checksum")
        protocol = json.loads(p)
        user_file = ref.read("FAR_Trans_AVITO_Final/users.txt")
        check(sha(user_file) == protocol["users_sha256"], "User checksum")
        users = user_file.decode().splitlines()
    check(len(set(users)) == len(users) == 1000, "Official cohort")
    truth, history, assets, pop50 = load_truth(data, protocol, users)
    summary = json.loads(z.read(EVIDENCE + "summary.json"))
    check(sha(z.read("predictions.csv")) == CSV_SHA, "Submission checksum")
    for path, digest in summary["sha256"].items():
        check(sha(z.read(EVIDENCE + path)) == digest, f"Evidence checksum for {path}")
    paths = {"original": "predictions.csv", "category": EVIDENCE + "pair/category/predictions.csv",
             "popularity": EVIDENCE + "classical/predictions.csv",
             "latest_llm_encoder_fill": EVIDENCE + "encoder/predictions.csv"}
    results = {"protocol_sha256": PROTOCOL_SHA, "predictions_sha256": CSV_SHA,
               "users": len(users), "numpy": np.__version__, "seed": 42, "draws": 10000,
               "buyers": sum(map(bool, truth.values())),
               "relevant_pairs": sum(map(len, truth.values())),
               "repeat_pairs": sum(len(history[u] & truth[u]) for u in users),
               "relevant_in_pool": sum(len(truth[u].intersection(pop50)) for u in users),
               "buyers_without_candidates": sum(bool(truth[u]) and truth[u].isdisjoint(pop50) for u in users),
               "repeats_in_pool": sum(len((history[u] & truth[u]).intersection(pop50)) for u in users)}
    prompts = [json.loads(row) for row in z.read(EVIDENCE + "pair/prompts.jsonl").splitlines()]
    check([p["user_id"] for p in prompts] == users and
          all(p["candidate_ids"] == pop50 for p in prompts), "Ordered Popularity pool")
    scores, orders = {}, {}
    for method, path in paths.items():
        order = rankings(z.read(path), [method], users, assets, method in ("original", "category"))[method]
        orders[method] = order
        if method == "popularity":
            check(all(order[u] == pop50[:10] for u in users), "Matched control")
        scores[method] = [ndcg(order[u], truth[u]) for u in users]
        total = math.fsum(scores[method]) / len(users)
        check(abs(total - summary["metrics"][method]["ndcg_at_10"]) < 1e-14, "Score mismatch for " + method)
        hits, gain = Counter(), defaultdict(list)
        for uid in users:
            # Use the full target set for the denominator of both additive components.
            ideal = math.fsum(1 / math.log2(rank + 2) for rank in range(min(10, len(truth[uid]))))
            for rank, item in enumerate(order[uid]):
                if item in truth[uid]:
                    kind = "repeat" if item in history[uid] else "new"
                    hits[kind] += 1
                    gain[kind].append(1 / math.log2(rank + 2) / ideal)
        contribution = {k: math.fsum(gain[k]) / len(users) for k in ("repeat", "new")}
        check(abs(sum(contribution.values()) - total) < 1e-14, "Decomposition mismatch")
        results[method] = dict(total=total, hits=dict(hits), contribution=contribution)
    for x, y in [("original", "popularity"), ("category", "original"), ("original", "latest_llm_encoder_fill")]:
        results[f"{x}_minus_{y}"] = contrast(scores[x], scores[y])
    responses = {}
    for arm in ("original", "category"):
        path = EVIDENCE + f"pair/inference/{arm}_responses.jsonl"
        rows = [json.loads(line) for line in z.read(path).splitlines()]
        check([r["user_id"] for r in rows] == users, "Response order")
        for r in rows:
            check(r["variant"] == arm and r["ranked_ids"] == orders[arm][r["user_id"]], "Served order")
            if r["fallback"]:
                check(r["ranked_ids"] == pop50[:10], "Fallback order")
        responses[arm] = rows
        fallback = sum(r["fallback"] for r in rows)
        repairs = sum(r["parse_repaired"] for r in rows)
        results[arm]["validation"] = dict(fallback=fallback, repaired=repairs,
                                           directly_valid=len(users)-fallback-repairs)
    groups = defaultdict(list)
    for i, (a, b) in enumerate(zip(responses["original"], responses["category"], strict=True)):
        key = "_to_".join("fallback" if r["fallback"] else "valid" for r in (a, b))
        groups[key].append(scores["category"][i] - scores["original"][i])
    results["validation_transitions"] = {k: dict(users=len(v), contribution=math.fsum(v) / len(users))
                                         for k, v in sorted(groups.items())}
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("data_dir", type=Path)
    args = parser.parse_args()
    with ZipFile(args.archive) as submission:
        print(json.dumps(analyze(submission, args.data_dir), indent=2))
