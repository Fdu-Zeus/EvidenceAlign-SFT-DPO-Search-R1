"""Stream archived events into SQLite and freeze question-level reader splits."""

import collections
import difflib
import json
from pathlib import Path
import re
import sqlite3
import time

import pyarrow.parquet as pq

from common import ROOT, digest, file_digest, make_prompt, normalized_question, read_json, rows, write_json, write_rows

RUN = "train"
REGRESSION = "budget2"


def read_questions(archive):
    questions = []
    for dataset in ["train", "test_500", "test_full"]:
        parquet = pq.ParquetFile(archive / "datasets/nq_search" / f"{dataset}.parquet")
        for batch in parquet.iter_batches(batch_size=1024):
            for row in batch.to_pylist():
                content = row["prompt"][-1]["content"]
                match = re.search(r"Question:\s*(.*?)\s*$", content, re.S)
                if not match:
                    raise ValueError("Archived prompt does not match the frozen question extraction rule")
                question = match.group(1).strip()
                aliases = list(dict.fromkeys(str(value).strip() for value in row["reward_model"]["ground_truth"]["target"] if str(value).strip()))
                if not aliases or not question:
                    raise ValueError("Missing archived question or aliases")
                questions.append({
                    "dataset": dataset, "source_id": row["extra_info"]["source_id"],
                    "question": question, "answers": aliases, "normalized": normalized_question(question),
                })
    return questions


def group_questions(questions):
    parent = list(range(len(questions)))

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left, right):
        left, right = find(left), find(right)
        parent[max(left, right)] = min(left, right)

    exact = {}
    source = {}
    buckets = collections.defaultdict(list)
    tokens = []
    near_pairs = 0
    mask = (1 << 64) - 1
    for index, question in enumerate(questions):
        text = question["normalized"]
        token_set = frozenset(text.split())
        tokens.append(token_set)
        namespace = "train" if question["dataset"] == "train" else "test"
        source_key = (namespace, question["source_id"])
        if source_key in source:
            union(index, source[source_key])
        else:
            source[source_key] = index
        if text in exact:
            union(index, exact[text])
            continue
        exact[text] = index
        token_hashes = [int(digest(token)[:16], 16) for token in token_set]
        signatures = []
        for seed in range(32):
            multiplier = (0x9E3779B97F4A7C15 + 2 * seed) & mask
            offset = int(digest(str(seed))[:16], 16)
            signatures.append(min(((value * multiplier + offset) & mask) for value in token_hashes))
        candidates = set()
        keys = []
        for band in range(8):
            key = (band, tuple(signatures[band * 4:band * 4 + 4]))
            keys.append(key)
            candidates.update(buckets[key])
        for other in candidates:
            overlap = len(token_set & tokens[other]) / len(token_set | tokens[other])
            if overlap >= 0.8 and difflib.SequenceMatcher(None, text, questions[other]["normalized"], autojunk=False).ratio() >= 0.9:
                union(index, other)
                near_pairs += 1
        for key in keys:
            buckets[key].append(index)
    members = collections.defaultdict(list)
    for index in range(len(questions)):
        members[find(index)].append(index)
    for indices in members.values():
        group_id = min(digest(questions[index]["normalized"]) for index in indices)
        test_exposed = any(questions[index]["dataset"] != "train" for index in indices)
        for index in indices:
            questions[index]["group_id"] = group_id
            questions[index]["test_exposed_group"] = test_exposed
    return {"groups": len(members), "near_duplicate_edges": near_pairs, "method": "exact source/question unions; 32-component minhash LSH, 8 bands of 4, verified token Jaccard >=0.8 and SequenceMatcher >=0.9; transitive groups"}


def index_events(connection, archive):
    connection.executescript("""
        CREATE TABLE actions (step INTEGER, trajectory TEXT, source_id TEXT, query_hash TEXT,
            occurrences INTEGER, PRIMARY KEY(step,trajectory,source_id,query_hash));
        CREATE TABLE evidence (source_id TEXT PRIMARY KEY, step INTEGER, trajectory TEXT,
            line_number INTEGER, evidence TEXT, evidence_hash TEXT, query_hash TEXT);
        CREATE TABLE exclusions (reason TEXT PRIMARY KEY, records INTEGER);
    """)
    counts = collections.Counter()
    directory = archive / "logs" / RUN / "agent_audit"
    for ordinal, row in enumerate(rows(directory / "action_events.jsonl"), 1):
        counts["action_rows"] += 1
        if row.get("action") == "search" and row.get("search_executed"):
            key = (row["step"], row["trajectory_id"], row["source_id"], digest(row["content"].strip()))
            connection.execute("INSERT INTO actions VALUES (?,?,?,?,1) ON CONFLICT DO UPDATE SET occurrences=occurrences+1", key)
        if ordinal % 10000 == 0:
            connection.commit()
    connection.commit()
    conflicts = set(connection.execute("SELECT step,trajectory FROM actions GROUP BY step,trajectory HAVING count(DISTINCT source_id)>1"))
    counts["conflicting_trajectory_keys"] = len(conflicts)
    for ordinal, row in enumerate(rows(directory / "retrieval_events.jsonl"), 1):
        counts["retrieval_rows"] += 1
        evidence = row.get("actual_visible_observation")
        if not isinstance(evidence, str) or not evidence.strip():
            counts["excluded_empty_visible"] += 1
            continue
        step, trajectory, source_id = row["step"], row["trajectory_id"], row["source_id"]
        parts = trajectory.split(":")
        if len(parts) < 4 or parts[0] != "train" or parts[1] != str(step) or parts[-1] != source_id:
            counts["excluded_trajectory_consistency"] += 1
            continue
        if (step, trajectory) in conflicts:
            counts["excluded_conflicting_trajectory"] += 1
            continue
        query_hash = digest(row["query"].strip())
        action = connection.execute("SELECT occurrences FROM actions WHERE step=? AND trajectory=? AND source_id=? AND query_hash=?", (step, trajectory, source_id, query_hash)).fetchone()
        if action is None:
            counts["excluded_unmatched_action"] += 1
            continue
        counts["matched_visible_retrievals"] += 1
        cursor = connection.execute("INSERT OR IGNORE INTO evidence VALUES (?,?,?,?,?,?,?)", (source_id, step, trajectory, ordinal, evidence, digest(evidence), query_hash))
        counts["selected_question_evidence"] += cursor.rowcount
        if ordinal % 5000 == 0:
            connection.commit()
    connection.executemany("INSERT INTO exclusions VALUES (?,?)", [(key, value) for key, value in counts.items() if key.startswith("excluded_")])
    connection.commit()
    return dict(counts)


def reader_row(question, evidence, provenance):
    return {
        "record_id": question["dataset"] + ":" + question["source_id"],
        "source_id": question["source_id"], "group_id": question["group_id"],
        "question": question["question"], "answers": question["answers"],
        "evidence": evidence, "evidence_hash": digest(evidence),
        "prompt": make_prompt(question["question"], evidence), "provenance": provenance,
        "base_model_exposure": "original A1 training source; unused by this round's added alignment" if question["dataset"] == "train" else "historically evaluated test source",
    }


def main():
    started = time.time()
    target = ROOT / "data/freeze.json"
    if target.exists():
        print("Existing extraction freeze retained", flush=True)
        return
    archive = Path(read_json(ROOT / "configs/paths.json")["archive"])
    questions = read_questions(archive)
    grouping = group_questions(questions)
    print(json.dumps({"phase": "grouped_questions", **grouping}), flush=True)
    database = ROOT / "data/alignment.sqlite"
    if database.exists():
        raise RuntimeError("Incomplete extraction database exists. Preserve it and diagnose the interrupted stage before rebuilding.")
    connection = sqlite3.connect(database)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA cache_size=-65536")
    counts = index_events(connection, archive)
    evidence_ids = {row[0] for row in connection.execute("SELECT source_id FROM evidence")}
    available = [q for q in questions if q["dataset"] == "train" and q["source_id"] in evidence_ids and not q["test_exposed_group"]]
    groups = sorted({q["group_id"] for q in available}, key=lambda value: digest("42|" + value))
    split_by_group = {group: "train" for group in groups}
    for group in groups[:500]:
        split_by_group[group] = "dev"
    for group in groups[500:1500]:
        split_by_group[group] = "holdout"
    split_rows = collections.defaultdict(list)
    manifest = []
    seen_groups = set()
    for question in sorted(available, key=lambda q: digest("42|" + q["source_id"])):
        group = question["group_id"]
        split = split_by_group[group]
        manifest.append({"record_id": "train:" + question["source_id"], "group_id": group, "split": split, "source_id": question["source_id"]})
        if group in seen_groups:
            continue
        seen_groups.add(group)
        result = connection.execute("SELECT step,trajectory,line_number,evidence FROM evidence WHERE source_id=?", (question["source_id"],)).fetchone()
        step, trajectory, ordinal, evidence = result
        split_rows[split].append(reader_row(question, evidence, {"run": RUN, "step": step, "trajectory_id": trajectory, "retrieval_line": ordinal, "selection": "first valid nonempty actual_visible_observation in archived retrieval-file order; query-matched search action, composite run/step/trajectory/source key"}))
    for split, name in [("train", "train_pool"), ("dev", "dev"), ("holdout", "holdout")]:
        write_rows(ROOT / "data" / f"{name}.jsonl", split_rows[split])
    write_rows(ROOT / "data/split_manifest.jsonl", manifest)
    write_rows(ROOT / "data/question_groups.jsonl", ({key: q[key] for key in ["dataset", "source_id", "group_id", "test_exposed_group"]} for q in questions))
    regression_directory = archive / "results/route_a1_deterministic/a1" / REGRESSION
    regression_manifest = read_json(regression_directory / "manifest.json")
    regression_ids = set(regression_manifest["same_480_source_ids"])
    test_questions = {q["source_id"]: q for q in questions if q["dataset"] == "test_500"}
    regression = []
    missing = []
    for row in rows(regression_directory / "trajectories.jsonl"):
        source_id = row["source_id"]
        if source_id not in regression_ids:
            raise ValueError("Regression trajectory outside frozen historical ID list")
        information = re.search(r"<information>(.*?)</information>", row["response"], re.S)
        if not information or not information.group(1).strip():
            missing.append({"source_id": source_id, "reason": "no_complete_first_information_block_in_archived_response"})
            continue
        evidence = information.group(1)
        regression.append(reader_row(test_questions[source_id], evidence, {"run": REGRESSION, "selection": "first complete actual information block in archived trajectory response"}))
    recovered = {row["source_id"] for row in regression}
    recorded_missing = {row["source_id"] for row in missing}
    missing.extend({"source_id": source_id, "reason": "missing_trajectory"} for source_id in sorted(regression_ids - recovered - recorded_missing))
    write_rows(ROOT / "data/historical_regression.jsonl", regression)
    write_rows(ROOT / "data/historical_missing.jsonl", missing)
    write_json(ROOT / "data/historical_ids.json", sorted(regression_ids))
    files = ["train_pool.jsonl", "dev.jsonl", "holdout.jsonl", "split_manifest.jsonl", "question_groups.jsonl", "historical_regression.jsonl", "historical_missing.jsonl", "historical_ids.json"]
    report = {
        "seed": 42, "archive": str(archive), "model": read_json(ROOT / "configs/paths.json")["model"],
        "grouping": grouping, "alignment": counts,
        "counts": {split: len(values) for split, values in split_rows.items()},
        "historical_expected": len(regression_ids), "historical_available": len(regression), "historical_missing": len(missing),
        "train_questions_with_evidence": len(evidence_ids),
        "excluded_test_exposed_train_questions": sum(q["dataset"] == "train" and q["test_exposed_group"] for q in questions),
        "historical_exposure": "480 questions previously evaluated and analyzed; 500 test questions plus all test_full question groups excluded from added alignment and dev; holdout originates in original A1 train",
        "evidence_selection_uses_answer_or_reward": False,
        "near_duplicate_detection_limitation": "LSH is approximate; normalized exact matching and source grouping are exhaustive",
        "files": {name: file_digest(ROOT / "data" / name) for name in files},
        "elapsed_seconds": time.time() - started,
    }
    write_json(target, report)
    connection.close()
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
    from validate_splits import main as validate_splits
    validate_splits()
