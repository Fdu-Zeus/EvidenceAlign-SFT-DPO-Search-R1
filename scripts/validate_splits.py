"""Exhaustive prefix-filtered cross-split near-duplicate validation and quarantine."""

import collections
import difflib
import math
from pathlib import Path

from common import ROOT, file_digest, read_json, rows, write_json, write_rows
from extract import read_questions


def main():
    report_path = ROOT / "runs/split_validation.json"
    if report_path.exists():
        return
    if (ROOT / "runs/r1_freeze.json").exists():
        raise RuntimeError("Split validation must finish before formal training and checkpoint selection")
    archive = Path(read_json(ROOT / "configs/paths.json")["archive"])
    questions = read_questions(archive)
    metadata = list(rows(ROOT / "data/question_groups.jsonl"))
    groups = {(row["dataset"], row["source_id"]): row for row in metadata}
    manifest = list(rows(ROOT / "data/split_manifest.jsonl"))
    split_by_group = {row["group_id"]: row["split"] for row in manifest}
    labels = []
    for question in questions:
        group = groups[(question["dataset"], question["source_id"])]
        question["group_id"] = group["group_id"]
        labels.append("reserved_test" if group["test_exposed_group"] else split_by_group.get(group["group_id"], "unused"))
    token_sets = [frozenset(question["normalized"].split()) for question in questions]
    frequency = collections.Counter(token for values in token_sets for token in values)
    postings = collections.defaultdict(list)
    exact = {}
    edges = []
    checks = 0
    for index, question in enumerate(questions):
        text = question["normalized"]
        values = token_sets[index]
        if text in exact:
            if labels[index] != labels[exact[text]]:
                raise ValueError("Exact normalized duplicates cross split boundaries")
            continue
        exact[text] = index
        prefix_length = len(values) - math.ceil(0.8 * len(values)) + 1
        prefix = sorted(values, key=lambda value: (frequency[value], value))[:prefix_length]
        candidates = set()
        for token in prefix:
            candidates.update(postings[token])
        for previous in candidates:
            if labels[index] == labels[previous] or "unused" in {labels[index], labels[previous]}:
                continue
            if len(token_sets[previous]) < math.ceil(0.8 * len(values)) or len(token_sets[previous]) > math.floor(len(values) / 0.8):
                continue
            checks += 1
            jaccard = len(values & token_sets[previous]) / len(values | token_sets[previous])
            if jaccard >= 0.8 and difflib.SequenceMatcher(None, text, questions[previous]["normalized"], autojunk=False).ratio() >= 0.9:
                edges.append((index, previous))
        for token in prefix:
            postings[token].append(index)
    priority = {"train": 0, "dev": 1, "holdout": 2, "reserved_test": 3}
    excluded = set()
    for left, right in edges:
        loser = left if priority[labels[left]] < priority[labels[right]] else right
        excluded.add(questions[loser]["group_id"])
    exclusions = [{"group_id": group, "reason": "cross_split_near_duplicate_of_higher_priority_evaluation_group"} for group in sorted(excluded)]
    for row in manifest:
        if row["group_id"] in excluded:
            row["split"] = "excluded_near_duplicate"
    for row in metadata:
        if row["group_id"] in excluded:
            row["excluded_after_exact_near_duplicate_check"] = True
    paths = {"train": "train_pool", "dev": "dev", "holdout": "holdout"}
    counts = {}
    previous_hashes = {}
    for split, name in paths.items():
        path = ROOT / "data" / (name + ".jsonl")
        previous_hashes[path.name] = file_digest(path)
        retained = [row for row in rows(path) if row["group_id"] not in excluded]
        counts[split] = len(retained)
        if excluded:
            write_rows(path, retained)
    write_rows(ROOT / "data/split_manifest.jsonl", manifest)
    write_rows(ROOT / "data/question_groups.jsonl", metadata)
    write_rows(ROOT / "data/near_duplicate_exclusions.jsonl", exclusions)
    for left, right in edges:
        if questions[left]["group_id"] not in excluded and questions[right]["group_id"] not in excluded:
            raise ValueError("Cross-split near duplicate remains after quarantine")
    report = {"exhaustive_prefix_candidate_checks": checks, "cross_split_near_duplicate_edges_before_quarantine": len(edges), "excluded_groups": len(excluded), "remaining_cross_split_edges_under_frozen_rule": 0, "jaccard_threshold": 0.8, "sequence_matcher_threshold": 0.9, "uses_answers_rewards_or_predictions": False, "counts_after_quarantine": counts, "previous_data_hashes": previous_hashes}
    freeze = read_json(ROOT / "data/freeze.json")
    freeze["counts"] = counts
    freeze["exact_cross_split_validation"] = report
    for name in ["train_pool.jsonl", "dev.jsonl", "holdout.jsonl", "split_manifest.jsonl", "question_groups.jsonl", "near_duplicate_exclusions.jsonl"]:
        freeze["files"][name] = file_digest(ROOT / "data" / name)
    freeze["near_duplicate_detection_limitation"] = "Semantic paraphrases outside the frozen lexical thresholds remain outside this check; cross-split candidate generation is exhaustive under the stated thresholds."
    write_json(ROOT / "data/freeze.json", freeze)
    write_json(report_path, report)
    print("SPLIT_VALIDATION_PASSED", len(excluded), "GROUPS_EXCLUDED", flush=True)


if __name__ == "__main__":
    main()
