"""Build one natural same-input R1 preference pair per independent training question."""

import collections
import concurrent.futures
import argparse
import fcntl
import itertools
import json
import re

from common import ROOT, answer_scores, configuration, digest, file_digest, normalize_answer, read_json, rows, write_json, write_rows
from runtime import generation_job, process_identity
from teacher import audit_batch, audit_database


def candidate_batches(pool):
    for batch_index in itertools.count():
        path = ROOT / f"data/candidates/input_{batch_index:04d}.jsonl"
        if path.exists():
            previous = list(rows(path))
            if not previous:
                raise ValueError("Empty candidate input checkpoint")
            batch = list(itertools.islice(pool, len(previous)))
            if [row["record_id"] for row in batch] != [row["record_id"] for row in previous]:
                raise ValueError("Candidate checkpoint differs from the frozen training question order")
        else:
            batch = list(itertools.islice(pool, configuration().get("candidate_batch_questions", 1024)))
        if not batch:
            return
        yield batch_index, batch


def candidate_execution(batch_index):
    path = ROOT / f"data/candidates/input_{batch_index:04d}.execution.json"
    if path.exists():
        return read_json(path)
    bindings = sorted((ROOT / "data/candidates").glob(f"batch_{batch_index:04d}_shard*.binding.json"))
    jobs = sorted((ROOT / "runs/jobs").glob(f"candidates_{batch_index:04d}_*.json"))
    if bindings:
        binding = read_json(bindings[0])
        shard_count = binding["shards"]
        gpu_ids = [str(index) for index in range(shard_count)]
        share_prefix = binding["generation_settings"].get("shared_prefix_cache", False)
    elif jobs:
        command = read_json(jobs[0])["command"]
        shard_count = int(command[command.index("--shards") + 1])
        gpu_ids = [str(index) for index in range(shard_count)]
        share_prefix = "--share-prefix-cache" in command
    else:
        gpu_ids = list(configuration().get("candidate_gpu_ids", ["0", "1"]))
        share_prefix = configuration().get("shared_candidate_prefix_cache", False)
        evaluation = ROOT / "runs/early_frozen_evaluation.json"
        if evaluation.exists():
            state = read_json(evaluation)
            if state.get("start_ticks") and process_identity(state["pid"]) == state["start_ticks"]:
                gpu_ids = [gpu for gpu in gpu_ids if gpu != state["gpu"]]
    result = {"gpu_ids": gpu_ids, "shards": len(gpu_ids), "shared_prefix_cache": share_prefix, "generator_sha256": file_digest(ROOT / "scripts/generate.py"), "seed_base": configuration()["seed"], "sampling_settings": {key: configuration()[key] for key in ["candidate_count", "candidate_temperature", "candidate_top_p", "max_new_tokens"]}}
    write_json(path, result)
    return result


def eligible_candidate(candidate):
    return bool(candidate["answer"].strip()) and not candidate["truncated"] and bool(re.fullmatch(r"\s*<answer>\s*[^<>]+\s*</answer>\s*", candidate["text"], re.S))


def unpairable_reason(record):
    valid = [candidate for candidate in record["candidates"] if eligible_candidate(candidate)]
    if len(valid) < 2:
        return "fewer_than_two_eligible_candidates"
    if len({normalize_answer(candidate["answer"]) for candidate in valid}) < 2:
        return "identical_eligible_answers"
    if all(answer_scores(candidate["answer"], record["answers"])[0] for candidate in valid):
        return "all_eligible_answers_match_accepted_aliases"
    return None


def select_pair(record, audit):
    review = audit["review"]
    if review["support_status"] != "supported":
        return None, "evidence_" + review["support_status"]
    by_index = {value["index"]: value for value in review["candidates"]}
    good = []
    bad = []
    for index, candidate in enumerate(record["candidates"]):
        if not eligible_candidate(candidate):
            continue
        em, _ = answer_scores(candidate["answer"], record["answers"])
        label = by_index[index]["label"]
        if em or label == "correct_supported":
            good.append(candidate)
        elif label == "clearly_wrong" and candidate["answer"].strip():
            bad.append(candidate)
    if not good:
        return None, "no_reliable_correct_candidate"
    if not bad:
        return None, "no_reliable_natural_wrong_candidate"
    possibilities = []
    for chosen in good:
        for rejected in bad:
            if normalize_answer(chosen["answer"]) == normalize_answer(rejected["answer"]):
                continue
            shorter = min(chosen["generated_tokens"], rejected["generated_tokens"])
            longer = max(chosen["generated_tokens"], rejected["generated_tokens"])
            if longer <= 3 * max(shorter, 1):
                possibilities.append((longer - shorter, chosen, rejected))
    if not possibilities:
        return None, "no_distinct_length_matched_pair"
    _, chosen, rejected = min(possibilities, key=lambda value: value[0])
    pair = {key: record[key] for key in ["record_id", "source_id", "group_id", "question", "answers", "evidence", "evidence_hash", "prompt", "provenance", "base_model_exposure"]}
    pair.update(chosen=chosen["text"].strip(), rejected=rejected["text"].strip(), chosen_source="frozen_R1_natural_sample", rejected_source="frozen_R1_natural_sample", candidate_sampling_seed=record["sampling_seed"], chosen_tokens=chosen["generated_tokens"], rejected_tokens=rejected["generated_tokens"], support_audit=audit, sft_question_overlap=False)
    return pair, "paired"


def generate_candidates(batch_index, batch):
    lock_path = ROOT / f"data/candidates/batch_{batch_index:04d}.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        source_name = f"data/candidates/input_{batch_index:04d}.jsonl"
        write_rows(ROOT / source_name, batch)
        execution = candidate_execution(batch_index)
        with concurrent.futures.ThreadPoolExecutor(max_workers=execution["shards"]) as executor:
            futures = [executor.submit(generation_job, f"candidates_{batch_index:04d}_{shard}", "models/R1", source_name, f"data/candidates/batch_{batch_index:04d}_shard{shard}.jsonl", gpu, True, shard, execution["shards"], execution.get("shared_prefix_cache", False)) for shard, gpu in enumerate(execution["gpu_ids"])]
            for future in futures:
                future.result()
        candidates = {}
        for shard in range(execution["shards"]):
            for record in rows(ROOT / f"data/candidates/batch_{batch_index:04d}_shard{shard}.jsonl"):
                if record["record_id"] in candidates:
                    raise ValueError("Duplicate candidate shard record")
                candidates[record["record_id"]] = record
        if set(candidates) != {record["record_id"] for record in batch}:
            raise ValueError("Incomplete candidate shard coverage")
        return candidates


def main(generate_only=False):
    freeze_path = ROOT / "data/preferences_freeze.json"
    if freeze_path.exists():
        return
    settings = configuration()
    sft_groups = {row["group_id"] for row in rows(ROOT / "data/sft_train.jsonl")}
    connection = audit_database()
    known_unsupported = set()
    for record_id, serialized in connection.execute("SELECT record_id,result FROM reviews WHERE kind='support'"):
        review = json.loads(serialized)
        if review["review"]["support_status"] in {"contradicted", "insufficient"}:
            known_unsupported.add((record_id, review["evidence_hash"]))
    pool = (row for row in rows(ROOT / "data/train_pool.jsonl") if row["group_id"] not in sft_groups and (row["record_id"], row["evidence_hash"]) not in known_unsupported)
    if generate_only:
        generated = 0
        for batch_index, batch in candidate_batches(pool):
            if freeze_path.exists():
                break
            generate_candidates(batch_index, batch)
            generated += len(batch)
            print(json.dumps({"generated_only_questions": generated, "completed_candidate_batch": batch_index}), flush=True)
        write_json(ROOT / "runs/candidate_generation_complete.json", {"generated_questions": generated, "preference_freeze_exists": freeze_path.exists(), "teacher_requests_from_this_entry": 0})
        return
    training = []
    development = []
    dispositions = []
    generated_count = 0
    reviewed_count = 0
    batches = iter(candidate_batches(pool))
    current = next(batches, None)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pipeline:
        generation = pipeline.submit(generate_candidates, *current) if current else None
        while current:
            batch_index, batch = current
            candidates = generation.result()
            generation = None
            following = next(batches, None)
            generated_count += len(candidates)
            review_chunk = settings["teacher"].get("preference_audit_batch_size", 256)
            for offset in range(0, len(batch), review_chunk):
                subset = [candidates[row["record_id"]] for row in batch[offset:offset + review_chunk]]
                review_needed = []
                for record in subset:
                    reason = unpairable_reason(record)
                    if reason:
                        dispositions.append({"record_id": record["record_id"], "group_id": record["group_id"], "reason": reason, "source": "deterministic_candidate_identity_and_alias_checks"})
                    else:
                        review_needed.append(record)
                audited = audit_batch(connection, "preference", [(record, record["candidates"]) for record in review_needed])
                for record in review_needed:
                    reviewed_count += 1
                    pair, reason = select_pair(record, audited[record["record_id"]])
                    dispositions.append({"record_id": record["record_id"], "group_id": record["group_id"], "reason": reason})
                    if pair is None:
                        continue
                    preference_dev = int(digest("preference-dev-42|" + record["group_id"])[:8], 16) % 20 == 0
                    target = development if preference_dev else training
                    maximum = settings["preference_dev_target"] if preference_dev else settings["dpo_target"]
                    if len(target) < maximum:
                        target.append(pair)
                write_rows(ROOT / "data/preferences_train.pending.jsonl", training)
                write_rows(ROOT / "data/preferences_dev.pending.jsonl", development)
                write_rows(ROOT / "data/preference_dispositions.jsonl", dispositions)
                print(json.dumps({"generated_questions": generated_count, "reviewed_questions": reviewed_count, "training_pairs": len(training), "preference_dev_pairs": len(development)}), flush=True)
                needed = max(0, settings["dpo_target"] - len(training)) + max(0, settings["preference_dev_target"] - len(development))
                if needed == 0:
                    if generation is not None:
                        raise RuntimeError("Unexpected unused candidate generation at the preference quota")
                    break
                remaining = len(batch) - offset - len(subset)
                # Each remaining question contributes at most one pair. Prefetch only
                # when the next batch is certain to be needed for the fixed quotas.
                if following and generation is None and needed > remaining:
                    generation = pipeline.submit(generate_candidates, *following)
            if len(training) >= settings["dpo_target"] and len(development) >= settings["preference_dev_target"]:
                break
            current = following
            if current and generation is None:
                generation = pipeline.submit(generate_candidates, *current)
    if not training or not development:
        raise RuntimeError("Reliable preference train or diagnostic dev data are unavailable")
    if {row["group_id"] for row in training} & {row["group_id"] for row in development}:
        raise ValueError("Preference train/dev group leakage")
    write_rows(ROOT / "data/preferences_train.jsonl", training)
    write_rows(ROOT / "data/preferences_dev.jsonl", development)
    disposition_counts = dict(collections.Counter(row["reason"] for row in dispositions))
    write_json(freeze_path, {"training_pairs": len(training), "preference_dev_pairs": len(development), "generated_questions": generated_count, "considered_questions": len(dispositions), "teacher_reviewed_questions": reviewed_count, "effective_pair_rate": disposition_counts.get("paired", 0) / max(len(dispositions), 1), "used_pairs_over_generated_questions": (len(training) + len(development)) / max(generated_count, 1), "dispositions": disposition_counts, "known_unsupported_inputs_omitted": len(known_unsupported), "sft_group_overlap": 0, "gold_or_teacher_chosen_fills": 0, "chosen_and_rejected_source": "natural samples from the same frozen R1 on identical prompt and visible evidence", "r1_freeze_sha256": file_digest(ROOT / "runs/r1_freeze.json"), "train_sha256": file_digest(ROOT / "data/preferences_train.jsonl"), "dev_sha256": file_digest(ROOT / "data/preferences_dev.jsonl")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--generate-only", action="store_true")
    main(generate_only=parser.parse_args().generate_only)
