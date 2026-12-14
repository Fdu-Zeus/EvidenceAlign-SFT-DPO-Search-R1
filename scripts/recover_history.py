"""Recover capped observations only when the exact reconstruction occurs in archived responses."""

import collections
from pathlib import Path

from tokenizers import Tokenizer

from common import ROOT, file_digest, read_json, rows, write_json, write_rows
from extract import REGRESSION, read_questions, reader_row


def main():
    report_path = ROOT / "runs/historical_recovery.json"
    previous_report = read_json(report_path) if report_path.exists() else {}
    if previous_report.get("recovery_version") == "renderer_response_verified_v2":
        return
    paths = read_json(ROOT / "configs/paths.json")
    archive = Path(paths["archive"])
    directory = archive / "results/route_a1_deterministic/a1" / REGRESSION
    backend = Tokenizer.from_file(str(Path(paths["model"]) / "tokenizer.json"))
    events = collections.defaultdict(list)
    for event in rows(directory / "retrieval_events.jsonl"):
        events[event["source_id"]].append(event)
    original = {row["source_id"]: row for row in rows(ROOT / "data/historical_regression.jsonl")}
    expected = set(read_json(ROOT / "data/historical_ids.json"))
    questions = {row["source_id"]: row for row in read_questions(archive) if row["dataset"] == "test_500"}
    group_ids = {row["source_id"]: row["group_id"] for row in rows(ROOT / "data/question_groups.jsonl") if row["dataset"] == "test_500"}
    recovered = 0
    verified = 0
    corrected = 0
    capped = 0
    complete = 0
    for trajectory in rows(directory / "trajectories.jsonl"):
        source_id = trajectory["source_id"]
        if source_id not in expected or len(events[source_id]) != 1 or trajectory["search_calls"] != 1:
            continue
        event = events[source_id][0]
        rendered = ""
        for index, item in enumerate(event["documents"], 1):
            content = item["document"]["contents"]
            title = content.split("\n")[0]
            text = "\n".join(content.split("\n")[1:])
            rendered += f"Doc {index}(Title: {title}) {text}\n"
        wrapped = "\n\n<information>" + rendered.strip() + "</information>\n\n"
        visible = backend.decode(backend.encode(wrapped, add_special_tokens=False).ids[:event["observation_token_cap"]], skip_special_tokens=False)
        if visible not in trajectory["response"] and visible.strip() not in trajectory["response"]:
            continue
        verified += 1
        prefix = "\n\n<information>"
        if not visible.startswith(prefix):
            continue
        evidence = visible[len(prefix):]
        if evidence.endswith("</information>\n\n"):
            evidence = evidence[:-len("</information>\n\n")]
            complete += 1
            wrapper_truncated = False
        else:
            capped += 1
            wrapper_truncated = True
        if source_id in original:
            corrected += original[source_id]["evidence"] != evidence
        else:
            recovered += 1
        question = questions[source_id]
        question["group_id"] = group_ids[source_id]
        original[source_id] = reader_row(question, evidence, {"run": REGRESSION, "selection": "original passage renderer and original tokenizer, first observation_token_cap tokens; exact visible reconstruction verified as a substring of archived response", "observation_token_cap": event["observation_token_cap"], "closing_wrapper_truncated_by_cap": wrapper_truncated})
    initial_freeze = read_json(ROOT / "data/freeze.json")
    previous_hashes = {name: initial_freeze["files"][name] for name in ["historical_regression.jsonl", "historical_missing.jsonl"]}
    write_rows(ROOT / "data/historical_regression.jsonl", [original[source_id] for source_id in sorted(original)])
    missing = [{"source_id": source_id, "reason": "unable_to_prove_visible_text_from_original_response_or_renderer"} for source_id in sorted(expected - set(original))]
    write_rows(ROOT / "data/historical_missing.jsonl", missing)
    report = {"recovery_version": "renderer_response_verified_v2", "complete_wrapped_observations": complete, "capped_open_wrapped_observations": capped, "newly_recovered_missing_observations": recovered, "corrected_observation_content_boundaries": corrected, "exact_reconstruction_substring_checks_passed": verified, "available": len(original), "missing": len(missing), "previous_report": previous_report, "previous_hashes": previous_hashes, "original_tokenizer_sha256": file_digest(Path(paths["model"]) / "tokenizer.json"), "renderer_source_sha256": file_digest(archive / "code/vendor/Search-R1-route-a1/search_r1/llm_agent/generation.py"), "evaluation_audit_source_sha256": file_digest(archive / "code/scripts/record_eval_retrieval.py")}
    initial_freeze.update(historical_available=len(original), historical_missing=len(missing), historical_recovery=report)
    for name in previous_hashes:
        initial_freeze["files"][name] = file_digest(ROOT / "data" / name)
    write_json(ROOT / "data/freeze.json", initial_freeze)
    write_json(report_path, report)
    print("HISTORICAL_RECOVERY", len(original), "AVAILABLE", len(missing), "MISSING", flush=True)


if __name__ == "__main__":
    main()
