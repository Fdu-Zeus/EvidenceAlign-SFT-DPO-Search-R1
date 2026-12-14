"""Resume the implemented EvidenceAlign stages from persisted project artifacts."""

import concurrent.futures
import collections
import datetime
import fcntl
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import tarfile
import time

from common import ROOT, configuration, file_digest, read_json, rows, write_json, write_rows
from runtime import PYTHON, execute, generation_job, process_identity


def status(phase, blocker="", next_step=""):
    from budget import summary
    freeze = read_json(ROOT / "data/freeze.json") if (ROOT / "data/freeze.json").exists() else {"counts": {"train": 0, "dev": 0, "holdout": 0}, "historical_available": 0}
    audits = {"reviewed": 0, "supported": 0}
    database = ROOT / "data/audits.sqlite"
    if database.exists():
        connection = sqlite3.connect(database)
        audits["reviewed"] = connection.execute("SELECT count(*) FROM reviews WHERE kind='support'").fetchone()[0]
        audits["supported"] = connection.execute("SELECT count(*) FROM reviews WHERE kind='support' AND json_extract(result,'$.review.support_status')='supported'").fetchone()[0]
        connection.close()
    preferences = read_json(ROOT / "data/preferences_freeze.json") if (ROOT / "data/preferences_freeze.json").exists() else {}
    if not preferences:
        pending = ROOT / "data/preferences_train.pending.jsonl"
        if pending.exists():
            with pending.open(encoding="utf-8") as handle:
                preferences["training_pairs"] = sum(bool(line.strip()) for line in handle)
    updates = {}
    for stage in ["R1", "R2", "C1"]:
        path = ROOT / "runs" / (stage + "_training.json")
        if path.exists():
            updates[stage] = read_json(path)["optimizer_steps"]
    value = {"phase": phase, "updated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "run_id": configuration()["run_id"], "counts": freeze["counts"], "historical_available": freeze["historical_available"], "support_audits": audits, "preference_training_pairs": preferences.get("training_pairs", 0), "teacher_provider": configuration()["teacher"]["provider"], "teacher_model": configuration()["teacher"]["model"], "official_budget": summary(), "optimizer_steps_completed": updates, "blocker": blocker, "next_step": next_step}
    value["preference_data_frozen"] = (ROOT / "data/preferences_freeze.json").exists()
    write_json(ROOT / "runs/status.json", value)
    if blocker or next_step:
        write_json(ROOT / "runs/status.json", {**value, "blocker": blocker, "next": next_step})



def freeze_code(stage="R1"):
    suffix = "" if stage == "R1" else "_" + stage
    path = ROOT / ("configs/code_freeze" + suffix + ".json")
    if path.exists():
        return
    names = sorted([*ROOT.glob("scripts/*.py"), ROOT / "configs/run.json", ROOT / "configs/requirements.txt", ROOT / "configs/paths.json"])
    manifest = {str(file.relative_to(ROOT)): file_digest(file) for file in names}
    archive = ROOT / ("runs/code_snapshot" + suffix + ".tar.gz")
    with tarfile.open(archive, "w:gz") as handle:
        for file in names:
            handle.add(file, arcname=str(file.relative_to(ROOT)))
    write_json(path, {"files": manifest, "snapshot": str(archive.relative_to(ROOT)), "snapshot_sha256": file_digest(archive)})


def select_r1():
    freeze_path = ROOT / "runs/r1_freeze.json"
    if freeze_path.exists():
        return
    training = read_json(ROOT / "runs/R1_training.json")
    checkpoints = training["checkpoint_directories"] or [training["final"]]
    scores = []
    for index, checkpoint in enumerate(checkpoints):
        output = f"results/dev/R1_checkpoint{index}.jsonl"
        generation_job(f"R1_dev_checkpoint{index}", checkpoint, "data/dev.jsonl", output, "0")
        metrics = read_json((ROOT / output).with_suffix(".metrics.json"))
        scores.append({"adapter": checkpoint, "em": metrics["em"], "f1": metrics["f1"], "metrics": str((Path(output)).with_suffix(".metrics.json"))})
    best = max(scores, key=lambda item: (item["em"], item["f1"]))
    destination = ROOT / "models/R1"
    destination.mkdir(exist_ok=True)
    for source in (ROOT / best["adapter"]).iterdir():
        if source.is_file() and (source.name.startswith("adapter_") or source.name in {"tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json", "vocab.json", "merges.txt"}):
            shutil.copy2(source, destination / source.name)
    write_json(freeze_path, {"adapter": "models/R1", "selected_checkpoint": best, "dev_checkpoint_scores": scores, "selection": "maximum greedy EM on the complete fixed 500-question dev set, token F1 tie-break, earlier checkpoint for exact ties", "adapter_sha256": file_digest(destination / "adapter_model.safetensors"), "sft_data_sha256": file_digest(ROOT / "data/sft_train.jsonl"), "data_freeze_sha256": file_digest(ROOT / "data/freeze.json"), "tokenizer_sha256": file_digest(destination / "tokenizer.json")})
    write_json(ROOT / "configs/evaluation_freeze.json", {"configuration": configuration(), "data_sha256": file_digest(ROOT / "data/freeze.json"), "r1_freeze_sha256": file_digest(freeze_path), "holdout_and_regression_used_for_selection": False})


def copy_final(stage):
    destination = ROOT / "models" / stage
    freeze_path = ROOT / "runs" / (stage.lower() + "_freeze.json")
    if freeze_path.exists():
        if file_digest(destination / "adapter_model.safetensors") != read_json(freeze_path)["adapter_sha256"]:
            raise ValueError("Frozen final adapter hash differs")
        return
    source = ROOT / read_json(ROOT / "runs" / (stage + "_training.json"))["final"]
    destination.mkdir(exist_ok=True)
    for file in source.iterdir():
        if file.is_file() and (file.name.startswith("adapter_") or file.name in {"tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json", "vocab.json", "merges.txt"}):
            temporary = destination / (file.name + ".copy_tmp")
            shutil.copy2(file, temporary)
            temporary.replace(destination / file.name)
    write_json(freeze_path, {"adapter": str(destination.relative_to(ROOT)), "adapter_sha256": file_digest(destination / "adapter_model.safetensors"), "initial_r1_sha256": read_json(ROOT / "runs/r1_freeze.json")["adapter_sha256"], "preference_train_sha256": file_digest(ROOT / "data/preferences_train.jsonl")})


def compare_results(stages):
    import numpy as np

    comparisons = {}
    settings = configuration()
    bootstrap = np.random.default_rng(settings["seed"])
    for split in ["holdout", "historical_regression"]:
        models = {stage: {row["record_id"]: row for row in rows(ROOT / f"results/{split}/{stage}.jsonl")} for stage in stages}
        input_path = ROOT / "data" / (split + ".jsonl")
        inputs = {row["record_id"]: row for row in rows(input_path)}
        expected = set(inputs)
        if any(set(predictions) != expected for predictions in models.values()):
            raise ValueError("Formal evaluation model sample coverage differs")
        if any(row["evidence_hash"] != inputs[key]["evidence_hash"] for predictions in models.values() for key, row in predictions.items()):
            raise ValueError("Formal evaluation visible evidence differs between models")
        bindings = {stage: read_json(ROOT / f"results/{split}/{stage}.binding.json") for stage in stages}
        data_hash = file_digest(input_path)
        generation_fields = ["seed", "max_length", "max_new_tokens", "generation_batch_size", "parser_version", "prompt_version"]
        common_generation = {key: bindings[stages[0]]["generation_settings"][key] for key in generation_fields}
        if any(binding["input_sha256"] != data_hash or {key: binding["generation_settings"][key] for key in generation_fields} != common_generation or binding["sample"] for binding in bindings.values()):
            raise ValueError("Formal evaluation input hash or generation configuration differs")
        for stage, binding in bindings.items():
            if stage != "R0" and binding["adapter_sha256"] != read_json(ROOT / f"runs/{stage.lower()}_freeze.json")["adapter_sha256"]:
                raise ValueError("Formal evaluation adapter differs from the frozen model")
        table = {stage: read_json(ROOT / f"results/{split}/{stage}.metrics.json") for stage in models}
        for stage, predictions in models.items():
            table[stage]["parse_method_counts"] = dict(collections.Counter(row["parse_method"] for row in predictions.values()))
            table[stage]["empty_answer_count"] = sum(not row["answer"].strip() for row in predictions.values())
        paired = {}
        for earlier, later in [("R0", "R1"), ("R1", "R2"), ("R1", "C1"), ("C1", "R2")]:
            if earlier not in models or later not in models:
                continue
            fixed = [key for key in sorted(expected) if not models[earlier][key]["em"] and models[later][key]["em"]]
            broken = [key for key in sorted(expected) if models[earlier][key]["em"] and not models[later][key]["em"]]
            paired[earlier + "_to_" + later] = {"fixed": len(fixed), "broken": len(broken), "em_difference": table[later]["em"] - table[earlier]["em"]}
            if expected:
                count = len(expected)
                probabilities = [len(fixed) / count, len(broken) / count, (count - len(fixed) - len(broken)) / count]
                samples = bootstrap.multinomial(count, probabilities, size=settings["paired_bootstrap_resamples"])
                differences = (samples[:, 0] - samples[:, 1]) / count
                paired[earlier + "_to_" + later]["em_difference_95ci"] = np.quantile(differences, [0.025, 0.975]).tolist()
            examples = []
            for kind, keys in [("fixed", fixed[:5]), ("broken", broken[:5])]:
                for key in keys:
                    examples.append({
                        "kind": kind, "record_id": key,
                        "question": models[later][key]["question"],
                        "answers": models[later][key]["answers"],
                        "evidence": inputs[key]["evidence"],
                        "evidence_hash": inputs[key]["evidence_hash"],
                        "earlier_generated": models[earlier][key]["text"],
                        "later_generated": models[later][key]["text"],
                        "earlier_em": models[earlier][key]["em"],
                        "later_em": models[later][key]["em"],
                        "earlier_f1": models[earlier][key]["f1"],
                        "later_f1": models[later][key]["f1"],
                    })
            write_rows(ROOT / f"results/{split}/{earlier}_to_{later}_examples.jsonl", examples)
        comparisons[split] = {"models": table, "paired_changes": paired, "samples_identical_across_models": True, "evidence_identical_across_models": True, "input_sha256": data_hash, "generation_settings": common_generation, "model_adapter_sha256": {stage: binding["adapter_sha256"] for stage, binding in bindings.items()}}
    comparisons["exposure_and_scope"] = {
        "holdout": "Original A1 training source, excluded from this round's additional alignment and dev selection",
        "historical_regression": "480 test questions previously evaluated multiple times and analyzed, with fixed step1005/budget2 visible observations",
        "new_unseen_evidence_set": False,
        "seed": 42,
        "c1_completed": "C1" in stages,
        "additional_correct_answer_exposure_confound_examined": "C1" in stages,
        "citation_refusal_or_tool_capability_claims": False,
        "methods": "Upstream Search-R1 A1, standard Transformers causal LM loss, PEFT LoRA, standard TRL sigmoid DPO. Project contribution is provenance-aligned fixed-evidence data, reliable demonstrations and natural same-input preference selection, resource-aware training, and common evaluation. AI-assisted engineering used Codex.",
    }
    comparisons["paired_interval_method"] = {"unit": "question", "metric": "EM difference", "method": "paired percentile bootstrap using the equivalent multinomial counts of fixed, broken and unchanged questions", "resamples": settings["paired_bootstrap_resamples"], "seed": settings["seed"], "interval_level": 0.95, "scope": "Question sampling variability on the fixed evaluation sets. Training uses one seed."}
    write_json(ROOT / "results/comparison.json", comparisons)


def summarize_resources():
    jobs = []
    missing_endpoints = []
    for path in sorted((ROOT / "runs/jobs").glob("*.json")):
        current = read_json(path)
        attempts = current.get("previous_attempts", []) + [current]
        for index, attempt in enumerate(attempts):
            if not attempt.get("gpus"):
                continue
            endpoint = attempt.get("finished_utc") or attempt.get("completion_observed_utc")
            endpoint_source = "recorded_finish_or_completion_observation"
            artifact = ROOT / attempt["artifact"]
            if not endpoint and index == len(attempts) - 1 and artifact.exists():
                endpoint = datetime.datetime.fromtimestamp(artifact.stat().st_mtime, datetime.timezone.utc).isoformat()
                endpoint_source = "completion_artifact_mtime"
            if not endpoint:
                missing_endpoints.append({"job": path.stem, "attempt": index, "pid": attempt["pid"]})
                continue
            started = datetime.datetime.fromisoformat(attempt["started_utc"])
            finished = datetime.datetime.fromisoformat(endpoint)
            seconds = (finished - started).total_seconds()
            if seconds < 0:
                raise ValueError("A GPU job has a negative wall time")
            gpu_count = len(attempt["gpus"].split(","))
            jobs.append({"job": path.stem, "attempt": index, "pid": attempt["pid"], "gpus": attempt["gpus"], "process_wall_seconds": seconds, "allocated_gpu_seconds": seconds * gpu_count, "endpoint_source": endpoint_source})
    paths = [*ROOT.glob("data/candidates/*.metrics.json"), *ROOT.glob("results/*/*.metrics.json"), *ROOT.glob("runs/resources/*.json"), ROOT / "runs/smoke.json"]
    measured = [read_json(path) for path in paths if path.exists()]
    peaks = {}
    fields = {
        "maximum_worker_cuda_allocated_bytes": "peak_cuda_allocated_bytes",
        "maximum_worker_cuda_reserved_bytes": "peak_cuda_reserved_bytes",
        "maximum_single_process_peak_rss_bytes": "peak_process_rss_bytes",
    }
    for label, field in fields.items():
        peaks[label] = max((item.get(field, 0) for item in measured), default=0)
    stages = {stage: read_json(ROOT / f"runs/{stage}_training.json") for stage in ["R1", "R2", "C1"] if (ROOT / f"runs/{stage}_training.json").exists()}
    candidate_metrics = [read_json(path) for path in ROOT.glob("data/candidates/*.metrics.json")]
    generation = {
        "candidate_questions_generated": sum(item["questions"] for item in candidate_metrics),
        "natural_candidate_answers_generated": sum(item["questions"] * item["candidates_per_question"] for item in candidate_metrics),
        "candidate_completion_tokens": 0,
        "greedy_completion_tokens": sum(round(item["samples"] * item["generated_tokens"]) for item in (read_json(path) for path in ROOT.glob("results/*/*.metrics.json"))),
        "builder_received_generated_questions": read_json(ROOT / "data/preferences_freeze.json")["generated_questions"],
    }
    for path in ROOT.glob("data/candidates/batch_*_shard*.jsonl"):
        if path.with_suffix(".metrics.json").exists():
            for record in rows(path):
                generation["candidate_completion_tokens"] += sum(value["generated_tokens"] for value in record["candidates"])
    teacher_sources = {}
    for name in ["sft_train", "preferences_train", "preferences_dev"]:
        teacher_sources[name] = dict(collections.Counter(
            record["support_audit"]["provider"] + "/" + record["support_audit"]["model"]
            for record in rows(ROOT / f"data/{name}.jsonl")
        ))
    write_json(ROOT / "runs/resource_summary.json", {
        "allocated_gpu_hours_including_process_startup": sum(job["allocated_gpu_seconds"] for job in jobs) / 3600,
        "allocation_basis": "Assigned GPUs multiplied by process wall time. Completion observations can include polling delay. These measurements include model loading, generation, training and evaluation.",
        "jobs": jobs, "missing_walltime_endpoints": missing_endpoints,
        "worker_peaks": peaks, "training": stages,
        "generation": generation, "selected_data_teacher_sources": teacher_sources,
        "api_usage": read_json(ROOT / "runs/api_usage.json"),
        "ram_measurement_scope": "Peak RSS is per process. Concurrent container-wide peak RAM was not continuously sampled.",
        "diagnostic_timing_limitations": ["The zero-update full-model diagnostic in runs/dpo_initial_diagnostic.json has incomplete process timing and is outside the queued-job GPU-hour sum."] if (ROOT / "runs/dpo_initial_diagnostic.json").exists() else [],
    })


def main():
    # Fail before allocating a GPU when review is required but not configured.
    if not ((ROOT / "data/sft_freeze.json").exists() and (ROOT / "data/preferences_freeze.json").exists()):
        from teacher import credential
        credential()
    for name in ["data", "logs", "runs", "models", "cache", "tmp"]:
        (ROOT / name).mkdir(exist_ok=True)
    lock = (ROOT / "runs/supervisor.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    prior_path = ROOT / "runs/supervisor.json"
    previous = read_json(prior_path) if prior_path.exists() else {}
    history = previous.get("previous_attempts", []) + ([{key: value for key, value in previous.items() if key != "previous_attempts"}] if previous else [])
    write_json(prior_path, {"pid": os.getpid(), "start_ticks": process_identity(os.getpid()), "run_id": configuration()["run_id"], "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "previous_attempts": history})
    while (ROOT / "runs/install.json").exists() and not (ROOT / "runs/preflight.json").exists():
        install = read_json(ROOT / "runs/install.json")
        if not process_identity(install["pid"]):
            break
        status("安装项目隔离训练环境", next_step="完成 token 长度、loss mask 与真实更新保存重载检查")
        time.sleep(30)
    execute("extract", [PYTHON, "-u", "scripts/extract.py"], "runs/split_validation.json")
    execute("historical_recovery", [PYTHON, "-u", "scripts/recover_history.py"], "runs/historical_recovery.json")
    status("模型预检与固定 dev 基线")
    execute("preflight", [PYTHON, "-u", "scripts/preflight.py"], "runs/preflight.json", "0")
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        smoke = executor.submit(execute, "smoke", [PYTHON, "-u", "scripts/train.py", "smoke"], "runs/smoke.json", "0")
        baseline = executor.submit(generation_job, "R0_dev", "R0", "data/dev.jsonl", "results/dev/R0.jsonl", "1")
        smoke.result()
        baseline.result()
    if not (ROOT / "data/sft_freeze.json").exists():
        status("SFT 证据支持审核")
        subprocess.run([PYTHON, "-u", "scripts/teacher.py"], cwd=ROOT, check=True)
        if not (ROOT / "data/sft_freeze.json").exists():
            raise RuntimeError("Teacher review incomplete. Inspect runs/api_usage.json.")
    status("正式 R1 SFT")
    freeze_code()
    execute("R1_train", [PYTHON, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2", "scripts/train.py", "R1"], "runs/R1_training.json", "0,1")
    status("在 dev 选择并冻结 R1")
    select_r1()
    status("冻结 R1 自然候选与可靠偏好构建")
    freeze_code("preferences")
    execute("preferences", [PYTHON, "-u", "scripts/preferences.py"], "data/preferences_freeze.json")
    generation_job_path = ROOT / "runs/jobs/candidates_remaining.json"
    if generation_job_path.exists():
        generation = read_json(generation_job_path)
        while generation.get("start_ticks") and process_identity(generation["pid"]) == generation["start_ticks"]:
            time.sleep(10)
    status("从同一 R1 分别训练 R2 和 C1")
    freeze_code("R2_C1")
    c1_complete = True
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        r2 = executor.submit(execute, "R2_train", [PYTHON, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2", "scripts/train.py", "R2"], "runs/R2_training.json", "0,1")
        c1 = executor.submit(execute, "C1_train", [PYTHON, "-u", "scripts/train.py", "C1"], "runs/C1_training.json", "2")
        r2.result()
        try:
            c1.result()
        except Exception as error:
            c1_complete = False
            write_json(ROOT / "runs/c1_pending.json", {"error": type(error).__name__, "detail": str(error), "main_r0_r1_r2_evaluation_continues": True})
    stages = ["R0", "R1", "R2"] + (["C1"] if c1_complete else [])
    for stage in ["R2"] + (["C1"] if c1_complete else []):
        copy_final(stage)
    status("统一 holdout 与历史回归评估")
    def evaluate_chain(stages, gpu):
        for stage in stages:
            for split in ["holdout", "historical_regression"]:
                model = "R0" if stage == "R0" else "models/" + stage
                generation_job(stage + "_" + split, model, "data/" + split + ".jsonl", "results/" + split + "/" + stage + ".jsonl", gpu)

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(evaluate_chain, ["R0", "R2"], "0"), executor.submit(evaluate_chain, [stage for stage in ["R1", "C1"] if stage in stages], "1")]
        for future in futures:
            future.result()
    compare_results(stages)
    summarize_resources()
    if c1_complete:
        status("R0/R1/R2/C1 训练与评估完成", next_step="读取 results/comparison.json、逐题预测和案例，按实际结果解释")
    else:
        status("R0/R1/R2 主线训练与评估完成，C1 待恢复", blocker="C1 对照尚未完成，额外正确答案训练量的混杂待检验", next_step="恢复 C1 后补齐同协议评估")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        status("执行任务需诊断", blocker=type(error).__name__ + " " + str(error), next_step="检查对应项目内日志，修正可恢复问题后从已有产物继续")
        raise
