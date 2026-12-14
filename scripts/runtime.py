"""Small project-local process queue with persisted PID identity and result markers."""

import datetime
import json
import os
from pathlib import Path
import subprocess
import time

from common import ROOT, digest, file_digest, read_json, write_json

PYTHON = str(ROOT / ".venv/bin/python")


def process_identity(pid):
    try:
        fields = Path("/proc", str(pid), "stat").read_text().split()
        return None if fields[2] == "Z" else fields[21]
    except OSError:
        return None


def execute(name, command, artifact, gpus=None):
    artifact = ROOT / artifact
    record_path = ROOT / "runs/jobs" / (name + ".json")
    if artifact.exists():
        if record_path.exists():
            previous = read_json(record_path)
            if "exit_code" not in previous and not process_identity(previous["pid"]):
                previous.update(exit_code=0, completion_observed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
                write_json(record_path, previous)
        return
    source_files = sorted((ROOT / "scripts").glob("*.py")) + [ROOT / "configs/run.json"]
    code_fingerprint = digest(json.dumps({str(path.relative_to(ROOT)): file_digest(path) for path in source_files}, sort_keys=True))
    history = []
    if record_path.exists():
        previous = read_json(record_path)
        identity = previous.get("start_ticks")
        while identity and process_identity(previous["pid"]) == identity:
            time.sleep(10)
        if artifact.exists():
            previous.update(exit_code=0, completion_observed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
            write_json(record_path, previous)
            return
        if previous.get("code_fingerprint") == code_fingerprint:
            raise RuntimeError("Recorded job ended without its completion artifact: " + name)
        history = previous.get("previous_attempts", []) + [{key: value for key, value in previous.items() if key != "previous_attempts"}]
    environment = os.environ.copy()
    if gpus is not None:
        environment["CUDA_VISIBLE_DEVICES"] = gpus
    log_path = ROOT / "logs" / (name + ".log")
    with log_path.open("a", encoding="utf-8") as log:
        process = subprocess.Popen(command, cwd=ROOT, env=environment, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    record = {"name": name, "command": command, "pid": process.pid, "start_ticks": process_identity(process.pid), "gpus": gpus, "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "log": str(log_path.relative_to(ROOT)), "artifact": str(artifact.relative_to(ROOT)), "code_fingerprint": code_fingerprint, "previous_attempts": history}
    write_json(record_path, record)
    print(json.dumps({"job_started": name, "pid": process.pid, "gpus": gpus}), flush=True)
    code = process.wait()
    record.update(exit_code=code, finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    write_json(record_path, record)
    if code or not artifact.exists():
        raise RuntimeError("Job failed or completion artifact is missing: " + name)


def generation_job(name, model, source, output, gpu="0", sample=False, shard=0, shards=1, share_prefix_cache=False):
    command = [PYTHON, "-u", "scripts/generate.py", "--model", model, "--input", source, "--output", output, "--shard", str(shard), "--shards", str(shards)]
    if sample:
        command.append("--sample")
    if share_prefix_cache:
        command.append("--share-prefix-cache")
    execute(name, command, str(Path(output).with_suffix(".metrics.json")), gpu)
