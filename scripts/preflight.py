"""One-time measured context length and parser validation before formal runs."""

import importlib.metadata
import statistics

from common import ROOT, configuration, file_digest, parse_answer, read_json, rows, write_json
from modeling import tokenizer


def main():
    target = ROOT / "runs/preflight.json"
    if target.exists():
        return
    processor = tokenizer()
    settings = configuration()
    lengths = {}
    for name in ["train_pool", "dev", "holdout", "historical_regression"]:
        values = [len(processor.encode(row["prompt"], add_special_tokens=False)) for row in rows(ROOT / "data" / f"{name}.jsonl")]
        lengths[name] = {"samples": len(values), "maximum_prompt_tokens": max(values, default=0), "mean_prompt_tokens": statistics.mean(values) if values else 0}
    maximum = max(value["maximum_prompt_tokens"] for value in lengths.values()) + settings["max_new_tokens"]
    if maximum > settings["max_length"]:
        if maximum > 4096:
            raise ValueError("Full evidence requires more than the contemplated common context limit")
        settings["max_length"] = 4096
        write_json(ROOT / "configs/run.json", settings)
    if parse_answer("<answer>Example</answer>") != ("Example", "answer_tag"):
        raise ValueError("Tag parser failed")
    if parse_answer("Example")[0] != "Example" or parse_answer("An explanation.\nExample")[0]:
        raise ValueError("Uniform direct-answer parser failed")
    packages = {name: importlib.metadata.version(name) for name in ["torch", "transformers", "trl", "peft", "datasets", "accelerate"]}
    write_json(target, {"lengths": lengths, "full_evidence_retained": True, "max_length": settings["max_length"], "parser_checks_passed": True, "packages": packages, "data_freeze_sha256": file_digest(ROOT / "data/freeze.json"), "model_config_sha256": file_digest(read_json(ROOT / "configs/paths.json")["model"] + "/config.json")})
    print("PREFLIGHT_PASSED", flush=True)


if __name__ == "__main__":
    main()
