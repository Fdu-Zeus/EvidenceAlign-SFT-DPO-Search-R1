#!/usr/bin/env python3
"""Validate aggregate 3B reports and smoke-test the answer parser on synthetic inputs."""
from math import isclose

from common import ROOT, answer_scores, parse_answer, read_json


def require(condition, label):
    if not condition:
        raise ValueError(f"Check failed: {label}")


def check_parser():
    answers = ["Moon Harbor", "Harbor of the Moon"]
    for text, method, em in (
        ("<answer>The Moon Harbor.</answer>", "answer_tag", 1),
        ("Harbor of the Moon", "direct_short_answer", 1),
        ("Moon", "direct_short_answer", 0),
        ("<answer>unfinished", "invalid", 0),
    ):
        answer, parsed_as = parse_answer(text)
        exact, f1 = answer_scores(answer, answers)
        require(parsed_as == method and exact == em, "answer parser")
        if text == "Moon":
            require(isclose(f1, 2 / 3), "token F1")


def check():
    check_parser()
    summary = read_json(ROOT / "reports/comparison.json")
    for split, count in (("holdout", 1000), ("historical_regression", 480)):
        block = summary[split]
        require(block["samples_identical_across_models"] and block["evidence_identical_across_models"], split)
        models = block["models"]
        require(set(models) == {"R0", "R1", "R2", "C1"}, "four model variants")
        print(f"\n{split} ({count} questions)")
        for stage, model in models.items():
            hits = model["em"] * count
            require(model["samples"] == sum(model["parse_method_counts"].values()) == count, stage)
            require(isclose(hits, round(hits)) and 0 <= hits <= count, (stage, "EM"))
            require(model["max_new_tokens"] == 256 and not model["do_sample"], (stage, "greedy"))
            require(0 <= model["f1"] <= 1, (stage, "token F1"))
            print(f"{stage}  EM {model['em']:6.2%} ({round(hits)}/{count})   F1 {model['f1']:6.2%}")
        changes = block["paired_changes"]
        require(set(changes) == {"R0_to_R1", "R1_to_R2", "R1_to_C1", "C1_to_R2"}, "comparison set")
        for name, pair in changes.items():
            start, end = name.split("_to_")
            fixed, broken = pair["fixed"], pair["broken"]
            require(min(fixed, broken) >= 0 and fixed + broken <= count, name)
            diff = (fixed - broken) / count
            require(isclose(diff, pair["em_difference"]), name)
            require(isclose(diff, models[end]["em"] - models[start]["em"]), name)
            low, high = pair["em_difference_95ci"]
            require(-1 <= low <= high <= 1, (name, "interval bounds"))
            print(f"{start} -> {end}  fixed {fixed:2}, broken {broken:2}, EM {diff*100:+.2f} pp")
    print("\nParser and aggregate checks passed. No per-question predictions or 7B results loaded.")


if __name__ == "__main__":
    check()
