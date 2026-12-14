"""Greedy fixed-evidence evaluation and frozen-R1 candidate generation."""

import argparse
import itertools
import json
import resource
import time

from common import ROOT, answer_scores, configuration, digest, file_digest, parse_answer, read_json, rows, write_json
from modeling import load_model, tokenizer

import torch
from transformers import set_seed


def summarize(path, settings, elapsed):
    total = 0
    sums = {"em": 0.0, "f1": 0.0, "format_valid": 0, "tag_format": 0, "truncated": 0, "generated_tokens": 0}
    for row in rows(path):
        total += 1
        for key in sums:
            sums[key] += row[key]
    result = {"samples": total, **{key: value / max(total, 1) for key, value in sums.items()}, "elapsed_seconds": elapsed, "precision": "BF16", "max_new_tokens": settings["max_new_tokens"], "do_sample": False, "parser_version": settings["parser_version"], "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(), "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(), "peak_process_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024, "allocated_gpu_seconds": elapsed}
    write_json(path.with_suffix(".metrics.json"), result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--share-prefix-cache", action="store_true")
    args = parser.parse_args()
    if args.share_prefix_cache and not args.sample:
        parser.error("Shared prefix caching is used for multiple sampled candidates")
    settings = configuration()
    if args.model != "R0" and not (ROOT / "runs/r1_freeze.json").exists() and args.sample:
        raise RuntimeError("Freeze R1 before generating preference candidates")
    source = ROOT / args.input
    output = ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    binding_path = output.with_suffix(".binding.json")
    if args.sample and not args.share_prefix_cache:
        if binding_path.exists():
            args.share_prefix_cache = read_json(binding_path)["generation_settings"].get("shared_prefix_cache", False)
        else:
            args.share_prefix_cache = settings.get("shared_candidate_prefix_cache", False)
    generation_settings = {key: settings[key] for key in ["seed", "max_length", "max_new_tokens", "generation_batch_size", "candidate_count", "candidate_temperature", "candidate_top_p", "parser_version", "prompt_version"]}
    if args.sample:
        generation_settings["generation_batch_size"] = (
            read_json(binding_path)["generation_settings"]["generation_batch_size"]
            if binding_path.exists()
            else settings.get("candidate_generation_batch_size", settings["generation_batch_size"])
        )
    if args.share_prefix_cache:
        generation_settings["shared_prefix_cache"] = True
    adapter_hash = None if args.model == "R0" else file_digest(ROOT / args.model / "adapter_model.safetensors")
    binding = {"input_sha256": file_digest(source), "model": args.model, "adapter_sha256": adapter_hash, "sample": args.sample, "shard": args.shard, "shards": args.shards, "generation_settings": generation_settings}
    if binding_path.exists():
        if read_json(binding_path) != binding:
            raise RuntimeError("Existing prediction output belongs to different inputs or configuration")
    else:
        write_json(binding_path, binding)
    completed = {row["record_id"] for row in rows(output)} if output.exists() else set()
    processor = tokenizer()
    processor.padding_side = "left"
    adapter = None if args.model == "R0" else ROOT / args.model
    model = load_model(adapter=adapter)
    model.eval()
    batch_size = generation_settings["generation_batch_size"]
    count = settings["candidate_count"] if args.sample else 1
    use_shared_prefix = args.share_prefix_cache
    prefix_checked = False
    eligible = (row for index, row in enumerate(rows(source)) if index % args.shards == args.shard)
    started = time.time()
    with output.open("a", encoding="utf-8") as handle:
        for batch_index, batch in enumerate(iter(lambda: list(itertools.islice(eligible, batch_size)), [])):
            if all(record["record_id"] in completed for record in batch):
                continue
            seed = settings["seed"] + args.shard * 1000000 + batch_index
            set_seed(seed)
            encoded = processor([record["prompt"] for record in batch], return_tensors="pt", padding=True, add_special_tokens=False)
            if encoded["input_ids"].shape[1] + settings["max_new_tokens"] > settings["max_length"]:
                raise ValueError("Full evaluation prompt exceeds common context limit")
            encoded = encoded.to(model.device)
            generation = {"max_new_tokens": settings["max_new_tokens"], "do_sample": args.sample, "num_return_sequences": count, "pad_token_id": processor.pad_token_id, "eos_token_id": processor.eos_token_id, "stop_strings": ["</answer>"], "tokenizer": processor, "use_cache": True}
            if args.sample:
                generation.update(temperature=settings["candidate_temperature"], top_p=settings["candidate_top_p"])
            with torch.inference_mode():
                if use_shared_prefix and not prefix_checked:
                    from generation_cache import shared_prefix_cache, validate_shared_prefix
                    try:
                        check = validate_shared_prefix(model, encoded, count)
                    except (AttributeError, TypeError, ValueError) as error:
                        check = {"passed": False, "unsupported_cache_error": type(error).__name__}
                    use_shared_prefix = check["passed"]
                    prefix_checked = True
                    write_json(output.with_suffix(".prefix_cache_check.json"), check)
                if use_shared_prefix:
                    cache = shared_prefix_cache(model, encoded, count)
                    expanded = {key: value.repeat_interleave(count, dim=0) for key, value in encoded.items()}
                    generation["num_return_sequences"] = 1
                    sequences = model.generate(**expanded, past_key_values=cache, **generation)
                    del cache, expanded
                else:
                    sequences = model.generate(**encoded, **generation)
            for index, record in enumerate(batch):
                if record["record_id"] in completed:
                    continue
                candidates = []
                for offset in range(count):
                    new_ids = sequences[index * count + offset, encoded["input_ids"].shape[1]:].tolist()
                    text = processor.decode(new_ids, skip_special_tokens=True)
                    answer, method = parse_answer(text)
                    token_count = len(new_ids)
                    if processor.eos_token_id in new_ids:
                        token_count = new_ids.index(processor.eos_token_id) + int("</answer>" not in text)
                    truncated = token_count >= settings["max_new_tokens"] and "</answer>" not in text
                    candidates.append({"text": text, "answer": answer, "parse_method": method, "generated_tokens": token_count, "truncated": truncated})
                if args.sample:
                    result = {**record, "candidates": candidates, "sampling_seed": seed, "temperature": settings["candidate_temperature"], "top_p": settings["candidate_top_p"], "r1_model": args.model}
                else:
                    candidate = candidates[0]
                    em, f1 = answer_scores(candidate["answer"], record["answers"])
                    result = {key: record[key] for key in ["record_id", "source_id", "group_id", "question", "answers", "evidence_hash"]}
                    result.update(candidate, em=em, f1=f1, format_valid=candidate["parse_method"] != "invalid", tag_format=candidate["parse_method"] == "answer_tag")
                handle.write(json.dumps(result, ensure_ascii=False) + "\n")
                completed.add(record["record_id"])
            handle.flush()
            print(json.dumps({"generated_questions": len(completed), "shard": args.shard, "elapsed_seconds": time.time() - started}), flush=True)
    if not args.sample:
        print(json.dumps(summarize(output, settings, time.time() - started)), flush=True)
    else:
        check_path = output.with_suffix(".prefix_cache_check.json")
        cache_enabled = json.loads(check_path.read_text())["passed"] if check_path.exists() else False
        write_json(output.with_suffix(".metrics.json"), {"questions": len(completed), "candidates_per_question": count, "shared_prefix_cache_enabled": cache_enabled, "elapsed_seconds": time.time() - started, "allocated_gpu_seconds": time.time() - started, "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(), "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(), "peak_process_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024})


if __name__ == "__main__":
    main()
