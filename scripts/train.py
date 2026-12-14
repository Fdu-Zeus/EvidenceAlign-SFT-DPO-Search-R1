"""Standard Transformers SFT and TRL sigmoid DPO with an explicit frozen R1 adapter."""

import argparse
import gc
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import resource
import time

from common import ROOT, configuration, file_digest, normalize_answer, parse_answer, read_json, rows, write_json
from modeling import CompletionCollator, encode_completion, load_model, tokenizer

from datasets import Dataset
from peft import get_peft_model_state_dict, set_peft_model_state_dict
import torch
from transformers import Trainer, TrainerCallback, TrainingArguments, set_seed
from transformers.trainer_utils import get_last_checkpoint


class FiniteTraining(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kwargs):
        for key, value in (logs or {}).items():
            if isinstance(value, (int, float)) and not math.isfinite(value):
                raise FloatingPointError("Nonfinite training metric " + key)


def adapter_digest(model, name="default"):
    result = hashlib.sha256()
    for key, value in sorted(get_peft_model_state_dict(model, adapter_name=name).items()):
        result.update(key.encode())
        result.update(value.detach().float().cpu().contiguous().numpy().tobytes())
    return result.hexdigest()


def arguments(output, stage, smoke=False):
    settings = configuration()
    world = int(os.environ.get("WORLD_SIZE", "1"))
    return dict(
        output_dir=str(output), num_train_epochs=settings["epochs"],
        per_device_train_batch_size=1, per_device_eval_batch_size=1,
        gradient_accumulation_steps=2 if smoke else max(1, settings["global_batch_size"] // world),
        learning_rate=settings["learning_rate_dpo" if stage == "R2" else "learning_rate_sft"],
        bf16=True, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="adamw_torch", lr_scheduler_type="linear", warmup_ratio=0.0 if smoke else 0.03,
        weight_decay=0.0, max_grad_norm=1.0,
        seed=settings["seed"], data_seed=settings["seed"],
        dataloader_num_workers=0, report_to="none", logging_steps=1,
        logging_nan_inf_filter=False, save_strategy="no" if smoke else "steps",
        save_steps=64 if stage == "R2" else 125,
        save_total_limit=3, ddp_find_unused_parameters=False,
        max_steps=1 if smoke else -1, remove_unused_columns=True,
        disable_tqdm=True,
    )


def validate_masks(encoded, original, processor):
    batch = CompletionCollator(processor.pad_token_id)(encoded)
    for index, record in enumerate(original):
        length = len(processor.encode(record["prompt"], add_special_tokens=False))
        if not (batch["labels"][index, :length] == -100).all():
            raise ValueError("Prompt tokens have supervised labels")
        supervised = batch["labels"][index][batch["labels"][index] != -100].tolist()
        expected = processor.encode(record["completion"], add_special_tokens=False) + [processor.eos_token_id]
        if supervised != expected:
            raise ValueError("Completion supervision does not match target tokens")
    if not (batch["labels"][batch["attention_mask"] == 0] == -100).all():
        raise ValueError("Padding has supervised labels")
    return {"samples": len(encoded), "prompt_mask_verified": True, "padding_mask_verified": True, "completion_tokens_verified": True, "sequence_lengths": [len(example["input_ids"]) for example in encoded], "supervised_tokens": [sum(value != -100 for value in example["labels"]) for example in encoded]}


def smoke():
    marker = ROOT / "runs/smoke.json"
    if marker.exists():
        return
    set_seed(configuration()["seed"])
    processor = tokenizer()
    sample = list(itertools.islice(rows(ROOT / "data/train_pool.jsonl"), 2))
    for record in sample:
        record["completion"] = "<answer>" + record["answers"][0] + "</answer>"
    encoded = [encode_completion(record, processor, configuration()["max_length"]) for record in sample]
    check = validate_masks(encoded, sample, processor)
    model = load_model(trainable=True)
    before = adapter_digest(model)
    output = ROOT / "runs/smoke_adapter"
    trainer = Trainer(model=model, args=TrainingArguments(**arguments(output, "R1", smoke=True)), train_dataset=Dataset.from_list(encoded), data_collator=CompletionCollator(processor.pad_token_id), processing_class=processor, callbacks=[FiniteTraining()])
    started = time.time()
    result = trainer.train()
    if not math.isfinite(result.training_loss):
        raise ValueError("Smoke update produced nonfinite loss")
    after = adapter_digest(model)
    if before == after:
        raise ValueError("Smoke update did not change adapter weights")
    trainer.save_model(str(output))
    del trainer, model
    gc.collect()
    torch.cuda.empty_cache()
    reloaded = load_model(adapter=output)
    if adapter_digest(reloaded) != after:
        raise ValueError("Saved adapter differs after reload")
    write_json(marker, {**check, "optimizer_steps": 1, "finite_loss": result.training_loss, "adapter_updated": True, "save_reload_exact": True, "discarded_debug_initialization": True, "elapsed_seconds": time.time() - started, "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(), "peak_process_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024})
    print("SMOKE_UPDATE_SAVE_RELOAD_PASSED", flush=True)


def train(stage):
    settings = configuration()
    set_seed(settings["seed"])
    processor = tokenizer()
    output = ROOT / "models" / (stage + "_work")
    output.mkdir(parents=True, exist_ok=True)
    final = output / "final"
    marker = ROOT / "runs" / (stage + "_training.json")
    if marker.exists():
        return
    source = ROOT / "data" / ("sft_train.jsonl" if stage == "R1" else "preferences_train.jsonl")
    records = list(rows(source))
    if not records:
        raise ValueError("Empty training dataset")
    if stage in {"R2", "C1"} and any(normalize_answer(parse_answer(record["chosen"])[0]) == normalize_answer(parse_answer(record["rejected"])[0]) for record in records):
        raise ValueError("Preference chosen and rejected answers have identical normalization")
    allowed_groups = {row["group_id"] for row in rows(ROOT / "data/train_pool.jsonl")}
    if any(record["group_id"] not in allowed_groups for record in records):
        raise ValueError("A training sample lies outside the finalized added-alignment training pool")
    adapter = None if stage == "R1" else ROOT / read_json(ROOT / "runs/r1_freeze.json")["adapter"]
    model = load_model(adapter=adapter, trainable=True)
    started = time.time()
    if stage == "R2":
        from trl import DPOConfig, DPOTrainer
        model.load_adapter(str(adapter), adapter_name="reference", is_trainable=False)
        # A newly added adapter is loaded through the BF16 base dtype in PEFT
        # 0.15.2. Copy the untouched FP32 R1 policy state into its FP32 tensors.
        set_peft_model_state_dict(model, get_peft_model_state_dict(model, adapter_name="default"), adapter_name="reference")
        model.set_adapter("default")
        for name, parameter in model.named_parameters():
            if ".reference." in name:
                parameter.requires_grad_(False)
        reference_before = adapter_digest(model, "reference")
        if adapter_digest(model) != reference_before:
            raise ValueError("Policy and reference R1 adapter tensors differ before DPO initialization")
        values = [{key: record[key] for key in ["prompt", "chosen", "rejected"]} for record in records]
        diagnostic = [{key: record[key] for key in ["prompt", "chosen", "rejected"]} for record in rows(ROOT / "data/preferences_dev.jsonl")]
        for record in values + diagnostic:
            prompt_length = len(processor.encode(record["prompt"], add_special_tokens=False))
            if any(prompt_length + len(processor.encode(record[key], add_special_tokens=False)) + 1 > settings["max_length"] for key in ["chosen", "rejected"]):
                raise ValueError("Preference data exceeds context length before TRL preprocessing")
        kwargs = arguments(output, stage)
        kwargs.update(eval_strategy="steps", eval_steps=64)
        trainer = DPOTrainer(model=model, ref_model=None, args=DPOConfig(
            **kwargs, beta=settings["dpo_beta"], loss_type="sigmoid",
            model_adapter_name="default", ref_adapter_name="reference", disable_dropout=True,
            max_length=settings["max_length"], max_prompt_length=None, max_completion_length=None,
            dataset_num_proc=1, precompute_ref_log_probs=False,
        ), train_dataset=Dataset.from_list(values), eval_dataset=Dataset.from_list(diagnostic), processing_class=processor, callbacks=[FiniteTraining()])
        check_path = ROOT / "runs/dpo_reference_check.json"
        if trainer.is_world_process_zero() and not check_path.exists():
            trainable_names = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
            if not trainable_names or any(".default." not in name or "lm_head" in name or "embed_tokens" in name for name in trainable_names):
                raise ValueError("Unexpected trainable DPO parameters")
            batch = trainer.data_collator([trainer.train_dataset[index] for index in range(min(2, len(records)))])
            batch = {key: value.to(model.device) for key, value in batch.items()}
            model.eval()
            with torch.no_grad():
                policy = trainer.concatenated_forward(model, batch)
                ref_chosen, ref_rejected = trainer.compute_ref_log_probs(batch)
            difference = max((policy["chosen_logps"] - ref_chosen).abs().max().item(), (policy["rejected_logps"] - ref_rejected).abs().max().item())
            if difference > 1e-4:
                raise ValueError("Initial policy and frozen R1 reference log probabilities disagree")
            for row_index in range(batch["prompt_input_ids"].shape[0]):
                for prefix in ["chosen", "rejected"]:
                    mask = batch[prefix + "_attention_mask"][row_index].bool()
                    if int(mask.sum()) == 0 or batch[prefix + "_input_ids"][row_index][mask][-1].item() != processor.eos_token_id:
                        raise ValueError("DPO completion padding or EOS mask failed")
            write_json(check_path, {"reference": "same frozen R1 adapter as policy initialization", "r1_adapter_sha256": file_digest(adapter / "adapter_model.safetensors"), "policy_reference_initial_tensors_bit_exact": True, "maximum_initial_log_probability_difference": difference, "only_policy_parameters_trainable": True, "prompt_excluded_by_standard_trl_loss_mask": True, "padding_and_completion_eos_verified": True})
            model.train()
        if torch.distributed.is_initialized():
            torch.distributed.barrier()
    else:
        if stage == "C1":
            records = [{**record, "completion": record["chosen"]} for record in records]
        encoded = [encode_completion(record, processor, settings["max_length"]) for record in records]
        if int(os.environ.get("RANK", "0")) == 0:
            write_json(ROOT / "runs" / (stage + "_mask_check.json"), validate_masks(encoded[:8], records[:8], processor))
        trainer = Trainer(model=model, args=TrainingArguments(**arguments(output, stage)), train_dataset=Dataset.from_list(encoded), data_collator=CompletionCollator(processor.pad_token_id), processing_class=processor, callbacks=[FiniteTraining()])
    previous = get_last_checkpoint(str(output))
    if stage == "R2" and previous:
        # Transformers 4.51.3 restores adapter subdirectories first. Restore the
        # default policy stored at the checkpoint root before that standard path.
        model.load_adapter(previous, adapter_name="default", is_trainable=True)
        model.set_adapter("default")
    result = trainer.train(resume_from_checkpoint=previous)
    trainer.save_model(str(final))
    trainer.save_state()
    if stage == "R2":
        trainer.evaluate()
        if adapter_digest(model, "reference") != reference_before:
            raise ValueError("Frozen R1 reference changed during DPO")
    rank = int(os.environ.get("RANK", "0"))
    write_json(ROOT / "runs/resources" / f"{stage}_rank{rank}.json", {"rank": rank, "elapsed_seconds": time.time() - started, "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(), "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(), "peak_process_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024})
    if trainer.is_world_process_zero():
        prompt_tokens = sum(len(processor.encode(record["prompt"], add_special_tokens=False)) for record in records)
        chosen_tokens = sum(len(processor.encode(record["chosen"] if stage in {"R2", "C1"} else record["completion"], add_special_tokens=False)) + 1 for record in records)
        rejected_tokens = sum(len(processor.encode(record["rejected"], add_special_tokens=False)) + 1 for record in records) if stage == "R2" else 0
        elapsed = time.time() - started
        write_json(marker, {"stage": stage, "samples": len(records), "optimizer_steps": trainer.state.global_step, "train_loss": result.training_loss, "elapsed_seconds": elapsed, "allocated_gpu_seconds": elapsed * int(os.environ.get("WORLD_SIZE", "1")), "world_size": int(os.environ.get("WORLD_SIZE", "1")), "precision": "BF16 backbone and compute, PEFT trainable adapter dtype recorded in saved weights", "peak_cuda_allocated_bytes_per_rank0": torch.cuda.max_memory_allocated(), "peak_cuda_reserved_bytes_per_rank0": torch.cuda.max_memory_reserved(), "peak_process_rss_bytes_rank0": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024, "training_data_sha256": file_digest(source), "prompt_tokens_once": prompt_tokens, "chosen_completion_tokens_once": chosen_tokens, "rejected_completion_tokens_once": rejected_tokens, "chosen_exposures_per_example": settings["epochs"], "final": str(final.relative_to(ROOT)), "checkpoint_directories": [str(path.relative_to(ROOT)) for path in sorted(output.glob("checkpoint-*"), key=lambda path: int(path.name.split("-")[-1]))], "reference_adapter_unchanged": stage == "R2"})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["smoke", "R1", "R2", "C1"])
    args = parser.parse_args()
    if args.stage == "smoke":
        smoke()
    else:
        train(args.stage)


if __name__ == "__main__":
    main()
