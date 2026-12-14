"""Explicit BF16 model loading and standard completion-only Trainer inputs."""

import os

from common import ROOT, configuration, read_json

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(4)


def tokenizer():
    source = read_json(ROOT / "configs/paths.json")["model"]
    result = AutoTokenizer.from_pretrained(source, local_files_only=True)
    if result.pad_token_id is None:
        result.pad_token_id = result.eos_token_id
    return result


def load_model(adapter=None, trainable=False, adapter_name="default"):
    source = read_json(ROOT / "configs/paths.json")["model"]
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    result = AutoModelForCausalLM.from_pretrained(
        source, torch_dtype=torch.bfloat16, device_map={"": local_rank},
        attn_implementation="sdpa", local_files_only=True,
    )
    result.config.use_cache = not trainable
    if adapter is not None:
        result = PeftModel.from_pretrained(result, str(adapter), is_trainable=trainable, adapter_name=adapter_name)
    elif trainable:
        settings = configuration()
        result = get_peft_model(result, LoraConfig(
            r=settings["lora_r"], lora_alpha=settings["lora_alpha"],
            lora_dropout=settings["lora_dropout"], target_modules=settings["lora_modules"],
            bias="none", task_type="CAUSAL_LM",
        ))
    if trainable:
        result.enable_input_require_grads()
    return result


def encode_completion(record, processor, maximum):
    prompt = processor.encode(record["prompt"], add_special_tokens=False)
    completion = processor.encode(record["completion"], add_special_tokens=False) + [processor.eos_token_id]
    if len(prompt) + len(completion) > maximum:
        raise ValueError("A full training sequence exceeds the frozen context limit")
    return {"input_ids": prompt + completion, "attention_mask": [1] * (len(prompt) + len(completion)), "labels": [-100] * len(prompt) + completion}


class CompletionCollator:
    def __init__(self, pad_token_id):
        self.pad_token_id = pad_token_id

    def __call__(self, examples):
        maximum = max(len(example["input_ids"]) for example in examples)
        output = {"input_ids": [], "attention_mask": [], "labels": []}
        for example in examples:
            padding = maximum - len(example["input_ids"])
            output["input_ids"].append(example["input_ids"] + [self.pad_token_id] * padding)
            output["attention_mask"].append(example["attention_mask"] + [0] * padding)
            output["labels"].append(example["labels"] + [-100] * padding)
        return {name: torch.tensor(value, dtype=torch.long) for name, value in output.items()}
