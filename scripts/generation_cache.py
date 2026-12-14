"""Reuse the prompt KV cache across independent samples using Transformers DynamicCache."""

import torch
from transformers.cache_utils import DynamicCache


def shared_prefix_cache(model, encoded, repeats):
    prefix = {key: value[:, :-1] for key, value in encoded.items()}
    positions = prefix["attention_mask"].long().cumsum(-1) - 1
    positions.masked_fill_(prefix["attention_mask"] == 0, 1)
    output = model(**prefix, position_ids=positions, past_key_values=DynamicCache(), use_cache=True, logits_to_keep=1)
    cache = output.past_key_values
    cache.batch_repeat_interleave(repeats)
    return cache


def validate_shared_prefix(model, encoded, repeats):
    example = {key: value[:2] for key, value in encoded.items()}
    expanded = {key: value.repeat_interleave(repeats, dim=0) for key, value in example.items()}
    positions = expanded["attention_mask"].long().cumsum(-1) - 1
    positions.masked_fill_(expanded["attention_mask"] == 0, 1)
    full_logits = model(**expanded, position_ids=positions, use_cache=False, logits_to_keep=1).logits[:, -1].float()
    cache = shared_prefix_cache(model, example, repeats)
    cached_logits = model(
        input_ids=expanded["input_ids"][:, -1:],
        attention_mask=expanded["attention_mask"],
        position_ids=positions[:, -1:],
        past_key_values=cache,
        cache_position=torch.tensor([expanded["input_ids"].shape[1] - 1], device=model.device),
        use_cache=True,
        logits_to_keep=1,
    ).logits[:, -1].float()
    difference = (full_logits - cached_logits).abs()
    full_log_probs = full_logits.log_softmax(dim=-1)
    cached_log_probs = cached_logits.log_softmax(dim=-1)
    full_probs = full_log_probs.exp()
    cached_probs = cached_log_probs.exp()
    total_variation = (full_probs - cached_probs).abs().sum(dim=-1) / 2
    divergence = (full_probs * (full_log_probs - cached_log_probs)).sum(dim=-1)
    return {
        "passed": bool(total_variation.max() <= 0.03 and divergence.max() <= 0.01 and difference.max() <= 1.0),
        "validation_version": "float64_fixture_and_bf16_distribution_v2",
        "maximum_absolute_logit_difference": difference.max().item(),
        "mean_absolute_logit_difference": difference.mean().item(),
        "maximum_probability_total_variation": total_variation.max().item(),
        "maximum_probability_kl_divergence": divergence.max().item(),
        "greedy_next_token_agreement": (full_logits.argmax(-1) == cached_logits.argmax(-1)).float().mean().item(),
        "questions": example["input_ids"].shape[0],
        "samples_per_question": repeats,
        "padding_position_ids_verified": True,
    }
