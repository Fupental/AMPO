from __future__ import annotations


import argparse
import json
import math
import os
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import get_scheduler


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ampo.model.selector import CLSICLDecoder
from sft.build_supervision import load_memory_bank
from sft.train_sft import (
    format_math_query_for_embedding,
    format_memory_candidate_for_embedding,
)
from ampo.retrieval.embeddings import build_embedder
from ampo.scoring.choice import build_scorer


Sample = Dict[str, Any]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_json_list(path: str | Path) -> List[Sample]:
    with Path(path).open("r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict) and isinstance(data.get("data"), list):
        data = data["data"]
    if not isinstance(data, list):
        raise ValueError(f"Expected JSON list in {path}")
    return data


def dedupe_by_query_id(items: Sequence[Sample]) -> List[Sample]:
    seen = set()
    output: List[Sample] = []
    for item in items:
        key = item.get("query_id", item.get("uid", item.get("question_id")))
        if key is None:
            key = item.get("question", "")
        key = str(key)
        if key in seen:
            continue
        seen.add(key)
        output.append(dict(item))
    return output


def resolve_device(device_arg: Optional[str]) -> torch.device:
    return torch.device(device_arg or ("cuda" if torch.cuda.is_available() else "cpu"))


class MathGRPODataset(Dataset):


    def __init__(
        self,
        items: Sequence[Sample],
        *,
        embedder,
        expected_k: int,
        embedding_batch_size: int,
    ) -> None:
        self.items = list(items)
        self.embedder = embedder
        self.expected_k = expected_k
        self.embedding_batch_size = embedding_batch_size
        self._text_to_embedding: Dict[str, torch.Tensor] = {}
        self._prepare_embedding_cache()

    def __len__(self) -> int:
        return len(self.items)

    def _prepare_embedding_cache(self) -> None:
        texts: List[str] = []
        seen = set()
        for item in self.items:
            query_text = format_math_query_for_embedding(item)
            if query_text not in seen:
                seen.add(query_text)
                texts.append(query_text)
            for cand in item.get("demo_candidates", []):
                cand_text = format_memory_candidate_for_embedding(cand)
                if cand_text not in seen:
                    seen.add(cand_text)
                    texts.append(cand_text)
        if not texts:
            raise ValueError("No query/candidate text found for embedding")
        embeddings = self.embedder.encode(texts, batch_size=self.embedding_batch_size)
        for text, embedding in zip(texts, embeddings):
            self._text_to_embedding[text] = embedding.float().cpu()

    def _embed(self, text: str) -> torch.Tensor:
        return self._text_to_embedding[text].float()

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = self.items[idx]
        query_text = format_math_query_for_embedding(item)
        query_emb = self._embed(query_text)

        demo_candidates = list(item.get("demo_candidates", []))
        if len(demo_candidates) > self.expected_k:
            demo_candidates = demo_candidates[: self.expected_k]
        if not demo_candidates:
            raise ValueError(f"No demo_candidates for item idx={idx}")

        cand_embs: List[torch.Tensor] = []
        candidate_mask: List[bool] = []
        for cand in demo_candidates:
            cand_embs.append(self._embed(format_memory_candidate_for_embedding(cand)))
            candidate_mask.append(True)

        input_dim = int(query_emb.shape[-1])
        while len(cand_embs) < self.expected_k:
            cand_embs.append(torch.zeros(input_dim, dtype=torch.float32))
            candidate_mask.append(False)

        return {
            "query_sample": {
                "query_id": item.get("query_id", item.get("uid")),
                "question_id": item.get("question_id"),
                "question": item["question"],
                "options": item["options"],
                "answer": item["answer"],
                "answer_index": item.get("answer_index"),
                "category": item.get("category", "math"),
            },
            "demo_candidates": demo_candidates,
            "query_emb": query_emb,
            "cand_emb": torch.stack(cand_embs, dim=0),
            "candidate_mask": torch.tensor(candidate_mask, dtype=torch.bool),
        }


def collate_math_grpo(batch: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "query_samples": [x["query_sample"] for x in batch],
        "demo_candidates": [x["demo_candidates"] for x in batch],
        "query_emb": torch.stack([x["query_emb"] for x in batch], dim=0),
        "cand_emb": torch.stack([x["cand_emb"] for x in batch], dim=0),
        "candidate_mask": torch.stack([x["candidate_mask"] for x in batch], dim=0),
    }


def move_tensor_batch_to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    batch = dict(batch)
    batch["query_emb"] = batch["query_emb"].to(device)
    batch["cand_emb"] = batch["cand_emb"].to(device)
    batch["candidate_mask"] = batch["candidate_mask"].to(device)
    return batch


def sequence_logprob_mask(sequences: torch.Tensor, *, eos_token_id: int) -> torch.Tensor:
    mask = torch.ones_like(sequences, dtype=torch.bool)
    eos_seen = torch.zeros(sequences.shape[0], dtype=torch.bool, device=sequences.device)
    for t in range(sequences.shape[1]):
        mask[:, t] = ~eos_seen
        eos_seen = eos_seen | (sequences[:, t] == eos_token_id)
    return mask


def sequence_logprob_from_scores(
    scores: Sequence[torch.Tensor],
    sequences: torch.Tensor,
    *,
    eos_token_id: int,
) -> torch.Tensor:
    if len(scores) == 0:
        return torch.zeros(sequences.shape[0], device=sequences.device)
    score_tensor = torch.stack(list(scores), dim=1)
    log_probs = F.log_softmax(score_tensor, dim=-1)
    selected = torch.gather(log_probs, dim=-1, index=sequences.unsqueeze(-1)).squeeze(-1)
    mask = sequence_logprob_mask(sequences, eos_token_id=eos_token_id)
    return (selected * mask.float()).sum(dim=-1)


def strip_eos_and_invalid(
    sequence: Sequence[int],
    *,
    eos_token_id: int,
    candidate_token_offset: int,
    max_candidate_count: int,
) -> List[int]:
    selected: List[int] = []
    for token_id in sequence:
        token_id = int(token_id)
        if token_id == eos_token_id:
            break
        candidate_index = token_id - candidate_token_offset
        if 0 <= candidate_index < max_candidate_count and candidate_index not in selected:
            selected.append(candidate_index)
        if len(selected) >= max_candidate_count:
            break
    return selected


def parse_sequence_diagnostics(
    sequence: Sequence[int],
    *,
    eos_token_id: int,
    candidate_token_offset: int,
    max_candidate_count: int,
) -> Dict[str, Any]:
    raw_tokens = [int(x) for x in sequence]
    selected: List[int] = []
    duplicate_tokens = 0
    invalid_tokens = 0
    eos_position: Optional[int] = None
    tokens_after_eos = 0
    stopped_by_full_candidate_set = False

    for pos, token_id in enumerate(raw_tokens):
        if eos_position is not None:
            tokens_after_eos += 1
            continue
        if token_id == eos_token_id:
            eos_position = pos
            continue
        candidate_index = token_id - candidate_token_offset
        if 0 <= candidate_index < max_candidate_count:
            if candidate_index in selected:
                duplicate_tokens += 1
            else:
                selected.append(candidate_index)
        else:
            invalid_tokens += 1
        if len(selected) >= max_candidate_count:
            stopped_by_full_candidate_set = True
            break

    has_eos = eos_position is not None
    if invalid_tokens:
        parse_status = "has_invalid"
    elif duplicate_tokens:
        parse_status = "has_duplicate"
    elif not has_eos:
        parse_status = "no_eos"
    else:
        parse_status = "ok"
    return {
        "raw_token_sequence": raw_tokens,
        "parsed_memory_indices": selected,
        "raw_len": len(raw_tokens),
        "parsed_len": len(selected),
        "has_eos": has_eos,
        "eos_position": eos_position,
        "no_eos": not has_eos,
        "tokens_after_eos": tokens_after_eos,
        "num_duplicate_tokens": duplicate_tokens,
        "num_invalid_tokens": invalid_tokens,
        "raw_len_differs_from_parsed_len": len(raw_tokens) != len(selected),
        "stopped_by_full_candidate_set": stopped_by_full_candidate_set,
        "parse_status": parse_status,
    }


def pad_sequences_with_eos(
    sequences: torch.Tensor,
    *,
    target_length: int,
    eos_token_id: int,
) -> torch.Tensor:
    if sequences.shape[1] >= target_length:
        return sequences
    pad = torch.full(
        (sequences.shape[0], target_length - sequences.shape[1]),
        int(eos_token_id),
        dtype=sequences.dtype,
        device=sequences.device,
    )
    return torch.cat([sequences, pad], dim=1)


@torch.no_grad()
def sample_group_rollouts(
    model,
    batch: Dict[str, Any],
    *,
    num_generations: int,
    max_new_tokens: int,
    temperature: float,
    top_k: Optional[int],
    include_empty_rollout: bool,
    include_greedy_rollout: bool,
) -> Tuple[torch.Tensor, torch.Tensor, List[Dict[str, Any]], List[str], Dict[str, float]]:
    batch_size = batch["query_emb"].shape[0]
    query_emb = (
        batch["query_emb"]
        .unsqueeze(1)
        .expand(-1, num_generations, -1)
        .reshape(batch_size * num_generations, -1)
    )
    cand_emb = (
        batch["cand_emb"]
        .unsqueeze(1)
        .expand(-1, num_generations, -1, -1)
        .reshape(batch_size * num_generations, batch["cand_emb"].shape[1], batch["cand_emb"].shape[2])
    )
    candidate_mask = (
        batch["candidate_mask"]
        .unsqueeze(1)
        .expand(-1, num_generations, -1)
        .reshape(batch_size * num_generations, -1)
    )
    result = model.generate(
        query_emb=query_emb,
        cand_emb=cand_emb,
        candidate_mask=candidate_mask,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=temperature,
        top_k=top_k,
        return_dict_in_generate=True,
        output_scores=True,
    )
    sequences = result["sequences"]
    old_logprobs = sequence_logprob_from_scores(
        result["scores"],
        sequences,
        eos_token_id=int(model.config.eos_token_id),
    )
    entropies: List[torch.Tensor] = []
    for step_scores in result["scores"]:
        step_log_probs = F.log_softmax(step_scores, dim=-1)
        step_probs = step_log_probs.exp()
        entropies.append(-(step_probs * step_log_probs).sum(dim=-1))
    rollout_stats = {
        "rollout_entropy_mean": float(torch.stack(entropies, dim=1).mean().item()) if entropies else 0.0,
    }

    eos_token_id = int(model.config.eos_token_id)
    sequence_chunks: List[torch.Tensor] = []
    logprob_chunks: List[torch.Tensor] = []
    rollout_type_chunks: List[str] = []

    if include_empty_rollout:
        empty_sequences = torch.full(
            (batch_size, 1),
            eos_token_id,
            dtype=sequences.dtype,
            device=sequences.device,
        )
        empty_logprobs = recompute_sequence_logprobs(
            model,
            query_emb=batch["query_emb"],
            cand_emb=batch["cand_emb"],
            candidate_mask=batch["candidate_mask"],
            sequences=empty_sequences,
        )
        sequence_chunks.append(empty_sequences.unsqueeze(1))
        logprob_chunks.append(empty_logprobs.unsqueeze(1))
        rollout_type_chunks.append("forced_empty")

    if include_greedy_rollout:
        greedy_result = model.generate(
            query_emb=batch["query_emb"],
            cand_emb=batch["cand_emb"],
            candidate_mask=batch["candidate_mask"],
            max_new_tokens=max_new_tokens,
            do_sample=False,
            return_dict_in_generate=True,
            output_scores=False,
        )
        greedy_sequences = greedy_result["sequences"]
        greedy_logprobs = recompute_sequence_logprobs(
            model,
            query_emb=batch["query_emb"],
            cand_emb=batch["cand_emb"],
            candidate_mask=batch["candidate_mask"],
            sequences=greedy_sequences,
        )
        sequence_chunks.append(greedy_sequences.unsqueeze(1))
        logprob_chunks.append(greedy_logprobs.unsqueeze(1))
        rollout_type_chunks.append("forced_greedy")

    sampled_sequences = sequences.reshape(batch_size, num_generations, sequences.shape[1])
    sampled_old_logprobs = old_logprobs.reshape(batch_size, num_generations)
    sequence_chunks.append(sampled_sequences)
    logprob_chunks.append(sampled_old_logprobs)
    rollout_type_chunks.extend(["policy_sample"] * num_generations)

    target_length = max(chunk.shape[-1] for chunk in sequence_chunks)
    sequence_chunks = [
        pad_sequences_with_eos(
            chunk.reshape(-1, chunk.shape[-1]),
            target_length=target_length,
            eos_token_id=eos_token_id,
        ).reshape(chunk.shape[0], chunk.shape[1], target_length)
        for chunk in sequence_chunks
    ]
    grouped_sequences = torch.cat(sequence_chunks, dim=1)
    grouped_old_logprobs = torch.cat(logprob_chunks, dim=1)
    group_size = grouped_sequences.shape[1]

    expanded_meta = []
    rollout_types = []
    for i in range(batch_size):
        for rollout_type in rollout_type_chunks:
            expanded_meta.append(
                {
                    "query_sample": batch["query_samples"][i],
                    "demo_candidates": batch["demo_candidates"][i],
                }
            )
            rollout_types.append(rollout_type)
    rollout_stats.update(
        {
            "policy_sample_count": float(num_generations),
            "forced_empty_count": float(1 if include_empty_rollout else 0),
            "forced_greedy_count": float(1 if include_greedy_rollout else 0),
            "group_size": float(group_size),
        }
    )
    return (
        grouped_sequences.reshape(batch_size * group_size, target_length),
        grouped_old_logprobs.reshape(batch_size * group_size),
        expanded_meta,
        rollout_types,
        rollout_stats,
    )


def recompute_sequence_logprobs(
    model,
    query_emb: torch.Tensor,
    cand_emb: torch.Tensor,
    candidate_mask: torch.Tensor,
    sequences: torch.Tensor,
) -> torch.Tensor:
    outputs = model(
        query_emb=query_emb,
        cand_emb=cand_emb,
        decoder_input_ids=model._shift_right(sequences),
        candidate_mask=candidate_mask,
        labels=None,
        return_dict=True,
    )
    logits = outputs.logits
    log_probs = F.log_softmax(logits, dim=-1)
    selected = torch.gather(log_probs, dim=-1, index=sequences.unsqueeze(-1)).squeeze(-1)
    mask = sequence_logprob_mask(sequences, eos_token_id=int(model.config.eos_token_id))
    return (selected * mask.float()).sum(dim=-1)


@dataclass
class MathRewardConfig:
    reward_acc_weight: float = 1.0
    reward_delta_weight: float = 0.1
    reward_length_weight: float = 0.1
    paired_reward: bool = True
    delta_clip: Optional[float] = 3.0


@torch.no_grad()
def compute_math_rewards(
    scorer,
    memories: List[Sample],
    query_samples: Sequence[Sample],
    all_demo_candidates: Sequence[Sequence[Sample]],
    all_selected_indices: Sequence[Sequence[int]],
    config: MathRewardConfig,
) -> Tuple[torch.Tensor, List[Dict[str, Any]]]:
    rewards: List[float] = []
    details: List[Dict[str, Any]] = []
    no_memory_cache: Dict[str, Tuple[str, Dict[str, float]]] = {}

    for query, demo_candidates, selected_indices in zip(
        query_samples,
        all_demo_candidates,
        all_selected_indices,
    ):
        query_key = str(query.get("query_id", query.get("question_id", query["question"])))
        gold = str(query["answer"]).strip().upper()
        if query_key not in no_memory_cache:
            pred_no, scores_no = scorer.predict(query, [], memories)
            no_memory_cache[query_key] = (pred_no, scores_no)
        pred_no, scores_no = no_memory_cache[query_key]
        no_gold_score = float(scores_no.get(gold, -1e9))

        selected_memory_ids: List[int] = []
        for local_idx in selected_indices:
            if 0 <= int(local_idx) < len(demo_candidates):
                selected_memory_ids.append(int(demo_candidates[int(local_idx)]["memory_id"]))

        if selected_memory_ids:
            pred_with, scores_with = scorer.predict(query, selected_memory_ids, memories)
        else:
            pred_with, scores_with = pred_no, scores_no
        with_gold_score = float(scores_with.get(gold, -1e9))
        correct_no = 1.0 if pred_no == gold else 0.0
        correct_with = 1.0 if pred_with == gold else 0.0
        if correct_no == 0.0 and correct_with == 1.0:
            flip_type = "help"
        elif correct_no == 1.0 and correct_with == 0.0:
            flip_type = "harm"
        elif correct_no == 1.0 and correct_with == 1.0:
            flip_type = "both_correct"
        else:
            flip_type = "both_wrong"
        gold_logprob_delta = with_gold_score - no_gold_score
        clipped_gold_logprob_delta = gold_logprob_delta
        if config.delta_clip is not None and config.delta_clip > 0:
            clip_value = float(config.delta_clip)
            clipped_gold_logprob_delta = max(
                -clip_value,
                min(clip_value, clipped_gold_logprob_delta),
            )
        length_cost = float(len(selected_memory_ids))
        correctness_signal = (
            correct_with - correct_no if config.paired_reward else correct_with
        )
        reward_acc_part = config.reward_acc_weight * correctness_signal
        reward_delta_part = config.reward_delta_weight * clipped_gold_logprob_delta
        reward_length_part = -config.reward_length_weight * length_cost
        reward = (
            reward_acc_part
            + reward_delta_part
            + reward_length_part
        )
        rewards.append(float(reward))
        details.append(
            {
                "query_id": query.get("query_id"),
                "question_id": query.get("question_id"),
                "gold_answer": gold,
                "prediction_no_memory": pred_no,
                "prediction_with_memory": pred_with,
                "pred_no": pred_no,
                "pred_with": pred_with,
                "gold": gold,
                "correct": correct_with,
                "correct_no": correct_no,
                "correct_with": correct_with,
                "flip_type": flip_type,
                "selected_indices": [int(x) for x in selected_indices],
                "selected_memory_ids": selected_memory_ids,
                "selected_memory_count": len(selected_memory_ids),
                "gold_logprob_no_memory": no_gold_score,
                "gold_logprob_with_memory": with_gold_score,
                "no_gold_score": no_gold_score,
                "with_gold_score": with_gold_score,
                "gold_logprob_delta": gold_logprob_delta,
                "clipped_gold_logprob_delta": clipped_gold_logprob_delta,
                "correctness_signal": correctness_signal,
                "paired_reward": config.paired_reward,
                "delta_clip": config.delta_clip,
                "reward_acc_part": reward_acc_part,
                "reward_delta_part": reward_delta_part,
                "reward_length_part": reward_length_part,
                "reward": reward,
            }
        )
    return torch.tensor(rewards, dtype=torch.float32), details


@dataclass
class GRPOMetrics:
    loss: float
    policy_loss: float
    kl_loss: float
    reward: float
    correct_rate: float
    gold_logprob_delta: float
    selected_memory_count: float
    skipped_group_rate: float


def write_jsonl(path: Path, row: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def train_one_epoch(
    model,
    ref_model,
    scorer,
    memories: List[Sample],
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    lr_scheduler,
    device: torch.device,
    *,
    epoch: int,
    num_generations: int,
    max_new_tokens: int,
    rollout_temperature: float,
    rollout_top_k: Optional[int],
    reward_config: MathRewardConfig,
    beta_kl: float,
    clip_eps: float,
    grad_clip: float,
    skip_uniform_correctness_groups: bool,
    skip_uniform_mode: str,
    skip_uniform_reward_std_threshold: float,
    include_empty_rollout: bool,
    include_greedy_rollout: bool,
    save_every_steps: int,
    step_checkpoint_dir: Optional[Path],
    step_metrics_log_path: Optional[Path],
    reward_log_path: Optional[Path],
    diagnostics_log_path: Optional[Path],
    global_step: int,
) -> Tuple[GRPOMetrics, int]:
    model.train()
    if ref_model is not None:
        ref_model.eval()

    total_loss = 0.0
    total_policy_loss = 0.0
    total_kl_loss = 0.0
    total_reward = 0.0
    total_correct = 0.0
    total_delta = 0.0
    total_length = 0.0
    total_steps = 0
    total_groups = 0
    total_skipped_groups = 0

    progress = tqdm(dataloader, desc=f"GRPO epoch {epoch}", ncols=100)
    for batch in progress:
        batch = move_tensor_batch_to_device(batch, device)
        batch_size = int(batch["query_emb"].shape[0])

        with torch.no_grad():
            sequences, old_logprobs, expanded_meta, rollout_types, rollout_stats = sample_group_rollouts(
                model,
                batch,
                num_generations=num_generations,
                max_new_tokens=max_new_tokens,
                temperature=rollout_temperature,
                top_k=rollout_top_k,
                include_empty_rollout=include_empty_rollout,
                include_greedy_rollout=include_greedy_rollout,
            )
        group_size = int(sequences.shape[0] // batch_size)

        parse_diagnostics = [
            parse_sequence_diagnostics(
                seq.detach().cpu().tolist(),
                eos_token_id=int(model.config.eos_token_id),
                candidate_token_offset=int(model.config.candidate_token_offset),
                max_candidate_count=len(meta["demo_candidates"]),
            )
            for seq, meta in zip(sequences, expanded_meta)
        ]
        selected_indices = [x["parsed_memory_indices"] for x in parse_diagnostics]

        rewards_cpu, reward_details = compute_math_rewards(
            scorer=scorer,
            memories=memories,
            query_samples=[m["query_sample"] for m in expanded_meta],
            all_demo_candidates=[m["demo_candidates"] for m in expanded_meta],
            all_selected_indices=selected_indices,
            config=reward_config,
        )
        rewards = rewards_cpu.to(device)
        for reward_item, parse_item, rollout_type in zip(
            reward_details,
            parse_diagnostics,
            rollout_types,
        ):
            reward_item["rollout_type"] = rollout_type
            parse_item["rollout_type"] = rollout_type

        grouped_rewards = rewards.view(batch_size, group_size)
        group_mean = grouped_rewards.mean(dim=1, keepdim=True)
        group_std_raw = grouped_rewards.std(dim=1, keepdim=True)
        group_std = group_std_raw.clamp(min=1e-6)
        advantages = ((grouped_rewards - group_mean) / group_std).reshape(-1).detach()

        group_diagnostics: List[Dict[str, Any]] = []
        for group_idx in range(batch_size):
            start = group_idx * group_size
            end = start + group_size
            group_rows = reward_details[start:end]
            sampled_group_rows = [
                row for row in group_rows if row.get("rollout_type") == "policy_sample"
            ]
            group_reward_values = [float(x["reward"]) for x in group_rows]
            group_correct_values = [float(x["correct_with"]) for x in group_rows]
            group_flip_values = [str(x["flip_type"]) for x in group_rows]
            sampled_group_correct_values = [
                float(x["correct_with"]) for x in sampled_group_rows
            ]
            sampled_group_flip_values = [
                str(x["flip_type"]) for x in sampled_group_rows
            ]
            policy_reward_values = [
                float(x["reward"])
                for x in group_rows
                if x.get("rollout_type") == "policy_sample"
            ]
            forced_empty_reward_values = [
                float(x["reward"])
                for x in group_rows
                if x.get("rollout_type") == "forced_empty"
            ]
            forced_greedy_reward_values = [
                float(x["reward"])
                for x in group_rows
                if x.get("rollout_type") == "forced_greedy"
            ]
            unique_rewards = {round(x, 8) for x in group_reward_values}
            group_reward_std_value = float(group_std_raw[group_idx].item())
            full_group_has_reward_signal = (
                group_reward_std_value > skip_uniform_reward_std_threshold
                and len(unique_rewards) > 1
            )
            forced_empty_reward = (
                forced_empty_reward_values[0] if forced_empty_reward_values else None
            )
            non_empty_reward_values = [
                float(x["reward"])
                for x in group_rows
                if x.get("rollout_type") != "forced_empty"
            ]
            max_non_empty_reward = (
                max(non_empty_reward_values) if non_empty_reward_values else None
            )
            diag = {
                "group_id": group_idx,
                "group_size": group_size,
                "policy_sample_count": sampled_group_flip_values.count("help")
                + sampled_group_flip_values.count("harm")
                + sampled_group_flip_values.count("both_correct")
                + sampled_group_flip_values.count("both_wrong"),
                "forced_empty_count": sum(
                    row.get("rollout_type") == "forced_empty" for row in group_rows
                ),
                "forced_greedy_count": sum(
                    row.get("rollout_type") == "forced_greedy" for row in group_rows
                ),
                "group_reward_mean": float(grouped_rewards[group_idx].mean().item()),
                "group_reward_std": group_reward_std_value,
                "group_reward_min": float(grouped_rewards[group_idx].min().item()),
                "group_reward_max": float(grouped_rewards[group_idx].max().item()),
                "group_num_unique_rewards": len(unique_rewards),
                "full_group_has_reward_signal": full_group_has_reward_signal,
                "skip_uniform_reward_std_threshold": skip_uniform_reward_std_threshold,
                "policy_reward_mean": float(np.mean(policy_reward_values)) if policy_reward_values else None,
                "policy_reward_min": float(np.min(policy_reward_values)) if policy_reward_values else None,
                "policy_reward_max": float(np.max(policy_reward_values)) if policy_reward_values else None,
                "forced_empty_reward": forced_empty_reward,
                "forced_greedy_reward": (
                    forced_greedy_reward_values[0] if forced_greedy_reward_values else None
                ),
                "max_non_empty_reward": max_non_empty_reward,
                "forced_empty_is_best_or_tied": (
                    forced_empty_reward is not None
                    and max_non_empty_reward is not None
                    and forced_empty_reward >= max_non_empty_reward
                ),
                "group_help_count": group_flip_values.count("help"),
                "group_harm_count": group_flip_values.count("harm"),
                "group_both_correct_count": group_flip_values.count("both_correct"),
                "group_both_wrong_count": group_flip_values.count("both_wrong"),
                "group_all_correct": all(x == 1.0 for x in group_correct_values),
                "group_all_wrong": all(x == 0.0 for x in group_correct_values),
                "group_no_help_harm": (
                    group_flip_values.count("help") == 0
                    and group_flip_values.count("harm") == 0
                ),
                "sampled_group_help_count": sampled_group_flip_values.count("help"),
                "sampled_group_harm_count": sampled_group_flip_values.count("harm"),
                "sampled_group_both_correct_count": sampled_group_flip_values.count("both_correct"),
                "sampled_group_both_wrong_count": sampled_group_flip_values.count("both_wrong"),
                "sampled_group_all_correct": (
                    bool(sampled_group_correct_values)
                    and all(x == 1.0 for x in sampled_group_correct_values)
                ),
                "sampled_group_all_wrong": (
                    bool(sampled_group_correct_values)
                    and all(x == 0.0 for x in sampled_group_correct_values)
                ),
                "sampled_group_no_help_harm": (
                    sampled_group_flip_values.count("help") == 0
                    and sampled_group_flip_values.count("harm") == 0
                ),
            }
            diag["legacy_sampled_correctness_skip"] = (
                skip_uniform_correctness_groups
                and diag["sampled_group_no_help_harm"]
            )
            diag["full_group_reward_skip"] = (
                skip_uniform_correctness_groups
                and not full_group_has_reward_signal
            )
            if skip_uniform_mode == "legacy_sampled_correctness":
                diag["group_skip_uniform"] = diag["legacy_sampled_correctness_skip"]
            elif skip_uniform_mode == "full_group_reward":
                diag["group_skip_uniform"] = diag["full_group_reward_skip"]
            else:
                raise ValueError(f"Unsupported skip_uniform_mode={skip_uniform_mode}")
            diag["skip_uniform_mode"] = skip_uniform_mode
            diag["group_skip_reason"] = (
                f"{skip_uniform_mode}:skip"
                if diag["group_skip_uniform"]
                else f"{skip_uniform_mode}:update"
            )
            group_diagnostics.append(diag)
            for rollout_offset in range(group_size):
                reward_details[start + rollout_offset].update(diag)

        group_update_mask_values = [
            not diag["group_skip_uniform"]
            for diag in group_diagnostics
        ]
        total_groups += len(group_update_mask_values)
        total_skipped_groups += sum(not x for x in group_update_mask_values)
        rollout_update_mask = (
            torch.tensor(group_update_mask_values, dtype=torch.bool, device=device)
            .unsqueeze(1)
            .expand(-1, group_size)
            .reshape(-1)
        )

        query_emb = (
            batch["query_emb"]
            .unsqueeze(1)
            .expand(-1, group_size, -1)
            .reshape(batch_size * group_size, -1)
        )
        cand_emb = (
            batch["cand_emb"]
            .unsqueeze(1)
            .expand(-1, group_size, -1, -1)
            .reshape(batch_size * group_size, batch["cand_emb"].shape[1], batch["cand_emb"].shape[2])
        )
        candidate_mask = (
            batch["candidate_mask"]
            .unsqueeze(1)
            .expand(-1, group_size, -1)
            .reshape(batch_size * group_size, -1)
        )

        current_logprobs = recompute_sequence_logprobs(
            model,
            query_emb=query_emb,
            cand_emb=cand_emb,
            candidate_mask=candidate_mask,
            sequences=sequences,
        )
        log_ratio = current_logprobs - old_logprobs.detach()
        ratio = torch.exp(log_ratio)
        unclipped_policy = ratio * advantages
        clipped_policy = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantages
        per_rollout_policy_loss = -torch.min(unclipped_policy, clipped_policy)
        valid_rollout_count = rollout_update_mask.float().sum().clamp_min(1.0)
        policy_loss = (
            per_rollout_policy_loss * rollout_update_mask.float()
        ).sum() / valid_rollout_count
        clip_fraction = ((ratio - 1.0).abs() > clip_eps).float().mean()

        kl_loss = torch.tensor(0.0, device=device)
        kl_to_ref_mean = torch.tensor(0.0, device=device)
        if ref_model is not None and beta_kl > 0:
            with torch.no_grad():
                ref_logprobs = recompute_sequence_logprobs(
                    ref_model,
                    query_emb=query_emb,
                    cand_emb=cand_emb,
                    candidate_mask=candidate_mask,
                    sequences=sequences,
                )
            ref_log_ratio = current_logprobs - ref_logprobs
            per_rollout_kl = torch.exp(ref_log_ratio) - ref_log_ratio - 1.0
            kl_loss = (
                per_rollout_kl * rollout_update_mask.float()
            ).sum() / valid_rollout_count
            kl_to_ref_mean = ref_log_ratio.mean()

        loss = policy_loss + beta_kl * kl_loss
        has_update_rollouts = bool(rollout_update_mask.any().item())
        grad_norm_value = 0.0
        if has_update_rollouts:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if grad_clip > 0:
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                grad_norm_value = float(grad_norm.item())
            optimizer.step()
            lr_scheduler.step()

        total_loss += float(loss.item())
        total_policy_loss += float(policy_loss.item())
        total_kl_loss += float(kl_loss.item())
        total_reward += float(rewards.mean().item())
        total_correct += float(np.mean([x["correct"] for x in reward_details]))
        total_delta += float(np.mean([x["gold_logprob_delta"] for x in reward_details]))
        total_length += float(np.mean([x["selected_memory_count"] for x in reward_details]))
        total_steps += 1
        global_step += 1

        if save_every_steps > 0 and global_step % save_every_steps == 0:
            if step_checkpoint_dir is None:
                raise ValueError("--save-every-steps requires a step checkpoint directory.")
            step_dir = step_checkpoint_dir / f"step_{global_step:06d}"
            save_model(model, step_dir)
            if step_metrics_log_path is not None:
                write_jsonl(
                    step_metrics_log_path,
                    {
                        "epoch": epoch,
                        "global_step": global_step,
                        "checkpoint": str(step_dir),
                        "loss_running_mean": total_loss / max(total_steps, 1),
                        "policy_loss_running_mean": total_policy_loss / max(total_steps, 1),
                        "kl_loss_running_mean": total_kl_loss / max(total_steps, 1),
                        "reward_running_mean": total_reward / max(total_steps, 1),
                        "correct_rate_running_mean": total_correct / max(total_steps, 1),
                        "gold_logprob_delta_running_mean": total_delta / max(total_steps, 1),
                        "selected_memory_count_running_mean": total_length / max(total_steps, 1),
                        "skipped_group_rate_running_mean": total_skipped_groups / max(total_groups, 1),
                    },
                )

        if reward_log_path is not None:
            for item, parse_diag in zip(reward_details, parse_diagnostics):
                payload = dict(item)
                payload.update(parse_diag)
                payload["epoch"] = epoch
                payload["global_step"] = global_step
                write_jsonl(reward_log_path, payload)

        if diagnostics_log_path is not None:
            group_stds = [x["group_reward_std"] for x in group_diagnostics]
            group_unique_counts = [x["group_num_unique_rewards"] for x in group_diagnostics]
            parse_count = max(len(parse_diagnostics), 1)
            diagnostic_payload = {
                "epoch": epoch,
                "global_step": global_step,
                "batch_size": batch_size,
                "num_generations": num_generations,
                "group_size": group_size,
                "include_empty_rollout": include_empty_rollout,
                "include_greedy_rollout": include_greedy_rollout,
                "group_reward_std_mean": float(np.mean(group_stds)) if group_stds else 0.0,
                "group_reward_std_min": float(np.min(group_stds)) if group_stds else 0.0,
                "group_reward_std_max": float(np.max(group_stds)) if group_stds else 0.0,
                "group_std_lt_1e_3_rate": float(np.mean([x < 1e-3 for x in group_stds])) if group_stds else 0.0,
                "group_std_lt_1e_2_rate": float(np.mean([x < 1e-2 for x in group_stds])) if group_stds else 0.0,
                "group_unique_reward_mean": float(np.mean(group_unique_counts)) if group_unique_counts else 0.0,
                "full_group_has_reward_signal_rate": float(np.mean([x["full_group_has_reward_signal"] for x in group_diagnostics])) if group_diagnostics else 0.0,
                "group_all_correct_rate": float(np.mean([x["group_all_correct"] for x in group_diagnostics])) if group_diagnostics else 0.0,
                "group_all_wrong_rate": float(np.mean([x["group_all_wrong"] for x in group_diagnostics])) if group_diagnostics else 0.0,
                "group_no_help_harm_rate": float(np.mean([x["group_no_help_harm"] for x in group_diagnostics])) if group_diagnostics else 0.0,
                "sampled_group_all_correct_rate": float(np.mean([x["sampled_group_all_correct"] for x in group_diagnostics])) if group_diagnostics else 0.0,
                "sampled_group_all_wrong_rate": float(np.mean([x["sampled_group_all_wrong"] for x in group_diagnostics])) if group_diagnostics else 0.0,
                "sampled_group_no_help_harm_rate": float(np.mean([x["sampled_group_no_help_harm"] for x in group_diagnostics])) if group_diagnostics else 0.0,
                "legacy_sampled_correctness_skip_rate": float(np.mean([x["legacy_sampled_correctness_skip"] for x in group_diagnostics])) if group_diagnostics else 0.0,
                "full_group_reward_skip_rate": float(np.mean([x["full_group_reward_skip"] for x in group_diagnostics])) if group_diagnostics else 0.0,
                "forced_empty_is_best_or_tied_rate": float(np.mean([x["forced_empty_is_best_or_tied"] for x in group_diagnostics])) if group_diagnostics else 0.0,
                "forced_empty_would_have_been_legacy_skipped_rate": float(np.mean([
                    x["forced_empty_is_best_or_tied"] and x["legacy_sampled_correctness_skip"]
                    for x in group_diagnostics
                ])) if group_diagnostics else 0.0,
                "group_skip_uniform_rate": float(np.mean([x["group_skip_uniform"] for x in group_diagnostics])) if group_diagnostics else 0.0,
                "skip_uniform_correctness_groups": skip_uniform_correctness_groups,
                "skip_uniform_mode": skip_uniform_mode,
                "skip_uniform_reward_std_threshold": skip_uniform_reward_std_threshold,
                "skipped_group_rate": float(np.mean([not x for x in group_update_mask_values])) if group_update_mask_values else 0.0,
                "updated_group_count": int(sum(group_update_mask_values)),
                "skipped_group_count": int(sum(not x for x in group_update_mask_values)),
                "updated_rollout_count": int(rollout_update_mask.sum().item()),
                "forced_empty_rate": float(np.mean([x.get("rollout_type") == "forced_empty" for x in reward_details])) if reward_details else 0.0,
                "forced_greedy_rate": float(np.mean([x.get("rollout_type") == "forced_greedy" for x in reward_details])) if reward_details else 0.0,
                "policy_sample_rate": float(np.mean([x.get("rollout_type") == "policy_sample" for x in reward_details])) if reward_details else 0.0,
                "duplicate_rate": sum(x["num_duplicate_tokens"] > 0 for x in parse_diagnostics) / parse_count,
                "invalid_rate": sum(x["num_invalid_tokens"] > 0 for x in parse_diagnostics) / parse_count,
                "no_eos_rate": sum(x["no_eos"] for x in parse_diagnostics) / parse_count,
                "tokens_after_eos_rate": sum(x["tokens_after_eos"] > 0 for x in parse_diagnostics) / parse_count,
                "raw_len_differs_from_parsed_len_rate": sum(x["raw_len_differs_from_parsed_len"] for x in parse_diagnostics) / parse_count,
                "parsed_empty_rate": sum(x["parsed_len"] == 0 for x in parse_diagnostics) / parse_count,
                "avg_raw_len": float(np.mean([x["raw_len"] for x in parse_diagnostics])) if parse_diagnostics else 0.0,
                "avg_parsed_len": float(np.mean([x["parsed_len"] for x in parse_diagnostics])) if parse_diagnostics else 0.0,
                "pre_update_logprob_diff_mean": float(log_ratio.mean().item()),
                "pre_update_logprob_diff_max_abs": float(log_ratio.abs().max().item()),
                "ratio_mean": float(ratio.mean().item()),
                "ratio_std": float(ratio.std().item()),
                "ratio_min": float(ratio.min().item()),
                "ratio_max": float(ratio.max().item()),
                "clip_fraction": float(clip_fraction.item()),
                "kl_loss": float(kl_loss.item()),
                "kl_to_ref_mean": float(kl_to_ref_mean.item()),
                "rollout_entropy_mean": rollout_stats.get("rollout_entropy_mean", 0.0),
                "grad_norm": grad_norm_value,
                "reward_mean": float(rewards.mean().item()),
                "reward_std": float(rewards.std().item()),
                "selected_memory_count_mean": float(np.mean([x["selected_memory_count"] for x in reward_details])),
                "help_rate": float(np.mean([x["flip_type"] == "help" for x in reward_details])),
                "harm_rate": float(np.mean([x["flip_type"] == "harm" for x in reward_details])),
                "both_correct_rate": float(np.mean([x["flip_type"] == "both_correct" for x in reward_details])),
                "both_wrong_rate": float(np.mean([x["flip_type"] == "both_wrong" for x in reward_details])),
            }
            write_jsonl(diagnostics_log_path, diagnostic_payload)

        progress.set_postfix(
            loss=f"{total_loss / max(total_steps, 1):.4f}",
            reward=f"{total_reward / max(total_steps, 1):.4f}",
            acc=f"{total_correct / max(total_steps, 1):.3f}",
            length=f"{total_length / max(total_steps, 1):.2f}",
            lr=f"{lr_scheduler.get_last_lr()[0]:.2e}",
        )

    return (
        GRPOMetrics(
            loss=total_loss / max(total_steps, 1),
            policy_loss=total_policy_loss / max(total_steps, 1),
            kl_loss=total_kl_loss / max(total_steps, 1),
            reward=total_reward / max(total_steps, 1),
            correct_rate=total_correct / max(total_steps, 1),
            gold_logprob_delta=total_delta / max(total_steps, 1),
            selected_memory_count=total_length / max(total_steps, 1),
            skipped_group_rate=total_skipped_groups / max(total_groups, 1),
        ),
        global_step,
    )


def save_model(model, output_dir: str | Path) -> None:
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(output_dir))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("GRPO fine-tune AMPO math-memory selector.")
    parser.add_argument("--sft-data", required=True)
    parser.add_argument("--memory-file", required=True)
    parser.add_argument("--memory-type", default="experience")
    parser.add_argument("--sft-model-path", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--expected-k", type=int, default=32)
    parser.add_argument("--shot-num", type=int, default=4)
    parser.add_argument("--max-decode-len", type=int, default=None)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--no-dedupe-query", action="store_true")

    parser.add_argument("--embed-model-path", default="mock")
    parser.add_argument("--embedding-device", default="cuda")
    parser.add_argument("--embedding-dtype", default="bf16")
    parser.add_argument("--embedding-max-length", type=int, default=1024)
    parser.add_argument("--embedding-batch-size", type=int, default=64)

    parser.add_argument("--llm-model-name", required=True)
    parser.add_argument("--scorer-backend", default="")
    parser.add_argument("--scorer-device", default="cuda")
    parser.add_argument("--scorer-dtype", default="bf16")
    parser.add_argument("--scorer-batch-size", type=int, default=8)
    parser.add_argument("--scorer-max-length", type=int, default=4096)
    parser.add_argument("--scorer-device-map", default=None)
    parser.add_argument("--scorer-max-memory", default=None)
    parser.add_argument("--prompt-template", default="correct_option_paren")

    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-generations", type=int, default=8)
    parser.add_argument("--rollout-temperature", type=float, default=1.0)
    parser.add_argument("--rollout-top-k", type=int, default=None)
    parser.add_argument("--reward-acc-weight", type=float, default=1.0)
    parser.add_argument("--reward-delta-weight", type=float, default=0.1)
    parser.add_argument("--reward-length-weight", type=float, default=0.1)
    parser.add_argument(
        "--paired-reward",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use correct_with - correct_no instead of correct_with as the accuracy reward.",
    )
    parser.add_argument(
        "--delta-clip",
        type=float,
        default=3.0,
        help="Clip gold logprob delta to [-value, value] before applying reward-delta-weight.",
    )
    parser.add_argument("--beta-kl", type=float, default=0.01)
    parser.add_argument("--clip-eps", type=float, default=0.2)
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument(
        "--skip-uniform-correctness-groups",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Enable query-group skipping. The exact rule is controlled by "
            "--skip-uniform-mode."
        ),
    )
    parser.add_argument(
        "--skip-uniform-mode",
        choices=["legacy_sampled_correctness", "full_group_reward"],
        default="full_group_reward",
        help=(
            "legacy_sampled_correctness skips when policy-sampled rollouts "
            "have no help/harm flip. full_group_reward skips only when "
            "the full rollout group has zero reward variance."
        ),
    )
    parser.add_argument(
        "--skip-uniform-reward-std-threshold",
        type=float,
        default=1e-6,
        help=(
            "Reward std threshold used by --skip-uniform-correctness-groups. "
            "Groups with std <= threshold are skipped."
        ),
    )
    parser.add_argument(
        "--include-empty-rollout",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Force an empty trajectory into every GRPO group and train it with its old-policy EOS logprob.",
    )
    parser.add_argument(
        "--include-greedy-rollout",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Force the current policy greedy trajectory into every GRPO group and train it with its old-policy logprob.",
    )
    parser.add_argument(
        "--save-every-steps",
        type=int,
        default=0,
        help="Save selector checkpoints every N optimizer/global steps. 0 disables step checkpoints.",
    )
    parser.add_argument("--lr-scheduler-type", default="linear")
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--warmup-ratio", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--disable-reward-log", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.num_generations < 2:
        raise ValueError("GRPO needs --num-generations >= 2 for group normalization.")
    args.max_decode_len = args.max_decode_len or (args.shot_num + 1)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "train_command.txt").write_text(" ".join(sys.argv) + "\n")
    (output_dir / "args.json").write_text(json.dumps(vars(args), ensure_ascii=False, indent=2))

    set_seed(args.seed)
    device = resolve_device(args.device)
    print(f"Selector device: {device}")

    sft_items = load_json_list(args.sft_data)
    if not args.no_dedupe_query:
        sft_items = dedupe_by_query_id(sft_items)
    if args.max_train_samples is not None:
        sft_items = sft_items[: args.max_train_samples]
    if not sft_items:
        raise ValueError("No GRPO training items loaded.")

    memories = load_memory_bank(args.memory_file, args.memory_type)
    if args.scorer_backend:
        os.environ["AMPO_SCORER_BACKEND"] = args.scorer_backend
    scorer = build_scorer(
        model_name=args.llm_model_name,
        device=args.scorer_device,
        dtype=args.scorer_dtype,
        batch_size=args.scorer_batch_size,
        max_length=args.scorer_max_length,
        device_map=args.scorer_device_map,
        max_memory=args.scorer_max_memory,
        use_chat_template=True,
        label_style="bare",
        prompt_template=args.prompt_template,
    )

    embedder = build_embedder(
        args.embed_model_path,
        device=args.embedding_device,
        dtype=args.embedding_dtype,
        max_length=args.embedding_max_length,
    )
    dataset = MathGRPODataset(
        sft_items,
        embedder=embedder,
        expected_k=args.expected_k,
        embedding_batch_size=args.embedding_batch_size,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_math_grpo,
    )

    model = CLSICLDecoder.from_pretrained(args.sft_model_path).to(device)
    ref_model = CLSICLDecoder.from_pretrained(args.sft_model_path).to(device)
    ref_model.eval()
    for param in ref_model.parameters():
        param.requires_grad_(False)

    if int(model.config.K) != args.expected_k:
        raise ValueError(
            f"--expected-k={args.expected_k} does not match checkpoint config.K={model.config.K}"
        )
    if args.max_decode_len > int(model.config.max_decode_len):
        raise ValueError(
            f"--max-decode-len={args.max_decode_len} exceeds checkpoint "
            f"config.max_decode_len={model.config.max_decode_len}"
        )

    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    num_training_steps = len(dataloader) * args.epochs
    warmup_steps = args.warmup_steps or int(num_training_steps * args.warmup_ratio)
    warmup_steps = min(warmup_steps, num_training_steps)
    lr_scheduler = get_scheduler(
        args.lr_scheduler_type,
        optimizer=optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=num_training_steps,
    )

    reward_config = MathRewardConfig(
        reward_acc_weight=args.reward_acc_weight,
        reward_delta_weight=args.reward_delta_weight,
        reward_length_weight=args.reward_length_weight,
        paired_reward=args.paired_reward,
        delta_clip=args.delta_clip,
    )
    reward_log_path = None if args.disable_reward_log else output_dir / "reward_log.jsonl"
    diagnostics_log_path = None if args.disable_reward_log else output_dir / "diagnostics_log.jsonl"
    step_checkpoint_dir = output_dir / "steps" if args.save_every_steps > 0 else None
    step_metrics_log_path = output_dir / "step_metrics.jsonl" if args.save_every_steps > 0 else None
    metrics_path = output_dir / "metrics.jsonl"
    global_step = 0
    best_reward = -float("inf")

    start_time = time.time()
    for epoch in range(1, args.epochs + 1):
        metrics, global_step = train_one_epoch(
            model=model,
            ref_model=ref_model,
            scorer=scorer,
            memories=memories,
            dataloader=dataloader,
            optimizer=optimizer,
            lr_scheduler=lr_scheduler,
            device=device,
            epoch=epoch,
            num_generations=args.num_generations,
            max_new_tokens=args.max_decode_len,
            rollout_temperature=args.rollout_temperature,
            rollout_top_k=args.rollout_top_k,
            reward_config=reward_config,
            beta_kl=args.beta_kl,
            clip_eps=args.clip_eps,
            grad_clip=args.grad_clip,
            skip_uniform_correctness_groups=args.skip_uniform_correctness_groups,
            skip_uniform_mode=args.skip_uniform_mode,
            skip_uniform_reward_std_threshold=args.skip_uniform_reward_std_threshold,
            include_empty_rollout=args.include_empty_rollout,
            include_greedy_rollout=args.include_greedy_rollout,
            save_every_steps=args.save_every_steps,
            step_checkpoint_dir=step_checkpoint_dir,
            step_metrics_log_path=step_metrics_log_path,
            reward_log_path=reward_log_path,
            diagnostics_log_path=diagnostics_log_path,
            global_step=global_step,
        )
        row = {
            "epoch": epoch,
            "global_step": global_step,
            **asdict(metrics),
            "lr": lr_scheduler.get_last_lr()[0],
            "elapsed_sec": time.time() - start_time,
        }
        write_jsonl(metrics_path, row)
        print(json.dumps(row, ensure_ascii=False, indent=2))

        save_model(model, output_dir / "last")
        if metrics.reward > best_reward:
            best_reward = metrics.reward
            save_model(model, output_dir / "best")
            print(f"Saved best model by epoch reward={best_reward:.6f}")

    save_model(model, output_dir / "final")
    summary = {
        "sft_data": args.sft_data,
        "memory_file": args.memory_file,
        "sft_model_path": args.sft_model_path,
        "output_dir": str(output_dir),
        "train_items": len(dataset),
        "expected_k": args.expected_k,
        "num_generations": args.num_generations,
        "include_empty_rollout": args.include_empty_rollout,
        "include_greedy_rollout": args.include_greedy_rollout,
        "paired_reward": args.paired_reward,
        "delta_clip": args.delta_clip,
        "reward_length_weight": args.reward_length_weight,
        "save_every_steps": args.save_every_steps,
        "skip_uniform_correctness_groups": args.skip_uniform_correctness_groups,
        "skip_uniform_mode": args.skip_uniform_mode,
        "skip_uniform_reward_std_threshold": args.skip_uniform_reward_std_threshold,
        "best_reward": best_reward,
        "elapsed_sec": time.time() - start_time,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2)
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
