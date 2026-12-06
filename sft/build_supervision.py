from __future__ import annotations


import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from tqdm import tqdm


THIS_FILE = Path(__file__).resolve()
REPO_ROOT = THIS_FILE.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ampo.data.math import (
    LETTERS,
    load_experiences,
    load_mmlu_pro_math_split,
    query_to_text,
)
from ampo.retrieval.candidates import BM25Index, random_candidate_ids
from ampo.retrieval.embeddings import build_embedder
from ampo.scoring.choice import QwenChoiceScorer, VLLMServerChoiceScorer


Sample = Dict[str, Any]
CANDIDATE_TOKEN_OFFSET = 0


@dataclass
class BeamState:
    indices: Tuple[int, ...]
    score: float
    stopped: bool = False


def save_json_atomic(data: Any, output_path: str | Path) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, path)


def append_jsonl(path: str | Path, row: Dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def format_memory_for_retrieval(memory: Sample) -> str:
    return str(memory.get("text", "")).strip()


def load_memory_bank(memory_file: str, memory_type: str) -> List[Sample]:


    path = Path(memory_file)
    if path.suffix.lower() != ".jsonl":
        return load_experiences(memory_file)

    memories: List[Sample] = []
    with path.open(encoding="utf-8") as f:
        for memory_id, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            label = str(
                row.get("case_label", row.get("label", row.get("outcome", "case")))
            ).strip().lower()
            is_positive = label.startswith("pos") or label in {"1", "true", "success"}
            prefix = "CP" if is_positive else "CN"
            source_id = str(row.get("source_id", f"{prefix}{memory_id}"))
            problem = str(row.get("case", row.get("problem", row.get("question", "")))).strip()
            plan = str(row.get("plan", row.get("solution", ""))).strip()
            outcome = (
                "This case was successful."
                if is_positive
                else "This case was unsuccessful or negative."
            )
            text = (
                f"Case type: {'positive' if is_positive else 'negative'}\n"
                f"Source problem:\n{problem}\n\n"
                f"Plan:\n{plan}\n\n"
                f"Outcome:\n{outcome}"
            ).strip()
            memories.append(
                {
                    "memory_id": len(memories),
                    "source_id": source_id,
                    "text": text,
                    "raw_case_label": label,
                    "memory_bank_type": memory_type,
                }
            )
    if not memories:
        raise ValueError(f"No memories loaded from JSONL memory bank: {memory_file}")
    return memories


def get_query_uid(query: Sample) -> int:
    return int(query.get("query_id", query.get("question_id", 0)))


def make_decoder_labels(
    indices: Sequence[int],
    *,
    eos_token_id: int,
    max_decode_len: int,
    candidate_token_offset: int = CANDIDATE_TOKEN_OFFSET,
) -> List[int]:
    labels = [int(index) + candidate_token_offset for index in indices]
    labels.append(eos_token_id)
    if len(labels) > max_decode_len:
        labels = labels[:max_decode_len]
    labels.extend([eos_token_id] * (max_decode_len - len(labels)))
    return labels


class MathOptionProbabilityScorer:


    def __init__(self, scorer: Any, memories: List[Sample]) -> None:
        self.scorer = scorer
        self.memories = memories

    def _label_text(self, label: str) -> str:
        if hasattr(self.scorer, "_label_text"):
            return str(self.scorer._label_text(label))
        return label

    def _score_option_logprobs(
        self,
        prompts: List[str],
        label_texts: List[str],
    ) -> List[List[float]]:
        if hasattr(self.scorer, "_score_next_token_labels"):
            return self.scorer._score_next_token_labels(prompts, label_texts)
        if hasattr(self.scorer, "_score_labels"):
            prompt_labels = [
                (prompt, label_text)
                for prompt in prompts
                for label_text in label_texts
            ]
            flat_scores = self.scorer._score_labels(prompt_labels)
            width = len(label_texts)
            return [
                flat_scores[start : start + width]
                for start in range(0, len(flat_scores), width)
            ]
        raise TypeError(
            f"Unsupported scorer backend: {type(self.scorer).__name__}; "
            "expected _score_next_token_labels or _score_labels"
        )

    def score_sequences(
        self,
        query: Sample,
        memory_id_sequences: Sequence[Sequence[int]],
    ) -> List[float]:
        labels = LETTERS[: len(query["options"])]
        gold = str(query["answer"]).strip().upper()
        if gold not in labels:
            raise ValueError(f"Gold answer {gold!r} is not in labels={labels}")
        label_texts = [self._label_text(label) for label in labels]
        if hasattr(self.scorer, "_single_token_label_ids") and not self.scorer._single_token_label_ids(label_texts):
            raise ValueError(
                "AMPO math scorer currently requires option labels to be single tokens"
            )

        prompts = [
            self.scorer._render_prompt(query, list(memory_ids), self.memories)
            for memory_ids in memory_id_sequences
        ]
        logprob_rows = self._score_option_logprobs(prompts, label_texts)
        gold_index = labels.index(gold)
        probs: List[float] = []
        for row in logprob_rows:
            row_tensor = torch.tensor(row, dtype=torch.float32)
            option_probs = torch.softmax(row_tensor, dim=-1)
            probs.append(float(option_probs[gold_index].item()))
        return probs


def score_demo_sequence(
    scorer: MathOptionProbabilityScorer,
    query: Sample,
    demo_sequence: Sequence[Sample],
) -> float:
    memory_ids = [int(memory["memory_id"]) for memory in demo_sequence]
    return scorer.score_sequences(query, [memory_ids])[0]


def beam_search_gold_demo_indices(
    scorer: MathOptionProbabilityScorer,
    query_sample: Sample,
    demo_candidates: Sequence[Sample],
    *,
    beam_size: int = 5,
    k1: int = 4,
) -> Tuple[List[int], float, List[Dict[str, Any]], float]:
    if beam_size <= 0:
        raise ValueError(f"beam_size must be positive, got {beam_size}")
    if k1 <= 0:
        raise ValueError(f"k1 must be positive, got {k1}")
    if not demo_candidates:
        raise ValueError("demo_candidates must be non-empty")

    eos_token_id = len(demo_candidates) + CANDIDATE_TOKEN_OFFSET + 1
    empty_score = scorer.score_sequences(query_sample, [[]])[0]
    beams = [BeamState(indices=tuple(), score=empty_score, stopped=False)]
    top_first_step_action_ids: Optional[List[int]] = None

    for step in range(k1):
        expanded: List[BeamState] = []
        for beam in beams:
            if beam.stopped:
                expanded.append(beam)
                continue

            used = set(beam.indices)
            if step == 0:
                candidate_action_ids = list(range(len(demo_candidates)))
            else:
                candidate_action_ids = [
                    action_id
                    for action_id in (top_first_step_action_ids or [])
                    if action_id not in used
                ]

            beam_expansions: List[BeamState] = [
                BeamState(indices=beam.indices, score=beam.score, stopped=True)
            ]
            new_indices_list: List[Tuple[int, ...]] = []
            for action_id in candidate_action_ids:
                if action_id in used:
                    continue
                new_indices_list.append(beam.indices + (action_id,))

            if new_indices_list:
                memory_id_sequences = [
                    [int(demo_candidates[i]["memory_id"]) for i in new_indices]
                    for new_indices in new_indices_list
                ]
                scores = scorer.score_sequences(query_sample, memory_id_sequences)
                for new_indices, score in zip(new_indices_list, scores):
                    beam_expansions.append(
                        BeamState(indices=new_indices, score=score, stopped=False)
                    )

            beam_expansions.sort(key=lambda x: x.score, reverse=True)
            if step == 0 and len(beam.indices) == 0:
                top_first_step_action_ids = [
                    state.indices[-1] for state in beam_expansions if state.indices
                ][: beam_size * 3]
            expanded.extend(beam_expansions[: beam_size * 3])

        expanded.sort(key=lambda x: x.score, reverse=True)
        beams = expanded[:beam_size]
        if all(beam.stopped for beam in beams):
            break

    final_beams = sorted(beams, key=lambda x: x.score, reverse=True)[:beam_size]
    best = final_beams[0]
    top_sequences = []
    for beam in final_beams:
        memory_ids = [int(demo_candidates[i]["memory_id"]) for i in beam.indices]
        top_sequences.append(
            {
                "indices": list(beam.indices),
                "memory_ids": memory_ids,
                "labels": make_decoder_labels(
                    beam.indices,
                    eos_token_id=eos_token_id,
                    max_decode_len=k1 + 1,
                ),
                "score": beam.score,
                "stopped_by_eos": beam.stopped,
                "length": len(beam.indices),
            }
        )
    return list(best.indices), best.score, top_sequences, empty_score


def build_sft_item(
    scorer: MathOptionProbabilityScorer,
    query_sample: Sample,
    demo_candidates: Sequence[Sample],
    *,
    beam_size: int,
    k1: int,
    retrieval_mode: str,
    memory_type: str,
    repeat_id: int = 0,
    repeat_count: int = 1,
) -> Dict[str, Any]:
    K = len(demo_candidates)
    eos_token_id = K + CANDIDATE_TOKEN_OFFSET + 1
    best_indices, best_score, top_beam_sequences, empty_score = (
        beam_search_gold_demo_indices(
            scorer=scorer,
            query_sample=query_sample,
            demo_candidates=demo_candidates,
            beam_size=beam_size,
            k1=k1,
        )
    )
    decoder_labels = make_decoder_labels(
        best_indices,
        eos_token_id=eos_token_id,
        max_decode_len=k1 + 1,
    )
    candidate_ids = [int(cand["memory_id"]) for cand in demo_candidates]
    return {
        "uid": get_query_uid(query_sample),
        "query_id": get_query_uid(query_sample),
        "question_id": query_sample.get("question_id"),
        "question": query_sample["question"],
        "options": query_sample["options"],
        "answer": query_sample["answer"],
        "answer_index": query_sample.get("answer_index"),
        "category": query_sample.get("category", "math"),
        "memory_type": memory_type,
        "candidate_mode": retrieval_mode,
        "repeat_id": repeat_id,
        "repeat_count": repeat_count,
        "candidate_ids": candidate_ids,
        "demo_candidates": [
            {
                "candidate_index": i,
                "uid": int(cand["memory_id"]),
                "memory_id": int(cand["memory_id"]),
                "source_id": cand.get("source_id"),
                "text": cand["text"],
                "retrieval_score": cand.get("retrieval_score"),
            }
            for i, cand in enumerate(demo_candidates)
        ],
        "selected_demo_indices": best_indices,
        "selected_memory_ids": [candidate_ids[i] for i in best_indices],
        "labels": list(decoder_labels),
        "decoder_labels": list(decoder_labels),
        "eos_token_id": eos_token_id,
        "empty_score": empty_score,
        "label_score": best_score,
        "top_beam_sequences": top_beam_sequences,
        "top_5_beam_sequences": top_beam_sequences,
        "beam_size": beam_size,
        "k1": k1,
        "max_decode_len": len(decoder_labels),
        "decoder_input_schema": {
            "candidate_token_offset": CANDIDATE_TOKEN_OFFSET,
            "candidate_tokens": "[0]..[K-1] map to demo_candidates[0]..demo_candidates[K-1]",
            "bos_token_id": K + CANDIDATE_TOKEN_OFFSET,
            "eos_token_id": eos_token_id,
            "decoder_labels": "candidate special-token ids followed by eos_token_id=K+1; EOS pads remaining positions",
        },
        "score_type": "gold_option_set_probability",
        "prompt_mode": "math_io_correct_option_paren",
    }


def load_existing_items(output_path: Path) -> List[Dict[str, Any]]:
    if not output_path.exists():
        return []
    with output_path.open(encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return data
    if isinstance(data, dict) and isinstance(data.get("data"), list):
        return data["data"]
    raise ValueError(f"Unsupported existing output schema: {output_path}")


def query_ids_hash(queries: Sequence[Sample]) -> Tuple[List[int], str]:
    query_ids = [get_query_uid(query) for query in queries]
    digest = hashlib.sha1(
        ",".join(str(query_id) for query_id in query_ids).encode("utf-8")
    ).hexdigest()[:12]
    return query_ids, digest


def build_semantic_candidates(
    queries: List[Sample],
    memories: List[Sample],
    *,
    memory_type: str,
    embed_model: str,
    embed_device: str,
    embed_dtype: str,
    embed_batch_size: int,
    embed_max_length: int,
    candidate_num: int,
    repeat_id: int,
    repeat_count: int,
    cache_dir: Path,
    trust_remote_code: bool,
) -> Tuple[List[List[Dict[str, Any]]], Path]:
    if repeat_id < 0:
        raise ValueError(f"repeat_id must be non-negative, got {repeat_id}")
    if repeat_count <= 0:
        raise ValueError(f"repeat_count must be positive, got {repeat_count}")
    if repeat_id >= repeat_count:
        raise ValueError(
            f"repeat_id={repeat_id} must be smaller than repeat_count={repeat_count}"
        )
    semantic_pool_size = candidate_num * repeat_count
    if semantic_pool_size > len(memories):
        raise ValueError(
            f"semantic_pool_size={semantic_pool_size} exceeds memory_count={len(memories)}"
        )
    cache_dir.mkdir(parents=True, exist_ok=True)
    safe_name = (
        embed_model.replace("/", "__")
        .replace(":", "_")
        .replace(".", "_")
        .replace("-", "_")
    )
    query_ids, query_hash = query_ids_hash(queries)
    cache_path = cache_dir / (
        f"ampo_math_{memory_type}_semantic{candidate_num}_pool{semantic_pool_size}_"
        f"{safe_name}_q{len(queries)}_m{len(memories)}_qh{query_hash}.pt"
    )
    if cache_path.exists():
        payload = torch.load(cache_path, map_location="cpu")
        cached_query_ids = [int(query_id) for query_id in payload.get("query_ids", [])]
        if cached_query_ids != query_ids:
            raise ValueError(
                "Semantic candidate cache query_ids do not match current shard: "
                f"{cache_path}. Rebuild cache or use a different --cache-dir."
            )
        if int(payload.get("candidate_num", -1)) != candidate_num:
            raise ValueError(
                "Semantic candidate cache candidate_num does not match current request: "
                f"{cache_path}"
            )
        if int(payload.get("semantic_pool_size", -1)) != semantic_pool_size:
            raise ValueError(
                "Semantic candidate cache semantic_pool_size does not match current request: "
                f"{cache_path}"
            )
        if int(payload.get("repeat_count", -1)) != repeat_count:
            raise ValueError(
                "Semantic candidate cache repeat_count does not match current request: "
                f"{cache_path}"
            )
        if int(payload.get("memory_count", -1)) != len(memories):
            raise ValueError(
                "Semantic candidate cache memory_count does not match current request: "
                f"{cache_path}"
            )
        top_indices = payload["top_indices"]
        top_scores = payload["top_scores"]
    else:
        embedder = build_embedder(
            model_name=embed_model,
            device=embed_device,
            dtype=embed_dtype,
            max_length=embed_max_length,
        )
        query_texts = [query_to_text(query) for query in queries]
        memory_texts = [format_memory_for_retrieval(memory) for memory in memories]
        query_embs = embedder.encode(query_texts, batch_size=embed_batch_size)
        memory_embs = embedder.encode(memory_texts, batch_size=embed_batch_size)
        del embedder
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        scores = F.normalize(query_embs.float(), dim=-1) @ F.normalize(
            memory_embs.float(), dim=-1
        ).T
        top = torch.topk(scores, k=semantic_pool_size, dim=-1)
        top_indices = top.indices.cpu()
        top_scores = top.values.cpu()
        torch.save(
            {
                "top_indices": top_indices,
                "top_scores": top_scores,
                "embed_model": embed_model,
                "candidate_num": candidate_num,
                "semantic_pool_size": semantic_pool_size,
                "repeat_count": repeat_count,
                "query_count": len(queries),
                "query_ids": query_ids,
                "query_ids_hash": query_hash,
                "memory_count": len(memories),
            },
            cache_path,
        )

    all_candidates: List[List[Dict[str, Any]]] = []
    start = repeat_id * candidate_num
    end = start + candidate_num
    for row_indices, row_scores in zip(top_indices.tolist(), top_scores.tolist()):
        candidates = []
        for rank, (idx, score) in enumerate(zip(row_indices[start:end], row_scores[start:end])):
            memory = dict(memories[int(idx)])
            memory["retrieval_score"] = float(score)
            memory["retrieval_rank"] = start + rank
            memory["semantic_repeat_id"] = repeat_id
            memory["semantic_pool_size"] = semantic_pool_size
            candidates.append(memory)
        all_candidates.append(candidates)
    return all_candidates, cache_path


def build_random_candidates(
    queries: List[Sample],
    memories: List[Sample],
    *,
    candidate_num: int,
    seed: int,
    repeat_id: int,
    repeat_count: int,
) -> List[List[Dict[str, Any]]]:
    if repeat_id < 0:
        raise ValueError(f"repeat_id must be non-negative, got {repeat_id}")
    if repeat_count <= 0:
        raise ValueError(f"repeat_count must be positive, got {repeat_count}")
    if repeat_id >= repeat_count:
        raise ValueError(
            f"repeat_id={repeat_id} must be smaller than repeat_count={repeat_count}"
        )
    random_pool_size = candidate_num * repeat_count
    if random_pool_size > len(memories):
        raise ValueError(
            f"random_pool_size={random_pool_size} exceeds memory_count={len(memories)}"
        )
    start = repeat_id * candidate_num
    end = start + candidate_num
    all_candidates: List[List[Dict[str, Any]]] = []
    for query in queries:
        ids = random_candidate_ids(
            get_query_uid(query),
            len(memories),
            random_pool_size,
            seed,
        )
        candidates = []
        for rank, idx in enumerate(ids[start:end]):
            memory = dict(memories[int(idx)])
            memory["retrieval_score"] = None
            memory["retrieval_rank"] = start + rank
            memory["random_repeat_id"] = repeat_id
            memory["random_pool_size"] = random_pool_size
            candidates.append(memory)
        all_candidates.append(candidates)
    return all_candidates


def build_bm25_candidates(
    queries: List[Sample],
    memories: List[Sample],
    *,
    candidate_num: int,
    repeat_id: int,
    repeat_count: int,
) -> List[List[Dict[str, Any]]]:
    if repeat_id < 0:
        raise ValueError(f"repeat_id must be non-negative, got {repeat_id}")
    if repeat_count <= 0:
        raise ValueError(f"repeat_count must be positive, got {repeat_count}")
    if repeat_id >= repeat_count:
        raise ValueError(
            f"repeat_id={repeat_id} must be smaller than repeat_count={repeat_count}"
        )
    bm25_pool_size = candidate_num * repeat_count
    if bm25_pool_size > len(memories):
        raise ValueError(
            f"bm25_pool_size={bm25_pool_size} exceeds memory_count={len(memories)}"
        )
    index = BM25Index([format_memory_for_retrieval(memory) for memory in memories])
    start = repeat_id * candidate_num
    end = start + candidate_num
    all_candidates: List[List[Dict[str, Any]]] = []
    for query in queries:
        ids = index.topk(query_to_text(query), bm25_pool_size)
        candidates = []
        for rank, idx in enumerate(ids[start:end]):
            memory = dict(memories[int(idx)])
            memory["retrieval_score"] = float(bm25_pool_size - (start + rank))
            memory["retrieval_rank"] = start + rank
            memory["bm25_repeat_id"] = repeat_id
            memory["bm25_pool_size"] = bm25_pool_size
            candidates.append(memory)
        all_candidates.append(candidates)
    return all_candidates


def build_candidates(
    queries: List[Sample],
    memories: List[Sample],
    *,
    memory_type: str,
    candidate_mode: str,
    candidate_num: int,
    seed: int,
    repeat_id: int,
    repeat_count: int,
    cache_dir: Path,
    embed_model: str,
    embed_device: str,
    embed_dtype: str,
    embed_batch_size: int,
    embed_max_length: int,
    trust_remote_code: bool,
) -> Tuple[List[List[Dict[str, Any]]], Optional[Path]]:
    if candidate_mode == "semantic":
        return build_semantic_candidates(
            queries,
            memories,
            memory_type=memory_type,
            embed_model=embed_model,
            embed_device=embed_device,
            embed_dtype=embed_dtype,
            embed_batch_size=embed_batch_size,
            embed_max_length=embed_max_length,
            candidate_num=candidate_num,
            repeat_id=repeat_id,
            repeat_count=repeat_count,
            cache_dir=cache_dir,
            trust_remote_code=trust_remote_code,
        )
    if candidate_mode == "random":
        return (
            build_random_candidates(
                queries,
                memories,
                candidate_num=candidate_num,
                seed=seed,
                repeat_id=repeat_id,
                repeat_count=repeat_count,
            ),
            None,
        )
    if candidate_mode == "bm25":
        return (
            build_bm25_candidates(
                queries,
                memories,
                candidate_num=candidate_num,
                repeat_id=repeat_id,
                repeat_count=repeat_count,
            ),
            None,
        )
    raise ValueError(f"Unsupported candidate_mode: {candidate_mode}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build AMPO-style math-memory SFT data with configurable memory retrieval."
    )
    parser.add_argument("--experience-file", default=None)
    parser.add_argument("--memory-file", default=None)
    parser.add_argument(
        "--memory-type",
        choices=["experience", "case", "mixed"],
        default="experience",
    )
    parser.add_argument(
        "--candidate-mode",
        choices=["random", "semantic", "bm25"],
        default="semantic",
    )
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--timing-file", default=None)
    parser.add_argument("--summary-file", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--anchor-total", type=int, default=1000)
    parser.add_argument("--anchor-limit", type=int, default=1000)
    parser.add_argument("--anchor-start", type=int, default=0)
    parser.add_argument("--candidate-num", type=int, default=32)
    parser.add_argument(
        "--repeat-id",
        type=int,
        default=0,
        help=(
            "Repeat/chunk id for expanding one 5k AMPO supervision file to 20k. "
            "For semantic retrieval, repeat_id selects the chunk "
            "[repeat_id*candidate_num, (repeat_id+1)*candidate_num) from top "
            "candidate_num*repeat_count candidates."
        ),
    )
    parser.add_argument(
        "--repeat-count",
        type=int,
        default=1,
        help=(
            "Number of candidate-pool repeats. Use 4 with candidate_num=32 to "
            "build semantic top128 split into four semantic32 chunks."
        ),
    )
    parser.add_argument("--beam-size", type=int, default=5)
    parser.add_argument("--k1", type=int, default=4)
    parser.add_argument("--save-every", type=int, default=5)
    parser.add_argument(
        "--precompute-candidates-only",
        action="store_true",
        help="Only build candidate cache/list, then exit before loading scorer.",
    )
    parser.add_argument(
        "--scorer-backend",
        choices=["transformers", "vllm"],
        default="transformers",
    )
    parser.add_argument("--scorer-model", required=True)
    parser.add_argument("--scorer-device", default="cuda")
    parser.add_argument("--scorer-dtype", default="bf16")
    parser.add_argument("--scorer-batch-size", type=int, default=16)
    parser.add_argument("--scorer-max-length", type=int, default=4096)
    parser.add_argument("--scorer-device-map", default=None)
    parser.add_argument("--scorer-max-memory", default=None)
    parser.add_argument("--embedding-model", required=True)
    parser.add_argument("--embedding-device", default="cuda")
    parser.add_argument("--embedding-dtype", default="bf16")
    parser.add_argument("--embedding-batch-size", type=int, default=64)
    parser.add_argument("--embedding-max-length", type=int, default=1024)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--mock-data", action="store_true")
    parser.add_argument("--mock-records", type=int, default=20)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.memory_file is None:
        args.memory_file = args.experience_file
    if args.memory_file is None:
        raise ValueError("Either --memory-file or --experience-file must be provided")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    start_time = time.time()
    output_path = Path(args.output_path)
    timing_file = Path(args.timing_file) if args.timing_file else None
    summary_file = Path(args.summary_file) if args.summary_file else None
    cache_dir = Path(args.cache_dir)

    train_queries, _test_queries = load_mmlu_pro_math_split(
        seed=args.seed,
        train_ratio=args.train_ratio,
        mock_data=args.mock_data,
        mock_records=args.mock_records,
    )
    anchor_queries = train_queries[: args.anchor_total]
    shard_queries = anchor_queries[args.anchor_start : args.anchor_start + args.anchor_limit]
    memories = load_memory_bank(args.memory_file, args.memory_type)

    existing_items = load_existing_items(output_path)
    completed = {
        (int(item["query_id"]), int(item.get("repeat_id", 0)))
        for item in existing_items
    }
    sft_data = list(existing_items)

    t0 = time.time()
    all_candidates, candidate_cache = build_candidates(
        shard_queries,
        memories,
        memory_type=args.memory_type,
        candidate_mode=args.candidate_mode,
        seed=args.seed,
        repeat_id=args.repeat_id,
        repeat_count=args.repeat_count,
        embed_model=args.embedding_model,
        embed_device=args.embedding_device,
        embed_dtype=args.embedding_dtype,
        embed_batch_size=args.embedding_batch_size,
        embed_max_length=args.embedding_max_length,
        candidate_num=args.candidate_num,
        cache_dir=cache_dir,
        trust_remote_code=args.trust_remote_code,
    )
    if timing_file:
        append_jsonl(
            timing_file,
            {
                "timestamp": time.time(),
                "stage": "semantic_retrieval",
                "elapsed_sec": time.time() - t0,
                "candidate_mode": args.candidate_mode,
                "candidate_cache": str(candidate_cache) if candidate_cache else None,
                "query_count": len(shard_queries),
                "anchor_total": args.anchor_total,
                "anchor_start": args.anchor_start,
                "anchor_limit": args.anchor_limit,
                "candidate_num": args.candidate_num,
                "repeat_id": args.repeat_id,
                "repeat_count": args.repeat_count,
            },
        )

    if args.precompute_candidates_only:
        summary = {
            "output_path": str(output_path),
            "items": len(sft_data),
            "anchor_total": args.anchor_total,
            "anchor_start": args.anchor_start,
            "anchor_limit": args.anchor_limit,
            "memory_file": args.memory_file,
            "memory_type": args.memory_type,
            "candidate_mode": f"{args.candidate_mode}{args.candidate_num}",
            "candidate_num": args.candidate_num,
            "repeat_id": args.repeat_id,
            "repeat_count": args.repeat_count,
            "embedding_model": args.embedding_model,
            "candidate_cache": str(candidate_cache) if candidate_cache else None,
            "precompute_candidates_only": True,
            "elapsed_sec": time.time() - start_time,
        }
        if summary_file:
            save_json_atomic(summary, summary_file)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    if args.scorer_backend == "transformers":
        scorer_backend = QwenChoiceScorer(
            model_name=args.scorer_model,
            device=args.scorer_device,
            dtype=args.scorer_dtype,
            batch_size=args.scorer_batch_size,
            max_length=args.scorer_max_length,
            trust_remote_code=args.trust_remote_code,
            use_chat_template=True,
            label_style="bare",
            prompt_template="correct_option_paren",
            device_map=args.scorer_device_map,
            max_memory=args.scorer_max_memory,
        )
    else:
        scorer_backend = VLLMServerChoiceScorer(
            model_name=args.scorer_model,
            max_length=args.scorer_max_length,
            use_chat_template=True,
            label_style="bare",
            prompt_template="correct_option_paren",
        )
    scorer = MathOptionProbabilityScorer(scorer_backend, memories)

    for query, candidates in tqdm(
        list(zip(shard_queries, all_candidates)),
        total=len(shard_queries),
        desc="Building AMPO math SFT",
        ncols=100,
    ):
        query_id = get_query_uid(query)
        if (query_id, args.repeat_id) in completed:
            continue
        q_start = time.time()
        item = build_sft_item(
            scorer=scorer,
            query_sample=query,
            demo_candidates=candidates,
            beam_size=args.beam_size,
            k1=args.k1,
            retrieval_mode=f"{args.candidate_mode}{args.candidate_num}",
            memory_type=args.memory_type,
            repeat_id=args.repeat_id,
            repeat_count=args.repeat_count,
        )
        sft_data.append(item)
        if timing_file:
            append_jsonl(
                timing_file,
                {
                    "timestamp": time.time(),
                    "stage": "query_total",
                    "query_id": query_id,
                    "elapsed_sec": time.time() - q_start,
                    "candidate_num": args.candidate_num,
                    "candidate_mode": args.candidate_mode,
                    "repeat_id": args.repeat_id,
                    "repeat_count": args.repeat_count,
                    "beam_size": args.beam_size,
                    "k1": args.k1,
                    "top_score": item["label_score"],
                    "empty_score": item["empty_score"],
                },
            )
        if args.save_every > 0 and len(sft_data) % args.save_every == 0:
            save_json_atomic(sft_data, output_path)

    save_json_atomic(sft_data, output_path)
    summary = {
        "output_path": str(output_path),
        "items": len(sft_data),
        "equivalent_beam_sequences": sum(
            len(item.get("top_beam_sequences", [])) for item in sft_data
        ),
        "unique_queries": len({int(item["query_id"]) for item in sft_data}),
        "anchor_total": args.anchor_total,
        "anchor_start": args.anchor_start,
        "anchor_limit": args.anchor_limit,
        "memory_file": args.memory_file,
        "memory_type": args.memory_type,
        "candidate_mode": f"{args.candidate_mode}{args.candidate_num}",
        "candidate_num": args.candidate_num,
        "repeat_id": args.repeat_id,
        "repeat_count": args.repeat_count,
        "beam_size": args.beam_size,
        "k1": args.k1,
        "score_type": "gold_option_set_probability",
        "scorer_backend": args.scorer_backend,
        "scorer_model": args.scorer_model,
        "embedding_model": args.embedding_model,
        "candidate_cache": str(candidate_cache) if candidate_cache else None,
        "elapsed_sec": time.time() - start_time,
    }
    if summary_file:
        save_json_atomic(summary, summary_file)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
