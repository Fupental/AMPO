from __future__ import annotations


import argparse
import json
import os
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence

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

from ampo.model.selector import CLSICLDecoder, CLSICLDecoderConfig
from ampo.retrieval.embeddings import build_embedder


Sample = Dict[str, Any]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_sft_json(path: str) -> List[Sample]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected a list in {path}.")
    return data


def option_letter(index: int) -> str:
    return chr(ord("A") + index)


def format_math_query_for_embedding(item: Sample) -> str:


    options = item.get("options", [])
    option_lines = [
        f"({option_letter(i)}) {option}" for i, option in enumerate(options)
    ]
    return "Question:\n{}\n\nOptions:\n{}".format(
        item.get("question", ""),
        "\n".join(option_lines),
    )


def format_memory_candidate_for_embedding(candidate: Sample) -> str:


    source_id = candidate.get("source_id", candidate.get("memory_id", ""))
    text = candidate.get("text", "")
    if source_id:
        return f"[{source_id}] {text}"
    return str(text)


def infer_eos_token_id(item: Sample, expected_k: int) -> int:
    if "eos_token_id" in item:
        return int(item["eos_token_id"])
    schema = item.get("decoder_input_schema", {})
    if isinstance(schema, dict) and "eos_token_id" in schema:
        return int(schema["eos_token_id"])
    return expected_k + 1


def pad_and_validate_labels(
    labels: Sequence[int],
    *,
    expected_k: int,
    max_decode_len: int,
    eos_token_id: int,
) -> List[int]:
    model_eos = expected_k + 1
    out = [model_eos if int(label) == eos_token_id else int(label) for label in labels]
    if len(out) > max_decode_len:
        out = out[:max_decode_len]
    if model_eos not in out:
        if len(out) >= max_decode_len:
            out[-1] = model_eos
        else:
            out.append(model_eos)
    while len(out) < max_decode_len:
        out.append(model_eos)
    for label in out:
        if label == -100:
            continue
        if not (0 <= label < expected_k or label == model_eos):
            raise ValueError(
                f"Invalid decoder label={label}; expected 0..{expected_k - 1} "
                f"or eos={model_eos}."
            )
    return out


class MathMemoryCLSICLDecoderSFTDataset(Dataset):


    def __init__(
        self,
        sft_data: Sequence[Sample],
        *,
        embedder,
        expected_k: int,
        max_decode_len: int,
        embedding_batch_size: int,
    ) -> None:
        self.sft_data = list(sft_data)
        self.embedder = embedder
        self.expected_k = expected_k
        self.max_decode_len = max_decode_len
        self.embedding_batch_size = embedding_batch_size
        self._text_to_embedding: Dict[str, torch.Tensor] = {}
        self._prepare_embedding_cache()

    def __len__(self) -> int:
        return len(self.sft_data)

    def _prepare_embedding_cache(self) -> None:
        texts: List[str] = []
        seen = set()
        for item in self.sft_data:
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
            raise ValueError("No texts found for embedding.")
        embeddings = self.embedder.encode(texts, batch_size=self.embedding_batch_size)
        for text, embedding in zip(texts, embeddings):
            self._text_to_embedding[text] = embedding.float().cpu()

    def _embed_text(self, text: str) -> torch.Tensor:
        return self._text_to_embedding[text].float()

    def _labels_from_beam(self, beam: Sample, *, eos_token_id: int) -> List[int]:
        if "labels" in beam:
            return pad_and_validate_labels(
                beam["labels"],
                expected_k=self.expected_k,
                max_decode_len=self.max_decode_len,
                eos_token_id=eos_token_id,
            )
        labels = [int(x) for x in beam.get("indices", [])]
        if bool(beam.get("stopped_by_eos", False)) and len(labels) < self.max_decode_len:
            labels.append(eos_token_id)
        return pad_and_validate_labels(
            labels,
            expected_k=self.expected_k,
            max_decode_len=self.max_decode_len,
            eos_token_id=eos_token_id,
        )

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = self.sft_data[idx]
        eos_token_id = infer_eos_token_id(item, self.expected_k)

        query_text = format_math_query_for_embedding(item)
        query_emb = self._embed_text(query_text)

        demo_candidates = list(item.get("demo_candidates", []))
        if len(demo_candidates) > self.expected_k:
            demo_candidates = demo_candidates[: self.expected_k]

        cand_embs: List[torch.Tensor] = []
        candidate_mask: List[bool] = []
        for cand in demo_candidates:
            cand_text = format_memory_candidate_for_embedding(cand)
            cand_embs.append(self._embed_text(cand_text))
            candidate_mask.append(True)

        input_dim = int(query_emb.shape[-1])
        while len(cand_embs) < self.expected_k:
            cand_embs.append(torch.zeros(input_dim, dtype=torch.float32))
            candidate_mask.append(False)

        labels = pad_and_validate_labels(
            item.get("decoder_labels", item.get("labels", [])),
            expected_k=self.expected_k,
            max_decode_len=self.max_decode_len,
            eos_token_id=eos_token_id,
        )

        beams = item.get("top_beam_sequences", item.get("top_5_beam_sequences", []))
        soft_labels: List[List[int]] = []
        soft_scores: List[float] = []
        for beam in beams:
            soft_labels.append(self._labels_from_beam(beam, eos_token_id=eos_token_id))
            soft_scores.append(float(beam.get("score", item.get("label_score", 0.0))))
        if not soft_labels:
            soft_labels.append(labels)
            soft_scores.append(float(item.get("label_score", 0.0)))

        return {
            "query_emb": query_emb,
            "cand_emb": torch.stack(cand_embs, dim=0),
            "labels": torch.tensor(labels, dtype=torch.long),
            "soft_labels": torch.tensor(soft_labels, dtype=torch.long),
            "soft_label_scores": torch.tensor(soft_scores, dtype=torch.float32),
            "soft_label_mask": torch.ones(len(soft_labels), dtype=torch.bool),
            "candidate_mask": torch.tensor(candidate_mask, dtype=torch.bool),
        }


def collate_math_memory_sft(
    batch: Sequence[Dict[str, torch.Tensor]],
) -> Dict[str, torch.Tensor]:
    max_beams = max(int(x["soft_labels"].shape[0]) for x in batch)
    label_len = int(batch[0]["labels"].shape[0])

    padded_soft_labels = []
    padded_soft_scores = []
    padded_soft_masks = []
    for x in batch:
        beam_count = int(x["soft_labels"].shape[0])
        pad_count = max_beams - beam_count
        labels = x["soft_labels"]
        scores = x["soft_label_scores"]
        masks = x["soft_label_mask"]
        if pad_count > 0:
            labels = torch.cat(
                [labels, torch.full((pad_count, label_len), -100, dtype=torch.long)],
                dim=0,
            )
            scores = torch.cat([scores, torch.zeros(pad_count, dtype=torch.float32)])
            masks = torch.cat([masks, torch.zeros(pad_count, dtype=torch.bool)])
        padded_soft_labels.append(labels)
        padded_soft_scores.append(scores)
        padded_soft_masks.append(masks)

    return {
        "query_emb": torch.stack([x["query_emb"] for x in batch], dim=0),
        "cand_emb": torch.stack([x["cand_emb"] for x in batch], dim=0),
        "labels": torch.stack([x["labels"] for x in batch], dim=0),
        "soft_labels": torch.stack(padded_soft_labels, dim=0),
        "soft_label_scores": torch.stack(padded_soft_scores, dim=0),
        "soft_label_mask": torch.stack(padded_soft_masks, dim=0),
        "candidate_mask": torch.stack([x["candidate_mask"] for x in batch], dim=0),
    }


def move_batch_to_device(
    batch: Dict[str, torch.Tensor],
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    return {key: value.to(device) for key, value in batch.items()}


def compute_soft_sft_loss(
    model: CLSICLDecoder,
    batch: Dict[str, torch.Tensor],
    *,
    temperature: float,
) -> torch.Tensor:
    soft_labels = batch["soft_labels"]
    soft_scores = batch["soft_label_scores"]
    soft_label_mask = batch["soft_label_mask"]

    batch_size, beam_size, label_len = soft_labels.shape
    flat_labels = soft_labels.reshape(batch_size * beam_size, label_len)
    query_emb = (
        batch["query_emb"]
        .unsqueeze(1)
        .expand(-1, beam_size, -1)
        .reshape(batch_size * beam_size, -1)
    )
    cand_emb = (
        batch["cand_emb"]
        .unsqueeze(1)
        .expand(-1, beam_size, -1, -1)
        .reshape(batch_size * beam_size, batch["cand_emb"].shape[1], batch["cand_emb"].shape[2])
    )
    candidate_mask = (
        batch["candidate_mask"]
        .unsqueeze(1)
        .expand(-1, beam_size, -1)
        .reshape(batch_size * beam_size, -1)
    )

    outputs = model(
        query_emb=query_emb,
        cand_emb=cand_emb,
        labels=flat_labels,
        candidate_mask=candidate_mask,
        return_dict=True,
    )
    valid_tokens = model._loss_mask(flat_labels)
    loss_labels = flat_labels.masked_fill(~valid_tokens, model.config.ignore_index)
    token_losses = F.cross_entropy(
        outputs.logits.reshape(-1, model.config.vocab_size),
        loss_labels.reshape(-1),
        ignore_index=model.config.ignore_index,
        label_smoothing=model.config.label_smoothing,
        reduction="none",
    ).reshape(batch_size, beam_size, label_len)
    valid = valid_tokens.reshape(batch_size, beam_size, label_len).float()
    seq_losses = (token_losses * valid).sum(dim=-1) / valid.sum(dim=-1).clamp(min=1.0)

    masked_scores = soft_scores.masked_fill(~soft_label_mask, -torch.inf)
    weights = torch.softmax(masked_scores / max(float(temperature), 1e-6), dim=-1)
    weights = torch.where(soft_label_mask, weights, torch.zeros_like(weights))
    weights = weights / weights.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    return (seq_losses * weights).sum(dim=-1).mean()


def labels_until_first_eos_mask(
    labels: torch.Tensor,
    *,
    eos_token_id: int,
    ignore_index: int = -100,
) -> torch.Tensor:
    valid = labels != ignore_index
    eos_seen = torch.zeros(labels.shape[0], dtype=torch.bool, device=labels.device)
    for t in range(labels.shape[1]):
        valid[:, t] = valid[:, t] & ~eos_seen
        eos_seen = eos_seen | (labels[:, t] == eos_token_id)
    return valid


def strip_generation_after_first_eos(
    generated: torch.Tensor,
    *,
    eos_token_id: int,
) -> torch.Tensor:
    generated = generated.clone()
    eos_seen = torch.zeros(generated.shape[0], dtype=torch.bool, device=generated.device)
    for t in range(generated.shape[1]):
        generated[:, t] = torch.where(
            eos_seen,
            torch.full_like(generated[:, t], eos_token_id),
            generated[:, t],
        )
        eos_seen = eos_seen | (generated[:, t] == eos_token_id)
    return generated


def generation_accuracy(
    generated: torch.Tensor,
    labels: torch.Tensor,
    *,
    eos_token_id: int,
    ignore_index: int = -100,
) -> tuple[int, int, int, int]:
    batch_size, label_len = labels.shape
    if generated.shape[1] < label_len:
        pad = torch.full(
            (batch_size, label_len - generated.shape[1]),
            fill_value=ignore_index,
            dtype=generated.dtype,
            device=generated.device,
        )
        generated = torch.cat([generated, pad], dim=1)
    else:
        generated = generated[:, :label_len]
    valid = labels_until_first_eos_mask(
        labels,
        eos_token_id=eos_token_id,
        ignore_index=ignore_index,
    )
    correct = (generated == labels) & valid
    seq_correct = ((generated == labels) | ~valid).all(dim=1)
    return (
        int(correct.sum().item()),
        int(valid.sum().item()),
        int(seq_correct.sum().item()),
        int(labels.shape[0]),
    )


def generation_beam_overlap(
    generated: torch.Tensor,
    soft_labels: torch.Tensor,
    soft_label_mask: torch.Tensor,
    *,
    eos_token_id: int,
    ignore_index: int = -100,
) -> tuple[int, int, int, int]:
    batch_size, beam_size, label_len = soft_labels.shape
    if generated.shape[1] < label_len:
        pad = torch.full(
            (batch_size, label_len - generated.shape[1]),
            fill_value=ignore_index,
            dtype=generated.dtype,
            device=generated.device,
        )
        generated = torch.cat([generated, pad], dim=1)
    else:
        generated = generated[:, :label_len]

    expanded_generated = generated.unsqueeze(1).expand(-1, beam_size, -1)
    valid = labels_until_first_eos_mask(
        soft_labels.reshape(batch_size * beam_size, label_len),
        eos_token_id=eos_token_id,
        ignore_index=ignore_index,
    ).reshape(batch_size, beam_size, label_len)
    valid_matches = (expanded_generated == soft_labels) & valid & soft_label_mask.unsqueeze(-1)
    token_match_counts = valid_matches.sum(dim=-1)
    token_valid_counts = (valid & soft_label_mask.unsqueeze(-1)).sum(dim=-1)

    best_beam_idx = token_match_counts.masked_fill(~soft_label_mask, -1).argmax(dim=-1)
    batch_idx = torch.arange(batch_size, device=generated.device)
    best_token_matches = token_match_counts[batch_idx, best_beam_idx].clamp(min=0)
    best_token_totals = token_valid_counts[batch_idx, best_beam_idx].clamp(min=0)
    seq_matches = (((expanded_generated == soft_labels) | ~valid).all(dim=-1)) & soft_label_mask
    any_seq_match = seq_matches.any(dim=-1)
    return (
        int(best_token_matches.sum().item()),
        int(best_token_totals.sum().item()),
        int(any_seq_match.sum().item()),
        int(batch_size),
    )


@dataclass
class EvalMetrics:
    eval_loss: float
    teacher_forcing_token_acc: float
    teacher_forcing_seq_acc: float
    generation_token_acc: float
    generation_seq_acc: float
    generation_beam_token_overlap: float
    generation_beam_seq_overlap: float


@torch.no_grad()
def evaluate(
    model: CLSICLDecoder,
    dataloader: DataLoader,
    device: torch.device,
    *,
    max_new_tokens: int,
    softmax_temperature: float,
) -> EvalMetrics:
    model.eval()
    total_loss = 0.0
    total_batches = 0
    tf_correct_tokens = tf_total_tokens = tf_correct_seqs = tf_total_seqs = 0
    gen_correct_tokens = gen_total_tokens = gen_correct_seqs = gen_total_seqs = 0
    beam_correct_tokens = beam_total_tokens = beam_correct_seqs = beam_total_seqs = 0

    for batch in tqdm(dataloader, desc="Evaluating", ncols=100):
        batch = move_batch_to_device(batch, device)
        outputs = model(
            query_emb=batch["query_emb"],
            cand_emb=batch["cand_emb"],
            labels=batch["labels"],
            candidate_mask=batch["candidate_mask"],
            return_dict=True,
        )
        loss = compute_soft_sft_loss(
            model,
            batch,
            temperature=softmax_temperature,
        )
        total_loss += float(loss.item())
        total_batches += 1

        labels = batch["labels"]
        valid = model._loss_mask(labels)
        predictions = outputs.predictions
        tf_correct = (predictions == labels) & valid
        tf_correct_tokens += int(tf_correct.sum().item())
        tf_total_tokens += int(valid.sum().item())
        tf_seq_correct = ((predictions == labels) | ~valid).all(dim=1)
        tf_correct_seqs += int(tf_seq_correct.sum().item())
        tf_total_seqs += int(labels.shape[0])

        generated = model.generate(
            query_emb=batch["query_emb"],
            cand_emb=batch["cand_emb"],
            candidate_mask=batch["candidate_mask"],
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
        generated = strip_generation_after_first_eos(
            generated,
            eos_token_id=model.config.eos_token_id,
        )
        c_tok, t_tok, c_seq, t_seq = generation_accuracy(
            generated,
            labels,
            eos_token_id=model.config.eos_token_id,
            ignore_index=model.config.ignore_index,
        )
        gen_correct_tokens += c_tok
        gen_total_tokens += t_tok
        gen_correct_seqs += c_seq
        gen_total_seqs += t_seq
        c_tok, t_tok, c_seq, t_seq = generation_beam_overlap(
            generated,
            batch["soft_labels"],
            batch["soft_label_mask"],
            eos_token_id=model.config.eos_token_id,
            ignore_index=model.config.ignore_index,
        )
        beam_correct_tokens += c_tok
        beam_total_tokens += t_tok
        beam_correct_seqs += c_seq
        beam_total_seqs += t_seq

    return EvalMetrics(
        eval_loss=total_loss / max(total_batches, 1),
        teacher_forcing_token_acc=tf_correct_tokens / max(tf_total_tokens, 1),
        teacher_forcing_seq_acc=tf_correct_seqs / max(tf_total_seqs, 1),
        generation_token_acc=gen_correct_tokens / max(gen_total_tokens, 1),
        generation_seq_acc=gen_correct_seqs / max(gen_total_seqs, 1),
        generation_beam_token_overlap=beam_correct_tokens / max(beam_total_tokens, 1),
        generation_beam_seq_overlap=beam_correct_seqs / max(beam_total_seqs, 1),
    )


def save_model(model: CLSICLDecoder, output_dir: str) -> None:
    os.makedirs(output_dir, exist_ok=True)
    model.save_pretrained(output_dir)


def write_jsonl(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def metric_value(metrics: EvalMetrics, name: str) -> float:
    if name == "eval_loss":
        return -metrics.eval_loss
    return float(getattr(metrics, name))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train CLSICLDecoder on AMPO-style math-memory SFT data."
    )
    parser.add_argument("--sft-data", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--embed-model-path", default="mock")
    parser.add_argument("--embedding-device", default="cuda")
    parser.add_argument("--embedding-dtype", default="bf16")
    parser.add_argument("--embedding-max-length", type=int, default=1024)
    parser.add_argument("--embedding-batch-size", type=int, default=64)
    parser.add_argument("--expected-k", type=int, default=32)
    parser.add_argument("--shot-num", type=int, default=4)
    parser.add_argument("--max-decode-len", type=int, default=None)
    parser.add_argument("--hidden-size", type=int, default=512)
    parser.add_argument("--mwan-attention-hidden-mult", type=int, default=1)
    parser.add_argument("--mwan-attention-bilinear-rank", type=int, default=32)
    parser.add_argument("--n-layer", type=int, default=4)
    parser.add_argument("--n-head", type=int, default=8)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--soft-sft-temperature", type=float, default=0.2)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--lr-scheduler-type", default="linear")
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--warmup-ratio", type=float, default=0.0)
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--best-metric", default="generation_beam_seq_overlap")
    parser.add_argument("--save-every-epoch", action="store_true")
    parser.add_argument(
        "--save-epochs",
        default="",
        help=(
            "Comma/space separated epoch numbers to save in addition to best/last. "
            "Useful for downstream eval without saving every epoch."
        ),
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()

    start_time = time.time()
    args.max_decode_len = args.max_decode_len or (args.shot_num + 1)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "train_command.txt").write_text(" ".join(sys.argv) + "\n")
    (output_dir / "args.json").write_text(json.dumps(vars(args), indent=2, ensure_ascii=False))

    set_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Device: {device}")

    sft_data = load_sft_json(args.sft_data)
    if args.limit is not None:
        sft_data = sft_data[: args.limit]
    if len(sft_data) < 2:
        raise ValueError("Need at least 2 SFT items.")

    indices = list(range(len(sft_data)))
    random.Random(args.seed).shuffle(indices)
    val_size = max(1, int(round(len(indices) * args.val_ratio)))
    val_size = min(val_size, len(indices) - 1)
    val_indices = set(indices[:val_size])
    train_sft_data = [item for i, item in enumerate(sft_data) if i not in val_indices]
    val_sft_data = [item for i, item in enumerate(sft_data) if i in val_indices]

    embedder = build_embedder(
        args.embed_model_path,
        device=args.embedding_device,
        dtype=args.embedding_dtype,
        max_length=args.embedding_max_length,
    )
    train_dataset = MathMemoryCLSICLDecoderSFTDataset(
        train_sft_data,
        embedder=embedder,
        expected_k=args.expected_k,
        max_decode_len=args.max_decode_len,
        embedding_batch_size=args.embedding_batch_size,
    )
    val_dataset = MathMemoryCLSICLDecoderSFTDataset(
        val_sft_data,
        embedder=embedder,
        expected_k=args.expected_k,
        max_decode_len=args.max_decode_len,
        embedding_batch_size=args.embedding_batch_size,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_math_memory_sft,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_math_memory_sft,
    )

    input_dim = int(train_dataset[0]["query_emb"].shape[-1])
    config = CLSICLDecoderConfig(
        input_dim=input_dim,
        hidden_size=args.hidden_size,
        K=args.expected_k,
        max_decode_len=args.max_decode_len,
        shot_num=args.shot_num,
        n_layer=args.n_layer,
        n_head=args.n_head,
        dropout=args.dropout,
        label_smoothing=args.label_smoothing,
        prevent_duplicate=True,
        mwan_attention_hidden_mult=args.mwan_attention_hidden_mult,
        mwan_attention_bilinear_rank=args.mwan_attention_bilinear_rank,
    )
    model = CLSICLDecoder(config).to(device)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    num_training_steps = len(train_loader) * args.epochs
    warmup_steps = args.warmup_steps or int(num_training_steps * args.warmup_ratio)
    warmup_steps = min(warmup_steps, num_training_steps)
    lr_scheduler = get_scheduler(
        args.lr_scheduler_type,
        optimizer=optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=num_training_steps,
    )

    print(
        f"Loaded {len(train_dataset)} train items and {len(val_dataset)} val items | "
        f"input_dim={input_dim} | K={args.expected_k} | max_decode_len={args.max_decode_len}"
    )

    save_epochs = {
        int(x)
        for x in str(args.save_epochs).replace(",", " ").split()
        if x.strip()
    }

    best_score = -float("inf")
    best_epoch = None
    metrics_path = output_dir / "metrics.jsonl"
    best_dir = output_dir / "best"
    last_dir = output_dir / "last"

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        batch_count = 0
        progress = tqdm(train_loader, desc=f"Training epoch {epoch}", ncols=100)
        for batch in progress:
            batch = move_batch_to_device(batch, device)
            loss = compute_soft_sft_loss(
                model,
                batch,
                temperature=args.soft_sft_temperature,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            lr_scheduler.step()

            epoch_loss += float(loss.item())
            batch_count += 1
            progress.set_postfix(
                train_loss=f"{epoch_loss / max(batch_count, 1):.6f}",
                lr=f"{lr_scheduler.get_last_lr()[0]:.2e}",
            )

        train_loss = epoch_loss / max(batch_count, 1)
        val_metrics = evaluate(
            model,
            val_loader,
            device,
            max_new_tokens=args.max_decode_len,
            softmax_temperature=args.soft_sft_temperature,
        )
        payload = {
            "epoch": epoch,
            "train_loss": train_loss,
            **asdict(val_metrics),
            "lr": lr_scheduler.get_last_lr()[0],
            "elapsed_sec": time.time() - start_time,
        }
        write_jsonl(metrics_path, payload)
        print(json.dumps(payload, ensure_ascii=False, indent=2))

        save_model(model, str(last_dir))
        if args.save_every_epoch or epoch in save_epochs:
            save_model(model, str(output_dir / "epochs" / f"epoch_{epoch:04d}"))
        score = metric_value(val_metrics, args.best_metric)
        if score > best_score:
            best_score = score
            best_epoch = epoch
            save_model(model, str(best_dir))
            print(f"Saved best model to {best_dir} ({args.best_metric}={score:.6f})")

    summary = {
        "sft_data": args.sft_data,
        "output_dir": str(output_dir),
        "train_items": len(train_dataset),
        "val_items": len(val_dataset),
        "best_metric": args.best_metric,
        "best_score": best_score,
        "best_epoch": best_epoch,
        "elapsed_sec": time.time() - start_time,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2)
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
