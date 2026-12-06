import math
import random
import re
from collections import Counter
from typing import Dict, Iterable, List, Sequence

import torch
import torch.nn.functional as F

from ampo.data.math import query_to_text


_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


def bm25_tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall(text.lower())


class BM25Index:
    def __init__(
        self,
        texts: Sequence[str],
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.k1 = k1
        self.b = b
        self.doc_tokens = [bm25_tokenize(text) for text in texts]
        self.doc_lens = [len(tokens) for tokens in self.doc_tokens]
        self.avgdl = sum(self.doc_lens) / max(len(self.doc_lens), 1)
        self.term_freqs = [Counter(tokens) for tokens in self.doc_tokens]
        doc_freq: Counter[str] = Counter()
        for freq in self.term_freqs:
            doc_freq.update(freq.keys())
        doc_count = len(self.doc_tokens)
        self.idf = {
            term: math.log((doc_count - freq + 0.5) / (freq + 0.5) + 1.0)
            for term, freq in doc_freq.items()
        }

    def topk(self, query_text: str, k: int) -> List[int]:
        if k > len(self.doc_tokens):
            raise ValueError(f"k={k} exceeds memory_size={len(self.doc_tokens)}")
        query_terms = set(bm25_tokenize(query_text))
        if not query_terms:
            return list(range(k))
        scores = []
        for doc_id, freq in enumerate(self.term_freqs):
            doc_len = self.doc_lens[doc_id]
            norm = self.k1 * (1.0 - self.b + self.b * doc_len / max(self.avgdl, 1e-12))
            score = 0.0
            for term in query_terms:
                tf = freq.get(term, 0)
                if tf <= 0:
                    continue
                score += self.idf.get(term, 0.0) * (tf * (self.k1 + 1.0)) / (tf + norm)
            scores.append((score, -doc_id, doc_id))
        scores.sort(reverse=True)
        return [doc_id for _score, _neg_id, doc_id in scores[:k]]

    def batch_topk(self, query_texts: Iterable[str], k: int) -> List[List[int]]:
        return [self.topk(query_text, k) for query_text in query_texts]


def random_candidate_ids(query_id: int, memory_size: int, candidate_num: int, seed: int) -> List[int]:
    rng = random.Random(seed + query_id * 1_000_003)
    return rng.sample(range(memory_size), candidate_num)


def semantic_candidate_ids_for_batch(
    query_embs: torch.Tensor,
    memory_embeddings: torch.Tensor,
    candidate_num: int,
) -> torch.Tensor:
    if candidate_num > memory_embeddings.shape[0]:
        raise ValueError(
            f"candidate_num={candidate_num} exceeds memory_size={memory_embeddings.shape[0]}"
        )
    query = F.normalize(query_embs.float(), dim=-1)
    memory = F.normalize(memory_embeddings.float(), dim=-1)
    scores = query @ memory.T
    return torch.topk(scores, k=candidate_num, dim=-1).indices


def mixed_candidate_ids_for_batch(
    query_ids: List[int],
    semantic_ids: torch.Tensor,
    memory_size: int,
    random_candidate_num: int,
    seed: int,
) -> torch.Tensor:
    rows = []
    for query_id, semantic_row in zip(query_ids, semantic_ids.cpu().tolist()):
        semantic_set = set(semantic_row)
        random_pool = [
            memory_id
            for memory_id in range(memory_size)
            if memory_id not in semantic_set
        ]
        rng = random.Random(seed + query_id * 1_000_003)
        random_ids = rng.sample(random_pool, random_candidate_num)
        candidate_ids = list(semantic_row) + random_ids
        rng.shuffle(candidate_ids)
        rows.append(candidate_ids)
    return torch.tensor(rows, dtype=torch.long, device=semantic_ids.device)


def candidate_ids_for_batch(
    *,
    mode: str,
    query_batch: List[Dict],
    query_embs: torch.Tensor,
    memory_embeddings: torch.Tensor,
    memory_size: int,
    candidate_num: int,
    candidate_seed: int,
    random_candidate_num: int,
    semantic_candidate_num: int,
    device,
    bm25_index: BM25Index | None = None,
) -> torch.Tensor:
    if mode == "random":
        return torch.tensor(
            [
                random_candidate_ids(
                    query["query_id"], memory_size, candidate_num, candidate_seed
                )
                for query in query_batch
            ],
            dtype=torch.long,
            device=device,
        )
    if mode == "semantic":
        return semantic_candidate_ids_for_batch(
            query_embs=query_embs,
            memory_embeddings=memory_embeddings,
            candidate_num=candidate_num,
        ).to(device)
    if mode == "bm25":
        if bm25_index is None:
            raise ValueError("candidate_mode=bm25 requires a BM25Index")
        return torch.tensor(
            bm25_index.batch_topk([query_to_text(query) for query in query_batch], candidate_num),
            dtype=torch.long,
            device=device,
        )
    if mode == "mixed":
        if random_candidate_num + semantic_candidate_num != candidate_num:
            raise ValueError(
                "For candidate_mode=mixed, random_candidate_num + semantic_candidate_num "
                "must equal candidate_num"
            )
        semantic_ids = semantic_candidate_ids_for_batch(
            query_embs=query_embs,
            memory_embeddings=memory_embeddings,
            candidate_num=semantic_candidate_num,
        ).to(device)
        return mixed_candidate_ids_for_batch(
            query_ids=[query["query_id"] for query in query_batch],
            semantic_ids=semantic_ids,
            memory_size=memory_size,
            random_candidate_num=random_candidate_num,
            seed=candidate_seed,
        )
    raise ValueError(f"Unsupported candidate mode: {mode}")


def selection_mode_name(
    candidate_mode: str,
    candidate_num: int,
    random_num: int,
    semantic_num: int,
) -> str:
    if candidate_mode == "random":
        return f"pointer_random{candidate_num}_greedy"
    if candidate_mode == "semantic":
        return f"pointer_semantic_top{candidate_num}_greedy"
    if candidate_mode == "bm25":
        return f"pointer_bm25_top{candidate_num}_greedy"
    if candidate_mode == "mixed":
        return f"pointer_mixed_random{random_num}_semantic{semantic_num}_greedy"
    return f"pointer_{candidate_mode}_greedy"
