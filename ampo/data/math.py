import json
import os
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple


LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MMLU_PRO_DATASET_DIR = PROJECT_ROOT / "data" / "datasets" / "math" / "MMLU-Pro"


def _natural_key(key: str) -> Tuple[str, int]:
    match = re.match(r"^([A-Za-z_]+)(\d+)$", str(key))
    if match:
        return match.group(1), int(match.group(2))
    return str(key), -1


def load_experiences(experience_file: str) -> List[Dict[str, Any]]:
    path = Path(experience_file)
    with path.open(encoding="utf-8") as f:
        raw = json.load(f)
    if not isinstance(raw, dict):
        raise ValueError(f"Expected a dict in {experience_file}, got {type(raw)}")

    memories = []
    for memory_id, source_id in enumerate(sorted(raw, key=_natural_key)):
        text = raw[source_id]
        if not isinstance(text, str):
            raise ValueError(f"Experience {source_id} is not a string")
        memories.append(
            {
                "memory_id": memory_id,
                "source_id": source_id,
                "text": text.strip(),
            }
        )
    return memories


def _normalize_mmlu_record(record: Dict[str, Any], query_id: int) -> Dict[str, Any]:
    answer = record["answer"]
    if isinstance(answer, int):
        answer_index = answer
        answer = LETTERS[answer_index]
    else:
        answer = str(answer).strip().upper()
        answer_index = record.get("answer_index")
        if answer_index is None and answer in LETTERS:
            answer_index = LETTERS.index(answer)

    return {
        "query_id": query_id,
        "question_id": record.get("question_id", query_id),
        "question": str(record["question"]).strip(),
        "options": [str(option).strip() for option in record["options"]],
        "answer": answer,
        "answer_index": int(answer_index),
        "category": record.get("category", "math"),
        "src": record.get("src", ""),
    }


def _mock_math_records(num_records: int = 20) -> List[Dict[str, Any]]:
    records = []
    for query_id in range(num_records):
        a = query_id + 2
        b = query_id % 5 + 3
        answer_value = a + b
        options = [str(answer_value + offset) for offset in [-2, -1, 0, 1]]
        records.append(
            {
                "query_id": query_id,
                "question_id": query_id,
                "question": f"What is {a} + {b}?",
                "options": options,
                "answer": "C",
                "answer_index": 2,
                "category": "math",
                "src": "mock",
            }
        )
    return records


def _load_local_mmlu_pro_split(split: str = "test") -> List[Dict[str, Any]]:
    dataset_dir = Path(
        os.environ.get("MMLU_PRO_DATASET_DIR", str(DEFAULT_MMLU_PRO_DATASET_DIR))
    )
    arrow_files = sorted(dataset_dir.rglob(f"mmlu-pro-{split}.arrow"))
    if not arrow_files:
        raise FileNotFoundError(
            f"No local MMLU-Pro {split} arrow file found under {dataset_dir}"
        )

    from datasets import Dataset

    ds = Dataset.from_file(str(arrow_files[0]))
    return ds.to_list()


def load_mmlu_pro_math_split(
    seed: int = 42,
    train_ratio: float = 0.8,
    mock_data: bool = False,
    mock_records: int = 20,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    if mock_data:
        records = _mock_math_records(mock_records)
    else:
        try:
            records = _load_local_mmlu_pro_split("test")
        except FileNotFoundError:
            from datasets import load_dataset

            ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
            records = ds.to_list()
        records = [
            record
            for record in records
            if str(record.get("category", "")).lower() == "math"
        ]
        records = sorted(records, key=lambda item: item.get("question_id", 0))
        records = [
            _normalize_mmlu_record(record, query_id)
            for query_id, record in enumerate(records)
        ]

    shuffled = list(records)
    random.Random(seed).shuffle(shuffled)
    train_len = int(len(shuffled) * train_ratio)
    train_queries = shuffled[:train_len]
    test_queries = shuffled[train_len:]
    return train_queries, test_queries


def query_to_text(query: Dict[str, Any]) -> str:
    option_lines = [
        f"({LETTERS[i]}) {option}" for i, option in enumerate(query["options"])
    ]
    return query["question"] + "\n" + "\n".join(option_lines)


def infer_memory_type(memory: Dict[str, Any]) -> str:
    source_id = str(memory.get("source_id", "")).upper()
    text = str(memory.get("text", ""))
    lowered = text.lower()
    if source_id.startswith("CP") or "case type: positive" in lowered:
        return "positive_case"
    if source_id.startswith("CN") or "case type: negative" in lowered:
        return "negative_case"
    if "source problem:" in lowered and "plan:" in lowered and "case type:" in lowered:
        return "case"
    return "experience"


def _memory_type_label(memory_type: str) -> str:
    labels = {
        "experience": "EXPERIENCE",
        "positive_case": "POSITIVE CASE",
        "negative_case": "NEGATIVE CASE",
        "case": "CASE",
    }
    return labels.get(memory_type, "MEMORY")


def build_memory_block(
    memories: List[Dict[str, Any]],
    memory_ids: List[int],
) -> str:
    if not memory_ids:
        return "None"
    rows = []
    for memory_id in memory_ids:
        memory = memories[memory_id]
        memory_type = infer_memory_type(memory)
        rows.append(
            f"[{memory['source_id']}] Memory type: {_memory_type_label(memory_type)}\n"
            f"{memory['text']}"
        )
    return "\n\n".join(rows)


def build_memory_instruction(
    memories: List[Dict[str, Any]],
    memory_ids: List[int],
) -> str:
    if not memory_ids:
        return (
            "No external memory is provided for this problem.\n"
            "Answer the current problem using your own mathematical reasoning."
        )

    memory_types = {infer_memory_type(memories[memory_id]) for memory_id in memory_ids}
    has_experience = "experience" in memory_types
    has_positive = "positive_case" in memory_types
    has_negative = "negative_case" in memory_types
    has_case = has_positive or has_negative or "case" in memory_types
    is_mixed = has_experience and has_case

    type_parts = []
    if has_experience:
        type_parts.append("experience memories")
    if has_positive:
        type_parts.append("positive case memories")
    if has_negative:
        type_parts.append("negative case memories")
    if "case" in memory_types and not (has_positive or has_negative):
        type_parts.append("case memories")
    type_text = ", ".join(type_parts) if type_parts else "memory"

    lines = [
        "Use the following memory if it is relevant to the math problem.",
        f"The selected memory contains: {type_text}.",
        "Before using any memory, judge whether it provides positive help for "
        "solving the current problem.",
        "If a memory is helpful, use it only as a non-authoritative reference; "
        "do not blindly trust it.",
        "If a memory is irrelevant, misleading, or not helpful, ignore it and "
        "solve the current problem independently.",
        "Never let unhelpful memory override your own reasoning about the "
        "current problem.",
    ]
    if is_mixed:
        lines.append(
            "This is mixed memory: it may combine general experiences and concrete cases."
        )
    if has_experience:
        lines.append(
            "Experience memories are general reusable problem-solving guidance."
        )
    if has_positive:
        lines.append(
            "Positive case memories are successful solution examples; imitate their "
            "relevant reasoning patterns when appropriate."
        )
    if has_negative:
        lines.append(
            "Negative case memories are failed solution attempts; do not imitate them "
            "directly. Use them as warnings and avoid repeating their flawed reasoning."
        )
    if "case" in memory_types and not (has_positive or has_negative):
        lines.append(
            "Case memories contain previous source problems and plans; use their labels "
            "inside the memory text to decide whether to imitate or avoid the plan."
        )
    lines.append("Always answer the current problem independently.")
    return "\n".join(lines)


def build_answer_prompt(
    query: Dict[str, Any],
    memories: List[Dict[str, Any]],
    memory_ids: List[int],
) -> str:
    option_lines = [
        f"({LETTERS[i]}) {option}" for i, option in enumerate(query["options"])
    ]
    if not memory_ids:
        return (
            "Use the following experiences if they are relevant to the math problem.\n"
            "Answer with only one option letter.\n\n"
            "<experiences>\nNone\n</experiences>\n\n"
            f"<problem>\n{query['question']}\n\n"
            f"{chr(10).join(option_lines)}\n</problem>\n\n"
            "Answer:"
        )
    memory_block = build_memory_block(memories, memory_ids)
    memory_instruction = build_memory_instruction(memories, memory_ids)
    return (
        f"{memory_instruction}\n"
        "Answer with only one option letter.\n\n"
        f"<memory>\n{memory_block}\n</memory>\n\n"
        f"<problem>\n{query['question']}\n\n"
        f"{chr(10).join(option_lines)}\n</problem>\n\n"
        "Answer:"
    )


def build_cot_answer_prompt(
    query: Dict[str, Any],
    memories: List[Dict[str, Any]] | None = None,
    memory_ids: List[int] | None = None,
) -> str:
    option_lines = [
        f"({LETTERS[i]}) {option}" for i, option in enumerate(query["options"])
    ]
    if memories is not None:
        memory_ids = memory_ids or []
        cot_instruction = (
            "Solve the following math multiple-choice problem with concise reasoning.\n"
            "Use at most 20 short reasoning steps.\n"
            "Avoid exhaustive enumeration unless it is clearly necessary.\n"
            "If you find the answer, do not continue verifying with another method.\n"
            "At the end, write exactly:\n"
            "Final Answer: <option letter>\n"
            "<END>\n"
            "Do not write anything after <END>.\n\n"
        )
        if not memory_ids:
            memory_instruction = build_memory_instruction(memories, memory_ids)
            return (
                f"{memory_instruction}\n"
                f"{cot_instruction}"
                "<memory>\nNone\n</memory>\n\n"
                f"<problem>\n{query['question']}\n\n"
                f"{chr(10).join(option_lines)}\n</problem>\n\n"
                "Solution:"
            )
        memory_block = build_memory_block(memories, memory_ids)
        memory_instruction = build_memory_instruction(memories, memory_ids)
        return (
            f"{memory_instruction}\n"
            f"{cot_instruction}"
            f"<memory>\n{memory_block}\n</memory>\n\n"
            f"<problem>\n{query['question']}\n\n"
            f"{chr(10).join(option_lines)}\n</problem>\n\n"
            "Solution:"
        )
    return (
        "Solve the following math multiple-choice problem with concise reasoning.\n"
        "Use at most 20 short reasoning steps.\n"
        "Avoid exhaustive enumeration unless it is clearly necessary.\n"
        "If you find the answer, do not continue verifying with another method.\n"
        "At the end, write exactly:\n"
        "Final Answer: <option letter>\n"
        "<END>\n"
        "Do not write anything after <END>.\n\n"
        f"<problem>\n{query['question']}\n\n"
        f"{chr(10).join(option_lines)}\n</problem>\n\n"
        "Solution:"
    )


def safe_model_name(model_name: str) -> str:
    return (
        model_name.replace("/", "__")
        .replace(":", "_")
        .replace(" ", "_")
        .replace(".", "_")
    )
