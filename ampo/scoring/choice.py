import contextlib
import hashlib
import json
import math
import os
import re
import ssl
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch
from tqdm import tqdm

from ampo.data.math import LETTERS, build_answer_prompt, build_cot_answer_prompt

STRICT_COT_SYSTEM_PROMPT = (
    "You are a careful math expert. Solve the problem step by step. "
    "Your final response line must be exactly: Final Answer: X, where X is one "
    "valid option letter. Do not put any other text after the final answer line."
)
IO_LEGACY_SYSTEM_PROMPT = "You are a careful math expert. Return only the option letter."
IO_OPTION_SYSTEM_PROMPT = "You are a careful math expert. Select exactly one option."
IO_CORRECT_OPTION_PREFILL = "The correct option is ("

_PHOENIX_TRACER = None
_PHOENIX_TRACER_INIT_ATTEMPTED = False


def _truncate_for_trace(text: str) -> str:
    limit = int(os.environ.get("PHOENIX_TRACE_TEXT_LIMIT", "6000"))
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n...[truncated {len(text) - limit} chars]"


def _get_phoenix_tracer():
    global _PHOENIX_TRACER, _PHOENIX_TRACER_INIT_ATTEMPTED
    if _PHOENIX_TRACER_INIT_ATTEMPTED:
        return _PHOENIX_TRACER
    _PHOENIX_TRACER_INIT_ATTEMPTED = True
    if os.environ.get("PHOENIX_TRACE_ENABLED", "").lower() not in {"1", "true", "yes"}:
        return None
    endpoint = os.environ.get("PHOENIX_ENDPOINT", "").strip()
    if not endpoint:
        return None
    project_name = os.environ.get("PHOENIX_PROJECT_NAME", "ampo-api-eval")
    try:
        from opentelemetry import trace
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor

        resource = Resource.create(
            {
                "service.name": "ampo-api-eval",
                "openinference.project.name": project_name,
                "project.name": project_name,
            }
        )
        provider = TracerProvider(resource=resource)
        provider.add_span_processor(SimpleSpanProcessor(OTLPSpanExporter(endpoint=endpoint)))
        trace.set_tracer_provider(provider)
        _PHOENIX_TRACER = trace.get_tracer("ampo.scoring.choice")
    except Exception as exc:
        print(f"[phoenix] tracing disabled: {exc}")
        _PHOENIX_TRACER = None
    return _PHOENIX_TRACER


def _dtype_from_name(name: str):
    if name in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if name in {"fp16", "float16", "16"}:
        return torch.float16
    if name in {"fp32", "float32", "32"}:
        return torch.float32
    raise ValueError(f"Unsupported dtype: {name}")


def _batched(items: List[Any], batch_size: int) -> Iterable[List[Any]]:
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]


def _normalize_optional_arg(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    value = value.strip()
    if not value or value.lower() in {"none", "null"}:
        return None
    return value


_PHOENIX_TRACER = None
_PHOENIX_TRACING_ATTEMPTED = False


def _get_phoenix_tracer():
    global _PHOENIX_TRACER, _PHOENIX_TRACING_ATTEMPTED
    if _PHOENIX_TRACING_ATTEMPTED:
        return _PHOENIX_TRACER
    _PHOENIX_TRACING_ATTEMPTED = True

    enabled = os.environ.get("PHOENIX_ENABLE", "").lower() in {"1", "true", "yes"}
    endpoint = os.environ.get("PHOENIX_ENDPOINT", "").strip()
    project_name = os.environ.get("PHOENIX_PROJECT_NAME", "").strip()
    if not enabled and not endpoint and not project_name:
        return None
    if not endpoint:
        endpoint = "http://127.0.0.1:6006/v1/traces"
    if not project_name:
        project_name = "ampo_api_eval"

    try:
        from opentelemetry import trace
        from phoenix.otel import register

        register(
            endpoint=endpoint,
            project_name=project_name,
            protocol=os.environ.get("PHOENIX_PROTOCOL", "http/protobuf"),
            batch=False,
            verbose=False,
        )
        _PHOENIX_TRACER = trace.get_tracer("ampo.scoring.choice")
    except Exception as exc:
        print(f"[Phoenix] tracing disabled: {exc}", flush=True)
        _PHOENIX_TRACER = None
    return _PHOENIX_TRACER


def _parse_max_memory(value: Optional[str]) -> Optional[Dict[Any, str]]:
    value = _normalize_optional_arg(value)
    if value is None:
        return None
    result: Dict[Any, str] = {}
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" not in item:
            raise ValueError(
                "--scorer-max-memory entries must look like '0:22GiB' or 'cpu:64GiB'"
            )
        key, memory = item.split(":", 1)
        key = key.strip()
        memory = memory.strip()
        if not key or not memory:
            raise ValueError(f"Invalid max_memory entry: {item!r}")
        result[int(key) if key.isdigit() else key] = memory
    return result or None


def _first_parameter_device(model, fallback: torch.device) -> torch.device:
    for param in model.parameters():
        if param.device.type != "meta":
            return param.device
    return fallback


class MockChoiceScorer:
    def __init__(self, *_args, **_kwargs) -> None:
        pass

    @staticmethod
    def _hash_float(parts: List[Any]) -> float:
        text = "::".join(map(str, parts))
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        return int(digest[:12], 16) / float(16**12)

    def score_gold_sequences(
        self,
        query: Dict[str, Any],
        memory_id_sequences: List[List[int]],
        memories: List[Dict[str, Any]],
    ) -> List[float]:
        del memories
        return [
            self._hash_float([query["query_id"], query["answer"], *memory_ids])
            for memory_ids in memory_id_sequences
        ]

    def predict(
        self,
        query: Dict[str, Any],
        memory_ids: List[int],
        memories: List[Dict[str, Any]],
    ) -> Tuple[str, Dict[str, float]]:
        del memories
        labels = LETTERS[: len(query["options"])]
        scores = {
            label: self._hash_float([query["query_id"], label, *memory_ids])
            for label in labels
        }
        prediction = max(scores, key=scores.get)
        return prediction, scores

    def predict_cot(
        self,
        query: Dict[str, Any],
        memory_ids: List[int],
        memories: List[Dict[str, Any]],
        max_new_tokens: int = 512,
    ) -> Tuple[str, Dict[str, Any]]:
        del memory_ids, memories, max_new_tokens
        labels = LETTERS[: len(query["options"])]
        prediction = labels[int(self._hash_float([query["query_id"], "cot"]) * len(labels))]
        return prediction, {
            "generated_text": f"Final Answer: {prediction}",
            "parse_status": "parsed_final_answer",
            "parsed_answer": prediction,
        }

    def predict_cot_no_memory(
        self,
        query: Dict[str, Any],
        max_new_tokens: int = 512,
    ) -> Tuple[str, Dict[str, Any]]:
        return self.predict_cot(query, [], [], max_new_tokens=max_new_tokens)


class QwenChoiceScorer:
    def __init__(
        self,
        model_name: str,
        device: str = "cuda",
        dtype: str = "bf16",
        batch_size: int = 4,
        max_length: int = 4096,
        trust_remote_code: bool = True,
        use_chat_template: bool = True,
        label_style: str = "bare",
        prompt_answer_trailing_space: bool = False,
        assistant_prefill_answer: bool = False,
        prompt_template: str = "correct_option_paren",
        device_map: Optional[str] = None,
        max_memory: Optional[str] = None,
    ) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_name = model_name
        self.device_map = _normalize_optional_arg(device_map)
        self.device = torch.device(
            device if device == "cpu" or torch.cuda.is_available() else "cpu"
        )
        self.batch_size = batch_size
        self.max_length = max_length
        self.use_chat_template = use_chat_template
        if label_style not in {"spaced", "bare"}:
            raise ValueError(f"Unsupported label_style: {label_style}")
        self.label_style = label_style
        self.prompt_answer_trailing_space = prompt_answer_trailing_space
        self.assistant_prefill_answer = assistant_prefill_answer
        if prompt_template not in {
            "correct_option_paren",
            "legacy_answer",
            "assistant_answer",
        }:
            raise ValueError(f"Unsupported prompt_template: {prompt_template}")
        self.prompt_template = prompt_template

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, trust_remote_code=trust_remote_code
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        model_kwargs = {
            "torch_dtype": _dtype_from_name(dtype),
            "trust_remote_code": trust_remote_code,
        }
        if self.device_map is not None:
            model_kwargs["device_map"] = self.device_map
            parsed_max_memory = _parse_max_memory(max_memory)
            if parsed_max_memory is not None:
                model_kwargs["max_memory"] = parsed_max_memory
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            **model_kwargs,
        )
        if self.device_map is None:
            self.model.to(self.device)
            self.input_device = self.device
        else:
            self.input_device = _first_parameter_device(self.model, self.device)
        self.model.eval()

    def _render_prompt(
        self,
        query: Dict[str, Any],
        memory_ids: List[int],
        memories: List[Dict[str, Any]],
    ) -> str:
        prompt = build_answer_prompt(query, memories, memory_ids)
        if self.prompt_template == "correct_option_paren":
            return self._render_correct_option_prompt(prompt)

        assistant_prefill = "Answer: "
        use_assistant_answer = (
            self.assistant_prefill_answer
            or self.prompt_template == "assistant_answer"
        )
        if use_assistant_answer and prompt.endswith("Answer:"):
            prompt = prompt[: -len("Answer:")].rstrip()
        if self.prompt_answer_trailing_space and prompt.endswith("Answer:"):
            prompt = prompt + " "
        if not self.use_chat_template or not hasattr(self.tokenizer, "apply_chat_template"):
            return prompt

        messages = [
            {
                "role": "system",
                "content": IO_LEGACY_SYSTEM_PROMPT,
            },
            {"role": "user", "content": prompt},
        ]
        if use_assistant_answer:
            prefill_messages = messages + [
                {"role": "assistant", "content": assistant_prefill}
            ]
            try:
                return self.tokenizer.apply_chat_template(
                    prefill_messages,
                    tokenize=False,
                    add_generation_prompt=False,
                    continue_final_message=True,
                    enable_thinking=False,
                )
            except TypeError:
                pass
            except Exception:
                pass
            try:
                rendered = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=False,
                    enable_thinking=False,
                )
            except TypeError:
                rendered = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=False,
                )
            except Exception:
                rendered = prompt
            if rendered == prompt:
                return prompt + "\n\nAnswer: "
            return rendered.rstrip() + "\n<|im_start|>assistant\n" + assistant_prefill
        try:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            return prompt

    def _strip_answer_suffix(self, prompt: str) -> str:
        if prompt.endswith("Answer:"):
            prompt = prompt[: -len("Answer:")].rstrip()
        return prompt

    def _strip_redundant_io_instruction(self, prompt: str) -> str:
        return prompt.replace("Answer with only one option letter.\n\n", "")

    def _render_correct_option_prompt(self, prompt: str) -> str:
        prompt = self._strip_redundant_io_instruction(self._strip_answer_suffix(prompt))
        assistant_prefill = IO_CORRECT_OPTION_PREFILL
        if not self.use_chat_template or not hasattr(self.tokenizer, "apply_chat_template"):
            return prompt.rstrip() + "\n\n" + assistant_prefill

        messages = [
            {
                "role": "system",
                "content": IO_OPTION_SYSTEM_PROMPT,
            },
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": assistant_prefill},
        ]
        try:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
                continue_final_message=True,
                enable_thinking=False,
            )
        except TypeError:
            pass
        except Exception:
            pass

        messages = messages[:2]
        try:
            rendered = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
                enable_thinking=False,
            )
        except TypeError:
            rendered = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
            )
        except Exception:
            rendered = prompt
        if rendered == prompt:
            return prompt.rstrip() + "\n\n" + assistant_prefill
        return rendered.rstrip() + "\n<|im_start|>assistant\n" + assistant_prefill

    def _label_text(self, label: str) -> str:
        if self.prompt_template == "correct_option_paren":
            return label
        return label if self.label_style == "bare" else " " + label

    def _render_cot_prompt(
        self,
        query: Dict[str, Any],
        memory_ids: List[int],
        memories: List[Dict[str, Any]],
    ) -> str:
        prompt = build_cot_answer_prompt(query, memories, memory_ids)
        if not self.use_chat_template or not hasattr(self.tokenizer, "apply_chat_template"):
            return prompt

        messages = [
            {
                "role": "system",
                "content": STRICT_COT_SYSTEM_PROMPT,
            },
            {"role": "user", "content": prompt},
        ]
        try:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            return prompt

    def _encode_prompt_label(self, prompt: str, label: str) -> Tuple[List[int], List[int]]:
        prompt_ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
        label_ids = self.tokenizer(label, add_special_tokens=False)["input_ids"]
        if not label_ids:
            raise ValueError(f"Label produced no tokens: {label!r}")

        max_prompt_len = self.max_length - len(label_ids)
        if max_prompt_len <= 0:
            raise ValueError(
                f"max_length={self.max_length} is too small for label {label!r}"
            )
        if len(prompt_ids) > max_prompt_len:
            prompt_ids = prompt_ids[-max_prompt_len:]

        input_ids = prompt_ids + label_ids
        label_mask = [0] * len(prompt_ids) + [1] * len(label_ids)
        return input_ids, label_mask

    def _single_token_label_ids(self, labels: List[str]) -> List[int]:
        label_token_ids: List[int] = []
        for label in labels:
            token_ids = self.tokenizer(label, add_special_tokens=False)["input_ids"]
            if len(token_ids) != 1:
                return []
            label_token_ids.append(token_ids[0])
        return label_token_ids

    def _encode_prompt_for_next_token(self, prompt: str, reserve_tokens: int) -> List[int]:
        prompt_ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
        max_prompt_len = self.max_length - reserve_tokens
        if max_prompt_len <= 0:
            raise ValueError(
                f"max_length={self.max_length} is too small for {reserve_tokens} reserved tokens"
            )
        if len(prompt_ids) > max_prompt_len:
            prompt_ids = prompt_ids[-max_prompt_len:]
        if not prompt_ids:
            raise ValueError("Prompt produced no tokens")
        return prompt_ids

    @torch.inference_mode()
    def _score_prompt_labels(self, prompt_labels: List[Tuple[str, str]]) -> List[float]:
        scores: List[Optional[float]] = [None] * len(prompt_labels)
        encoded_items = [
            (idx, *self._encode_prompt_label(prompt, label))
            for idx, (prompt, label) in enumerate(prompt_labels)
        ]
        encoded_items.sort(key=lambda item: len(item[1]))

        for batch in _batched(encoded_items, self.batch_size):
            max_len = max(len(input_ids) for _idx, input_ids, _label_mask in batch)
            input_rows = []
            attention_rows = []
            mask_rows = []
            batch_indices = []
            for original_idx, input_ids, label_mask in batch:
                batch_indices.append(original_idx)
                pad_len = max_len - len(input_ids)
                input_rows.append(input_ids + [self.tokenizer.pad_token_id] * pad_len)
                attention_rows.append([1] * len(input_ids) + [0] * pad_len)
                mask_rows.append(label_mask + [0] * pad_len)

            input_tensor = torch.tensor(
                input_rows, dtype=torch.long, device=self.input_device
            )
            attention_mask = torch.tensor(
                attention_rows, dtype=torch.long, device=self.input_device
            )
            label_mask_tensor = torch.tensor(
                mask_rows, dtype=torch.bool, device=self.input_device
            )

            output = self.model(input_ids=input_tensor, attention_mask=attention_mask)
            log_probs = torch.log_softmax(output.logits[:, :-1, :], dim=-1)
            output_device = log_probs.device
            target_ids = input_tensor[:, 1:].to(output_device)
            target_mask = label_mask_tensor[:, 1:].to(output_device)
            token_scores = log_probs.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
            token_scores = token_scores.masked_fill(~target_mask, 0.0)
            batch_scores = token_scores.sum(dim=-1).float().cpu().tolist()
            for original_idx, score in zip(batch_indices, batch_scores):
                scores[original_idx] = score
        if any(score is None for score in scores):
            missing = [idx for idx, score in enumerate(scores) if score is None]
            raise RuntimeError(f"Missing prompt-label scores for indices: {missing[:10]}")
        return [float(score) for score in scores]

    @torch.inference_mode()
    def _score_next_token_labels(
        self,
        prompts: List[str],
        labels: List[str],
    ) -> List[List[float]]:
        label_token_ids = self._single_token_label_ids(labels)
        if not label_token_ids:
            raise ValueError("Next-token scoring requires single-token labels")

        label_tensor = torch.tensor(
            label_token_ids, dtype=torch.long, device=self.input_device
        )
        all_scores: List[Optional[List[float]]] = [None] * len(prompts)
        encoded_items = [
            (idx, self._encode_prompt_for_next_token(prompt, reserve_tokens=1))
            for idx, prompt in enumerate(prompts)
        ]
        encoded_items.sort(key=lambda item: len(item[1]))

        for batch in _batched(encoded_items, self.batch_size):
            max_len = max(len(input_ids) for _idx, input_ids in batch)
            input_rows = []
            attention_rows = []
            original_indices = []
            for original_idx, input_ids in batch:
                original_indices.append(original_idx)
                pad_len = max_len - len(input_ids)
                input_rows.append(input_ids + [self.tokenizer.pad_token_id] * pad_len)
                attention_rows.append([1] * len(input_ids) + [0] * pad_len)

            input_tensor = torch.tensor(
                input_rows, dtype=torch.long, device=self.input_device
            )
            attention_mask = torch.tensor(
                attention_rows, dtype=torch.long, device=self.input_device
            )

            output = self.model(input_ids=input_tensor, attention_mask=attention_mask)
            logits = output.logits
            output_device = logits.device
            input_tensor = input_tensor.to(output_device)
            attention_mask = attention_mask.to(output_device)
            label_tensor_on_output = label_tensor.to(output_device)
            last_token_indices = attention_mask.sum(dim=1) - 1
            batch_arange = torch.arange(input_tensor.size(0), device=output_device)
            next_logits = logits[batch_arange, last_token_indices, :]
            log_probs = torch.log_softmax(next_logits, dim=-1)
            batch_scores = log_probs.index_select(dim=-1, index=label_tensor_on_output)
            for original_idx, score_row in zip(
                original_indices, batch_scores.float().cpu().tolist()
            ):
                all_scores[original_idx] = score_row
        if any(score_row is None for score_row in all_scores):
            missing = [idx for idx, score_row in enumerate(all_scores) if score_row is None]
            raise RuntimeError(f"Missing next-token scores for indices: {missing[:10]}")
        return [list(score_row) for score_row in all_scores]

    def score_gold_sequences(
        self,
        query: Dict[str, Any],
        memory_id_sequences: List[List[int]],
        memories: List[Dict[str, Any]],
    ) -> List[float]:
        label = self._label_text(query["answer"])
        if self._single_token_label_ids([label]):
            prompts = [
                self._render_prompt(query, memory_ids, memories)
                for memory_ids in memory_id_sequences
            ]
            return [
                scores[0] for scores in self._score_next_token_labels(prompts, [label])
            ]

        prompt_labels = [
            (self._render_prompt(query, memory_ids, memories), label)
            for memory_ids in memory_id_sequences
        ]
        return self._score_prompt_labels(prompt_labels)

    def predict(
        self,
        query: Dict[str, Any],
        memory_ids: List[int],
        memories: List[Dict[str, Any]],
    ) -> Tuple[str, Dict[str, float]]:
        labels = LETTERS[: len(query["options"])]
        prompt = self._render_prompt(query, memory_ids, memories)
        label_texts = [self._label_text(label) for label in labels]
        if self._single_token_label_ids(label_texts):
            raw_scores = self._score_next_token_labels([prompt], label_texts)[0]
        else:
            prompt_labels = [(prompt, label_text) for label_text in label_texts]
            raw_scores = self._score_prompt_labels(prompt_labels)
        scores = dict(zip(labels, raw_scores))
        prediction = max(scores, key=scores.get)
        return prediction, scores

    @staticmethod
    def _parse_final_answer(text: str, labels: List[str]) -> str:
        prediction, _status = QwenChoiceScorer._parse_final_answer_with_status(
            text, labels
        )
        return prediction

    @staticmethod
    def _parse_final_answer_with_status(
        text: str, labels: List[str]
    ) -> Tuple[str, str]:
        labels_pattern = "".join(re.escape(label) for label in labels)
        patterns = [
            rf"Final\s+Answer\s*:\s*(?:\*+\s*)?[\(\[]?\s*([{labels_pattern}])\s*[\)\]]?(?:\s*\*+)?",
            rf"final\s+answer\s+is\s*(?:\*+\s*)?[\(\[]?\s*([{labels_pattern}])\s*[\)\]]?(?:\s*\*+)?",
        ]
        matches = []
        for pattern in patterns:
            matches.extend(re.finditer(pattern, text, flags=re.IGNORECASE))
        if matches:
            return matches[-1].group(1).upper(), "parsed_final_answer"
        return "", "missing_final_answer"

    @torch.inference_mode()
    def predict_cot(
        self,
        query: Dict[str, Any],
        memory_ids: List[int],
        memories: List[Dict[str, Any]],
        max_new_tokens: int = 512,
    ) -> Tuple[str, Dict[str, Any]]:
        labels = LETTERS[: len(query["options"])]
        prompt = self._render_cot_prompt(query, memory_ids, memories)
        encoded = self.tokenizer(
            prompt,
            return_tensors="pt",
            add_special_tokens=False,
            truncation=True,
            max_length=max(1, self.max_length - max_new_tokens),
        )
        input_ids = encoded["input_ids"].to(self.input_device)
        attention_mask = encoded["attention_mask"].to(self.input_device)
        generated = self.model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )
        new_tokens = generated[0, input_ids.shape[1] :]
        generated_text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        prediction, parse_status = self._parse_final_answer_with_status(
            generated_text, labels
        )
        return prediction, {
            "generated_text": generated_text,
            "parse_status": parse_status,
            "parsed_answer": prediction,
        }

    def predict_cot_no_memory(
        self,
        query: Dict[str, Any],
        max_new_tokens: int = 512,
    ) -> Tuple[str, Dict[str, Any]]:
        return self.predict_cot(query, [], [], max_new_tokens=max_new_tokens)


class VLLMServerChoiceScorer:
    def __init__(
        self,
        model_name: str,
        max_length: int = 4096,
        use_chat_template: bool = True,
        label_style: str = "bare",
        prompt_template: str = "correct_option_paren",
    ) -> None:
        from transformers import AutoTokenizer

        self.model_name = model_name
        self.served_model = os.environ.get("VLLM_SCORER_SERVED_MODEL", model_name)
        self.base_url = os.environ.get("VLLM_SCORER_BASE_URL", "http://127.0.0.1:8000/v1").rstrip("/")
        self.root_url = self.base_url[:-3] if self.base_url.endswith("/v1") else self.base_url
        self.api_key = os.environ.get("VLLM_SCORER_API_KEY", "EMPTY")
        self.timeout = float(os.environ.get("VLLM_SCORER_TIMEOUT", "600"))
        self.ssl_verify = os.environ.get("VLLM_SCORER_SSL_VERIFY", "1").lower() not in {"0", "false", "no"}
        self.mode = os.environ.get("VLLM_SCORER_MODE", "hybrid").strip().lower()
        if self.mode not in {"generation_topk", "prompt_logprobs", "hybrid"}:
            raise ValueError(f"Unsupported VLLM_SCORER_MODE: {self.mode}")
        self.top_k = int(os.environ.get("VLLM_SCORER_TOP_K", "20"))
        self.request_batch_size = int(os.environ.get("VLLM_SCORER_REQUEST_BATCH_SIZE", "32"))
        self.prompt_logprobs = int(os.environ.get("VLLM_SCORER_PROMPT_LOGPROBS", "1"))
        self.max_length = max_length
        self.use_chat_template = use_chat_template
        self.label_style = label_style
        self.prompt_template = prompt_template
        self.stats = {
            "generation_topk_calls": 0,
            "prompt_logprobs_calls": 0,
            "gold_in_topk": 0,
            "fallback_count": 0,
            "score_count": 0,
        }

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, trust_remote_code=True, local_files_only=os.environ.get("HF_HUB_OFFLINE") == "1"
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self._token_cache: Dict[str, List[int]] = {}

    def _post_json(self, url: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        data = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=data,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        context = None if self.ssl_verify else ssl._create_unverified_context()
        with urllib.request.urlopen(request, timeout=self.timeout, context=context) as response:
            return json.loads(response.read().decode("utf-8"))

    def _completion(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        return self._post_json(
            f"{self.base_url}/completions",
            {"model": self.served_model, **payload},
        )

    def _tokenize(self, text: str) -> List[int]:
        if text in self._token_cache:
            return self._token_cache[text]
        response = self._post_json(
            f"{self.root_url}/tokenize",
            {
                "model": self.served_model,
                "prompt": text,
                "add_special_tokens": False,
                "return_token_strs": False,
            },
        )
        for key in ("tokens", "token_ids", "input_ids"):
            value = response.get(key)
            if isinstance(value, list):
                token_ids = [int(token_id) for token_id in value]
                self._token_cache[text] = token_ids
                return token_ids
        raise RuntimeError(f"Unexpected tokenize response: {response}")

    def _render_prompt(
        self,
        query: Dict[str, Any],
        memory_ids: List[int],
        memories: List[Dict[str, Any]],
    ) -> str:
        prompt = build_answer_prompt(query, memories, memory_ids)
        if self.prompt_template != "correct_option_paren":
            raise ValueError("VLLMServerChoiceScorer currently supports correct_option_paren only")
        prompt = prompt.replace("Answer with only one option letter.\n\n", "")
        if prompt.endswith("Answer:"):
            prompt = prompt[: -len("Answer:")].rstrip()
        assistant_prefill = IO_CORRECT_OPTION_PREFILL
        if not self.use_chat_template or not hasattr(self.tokenizer, "apply_chat_template"):
            return prompt.rstrip() + "\n\n" + assistant_prefill
        messages = [
            {"role": "system", "content": IO_OPTION_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": assistant_prefill},
        ]
        try:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
                continue_final_message=True,
                enable_thinking=False,
            )
        except TypeError:
            pass
        except Exception:
            pass
        try:
            rendered = self.tokenizer.apply_chat_template(
                messages[:2],
                tokenize=False,
                add_generation_prompt=False,
                enable_thinking=False,
            )
        except TypeError:
            rendered = self.tokenizer.apply_chat_template(
                messages[:2],
                tokenize=False,
                add_generation_prompt=False,
            )
        except Exception:
            rendered = prompt
        if rendered == prompt:
            return prompt.rstrip() + "\n\n" + assistant_prefill
        return rendered.rstrip() + "\n<|im_start|>assistant\n" + assistant_prefill

    @staticmethod
    def _choice_top_logprobs(choice: Dict[str, Any]) -> Dict[str, float]:
        logprobs = choice.get("logprobs")
        if not isinstance(logprobs, dict):
            return {}
        top_logprobs = logprobs.get("top_logprobs") or []
        if not top_logprobs or not isinstance(top_logprobs[0], dict):
            return {}
        return {str(key): float(value) for key, value in top_logprobs[0].items()}

    @staticmethod
    def _lookup_label_in_topk(top_logprobs: Dict[str, float], label: str) -> Optional[float]:
        if label in top_logprobs:
            return float(top_logprobs[label])
        for token, value in top_logprobs.items():
            if token.strip() == label:
                return float(value)
        return None

    @staticmethod
    def _extract_prompt_token_logprob(
        choice: Dict[str, Any],
        token_index: int,
    ) -> Optional[float]:
        prompt_logprobs = choice.get("prompt_logprobs")
        prompt_token_ids = choice.get("prompt_token_ids")
        if isinstance(prompt_logprobs, list) and isinstance(prompt_token_ids, list):
            if token_index >= len(prompt_logprobs) or token_index >= len(prompt_token_ids):
                return None
            step = prompt_logprobs[token_index]
            token_id = prompt_token_ids[token_index]
            if isinstance(step, dict):
                value = step.get(str(token_id))
                if value is None:
                    value = step.get(token_id)
                if isinstance(value, dict) and isinstance(value.get("logprob"), (int, float)):
                    return float(value["logprob"])
                if isinstance(value, (int, float)):
                    return float(value)
        logprobs = choice.get("logprobs")
        if isinstance(logprobs, dict):
            token_logprobs = logprobs.get("token_logprobs")
            if isinstance(token_logprobs, list) and token_index < len(token_logprobs):
                value = token_logprobs[token_index]
                if isinstance(value, (int, float)):
                    return float(value)
        return None

    def _score_generation_topk(self, prompts: List[str], labels: List[str]) -> List[Optional[float]]:
        scores: List[Optional[float]] = [None] * len(prompts)
        for start in range(0, len(prompts), self.request_batch_size):
            batch_prompts = prompts[start : start + self.request_batch_size]
            response = self._completion(
                {
                    "prompt": batch_prompts,
                    "max_tokens": 1,
                    "temperature": 0.0,
                    "logprobs": self.top_k,
                    "echo": False,
                }
            )
            self.stats["generation_topk_calls"] += 1
            choices = response.get("choices") or []
            for choice in choices:
                local_idx = int(choice.get("index", 0))
                idx = start + local_idx
                if idx >= len(prompts):
                    continue
                value = self._lookup_label_in_topk(
                    self._choice_top_logprobs(choice), labels[idx]
                )
                if value is not None:
                    self.stats["gold_in_topk"] += 1
                scores[idx] = value
        return scores

    def _score_prompt_logprobs(
        self,
        prompt_labels: List[Tuple[str, str]],
        missing_indices: Optional[List[int]] = None,
    ) -> Dict[int, float]:
        indices = missing_indices if missing_indices is not None else list(range(len(prompt_labels)))
        result: Dict[int, float] = {}
        encoded: List[Tuple[int, str, str, int]] = []
        for idx in indices:
            prompt, label = prompt_labels[idx]
            encoded.append((idx, prompt, label, len(self._tokenize(prompt))))
        for start in range(0, len(encoded), self.request_batch_size):
            batch = encoded[start : start + self.request_batch_size]
            response = self._completion(
                {
                    "prompt": [prompt + label for _idx, prompt, label, _base_len in batch],
                    "max_tokens": 1,
                    "temperature": 0.0,
                    "prompt_logprobs": self.prompt_logprobs,
                    "logprobs": 1,
                    "echo": True,
                }
            )
            self.stats["prompt_logprobs_calls"] += 1
            choices = response.get("choices") or []
            for choice in choices:
                local_idx = int(choice.get("index", 0))
                if local_idx >= len(batch):
                    continue
                original_idx, _prompt, _label, base_len = batch[local_idx]
                value = self._extract_prompt_token_logprob(choice, base_len)
                if value is None:
                    raise RuntimeError(
                        f"vLLM prompt_logprobs missing gold token score at index={original_idx}"
                    )
                result[original_idx] = float(value)
        return result

    def _score_labels(self, prompt_labels: List[Tuple[str, str]]) -> List[float]:
        if not prompt_labels:
            return []
        prompts = [item[0] for item in prompt_labels]
        labels = [item[1] for item in prompt_labels]
        scores: List[Optional[float]]
        if self.mode in {"generation_topk", "hybrid"}:
            scores = self._score_generation_topk(prompts, labels)
        else:
            scores = [None] * len(prompt_labels)

        missing = [idx for idx, value in enumerate(scores) if value is None]
        if missing and self.mode == "generation_topk":
            raise RuntimeError(
                f"Gold label missing from top-{self.top_k} for {len(missing)}/{len(scores)} prompts; "
                "use VLLM_SCORER_MODE=hybrid or prompt_logprobs"
            )
        if missing:
            self.stats["fallback_count"] += len(missing)
            fallback = self._score_prompt_logprobs(prompt_labels, missing)
            for idx, value in fallback.items():
                scores[idx] = value
        self.stats["score_count"] += len(scores)
        if any(value is None for value in scores):
            missing = [idx for idx, value in enumerate(scores) if value is None]
            raise RuntimeError(f"Missing vLLM scores for indices: {missing[:10]}")
        return [float(value) for value in scores if value is not None]

    def score_gold_sequences(
        self,
        query: Dict[str, Any],
        memory_id_sequences: List[List[int]],
        memories: List[Dict[str, Any]],
    ) -> List[float]:
        label = query["answer"]
        prompt_labels = [
            (self._render_prompt(query, memory_ids, memories), label)
            for memory_ids in memory_id_sequences
        ]
        return self._score_labels(prompt_labels)

    def predict(
        self,
        query: Dict[str, Any],
        memory_ids: List[int],
        memories: List[Dict[str, Any]],
    ) -> Tuple[str, Dict[str, float]]:
        labels = LETTERS[: len(query["options"])]
        prompt = self._render_prompt(query, memory_ids, memories)
        scores = dict(zip(labels, self._score_labels([(prompt, label) for label in labels])))
        prediction = max(scores, key=scores.get)
        return prediction, scores

    def predict_cot(self, *_args, **_kwargs):
        raise NotImplementedError("VLLMServerChoiceScorer only supports IO logprob scoring")

    def predict_cot_no_memory(self, *_args, **_kwargs):
        raise NotImplementedError("VLLMServerChoiceScorer only supports IO logprob scoring")


class VLLMServerCotCorrectnessScorer:
    def __init__(
        self,
        model_name: str,
        max_length: int = 32768,
        use_chat_template: bool = True,
        label_style: str = "bare",
        prompt_template: str = "correct_option_paren",
    ) -> None:
        del label_style, prompt_template
        from transformers import AutoTokenizer

        self.model_name = model_name
        self.served_model = os.environ.get("VLLM_SCORER_SERVED_MODEL", model_name)
        self.base_url = os.environ.get("VLLM_SCORER_BASE_URL", "http://127.0.0.1:8000/v1").rstrip("/")
        self.api_key = os.environ.get("VLLM_SCORER_API_KEY", "EMPTY")
        self.timeout = float(os.environ.get("VLLM_SCORER_TIMEOUT", "1800"))
        self.ssl_verify = os.environ.get("VLLM_SCORER_SSL_VERIFY", "1").lower() not in {"0", "false", "no"}
        self.max_length = max_length
        self.use_chat_template = use_chat_template
        self.request_batch_size = int(os.environ.get("VLLM_COT_SCORER_REQUEST_BATCH_SIZE", os.environ.get("VLLM_SCORER_REQUEST_BATCH_SIZE", "8")))
        self.max_tokens = int(os.environ.get("VLLM_COT_SCORER_MAX_TOKENS", "4096"))
        self.stop = [
            token
            for token in os.environ.get("VLLM_COT_SCORER_STOP", "<END>").split("|")
            if token
        ]
        self.save_generations = os.environ.get("VLLM_COT_SCORER_SAVE_GENERATIONS", "").lower() in {"1", "true", "yes"}
        self.generations_file = _normalize_optional_arg(os.environ.get("VLLM_COT_SCORER_GENERATIONS_FILE"))
        if self.generations_file:
            Path(self.generations_file).parent.mkdir(parents=True, exist_ok=True)
        self.stats = {
            "score_count": 0,
            "correct_count": 0,
            "missing_final_answer": 0,
            "completion_calls": 0,
        }

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True,
            local_files_only=os.environ.get("HF_HUB_OFFLINE") == "1",
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def _post_json(self, url: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        data = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=data,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        context = None if self.ssl_verify else ssl._create_unverified_context()
        with urllib.request.urlopen(request, timeout=self.timeout, context=context) as response:
            return json.loads(response.read().decode("utf-8"))

    def _completion(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        return self._post_json(
            f"{self.base_url}/completions",
            {"model": self.served_model, **payload},
        )

    def _render_cot_prompt(
        self,
        query: Dict[str, Any],
        memory_ids: List[int],
        memories: List[Dict[str, Any]],
    ) -> str:
        prompt = build_cot_answer_prompt(query, memories, memory_ids)
        if not self.use_chat_template or not hasattr(self.tokenizer, "apply_chat_template"):
            return prompt
        messages = [
            {
                "role": "system",
                "content": STRICT_COT_SYSTEM_PROMPT,
            },
            {"role": "user", "content": prompt},
        ]
        try:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            return prompt

    @staticmethod
    def _choice_text(choice: Dict[str, Any]) -> str:
        text = choice.get("text")
        if isinstance(text, str):
            return text
        message = choice.get("message")
        if isinstance(message, dict) and isinstance(message.get("content"), str):
            return message["content"]
        return ""

    def _score_prompts(
        self,
        prompts: List[str],
        labels: List[str],
        meta: List[Dict[str, Any]],
    ) -> List[float]:
        scores: List[Optional[float]] = [None] * len(prompts)
        labels_by_idx = {idx: label for idx, label in enumerate(labels)}
        records_to_write: List[Dict[str, Any]] = []
        for start in range(0, len(prompts), self.request_batch_size):
            batch_prompts = prompts[start : start + self.request_batch_size]
            response = self._completion(
                {
                    "prompt": batch_prompts,
                    "max_tokens": self.max_tokens,
                    "temperature": 0.0,
                    "stop": self.stop or None,
                }
            )
            self.stats["completion_calls"] += 1
            choices = response.get("choices") or []
            for choice in choices:
                local_idx = int(choice.get("index", 0))
                idx = start + local_idx
                if idx >= len(prompts):
                    continue
                generated_text = self._choice_text(choice)
                label = labels_by_idx[idx]
                labels_for_query = meta[idx]["labels"]
                prediction, parse_status = QwenChoiceScorer._parse_final_answer_with_status(
                    generated_text, labels_for_query
                )
                correct = bool(prediction and prediction == label)
                score = 1.0 if correct else 0.0
                if parse_status == "missing_final_answer":
                    self.stats["missing_final_answer"] += 1
                if correct:
                    self.stats["correct_count"] += 1
                scores[idx] = score
                if self.save_generations or self.generations_file:
                    records_to_write.append(
                        {
                            **meta[idx],
                            "gold": label,
                            "prediction": prediction,
                            "parse_status": parse_status,
                            "score": score,
                            "generated_text": generated_text,
                            "finish_reason": choice.get("finish_reason"),
                        }
                    )
        self.stats["score_count"] += len(prompts)
        if records_to_write and self.generations_file:
            with Path(self.generations_file).open("a", encoding="utf-8") as f:
                for record in records_to_write:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
        if any(score is None for score in scores):
            missing = [idx for idx, score in enumerate(scores) if score is None]
            raise RuntimeError(f"Missing CoT correctness scores for indices: {missing[:10]}")
        return [float(score) for score in scores if score is not None]

    def score_gold_sequences(
        self,
        query: Dict[str, Any],
        memory_id_sequences: List[List[int]],
        memories: List[Dict[str, Any]],
    ) -> List[float]:
        labels = LETTERS[: len(query["options"])]
        prompts = [
            self._render_cot_prompt(query, memory_ids, memories)
            for memory_ids in memory_id_sequences
        ]
        meta = [
            {
                "query_id": query.get("query_id"),
                "question_id": query.get("question_id"),
                "memory_ids": memory_ids,
                "labels": labels,
            }
            for memory_ids in memory_id_sequences
        ]
        return self._score_prompts(prompts, [query["answer"]] * len(prompts), meta)

    def predict(self, *_args, **_kwargs):
        raise NotImplementedError("VLLMServerCotCorrectnessScorer only supports sequence scoring")

    def predict_cot(self, *_args, **_kwargs):
        raise NotImplementedError("VLLMServerCotCorrectnessScorer only supports sequence scoring")

    def predict_cot_no_memory(self, *_args, **_kwargs):
        raise NotImplementedError("VLLMServerCotCorrectnessScorer only supports sequence scoring")


class ChatCompletionsChoiceScorer:
    def __init__(
        self,
        model_name: str,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        timeout: Optional[float] = None,
        max_retries: Optional[int] = None,
    ) -> None:
        self.model_name = os.environ.get("UTU_LLM_MODEL") or model_name
        self.base_url = (base_url or os.environ.get("UTU_LLM_BASE_URL") or "").rstrip("/")
        self.api_key = api_key or os.environ.get("UTU_LLM_API_KEY")
        self.timeout = float(os.environ.get("UTU_LLM_TIMEOUT", timeout or 120))
        self.max_retries = int(os.environ.get("UTU_LLM_MAX_RETRIES", max_retries or 3))
        self.temperature = float(os.environ.get("UTU_LLM_TEMPERATURE", "0"))
        self.io_max_tokens = int(os.environ.get("UTU_LLM_IO_MAX_TOKENS", "512"))
        self.ssl_verify = os.environ.get("UTU_LLM_SSL_VERIFY", "true").lower() not in {
            "0",
            "false",
            "no",
        }

        if not self.base_url:
            raise ValueError(
                "UTU_LLM_BASE_URL is required when UTU_LLM_TYPE=chat.completions"
            )
        if not self.api_key:
            raise ValueError(
                "UTU_LLM_API_KEY is required when UTU_LLM_TYPE=chat.completions"
            )

    @property
    def completions_url(self) -> str:
        if self.base_url.endswith("/chat/completions"):
            return self.base_url
        return f"{self.base_url}/chat/completions"

    def _request_chat_completion(
        self,
        messages: List[Dict[str, str]],
        max_tokens: int,
    ) -> Dict[str, Any]:
        payload = {
            "model": self.model_name,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": max_tokens,
        }
        data = json.dumps(payload).encode("utf-8")
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        ssl_context = None if self.ssl_verify else ssl._create_unverified_context()
        last_error: Optional[BaseException] = None
        tracer = _get_phoenix_tracer()
        for attempt in range(self.max_retries):
            request = urllib.request.Request(
                self.completions_url,
                data=data,
                headers=headers,
                method="POST",
            )
            try:
                if tracer is None:
                    with urllib.request.urlopen(
                        request,
                        timeout=self.timeout,
                        context=ssl_context,
                    ) as response:
                        return json.loads(response.read().decode("utf-8"))
                with tracer.start_as_current_span("chat.completions") as span:
                    span.set_attribute("llm.model_name", self.model_name)
                    span.set_attribute("llm.request.max_tokens", max_tokens)
                    span.set_attribute("llm.request.temperature", self.temperature)
                    span.set_attribute("llm.request.message_count", len(messages))
                    span.set_attribute(
                        "llm.input_messages",
                        _truncate_for_trace(json.dumps(messages, ensure_ascii=False)),
                    )
                    with urllib.request.urlopen(
                        request,
                        timeout=self.timeout,
                        context=ssl_context,
                    ) as response:
                        payload = json.loads(response.read().decode("utf-8"))
                    choices = payload.get("choices") or []
                    if choices:
                        choice = choices[0]
                        message = choice.get("message") or {}
                        content = message.get("content") or ""
                        reasoning_content = message.get("reasoning_content") or ""
                        span.set_attribute("llm.response.finish_reason", choice.get("finish_reason", ""))
                        span.set_attribute("llm.output", _truncate_for_trace(str(content)))
                        span.set_attribute(
                            "llm.reasoning_content",
                            _truncate_for_trace(str(reasoning_content)),
                        )
                    span.set_attribute("llm.response.choice_count", len(choices))
                    return payload
            except urllib.error.HTTPError as exc:
                last_error = exc
                if exc.code not in {429, 500, 502, 503, 504}:
                    error_body = exc.read().decode("utf-8", errors="replace")
                    raise RuntimeError(
                        f"Chat completions API failed with HTTP {exc.code}: {error_body}"
                    ) from exc
            except (urllib.error.URLError, TimeoutError) as exc:
                last_error = exc
            if attempt + 1 < self.max_retries:
                time.sleep(min(2**attempt, 8))
        raise RuntimeError("Chat completions API failed after retries") from last_error

    @staticmethod
    def _parse_option_answer(text: str, labels: List[str]) -> Tuple[str, str]:
        prediction, status = QwenChoiceScorer._parse_final_answer_with_status(
            text, labels
        )
        if prediction:
            return prediction, status
        labels_pattern = "".join(re.escape(label) for label in labels)
        patterns = [
            rf"^\s*[\(\[]?\s*([{labels_pattern}])\s*[\)\].。]?\s*$",
            rf"(?:answer|option|答案|选项)\s*(?:is|是|为|:|：)?\s*[\(\[]?\s*([{labels_pattern}])\s*[\)\]]?",
            rf"[\(\[]\s*([{labels_pattern}])\s*[\)\]]",
        ]
        for pattern in patterns:
            matches = list(re.finditer(pattern, text, flags=re.IGNORECASE))
            if matches:
                return matches[-1].group(1).upper(), "parsed_option_answer"
        return "", "missing_option_answer"

    def _chat_content(self, response: Dict[str, Any]) -> str:
        choices = response.get("choices") or []
        if not choices:
            return ""
        message = choices[0].get("message") or {}
        content = message.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, dict):
                    text = item.get("text") or item.get("content")
                    if isinstance(text, str):
                        parts.append(text)
            return "\n".join(parts)
        return ""

    @staticmethod
    def _chat_metadata(response: Dict[str, Any]) -> Dict[str, Any]:
        choices = response.get("choices") or []
        if not choices:
            return {
                "finish_reason": "",
                "reasoning_content": "",
                "raw_choice_count": 0,
            }
        choice = choices[0]
        message = choice.get("message") or {}
        reasoning_content = message.get("reasoning_content")
        if not isinstance(reasoning_content, str):
            reasoning_content = ""
        return {
            "finish_reason": choice.get("finish_reason", ""),
            "reasoning_content": reasoning_content,
            "raw_choice_count": len(choices),
        }

    def score_gold_sequences(
        self,
        query: Dict[str, Any],
        memory_id_sequences: List[List[int]],
        memories: List[Dict[str, Any]],
    ) -> List[float]:
        del query, memory_id_sequences, memories
        raise NotImplementedError(
            "chat.completions API backend does not support log-probability sequence "
            "scoring. Disable --compute-final-delta or use a local scorer for data "
            "generation/oracle scoring."
        )

    def predict(
        self,
        query: Dict[str, Any],
        memory_ids: List[int],
        memories: List[Dict[str, Any]],
    ) -> Tuple[str, Dict[str, Any]]:
        labels = LETTERS[: len(query["options"])]
        prompt = build_answer_prompt(query, memories, memory_ids)
        messages = [
            {
                "role": "system",
                "content": "You are a careful math expert. Return only one option letter.",
            },
            {"role": "user", "content": prompt},
        ]
        tracer = _get_phoenix_tracer()
        span_context = (
            tracer.start_as_current_span("ampo.api.predict_io")
            if tracer
            else contextlib.nullcontext()
        )
        with span_context as span:
            if span:
                span.set_attribute("llm.model_name", self.model_name)
                span.set_attribute("ampo.query_id", str(query.get("query_id", "")))
                span.set_attribute("ampo.memory_count", len(memory_ids))
                span.set_attribute("ampo.max_tokens", self.io_max_tokens)
                span.set_attribute("ampo.prompt_chars", len(prompt))
            response = self._request_chat_completion(
                messages, max_tokens=self.io_max_tokens
            )
            generated_text = self._chat_content(response)
            api_meta = self._chat_metadata(response)
            prediction, parse_status = self._parse_option_answer(generated_text, labels)
            if span:
                span.set_attribute("ampo.parse_status", parse_status)
                span.set_attribute("ampo.parsed_answer", prediction)
                span.set_attribute("ampo.finish_reason", api_meta["finish_reason"])
                span.set_attribute("ampo.output_chars", len(generated_text))
                span.set_attribute(
                    "ampo.reasoning_chars", len(api_meta["reasoning_content"])
                )
        return prediction, {
            "generated_text": generated_text,
            "parse_status": parse_status,
            "parsed_answer": prediction,
            "api_model": self.model_name,
            "api_finish_reason": api_meta["finish_reason"],
            "api_reasoning_content": api_meta["reasoning_content"],
            "api_io_max_tokens": self.io_max_tokens,
        }

    def predict_cot(
        self,
        query: Dict[str, Any],
        memory_ids: List[int],
        memories: List[Dict[str, Any]],
        max_new_tokens: int = 512,
    ) -> Tuple[str, Dict[str, Any]]:
        labels = LETTERS[: len(query["options"])]
        prompt = build_cot_answer_prompt(query, memories, memory_ids)
        messages = [
            {
                "role": "system",
                "content": STRICT_COT_SYSTEM_PROMPT,
            },
            {"role": "user", "content": prompt},
        ]
        tracer = _get_phoenix_tracer()
        span_context = (
            tracer.start_as_current_span("ampo.api.predict_cot")
            if tracer
            else contextlib.nullcontext()
        )
        with span_context as span:
            if span:
                span.set_attribute("llm.model_name", self.model_name)
                span.set_attribute("ampo.query_id", str(query.get("query_id", "")))
                span.set_attribute("ampo.memory_count", len(memory_ids))
                span.set_attribute("ampo.max_tokens", max_new_tokens)
                span.set_attribute("ampo.prompt_chars", len(prompt))
            response = self._request_chat_completion(messages, max_tokens=max_new_tokens)
            generated_text = self._chat_content(response)
            api_meta = self._chat_metadata(response)
            prediction, parse_status = QwenChoiceScorer._parse_final_answer_with_status(
                generated_text, labels
            )
            if not prediction:
                prediction, parse_status = self._parse_option_answer(generated_text, labels)
            if span:
                span.set_attribute("ampo.parse_status", parse_status)
                span.set_attribute("ampo.parsed_answer", prediction)
                span.set_attribute("ampo.finish_reason", api_meta["finish_reason"])
                span.set_attribute("ampo.output_chars", len(generated_text))
                span.set_attribute(
                    "ampo.reasoning_chars", len(api_meta["reasoning_content"])
                )
        return prediction, {
            "generated_text": generated_text,
            "parse_status": parse_status,
            "parsed_answer": prediction,
            "api_model": self.model_name,
            "api_finish_reason": api_meta["finish_reason"],
            "api_reasoning_content": api_meta["reasoning_content"],
            "api_cot_max_new_tokens": max_new_tokens,
        }

    def predict_cot_no_memory(
        self,
        query: Dict[str, Any],
        max_new_tokens: int = 512,
    ) -> Tuple[str, Dict[str, Any]]:
        return self.predict_cot(query, [], [], max_new_tokens=max_new_tokens)


def build_scorer(
    model_name: str,
    device: str,
    dtype: str,
    batch_size: int,
    max_length: int,
    device_map: Optional[str] = None,
    max_memory: Optional[str] = None,
    use_chat_template: bool = True,
    label_style: str = "bare",
    prompt_answer_trailing_space: bool = False,
    assistant_prefill_answer: bool = False,
    prompt_template: str = "correct_option_paren",
):
    if model_name == "mock":
        return MockChoiceScorer()
    if os.environ.get("AMPO_SCORER_BACKEND", "").lower() in {
        "vllm_server",
        "vllm_server_hybrid",
        "vllm_generation_topk",
        "vllm_prompt_logprobs",
    }:
        mode_by_backend = {
            "vllm_server": "hybrid",
            "vllm_server_hybrid": "hybrid",
            "vllm_generation_topk": "generation_topk",
            "vllm_prompt_logprobs": "prompt_logprobs",
        }
        backend = os.environ.get("AMPO_SCORER_BACKEND", "").lower()
        os.environ.setdefault("VLLM_SCORER_MODE", mode_by_backend[backend])
        del device, dtype, batch_size, device_map, max_memory
        return VLLMServerChoiceScorer(
            model_name=model_name,
            max_length=max_length,
            use_chat_template=use_chat_template,
            label_style=label_style,
            prompt_template=prompt_template,
        )
    if os.environ.get("AMPO_SCORER_BACKEND", "").lower() in {
        "vllm_cot_correctness",
        "vllm_server_cot_correctness",
    }:
        del device, dtype, batch_size, device_map, max_memory
        return VLLMServerCotCorrectnessScorer(
            model_name=model_name,
            max_length=max_length,
            use_chat_template=use_chat_template,
            label_style=label_style,
            prompt_template=prompt_template,
        )
    if os.environ.get("UTU_LLM_TYPE") == "chat.completions":
        del device, dtype, batch_size, max_length, device_map, max_memory
        return ChatCompletionsChoiceScorer(model_name=model_name)
    return QwenChoiceScorer(
        model_name=model_name,
        device=device,
        dtype=dtype,
        batch_size=batch_size,
        max_length=max_length,
        use_chat_template=use_chat_template,
        label_style=label_style,
        prompt_answer_trailing_space=prompt_answer_trailing_space,
        assistant_prefill_answer=assistant_prefill_answer,
        prompt_template=prompt_template,
        device_map=device_map,
        max_memory=max_memory,
    )


def score_many_with_progress(
    scorer,
    query: Dict[str, Any],
    memory_id_sequences: List[List[int]],
    memories: List[Dict[str, Any]],
    batch_size: int,
    desc: str,
) -> List[float]:
    scores: List[float] = []
    for batch in tqdm(
        list(_batched(memory_id_sequences, batch_size)),
        desc=desc,
        leave=False,
        ncols=100,
    ):
        scores.extend(scorer.score_gold_sequences(query, batch, memories))
    return scores
