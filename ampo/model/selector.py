from __future__ import annotations


from dataclasses import dataclass

from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


from transformers import BertConfig, BertModel, PreTrainedModel, PretrainedConfig

from transformers.utils import ModelOutput


class MwANBertSelfAttention(nn.Module):

    def __init__(self, config: BertConfig, *, is_cross_attention: bool = False, layer_idx: int | None = None):
        super().__init__()
        if config.hidden_size % config.num_attention_heads != 0:
            raise ValueError(
                f"hidden_size={config.hidden_size} must be divisible by "
                f"num_attention_heads={config.num_attention_heads}."
            )
        self.config = config
        self.is_cross_attention = is_cross_attention
        self.layer_idx = layer_idx
        self.is_decoder = bool(getattr(config, "is_decoder", False))
        self.is_causal = self.is_decoder and not is_cross_attention
        self.num_attention_heads = config.num_attention_heads
        self.attention_head_size = config.hidden_size // config.num_attention_heads
        self.all_head_size = self.num_attention_heads * self.attention_head_size
        self.query = nn.Linear(config.hidden_size, self.all_head_size)
        self.key = nn.Linear(config.hidden_size, self.all_head_size)
        self.value = nn.Linear(config.hidden_size, self.all_head_size)
        self.dropout = nn.Dropout(config.attention_probs_dropout_prob)
        self.scaling = self.attention_head_size**-0.5

        hidden_mult = int(getattr(config, "mwan_attention_hidden_mult", 1))
        inner = max(self.attention_head_size, self.attention_head_size * hidden_mult)
        rank = int(getattr(config, "mwan_attention_bilinear_rank", 32))
        rank = max(1, min(rank, self.attention_head_size))
        eps = float(getattr(config, "layer_norm_eps", 1e-12))

        self.concat_mlp = nn.Sequential(
            nn.LayerNorm(2 * self.attention_head_size, eps=eps),
            nn.Linear(2 * self.attention_head_size, inner),
            nn.GELU(),
            nn.Linear(inner, 1),
        )
        self.bilinear_q = nn.Linear(self.attention_head_size, rank, bias=False)
        self.bilinear_k = nn.Linear(self.attention_head_size, rank, bias=False)
        self.bilinear_rank = rank
        self.product_mlp = nn.Sequential(
            nn.LayerNorm(self.attention_head_size, eps=eps),
            nn.Linear(self.attention_head_size, inner),
            nn.GELU(),
            nn.Linear(inner, 1),
        )
        self.minus_mlp = nn.Sequential(
            nn.LayerNorm(self.attention_head_size, eps=eps),
            nn.Linear(self.attention_head_size, inner),
            nn.GELU(),
            nn.Linear(inner, 1),
        )
        self.branch_logits = nn.Parameter(torch.zeros(5))
        self._last_debug: Dict[str, Any] = {}

    def _shape(self, tensor: torch.Tensor, seq_len: int, bsz: int) -> torch.Tensor:
        return tensor.view(bsz, seq_len, self.num_attention_heads, self.attention_head_size).transpose(1, 2)

    def _mwan_scores(self, query_layer: torch.Tensor, key_layer: torch.Tensor) -> torch.Tensor:
        dot_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2)) * self.scaling

        q_pair = query_layer.unsqueeze(3)
        k_pair = key_layer.unsqueeze(2)
        q_exp = q_pair.expand(-1, -1, -1, key_layer.shape[2], -1)
        k_exp = k_pair.expand(-1, -1, query_layer.shape[2], -1, -1)

        concat_scores = self.concat_mlp(torch.cat([q_exp, k_exp], dim=-1)).squeeze(-1)
        q_b = self.bilinear_q(query_layer).unsqueeze(3)
        k_b = self.bilinear_k(key_layer).unsqueeze(2)
        bilinear_scores = (q_b * k_b).sum(dim=-1) / (self.bilinear_rank**0.5)
        product_scores = self.product_mlp(q_exp * k_exp).squeeze(-1)
        minus_scores = self.minus_mlp(torch.abs(q_exp - k_exp)).squeeze(-1)
        branch_scores = torch.stack(
            [dot_scores, concat_scores, bilinear_scores, product_scores, minus_scores],
            dim=-1,
        )
        weights = torch.softmax(self.branch_logits, dim=0)
        return (branch_scores * weights).sum(dim=-1)

    def _causal_bias(self, scores: torch.Tensor) -> torch.Tensor:


        q_len = scores.shape[-2]
        kv_len = scores.shape[-1]
        diagonal = kv_len - q_len
        allowed = torch.ones(q_len, kv_len, dtype=torch.bool, device=scores.device).tril(diagonal=diagonal)
        bias = torch.zeros(q_len, kv_len, dtype=scores.dtype, device=scores.device)
        bias = bias.masked_fill(~allowed, torch.finfo(scores.dtype).min)
        return bias.view(1, 1, q_len, kv_len)

    def _apply_attention_mask(
        self,
        attention_scores: torch.Tensor,
        attention_mask: torch.Tensor | None,
    ) -> torch.Tensor:


        applied_causal_mask = False
        if attention_mask is not None:
            attention_scores = attention_scores + attention_mask
        elif self.is_causal:
            attention_scores = attention_scores + self._causal_bias(attention_scores)
            applied_causal_mask = True

        self._last_debug = {
            "input_attention_mask_is_none": attention_mask is None,
            "applied_internal_causal_mask": applied_causal_mask,
            "is_causal": self.is_causal,
            "scores_shape": list(attention_scores.shape),
            "scores_min_after_mask": float(attention_scores.detach().float().min().item()),
            "scores_max_after_mask": float(attention_scores.detach().float().max().item()),
        }
        if applied_causal_mask:
            q_len = attention_scores.shape[-2]
            kv_len = attention_scores.shape[-1]
            sample = self._causal_bias(attention_scores)[0, 0, : min(6, q_len), : min(6, kv_len)]
            self._last_debug["internal_causal_bias_sample"] = sample.detach().float().cpu().tolist()
        return attention_scores

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.FloatTensor | None = None,
        head_mask: torch.FloatTensor | None = None,
        encoder_hidden_states: torch.FloatTensor | None = None,
        encoder_attention_mask: torch.FloatTensor | None = None,
        past_key_values=None,
        past_key_value=None,
        output_attentions: bool = False,
        **kwargs,
    ) -> tuple[torch.Tensor, ...]:
        if encoder_hidden_states is not None:
            raise ValueError(
                "MwANBertSelfAttention received encoder_hidden_states. "
                "Use MwANBertCrossAttention for decoder cross-attention."
            )
        input_shape = hidden_states.shape[:-1]
        bsz = hidden_states.shape[0]
        query_layer = self._shape(self.query(hidden_states), hidden_states.shape[1], bsz)
        key_layer = self._shape(self.key(hidden_states), hidden_states.shape[1], bsz)
        value_layer = self._shape(self.value(hidden_states), hidden_states.shape[1], bsz)

        attention_scores = self._mwan_scores(query_layer, key_layer)
        attention_scores = self._apply_attention_mask(attention_scores, attention_mask)
        attention_probs = F.softmax(attention_scores, dim=-1)
        if self.is_causal:
            q_len = attention_probs.shape[-2]
            kv_len = attention_probs.shape[-1]
            diagonal = kv_len - q_len
            future = ~torch.ones(q_len, kv_len, dtype=torch.bool, device=attention_probs.device).tril(diagonal=diagonal)
            future_mass = attention_probs.masked_select(future.view(1, 1, q_len, kv_len)).sum()
            self._last_debug["future_attention_mass_before_dropout"] = float(future_mass.detach().float().item())
        if head_mask is not None:
            attention_probs = attention_probs * head_mask
        attention_probs = self.dropout(attention_probs)
        context_layer = torch.matmul(attention_probs, value_layer)
        context_layer = context_layer.transpose(1, 2).reshape(*input_shape, self.all_head_size).contiguous()
        return context_layer, attention_probs


class MwANBertCrossAttention(MwANBertSelfAttention):


    def __init__(self, config: BertConfig, *, layer_idx: int | None = None):
        super().__init__(config, is_cross_attention=True, layer_idx=layer_idx)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.FloatTensor | None = None,
        head_mask: torch.FloatTensor | None = None,
        encoder_hidden_states: torch.FloatTensor | None = None,
        encoder_attention_mask: torch.FloatTensor | None = None,
        past_key_values=None,
        past_key_value=None,
        output_attentions: bool = False,
        **kwargs,
    ) -> tuple[torch.Tensor, ...]:
        if encoder_hidden_states is None:
            raise ValueError("encoder_hidden_states must be provided for MwAN cross-attention.")
        input_shape = hidden_states.shape[:-1]
        bsz = hidden_states.shape[0]
        query_layer = self._shape(self.query(hidden_states), hidden_states.shape[1], bsz)
        key_layer = self._shape(self.key(encoder_hidden_states), encoder_hidden_states.shape[1], bsz)
        value_layer = self._shape(self.value(encoder_hidden_states), encoder_hidden_states.shape[1], bsz)

        attention_scores = self._mwan_scores(query_layer, key_layer)
        cross_mask = encoder_attention_mask if encoder_attention_mask is not None else attention_mask
        attention_scores = self._apply_attention_mask(attention_scores, cross_mask)
        attention_probs = F.softmax(attention_scores, dim=-1)
        if head_mask is not None:
            attention_probs = attention_probs * head_mask
        attention_probs = self.dropout(attention_probs)
        context_layer = torch.matmul(attention_probs, value_layer)
        context_layer = context_layer.transpose(1, 2).reshape(*input_shape, self.all_head_size).contiguous()
        return context_layer, attention_probs


@dataclass
class CLSICLDecoderOutput(ModelOutput):


    loss: Optional[torch.FloatTensor] = None

    logits: Optional[torch.FloatTensor] = None

    predictions: Optional[torch.LongTensor] = None

    token_accuracy: Optional[torch.FloatTensor] = None

    sequence_accuracy: Optional[torch.FloatTensor] = None

    valid_token_count: Optional[torch.LongTensor] = None

    hidden_states: Optional[Tuple[torch.FloatTensor, ...]] = None

    attentions: Optional[Tuple[torch.FloatTensor, ...]] = None


class CLSICLDecoderConfig(PretrainedConfig):


    model_type = "cls_icl_decoder"

    def __init__(
        self,
        input_dim: int = 768,
        hidden_size: int = 256,
        K: int = 32,
        max_decode_len: Optional[int] = None,
        shot_num: int = 6,
        n_layer: int = 4,
        n_head: int = 8,
        n_inner: Optional[int] = None,
        dropout: float = 0.1,
        attn_pdrop: Optional[float] = None,
        resid_pdrop: Optional[float] = None,
        embd_pdrop: Optional[float] = None,
        layer_norm_epsilon: float = 1e-5,
        label_smoothing: float = 0.0,
        ignore_index: int = -100,
        temperature: float = 1.0,
        initializer_range: float = 0.02,
        prevent_duplicate: bool = True,
        pointer_normalize: bool = False,
        pointer_scale: bool = True,
        candidate_token_offset: int = 0,
        bos_token_id: Optional[int] = None,
        eos_token_id: Optional[int] = None,
        allow_legacy_zero_based_labels: bool = False,
        use_candidate_pos: bool = True,
        use_decode_pos: bool = True,
        mwan_attention_hidden_mult: int = 1,
        mwan_attention_bilinear_rank: int = 32,
        **kwargs: Any,
    ):


        super().__init__(**kwargs)


        if max_decode_len is None:
            max_decode_len = shot_num + 1


        self.input_dim = input_dim

        self.hidden_size = hidden_size

        self.K = K

        self.max_decode_len = max_decode_len

        self.shot_num = max_decode_len


        self.n_layer = n_layer

        self.n_head = n_head

        self.n_inner = n_inner if n_inner is not None else hidden_size * 4


        self.dropout = dropout

        self.attn_pdrop = dropout if attn_pdrop is None else attn_pdrop

        self.resid_pdrop = dropout if resid_pdrop is None else resid_pdrop

        self.embd_pdrop = dropout if embd_pdrop is None else embd_pdrop


        self.layer_norm_epsilon = layer_norm_epsilon

        self.label_smoothing = label_smoothing

        self.ignore_index = ignore_index

        self.temperature = temperature

        self.initializer_range = initializer_range


        self.prevent_duplicate = prevent_duplicate

        self.pointer_normalize = pointer_normalize
        self.pointer_scale = pointer_scale


        if candidate_token_offset < 0:
            raise ValueError(
                f"candidate_token_offset must be non-negative, got {candidate_token_offset}."
            )
        self.candidate_token_offset = candidate_token_offset


        self.bos_token_id = (
            candidate_token_offset + K if bos_token_id is None else bos_token_id
        )


        self.eos_token_id = (
            candidate_token_offset + K + 1 if eos_token_id is None else eos_token_id
        )

        self.allow_legacy_zero_based_labels = allow_legacy_zero_based_labels


        self.use_candidate_pos = use_candidate_pos

        self.use_decode_pos = use_decode_pos

        self.mwan_attention_hidden_mult = int(mwan_attention_hidden_mult)
        self.mwan_attention_bilinear_rank = int(mwan_attention_bilinear_rank)


        self.vocab_size = max(self.bos_token_id, self.eos_token_id, candidate_token_offset + K - 1) + 1


        self.n_positions = 1 + (2 * K) + max_decode_len

        self.return_dict = True


class CLSICLDecoder(PreTrainedModel):


    config_class = CLSICLDecoderConfig
    base_model_prefix = "cls_icl_decoder"
    supports_gradient_checkpointing = True

    def __init__(self, config: CLSICLDecoderConfig):

        super().__init__(config)


        self.config = config

        h = config.hidden_size


        self.query_proj = nn.Linear(config.input_dim, h)
        self.cand_proj = nn.Linear(config.input_dim, h)


        self.input_layernorm = nn.LayerNorm(h, eps=config.layer_norm_epsilon)

        self.input_dropout = nn.Dropout(config.dropout)


        self.type_embeddings = nn.Embedding(4, h)

        self.candidate_token_embeddings = nn.Embedding(config.K, h)

        self.candidate_position_embeddings = nn.Embedding(config.K, h)

        self.decode_position_embeddings = nn.Embedding(config.max_decode_len, h)

        self.decoder_token_embeddings = nn.Embedding(config.vocab_size, h)


        encoder_config = BertConfig(
            hidden_size=h,
            num_hidden_layers=config.n_layer,
            num_attention_heads=config.n_head,
            intermediate_size=config.n_inner,
            hidden_dropout_prob=config.dropout,
            attention_probs_dropout_prob=config.attn_pdrop,
            layer_norm_eps=config.layer_norm_epsilon,
            initializer_range=config.initializer_range,
            max_position_embeddings=config.n_positions,
            vocab_size=config.vocab_size,
            pad_token_id=0,
        )
        encoder_config.mwan_attention_hidden_mult = config.mwan_attention_hidden_mult
        encoder_config.mwan_attention_bilinear_rank = config.mwan_attention_bilinear_rank

        self.encoder = BertModel(encoder_config, add_pooling_layer=False)

        decoder_config = BertConfig(
            hidden_size=h,
            num_hidden_layers=config.n_layer,
            num_attention_heads=config.n_head,
            intermediate_size=config.n_inner,
            hidden_dropout_prob=config.dropout,
            attention_probs_dropout_prob=config.attn_pdrop,
            layer_norm_eps=config.layer_norm_epsilon,
            initializer_range=config.initializer_range,
            max_position_embeddings=config.max_decode_len,
            vocab_size=config.vocab_size,
            pad_token_id=0,
            is_decoder=True,
            add_cross_attention=True,
        )
        decoder_config.mwan_attention_hidden_mult = config.mwan_attention_hidden_mult
        decoder_config.mwan_attention_bilinear_rank = config.mwan_attention_bilinear_rank

        self.decoder = BertModel(decoder_config, add_pooling_layer=False)

        self.lm_head = nn.Linear(h, config.vocab_size, bias=False)

        self._apply_mwan_attention_replacements()


        self.post_init()

    def _replace_self_attention_stack(self, bert_model: BertModel) -> None:
        for layer_idx, layer in enumerate(bert_model.encoder.layer):
            layer.attention.self = MwANBertSelfAttention(
                layer.attention.self.config,
                layer_idx=layer_idx,
            )

    def _replace_cross_attention_stack(self, bert_model: BertModel) -> None:
        for layer_idx, layer in enumerate(bert_model.encoder.layer):
            if hasattr(layer, "crossattention"):
                layer.crossattention.self = MwANBertCrossAttention(
                    layer.crossattention.self.config,
                    layer_idx=layer_idx,
                )

    def _apply_mwan_attention_replacements(self) -> None:
        self._replace_self_attention_stack(self.encoder)
        self._replace_self_attention_stack(self.decoder)
        self._replace_cross_attention_stack(self.decoder)

    def _init_weights(self, module: nn.Module) -> None:


        std = self.config.initializer_range


        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()

        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=std)

        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)

    def _run_decoder(
        self,
        decoder_embeds: torch.Tensor,
        decoder_attention_mask: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        encoder_attention_mask: torch.Tensor,
        output_attentions: Optional[bool],
        output_hidden_states: Optional[bool],
    ) -> Tuple[
        torch.Tensor,
        Optional[Tuple[torch.FloatTensor, ...]],
        Optional[Tuple[torch.FloatTensor, ...]],
    ]:


        decoder_outputs = self.decoder(
            inputs_embeds=decoder_embeds,
            attention_mask=decoder_attention_mask,
            encoder_hidden_states=encoder_hidden_states,
            encoder_attention_mask=encoder_attention_mask,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=True,
        )
        return (

            decoder_outputs.last_hidden_state,

            decoder_outputs.hidden_states,

            decoder_outputs.attentions,
        )

    def _encode_query_candidates(
        self,
        query_emb: torch.Tensor,
        cand_emb: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:


        query_hidden = self.query_proj(query_emb)

        cand_hidden = self.cand_proj(cand_emb)


        query_hidden = self.input_layernorm(query_hidden)
        cand_hidden = self.input_layernorm(cand_hidden)


        query_hidden = self.input_dropout(query_hidden)
        cand_hidden = self.input_dropout(cand_hidden)


        return query_hidden, cand_hidden

    def _build_context_embeddings(
        self,
        query_hidden: torch.Tensor,
        cand_hidden: torch.Tensor,
        candidate_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:


        bsz, K, h = cand_hidden.shape

        device = cand_hidden.device


        query_type = self.type_embeddings(
            torch.zeros(1, dtype=torch.long, device=device)
        ).view(1, 1, h)

        cand_id_type = self.type_embeddings(
            torch.ones(1, dtype=torch.long, device=device)
        ).view(1, 1, h)

        cand_embed_type = self.type_embeddings(
            torch.full((1,), 2, dtype=torch.long, device=device)
        ).view(1, 1, h)


        query_tok = query_hidden.unsqueeze(1) + query_type

        cand_pos_ids = torch.arange(K, device=device, dtype=torch.long)

        cand_id_tok = self.candidate_token_embeddings(cand_pos_ids).unsqueeze(0).expand(bsz, -1, -1)

        cand_id_tok = cand_id_tok + cand_id_type

        cand_tok = cand_hidden + cand_embed_type


        if self.config.use_candidate_pos:
            cand_pos_emb = self.candidate_position_embeddings(cand_pos_ids).unsqueeze(0)
            cand_id_tok = cand_id_tok + cand_pos_emb
            cand_tok = cand_tok + cand_pos_emb


        candidate_pairs = torch.stack([cand_id_tok, cand_tok], dim=2).reshape(bsz, 2 * K, h)

        context_embeds = torch.cat([query_tok, candidate_pairs], dim=1)


        if candidate_mask is None:
            encoder_attention_mask = torch.ones(bsz, 1 + (2 * K), dtype=torch.long, device=device)
        else:

            query_mask = torch.ones(bsz, 1, dtype=torch.bool, device=device)

            pair_mask = candidate_mask.unsqueeze(-1).expand(-1, -1, 2).reshape(bsz, 2 * K)

            encoder_attention_mask = torch.cat([query_mask, pair_mask], dim=1).long()


        encoded_context = self.encoder(
            inputs_embeds=context_embeds,
            attention_mask=encoder_attention_mask,
            return_dict=True,
        ).last_hidden_state
        return encoded_context

    def _shift_right(self, labels: torch.Tensor) -> torch.Tensor:


        bsz, L = labels.shape

        decoder_input_ids = torch.full(
            size=(bsz, L),
            fill_value=self.config.bos_token_id,
            dtype=torch.long,
            device=labels.device,
        )


        if L > 1:
            decoder_input_ids[:, 1:] = labels[:, :-1]


        invalid_input = (
            (decoder_input_ids == self.config.ignore_index)
            | (decoder_input_ids == self.config.eos_token_id)
        )

        return decoder_input_ids.masked_fill(invalid_input, self.config.bos_token_id)

    def _loss_mask(self, labels: torch.Tensor) -> torch.Tensor:


        valid = labels != self.config.ignore_index

        eos_seen = torch.zeros(labels.shape[0], dtype=torch.bool, device=labels.device)


        for t in range(labels.shape[1]):

            valid[:, t] = valid[:, t] & ~eos_seen


            eos_seen = eos_seen | (labels[:, t] == self.config.eos_token_id)

        return valid

    def _candidate_token_ids(self, K: int, device: torch.device) -> torch.Tensor:


        start = self.config.candidate_token_offset

        return torch.arange(start, start + K, dtype=torch.long, device=device)

    def _token_ids_to_candidate_indices(
        self,
        token_ids: torch.Tensor,
        K: int,
    ) -> torch.Tensor:


        return token_ids - self.config.candidate_token_offset

    def _build_decoder_embeddings(
        self,
        decoder_input_ids: torch.Tensor,
    ) -> torch.Tensor:


        bsz, L = decoder_input_ids.shape

        device = decoder_input_ids.device

        h = self.config.hidden_size


        if L > self.config.max_decode_len:
            raise ValueError(
                f"decoder length {L} > max_decode_len {self.config.max_decode_len}"
            )


        if (decoder_input_ids < 0).any() or (decoder_input_ids >= self.config.vocab_size).any():
            bad_values = decoder_input_ids[
                (decoder_input_ids < 0) | (decoder_input_ids >= self.config.vocab_size)
            ].detach().cpu().unique().tolist()
            raise ValueError(
                f"decoder_input_ids must be in [0, {self.config.vocab_size}); "
                f"got invalid values={bad_values[:10]}"
            )


        decoder_embeds = self.decoder_token_embeddings(decoder_input_ids)


        dec_type = self.type_embeddings(
            torch.full((1,), 3, dtype=torch.long, device=device)
        ).view(1, 1, h)

        decoder_embeds = decoder_embeds + dec_type


        if self.config.use_decode_pos:
            step_ids = torch.arange(L, device=device, dtype=torch.long)
            step_emb = self.decode_position_embeddings(step_ids).unsqueeze(0)
            decoder_embeds = decoder_embeds + step_emb

        return decoder_embeds

    def _build_history_mask(self, decoder_input_ids: torch.Tensor, K: int) -> torch.Tensor:


        bsz, L = decoder_input_ids.shape

        device = decoder_input_ids.device


        history_mask = torch.zeros(bsz, L, K, dtype=torch.bool, device=device)

        running = torch.zeros(bsz, K, dtype=torch.bool, device=device)


        for t in range(L):


            ids = self._token_ids_to_candidate_indices(decoder_input_ids[:, t], K)

            valid = (ids >= 0) & (ids < K)


            if valid.any():

                one_hot = F.one_hot(ids.clamp(min=0, max=K - 1), num_classes=K).bool()

                one_hot = one_hot & valid.unsqueeze(-1)

                running = running | one_hot


            history_mask[:, t, :] = running

        return history_mask

    def _validate_inputs(
        self,
        query_emb: torch.Tensor,
        cand_emb: torch.Tensor,
    ) -> Tuple[int, int, int]:


        if query_emb.dim() != 2:
            raise ValueError(f"query_emb should be [B, input_dim], got {query_emb.shape}")

        if cand_emb.dim() != 3:
            raise ValueError(f"cand_emb should be [B, K, input_dim], got {cand_emb.shape}")


        bsz, K, input_dim = cand_emb.shape


        if query_emb.shape[0] != bsz:
            raise ValueError(
                f"query_emb batch size={query_emb.shape[0]} does not match "
                f"cand_emb batch size={bsz}"
            )


        if K > self.config.K:
            raise ValueError(
                f"Runtime K={K} exceeds config.K={self.config.K}. Increase config.K."
            )

        if input_dim != self.config.input_dim:
            raise ValueError(
                f"cand_emb last dim={input_dim}, but config.input_dim={self.config.input_dim}"
            )

        if query_emb.shape[-1] != self.config.input_dim:
            raise ValueError(
                f"query_emb last dim={query_emb.shape[-1]}, "
                f"but config.input_dim={self.config.input_dim}"
            )


        return bsz, K, input_dim

    def _validate_labels(
        self,
        labels: torch.Tensor,
        candidate_mask_bool: torch.Tensor,
        K: int,
    ) -> torch.Tensor:


        labels = labels.to(device=candidate_mask_bool.device, dtype=torch.long)

        ignore_index = self.config.ignore_index

        valid_labels = labels != ignore_index

        candidate_start = self.config.candidate_token_offset
        candidate_end = candidate_start + K

        eos_token_id = self.config.eos_token_id


        if self.config.allow_legacy_zero_based_labels:
            labels = labels.clone()
            legacy_candidate = valid_labels & (labels >= 0) & (labels < K)
            legacy_eos = valid_labels & (labels == K)
            labels[legacy_candidate] = labels[legacy_candidate] + candidate_start
            labels[legacy_eos] = eos_token_id
            valid_labels = labels != ignore_index


        invalid_low = valid_labels & (labels < 0)

        candidate_labels = valid_labels & (labels >= candidate_start) & (labels < candidate_end)

        eos_labels = valid_labels & (labels == eos_token_id)

        invalid_labels = valid_labels & ~(candidate_labels | eos_labels) | invalid_low
        if invalid_labels.any():
            bad_values = labels[invalid_labels].detach().cpu().unique().tolist()
            raise ValueError(
                f"labels must be candidate token ids in "
                f"[{candidate_start}, {candidate_end}) or eos_token_id={eos_token_id} "
                f"or ignore_index={ignore_index}; "
                f"got invalid values={bad_values[:10]}"
            )


        candidate_indices = self._token_ids_to_candidate_indices(labels, K)

        invalid_selected = candidate_labels & ~torch.gather(
            candidate_mask_bool,
            dim=1,
            index=candidate_indices.clamp(min=0, max=K - 1),
        )
        if invalid_selected.any():
            bad_count = int(invalid_selected.sum().item())
            raise ValueError(
                f"labels contain {bad_count} indices masked out by candidate_mask."
            )


        return labels

    def forward(
        self,
        query_emb: Optional[torch.Tensor] = None,
        cand_emb: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        decoder_input_ids: Optional[torch.Tensor] = None,
        candidate_mask: Optional[torch.Tensor] = None,
        query_embedding: Optional[torch.Tensor] = None,
        candidates: Optional[torch.Tensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        **kwargs: Any,
    ) -> Union[CLSICLDecoderOutput, Tuple[torch.Tensor, ...]]:


        return_dict = return_dict if return_dict is not None else self.config.use_return_dict


        if query_emb is None:
            query_emb = query_embedding
        if cand_emb is None:
            cand_emb = candidates

        if query_emb is None or cand_emb is None:
            raise ValueError("query_emb and cand_emb must be provided.")


        bsz, K, _ = self._validate_inputs(query_emb, cand_emb)


        if candidate_mask is None:
            candidate_mask_bool = torch.ones(bsz, K, dtype=torch.bool, device=query_emb.device)
        else:

            candidate_mask_bool = candidate_mask.to(device=query_emb.device).bool()

            if candidate_mask_bool.shape != (bsz, K):
                raise ValueError(
                    f"candidate_mask should be [B, K] = [{bsz}, {K}], "
                    f"got {candidate_mask_bool.shape}"
                )


        if labels is not None:
            labels = self._validate_labels(labels, candidate_mask_bool, K)


        if decoder_input_ids is None:
            if labels is not None:
                decoder_input_ids = self._shift_right(labels.to(device=query_emb.device))
            else:
                decoder_input_ids = torch.full(
                    size=(bsz, 1),
                    fill_value=self.config.bos_token_id,
                    dtype=torch.long,
                    device=query_emb.device,
                )


        L = decoder_input_ids.shape[1]

        if L > self.config.max_decode_len:
            raise ValueError(
                f"decoder length={L} exceeds max_decode_len={self.config.max_decode_len}"
            )


        encoder_seq_len = 1 + (2 * K)

        total_seq_len = encoder_seq_len + L

        if total_seq_len > self.config.n_positions:
            raise ValueError(
                f"total sequence length {total_seq_len} exceeds config.n_positions "
                f"{self.config.n_positions}"
            )


        query_hidden, cand_hidden = self._encode_query_candidates(query_emb, cand_emb)

        context_embeds = self._build_context_embeddings(query_hidden, cand_hidden, candidate_mask_bool)

        decoder_embeds = self._build_decoder_embeddings(decoder_input_ids)


        query_attn = torch.ones(bsz, 1, dtype=torch.bool, device=query_emb.device)

        decoder_attn = torch.ones(bsz, L, dtype=torch.bool, device=query_emb.device)

        pair_mask = candidate_mask_bool.unsqueeze(-1).expand(-1, -1, 2).reshape(bsz, 2 * K)

        encoder_attention_mask = torch.cat([query_attn, pair_mask], dim=1).long()

        decoder_hidden, hidden_states, attentions = self._run_decoder(
            decoder_embeds=decoder_embeds,
            decoder_attention_mask=decoder_attn.long(),
            encoder_hidden_states=context_embeds,
            encoder_attention_mask=encoder_attention_mask,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )

        logits = self.lm_head(decoder_hidden)

        candidate_token_ids = self._candidate_token_ids(K, logits.device)


        vocab_mask_bool = torch.zeros(
            bsz,
            self.config.vocab_size,
            dtype=torch.bool,
            device=query_emb.device,
        )

        vocab_mask_bool[:, candidate_token_ids] = candidate_mask_bool

        vocab_mask_bool[:, self.config.eos_token_id] = True

        logits = logits.masked_fill(~vocab_mask_bool[:, None, :], -1e4)

        if self.config.prevent_duplicate:

            history_mask = self._build_history_mask(decoder_input_ids, K)

            vocab_history_mask = torch.zeros(
                bsz,
                L,
                self.config.vocab_size,
                dtype=torch.bool,
                device=query_emb.device,
            )

            vocab_history_mask[:, :, candidate_token_ids] = history_mask
            logits = logits.masked_fill(vocab_history_mask, -1e4)


        predictions = logits.argmax(dim=-1)


        loss = None
        token_accuracy = None
        sequence_accuracy = None
        valid_token_count = None

        if labels is not None:

            if labels.shape[1] != L:
                raise ValueError(
                    f"labels length={labels.shape[1]} does not match decoder length={L}"
                )


            valid_labels = self._loss_mask(labels)

            loss_labels = labels.masked_fill(~valid_labels, self.config.ignore_index)


            loss = F.cross_entropy(
                logits.reshape(-1, self.config.vocab_size),
                loss_labels.reshape(-1),
                ignore_index=self.config.ignore_index,
                label_smoothing=self.config.label_smoothing,
            )


            correct_tokens = (predictions == labels) & valid_labels

            valid_token_count = valid_labels.sum()

            token_accuracy = correct_tokens.sum().float() / valid_token_count.clamp(min=1).float()

            sequence_accuracy = (correct_tokens | ~valid_labels).all(dim=1).float().mean()


        if not return_dict:
            output = (logits, predictions)
            if loss is not None:
                output = (loss,) + output
            return output


        return CLSICLDecoderOutput(
            loss=loss,
            logits=logits,
            predictions=predictions,
            token_accuracy=token_accuracy,
            sequence_accuracy=sequence_accuracy,
            valid_token_count=valid_token_count,
            hidden_states=hidden_states,
            attentions=attentions,
        )

    @torch.no_grad()
    def generate(
        self,
        query_emb: Optional[torch.Tensor] = None,
        cand_emb: Optional[torch.Tensor] = None,
        query_embedding: Optional[torch.Tensor] = None,
        candidates: Optional[torch.Tensor] = None,
        candidate_mask: Optional[torch.Tensor] = None,
        max_new_tokens: Optional[int] = None,
        min_new_tokens: int = 0,
        do_sample: bool = False,
        top_k: Optional[int] = None,
        temperature: Optional[float] = None,
        num_beams: int = 1,
        length_penalty: float = 1.0,
        early_stopping: bool = True,
        return_dict_in_generate: bool = False,
        output_scores: bool = False,
        **kwargs: Any,
    ) -> Union[torch.LongTensor, Dict[str, Any]]:


        if query_emb is None:
            query_emb = query_embedding
        if cand_emb is None:
            cand_emb = candidates

        if query_emb is None or cand_emb is None:
            raise ValueError("query_emb and cand_emb must be provided.")


        bsz, K, _ = cand_emb.shape


        if temperature is None:
            temperature = self.config.temperature

        temperature = max(float(temperature), 1e-6)


        if max_new_tokens is None:
            max_new_tokens = self.config.max_decode_len

        max_new_tokens = min(max_new_tokens, self.config.max_decode_len)
        if min_new_tokens < 0:
            raise ValueError(f"min_new_tokens must be >= 0, got {min_new_tokens}.")
        if min_new_tokens > max_new_tokens:
            raise ValueError(
                "min_new_tokens cannot exceed max_new_tokens: "
                f"{min_new_tokens} > {max_new_tokens}."
            )


        if num_beams < 1:
            raise ValueError(f"num_beams must be >= 1, got {num_beams}.")

        if length_penalty <= 0:
            raise ValueError(f"length_penalty must be > 0, got {length_penalty}.")

        if do_sample and num_beams > 1:
            raise ValueError("do_sample=True with num_beams > 1 is not supported.")


        if num_beams > 1:
            if min_new_tokens:
                raise ValueError("min_new_tokens is currently supported only for num_beams=1.")
            return self._beam_search_generate(
                query_emb=query_emb,
                cand_emb=cand_emb,
                candidate_mask=candidate_mask,
                max_new_tokens=max_new_tokens,
                num_beams=num_beams,
                length_penalty=length_penalty,
                early_stopping=early_stopping,
                return_dict_in_generate=return_dict_in_generate,
                output_scores=output_scores,
            )


        device = query_emb.device

        decoder_input_ids = torch.full(
            size=(bsz, 1),
            fill_value=self.config.bos_token_id,
            dtype=torch.long,
            device=device,
        )


        generated: List[torch.Tensor] = []

        scores: List[torch.Tensor] = []

        finished = torch.zeros(bsz, dtype=torch.bool, device=device)


        for step in range(max_new_tokens):

            outputs = self.forward(
                query_emb=query_emb,
                cand_emb=cand_emb,
                decoder_input_ids=decoder_input_ids,
                candidate_mask=candidate_mask,
                labels=None,
                return_dict=True,
            )

            next_token_logits = outputs.logits[:, -1, :]
            if step < min_new_tokens:
                next_token_logits = next_token_logits.clone()
                next_token_logits[:, self.config.eos_token_id] = -torch.inf


            if output_scores:
                scores.append(next_token_logits)

            if do_sample:


                sample_logits = next_token_logits / temperature


                if top_k is not None and top_k > 0:
                    k_keep = min(top_k, sample_logits.shape[-1])
                    topk_vals, topk_idx = torch.topk(sample_logits, k=k_keep, dim=-1)
                    filtered_logits = torch.full_like(sample_logits, -1e4)
                    filtered_logits.scatter_(dim=-1, index=topk_idx, src=topk_vals)
                    sample_logits = filtered_logits


                probs = F.softmax(sample_logits, dim=-1)

                next_token = torch.multinomial(probs, num_samples=1).squeeze(1)
            else:


                next_token = torch.argmax(next_token_logits, dim=-1)


            next_token = torch.where(
                finished,
                torch.full_like(next_token, self.config.eos_token_id),
                next_token,
            )

            generated.append(next_token)

            decoder_input_ids = torch.cat([decoder_input_ids, next_token.unsqueeze(1)], dim=1)

            finished = finished | (next_token == self.config.eos_token_id)

            if finished.all():
                break


        if generated:
            sequences = torch.stack(generated, dim=1)
        else:

            sequences = torch.empty(bsz, 0, dtype=torch.long, device=device)


        if return_dict_in_generate:
            return {
                "sequences": sequences,
                "scores": tuple(scores) if output_scores else None,
            }


        return sequences

    @torch.no_grad()
    def _beam_search_generate(
        self,
        query_emb: torch.Tensor,
        cand_emb: torch.Tensor,
        candidate_mask: Optional[torch.Tensor],
        max_new_tokens: int,
        num_beams: int,
        length_penalty: float,
        early_stopping: bool,
        return_dict_in_generate: bool,
        output_scores: bool,
    ) -> Union[torch.LongTensor, Dict[str, Any]]:


        bsz = query_emb.shape[0]

        device = query_emb.device

        eos_token_id = self.config.eos_token_id


        expanded_query_emb = (
            query_emb.unsqueeze(1)
            .expand(-1, num_beams, -1)
            .reshape(bsz * num_beams, query_emb.shape[-1])
        )


        expanded_cand_emb = (
            cand_emb.unsqueeze(1)
            .expand(-1, num_beams, -1, -1)
            .reshape(bsz * num_beams, cand_emb.shape[1], cand_emb.shape[2])
        )

        expanded_candidate_mask = None
        if candidate_mask is not None:
            expanded_candidate_mask = (
                candidate_mask.to(device=device).bool()
                .unsqueeze(1)
                .expand(-1, num_beams, -1)
                .reshape(bsz * num_beams, candidate_mask.shape[-1])
            )


        decoder_input_ids = torch.full(
            size=(bsz * num_beams, 1),
            fill_value=self.config.bos_token_id,
            dtype=torch.long,
            device=device,
        )

        generated = torch.empty(bsz * num_beams, 0, dtype=torch.long, device=device)


        beam_scores = torch.full((bsz, num_beams), -1e9, dtype=query_emb.dtype, device=device)
        beam_scores[:, 0] = 0.0

        finished = torch.zeros(bsz, num_beams, dtype=torch.bool, device=device)

        scores: List[torch.Tensor] = []


        for step in range(max_new_tokens):

            outputs = self.forward(
                query_emb=expanded_query_emb,
                cand_emb=expanded_cand_emb,
                decoder_input_ids=decoder_input_ids,
                candidate_mask=expanded_candidate_mask,
                labels=None,
                return_dict=True,
            )

            next_token_logits = outputs.logits[:, -1, :]

            vocab_size = next_token_logits.shape[-1]


            if output_scores:
                scores.append(next_token_logits.view(bsz, num_beams, vocab_size)[:, 0, :])


            next_token_log_probs = F.log_softmax(next_token_logits, dim=-1)

            next_token_log_probs = next_token_log_probs.view(bsz, num_beams, vocab_size)

            next_token_log_probs = torch.where(
                finished.unsqueeze(-1),
                torch.full_like(next_token_log_probs, -1e9),
                next_token_log_probs,
            )


            next_token_log_probs[:, :, eos_token_id] = torch.where(
                finished,
                torch.zeros_like(next_token_log_probs[:, :, eos_token_id]),
                next_token_log_probs[:, :, eos_token_id],
            )


            candidate_scores = next_token_log_probs + beam_scores.unsqueeze(-1)

            flat_scores = candidate_scores.view(bsz, num_beams * vocab_size)

            top_scores, top_indices = torch.topk(flat_scores, k=num_beams, dim=-1)

            next_beam_indices = top_indices // vocab_size
            next_tokens = top_indices % vocab_size


            gather_indices = (torch.arange(bsz, device=device).unsqueeze(1) * num_beams + next_beam_indices).reshape(-1)

            generated = generated[gather_indices]

            decoder_input_ids = decoder_input_ids[gather_indices]

            finished = finished.gather(dim=1, index=next_beam_indices)


            next_tokens_flat = next_tokens.reshape(-1)

            generated = torch.cat([generated, next_tokens_flat.unsqueeze(1)], dim=1)

            decoder_input_ids = torch.cat([decoder_input_ids, next_tokens_flat.unsqueeze(1)], dim=1)

            beam_scores = top_scores

            finished = finished | (next_tokens == eos_token_id)


            if early_stopping and finished.all():
                break


            if step + 1 == max_new_tokens:
                break


        if generated.shape[1] == 0:
            sequences = torch.empty(bsz, 0, dtype=torch.long, device=device)
            sequence_scores = torch.zeros(bsz, dtype=query_emb.dtype, device=device)
        else:


            lengths = (generated != eos_token_id).long().sum(dim=1) + (generated == eos_token_id).any(dim=1).long()
            lengths = lengths.clamp(min=1).view(bsz, num_beams)

            normalized_scores = beam_scores / (lengths.float() ** length_penalty)

            best_beam = normalized_scores.argmax(dim=-1)

            best_indices = torch.arange(bsz, device=device) * num_beams + best_beam

            sequences = generated[best_indices]

            sequence_scores = beam_scores[torch.arange(bsz, device=device), best_beam]


        if return_dict_in_generate:
            return {
                "sequences": sequences,
                "scores": tuple(scores) if output_scores else None,
                "sequence_scores": sequence_scores,
            }


        return sequences

    @torch.no_grad()
    def predict(
        self,
        query_emb: torch.Tensor,
        cand_emb: torch.Tensor,
        candidate_mask: Optional[torch.Tensor] = None,
        max_new_tokens: Optional[int] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:


        result = self.generate(
            query_emb=query_emb,
            cand_emb=cand_emb,
            candidate_mask=candidate_mask,
            max_new_tokens=max_new_tokens,
            return_dict_in_generate=True,
            output_scores=True,
            do_sample=False,
        )


        sequences = result["sequences"]

        step_scores = result["scores"]

        if step_scores is None:
            return sequences, None


        scores_tensor = torch.stack(step_scores, dim=1)

        selected_scores = torch.gather(
            scores_tensor,
            dim=-1,
            index=sequences.unsqueeze(-1),
        ).squeeze(-1)


        return sequences, selected_scores


def build_model_v1(config: CLSICLDecoderConfig) -> CLSICLDecoder:


    return CLSICLDecoder(config)
