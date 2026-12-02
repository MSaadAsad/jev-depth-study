"""Differentiable Qwen3.5 region loops, with native masks and no inference caches.

No weights are loaded here. Construct from an explicitly supplied causal LM.
"""
from __future__ import annotations

from contextvars import ContextVar
from dataclasses import asdict, dataclass
import math

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from jevprobe.hooks import find_text_decoder

_BANK = ContextVar('loop_adapter_bank', default=0)
REGIONS = {'L1': (12, 12), 'L4': (9, 12), 'X4': (11, 14), 'H2': (5, 8), 'H4': (13, 16)}
_LIN, _FULL = 'linear_attention', 'full_attention'
# One-based inclusive blocks. L4 is exactly one hybrid unit; X4 has the same block counts but straddles two.
REGION_LAYER_TYPES = {'L1': [_FULL], 'L4': [_LIN, _LIN, _LIN, _FULL], 'X4': [_LIN, _FULL, _LIN, _LIN],
                     'H2': [_LIN, _LIN, _LIN, _FULL], 'H4': [_LIN, _LIN, _LIN, _FULL]}


@dataclass(frozen=True)
class LoopConfig:
    region: str = 'L1'
    applications: int = 2
    rank: int = 16
    alpha: float = 32.0
    gated: bool = True
    independent: bool = False
    activation_checkpointing: bool = True

    def __post_init__(self):
        if self.region not in REGIONS:
            raise ValueError('region must be L1, L4, X4, H2 or H4')
        if self.applications < 1 or self.rank < 0 or self.alpha <= 0 or not math.isfinite(self.alpha):
            raise ValueError('invalid application count, rank or alpha')
        if self.independent and self.applications < 2:
            raise ValueError('independent adapters need at least two applications')
        if self.gated and self.rank == 0:
            raise ValueError('untrained repetition uses rank=0 and gated=False')


class LoRALinear(nn.Module):
    """Frozen projection plus one shared or several independent low-rank updates."""
    def __init__(self, base: nn.Linear, rank: int, alpha: float, banks: int = 1):
        super().__init__()
        self.base, self.scale = base, alpha / rank
        self.lora_A = nn.ParameterList()
        self.lora_B = nn.ParameterList()
        for bank in range(banks):
            a = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device, dtype=torch.float32))
            b = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device, dtype=torch.float32))
            if bank == 0:
                nn.init.kaiming_uniform_(a, a=math.sqrt(5))
            else:
                with torch.no_grad():
                    a.copy_(self.lora_A[0])
            self.lora_A.append(a)
            self.lora_B.append(b)

    def forward(self, inputs):
        bank = _BANK.get()
        base = self.base(inputs)
        update = (inputs.to(self.lora_A[bank].dtype) @ self.lora_A[bank].T) @ self.lora_B[bank].T
        return base + update.to(base.dtype) * self.scale


class LoopedDecision(nn.Module):
    """Reuse a whole hybrid region; project only the allowed answer letters.

    The text-only path mirrors the inspected Transformers 5.18.0 model forward.
    Unsupported architectures fail rather than silently changing their masks.
    """
    def __init__(self, model, option_ids, config: LoopConfig):
        super().__init__()
        self.model, self.loop_config = model, config
        self.option_ids = tuple(int(i) for i in option_ids)
        if len(self.option_ids) < 2 or len(set(self.option_ids)) != len(self.option_ids):
            raise ValueError('need distinct allowed option token IDs')
        decoder = find_text_decoder(model)
        if decoder.config.model_type != 'qwen3_5_text':
            raise ValueError('loop implementation requires a Qwen3.5 text decoder')
        self.start, self.end = REGIONS[config.region]
        if len(decoder.layers) < self.end:
            raise ValueError('decoder is too shallow for the selected region')
        expected = REGION_LAYER_TYPES[config.region]
        if list(decoder.config.layer_types[self.start - 1:self.end]) != expected:
            raise ValueError('selected region does not match the pinned hybrid architecture')
        if any(isinstance(m, LoRALinear) for m in model.modules()):
            raise ValueError('model already contains loop adapters; load a fresh base')
        for p in model.parameters():
            p.requires_grad_(False)
        if max(self.option_ids) >= model.get_output_embeddings().weight.shape[0] or min(self.option_ids) < 0:
            raise ValueError('option token is outside the vocabulary')
        self.adapter_names = []
        if config.rank:
            for index in range(self.start - 1, self.end):
                block = decoder.layers[index]
                modules = [(block.mlp, 'mlp', ('gate_proj', 'up_proj', 'down_proj'))]
                if block.block_type == 'full_attention':
                    modules.append((block.self_attn, 'self_attn', ('q_proj', 'k_proj', 'v_proj', 'o_proj')))
                for parent, prefix, names in modules:
                    for name in names:
                        base = getattr(parent, name)
                        if not isinstance(base, nn.Linear):
                            raise TypeError(f'{prefix}.{name} must be a linear projection')
                        setattr(parent, name, LoRALinear(base, config.rank, config.alpha,
                                                       config.applications if config.independent else 1))
                        self.adapter_names.append(f'layers.{index}.{prefix}.{name}')
        # fp32 gate remains a trainable vector even with bf16 frozen weights.
        device = decoder.embed_tokens.weight.device
        self.gate = nn.Parameter(torch.zeros(decoder.config.hidden_size, device=device)) if config.gated else None
        self.eval()

    @property
    def decoder(self):
        return find_text_decoder(self.model)

    def trainable_summary(self):
        rows = {name: p.numel() for name, p in self.named_parameters() if p.requires_grad}
        if any('lora_' not in name and name != 'gate' for name in rows):
            raise RuntimeError('unexpected trainable base parameter')
        return {'parameters': rows, 'total': sum(rows.values()), 'adapters': self.adapter_names,
                'config': asdict(self.loop_config)}

    def adapter_state(self):
        return {n: p.detach().cpu().clone() for n, p in self.named_parameters() if p.requires_grad}

    def load_adapter_state(self, state):
        params = {n: p for n, p in self.named_parameters() if p.requires_grad}
        if set(params) != set(state):
            raise ValueError('checkpoint adapter/gate names differ from the loop definition')
        with torch.no_grad():
            for name, p in params.items():
                value = state[name]
                if value.shape != p.shape or not torch.isfinite(value).all():
                    raise ValueError(f'invalid adapter tensor: {name}')
                p.copy_(value.to(p))

    def _block(self, block, hidden, kwargs, bank):
        def run(h):
            token = _BANK.set(bank)
            try:
                return block(h, **kwargs)
            finally:
                _BANK.reset(token)
        needs_grad = hidden.requires_grad or any(p.requires_grad for p in block.parameters())
        if self.training and torch.is_grad_enabled() and self.loop_config.activation_checkpointing and needs_grad:
            return checkpoint(run, hidden, use_reentrant=False)
        return run(hidden)

    def hidden_states(self, input_ids, attention_mask=None, *, applications=None, position_ids=None):
        from transformers.models.qwen3_5.modeling_qwen3_5 import (
            create_causal_mask, create_recurrent_attention_mask,
        )
        k = self.loop_config.applications if applications is None else applications
        if not isinstance(k, int) or k < 1 or (self.loop_config.independent and k != self.loop_config.applications):
            raise ValueError('invalid evaluation application count')
        if input_ids.ndim != 2 or input_ids.shape[1] == 0:
            raise ValueError('input IDs must have shape [batch, nonempty sequence]')
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        if attention_mask.shape != input_ids.shape or not torch.all((attention_mask == 0) | (attention_mask == 1)):
            raise ValueError('invalid padding mask')
        if not torch.all(attention_mask[:, 0] == 1) or torch.any(attention_mask[:, 1:] > attention_mask[:, :-1]):
            raise ValueError('use nonempty, right-padded sequences')
        decoder = self.decoder
        hidden = decoder.embed_tokens(input_ids)
        batch, length = input_ids.shape
        if position_ids is None:
            position_ids = torch.arange(length, device=input_ids.device).expand(batch, -1)
        if position_ids.shape != input_ids.shape:
            raise ValueError('position IDs must match input IDs')
        mask_args = dict(config=decoder.config, inputs_embeds=hidden, attention_mask=attention_mask,
                         past_key_values=None, position_ids=position_ids)
        masks = {'full_attention': create_causal_mask(**mask_args),
                 'linear_attention': create_recurrent_attention_mask(**mask_args)}
        rotary = decoder.rotary_emb(hidden, position_ids[None].expand(3, -1, -1))

        def region_or_segment(h, indices, bank=0):
            for index in indices:
                block = decoder.layers[index]
                kwargs = dict(position_embeddings=rotary, attention_mask=masks[block.block_type],
                              position_ids=position_ids, past_key_values=None, use_cache=False)
                h = self._block(block, h, kwargs, bank)
            return h

        hidden = region_or_segment(hidden, range(self.start - 1))
        hidden = region_or_segment(hidden, range(self.start - 1, self.end))
        for iteration in range(1, k):
            updated = region_or_segment(hidden, range(self.start - 1, self.end),
                                        iteration if self.loop_config.independent else 0)
            hidden = updated if self.gate is None else hidden + self.gate.to(hidden.dtype) * (updated - hidden)
        hidden = region_or_segment(hidden, range(self.end, len(decoder.layers)))
        return decoder.norm(hidden)

    def forward(self, input_ids, attention_mask=None, *, applications=None):
        hidden = self.hidden_states(input_ids, attention_mask, applications=applications)
        if attention_mask is None:
            last = torch.full((input_ids.shape[0],), input_ids.shape[1] - 1,
                              device=input_ids.device, dtype=torch.long)
        else:
            last = attention_mask.sum(-1).long() - 1
        h = hidden[torch.arange(input_ids.shape[0], device=input_ids.device), last].float()
        head = self.model.get_output_embeddings()
        with torch.autocast(device_type=h.device.type, enabled=False):
            logits = h @ head.weight[list(self.option_ids)].float().T
            if head.bias is not None:
                logits = logits + head.bias[list(self.option_ids)].float()
        return logits
