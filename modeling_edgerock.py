# Portions adapted from Transformers Qwen3.5; modified for EdgeRock inference.
# Copyright 2025 The Qwen Team and The HuggingFace Inc. team. All rights reserved.
# Licensed under Apache-2.0: https://www.apache.org/licenses/LICENSE-2.0
from __future__ import annotations
from dataclasses import dataclass, fields
import importlib
import math
from types import SimpleNamespace
import weakref
import torch
from torch import nn
from torch.nn import functional as F
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5RMSNorm, rotate_half
try:
    from .configuration_edgerock import EdgeRockConfig
except ImportError:
    from configuration_edgerock import EdgeRockConfig


def _cuda_module(name):
    return importlib.import_module("model." + name)

def _gqa_tile(query, key, value, references, null_bias=None):
    batch, blocks, chunk, heads, dim = query.shape
    groups, capacity = references.shape[-2:]
    if null_bias is not None:
        heads_per_group = heads // groups
        valid = references >= 0
        n_valid = valid.sum(dim=-1, keepdim=True)
        q_f = query.reshape(batch, blocks, chunk, groups, heads_per_group, dim).permute(0, 1, 3, 4, 2, 5).float()
        k_f = key.unsqueeze(3).float()
        v_f = value.unsqueeze(3).float()
        logits = torch.matmul(q_f, k_f.transpose(-1, -2)) / math.sqrt(dim)
        logits = logits.masked_fill(~valid[:, :, :, None, None, :], -math.inf)
        bias_h = null_bias.float().view(1, 1, groups, heads_per_group, 1, 1)
        n_g = n_valid.float()[:, :, :, None, :, None]
        null_logit = torch.where(
            n_g > 0,
            torch.log(n_g.clamp_min(1.0)) + bias_h,
            torch.zeros_like(bias_h),
        ).expand(batch, blocks, groups, heads_per_group, chunk, 1)
        weights = torch.cat((logits, null_logit), dim=-1).softmax(dim=-1)[..., :-1]
        out = torch.matmul(weights, v_f).to(query.dtype)
        return out.permute(0, 1, 4, 2, 3, 5).reshape(batch, blocks, chunk, heads, dim)
    key = F.pad(key, (0, 0, 0, 1)).reshape(batch * blocks * groups, 1, capacity + 1, dim)
    value = F.pad(value, (0, 0, 0, 1)).reshape_as(key)
    mask = F.pad(references >= 0, (0, 1), value=True)
    query = query.permute(0, 1, 3, 2, 4).reshape(batch * blocks * groups, 1, heads // groups * chunk, dim)
    mask = mask.reshape(batch * blocks * groups, 1, 1, capacity + 1)
    output = F.scaled_dot_product_attention(query, key, value, attn_mask=mask, is_causal=False)
    output = output.reshape(batch, blocks, heads, chunk, dim).permute(0, 1, 3, 2, 4)
    return output

def indexed_gqa_torch(query, key, value, references, null_bias=None):
    b = torch.arange(key.shape[0], device=query.device)[:, None, None, None]
    g = torch.arange(key.shape[2], device=query.device)[None, None, :, None]
    output = torch.empty_like(query)
    blocks_per_tile = max(1, (8 * 1024 * 1024) // (query.shape[0] * key.shape[2] * (references.shape[-1] + 1) * key.shape[-1]))
    for start in range(0, query.shape[1], blocks_per_tile):
        refs = references[:, start:start + blocks_per_tile]
        output[:, start:start + blocks_per_tile] = _gqa_tile(
            query[:, start:start + blocks_per_tile],
            key[b, refs.clamp_min(0), g],
            value[b, refs.clamp_min(0), g],
            refs,
            null_bias=null_bias,
        )
    return output

INDEPENDENT_MEMORY_REVISION = 'qwen35-text-original-gdn-swa-independent-gqa-memory-v1'

def _memory_rope(values, cos, sin):
    width = cos.shape[-1]
    rotated = values[..., :width]
    return torch.cat((rotated * cos + rotate_half(rotated) * sin, values[..., width:]), -1)

def select_topk(scores, positions, references, capacity):
    positions = positions.long().masked_fill(references < 0, -1)
    order = positions.masked_fill(references < 0, torch.iinfo(torch.long).max).argsort(dim=-1, stable=True)
    scores, positions, references = [x.gather(-1, order) for x in (scores, positions, references)]
    order = scores.argsort(dim=-1, descending=True, stable=True)[..., :capacity]
    result = [x.gather(-1, order) for x in (scores, positions, references)]
    missing = capacity - order.shape[-1]
    if missing:
        result = [F.pad(x, (0, missing), value=value) for x, value in zip(result, (-math.inf, -1, -1))]
    return tuple(result)

def select_quota_topk(scores, positions, references, capacity, quota_recent_slots: int = 0):
    if int(quota_recent_slots) <= 0:
        return select_topk(scores, positions, references, capacity)
    k_r = min(int(quota_recent_slots), int(capacity))
    positions = positions.long().masked_fill(references < 0, -1)
    scores = scores.float().masked_fill(references < 0, -math.inf)
    order = positions.masked_fill(references < 0, torch.iinfo(torch.long).max).argsort(dim=-1, stable=True)
    scores, positions, references = [x.gather(-1, order) for x in (scores, positions, references)]
    if positions.shape[-1] > 1:
        dup = (references[..., :-1] >= 0) & (positions[..., :-1] == positions[..., 1:])
        if dup.any():
            keep_mask = F.pad(~dup, (0, 1), value=True)
            references = references.masked_fill(~keep_mask, -1)
            positions = positions.masked_fill(~keep_mask, -1)
            scores = scores.masked_fill(~keep_mask, -math.inf)
    valid = references >= 0
    pos_key = torch.where(valid, positions, torch.full_like(positions, -1))
    rec_order = pos_key.argsort(dim=-1, descending=True, stable=True)
    rec_rank = torch.zeros_like(rec_order)
    rec_rank.scatter_(-1, rec_order, torch.arange(positions.shape[-1], device=positions.device).expand_as(rec_order))
    in_recent = valid & (rec_rank < k_r)
    priority = torch.where(
        in_recent,
        torch.full_like(scores, 1e30) + positions.float(),
        torch.where(valid, scores, torch.full_like(scores, -math.inf)),
    )
    sel_order = priority.argsort(dim=-1, descending=True, stable=True)[..., :capacity]
    result = [x.gather(-1, sel_order) for x in (scores, positions, references)]
    missing = capacity - sel_order.shape[-1]
    if missing:
        result = [F.pad(x, (0, missing), value=value) for x, value in zip(result, (-math.inf, -1, -1))]
    return tuple(result)

def merge_topk(left, right, capacity, quota_recent_slots: int = 0):
    return select_quota_topk(*(torch.cat((a, b), -1) for a, b in zip(left, right)), capacity, quota_recent_slots)

def exclusive_prefix_topk(scores, positions, references, capacity, quota_recent_slots: int = 0):
    count = scores.shape[1]
    size = 1 << (count - 1).bit_length()
    leaf = select_quota_topk(scores.detach(), positions, references, capacity, quota_recent_slots)
    levels = [tuple((F.pad(x, (0, 0, 0, 0, 0, size - count), value=v) for x, v in zip(leaf, (-math.inf, -1, -1))))]
    while levels[-1][0].shape[1] > 1:
        previous = levels[-1]
        levels.append(merge_topk(tuple((x[:, 0::2] for x in previous)), tuple((x[:, 1::2] for x in previous)), capacity, quota_recent_slots))
    prefix = tuple((torch.full_like(x, v) for x, v in zip(levels[-1], (-math.inf, -1, -1))))
    for children in reversed(levels[:-1]):
        right = merge_topk(prefix, tuple((x[:, 0::2] for x in children)), capacity, quota_recent_slots)
        prefix = tuple((torch.stack((a, b), 2).flatten(1, 2) for a, b in zip(prefix, right)))
    final = merge_topk(tuple((x[:, count - 1:count] for x in prefix)), tuple((x[:, count - 1:count] for x in leaf)), capacity, quota_recent_slots)
    return tuple((torch.cat((x[:, :count], y), 1) for x, y in zip(prefix, final)))

def make_capacity_schedule(config, mode: str = 'uniform') -> dict[int, dict[str, int]]:
    swa_layers = [int(i) for i in getattr(config, 'fixed_memory_swa_layers', ())]
    settings = config.get_memory_settings() if hasattr(config, 'get_memory_settings') else config.independent_memory
    base_w = int(getattr(config, 'fixed_memory_swa_window', 1024))
    base_k = int(settings['capacity'])
    base_c = int(settings['max_commit_chunk'])
    delta = min(base_w, base_k) // 2
    half = len(swa_layers) // 2
    schedule: dict[int, dict[str, int]] = {}
    for idx_pos, layer_idx in enumerate(swa_layers):
        if mode == 'uniform':
            w, k = base_w, base_k
        elif mode == 'early_window_late_anchor':
            if idx_pos < half:
                w, k = base_w + delta, base_k - delta
            else:
                w, k = base_w - delta, base_k + delta
        elif mode == 'late_window_early_anchor':
            if idx_pos < half:
                w, k = base_w - delta, base_k + delta
            else:
                w, k = base_w + delta, base_k - delta
        else:
            raise ValueError(f'Unknown capacity schedule mode: {mode}')
        schedule[layer_idx] = {'window': int(w), 'capacity': int(k), 'max_commit_chunk': int(base_c)}
    return schedule

@dataclass
class IndependentMemoryState:
    keys: torch.Tensor
    values: torch.Tensor
    scores: torch.Tensor
    positions: torch.Tensor
    pending_keys: torch.Tensor
    pending_values: torch.Tensor
    pending_scores: torch.Tensor
    count: torch.Tensor
    total: torch.Tensor

    @classmethod
    def empty(cls, batch, groups, capacity, chunk, dim, device, dtype):
        shape = (batch, groups, capacity, dim)
        pending = (batch, groups, chunk, dim)
        return cls(torch.zeros(shape, device=device, dtype=dtype), torch.zeros(shape, device=device, dtype=dtype), torch.full(shape[:-1], -math.inf, device=device, dtype=torch.float32), torch.full(shape[:-1], -1, device=device, dtype=torch.int32), torch.zeros(pending, device=device, dtype=dtype), torch.zeros(pending, device=device, dtype=dtype), torch.full(pending[:-1], -math.inf, device=device, dtype=torch.float32), torch.zeros(batch, device=device, dtype=torch.long), torch.zeros(batch, device=device, dtype=torch.long))

    def select(self, indices):
        idx = indices.to(self.keys.device)
        out = type(self)(*(getattr(self, f.name).index_select(0, idx) for f in fields(self)))
        for aux in ('_feedback_ema', '_pending_u', '_feedback_base_scores'):
            val = getattr(self, aux, None)
            if isinstance(val, torch.Tensor):
                setattr(out, aux, val.index_select(0, indices.to(val.device)))
        return out

    def repeat(self, repeats):
        out = type(self)(*(getattr(self, f.name).repeat_interleave(repeats, 0) for f in fields(self)))
        for aux in ('_feedback_ema', '_pending_u', '_feedback_base_scores'):
            val = getattr(self, aux, None)
            if isinstance(val, torch.Tensor):
                setattr(out, aux, val.repeat_interleave(repeats, 0))
        return out

    def scatter_(self, source, target_indices, source_indices=None):
        if source_indices is None:
            source_indices = torch.arange(target_indices.numel(), device=target_indices.device)
        for f in fields(self):
            target, value = (getattr(self, f.name), getattr(source, f.name))
            target.index_copy_(0, target_indices.to(target.device), value.index_select(0, source_indices.to(value.device)).to(target.device))
        for aux in ('_feedback_ema', '_pending_u', '_feedback_base_scores'):
            tgt_val = getattr(self, aux, None)
            src_val = getattr(source, aux, None)
            if src_val is None and tgt_val is not None:
                if aux == '_feedback_base_scores':
                    src_val = source.scores
                else:
                    tgt_val.index_fill_(0, target_indices.to(tgt_val.device), 0)
            if isinstance(src_val, torch.Tensor):
                if not isinstance(tgt_val, torch.Tensor) or tgt_val.shape[1:] != src_val.shape[1:]:
                    tgt_shape = (self.keys.shape[0], *src_val.shape[1:])
                    tgt_val = self.scores.clone() if aux == '_feedback_base_scores' else torch.zeros(tgt_shape, dtype=src_val.dtype, device=self.keys.device)
                    setattr(self, aux, tgt_val)
                tgt_val.index_copy_(0, target_indices.to(tgt_val.device), src_val.index_select(0, source_indices.to(src_val.device)).to(tgt_val.device))

    def reset_(self, rows=None):
        for f in fields(self):
            value = getattr(self, f.name)
            fill = -math.inf if 'scores' in f.name else -1 if f.name == 'positions' else 0
            if rows is None:
                value.fill_(fill)
            else:
                value.index_fill_(0, rows.to(value.device), fill)
        for aux in ('_feedback_ema', '_pending_u', '_feedback_base_scores'):
            val = getattr(self, aux, None)
            if isinstance(val, torch.Tensor):
                if rows is None:
                    val.fill_(-math.inf if aux == '_feedback_base_scores' else 0)
                else:
                    val.index_fill_(0, rows.to(val.device), -math.inf if aux == '_feedback_base_scores' else 0)

    def to_(self, device):
        for f in fields(self):
            setattr(self, f.name, getattr(self, f.name).to(device, non_blocking=True))
        for aux in ('_feedback_ema', '_pending_u', '_feedback_base_scores'):
            val = getattr(self, aux, None)
            if isinstance(val, torch.Tensor):
                setattr(self, aux, val.to(device, non_blocking=True))

class IndependentGQAMemory(nn.Module):

    def __init__(self, config, layer_idx: int | None = None):
        super().__init__()
        self.layer_idx = layer_idx
        self.backend = getattr(config, 'backend', 'torch')
        settings = config.get_memory_settings() if hasattr(config, 'get_memory_settings') else config.independent_memory
        default_layer = int(config.fixed_memory_swa_layers[0]) if getattr(config, 'fixed_memory_swa_layers', None) else 0
        spec = config.get_layer_memory_spec(default_layer if layer_idx is None else layer_idx) if hasattr(config, 'get_layer_memory_spec') else None
        self.hidden_size, self.heads = (config.hidden_size, config.num_attention_heads)
        self.groups, self.dim = (config.num_key_value_heads, config.head_dim)
        self.capacity = int(spec.capacity) if spec is not None else int(settings['capacity'])
        self.max_chunk = int(spec.max_commit_chunk) if spec is not None else int(settings['max_commit_chunk'])
        self.window = int(spec.window) if spec is not None else int(config.fixed_memory_swa_window)
        self.writer_mode = str(settings.get('writer_mode', 'swiglu'))
        self.admission_policy = str(settings.get('admission_policy', 'learned'))
        self.random_admission_seed = int(settings.get('random_admission_seed', 20260923))
        self.detach_scorer_input = bool(settings.get('detach_scorer_input', True))
        self.null_logit_mode = str(settings.get('null_logit_mode', 'zero'))
        self.quota_recent_slots = int(settings.get('quota_recent_slots', 0) or 0)
        self.age_decay_lambda = float(settings.get('age_decay_lambda', 0.0) or 0.0)
        self.feedback_enabled = bool(settings.get('feedback_enabled', False))
        self.feedback_rho = float(settings.get('feedback_rho', 0.9))
        self.feedback_alpha = float(settings.get('feedback_alpha', settings.get('feedback_lambda', 0.5)))
        self.feedback_beta = float(settings.get('feedback_beta', settings.get('age_penalty_mu', 0.1)))
        self.admission_timing = str(settings.get('admission_timing', 'write_time'))
        self.two_hop_enabled = bool(spec.two_hop) if spec is not None else bool(settings.get('two_hop_enabled', False))
        self.two_hop_rank = int(settings.get('two_hop_rank', 256) or 256)
        init_eta = float(settings.get('two_hop_eta', settings.get('two_hop_init_eta', 0.1)))
        init_gamma = float(settings.get('two_hop_gamma', settings.get('two_hop_init_gamma', 0.0)))
        self._swa_attn_ref = None
        self._last_raw_scores = None
        self._last_valid_mask = None
        self._last_hidden_u = None
        self._last_q_unrot = None
        self._last_decode_read_positions = None
        self._capture_admission_scores = False
        self._diagnostics_recorder = None
        self._intervention_spec = None
        hidden, dim, rank, intermediate = (self.hidden_size, self.dim, settings['admission_rank'], settings['writer_intermediate_size'])
        self.input_norm = Qwen3_5RMSNorm(hidden, eps=config.rms_norm_eps)
        self.q_norm = Qwen3_5RMSNorm(dim, eps=config.rms_norm_eps)
        if self.writer_mode != 'shared_swa_kv':
            self.k_norm = Qwen3_5RMSNorm(dim, eps=config.rms_norm_eps)
        proj_specs = [('q_proj', hidden, self.heads * dim)]
        if self.writer_mode != 'shared_swa_kv':
            proj_specs.extend([('k_proj', hidden, self.groups * dim), ('v_proj', hidden, self.groups * dim)])
        proj_specs.append(('o_proj', self.heads * dim, hidden))
        if self.writer_mode == 'swiglu':
            proj_specs.extend([('write_gate_proj', hidden, intermediate), ('write_up_proj', hidden, intermediate), ('write_down_proj', intermediate, hidden)])
        proj_specs.extend([('admission_down', hidden, rank), ('admission_up', rank, self.groups)])
        for name, n_in, n_out in proj_specs:
            setattr(self, name, nn.Linear(n_in, n_out, bias=False))
        self.read_scale = nn.Parameter(torch.zeros(self.heads))
        self.read_gate_weight = nn.Parameter(torch.zeros(self.heads, dim))
        self.read_gate_bias = nn.Parameter(torch.zeros(self.heads))
        if self.null_logit_mode == 'capacity_aware':
            self.null_bias = nn.Parameter(torch.zeros(self.heads))
        if self.two_hop_enabled:
            self.two_hop_down = nn.Linear(self.heads * dim, self.two_hop_rank, bias=False)
            self.two_hop_up = nn.Linear(self.two_hop_rank, self.heads * dim, bias=False)
            self.q2_norm = Qwen3_5RMSNorm(dim, eps=config.rms_norm_eps)
            self.two_hop_eta = nn.Parameter(torch.full((self.heads,), init_eta))
            self.two_hop_gamma = nn.Parameter(torch.full((self.heads,), init_gamma))
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=config.initializer_range)
        if hasattr(self, 'write_down_proj'):
            nn.init.zeros_(self.write_down_proj.weight)
        nn.init.zeros_(self.admission_up.weight)
        if self.two_hop_enabled:
            nn.init.zeros_(self.two_hop_up.weight)

    def _write_kv(self, u, position_embeddings):
        if u.shape[0] == 0:
            empty_k = u.new_empty((0, self.groups, self.dim))
            empty_v = u.new_empty((0, self.groups, self.dim))
            return (empty_k, empty_v)
        if self.writer_mode == 'shared_swa_kv':
            swa = self._swa_attn_ref() if self._swa_attn_ref is not None else None
            if swa is None:
                raise RuntimeError('shared_swa_kv writer_mode requires a live parent SWA attention reference (_swa_attn_ref)')
            key = swa.k_norm(swa.k_proj(u).unflatten(-1, (self.groups, self.dim)))
            value = swa.v_proj(u).unflatten(-1, (self.groups, self.dim)).contiguous()
            cos, sin = (x[:, None] for x in position_embeddings)
            return (_memory_rope(key, cos, sin), value)
        packed = hasattr(self, '_inference_writer_gate_up')
        if self.writer_mode == 'identity':
            z = u
        else:
            def write(x):
                if packed:
                    triton_qwen35_silu_mul = _cuda_module('inference_kernels').triton_qwen35_silu_mul
                    activation = F.linear(x, self._inference_writer_gate_up)
                    if x.is_cuda and x.dtype == torch.bfloat16:
                        activation = triton_qwen35_silu_mul(activation, self.write_up_proj.out_features)
                    else:
                        gate, up = activation.chunk(2, -1)
                        activation = F.silu(gate) * up
                    return x + self.write_down_proj(activation)
                return x + self.write_down_proj(F.silu(self.write_gate_proj(x)) * self.write_up_proj(x))
            z = torch.cat([write(part) for part in u.split(4096)], 0)
        key, value = F.linear(z, self._inference_kv).chunk(2, -1) if hasattr(self, '_inference_kv') else (self.k_proj(z), self.v_proj(z))
        key = self.k_norm(key.unflatten(-1, (self.groups, self.dim)))
        value = value.unflatten(-1, (self.groups, self.dim)).contiguous()
        cos, sin = (x[:, None] for x in position_embeddings)
        return (_memory_rope(key, cos, sin), value)

    def _score_from_u(self, scorer_in):
        features = F.silu(self.admission_down(scorer_in))
        with torch.autocast(device_type=scorer_in.device.type, enabled=False):
            return F.linear(features.float(), self.admission_up.weight.float())

    def _query_scores(self, u, position_embeddings, valid=None, chunk=None):
        q_unrot = self.q_norm(self.q_proj(u).unflatten(-1, (self.heads, self.dim)))
        self._last_q_unrot = q_unrot if self.two_hop_enabled else None
        gate = self.read_scale.tanh() * 2 * torch.sigmoid((q_unrot * self.read_gate_weight).sum(-1) / math.sqrt(self.dim) + self.read_gate_bias)
        cos, sin = (x[:, :, None] for x in position_embeddings)
        query = _memory_rope(q_unrot, cos, sin)
        scorer_in = u.detach() if self.detach_scorer_input else u
        if self.admission_timing == 'block_end' and self.training and torch.is_grad_enabled():
            # Use logical token order, exactly as the commit path does. Incomplete
            # blocks remain pending and do not receive a completed block summary.
            chunk = self.max_chunk if chunk is None else chunk
            mask = torch.ones_like(u[..., 0], dtype=torch.bool) if valid is None else valid
            logical = (mask.long().cumsum(dim=1) - 1).clamp_min(0)
            block_ids = logical // chunk
            num_blocks = (u.shape[1] + chunk - 1) // chunk
            sums = u.new_zeros(u.shape[0], num_blocks, u.shape[-1])
            indices = block_ids[..., None].expand_as(u)
            sums.scatter_add_(1, indices, scorer_in.masked_fill(~mask[..., None], 0))
            complete = mask & ((block_ids + 1) * chunk <= mask.sum(dim=1, keepdim=True))
            scorer_in = scorer_in + (sums / chunk).gather(1, indices) * complete[..., None]
        raw_scores = self._score_from_u(scorer_in)
        if self.training or self._capture_admission_scores:
            self._last_raw_scores = raw_scores
            self._last_hidden_u = u
        if self.admission_policy == 'learned':
            scores = raw_scores
        elif self.admission_policy == 'recency':
            pos = torch.arange(u.shape[1], device=u.device, dtype=torch.float32)[None, :, None]
            scores = pos.expand(u.shape[0], u.shape[1], self.groups).contiguous()
        elif self.admission_policy == 'random':
            s_mod = float(self.random_admission_seed % 9973)
            phase = u.detach().float().mean(dim=-1, keepdim=True) * (12345.6789 + s_mod) + (self.random_admission_seed % 1009) * 0.713
            grp = torch.arange(self.groups, device=u.device, dtype=torch.float32)[None, None, :]
            scores = torch.sin(phase + grp * 78.233).expand(u.shape[0], u.shape[1], self.groups).contiguous()
        elif self.admission_policy == 'heuristic_norm':
            scores = u.detach().float().norm(dim=-1, keepdim=True).expand(u.shape[0], u.shape[1], self.groups).contiguous()
        else:
            raise ValueError(f'Unknown admission_policy: {self.admission_policy}')
        return (query, scores, gate)

    def _compute_hop2_query(self, r1, position_embeddings):
        q_unrot = self._last_q_unrot
        delta_q = self.two_hop_up(self.two_hop_down(r1.flatten(-2))).unflatten(-1, (self.heads, self.dim))
        eta = self.two_hop_eta.view(*([1] * (q_unrot.ndim - 2)), self.heads, 1).to(dtype=q_unrot.dtype)
        q2_unrot = self.q2_norm(q_unrot + eta * delta_q)
        cos, sin = (x[:, :, None] for x in position_embeddings)
        query2 = _memory_rope(q2_unrot, cos, sin)
        gamma = self.two_hop_gamma.view(*([1] * (r1.ndim - 2)), self.heads, 1).to(dtype=r1.dtype)
        return (query2, gamma)

    def _sequence(self, u, query, scores, position_embeddings, valid, chunk, state=None, gate=None):
        batch, length, heads, dim = query.shape
        if self.feedback_enabled or (self.admission_timing == 'block_end' and not (self.training and torch.is_grad_enabled())):
            work_state = state if state is not None else IndependentMemoryState.empty(batch, self.groups, self.capacity, self.max_chunk, self.dim, query.device, query.dtype)
            full_q_unrot = self._last_q_unrot
            step_outs = []
            for t in range(length):
                u_t = u[:, t : t + 1]
                q_t = query[:, t : t + 1]
                s_t = scores[:, t : t + 1]
                val_t = torch.ones((batch, 1), device=query.device, dtype=torch.bool) if valid is None else valid[:, t : t + 1]
                pos_t = tuple((x[:, t : t + 1] for x in position_embeddings))
                angles_t = tuple((x.expand(batch, -1, -1).reshape(-1, x.shape[-1]) for x in pos_t))
                k_t, v_t = self._write_kv(u_t.reshape(-1, self.hidden_size), angles_t)
                k_t, v_t = (x.reshape(batch, 1, self.groups, self.dim) for x in (k_t, v_t))
                if full_q_unrot is not None:
                    self._last_q_unrot = full_q_unrot[:, t : t + 1]
                step_outs.append(
                    self._decode(
                        q_t,
                        k_t,
                        v_t,
                        s_t,
                        val_t,
                        chunk,
                        work_state,
                        position_embeddings=pos_t,
                        gate=None if gate is None else gate[:, t : t + 1],
                        u_step=u_t,
                    )
                )
            self._last_q_unrot = full_q_unrot
            return torch.cat(step_outs, dim=1)
        b = torch.arange(batch, device=query.device)[:, None]
        if valid is None:
            order = None
            q, s = (query, scores)
            counts = torch.full((batch,), length, device=query.device, dtype=torch.long)
        else:
            order = valid.long().argsort(dim=1, descending=True, stable=True)
            q, s = (query[b, order], scores[b, order])
            counts = valid.sum(1)
        old_count = torch.zeros_like(counts) if state is None else state.count
        old_total = torch.zeros_like(counts) if state is None else state.total
        prefix_length = 0 if state is None else chunk
        extent = math.ceil((length + prefix_length) / chunk) * chunk
        at = torch.arange(extent, device=query.device)[None].expand(batch, -1)
        valid_extent = at < old_count[:, None] + counts[:, None]
        if state is None:
            q = F.pad(q, (0, 0, 0, 0, 0, extent - length))
            s = F.pad(s, (0, 0, 0, extent - length), value=-math.inf)
            shift = 0
        else:
            select = torch.where(at < old_count[:, None], at, chunk + at - old_count[:, None])
            select = select.clamp_max(chunk + length - 1)
            q = torch.cat((q.new_zeros(batch, chunk, heads, dim), q), 1)[b, select]
            s = torch.cat((state.pending_scores.transpose(1, 2)[:, :chunk], s), 1)[b, select]
            shift = self.capacity
        raw_s = s.clone()
        positions = (old_total - old_count)[:, None] + at
        if self.admission_policy == 'recency':
            s = positions.to(dtype=torch.float32)[..., None].expand(batch, extent, self.groups)
        elif self.age_decay_lambda > 0.0:
            s = s + float(self.age_decay_lambda) * positions.to(dtype=torch.float32)[..., None]
        spec = self._intervention_spec
        if spec is not None and spec.force_retain_positions:
            force_mask = torch.zeros_like(positions, dtype=torch.bool)
            for fpos in spec.force_retain_positions:
                force_mask |= (positions == int(fpos))
            s = torch.where(force_mask[..., None], torch.full_like(s, 1e6), s)
            raw_s = torch.where(force_mask[..., None], torch.full_like(raw_s, 1e6), raw_s)
        s = s.masked_fill(~valid_extent[..., None], -math.inf)
        raw_s = raw_s.masked_fill(~valid_extent[..., None], -math.inf)
        refs = (at + shift).masked_fill(~valid_extent, -1)
        blocks = extent // chunk
        metadata = [x[:, :, None].expand(-1, -1, self.groups) if x.ndim == 2 else x for x in (s, positions, refs)]
        metadata = [x.reshape(batch, blocks, chunk, self.groups).transpose(2, 3) for x in metadata]
        prefix = exclusive_prefix_topk(*metadata, self.capacity, self.quota_recent_slots)
        if state is not None:
            initial = (state.scores, state.positions, torch.arange(self.capacity, device=q.device)[None, None].expand(batch, self.groups, -1).masked_fill(state.positions < 0, -1))
            prefix = merge_topk(prefix, tuple((x[:, None].expand(-1, blocks + 1, -1, -1) for x in initial)), self.capacity, self.quota_recent_slots)
        boundary = torch.arange(1, blocks + 1, device=q.device)[None, :, None, None] * chunk
        entrant = prefix[2][:, 1:] - shift
        used_boundary = boundary < (old_count + counts)[:, None, None, None]
        if state is not None:
            used_boundary = boundary <= (old_count + counts)[:, None, None, None]
        take = (entrant >= boundary - chunk) & (entrant < boundary) & used_boundary
        needed = torch.zeros((batch, extent + 1), device=q.device, dtype=torch.bool)
        needed.scatter_(1, entrant.masked_fill(~take, extent).flatten(1), True)
        if state is not None:
            full = (old_count + counts) // chunk
            needed[:, :extent] |= valid_extent & (at >= full[:, None] * chunk)
        needed = needed[:, :extent] & valid_extent & (at >= old_count[:, None])
        selected_batch, selected_position = needed.nonzero(as_tuple=True)
        original = selected_position - old_count[selected_batch]
        if order is not None:
            original = order[selected_batch, original]
        angles = tuple((x.expand(batch, -1, -1)[selected_batch, original] for x in position_embeddings))
        k, v = self._write_kv(u[selected_batch, original], angles)
        if spec is not None and len(selected_batch) > 0:
            global_sel_pos = positions[selected_batch, selected_position]
            if spec.mask_source_positions:
                mask_sel = torch.zeros(len(selected_batch), dtype=torch.bool, device=k.device)
                for mpos in spec.mask_source_positions:
                    mask_sel |= (global_sel_pos == int(mpos))
                if mask_sel.any():
                    k = k.clone()
                    v = v.clone()
                    k[mask_sel] = 0
                    v[mask_sel] = 0
            if spec.inject_records:
                k = k.clone()
                v = v.clone()
                for ipos, (inj_k, inj_v) in spec.inject_records.items():
                    hit = global_sel_pos == int(ipos)
                    if hit.any():
                        k[hit] = inj_k.to(device=k.device, dtype=k.dtype)
                        v[hit] = inj_v.to(device=v.device, dtype=v.dtype)
        references = torch.full((batch, shift + extent), -1, device=q.device, dtype=torch.long)
        source_k, source_v = (k[None], v[None])
        offset = 0
        if state is not None:
            offset = batch * (self.capacity + chunk)
            old_k = torch.cat((state.keys, state.pending_keys[:, :, :chunk]), 2).transpose(1, 2)
            old_v = torch.cat((state.values, state.pending_values[:, :, :chunk]), 2).transpose(1, 2)
            source_k = torch.cat((old_k.reshape(1, -1, self.groups, dim), source_k), 1)
            source_v = torch.cat((old_v.reshape(1, -1, self.groups, dim), source_v), 1)
            base = b * (self.capacity + chunk)
            references[:, :shift] = base + torch.arange(shift, device=q.device)
            references[:, shift:] = torch.where(at < old_count[:, None], base + self.capacity + at, -1)
        references[selected_batch, shift + selected_position] = offset + torch.arange(len(k), device=q.device)
        source_k, source_v = (F.pad(x, (0, 0, 0, 0, 0, 1)) for x in (source_k, source_v))
        read_refs = references[b[:, :, None, None], prefix[2][:, :-1].clamp_min(0)]
        read_refs = read_refs.masked_fill(prefix[2][:, :-1] < 0, -1)
        excluded = None if spec is None else spec.exclude_read_records.get(self.layer_idx)
        if excluded is not None:
            position, group = excluded
            read_refs[:, :, group].masked_fill_(prefix[1][:, :-1, group] == position, -1)
        null_bias = getattr(self, 'null_bias', None) if self.null_logit_mode == 'capacity_aware' else None
        use_cuda_kernel = (self.backend == 'cuda' and q.is_cuda and not (self.training and torch.is_grad_enabled()))
        if use_cuda_kernel:
            read = _cuda_module('independent_memory').indexed_gqa(q.reshape(batch, blocks, chunk, heads, dim), source_k, source_v, read_refs, null_bias=null_bias).flatten(1, 2)
        else:
            read = indexed_gqa_torch(q.reshape(batch, blocks, chunk, heads, dim), source_k, source_v, read_refs, null_bias=null_bias).flatten(1, 2)
        if state is None:
            output = read[:, :length]
        else:
            output = read[b, (old_count[:, None] + torch.arange(length, device=q.device)[None]).clamp_max(extent - 1)]
        if order is not None:
            output = output[b, order.argsort(1)] * valid[..., None, None]
        if self.two_hop_enabled:
            query2, gamma2 = self._compute_hop2_query(output, position_embeddings)
            q2 = query2 if order is None else query2[b, order]
            if state is None:
                q2 = F.pad(q2, (0, 0, 0, 0, 0, extent - length))
            else:
                q2 = torch.cat((q2.new_zeros(batch, chunk, heads, dim), q2), 1)[b, select]
            if use_cuda_kernel:
                read2 = _cuda_module('independent_memory').indexed_gqa(q2.reshape(batch, blocks, chunk, heads, dim), source_k, source_v, read_refs, null_bias=null_bias).flatten(1, 2)
            else:
                read2 = indexed_gqa_torch(q2.reshape(batch, blocks, chunk, heads, dim), source_k, source_v, read_refs, null_bias=null_bias).flatten(1, 2)
            out2 = read2[:, :length] if state is None else read2[b, (old_count[:, None] + torch.arange(length, device=q.device)[None]).clamp_max(extent - 1)]
            if order is not None:
                out2 = out2[b, order.argsort(1)] * valid[..., None, None]
            output = output + gamma2 * out2
        rec = self._diagnostics_recorder
        if rec is not None:
            layer_id = 0 if self.layer_idx is None else int(self.layer_idx)
            rec.record_pending_positions(layer_id, positions, valid_extent)
            num_commits = int(((old_count + counts) // chunk).max().item()) if state is not None else max(0, blocks - 1)
            for blk_i in range(1, num_commits + 1):
                cand_pos = positions[:, (blk_i - 1) * chunk : blk_i * chunk]
                rec.record_commit_boundary(
                    layer_id,
                    block_index=blk_i,
                    current_step=int(((old_total - old_count) + blk_i * chunk).max().item()),
                    committed_scores=prefix[0][:, blk_i],
                    committed_positions=prefix[1][:, blk_i],
                    candidate_positions=cand_pos,
                    chunk_size=chunk,
                )
            with torch.no_grad():
                last_pos = (old_count + counts - 1).clamp_min(0).clamp_max(extent - 1)
                last_blk = last_pos // chunk
                last_off = last_pos % chunk
                b_idx = torch.arange(batch, device=q.device)
                g_idx = torch.arange(self.groups, device=q.device)[None, :, None]
                q_step = q.reshape(batch, blocks, chunk, heads, dim)[b_idx, last_blk, last_off]
                refs_step = read_refs[b_idx, last_blk]
                pos_step = prefix[1][b_idx, last_blk].masked_fill(refs_step < 0, -1)
                k_step = source_k.detach()[b_idx[:, None, None], refs_step.clamp_min(0), g_idx]
                heads_per_group = heads // self.groups

                def _step_weights(q_in):
                    q_f = q_in.reshape(batch, self.groups, heads_per_group, dim).float()
                    logits_step = (q_f @ k_step.float().transpose(-1, -2)) / math.sqrt(dim)
                    logits_step = logits_step.masked_fill(~(pos_step[:, :, None] >= 0), -math.inf)
                    if null_bias is not None:
                        n_val = (pos_step >= 0).sum(dim=-1, keepdim=True).float()[:, :, None]
                        b_h = null_bias.float().view(1, self.groups, heads_per_group, 1)
                        nl = torch.where(n_val > 0, torch.log(n_val.clamp_min(1.0)) + b_h, torch.zeros_like(b_h)).expand(batch, self.groups, heads_per_group, 1)
                        return torch.cat((logits_step, nl), dim=-1).softmax(-1)
                    return F.pad(logits_step, (0, 1), value=0.0).softmax(-1)

                fw = _step_weights(q_step)
                if self.two_hop_enabled:
                    q2_step = q2.reshape(batch, blocks, chunk, heads, dim)[b_idx, last_blk, last_off]
                    fw2 = _step_weights(q2_step)
                    g_abs = gamma2.detach().float().abs().reshape(1, self.groups, heads_per_group, 1)
                    fw = (fw + g_abs * fw2) / (1.0 + g_abs)
                self._last_decode_slot_weights = fw[..., :-1].detach()
                self._last_decode_null_weight = fw[..., -1].detach()
                self._last_decode_read_positions = pos_step.detach().clone()
        if state is not None:
            with torch.no_grad():
                score, position, reference = [x[torch.arange(batch, device=q.device), full] for x in prefix]
                g = torch.arange(self.groups, device=q.device)[None, :, None]
                batch_index = torch.arange(batch, device=q.device)[:, None, None]
                compact = references[batch_index, reference.clamp_min(0)]
                state.keys.copy_(source_k.detach()[0, compact.clamp_min(0), g].masked_fill((reference < 0)[..., None], 0))
                state.values.copy_(source_v.detach()[0, compact.clamp_min(0), g].masked_fill((reference < 0)[..., None], 0))
                state.scores.copy_(score.detach())
                state.positions.copy_(position.detach())
                if self.feedback_enabled and not hasattr(state, '_feedback_ema'):
                    state._feedback_ema = torch.zeros_like(state.scores)
                pending = full[:, None] * chunk + torch.arange(self.max_chunk, device=q.device)[None]
                remaining = (old_count + counts) % chunk
                mask = torch.arange(self.max_chunk, device=q.device)[None] < remaining[:, None]
                pending = pending.clamp_max(extent - 1)
                compact = references[b, pending + shift].clamp_min(0)
                state.pending_keys.copy_(source_k.detach()[0, compact].masked_fill(~mask[..., None, None], 0).transpose(1, 2))
                state.pending_values.copy_(source_v.detach()[0, compact].masked_fill(~mask[..., None, None], 0).transpose(1, 2))
                state.pending_scores.copy_(raw_s.detach()[b, pending].masked_fill(~mask[..., None], -math.inf).transpose(1, 2))
                if self.admission_timing == 'block_end':
                    # A cache returned by a gradient-enabled initial prefill can
                    # subsequently be continued in inference mode.
                    phys = (pending - old_count[:, None]).clamp(0, length - 1)
                    if order is not None:
                        phys = order[b, phys]
                    state._pending_u = u.detach()[b, phys].masked_fill(~mask[..., None], 0)
                state.count.copy_(remaining)
                state.total.add_(counts)
        return output

    def _decode(self, query, key, value, scores, valid, chunk, state, state_indices=None, position_embeddings=None, gate=None, u_step=None):
        null_bias = getattr(self, 'null_bias', None) if self.null_logit_mode == 'capacity_aware' else None
        use_cuda_kernel = (
            self.backend == 'cuda'
            and query.is_cuda
            and not (self.training and torch.is_grad_enabled())
            and self._diagnostics_recorder is None
            and self._intervention_spec is None
            and self.quota_recent_slots == 0
            and not self.feedback_enabled
            and self.admission_timing != 'block_end'
            and self.admission_policy == 'learned'
            and self.age_decay_lambda == 0.0
        )
        if use_cuda_kernel:
            kernels = _cuda_module('independent_memory')
            read = kernels.committed_gqa(query, state, state_indices, null_bias=null_bias)
            if self.two_hop_enabled and position_embeddings is not None:
                query2, gamma2 = self._compute_hop2_query(read, position_embeddings)
                read2 = kernels.committed_gqa(query2, state, state_indices, null_bias=null_bias)
                read = read + gamma2 * read2
            kernels.commit_decode(key, value, scores, valid[:, 0].contiguous(), chunk, state, state_indices)
            return read * valid[..., None, None]

        pool_state = None
        idx_tensor = None
        if state_indices is not None:
            pool_state = state
            idx_tensor = state_indices.to(device=state.keys.device, dtype=torch.long)
            valid = valid & (idx_tensor[:, None] >= 0)
            state = pool_state.select(idx_tensor.clamp_min(0))

        spec = self._intervention_spec
        if spec is not None:
            cur_pos = state.total
            if spec.force_retain_positions:
                fmask = torch.zeros_like(cur_pos, dtype=torch.bool)
                for fpos in spec.force_retain_positions:
                    fmask |= (cur_pos == int(fpos))
                if fmask.any():
                    scores = torch.where(fmask[:, None, None], torch.full_like(scores, 1e6), scores)
            if spec.mask_source_positions:
                mmask = torch.zeros_like(cur_pos, dtype=torch.bool)
                for mpos in spec.mask_source_positions:
                    mmask |= (cur_pos == int(mpos))
                if mmask.any():
                    key = key.clone()
                    value = value.clone()
                    key[mmask] = 0
                    value[mmask] = 0
            if spec.inject_records:
                key = key.clone()
                value = value.clone()
                for ipos, (inj_k, inj_v) in spec.inject_records.items():
                    hit = cur_pos == int(ipos)
                    if hit.any():
                        key[hit, 0] = inj_k.to(device=key.device, dtype=key.dtype)
                        value[hit, 0] = inj_v.to(device=value.device, dtype=value.dtype)

        batch = query.shape[0]
        heads_per_group = self.heads // self.groups
        reference = torch.arange(self.capacity, device=query.device)[None, None].expand(batch, self.groups, -1)
        reference = reference.masked_fill(state.positions < 0, -1)

        read_positions = state.positions
        excluded = None if spec is None else spec.exclude_read_records.get(self.layer_idx)
        if excluded is not None:
            position, group = excluded
            read_positions = read_positions.clone()
            read_positions[:, group].masked_fill_(read_positions[:, group] == position, -1)

        def _read_bank(q_in):
            q_f = q_in.reshape(batch, self.groups, heads_per_group, self.dim).float()
            logits = q_f @ state.keys.float().transpose(-1, -2) / math.sqrt(self.dim)
            valid_slots = read_positions[:, :, None] >= 0
            logits = logits.masked_fill(~valid_slots, -math.inf)
            if null_bias is not None:
                n_valid = (read_positions >= 0).sum(dim=-1, keepdim=True).float()[:, :, None]
                b_h = null_bias.float().view(1, self.groups, heads_per_group, 1)
                null_logit = torch.where(n_valid > 0, torch.log(n_valid.clamp_min(1.0)) + b_h, torch.zeros_like(b_h)).expand(batch, self.groups, heads_per_group, 1)
                full_w = torch.cat((logits, null_logit), dim=-1).softmax(-1)
            else:
                full_w = F.pad(logits, (0, 1), value=0.0).softmax(-1)
            w = full_w[..., :-1]
            nw = full_w[..., -1]
            r = (w @ state.values.float()).to(q_in.dtype).reshape_as(q_in)
            return r, w, nw

        read, weights, null_weight = _read_bank(query)
        self._last_decode_null_weight = null_weight.detach()
        self._last_decode_slot_weights = weights.detach()
        if self.two_hop_enabled and position_embeddings is not None:
            query2, gamma2 = self._compute_hop2_query(read, position_embeddings)
            read2, weights2, null_weight2 = _read_bank(query2)
            read = read + gamma2 * read2
            g_abs = gamma2.detach().float().abs().reshape(1, self.groups, heads_per_group, 1)
            denom = 1.0 + g_abs
            self._last_decode_slot_weights = (weights.detach() + g_abs * weights2.detach()) / denom
            self._last_decode_null_weight = (null_weight.detach() + g_abs.squeeze(-1) * null_weight2.detach()) / denom.squeeze(-1)
        self._last_decode_read_positions = read_positions.detach().clone()
        # During feedback training the next read depends on this write. Keep
        # KV updates functional so autograd retains the bank each query read.
        differentiable_bank = self.training and torch.is_grad_enabled()
        active = valid[:, 0]
        b = torch.arange(batch, device=query.device)[:, None]
        g = torch.arange(self.groups, device=query.device)[None]
        slot = state.count[:, None].clone() if differentiable_bank else state.count[:, None]
        for name, source in (('pending_keys', key[:, 0]), ('pending_values', value[:, 0])):
            pending = getattr(state, name)
            if differentiable_bank:
                pending = pending.clone()
                setattr(state, name, pending)
            pending[b, g, slot] = torch.where(active[:, None, None], source if differentiable_bank else source.detach(), pending[b, g, slot])
        with torch.no_grad():
            if self.feedback_enabled:
                if not hasattr(state, '_feedback_ema') or state._feedback_ema.shape != state.scores.shape:
                    state._feedback_ema = torch.zeros_like(state.scores)
                slot_attn = self._last_decode_slot_weights.mean(dim=2)
                updated_ema = state._feedback_ema * self.feedback_rho + slot_attn * (1.0 - self.feedback_rho)
                state._feedback_ema.copy_(torch.where(active[:, None, None], updated_ema, state._feedback_ema))
            if self._diagnostics_recorder is not None:
                layer_id = 0 if self.layer_idx is None else int(self.layer_idx)
                self._diagnostics_recorder.record_pending_positions(layer_id, state.total[:, None], active[:, None])
            state.pending_scores[b, g, slot] = torch.where(active[:, None], scores.detach()[:, 0], state.pending_scores[b, g, slot])
            if self.admission_timing == 'block_end' and u_step is not None:
                if not hasattr(state, '_pending_u') or state._pending_u.shape != (batch, self.max_chunk, self.hidden_size):
                    state._pending_u = torch.zeros((batch, self.max_chunk, self.hidden_size), dtype=u_step.dtype, device=u_step.device)
                state._pending_u[b[:, 0], state.count] = torch.where(active[:, None], u_step.detach()[:, 0], state._pending_u[b[:, 0], state.count])
            next_count = state.count + active.long()
            commit = next_count == chunk
            pending_index = torch.arange(chunk, device=query.device)[None, None].expand(batch, self.groups, -1)
            pending_positions = (state.total - state.count)[:, None, None] + pending_index
            raw_pending_scores = state.pending_scores[:, :, :chunk]
            if self.admission_policy == 'learned' and self.admission_timing == 'block_end' and hasattr(state, '_pending_u') and commit.any():
                u_blk = state._pending_u[:, :chunk]
                u_mean = u_blk.mean(dim=1, keepdim=True)
                ctx_scores = self._score_from_u(u_blk + u_mean).transpose(1, 2)
                raw_pending_scores = torch.where(commit[:, None, None], ctx_scores, raw_pending_scores)
            if self.admission_policy == 'recency':
                eff_pending_scores = pending_positions.to(dtype=torch.float32)
            elif self.age_decay_lambda > 0.0:
                eff_pending_scores = raw_pending_scores + float(self.age_decay_lambda) * pending_positions.to(dtype=torch.float32)
            else:
                eff_pending_scores = raw_pending_scores
            if spec is not None and spec.force_retain_positions:
                fmask_p = torch.zeros_like(pending_positions, dtype=torch.bool)
                for fpos in spec.force_retain_positions:
                    fmask_p |= (pending_positions == int(fpos))
                eff_pending_scores = torch.where(fmask_p, torch.full_like(eff_pending_scores, 1e6), eff_pending_scores)
            pending_scores = eff_pending_scores.masked_fill(pending_index >= next_count[:, None, None], -math.inf)
            prior_scores = state.scores
            if self.feedback_enabled and hasattr(state, '_feedback_ema'):
                if not hasattr(state, '_feedback_base_scores'):
                    state._feedback_base_scores = state.scores.clone()
                end_position = (state.total + active.long())[:, None, None]
                old_age = (end_position - state.positions).clamp_min(0) / chunk
                new_age = (end_position - pending_positions).clamp_min(0) / chunk
                prior_scores = torch.where(
                    state.positions >= 0,
                    state._feedback_base_scores + self.feedback_alpha * state._feedback_ema - self.feedback_beta * old_age,
                    state._feedback_base_scores,
                )
                base_candidates = torch.cat((state._feedback_base_scores, pending_scores), dim=2)
                pending_scores = pending_scores - self.feedback_beta * new_age
            selected = merge_topk(
                (prior_scores, state.positions, reference),
                (pending_scores, pending_positions, (pending_index + self.capacity).masked_fill(pending_index >= next_count[:, None, None], -1)),
                self.capacity,
                self.quota_recent_slots,
            )
            refs = selected[2].clamp_min(0)
            with torch.set_grad_enabled(differentiable_bank):
                for name, pending in (('keys', state.pending_keys), ('values', state.pending_values)):
                    current = getattr(state, name)
                    source = torch.cat((current, pending[:, :, :chunk]), 2)
                    chosen = source.gather(2, refs[..., None].expand(-1, -1, -1, self.dim))
                    updated = torch.where(commit[:, None, None, None], chosen, current)
                    if differentiable_bank:
                        setattr(state, name, updated)
                    else:
                        current.copy_(updated)
            if self.feedback_enabled and hasattr(state, '_feedback_ema'):
                chosen_base = base_candidates.gather(2, refs).masked_fill(selected[2] < 0, -math.inf)
                state._feedback_base_scores.copy_(torch.where(commit[:, None, None], chosen_base, state._feedback_base_scores))
                ema_source = torch.cat((state._feedback_ema, torch.zeros_like(pending_scores)), 2)
                chosen_ema = ema_source.gather(2, refs).masked_fill(selected[2] < 0, 0.0)
                state._feedback_ema.copy_(torch.where(commit[:, None, None], chosen_ema, state._feedback_ema))
            state.scores.copy_(torch.where(commit[:, None, None], selected[0], state.scores))
            state.positions.copy_(torch.where(commit[:, None, None], selected[1], state.positions))
            state.count.copy_(torch.where(commit, 0, next_count))
            state.total.add_(active.long())
            if self._diagnostics_recorder is not None and commit.any():
                layer_id = 0 if self.layer_idx is None else int(self.layer_idx)
                self._diagnostics_recorder.record_commit_boundary(
                    layer_id,
                    block_index=int((state.total.max().item()) // chunk),
                    current_step=int(state.total.max().item()),
                    committed_scores=state.scores,
                    committed_positions=state.positions,
                    candidate_positions=pending_positions,
                    chunk_size=chunk,
                )
            if pool_state is not None and idx_tensor is not None:
                valid_rows = (idx_tensor >= 0).nonzero(as_tuple=False).flatten()
                if valid_rows.numel() > 0:
                    pool_state.scatter_(state, idx_tensor[valid_rows], valid_rows)
        return read * valid[..., None, None]

    def forward(self, hidden, position_embeddings, *, window=None, attention_mask=None, cache_layer=None, state_indices=None):
        chunk = min(self.max_chunk, self.window if window is None else window)
        valid = None if attention_mask is None else attention_mask[:, -hidden.shape[1]:].bool()
        if self.training or self._capture_admission_scores:
            self._last_valid_mask = valid
        u = self.input_norm(hidden)
        if self.admission_timing == 'block_end' and self.training and torch.is_grad_enabled():
            query, scores, gate = self._query_scores(u, position_embeddings, valid, chunk)
        else:
            query, scores, gate = self._query_scores(u, position_embeddings)
        self._last_decode_null_weight = None
        self._last_decode_slot_weights = None
        self._last_decode_read_positions = None
        try:
            if cache_layer is not None:
                if cache_layer.memory_state is None:
                    cache_layer.memory_state = IndependentMemoryState.empty(hidden.shape[0], self.groups, self.capacity, self.max_chunk, self.dim, hidden.device, hidden.dtype)
                with torch.set_grad_enabled(self.training and torch.is_grad_enabled()):
                    if hidden.shape[1] == 1:
                        angles = tuple((x.expand(hidden.shape[0], -1, -1).reshape(-1, x.shape[-1]) for x in position_embeddings))
                        key, value = self._write_kv(u.reshape(-1, self.hidden_size), angles)
                        key, value = (x.reshape(hidden.shape[0], 1, self.groups, self.dim) for x in (key, value))
                        if valid is None:
                            valid = torch.ones(hidden.shape[:2], device=hidden.device, dtype=torch.bool)
                        pre_gate = self._decode(query, key, value, scores, valid, chunk, cache_layer.memory_state, state_indices, position_embeddings=position_embeddings, gate=gate, u_step=u)
                    else:
                        pre_gate = self._sequence(u, query, scores, position_embeddings, valid, chunk, cache_layer.memory_state, gate=gate)
            else:
                pre_gate = self._sequence(u, query, scores, position_embeddings, valid, chunk, gate=gate)
        finally:
            self._last_q_unrot = None
        output = self.o_proj((pre_gate * gate[..., None]).flatten(-2))
        spec = self._intervention_spec
        if spec is not None:
            layer_id = -1 if self.layer_idx is None else int(self.layer_idx)
            if layer_id in spec.override_rma_output:
                output = spec.override_rma_output[layer_id].to(device=output.device, dtype=output.dtype)
            elif layer_id in spec.ablate_layers:
                output = torch.zeros_like(output)
        if self._diagnostics_recorder is not None:
            layer_id = 0 if self.layer_idx is None else int(self.layer_idx)
            mem_state = None if cache_layer is None else cache_layer.memory_state
            if self._last_decode_null_weight is not None and self._last_decode_slot_weights is not None:
                null_w = self._last_decode_null_weight
                max_w = self._last_decode_slot_weights.amax(dim=-1)
                slot_w = self._last_decode_slot_weights
            else:
                has_valid = (mem_state is not None) and (mem_state.positions >= 0).any()
                null_w = torch.tensor(0.25 if has_valid else 1.0, device=output.device)
                max_w = torch.tensor(0.75 if has_valid else 0.0, device=output.device)
                slot_w = None
            read_pos = self._last_decode_read_positions if self._last_decode_read_positions is not None else (None if mem_state is None else mem_state.positions)
            if valid is None:
                last = torch.full((hidden.shape[0],), hidden.shape[1] - 1, device=hidden.device)
            else:
                indices = torch.arange(hidden.shape[1], device=hidden.device)
                last = torch.where(valid, indices, -1).amax(dim=1).clamp_min(0)
            rows = torch.arange(hidden.shape[0], device=hidden.device)
            self._diagnostics_recorder.record_read_step(
                layer_id,
                null_attention_weight=null_w,
                max_slot_weight=max_w,
                pre_gate_output=pre_gate[rows, last].flatten(-2),
                post_gate_output=output[rows, last],
                gate_values=gate[rows, last],
                committed_positions=read_pos,
                slot_weights=slot_w,
            )
        return output

from typing import Any
from torch import Tensor, nn
import torch
from torch.nn import functional as F
from transformers.cache_utils import Cache, DynamicSlidingWindowLayer, LinearAttentionLayer
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Attention, Qwen3_5DecoderLayer, Qwen3_5ForCausalLM, Qwen3_5GatedDeltaNet, Qwen3_5ModelOutputWithPast, Qwen3_5TextModel, apply_rotary_pos_emb
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5PreTrainedModel, Qwen3_5MLP, Qwen3_5TextRotaryEmbedding, Qwen3_5RMSNormGated, torch_chunk_gated_delta_rule, torch_recurrent_gated_delta_rule
from transformers.activations import ACT2FN


def torch_causal_conv1d_update(hidden_states, conv_state, weight, bias=None, activation=None):
    values = torch.cat((conv_state, hidden_states), -1).to(weight.dtype)
    conv_state.copy_(values[:, :, -conv_state.shape[-1]:])
    output = F.conv1d(values, weight[:, None], bias, groups=hidden_states.shape[1])
    return F.silu(output[:, :, -hidden_states.shape[-1]:]).to(hidden_states.dtype)

class Qwen3_5SegmentAwareGatedDeltaNet(Qwen3_5GatedDeltaNet):

    def __init__(self, config, layer_idx):
        if config.backend == 'cuda':
            super().__init__(config, layer_idx)
            return
        nn.Module.__init__(self)
        self.hidden_size = config.hidden_size
        self.num_v_heads, self.num_k_heads = config.linear_num_value_heads, config.linear_num_key_heads
        self.head_k_dim, self.head_v_dim = config.linear_key_head_dim, config.linear_value_head_dim
        self.key_dim, self.value_dim = self.head_k_dim * self.num_k_heads, self.head_v_dim * self.num_v_heads
        self.conv_kernel_size, self.layer_idx = config.linear_conv_kernel_dim, layer_idx
        self.activation, self.act = config.hidden_act, ACT2FN[config.hidden_act]
        self.layer_norm_epsilon = config.rms_norm_eps
        self.conv_dim = self.key_dim * 2 + self.value_dim
        self.conv1d = nn.Conv1d(self.conv_dim, self.conv_dim, self.conv_kernel_size,
            groups=self.conv_dim, padding=self.conv_kernel_size - 1, bias=False)
        self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads))
        self.A_log = nn.Parameter(torch.empty(self.num_v_heads).uniform_(0, 16).log())
        self.norm = Qwen3_5RMSNormGated(self.head_v_dim, eps=self.layer_norm_epsilon)
        self.out_proj = nn.Linear(self.value_dim, self.hidden_size, bias=False)
        self.in_proj_qkv = nn.Linear(self.hidden_size, self.conv_dim, bias=False)
        self.in_proj_z = nn.Linear(self.hidden_size, self.value_dim, bias=False)
        self.in_proj_b = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.in_proj_a = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.causal_conv1d_fn = None
        self.causal_conv1d_update = torch_causal_conv1d_update
        self.chunk_gated_delta_rule = torch_chunk_gated_delta_rule
        self.recurrent_gated_delta_rule = torch_recurrent_gated_delta_rule

    def forward(self, hidden_states: Tensor, cache_params: Cache | None=None, attention_mask: Tensor | None=None, **kwargs: Any) -> Tensor:
        if attention_mask is not None:
            current_mask = attention_mask[:, -hidden_states.shape[1]:]
            hidden_states = hidden_states * current_mask[..., None].to(hidden_states.dtype)
            attention_mask = None
        return super().forward(hidden_states=hidden_states, cache_params=cache_params, attention_mask=attention_mask)

def bind_native_qwen_gdn_kernels(model: nn.Module) -> dict[str, Any]:
    try:
        import fla
        import tilelang
        from causal_conv1d import causal_conv1d_fn, causal_conv1d_update
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule
        names: list[str] = []
    except ImportError as error:
        raise RuntimeError('The CUDA backend requires the optional FLA and causal-conv1d dependencies.') from error
    for name, module in model.named_modules():
        if isinstance(module, Qwen3_5GatedDeltaNet):
            module.chunk_gated_delta_rule = chunk_gated_delta_rule
            module.recurrent_gated_delta_rule = fused_recurrent_gated_delta_rule
            module.causal_conv1d_fn = causal_conv1d_fn
            module.causal_conv1d_update = causal_conv1d_update
            names.append(name)
    if not names:
        raise RuntimeError('no native Qwen3.5 GDN layers were found')
    return {'backend': 'fla', 'fla_version': getattr(fla, '__version__', 'unknown'), 'tilelang_version': None if tilelang is None else getattr(tilelang, '__version__', 'unknown'), 'native_gdn_layers': names, 'causal_conv1d_bound': True}

def reference_swa(q: Tensor, k: Tensor, v: Tensor, *, window: int, key_valid: Tensor | None=None, query_start: int=0) -> Tensor:
    batch, query_len, heads, head_dim = q.shape
    key_len = k.shape[1]
    query_pos = torch.arange(query_len, device=q.device) + int(query_start)
    key_pos = torch.arange(key_len, device=q.device)
    allowed = key_pos[None, :] <= query_pos[:, None]
    allowed &= key_pos[None, :] >= query_pos[:, None] - int(window) + 1
    allowed = allowed[None, None].expand(batch, 1, -1, -1)
    if key_valid is not None:
        allowed = allowed & key_valid[:, None, None, :].to(dtype=torch.bool)
    output = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=allowed, dropout_p=0.0, is_causal=False, enable_gqa=heads != k.shape[2])
    output = output.transpose(1, 2).contiguous().view(batch, query_len, heads, head_dim)
    if key_valid is not None:
        query_valid = key_valid[:, query_start:query_start + query_len]
        output = output * query_valid[:, :, None, None].to(dtype=output.dtype)
    return output

def flash_swa(q: Tensor, k: Tensor, v: Tensor, *, window: int, attention_mask: Tensor | None) -> Tensor:
    try:
        from flash_attn import flash_attn_func, flash_attn_varlen_func
    except ImportError as error:
        raise RuntimeError('CUDA inference requires FlashAttention') from error
    left = max(0, int(window) - 1)
    if attention_mask is None:
        return flash_attn_func(q, k, v, dropout_p=0.0, causal=True, window_size=(left, 0))
    try:
        from flash_attn.bert_padding import index_first_axis, pad_input, unpad_input
    except ImportError as error:
        raise RuntimeError('padded SWA requires flash_attn.bert_padding') from error
    mask = attention_mask[:, -q.shape[1]:].to(dtype=torch.bool)
    q_flat, indices, cu, max_length = unpad_input(q.reshape(q.shape[0], q.shape[1], -1), mask)[:4]
    q_flat = q_flat.view(-1, q.shape[2], q.shape[3])
    if q_flat.shape[0] == 0:
        return q * 0.0
    k_flat = index_first_axis(k.reshape(-1, k.shape[2] * k.shape[3]), indices).view(-1, k.shape[2], k.shape[3])
    v_flat = index_first_axis(v.reshape(-1, v.shape[2] * v.shape[3]), indices).view(-1, v.shape[2], v.shape[3])
    output = flash_attn_varlen_func(q_flat, k_flat, v_flat, cu, cu, int(max_length), int(max_length), dropout_p=0.0, causal=True, window_size=(left, 0))
    return pad_input(output.reshape(output.shape[0], -1), indices, q.shape[0], q.shape[1]).view_as(q)
SUPPORTED_FIXED_MEMORY_REVISIONS = (INDEPENDENT_MEMORY_REVISION,)
DEFAULT_FIXED_MEMORY_WINDOW = 1024

def is_fixed_memory_revision(value: Any) -> bool:
    if isinstance(value, str):
        revision = value
    elif isinstance(value, dict):
        revision = value.get('fixed_memory_revision')
    else:
        revision = getattr(value, 'fixed_memory_revision', None)
        if revision is None and hasattr(value, 'config'):
            revision = getattr(value.config, 'fixed_memory_revision', None)
    return revision in SUPPORTED_FIXED_MEMORY_REVISIONS

def _linear_cache_tensor(state: Any) -> Tensor:
    if isinstance(state, (dict, list, tuple)):
        if len(state) != 1:
            raise RuntimeError('linear-attention cache state must contain one tensor')
        return next(iter(state.values())) if isinstance(state, dict) else state[0]
    if not isinstance(state, Tensor):
        raise TypeError(f'unsupported linear-attention cache state: {type(state).__name__}')
    return state

def _batch_scatter_state_(target: Any, source: Any, target_indices: Tensor, source_indices: Tensor) -> Any:
    if target is None or source is None:
        if target is not source:
            raise ValueError('source and target cache initialization differs')
        return target
    if isinstance(target, Tensor):
        if not isinstance(source, Tensor):
            raise TypeError('source and target cache state types differ')
        if target.ndim == 0 or source.ndim == 0:
            if not torch.equal(target, source.to(target.device)):
                raise ValueError('scalar cache metadata differs')
            return target
        if target.shape[1:] != source.shape[1:] or target.dtype != source.dtype:
            raise ValueError('source and target cache tensor geometry differs')
        if target.dtype == torch.float8_e4m3fn:
            target.view(torch.uint8).index_copy_(0, target_indices.to(target.device), source.view(torch.uint8).index_select(0, source_indices.to(source.device)).to(target.device))
        else:
            target.index_copy_(0, target_indices.to(target.device), source.index_select(0, source_indices.to(source.device)).to(target.device))
        return target
    if isinstance(target, dict):
        if not isinstance(source, dict) or set(target) != set(source):
            raise ValueError('source and target cache dictionaries differ')
        for key in target:
            target[key] = _batch_scatter_state_(target[key], source[key], target_indices, source_indices)
        return target
    if isinstance(target, list):
        if not isinstance(source, list) or len(target) != len(source):
            raise ValueError('source and target cache lists differ')
        for index in range(len(target)):
            target[index] = _batch_scatter_state_(target[index], source[index], target_indices, source_indices)
        return target
    if isinstance(target, tuple):
        if not isinstance(source, tuple) or len(target) != len(source):
            raise ValueError('source and target cache tuples differ')
        return tuple((_batch_scatter_state_(target_value, source_value, target_indices, source_indices) for target_value, source_value in zip(target, source)))
    if target != source:
        raise ValueError('source and target cache metadata differs')
    return target

class FixedMemoryLinearAttentionLayer(LinearAttentionLayer):

    def __init__(self, recurrent_prefill_dtype=None):
        super().__init__()
        self.recurrent_prefill_dtype = recurrent_prefill_dtype

    def lazy_initialization(self, conv_states=None, recurrent_states=None):
        if conv_states is not None:
            super().lazy_initialization(conv_states=conv_states)
        if recurrent_states is not None:
            conv_dtype = self.dtype
            self.dtype = self.recurrent_prefill_dtype or recurrent_states.dtype
            super().lazy_initialization(recurrent_states=recurrent_states)
            self.dtype = conv_dtype

    @staticmethod
    def _map_batch_state(state: Any, function: Any) -> Any:
        if state is None:
            return None
        if isinstance(state, dict):
            return {key: function(value) if value is not None else None for key, value in state.items()}
        if isinstance(state, list):
            return [function(value) if value is not None else None for value in state]
        if isinstance(state, tuple):
            return tuple((function(value) if value is not None else None for value in state))
        return function(state)

    def _refresh_batch_size(self) -> None:
        for state in (self.conv_states, self.recurrent_states):
            tensor = _linear_cache_tensor(state) if state is not None else None
            if tensor is not None:
                self.max_batch_size = int(tensor.shape[0])
                return

    def batch_repeat_interleave(self, repeats: int) -> None:
        if repeats <= 0:
            raise ValueError('cache batch repeats must be positive')
        self.conv_states = self._map_batch_state(self.conv_states, lambda tensor: tensor.repeat_interleave(repeats, dim=0))
        self.recurrent_states = self._map_batch_state(self.recurrent_states, lambda tensor: tensor.repeat_interleave(repeats, dim=0))
        self._refresh_batch_size()

    def batch_select_indices(self, indices: Tensor) -> None:
        self.conv_states = self._map_batch_state(self.conv_states, lambda tensor: tensor.index_select(0, indices.to(tensor.device)))
        self.recurrent_states = self._map_batch_state(self.recurrent_states, lambda tensor: tensor.index_select(0, indices.to(tensor.device)))
        self._refresh_batch_size()

    def batch_scatter_from(self, source: 'FixedMemoryLinearAttentionLayer', target_indices: Tensor, source_indices: Tensor | None=None) -> None:
        if type(source) is not type(self):
            raise TypeError('linear cache layer types differ')
        if source_indices is None:
            source_indices = torch.arange(target_indices.numel(), device=target_indices.device)
        if target_indices.numel() != source_indices.numel():
            raise ValueError('source and target cache row counts differ')
        self.conv_states = _batch_scatter_state_(self.conv_states, source.conv_states, target_indices, source_indices)
        self.recurrent_states = _batch_scatter_state_(self.recurrent_states, source.recurrent_states, target_indices, source_indices)
        self._refresh_batch_size()

    def reorder_cache(self, beam_idx: Tensor) -> None:
        self.batch_select_indices(beam_idx)

class FixedMemorySlidingWindowLayer(DynamicSlidingWindowLayer):

    def __init__(self, sliding_window: int) -> None:
        super().__init__(sliding_window=sliding_window)
        self.valid: Tensor | None = None
        self.all_valid_host = True
        self.cuda_graph_decode = False
        self.physical_ring_cuda_graph_update = False
        self.memory_state = None

    def update_with_valid(self, key_states: Tensor, value_states: Tensor, token_valid: Tensor, all_tokens_valid: bool) -> tuple[Tensor, Tensor, Tensor]:
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
            self.valid = torch.empty(token_valid.shape[0], 0, dtype=torch.bool, device=token_valid.device)
        token_valid = token_valid.detach().to(device=key_states.device, dtype=torch.bool)
        self.all_valid_host = self.all_valid_host and bool(all_tokens_valid)
        self.cumulative_length += key_states.shape[-2]
        if self.cuda_graph_decode:
            if key_states.shape[-2] != 1:
                raise ValueError('CUDA Graph SWA cache only accepts one decode token')
            keep = max(self.sliding_window - 1, 0)
            if self.keys.shape[-2] != keep or self.valid.shape[-1] != keep:
                raise ValueError('CUDA Graph SWA cache requires a prefill at least as long as the window')
            if self.physical_ring_cuda_graph_update:
                triton_fixed_memory_swa_physical_ring_update = _cuda_module('inference_kernels').triton_fixed_memory_swa_physical_ring_update
                return triton_fixed_memory_swa_physical_ring_update(self, key_states, value_states, token_valid)
            full_keys = torch.cat((self.keys, key_states), dim=-2)
            full_values = torch.cat((self.values, value_states), dim=-2)
            full_valid = torch.cat((self.valid, token_valid), dim=-1)
            if keep:
                self.keys.copy_(full_keys[:, :, 1:])
                self.values.copy_(full_values[:, :, 1:])
                self.valid.copy_(full_valid[:, 1:])
            return (full_keys, full_values, full_valid)
        full_keys = torch.cat((self.keys, key_states), dim=-2)
        full_values = torch.cat((self.values, value_states), dim=-2)
        full_valid = torch.cat((self.valid, token_valid), dim=-1)
        keep = max(self.sliding_window - 1, 0)
        self.keys = (full_keys[:, :, -keep:] if keep else full_keys[:, :, :0]).clone()
        self.values = (full_values[:, :, -keep:] if keep else full_values[:, :, :0]).clone()
        self.valid = (full_valid[:, -keep:] if keep else full_valid[:, :0]).clone()
        return (full_keys, full_values, full_valid)

    def update(self, key_states: Tensor, value_states: Tensor, *args: Any, **kwargs: Any) -> tuple[Tensor, Tensor]:
        token_valid = kwargs.pop('token_valid', None)
        if token_valid is None:
            token_valid = torch.ones(key_states.shape[0], key_states.shape[-2], dtype=torch.bool, device=key_states.device)
        keys, values, _ = self.update_with_valid(key_states, value_states, token_valid, all_tokens_valid=bool(kwargs.pop('all_tokens_valid', False)))
        return (keys, values)

    def offload(self) -> None:
        super().offload()
        if self.valid is not None:
            self.valid = self.valid.to('cpu', non_blocking=True)
        if self.memory_state is not None:
            self.memory_state.to_('cpu')

    def prefetch(self) -> None:
        super().prefetch()
        if self.valid is not None and self.valid.device != self.device:
            self.valid = self.valid.to(self.device, non_blocking=True)
        if self.memory_state is not None:
            self.memory_state.to_(self.device)

    def reset(self) -> None:
        if self.is_initialized:
            self.keys = self.keys[:, :, :0]
            self.values = self.values[:, :, :0]
            self.valid = self.valid[:, :0]
        self.cumulative_length = 0
        self.all_valid_host = True
        if self.memory_state is not None:
            self.memory_state.reset_()

    def reorder_cache(self, beam_idx: Tensor) -> None:
        super().reorder_cache(beam_idx)
        if self.valid is not None:
            self.valid = self.valid.index_select(0, beam_idx.to(self.valid.device))
        if self.memory_state is not None:
            self.memory_state = self.memory_state.select(beam_idx)

    def batch_repeat_interleave(self, repeats: int) -> None:
        super().batch_repeat_interleave(repeats)
        if self.valid is not None:
            self.valid = self.valid.repeat_interleave(repeats, dim=0)
        if self.memory_state is not None:
            self.memory_state = self.memory_state.repeat(repeats)

    def batch_select_indices(self, indices: Tensor) -> None:
        super().batch_select_indices(indices)
        if self.valid is not None:
            self.valid = self.valid.index_select(0, indices.to(self.valid.device))
        if self.memory_state is not None:
            self.memory_state = self.memory_state.select(indices)

    def batch_scatter_from(self, source: 'FixedMemorySlidingWindowLayer', target_indices: Tensor, source_indices: Tensor | None=None) -> None:
        if type(source) is not type(self):
            raise TypeError('SWA cache layer types differ')
        if source_indices is None:
            source_indices = torch.arange(target_indices.numel(), device=target_indices.device)
        if target_indices.numel() != source_indices.numel():
            raise ValueError('source and target cache row counts differ')
        if self.is_initialized != source.is_initialized:
            raise ValueError('SWA cache initialization differs')
        if not self.is_initialized:
            return
        self.keys = _batch_scatter_state_(self.keys, source.keys, target_indices, source_indices)
        self.values = _batch_scatter_state_(self.values, source.values, target_indices, source_indices)
        self.valid = _batch_scatter_state_(self.valid, source.valid, target_indices, source_indices)
        if self.memory_state is not None:
            self.memory_state.scatter_(source.memory_state, target_indices, source_indices)
        for prefix in ('_qwen35_swa_physical_ring_', '_qwen35_swa_scratch_'):
            for suffix in ('keys', 'values', 'valid'):
                name = prefix + suffix
                target = getattr(self, name, None)
                value = getattr(source, name, None)
                if target is not None or value is not None:
                    setattr(self, name, _batch_scatter_state_(target, value, target_indices, source_indices))
        for name in ('_qwen35_swa_physical_ring_index',):
            target = getattr(self, name, None)
            value = getattr(source, name, None)
            if target is not None or value is not None:
                if target is None or value is None or (not torch.equal(target, value.to(target.device))):
                    raise ValueError('SWA ring phases differ during slot refill')
        self.all_valid_host = self.all_valid_host and source.all_valid_host

class FixedMemoryHybridDynamicCache(Cache):

    def __init__(self, config: Any):
        text_config = config.get_text_config(decoder=True) if hasattr(config, 'get_text_config') else config
        swa_layers = set((int(index) for index in text_config.fixed_memory_swa_layers))
        window = int(text_config.fixed_memory_swa_window)
        layers = []
        for index, layer_type in enumerate(text_config.layer_types):
            if index in swa_layers:
                layer_window = text_config.get_layer_memory_spec(index).window if hasattr(text_config, 'get_layer_memory_spec') else window
                layers.append(FixedMemorySlidingWindowLayer(int(layer_window)))
            elif layer_type == 'linear_attention':
                prefill_dtype = torch.bfloat16 if getattr(text_config, 'gdn_recurrent_state_storage', 'fp32') in {'bf16_non_anchor', 'fp16_non_anchor'} else None
                layers.append(FixedMemoryLinearAttentionLayer(recurrent_prefill_dtype=prefill_dtype))
            else:
                raise ValueError(f'unsupported fixed-memory cache layer {index}: {layer_type}')
        super().__init__(layers=layers)
        self.cuda_graph_decode = False

    def update_recurrent_state(self, recurrent_state: Tensor, layer_idx: int, *args: Any, **kwargs: Any) -> Any:
        layer = self.layers[layer_idx]
        if self.cuda_graph_decode and getattr(layer, 'recurrent_states', None) is not None:
            cache_state = _linear_cache_tensor(layer.recurrent_states)
            aliases_cache = cache_state.data_ptr() == recurrent_state.data_ptr() and cache_state.shape == recurrent_state.shape and (cache_state.stride() == recurrent_state.stride()) and (cache_state.dtype == recurrent_state.dtype) and (cache_state.device == recurrent_state.device)
            if not aliases_cache:
                cache_state.copy_(recurrent_state)
            return None
        return super().update_recurrent_state(recurrent_state, layer_idx, *args, **kwargs)

    def update_conv_state(self, conv_state: Tensor, layer_idx: int, *args: Any, **kwargs: Any) -> Any:
        layer = self.layers[layer_idx]
        if self.cuda_graph_decode and getattr(layer, 'conv_states', None) is not None:
            _linear_cache_tensor(layer.conv_states).copy_(conv_state)
            return conv_state
        return super().update_conv_state(conv_state, layer_idx, *args, **kwargs)

    def reset(self) -> None:
        with torch.inference_mode():
            super().reset()

    def batch_scatter_from(self, source: 'FixedMemoryHybridDynamicCache', target_indices: Tensor, source_indices: Tensor | None=None) -> None:
        if len(self.layers) != len(source.layers):
            raise ValueError('source and target cache layer counts differ')
        if source_indices is None:
            source_indices = torch.arange(target_indices.numel(), device=target_indices.device)
        for target_layer, source_layer in zip(self.layers, source.layers):
            if not hasattr(target_layer, 'batch_scatter_from'):
                raise TypeError('fixed-memory cache layer lacks row scatter support')
            target_layer.batch_scatter_from(source_layer, target_indices, source_indices)

def convert_fixed_memory_recurrent_state_storage_(cache: FixedMemoryHybridDynamicCache, dtype: torch.dtype) -> dict[str, int | str]:
    if dtype not in (torch.float32, torch.bfloat16, torch.float16):
        raise ValueError('GDN recurrent state storage must be FP32, BF16 or FP16')
    converted_layers = 0
    bytes_before = 0
    bytes_after = 0
    for layer in cache.layers:
        if not isinstance(layer, FixedMemoryLinearAttentionLayer) or layer.recurrent_states is None:
            continue
        state = _linear_cache_tensor(layer.recurrent_states)
        bytes_before += state.numel() * state.element_size()
        if state.dtype != dtype:
            layer.recurrent_states = layer._map_batch_state(layer.recurrent_states, lambda tensor: tensor.to(dtype=dtype))
            converted_layers += 1
            layer._refresh_batch_size()
        converted = _linear_cache_tensor(layer.recurrent_states)
        bytes_after += converted.numel() * converted.element_size()
    return {'storage_dtype': str(dtype).removeprefix('torch.'), 'converted_layers': converted_layers, 'bytes_before': bytes_before, 'bytes_after': bytes_after, 'bytes_saved': bytes_before - bytes_after}

def align_fixed_memory_refill_cache_(source: FixedMemoryHybridDynamicCache, target: FixedMemoryHybridDynamicCache, *, replace_all_rows: bool=False) -> None:
    if len(source.layers) != len(target.layers):
        raise ValueError('source and target cache layer counts differ')
    for source_layer, target_layer in zip(source.layers, target.layers):
        if isinstance(target_layer, FixedMemoryLinearAttentionLayer):
            if not isinstance(source_layer, FixedMemoryLinearAttentionLayer):
                raise TypeError('linear cache layer types differ')
            if source_layer.recurrent_states is not None and target_layer.recurrent_states is not None:
                target_state = _linear_cache_tensor(target_layer.recurrent_states)
                source_state = _linear_cache_tensor(source_layer.recurrent_states)
                if isinstance(source_state, Tensor) and isinstance(target_state, Tensor) and (source_state.dtype != target_state.dtype):
                    source_layer.recurrent_states = source_layer._map_batch_state(source_layer.recurrent_states, lambda tensor: tensor.to(dtype=target_state.dtype))
                    source_layer._refresh_batch_size()
        if not isinstance(target_layer, FixedMemorySlidingWindowLayer):
            continue
        if not isinstance(source_layer, FixedMemorySlidingWindowLayer):
            raise TypeError('SWA cache layer types differ')
        target_index = getattr(target_layer, '_qwen35_swa_physical_ring_index', None)
        if target_index is None:
            raise ValueError('target cache does not use the physical SWA ring')
        source_index = getattr(source_layer, '_qwen35_swa_physical_ring_index', None)
        if source_index is None:
            initialize_fixed_memory_swa_physical_ring = _cuda_module('inference_kernels').initialize_fixed_memory_swa_physical_ring
            initialize_fixed_memory_swa_physical_ring(source_layer)
            source_index = source_layer._qwen35_swa_physical_ring_index
        window = int(source_layer._qwen35_swa_physical_ring_valid.shape[-1])
        source_phase = int(source_index.item())
        if replace_all_rows:
            target_index.copy_(source_index)
        target_phase = int(target_index.item())
        shift = (target_phase - source_phase) % window
        if shift:
            for name, dimension in (('_qwen35_swa_physical_ring_keys', 2), ('_qwen35_swa_physical_ring_values', 2), ('_qwen35_swa_physical_ring_valid', 1)):
                tensor = getattr(source_layer, name)
                tensor.copy_(torch.roll(tensor, shifts=shift, dims=dimension))
        source_index.copy_(target_index)

def set_fixed_memory_cuda_graph_decode(model: nn.Module, cache: FixedMemoryHybridDynamicCache | None, enabled: bool) -> None:
    if cache is not None:
        cache.cuda_graph_decode = bool(enabled)
        for layer in cache.layers:
            if isinstance(layer, FixedMemorySlidingWindowLayer):
                if not enabled and layer.physical_ring_cuda_graph_update:
                    materialize_fixed_memory_swa_physical_ring = _cuda_module('inference_kernels').materialize_fixed_memory_swa_physical_ring
                    materialize_fixed_memory_swa_physical_ring(layer)
                layer.cuda_graph_decode = bool(enabled)
                physical_ring = bool(enabled and getattr(model.config, 'fixed_memory_physical_ring_swa_cuda_graph_update', False))
                layer.physical_ring_cuda_graph_update = False
                if physical_ring and layer.is_initialized:
                    initialize_fixed_memory_swa_physical_ring = _cuda_module('inference_kernels').initialize_fixed_memory_swa_physical_ring
                    layer.keys = layer.keys.contiguous()
                    layer.values = layer.values.contiguous()
                    layer.valid = layer.valid.contiguous()
                    layer._qwen35_swa_shared_ring_storage = bool(getattr(model.config, 'fixed_memory_swa_shared_ring_storage', False))
                    initialize_fixed_memory_swa_physical_ring(layer)
                layer.physical_ring_cuda_graph_update = physical_ring

class Qwen3_5FixedWindowAttention(Qwen3_5Attention):

    def __init__(self, config: Any, layer_idx: int):
        super().__init__(config, layer_idx)
        if hasattr(config, 'get_layer_memory_spec'):
            self.swa_window = int(config.get_layer_memory_spec(layer_idx).window)
        else:
            self.swa_window = int(getattr(config, 'fixed_memory_swa_window', DEFAULT_FIXED_MEMORY_WINDOW))

    @classmethod
    def from_attention(cls, source: Qwen3_5Attention) -> 'Qwen3_5FixedWindowAttention':
        module = cls(source.config, source.layer_idx)
        module.to(device=source.q_proj.weight.device, dtype=source.q_proj.weight.dtype)
        incompatible = module.load_state_dict(source.state_dict(), strict=True)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise RuntimeError(f'unexpected SWA conversion keys: {incompatible}')
        return module

    def forward(self, hidden_states: Tensor, position_embeddings: tuple[Tensor, Tensor], attention_mask: Tensor | None, past_key_values: Cache | None=None, **kwargs: Any) -> tuple[Tensor, None]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        if hidden_states.shape[-2] == 1 and getattr(self, '_qwen35_packed_swa_projection_enabled', False):
            projected = F.linear(hidden_states, self._qwen35_swa_qkv_weight, self._qwen35_swa_qkv_bias)
            q_projected, k_projected, v_projected = projected.split(self._qwen35_swa_qkv_sizes, dim=-1)
            k_projected = k_projected.contiguous()
            v_projected = v_projected.contiguous()
        else:
            q_projected = self.q_proj(hidden_states)
            k_projected = self.k_proj(hidden_states)
            v_projected = self.v_proj(hidden_states)
        query, gate = torch.chunk(q_projected.view(*input_shape, -1, self.head_dim * 2), 2, dim=-1)
        gate = gate.reshape(*input_shape, -1)
        query = self.q_norm(query.view(hidden_shape)).transpose(1, 2)
        key = self.k_norm(k_projected.view(hidden_shape)).transpose(1, 2)
        value = v_projected.view(hidden_shape).transpose(1, 2)
        query, key = apply_rotary_pos_emb(query, key, *position_embeddings)
        query = query.transpose(1, 2)
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)
        window = int(kwargs.get('swa_window_size', self.swa_window))
        if window <= 0 or window > self.swa_window:
            raise ValueError(f'runtime SWA window must be in [1, {self.swa_window}], got {window}')
        if attention_mask is not None and attention_mask.ndim != 2:
            raise ValueError('fixed-window Qwen attention expects a 2D padding mask')
        current_valid = torch.ones(query.shape[:2], dtype=torch.bool, device=query.device) if attention_mask is None else attention_mask[:, -query.shape[1]:].bool()
        if past_key_values is None:
            if self.config.backend == 'cuda' and query.is_cuda:
                local = flash_swa(query, key, value, window=window, attention_mask=attention_mask)
            else:
                local = reference_swa(query, key, value, window=window, key_valid=current_valid)
        else:
            layer_cache = past_key_values.layers[self.layer_idx]
            if not isinstance(layer_cache, FixedMemorySlidingWindowLayer):
                raise TypeError('fixed-memory SWA requires FixedMemoryHybridDynamicCache')
            previous = 0 if not layer_cache.is_initialized else layer_cache.keys.shape[-2]
            all_key, all_value, all_valid = layer_cache.update_with_valid(key.transpose(1, 2), value.transpose(1, 2), current_valid, all_tokens_valid=attention_mask is None)
            if layer_cache.physical_ring_cuda_graph_update:
                fixed_memory_physical_ring_decode_attention = _cuda_module('inference_kernels').fixed_memory_physical_ring_decode_attention
                local = fixed_memory_physical_ring_decode_attention(query, all_key, all_value, all_valid, reproducible=bool(getattr(self.config, 'fixed_memory_swa_reproducible_decode', False)))
            elif self.config.backend == 'cuda' and (query.is_cuda and (previous == 0 or layer_cache.all_valid_host)):
                local = flash_swa(query, all_key.transpose(1, 2), all_value.transpose(1, 2), window=window, attention_mask=None if layer_cache.all_valid_host else current_valid)
            else:
                local = reference_swa(query, all_key.transpose(1, 2), all_value.transpose(1, 2), window=window, key_valid=all_valid, query_start=previous)
        output = local.reshape(*input_shape, -1).contiguous()
        if getattr(self, '_qwen35_fused_swa_output_gate_enabled', False) and output.is_cuda and (output.dtype == torch.bfloat16) and gate.is_contiguous():
            triton_qwen35_sigmoid_mul = _cuda_module('inference_kernels').triton_qwen35_sigmoid_mul
            output = triton_qwen35_sigmoid_mul(output, gate)
        else:
            output = output * torch.sigmoid(gate)
        return (self.o_proj(output), None)

class Qwen3_5FixedMemoryDecoderLayer(Qwen3_5DecoderLayer):

    def __init__(self, config, layer_idx):
        nn.Module.__init__(self)
        self.hidden_size, self.layer_type = config.hidden_size, config.layer_types[layer_idx]
        if self.layer_type == 'linear_attention':
            self.linear_attn = Qwen3_5SegmentAwareGatedDeltaNet(config, layer_idx)
        else:
            self.self_attn = Qwen3_5Attention(config, layer_idx)
        self.mlp = Qwen3_5MLP(config, config.intermediate_size)
        self.input_layernorm = Qwen3_5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3_5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, hidden_states: Tensor | tuple[Tensor, Tensor], position_embeddings: tuple[Tensor, Tensor], attention_mask: Tensor | None=None, position_ids: Tensor | None=None, past_key_values: Cache | None=None, **kwargs: Any) -> Tensor | tuple[Tensor, Tensor]:

        def run_attention(values: Tensor) -> Tensor:
            if hasattr(self, 'linear_attn'):
                return self.linear_attn(hidden_states=values, cache_params=past_key_values, attention_mask=attention_mask, **kwargs)
            attention_output, _ = self.self_attn(hidden_states=values, attention_mask=attention_mask, position_ids=position_ids, past_key_values=past_key_values, position_embeddings=position_embeddings, **kwargs)
            return attention_output
        if isinstance(hidden_states, tuple):
            raise RuntimeError('precomputed input norm requires cross-layer fusion')
        else:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        hidden_states = run_attention(hidden_states)
        if hasattr(self, 'memory'):
            memory_output = self.memory(residual, position_embeddings, window=kwargs.get('swa_window_size'), attention_mask=attention_mask, cache_layer=None if past_key_values is None else past_key_values.layers[self.self_attn.layer_idx])
            hidden_states = hidden_states + memory_output
        if getattr(self, '_qwen35_fused_residual_rmsnorm_enabled', False):
            fused_residual_qwen35_rmsnorm = _cuda_module('inference_kernels').fused_residual_qwen35_rmsnorm
            residual, hidden_states = fused_residual_qwen35_rmsnorm(residual, hidden_states, self.post_attention_layernorm)
        else:
            hidden_states = residual + hidden_states
            residual = hidden_states
            hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states

class Qwen3_5FixedMemoryTextModel(Qwen3_5TextModel):
    cache_class = FixedMemoryHybridDynamicCache

    def __init__(self, config):
        Qwen3_5PreTrainedModel.__init__(self, config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList([Qwen3_5FixedMemoryDecoderLayer(config, i) for i in range(config.num_hidden_layers)])
        self.norm = Qwen3_5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Qwen3_5TextRotaryEmbedding(config=config)
        self.post_init()

    def forward(self, input_ids: Tensor | None=None, attention_mask: Tensor | dict[str, Tensor] | None=None, position_ids: Tensor | None=None, past_key_values: Cache | None=None, inputs_embeds: Tensor | None=None, use_cache: bool | None=None, **kwargs: Any) -> Qwen3_5ModelOutputWithPast:
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError('specify exactly one of input_ids or inputs_embeds')
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        use_cache = self.config.use_cache if use_cache is None else use_cache
        if use_cache and past_key_values is None:
            past_key_values = self.cache_class(self.config)
        if position_ids is None:
            seen = past_key_values.get_seq_length() if past_key_values is not None else 0
            position_ids = torch.arange(seen, seen + inputs_embeds.shape[1], device=inputs_embeds.device).view(1, 1, -1).expand(4, inputs_embeds.shape[0], -1)
        elif position_ids.ndim == 2:
            position_ids = position_ids[None].expand(4, position_ids.shape[0], -1)
        if position_ids.ndim == 3 and position_ids.shape[0] == 4:
            text_position_ids = position_ids[0]
            rope_position_ids = position_ids[1:]
        else:
            text_position_ids = None
            rope_position_ids = position_ids
        masks = attention_mask if isinstance(attention_mask, dict) else {'full_attention': attention_mask, 'linear_attention': attention_mask}
        output_hidden_states = bool(kwargs.pop('output_hidden_states', False))
        all_hidden_states = () if output_hidden_states else None
        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, rope_position_ids)
        active_layers = self.layers[:self.config.num_hidden_layers]
        for index, decoder_layer in enumerate(active_layers):
            if output_hidden_states:
                all_hidden_states += (hidden_states,)
            layer_kwargs = {'position_embeddings': position_embeddings, 'attention_mask': masks[self.config.layer_types[index]], 'position_ids': text_position_ids, 'past_key_values': past_key_values, 'use_cache': use_cache, **kwargs}
            hidden_states = decoder_layer(hidden_states, **layer_kwargs)
        if isinstance(hidden_states, tuple):
            raise RuntimeError('unexpected precomputed final RMSNorm')
        else:
            hidden_states = self.norm(hidden_states)
        if output_hidden_states:
            all_hidden_states += (hidden_states,)
        return Qwen3_5ModelOutputWithPast(last_hidden_state=hidden_states, past_key_values=past_key_values, hidden_states=all_hidden_states)

class Qwen3_5FixedMemoryForCausalLM(Qwen3_5ForCausalLM):
    config_class = EdgeRockConfig
    cache_class = FixedMemoryHybridDynamicCache
    _no_split_modules = ['Qwen3_5FixedMemoryDecoderLayer', 'Qwen3_5FixedWindowAttention', 'IndependentGQAMemory']

    def __init__(self, config: Any):
        Qwen3_5PreTrainedModel.__init__(self, config)
        self.model = EdgeRockModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()
        for layer in self.model.layers:
            if hasattr(layer.mlp, 'sidecar_down') and layer.mlp.sidecar_down is not None:
                nn.init.zeros_(layer.mlp.sidecar_down.weight)

    def bind_runtime_kernels(self) -> dict[str, Any]:
        return bind_native_qwen_gdn_kernels(self)

    def forward(self, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None, inputs_embeds=None, use_cache=True, logits_to_keep=0, **kwargs):
        values = input_ids if input_ids is not None else inputs_embeds
        length = values.shape[1]
        chunk = self.config.prefill_chunk_size
        if self.training and torch.is_grad_enabled() and use_cache and (length > chunk or past_key_values is not None):
            raise ValueError('Chunked or continuation cached forward with use_cache=True is not supported when training with gradients enabled; pass use_cache=False.')
        if self.config.backend == "torch" and use_cache and length > chunk and isinstance(logits_to_keep, int):
            return_dict = kwargs.pop('return_dict', self.config.use_return_dict)
            cache = past_key_values if past_key_values is not None else self.cache_class(self.config)
            logits = []
            hidden = []
            first = max(0, length - logits_to_keep) if logits_to_keep else 0
            for start in range(0, length, chunk):
                stop = min(length, start + chunk)
                mask = None if attention_mask is None else attention_mask[..., :attention_mask.shape[-1] - length + stop]
                positions = None if position_ids is None else position_ids[..., start:stop]
                options = dict(kwargs)
                if options.get("cache_position") is not None:
                    options["cache_position"] = options["cache_position"][start:stop]
                output = super().forward(input_ids=None if input_ids is None else input_ids[:, start:stop],
                    attention_mask=mask, position_ids=positions, past_key_values=cache,
                    inputs_embeds=None if inputs_embeds is None else inputs_embeds[:, start:stop],
                    use_cache=True, return_dict=True, logits_to_keep=max(1, stop - max(start, first)), **options)
                if stop > first:
                    logits.append(output.logits)
                if output.hidden_states is not None:
                    hidden.append(output.hidden_states)
            output.logits = torch.cat(logits, dim=1)
            if hidden:
                output.hidden_states = tuple(torch.cat(parts, dim=1) for parts in zip(*hidden))
            return output if return_dict else output.to_tuple()
        return super().forward(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
            past_key_values=past_key_values, inputs_embeds=inputs_embeds, use_cache=use_cache,
            logits_to_keep=logits_to_keep, **kwargs)

    @classmethod
    def _supports_default_dynamic_cache(cls) -> bool:
        return False

class ParameterMatchedSidecarMLP(nn.Module):
    """Parallel parameter-matched SwiGLU sidecar with zero persistent KV state."""

    def __init__(self, base_mlp: nn.Module, config: EdgeRockConfig, target_extra_params: int):
        super().__init__()
        self.base_mlp = base_mlp
        hidden = int(config.hidden_size)
        if target_extra_params < hidden:
            raise ValueError(f"target_extra_params ({target_extra_params}) must be >= hidden_size ({hidden})")
        self.sidecar_norm = Qwen3_5RMSNorm(hidden, eps=config.rms_norm_eps)
        remaining = target_extra_params - hidden
        inter = remaining // (3 * hidden)
        self.inter = inter
        if inter > 0:
            self.sidecar_gate = nn.Linear(hidden, inter, bias=False)
            self.sidecar_up = nn.Linear(hidden, inter, bias=False)
            self.sidecar_down = nn.Linear(inter, hidden, bias=False)
            nn.init.normal_(self.sidecar_gate.weight, std=config.initializer_range)
            nn.init.normal_(self.sidecar_up.weight, std=config.initializer_range)
            nn.init.zeros_(self.sidecar_down.weight)
        else:
            self.sidecar_gate = None
            self.sidecar_up = None
            self.sidecar_down = None
        leftover = remaining - 3 * hidden * inter
        if leftover > 0:
            self.residual_pad = nn.Parameter(torch.zeros(leftover))
        else:
            self.register_parameter("residual_pad", None)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        out = self.base_mlp(hidden_states)
        if self.inter > 0:
            normed = self.sidecar_norm(hidden_states)
            side = self.sidecar_down(F.silu(self.sidecar_gate(normed)) * self.sidecar_up(normed))
            if self.residual_pad is not None:
                side = side + self.residual_pad.sum() * 0.0
            out = out + side
        return out


def _install_fixed_memory_modules(model: nn.Module) -> None:
    config = model.config
    if not is_fixed_memory_revision(config):
        raise ValueError('fixed-memory config revision is missing or unsupported')
    swa_layers = tuple((int(index) for index in config.fixed_memory_swa_layers))
    independent = config.fixed_memory_revision == INDEPENDENT_MEMORY_REVISION
    settings = config.get_memory_settings() if hasattr(config, 'get_memory_settings') else config.independent_memory
    default_target = int(settings.get('param_match_target_params', 0) or 0)
    targets = settings.get('param_match_target_by_layer', {})
    for index in swa_layers:
        layer = model.model.layers[index]
        source = layer.self_attn
        if type(source) is Qwen3_5Attention:
            layer.self_attn = Qwen3_5FixedWindowAttention.from_attention(source)
        elif not isinstance(source, Qwen3_5FixedWindowAttention):
            raise TypeError(f'layer {index} is not an original Qwen attention layer')
        spec = config.get_layer_memory_spec(index) if hasattr(config, 'get_layer_memory_spec') else None
        enabled = True if spec is None else bool(spec.enabled)
        if independent and enabled:
            layer.memory = IndependentGQAMemory(config, layer_idx=index).to(device=source.q_proj.weight.device, dtype=source.q_proj.weight.dtype)
            layer.memory._swa_attn_ref = weakref.ref(layer.self_attn)
        elif hasattr(layer, 'memory'):
            delattr(layer, 'memory')
        target_params = int(targets.get(str(index), default_target))
        if target_params > 0 and not hasattr(layer.mlp, 'sidecar_norm'):
            layer.mlp = ParameterMatchedSidecarMLP(layer.mlp, config, target_params).to(
                device=source.q_proj.weight.device, dtype=source.q_proj.weight.dtype
            )
    for index, layer_type in enumerate(config.layer_types):
        if layer_type != 'linear_attention':
            continue
        source = model.model.layers[index].linear_attn
        if type(source) is Qwen3_5GatedDeltaNet:
            source.__class__ = Qwen3_5SegmentAwareGatedDeltaNet
        elif not isinstance(source, Qwen3_5SegmentAwareGatedDeltaNet):
            raise TypeError(f'layer {index} is not an original Qwen GDN layer')
    for layer in model.model.layers:
        layer.__class__ = Qwen3_5FixedMemoryDecoderLayer
    if not isinstance(model.model, Qwen3_5FixedMemoryTextModel):
        model.model.__class__ = Qwen3_5FixedMemoryTextModel

def load_fixed_memory_causal_lm(pretrained_model_name_or_path: str | Any, **kwargs: Any) -> Qwen3_5FixedMemoryForCausalLM:
    config = kwargs.pop('config', None)
    if config is None:
        config = EdgeRockConfig.from_pretrained(pretrained_model_name_or_path, local_files_only=bool(kwargs.get('local_files_only', False)))
    if not is_fixed_memory_revision(config):
        raise ValueError('checkpoint is not an original-Qwen fixed-memory model')
    config.backend = kwargs.pop("backend", getattr(config, "backend", "torch"))
    layer_count = int(config.num_hidden_layers)
    swa_layers = tuple((int(index) for index in config.fixed_memory_swa_layers))
    if any((index < 0 or index >= layer_count for index in swa_layers)):
        raise ValueError('fixed-memory checkpoint topology is invalid')
    construction_types = ['linear_attention'] * layer_count
    for index in swa_layers:
        construction_types[index] = 'full_attention'
    config.layer_types = construction_types
    config.architectures = ['Qwen3_5FixedMemoryForCausalLM']
    return Qwen3_5FixedMemoryForCausalLM.from_pretrained(pretrained_model_name_or_path, config=config, **kwargs)

def load_model(path, **kwargs):
    model = load_fixed_memory_causal_lm(path, **kwargs)
    if model.config.backend == 'cuda':
        bind_native_qwen_gdn_kernels(model)
    return model

class EdgeRockModel(Qwen3_5FixedMemoryTextModel):
    config_class = EdgeRockConfig

    def __init__(self, config):
        super().__init__(config)
        _install_fixed_memory_modules(SimpleNamespace(config=config, model=self))


class EdgeRockForCausalLM(Qwen3_5FixedMemoryForCausalLM):
    config_class = EdgeRockConfig
