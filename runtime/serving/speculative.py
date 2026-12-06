from __future__ import annotations

from abc import ABC, abstractmethod
import copy
from dataclasses import dataclass, field
import json
from pathlib import Path
import time
from typing import Any, Callable, Sequence

import torch
from torch import Tensor

from modeling_edgerock import FixedMemoryHybridDynamicCache
from serving.prefix_cache import PrefixCacheKey, PrefixSnapshotCache, restore_hybrid_cache, snapshot_hybrid_cache


def audit_speculative_draft_support(model_or_path: Any) -> dict[str, Any]:
    """Audit whether native MTP draft weights and execution paths exist vs. external/N-gram proposers."""
    mtp_layers = 0
    mtp_keys: list[str] = []
    mtp_weights_present = False
    mtp_execution_supported = False

    if isinstance(model_or_path, (str, Path)):
        path = Path(model_or_path)
        cfg_file = path / "config.json" if path.is_dir() else path
        if cfg_file.exists():
            raw = json.loads(cfg_file.read_text())
            mtp_layers = int(raw.get("mtp_num_hidden_layers", raw.get("num_nextn_predict_layers", 0)) or 0)
        if path.is_dir():
            idx_file = path / "model.safetensors.index.json"
            if idx_file.exists():
                weight_map = json.loads(idx_file.read_text()).get("weight_map", {})
                mtp_keys = [k for k in weight_map if k.startswith("mtp.") or ".mtp." in k or "nextn" in k]
                if mtp_keys:
                    from safetensors import safe_open
                    try:
                        mtp_weights_present = True
                        for shard in {weight_map[k] for k in mtp_keys}:
                            with safe_open(str(path / shard), framework="pt", device="cpu") as weights:
                                for key in (k for k in mtp_keys if weight_map[k] == shard):
                                    shape = weights.get_slice(key).get_shape()
                                    mtp_weights_present &= bool(shape and all(dim > 0 for dim in shape))
                    except Exception:
                        mtp_weights_present = False
            elif (path / "model.safetensors").is_file():
                from safetensors import safe_open
                try:
                    with safe_open(str(path / "model.safetensors"), framework="pt", device="cpu") as weights:
                        mtp_keys = [k for k in weights.keys() if k.startswith("mtp.") or ".mtp." in k or "nextn" in k]
                        mtp_weights_present = bool(mtp_keys) and all(all(d > 0 for d in weights.get_slice(k).get_shape()) for k in mtp_keys)
                except Exception:
                    mtp_weights_present = False
    else:
        cfg = getattr(model_or_path, "config", model_or_path)
        mtp_layers = int(
            getattr(cfg, "mtp_num_hidden_layers", getattr(cfg, "num_nextn_predict_layers", 0)) or 0
        )
        if hasattr(model_or_path, "state_dict"):
            sd = model_or_path.state_dict()
            mtp_keys = [
                k
                for k in sd.keys()
                if k.startswith("mtp.") or ".mtp." in k or "nextn" in k
            ]
            mtp_weights_present = bool(mtp_keys) and all(sd[k].numel() > 0 for k in mtp_keys)
        # This runtime has no built-in MTP proposer/verification implementation.
        # Names or a forward_mtp attribute cannot establish that protocol.
        mtp_execution_supported = False

    usable_builtin_mtp = bool(mtp_layers > 0 and mtp_weights_present and mtp_execution_supported)
    supported_proposers = ["ngram_prompt_lookup", "external_draft_model"]
    if usable_builtin_mtp:
        supported_proposers.append("builtin_mtp")

    return {
        "mtp_config_declared": bool(mtp_layers > 0),
        "mtp_num_hidden_layers": int(mtp_layers),
        "mtp_index_keys_present": bool(len(mtp_keys) > 0),
        "mtp_weights_present": mtp_weights_present,
        "mtp_execution_supported": mtp_execution_supported,
        "mtp_weight_keys": sorted(mtp_keys),
        "usable_builtin_mtp": usable_builtin_mtp,
        "supported_proposers": supported_proposers,
        "mtp_structure_verified": False,
        "mtp_execution_note": "No built-in MTP proposer is implemented; use an external draft or n-gram lookup.",
    }


def _apply_presence_penalty(logits: Tensor, generated_tokens: Sequence[int], presence_penalty: float) -> Tensor:
    if not presence_penalty or not generated_tokens:
        return logits
    out = logits.clone().float()
    unique_toks = [int(t) for t in set(generated_tokens) if 0 <= int(t) < out.numel()]
    if unique_toks:
        out[unique_toks] -= float(presence_penalty)
    return out


def _filter_sampling_probs(
    logits: Tensor,
    *,
    temperature: float,
    top_k: int = 0,
    top_p: float = 1.0,
) -> Tensor:
    row = logits.detach().float().reshape(-1)
    if temperature <= 0.0 or top_k == 1:
        out = torch.zeros_like(row)
        out[int(row.argmax(-1).item())] = 1.0
        return out
    scaled = row / float(temperature)
    if top_k is not None and int(top_k) > 0 and int(top_k) < scaled.numel():
        k_val = int(top_k)
        topk_vals, _ = torch.topk(scaled, k_val)
        cutoff = topk_vals[-1]
        scaled = torch.where(scaled < cutoff, torch.full_like(scaled, -float("inf")), scaled)
    probs = torch.softmax(scaled, dim=-1)
    if top_p is not None and 0.0 < float(top_p) < 1.0:
        sorted_probs, sorted_indices = torch.sort(probs, descending=True)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        remove_sorted = (cum_probs - sorted_probs) >= float(top_p)
        remove_sorted[0] = False
        keep = torch.ones_like(probs, dtype=torch.bool)
        keep.scatter_(0, sorted_indices, ~remove_sorted)
        probs = torch.where(keep, probs, torch.zeros_like(probs))
        total = probs.sum()
        if total > 0:
            probs = probs / total
    return probs


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _generation_positions(prompt_ids: Tensor, attention_mask: Tensor | None, position_ids: Tensor | None) -> tuple[Tensor, Tensor]:
    """Text continuation advances every supplied RoPE axis by one per token.

    Pixel/video input is outside this text decoder's contract. Explicit MRoPE
    coordinates are supported for a precomputed text prefix with this additive
    continuation rule; callers needing another rule must use their own loop.
    """
    if prompt_ids.ndim != 2 or prompt_ids.shape[0] != 1 or prompt_ids.shape[1] == 0:
        raise ValueError("Generation requires non-empty prompt_ids of shape [1, T]")
    if attention_mask is not None:
        if attention_mask.shape != prompt_ids.shape or not bool(attention_mask[0, -1]):
            raise ValueError("attention_mask must match prompt_ids and end in a valid token (left padding supported)")
    if position_ids is None:
        position_ids = (attention_mask.long().cumsum(-1) - 1).clamp_min(0) if attention_mask is not None else torch.arange(prompt_ids.shape[1], device=prompt_ids.device).view(1, -1)
    if not (position_ids.shape == prompt_ids.shape or (position_ids.ndim == 3 and position_ids.shape[0] in (3, 4) and position_ids.shape[1:] == prompt_ids.shape)):
        raise ValueError("position_ids must be [1, T], [3, 1, T], or [4, 1, T]")
    if position_ids.is_floating_point():
        raise ValueError("position_ids must contain integer coordinates")
    positions = position_ids.to(device=prompt_ids.device, dtype=torch.long)
    return positions, positions[..., -1:] + 1


def _position_span(next_position: Tensor, count: int) -> Tensor:
    return next_position + torch.arange(count, device=next_position.device)


def _sample(logits: Tensor, generated: Sequence[int], presence_penalty: float, temperature: float, top_k: int, top_p: float, rng: torch.Generator) -> int:
    adjusted = _apply_presence_penalty(logits, generated, presence_penalty)
    if temperature <= 0 or top_k == 1:
        return int(adjusted.argmax().item())
    probs = _filter_sampling_probs(adjusted, temperature=temperature, top_k=top_k, top_p=top_p).cpu()
    return int(torch.multinomial(probs, 1, generator=rng).item())


def _managed_tensor_bytes(value: Any, seen: set | None = None) -> int:
    """Unique backing-storage bytes, not allocator or kernel temporary memory."""
    if seen is None:
        seen = set()
    if isinstance(value, Tensor):
        storage = value.untyped_storage()
        key = (str(value.device), storage.data_ptr())
        if key in seen:
            return 0
        seen.add(key)
        return storage.nbytes()
    if isinstance(value, dict):
        return sum(_managed_tensor_bytes(v, seen) for v in value.values())
    if isinstance(value, (list, tuple)):
        return sum(_managed_tensor_bytes(v, seen) for v in value)
    if isinstance(value, (str, int, float, bool, type(None), torch.nn.Module)):
        return 0
    if hasattr(value, "__dict__"):
        return _managed_tensor_bytes(vars(value), seen)
    return 0


@torch.no_grad()
def ordinary_generate(model: Any, prompt_ids: Tensor, *, attention_mask: Tensor | None = None, position_ids: Tensor | None = None,
                      max_new_tokens: int = 16, temperature: float = 0.0, top_k: int = 0, top_p: float = 1.0,
                      presence_penalty: float = 0.0, eos_token_ids: Sequence[int] = (), seed: int = 20260923,
                      prefix_cache: PrefixSnapshotCache | None = None, on_tokens: Callable | None = None,
                      stop_condition: Callable | None = None, sampling_vocab_size: int | None = None) -> dict[str, Any]:
    """Single-request reference generation, also used for measured comparisons."""
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be nonnegative")
    _synchronize(prompt_ids.device)
    started = time.perf_counter()
    positions, next_position = _generation_positions(prompt_ids, attention_mask, position_ids)
    vocab = int(sampling_vocab_size or model.config.vocab_size)
    if not 0 < vocab <= model.config.vocab_size:
        raise ValueError("sampling_vocab_size must be within the model vocabulary")
    device = prompt_ids.device
    rng = torch.Generator(device="cpu").manual_seed(int(seed))
    if prefix_cache is not None:
        pref = prefix_cache.prefill_with_cache(model, prompt_ids, attention_mask=attention_mask, position_ids=positions)
        cache, last_logits = pref['cache'], pref['last_logits'].detach().clone()
        hit = bool(pref['cache_hit'])
    else:
        out = model(input_ids=prompt_ids, attention_mask=attention_mask, position_ids=positions, use_cache=True)
        cache, last_logits = out.past_key_values, out.logits[:, -1:].detach().clone()
        del out
        hit = False
    _synchronize(device)
    prefill_seconds = time.perf_counter() - started
    generated = []
    reason = "length"
    first_token_seconds = None
    eos = set(eos_token_ids)
    for _ in range(max_new_tokens):
        token = _sample(last_logits[0, -1, :vocab], generated, presence_penalty, temperature, top_k, top_p, rng)
        generated.append(token)
        if first_token_seconds is None:
            first_token_seconds = time.perf_counter() - started
        stopped = stop_condition is not None and stop_condition(generated)
        if token in eos:
            reason = "eos"
        elif stopped:
            reason = "mechanical_repetition"
        else:
            out = model(input_ids=torch.tensor([[token]], device=device), position_ids=next_position, past_key_values=cache, use_cache=True)
            last_logits = out.logits[:, -1:].detach().clone()
            next_position = next_position + 1
            del out
        if on_tokens is not None:
            on_tokens([token])
        if token in eos or stopped:
            break
    _synchronize(device)
    wall = time.perf_counter() - started
    return dict(tokens=generated, cache=cache, last_logits=last_logits, next_position_ids=next_position,
                stop_reason=reason, cache_hit=hit, prefill_seconds=prefill_seconds, generation_wall_seconds=wall,
                decode_wall_seconds=wall-prefill_seconds, time_to_first_token_seconds=first_token_seconds)


class DraftProposer(ABC):
    @abstractmethod
    def reset(self, prompt_ids: Tensor) -> None:
        pass

    @abstractmethod
    def propose(
        self,
        token_history: list[int],
        k: int,
        temperature: float,
        top_k: int,
        top_p: float,
        rng: torch.Generator,
        presence_penalty: float = 0.0,
    ) -> tuple[list[int], Tensor]:
        pass


class NGramPromptLookupProposer(DraftProposer):
    """Zero-parameter deterministic n-gram prompt/history lookup proposer."""

    def __init__(self, ngram_n: int = 3, vocab_size: int | None = None) -> None:
        self.ngram_n = max(1, int(ngram_n))
        self.vocab_size = vocab_size

    def reset(self, prompt_ids: Tensor) -> None:
        pass

    def propose(
        self,
        token_history: list[int],
        k: int,
        temperature: float,
        top_k: int,
        top_p: float,
        rng: torch.Generator,
        presence_penalty: float = 0.0,
    ) -> tuple[list[int], Tensor]:
        vocab = int(self.vocab_size or max(max(token_history, default=0) + 1, 64))
        history = list(token_history)
        draft_tokens: list[int] = []
        draft_probs: list[Tensor] = []

        for _ in range(k):
            chosen: int | None = None
            max_n = min(self.ngram_n, len(history) - 1)
            for n in range(max_n, 0, -1):
                pattern = history[-n:]
                for pos in range(len(history) - n - 1, -1, -1):
                    if history[pos : pos + n] == pattern:
                        chosen = int(history[pos + n])
                        break
                if chosen is not None:
                    break
            if chosen is None:
                chosen = int(history[-1]) if history else 0
            if not 0 <= chosen < vocab:
                chosen = 0
            draft_tokens.append(chosen)
            history.append(chosen)
            one_hot = torch.zeros(vocab, dtype=torch.float32)
            if 0 <= chosen < vocab:
                one_hot[chosen] = 1.0
            else:
                one_hot[0] = 1.0
            draft_probs.append(one_hot)

        return draft_tokens, torch.stack(draft_probs, dim=0)


class ModelDraftProposer(DraftProposer):
    """Causal LM draft proposer maintaining an incremental hybrid state cache."""

    def __init__(self, draft_model: Any) -> None:
        self.draft_model = draft_model
        self.prefill_calls: int = 0
        self._draft_cache: FixedMemoryHybridDynamicCache | None = None
        self._synced_tokens: list[int] = []
        self._last_logits: Tensor | None = None
        self._prompt_len: int = 0
        self._next_position: Tensor | None = None
        self.workspace_peak_bytes: int = 0
        self.sampling_vocab_size: int | None = None

    def reset(self, prompt_ids: Tensor, *, attention_mask: Tensor | None = None, position_ids: Tensor | None = None) -> None:
        device = next(self.draft_model.parameters()).device
        position_ids, next_position = _generation_positions(prompt_ids, attention_mask, position_ids)
        self._next_position = next_position.to(device)
        self.workspace_peak_bytes = 0
        self._draft_cache = FixedMemoryHybridDynamicCache(self.draft_model.config)
        with torch.no_grad():
            out = self.draft_model(
                input_ids=prompt_ids.to(device=device),
                attention_mask=attention_mask.to(device) if attention_mask is not None else None,
                position_ids=position_ids.to(device),
                past_key_values=self._draft_cache,
                use_cache=True,
            )
            self._last_logits = out.logits[0, -1].detach().clone()
            self._synced_tokens = [int(t) for t in prompt_ids[0].tolist()]
            self._prompt_len = len(self._synced_tokens)
            self.prefill_calls += 1

    def propose(
        self,
        token_history: list[int],
        k: int,
        temperature: float,
        top_k: int,
        top_p: float,
        rng: torch.Generator,
        presence_penalty: float = 0.0,
    ) -> tuple[list[int], Tensor]:
        device = next(self.draft_model.parameters()).device
        param_dtype = next(self.draft_model.parameters()).dtype
        with torch.no_grad():
            if (
                self._draft_cache is None
                or self._last_logits is None
                or len(token_history) < len(self._synced_tokens)
                or token_history[: len(self._synced_tokens)] != self._synced_tokens
            ):
                raise ValueError("Draft history diverged; call reset with the new prompt and position context")
            elif len(token_history) > len(self._synced_tokens):
                delta = token_history[len(self._synced_tokens) :]
                for tok in delta:
                    tok_t = torch.tensor([[int(tok)]], dtype=torch.long, device=device)
                    out = self.draft_model(input_ids=tok_t, position_ids=self._next_position, past_key_values=self._draft_cache, use_cache=True)
                    self._next_position = self._next_position + 1
                    self._last_logits = out.logits[0, -1].detach().clone()
                self._synced_tokens = list(token_history)

            # Snapshot the synced draft cache before stepping k draft tokens
            dummy_key = PrefixCacheKey(tokens=tuple(self._synced_tokens), digest="draft-sync")
            snap = snapshot_hybrid_cache(
                self._draft_cache,
                key=dummy_key,
                seq_len=len(self._synced_tokens),
                storage_device=device,
            )
            step_cache = restore_hybrid_cache(
                snap,
                self.draft_model.config,
                device=device,
                dtype=param_dtype,
            )

            logits = self._last_logits.clone()
            draft_position = self._next_position.clone()
            local_history = list(token_history)
            draft_tokens: list[int] = []
            draft_probs: list[Tensor] = []
            for step in range(k):
                gen_so_far = local_history[self._prompt_len :]
                penalized_logits = _apply_presence_penalty(logits[:self.sampling_vocab_size], gen_so_far, presence_penalty)
                probs = _filter_sampling_probs(
                    penalized_logits,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                )
                probs_cpu = probs.cpu()
                if temperature <= 0.0 or top_k == 1:
                    tok = int(probs_cpu.argmax(-1).item())
                else:
                    tok = int(torch.multinomial(probs_cpu, num_samples=1, generator=rng).item())
                draft_tokens.append(tok)
                draft_probs.append(probs_cpu)
                local_history.append(tok)
                if step + 1 < k:
                    tok_tensor = torch.tensor([[tok]], dtype=torch.long, device=device)
                    out = self.draft_model(input_ids=tok_tensor, position_ids=draft_position, past_key_values=step_cache, use_cache=True)
                    draft_position = draft_position + 1
                    logits = out.logits[0, -1].detach().clone()
                    del out
                self.workspace_peak_bytes = max(self.workspace_peak_bytes, _managed_tensor_bytes((snap, step_cache, logits, draft_probs, probs)))
        return draft_tokens, torch.stack(draft_probs, dim=0)


@dataclass
class SpeculativeMetrics:
    total_steps: int = 0
    proposed_draft_tokens: int = 0
    evaluated_draft_tokens: int = 0
    drafted_tokens: int = 0
    accepted_tokens: int = 0
    emitted_tokens: int = 0
    fast_commits: int = 0
    acceptance_rate: float = 0.0
    proposal_acceptance_rate: float = 0.0
    mean_emitted_tokens: float = 0.0
    draft_seconds: float = 0.0
    verify_seconds: float = 0.0
    snapshot_restore_seconds: float = 0.0
    replay_seconds: float = 0.0
    acceptance_seconds: float = 0.0
    overhead_seconds: float = 0.0
    prefill_seconds: float = 0.0
    generation_wall_seconds: float = 0.0
    decode_wall_seconds: float = 0.0
    time_to_first_token_seconds: float | None = None
    baseline_measured: bool = False
    ordinary_generation_seconds: float | None = None
    ordinary_emitted_tokens: int = 0
    ordinary_cache_hit: bool | None = None
    ordinary_per_token_seconds: float = 0.0
    net_speedup_inequality_lhs: float = 0.0
    net_speedup_inequality_rhs: float = 0.0
    net_speedup_achieved: bool | None = None
    workspace_bytes: int = 0
    workspace_components: dict[str, int] = field(default_factory=dict)
    workspace_measurement: str = "managed_tensor_storage_estimate_excludes_kernel_temporaries_and_allocator_overhead"
    cuda_peak_increment_bytes: int | None = None
    uniform_draws: list[float] = field(default_factory=list)


class TransactionalSpeculativeDecoder:
    """Transactional speculative decoder with exact GDN + SWA + RMA rollback across commit boundaries."""

    def __init__(
        self,
        target_model: Any,
        proposer: DraftProposer,
        *,
        draft_k: int = 4,
    ) -> None:
        self.target_model = target_model
        self.proposer = proposer
        self.draft_k = max(1, int(draft_k))

    def generate(
        self,
        prompt_ids: Tensor,
        *,
        attention_mask: Tensor | None = None,
        position_ids: Tensor | None = None,
        max_new_tokens: int = 16,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        presence_penalty: float = 0.0,
        eos_token_ids: Sequence[int] = (),
        seed: int = 20260923,
        prefix_cache: PrefixSnapshotCache | None = None,
        measure_baseline: bool = False,
        on_tokens: Callable | None = None,
        stop_condition: Callable | None = None,
        sampling_vocab_size: int | None = None,
    ) -> dict[str, Any]:
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens must be nonnegative")
        _synchronize(prompt_ids.device)
        generation_started = time.perf_counter()
        position_ids, next_position = _generation_positions(prompt_ids, attention_mask, position_ids)
        baseline_prefix_cache = None
        if measure_baseline and prefix_cache is not None:
            # Preserve precisely the pre-request hit/miss population. Restores
            # clone immutable snapshots, so sharing their payload is safe.
            baseline_prefix_cache = copy.copy(prefix_cache)
            baseline_prefix_cache._store = prefix_cache._store.copy()
        device = prompt_ids.device
        param_dtype = next(self.target_model.parameters()).dtype
        vocab = int(sampling_vocab_size or self.target_model.config.vocab_size)
        if not 0 < vocab <= self.target_model.config.vocab_size:
            raise ValueError("sampling_vocab_size must be within the model vocabulary")
        eos_set = {int(e) for e in eos_token_ids}
        if isinstance(self.proposer, NGramPromptLookupProposer):
            self.proposer.vocab_size = vocab
        if isinstance(self.proposer, ModelDraftProposer):
            self.proposer.sampling_vocab_size = vocab

        def _sync() -> None:
            _synchronize(device)
            if isinstance(self.proposer, ModelDraftProposer):
                draft_device = next(self.proposer.draft_model.parameters()).device
                if draft_device != device:
                    _synchronize(draft_device)

        _sync()
        memory_start = None
        if device.type == "cuda":
            memory_start = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
        if isinstance(self.proposer, ModelDraftProposer):
            self.proposer.reset(prompt_ids, attention_mask=attention_mask, position_ids=position_ids)
        else:
            self.proposer.reset(prompt_ids)
        rng = torch.Generator(device="cpu")
        rng.manual_seed(int(seed))

        metrics = SpeculativeMetrics()
        cache = FixedMemoryHybridDynamicCache(self.target_model.config)

        def account_workspace(**objects: Any) -> None:
            seen: set = set()
            objects['draft_persistent_state'] = getattr(self.proposer, '_draft_cache', None)
            components = {name: _managed_tensor_bytes(value, seen) for name, value in objects.items()}
            components['draft_temporary_peak'] = getattr(self.proposer, 'workspace_peak_bytes', 0)
            total = sum(components.values())
            if total > metrics.workspace_bytes:
                metrics.workspace_bytes = total
                metrics.workspace_components = components

        with torch.no_grad():
            if prefix_cache is not None:
                pref = prefix_cache.prefill_with_cache(self.target_model, prompt_ids, attention_mask=attention_mask, position_ids=position_ids)
                cache, last_logits = pref['cache'], pref['last_logits'].detach().clone()
                cache_hit = bool(pref['cache_hit'])
                del pref
            else:
                out = self.target_model(input_ids=prompt_ids, attention_mask=attention_mask, position_ids=position_ids, past_key_values=cache, use_cache=True)
                last_logits = out.logits[:, -1:].detach().clone()
                cache_hit = False
                del out
            _sync()
            metrics.prefill_seconds = time.perf_counter() - generation_started
            decode_started = time.perf_counter()

            prompt_len = int(prompt_ids.shape[1])
            token_history: list[int] = [int(t) for t in prompt_ids[0].tolist()]
            generated: list[int] = []
            stopped_on_eos = False
            stopped_by_condition = False

            while len(generated) < max_new_tokens and not stopped_on_eos and not stopped_by_condition:
                raw_t_logits_i = t_logits_i = raw_bonus_logits = bonus_logits = None
                p_i = q_i = p_bonus = residual = None
                rem = max_new_tokens - len(generated)
                k = min(self.draft_k, rem)
                metrics.total_steps += 1
                metrics.proposed_draft_tokens += k
                metrics.drafted_tokens = metrics.proposed_draft_tokens

                # 1. Transactional snapshot of confirmed state S_t
                _sync()
                t_snap0 = time.perf_counter()
                dummy_key = PrefixCacheKey(tokens=tuple(token_history), digest=f"spec-{metrics.total_steps}")
                ckpt = snapshot_hybrid_cache(
                    cache,
                    key=dummy_key,
                    seq_len=len(token_history),
                    storage_device=device,
                    last_logits=last_logits,
                    next_position_ids=next_position,
                )
                verify_cache = restore_hybrid_cache(
                    ckpt,
                    self.target_model.config,
                    device=device,
                    dtype=param_dtype,
                )
                _sync()
                metrics.snapshot_restore_seconds += time.perf_counter() - t_snap0
                account_workspace(checkpoint=ckpt, verification_cache=verify_cache)

                # 2. Draft K tokens and their distributions q_1..q_K
                _sync()
                t_draft0 = time.perf_counter()
                if isinstance(self.proposer, (ModelDraftProposer, NGramPromptLookupProposer)):
                    draft_tokens, draft_probs = self.proposer.propose(
                        token_history,
                        k,
                        temperature=temperature,
                        top_k=top_k,
                        top_p=top_p,
                        rng=rng,
                        presence_penalty=presence_penalty,
                    )
                else:
                    draft_tokens, draft_probs = self.proposer.propose(
                        token_history,
                        k,
                        temperature=temperature,
                        top_k=top_k,
                        top_p=top_p,
                        rng=rng,
                    )
                _sync()
                metrics.draft_seconds += time.perf_counter() - t_draft0
                if len(draft_tokens) != k or tuple(draft_probs.shape) != (k, vocab):
                    raise ValueError("Draft proposer must return K tokens and probabilities of shape [K, sampling_vocab_size]")

                # 3. Verify draft sequence causally on isolated verify_cache
                _sync()
                t_ver0 = time.perf_counter()
                draft_tensor = torch.tensor([draft_tokens], dtype=torch.long, device=device)
                verify_out = self.target_model(
                    input_ids=draft_tensor,
                    position_ids=_position_span(next_position, k),
                    past_key_values=verify_cache,
                    use_cache=True,
                )
                _sync()
                metrics.verify_seconds += time.perf_counter() - t_ver0
                verify_logits = verify_out.logits
                del verify_out

                t_accept0 = time.perf_counter()
                step_emitted: list[int] = []
                accepted_in_step = 0
                evaluated_in_step = 0
                all_accepted = True

                for i in range(k):
                    evaluated_in_step += 1
                    raw_t_logits_i = last_logits[0, 0, :vocab] if i == 0 else verify_logits[0, i - 1, :vocab]
                    gen_prefix_i = generated + step_emitted
                    t_logits_i = _apply_presence_penalty(raw_t_logits_i, gen_prefix_i, presence_penalty)
                    cand_tok = int(draft_tokens[i])
                    if temperature <= 0.0 or top_k == 1:
                        target_tok = int(t_logits_i.argmax(-1).item())
                        if cand_tok == target_tok:
                            accepted_in_step += 1
                            step_emitted.append(cand_tok)
                            if cand_tok in eos_set:
                                stopped_on_eos = True
                                all_accepted = False
                                break
                        else:
                            all_accepted = False
                            step_emitted.append(target_tok)
                            if target_tok in eos_set:
                                stopped_on_eos = True
                            break
                    else:
                        p_i = _filter_sampling_probs(
                            t_logits_i,
                            temperature=temperature,
                            top_k=top_k,
                            top_p=top_p,
                        ).cpu()
                        q_i = draft_probs[i].cpu()
                        u = float(torch.rand(1, generator=rng).item())
                        metrics.uniform_draws.append(u)
                        p_val = float(p_i[cand_tok].item())
                        q_val = float(q_i[cand_tok].item())
                        accept_prob = 1.0 if q_val <= 0.0 and p_val > 0.0 else min(1.0, p_val / max(q_val, 1e-12))
                        if u < accept_prob:
                            accepted_in_step += 1
                            step_emitted.append(cand_tok)
                            if cand_tok in eos_set:
                                stopped_on_eos = True
                                all_accepted = False
                                break
                        else:
                            all_accepted = False
                            residual = torch.clamp(p_i - q_i, min=0.0)
                            res_sum = float(residual.sum().item())
                            if res_sum > 1e-12:
                                residual = residual / res_sum
                            else:
                                residual = p_i
                            corr_tok = int(torch.multinomial(residual, num_samples=1, generator=rng).item())
                            step_emitted.append(corr_tok)
                            if corr_tok in eos_set:
                                stopped_on_eos = True
                            break

                # Bonus token if all k draft tokens were accepted and budget remains
                if all_accepted and not stopped_on_eos and len(step_emitted) < rem:
                    raw_bonus_logits = verify_logits[0, k - 1, :vocab]
                    bonus_logits = _apply_presence_penalty(raw_bonus_logits, generated + step_emitted, presence_penalty)
                    if temperature <= 0.0 or top_k == 1:
                        bonus_tok = int(bonus_logits.argmax(-1).item())
                    else:
                        p_bonus = _filter_sampling_probs(
                            bonus_logits,
                            temperature=temperature,
                            top_k=top_k,
                            top_p=top_p,
                        ).cpu()
                        bonus_tok = int(torch.multinomial(p_bonus, num_samples=1, generator=rng).item())
                    step_emitted.append(bonus_tok)
                    if bonus_tok in eos_set:
                        stopped_on_eos = True

                if stop_condition is not None:
                    for emitted_count in range(1, len(step_emitted) + 1):
                        if stop_condition(generated + step_emitted[:emitted_count]):
                            step_emitted = step_emitted[:emitted_count]
                            stopped_by_condition = True
                            stopped_on_eos = step_emitted[-1] in eos_set
                            accepted_in_step = min(accepted_in_step, emitted_count)
                            all_accepted = False
                            break
                if metrics.time_to_first_token_seconds is None:
                    metrics.time_to_first_token_seconds = time.perf_counter() - generation_started
                _sync()
                metrics.acceptance_seconds += time.perf_counter() - t_accept0
                account_workspace(checkpoint=ckpt, verification_cache=verify_cache, verification_logits=verify_logits, draft_probabilities=draft_probs,
                                  sampling_probabilities=(p_i, q_i, p_bonus, t_logits_i, bonus_logits), residual=residual, draft_ids=draft_tensor)

                metrics.evaluated_draft_tokens += evaluated_in_step
                metrics.accepted_tokens += accepted_in_step
                metrics.emitted_tokens += len(step_emitted)

                # 4. State commit: Fast-commit path when all K draft tokens are accepted; rollback + replay otherwise
                _sync()
                t_rep0 = time.perf_counter()
                if all_accepted and not stopped_on_eos:
                    metrics.fast_commits += 1
                    cache = verify_cache
                    for idx_e, tok in enumerate(step_emitted):
                        generated.append(tok)
                        token_history.append(tok)
                    if len(step_emitted) > k:
                        bonus_t = torch.tensor([[step_emitted[-1]]], dtype=torch.long, device=device)
                        step_out = self.target_model(
                            input_ids=bonus_t,
                            position_ids=next_position + k,
                            past_key_values=cache,
                            use_cache=True,
                        )
                        last_logits = step_out.logits[:, -1:].detach().clone()
                        del step_out
                    else:
                        last_logits = verify_logits[:, -1:].detach().clone()
                    next_position = next_position + len(step_emitted)
                else:
                    restored_cache = restore_hybrid_cache(
                        ckpt,
                        self.target_model.config,
                        device=device,
                        dtype=param_dtype,
                    )
                    account_workspace(checkpoint=ckpt, verification_cache=verify_cache, verification_logits=verify_logits,
                                      draft_probabilities=draft_probs, restoring_cache=restored_cache)
                    cache = restored_cache
                    del restored_cache
                    next_position = ckpt.next_position_ids.to(device).clone()
                    for idx_e, tok in enumerate(step_emitted):
                        generated.append(tok)
                        token_history.append(tok)
                        if (tok in eos_set or stopped_by_condition) and idx_e == len(step_emitted) - 1:
                            break
                        tok_tensor = torch.tensor([[tok]], dtype=torch.long, device=device)
                        step_out = self.target_model(
                            input_ids=tok_tensor,
                            position_ids=next_position,
                            past_key_values=cache,
                            use_cache=True,
                        )
                        last_logits = step_out.logits[:, -1:].detach().clone()
                        next_position = next_position + 1
                        del step_out
                _sync()
                metrics.replay_seconds += time.perf_counter() - t_rep0
                if on_tokens is not None:
                    on_tokens(step_emitted)
                del ckpt, verify_cache, verify_logits, draft_probs
                raw_t_logits_i = t_logits_i = raw_bonus_logits = bonus_logits = None
                p_i = q_i = p_bonus = residual = None

            _sync()
            metrics.decode_wall_seconds = time.perf_counter() - decode_started
            metrics.generation_wall_seconds = time.perf_counter() - generation_started
            if memory_start is not None:
                metrics.cuda_peak_increment_bytes = max(0, torch.cuda.max_memory_allocated(device) - memory_start)

        steps = max(1, metrics.total_steps)
        metrics.acceptance_rate = float(metrics.accepted_tokens) / max(1, metrics.evaluated_draft_tokens)
        metrics.proposal_acceptance_rate = float(metrics.accepted_tokens) / max(1, metrics.proposed_draft_tokens)
        metrics.mean_emitted_tokens = float(metrics.emitted_tokens) / steps
        measured_parts = (
            metrics.draft_seconds
            + metrics.verify_seconds
            + metrics.snapshot_restore_seconds
            + metrics.replay_seconds
            + metrics.acceptance_seconds
        )
        metrics.overhead_seconds = max(0.0, metrics.decode_wall_seconds - measured_parts)
        metrics.net_speedup_inequality_lhs = metrics.decode_wall_seconds / steps
        if measure_baseline:
            baseline = ordinary_generate(self.target_model, prompt_ids, attention_mask=attention_mask, position_ids=position_ids,
                max_new_tokens=max_new_tokens, temperature=temperature, top_k=top_k, top_p=top_p,
                presence_penalty=presence_penalty, eos_token_ids=eos_token_ids, seed=seed, stop_condition=stop_condition,
                prefix_cache=baseline_prefix_cache, sampling_vocab_size=vocab)
            metrics.baseline_measured = True
            metrics.ordinary_generation_seconds = baseline['generation_wall_seconds']
            metrics.ordinary_emitted_tokens = len(baseline['tokens'])
            metrics.ordinary_cache_hit = bool(baseline['cache_hit'])
            metrics.ordinary_per_token_seconds = baseline['decode_wall_seconds'] / max(1, len(baseline['tokens']))
            metrics.net_speedup_inequality_rhs = metrics.mean_emitted_tokens * metrics.ordinary_per_token_seconds
            # Full generation includes proposer setup, prefill, probability work,
            # callbacks and management. This is a single run comparison, not a
            # statistically controlled throughput benchmark.
            if metrics.ordinary_emitted_tokens == metrics.emitted_tokens and metrics.emitted_tokens > 0:
                metrics.net_speedup_achieved = metrics.generation_wall_seconds < metrics.ordinary_generation_seconds

        return {
            "tokens": generated,
            "cache": cache,
            "last_logits": last_logits,
            "metrics": metrics,
            "next_position_ids": next_position,
            "cache_hit": cache_hit,
            "stop_reason": "eos" if stopped_on_eos else "mechanical_repetition" if stopped_by_condition else "length",
        }
