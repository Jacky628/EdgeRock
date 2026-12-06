from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import hashlib
import json
import math
import time
import uuid
import weakref
from typing import Any, Sequence

import torch
from torch import Tensor

from modeling_edgerock import (
    FixedMemoryHybridDynamicCache,
    FixedMemoryLinearAttentionLayer,
    FixedMemorySlidingWindowLayer,
    IndependentMemoryState,
)


def _tensor_nbytes(value: Any) -> int:
    if value is None:
        return 0
    if isinstance(value, Tensor):
        return int(value.numel() * value.element_size())
    if isinstance(value, dict):
        return sum(_tensor_nbytes(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return sum(_tensor_nbytes(v) for v in value)
    return 0


def _clone_state_tree(value: Any, *, device: torch.device | str | None = None, dtype: torch.dtype | None = None) -> Any:
    if value is None:
        return None
    if isinstance(value, Tensor):
        target_dtype = dtype if (dtype is not None and value.is_floating_point()) else value.dtype
        target_device = value.device if device is None else torch.device(device)
        return value.detach().to(device=target_device, dtype=target_dtype).clone()
    if isinstance(value, dict):
        return {k: _clone_state_tree(v, device=device, dtype=dtype) for k, v in value.items()}
    if isinstance(value, list):
        return [_clone_state_tree(v, device=device, dtype=dtype) for v in value]
    if isinstance(value, tuple):
        return tuple(_clone_state_tree(v, device=device, dtype=dtype) for v in value)
    return value


def _build_capacity_signature(config: Any) -> str:
    if config is None:
        return "default"
    text_cfg = config.get_text_config(decoder=True) if hasattr(config, "get_text_config") else config
    swa_layers = tuple(int(i) for i in getattr(text_cfg, "fixed_memory_swa_layers", ()))
    specs = []
    for idx in swa_layers:
        if hasattr(text_cfg, "get_layer_memory_spec"):
            sp = text_cfg.get_layer_memory_spec(idx)
            specs.append((idx, int(sp.window), int(sp.capacity), int(sp.max_commit_chunk), bool(sp.enabled), bool(sp.two_hop)))
        else:
            win = int(getattr(text_cfg, "fixed_memory_swa_window", 1024))
            mem = getattr(text_cfg, "independent_memory", {}) or {}
            specs.append((idx, win, int(mem.get("capacity", 1024)), int(mem.get("max_commit_chunk", 256)), True, False))
    return json.dumps(specs, separators=(",", ":"))


def _build_dtype_signature(config: Any, runtime_dtype: str | torch.dtype | None = None) -> str:
    if config is None and runtime_dtype is None:
        return "default"
    text_cfg = config.get_text_config(decoder=True) if hasattr(config, "get_text_config") else config
    gdn_storage = str(getattr(text_cfg, "gdn_recurrent_state_storage", "fp32")) if text_cfg is not None else "fp32"
    if runtime_dtype is not None:
        model_dtype = str(runtime_dtype).removeprefix("torch.")
    elif text_cfg is not None:
        model_dtype = str(getattr(text_cfg, "dtype", getattr(text_cfg, "torch_dtype", "float32"))).removeprefix("torch.")
    else:
        model_dtype = "float32"
    return f"{model_dtype}:{gdn_storage}"


_MODEL_NAMESPACES: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def invalidate_model_prefix_cache(model: Any) -> None:
    """Advance the namespace after untracked mutations, e.g. writes through ``.data``.

    Ordinary in-place tensor updates, parameter replacement, load_state_dict and
    dtype changes are detected automatically. Callers modifying tensors outside
    PyTorch's version tracking must call this before their next cache lookup.
    Snapshots are intentionally process-local and never shared across models.
    """
    _MODEL_NAMESPACES[model] = uuid.uuid4().hex


def _build_model_signature(model: Any) -> str:
    if model is None or not hasattr(model, "named_parameters"):
        return ""
    if model not in _MODEL_NAMESPACES:
        invalidate_model_prefix_cache(model)
    hasher = hashlib.sha256()
    hasher.update(_MODEL_NAMESPACES[model].encode())
    for name, tensor in (*model.named_parameters(), *model.named_buffers()):
        try:
            version = tensor._version
        except RuntimeError as error:
            raise ValueError("Prefix caching requires version-tracked model tensors; load the model outside inference_mode") from error
        metadata = (name, id(tensor), tensor.data_ptr(), version, str(tensor.dtype), str(tensor.device), tuple(tensor.shape))
        hasher.update(repr(metadata).encode())
    config = getattr(model, 'config', None)
    config_value = config.to_dict() if hasattr(config, 'to_dict') else repr(config)
    adapters = getattr(model, 'active_adapters', getattr(model, 'active_adapter', None))
    if callable(adapters):
        # Transformers exposes this method even without PEFT installed/loaded.
        adapters = adapters() if getattr(model, '_hf_peft_config_loaded', False) or hasattr(model, 'peft_config') else None
    adapter_flags = [(name, {key: vars(module)[key] for key in ('active_adapter', 'active_adapters', '_active_adapter', '_disable_adapters', 'disable_adapters') if key in vars(module)})
                     for name, module in model.named_modules()]
    hasher.update(json.dumps((config_value, adapters, adapter_flags), sort_keys=True, default=str).encode())
    return hasher.hexdigest()


def _build_mask_signature(attention_mask: Tensor | Sequence[int] | None, length: int) -> str:
    if attention_mask is None:
        return "all_ones"
    if isinstance(attention_mask, Tensor):
        flat = attention_mask.detach().cpu().reshape(-1).tolist()
    else:
        flat = [int(m) for m in attention_mask]
    sliced = tuple(1 if bool(m) else 0 for m in flat[:length])
    if all(m == 1 for m in sliced):
        return "all_ones"
    return hashlib.sha256(json.dumps(sliced, separators=(",", ":")).encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class PrefixCacheKey:
    tokens: tuple[int, ...]
    digest: str
    model_revision: str = "edgerock-v1"
    capacity_signature: str = "default"
    dtype_signature: str = "default"
    position_mode: str = "1d_text"
    position_digest: str = ""
    mask_signature: str = "all_ones"
    model_signature: str = ""

    @classmethod
    def from_tokens(
        cls,
        token_ids: Sequence[int] | Tensor,
        *,
        config: Any = None,
        model: Any = None,
        model_revision: str | None = None,
        runtime_dtype: str | torch.dtype | None = None,
        attention_mask: Tensor | Sequence[int] | None = None,
        position_mode: str = "1d_text",
        position_ids: Tensor | None = None,
        _model_signature: str | None = None,
    ) -> "PrefixCacheKey":
        if isinstance(token_ids, Tensor):
            flat = token_ids.detach().cpu().reshape(-1).tolist()
        else:
            flat = [int(t) for t in token_ids]
        tok_tuple = tuple(int(t) for t in flat)
        if config is None and model is not None:
            config = getattr(model, "config", None)
        if runtime_dtype is None and model is not None and hasattr(model, "parameters"):
            try:
                runtime_dtype = next(model.parameters()).dtype
            except StopIteration:
                pass
        rev = str(
            model_revision
            or getattr(config, "fixed_memory_revision", None)
            or "edgerock-v1"
        )
        cap_sig = _build_capacity_signature(config)
        dt_sig = _build_dtype_signature(config, runtime_dtype=runtime_dtype)
        mask_sig = _build_mask_signature(attention_mask, len(tok_tuple))
        mod_sig = _build_model_signature(model) if _model_signature is None else _model_signature
        pos_dig = ""
        if position_ids is not None:
            pos_bytes = position_ids.detach().cpu().contiguous().numpy().tobytes()
            pos_dig = hashlib.sha256(pos_bytes).hexdigest()[:16]
        hasher = hashlib.sha256()
        payload = json.dumps(
            {
                "tokens": tok_tuple,
                "revision": rev,
                "capacity": cap_sig,
                "dtype": dt_sig,
                "mask": mask_sig,
                "model": mod_sig,
                "position_mode": position_mode,
                "position_digest": pos_dig,
            },
            separators=(",", ":"),
        ).encode("utf-8")
        hasher.update(payload)
        return cls(
            tokens=tok_tuple,
            digest=hasher.hexdigest(),
            model_revision=rev,
            capacity_signature=cap_sig,
            dtype_signature=dt_sig,
            position_mode=position_mode,
            position_digest=pos_dig,
            mask_signature=mask_sig,
            model_signature=mod_sig,
        )


@dataclass
class HybridPrefixSnapshot:
    key: PrefixCacheKey
    seq_len: int
    pending_omitted: bool
    layer_snapshots: list[dict[str, Any]]
    last_logits: Tensor | None = None
    next_position_ids: Tensor | None = None
    created_at: float = field(default_factory=time.time)

    def nbytes(self) -> int:
        total = _tensor_nbytes(self.last_logits) + _tensor_nbytes(self.next_position_ids)
        for layer in self.layer_snapshots:
            total += _tensor_nbytes(layer)
        return total


def _extract_chronological_swa_tensors(layer: FixedMemorySlidingWindowLayer) -> tuple[Tensor, Tensor, Tensor]:
    if getattr(layer, "physical_ring_cuda_graph_update", False) and hasattr(layer, "_qwen35_swa_physical_ring_index"):
        ring_idx = int(layer._qwen35_swa_physical_ring_index.item())
        window = int(layer._qwen35_swa_physical_ring_valid.shape[-1])
        shift = -ring_idx % window if window > 0 else 0
        rk = layer._qwen35_swa_physical_ring_keys
        rv = layer._qwen35_swa_physical_ring_values
        rval = layer._qwen35_swa_physical_ring_valid
        if shift:
            rk = torch.roll(rk, shifts=shift, dims=2)
            rv = torch.roll(rv, shifts=shift, dims=2)
            rval = torch.roll(rval, shifts=shift, dims=1)
        keep = max(int(layer.sliding_window) - 1, 0)
        if keep > 0:
            rk = rk[:, :, -keep:]
            rv = rv[:, :, -keep:]
            rval = rval[:, -keep:]
        else:
            rk = rk[:, :, :0]
            rv = rv[:, :, :0]
            rval = rval[:, :0]
        return rk, rv, rval
    return layer.keys, layer.values, layer.valid


def snapshot_hybrid_cache(
    cache: FixedMemoryHybridDynamicCache,
    *,
    key: PrefixCacheKey,
    seq_len: int,
    storage_device: torch.device | str = "cpu",
    last_logits: Tensor | None = None,
    next_position_ids: Tensor | None = None,
) -> HybridPrefixSnapshot:
    all_boundaries_aligned = True
    has_rma_state = False
    for layer in cache.layers:
        if isinstance(layer, FixedMemorySlidingWindowLayer) and layer.memory_state is not None:
            has_rma_state = True
            if not bool((layer.memory_state.count == 0).all().item()):
                all_boundaries_aligned = False
                break
    pending_omitted = bool(has_rma_state and all_boundaries_aligned)

    layer_snapshots: list[dict[str, Any]] = []
    for idx, layer in enumerate(cache.layers):
        if isinstance(layer, FixedMemoryLinearAttentionLayer):
            is_init = (layer.conv_states is not None) or (layer.recurrent_states is not None)
            layer_snapshots.append(
                {
                    "layer_idx": idx,
                    "layer_type": "linear_attention",
                    "is_initialized": bool(is_init),
                    "has_previous_state": bool(getattr(layer, "has_previous_state", is_init)),
                    "max_batch_size": getattr(layer, "max_batch_size", None),
                    "conv_states": _clone_state_tree(layer.conv_states, device=storage_device),
                    "recurrent_states": _clone_state_tree(layer.recurrent_states, device=storage_device),
                }
            )
        elif isinstance(layer, FixedMemorySlidingWindowLayer):
            swa_k, swa_v, swa_val = (
                _extract_chronological_swa_tensors(layer)
                if layer.is_initialized
                else (None, None, None)
            )
            mem = layer.memory_state
            mem_snap: dict[str, Any] | None = None
            if mem is not None:
                mem_snap = {
                    "keys": _clone_state_tree(mem.keys, device=storage_device),
                    "values": _clone_state_tree(mem.values, device=storage_device),
                    "scores": _clone_state_tree(mem.scores, device=storage_device),
                    "positions": _clone_state_tree(mem.positions, device=storage_device),
                    "count": _clone_state_tree(mem.count, device=storage_device),
                    "total": _clone_state_tree(mem.total, device=storage_device),
                    "max_chunk": int(mem.pending_keys.shape[2]),
                    "pending_keys": None if pending_omitted else _clone_state_tree(mem.pending_keys, device=storage_device),
                    "pending_values": None if pending_omitted else _clone_state_tree(mem.pending_values, device=storage_device),
                    "pending_scores": None if pending_omitted else _clone_state_tree(mem.pending_scores, device=storage_device),
                    "pending_u": None if pending_omitted else _clone_state_tree(getattr(mem, "_pending_u", None), device=storage_device),
                    "feedback_ema": _clone_state_tree(getattr(mem, "_feedback_ema", None), device=storage_device),
                    "feedback_base_scores": _clone_state_tree(getattr(mem, "_feedback_base_scores", None), device=storage_device),
                }
            layer_snapshots.append(
                {
                    "layer_idx": idx,
                    "layer_type": "full_attention",
                    "sliding_window": int(layer.sliding_window),
                    "is_initialized": bool(layer.is_initialized),
                    "cumulative_length": int(layer.cumulative_length),
                    "all_valid_host": bool(layer.all_valid_host),
                    "keys": _clone_state_tree(swa_k, device=storage_device),
                    "values": _clone_state_tree(swa_v, device=storage_device),
                    "valid": _clone_state_tree(swa_val, device=storage_device),
                    "memory_state": mem_snap,
                }
            )
        else:
            raise TypeError(f"Unsupported cache layer at index {idx}: {type(layer).__name__}")

    return HybridPrefixSnapshot(
        key=key,
        seq_len=int(seq_len),
        pending_omitted=pending_omitted,
        layer_snapshots=layer_snapshots,
        last_logits=_clone_state_tree(last_logits, device=storage_device),
        next_position_ids=_clone_state_tree(next_position_ids, device=storage_device),
    )


def restore_hybrid_cache(
    snapshot: HybridPrefixSnapshot,
    config: Any,
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype | None = None,
) -> FixedMemoryHybridDynamicCache:
    text_cfg = config.get_text_config(decoder=True) if hasattr(config, "get_text_config") else config
    cache = FixedMemoryHybridDynamicCache(text_cfg)
    target_device = torch.device(device)

    for layer, snap in zip(cache.layers, snapshot.layer_snapshots):
        ltype = snap["layer_type"]
        if ltype == "linear_attention":
            assert isinstance(layer, FixedMemoryLinearAttentionLayer)
            if snap["is_initialized"]:
                # Preserve exact saved tensor dtypes (e.g. BF16 conv_states + FP32 recurrent_states)
                conv_s = _clone_state_tree(snap["conv_states"], device=target_device)
                rec_s = _clone_state_tree(snap["recurrent_states"], device=target_device)
                layer.lazy_initialization(conv_states=conv_s, recurrent_states=rec_s)
                if conv_s is not None:
                    layer.conv_states = conv_s
                if rec_s is not None:
                    layer.recurrent_states = rec_s
                layer.has_previous_state = bool(snap.get("has_previous_state", True))
                layer._refresh_batch_size()
        elif ltype == "full_attention":
            assert isinstance(layer, FixedMemorySlidingWindowLayer)
            layer.cumulative_length = int(snap["cumulative_length"])
            layer.all_valid_host = bool(snap["all_valid_host"])
            if snap["is_initialized"]:
                layer.keys = _clone_state_tree(snap["keys"], device=target_device)
                layer.values = _clone_state_tree(snap["values"], device=target_device)
                layer.valid = _clone_state_tree(snap["valid"], device=target_device)
                layer.dtype = layer.keys.dtype
                layer.device = layer.keys.device
                layer.is_initialized = True
            mem_snap = snap["memory_state"]
            if mem_snap is not None:
                keys = _clone_state_tree(mem_snap["keys"], device=target_device)
                values = _clone_state_tree(mem_snap["values"], device=target_device)
                scores = _clone_state_tree(mem_snap["scores"], device=target_device)
                positions = _clone_state_tree(mem_snap["positions"], device=target_device)
                count = _clone_state_tree(mem_snap["count"], device=target_device)
                total = _clone_state_tree(mem_snap["total"], device=target_device)
                batch, groups, _, dim = keys.shape
                max_chunk = int(mem_snap["max_chunk"])
                if snapshot.pending_omitted or mem_snap["pending_keys"] is None:
                    pending_keys = torch.zeros((batch, groups, max_chunk, dim), dtype=keys.dtype, device=target_device)
                    pending_values = torch.zeros((batch, groups, max_chunk, dim), dtype=values.dtype, device=target_device)
                    pending_scores = torch.full((batch, groups, max_chunk), -math.inf, dtype=scores.dtype, device=target_device)
                else:
                    pending_keys = _clone_state_tree(mem_snap["pending_keys"], device=target_device)
                    pending_values = _clone_state_tree(mem_snap["pending_values"], device=target_device)
                    pending_scores = _clone_state_tree(mem_snap["pending_scores"], device=target_device)
                mem_state = IndependentMemoryState(
                    keys=keys,
                    values=values,
                    scores=scores,
                    positions=positions,
                    pending_keys=pending_keys,
                    pending_values=pending_values,
                    pending_scores=pending_scores,
                    count=count,
                    total=total,
                )
                if mem_snap.get("feedback_ema") is not None:
                    mem_state._feedback_ema = _clone_state_tree(mem_snap["feedback_ema"], device=target_device)
                if mem_snap.get("feedback_base_scores") is not None:
                    mem_state._feedback_base_scores = _clone_state_tree(mem_snap["feedback_base_scores"], device=target_device)
                if not snapshot.pending_omitted and mem_snap.get("pending_u") is not None:
                    mem_state._pending_u = _clone_state_tree(mem_snap["pending_u"], device=target_device)
                layer.memory_state = mem_state
    return cache


class PrefixSnapshotCache:
    """Exact full-hybrid state snapshot store for EdgeRock (GDN + SWA + RMA)."""

    def __init__(
        self,
        *,
        max_snapshots: int = 16,
        max_bytes: int | None = None,
        storage_device: str = "cpu",
        snapshot_stride: int | None = None,
    ) -> None:
        self.max_snapshots = max(1, int(max_snapshots))
        self.max_bytes = None if max_bytes is None else int(max_bytes)
        self.storage_device = str(storage_device)
        self.snapshot_stride = None if snapshot_stride is None else int(snapshot_stride)
        self._store: OrderedDict[PrefixCacheKey, HybridPrefixSnapshot] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def __len__(self) -> int:
        return len(self._store)

    def total_bytes(self) -> int:
        return sum(snap.nbytes() for snap in self._store.values())

    def get(self, key: PrefixCacheKey) -> HybridPrefixSnapshot | None:
        snap = self._store.get(key)
        if snap is not None:
            self._store.move_to_end(key)
            self.hits += 1
        else:
            self.misses += 1
        return snap

    def put(
        self,
        key: PrefixCacheKey,
        cache: FixedMemoryHybridDynamicCache,
        *,
        seq_len: int,
        last_logits: Tensor | None = None,
        next_position_ids: Tensor | None = None,
    ) -> HybridPrefixSnapshot:
        snap = snapshot_hybrid_cache(
            cache,
            key=key,
            seq_len=seq_len,
            storage_device=self.storage_device,
            last_logits=last_logits,
            next_position_ids=next_position_ids,
        )
        if self.max_bytes is not None and snap.nbytes() > self.max_bytes:
            return snap
        if key in self._store:
            del self._store[key]
        self._store[key] = snap
        self._evict_if_needed()
        return snap

    capture_from_cache = put

    def _evict_if_needed(self) -> None:
        while len(self._store) > self.max_snapshots:
            self._store.popitem(last=False)
        if self.max_bytes is not None:
            while self._store and self.total_bytes() > self.max_bytes:
                self._store.popitem(last=False)

    def restore(
        self,
        key_or_snapshot: PrefixCacheKey | HybridPrefixSnapshot,
        config_or_model: Any,
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype | None = None,
    ) -> tuple[FixedMemoryHybridDynamicCache, dict[str, Any]]:
        if isinstance(key_or_snapshot, HybridPrefixSnapshot):
            snap = key_or_snapshot
        else:
            snap = self._store.get(key_or_snapshot)
            if snap is None:
                raise KeyError(f"PrefixCacheKey not found in PrefixSnapshotCache: {key_or_snapshot.digest}")
            self._store.move_to_end(key_or_snapshot)
        config = getattr(config_or_model, "config", config_or_model)
        cache = restore_hybrid_cache(snap, config, device=device, dtype=dtype)
        meta = {
            "seq_len": snap.seq_len,
            "pending_omitted": snap.pending_omitted,
            "last_logits": _clone_state_tree(snap.last_logits, device=device),
            "next_position_ids": _clone_state_tree(snap.next_position_ids, device=device),
            "nbytes": snap.nbytes(),
        }
        return cache, meta

    restore_to_cache = restore

    def lookup_longest_prefix(
        self,
        token_ids: Sequence[int] | Tensor,
        *,
        config: Any = None,
        model: Any = None,
        runtime_dtype: str | torch.dtype | None = None,
        attention_mask: Tensor | Sequence[int] | None = None,
        position_mode: str = "1d_text",
        position_ids: Tensor | None = None,
        _model_signature: str | None = None,
    ) -> tuple[PrefixCacheKey | None, HybridPrefixSnapshot | None]:
        if isinstance(token_ids, Tensor):
            tokens = token_ids.detach().cpu().reshape(-1).tolist()
        else:
            tokens = [int(t) for t in token_ids]
        if not self._store:
            self.misses += 1
            return None, None
        candidate_lengths = sorted({snap.seq_len for snap in self._store.values() if 0 < snap.seq_len <= len(tokens)}, reverse=True)
        model_signature = _model_signature if _model_signature is not None else _build_model_signature(model)
        for length in candidate_lengths:
            pos_slice = position_ids[..., :length] if position_ids is not None else None
            mask_slice = attention_mask[..., :length] if isinstance(attention_mask, Tensor) else (attention_mask[:length] if attention_mask is not None else None)
            key = PrefixCacheKey.from_tokens(
                tokens[:length],
                config=config,
                model=model,
                runtime_dtype=runtime_dtype,
                attention_mask=mask_slice,
                position_mode=position_mode,
                position_ids=pos_slice,
                _model_signature=model_signature,
            )
            snap = self._store.get(key)
            if snap is not None and snap.key.tokens == tuple(tokens[:length]):
                self._store.move_to_end(key)
                self.hits += 1
                return key, snap
        self.misses += 1
        return None, None

    def prefill_with_cache(
        self,
        model: Any,
        input_ids: Tensor,
        *,
        attention_mask: Tensor | None = None,
        position_ids: Tensor | None = None,
        position_mode: str = "1d_text",
        store_on_miss: bool = True,
    ) -> dict[str, Any]:
        if input_ids.shape[0] != 1:
            raise ValueError("prefill_with_cache currently expects batch_size == 1")
        config = model.config
        device = input_ids.device
        param_dtype = next(model.parameters()).dtype
        total_len = int(input_ids.shape[1])
        t0 = time.perf_counter()
        model_sig = _build_model_signature(model)
        key, snap = self.lookup_longest_prefix(
            input_ids[0],
            config=config,
            model=model,
            runtime_dtype=param_dtype,
            attention_mask=attention_mask,
            position_mode=position_mode,
            position_ids=position_ids,
            _model_signature=model_sig,
        )
        if snap is not None and snap.seq_len == total_len and snap.last_logits is not None:
            t_rest0 = time.perf_counter()
            cache, meta = self.restore(snap, config, device=device, dtype=param_dtype)
            restore_sec = time.perf_counter() - t_rest0
            return {
                "cache": cache,
                "last_logits": meta["last_logits"],
                "logits": meta["last_logits"],
                "cache_hit": True,
                "hit_length": total_len,
                "saved_tokens": total_len,
                "restore_seconds": restore_sec,
                "suffix_prefill_seconds": 0.0,
                "ttft_seconds": time.perf_counter() - t0,
            }
        if snap is not None and 0 < snap.seq_len < total_len:
            hit_len = snap.seq_len
            t_rest0 = time.perf_counter()
            cache, _ = self.restore(snap, config, device=device, dtype=param_dtype)
            restore_sec = time.perf_counter() - t_rest0
            t_suf0 = time.perf_counter()
            if store_on_miss and self.snapshot_stride is not None and self.snapshot_stride > 0:
                stride = int(self.snapshot_stride)
                logits_parts = []
                cur = hit_len
                while cur < total_len:
                    nxt = min(total_len, ((cur // stride) + 1) * stride)
                    pos_sub = position_ids[..., cur:nxt] if position_ids is not None else None
                    mask_sub = attention_mask[:, :nxt] if attention_mask is not None else None
                    out = model(
                        input_ids=input_ids[:, cur:nxt],
                        attention_mask=mask_sub,
                        position_ids=pos_sub,
                        past_key_values=cache,
                        use_cache=True,
                    )
                    logits_parts.append(out.logits)
                    b_key = PrefixCacheKey.from_tokens(
                        input_ids[0, :nxt],
                        config=config,
                        model=model,
                        runtime_dtype=param_dtype,
                        attention_mask=mask_sub,
                        position_mode=position_mode,
                        position_ids=position_ids[..., :nxt] if position_ids is not None else None,
                        _model_signature=model_sig,
                    )
                    self.put(
                        b_key,
                        cache,
                        seq_len=nxt,
                        last_logits=out.logits[:, -1:],
                    )
                    cur = nxt
                suf_logits = torch.cat(logits_parts, dim=1)
                suf_cache = cache
            else:
                pos_suf = position_ids[..., hit_len:] if position_ids is not None else None
                out = model(
                    input_ids=input_ids[:, hit_len:],
                    attention_mask=attention_mask,
                    position_ids=pos_suf,
                    past_key_values=cache,
                    use_cache=True,
                )
                suf_logits = out.logits
                suf_cache = out.past_key_values
                if store_on_miss:
                    full_key = PrefixCacheKey.from_tokens(
                        input_ids[0],
                        config=config,
                        model=model,
                        runtime_dtype=param_dtype,
                        attention_mask=attention_mask,
                        position_mode=position_mode,
                        position_ids=position_ids,
                        _model_signature=model_sig,
                    )
                    self.put(
                        full_key,
                        suf_cache,
                        seq_len=total_len,
                        last_logits=suf_logits[:, -1:],
                    )
            suf_sec = time.perf_counter() - t_suf0
            return {
                "cache": suf_cache,
                "last_logits": suf_logits[:, -1:],
                "logits": suf_logits,
                "cache_hit": True,
                "hit_length": hit_len,
                "saved_tokens": hit_len,
                "restore_seconds": restore_sec,
                "suffix_prefill_seconds": suf_sec,
                "ttft_seconds": time.perf_counter() - t0,
            }

        t_pre0 = time.perf_counter()
        if store_on_miss and self.snapshot_stride is not None and self.snapshot_stride > 0 and total_len > self.snapshot_stride:
            stride = int(self.snapshot_stride)
            cache = FixedMemoryHybridDynamicCache(config)
            logits_parts = []
            cur = 0
            while cur < total_len:
                nxt = min(total_len, cur + stride)
                pos_sub = position_ids[..., cur:nxt] if position_ids is not None else None
                mask_sub = attention_mask[:, :nxt] if attention_mask is not None else None
                out = model(
                    input_ids=input_ids[:, cur:nxt],
                    attention_mask=mask_sub,
                    position_ids=pos_sub,
                    past_key_values=cache,
                    use_cache=True,
                )
                logits_parts.append(out.logits)
                b_key = PrefixCacheKey.from_tokens(
                    input_ids[0, :nxt],
                    config=config,
                    model=model,
                    runtime_dtype=param_dtype,
                    attention_mask=mask_sub,
                    position_mode=position_mode,
                    position_ids=position_ids[..., :nxt] if position_ids is not None else None,
                    _model_signature=model_sig,
                )
                self.put(
                    b_key,
                    cache,
                    seq_len=nxt,
                    last_logits=out.logits[:, -1:],
                )
                cur = nxt
            full_logits = torch.cat(logits_parts, dim=1)
            suf_sec = time.perf_counter() - t_pre0
            return {
                "cache": cache,
                "last_logits": full_logits[:, -1:],
                "logits": full_logits,
                "cache_hit": False,
                "hit_length": 0,
                "saved_tokens": 0,
                "restore_seconds": 0.0,
                "suffix_prefill_seconds": suf_sec,
                "ttft_seconds": time.perf_counter() - t0,
            }

        out = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=True,
        )
        suf_sec = time.perf_counter() - t_pre0
        if store_on_miss:
            full_key = PrefixCacheKey.from_tokens(
                input_ids[0],
                config=config,
                model=model,
                runtime_dtype=param_dtype,
                attention_mask=attention_mask,
                position_mode=position_mode,
                position_ids=position_ids,
                _model_signature=model_sig,
            )
            self.put(
                full_key,
                out.past_key_values,
                seq_len=total_len,
                last_logits=out.logits[:, -1:],
            )
        return {
            "cache": out.past_key_values,
            "last_logits": out.logits[:, -1:],
            "logits": out.logits,
            "cache_hit": False,
            "hit_length": 0,
            "saved_tokens": 0,
            "restore_seconds": 0.0,
            "suffix_prefill_seconds": suf_sec,
            "ttft_seconds": time.perf_counter() - t0,
        }
