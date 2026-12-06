from __future__ import annotations

from typing import Any, Sequence

import torch


WORKLOAD_MODES = ("fixed_shared", "unique_prompts", "natural_stop", "mixed_length")


def build_benchmark_workload(
    *, mode: str = "fixed_shared", batch_size: int = 1, prefill_length: int = 4096,
    max_new_tokens: int = 2048, k: int | None = None, vocab_size: int = 248320,
    eos_token_ids: Sequence[int] = (248044, 248046), seed: int = 0,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Build one batch of synthetic requests. Only fixed_shared repeats prompts."""
    if mode not in WORKLOAD_MODES:
        raise ValueError(f"Unknown workload mode {mode!r}")
    batch, width = int(batch_size), int(prefill_length)
    k = (batch if mode == "fixed_shared" else 1) if k is None else k
    if min(batch, width, k, max_new_tokens, vocab_size) < 1 or batch % k:
        raise ValueError("Dimensions must be positive and k must divide batch size")
    if mode != "fixed_shared" and k != 1:
        raise ValueError(f"{mode} requires unique prompts and k=1")
    groups = batch // k
    gen = torch.Generator().manual_seed(seed)
    if mode == "fixed_shared" and vocab_size >= 248320:
        # Preserve the published fixed-length workload's prompt sequences.
        positions = torch.arange(width)[None, :]
        group_ids = torch.arange(groups)[:, None]
        unique = (positions * 104729 + 8191 + group_ids * 15485863).remainder(248320 - 4096) + 2048
    else:
        unique = torch.randint(vocab_size, (groups, width), generator=gen)
    lengths = [width] * groups
    caps = [max_new_tokens] * batch
    if mode == "mixed_length":
        lengths = [max(1, width // 4) + (width - max(1, width // 4)) * i // max(1, groups-1)
                   for i in range(groups)]
        if batch == 1:
            lengths = [width]
        caps = [max(1, max_new_tokens * (i+1) // batch) for i in range(batch)]
    mask = torch.arange(width)[None, :] >= width - torch.tensor(lengths)[:, None]
    ids = unique.masked_fill(~mask, 0).repeat_interleave(k, dim=0).to(device)
    return dict(
        mode=mode, batch_size=batch, prefill_length=width, max_new_tokens=max_new_tokens,
        input_ids=ids, attention_mask=mask.long().repeat_interleave(k, dim=0).to(device),
        eos_token_ids=tuple(eos_token_ids) if mode in {"natural_stop", "mixed_length"} else (),
        prompt_lengths=[n for n in lengths for _ in range(k)], unique_prompts=groups,
        unique_prefill_tokens=sum(lengths), attempt_ids=torch.arange(batch, device=device),
        prefill_group_ids=torch.arange(groups, device=device).repeat_interleave(k),
        max_new_tokens_per_attempt=torch.tensor(caps, device=device),
    )
