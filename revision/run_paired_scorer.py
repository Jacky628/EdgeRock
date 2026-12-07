"""CPU-only paired admission experiment. Run from the repository root."""
import copy
import hashlib
import json
import statistics
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "runtime")]
from modeling_edgerock import EdgeRockForCausalLM
from training.minimal_case import _make_repro_config, _generate_synthetic_binding_batch, _evaluate_scorer
from training.stages import configure_stage_trainable_params
from training.losses import edgerock_training_loss


def digest(tensors):
    h = hashlib.sha256()
    for x in tensors:
        h.update(str((x.shape, x.dtype)).encode())
        h.update(x.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


def run(seed):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    cfg = _make_repro_config()
    base = EdgeRockForCausalLM(cfg).cpu()
    configure_stage_trainable_params(base, "M0")

    def batch(n):
        return _generate_synthetic_binding_batch(
            batch_size=n, seq_len=24, chunk_size=4, anchor_tokens=(5, 6, 7, 8),
            distractor_min=20, vocab_size=cfg.vocab_size, generator=gen, device=torch.device("cpu"))

    val, _, tags = batch(16)
    torch.nn.init.normal_(base.model.layers[3].memory.admission_up.weight, std=1e-3, generator=gen)
    batches = [batch(8) for _ in range(25)]
    init_hash = digest(base.state_dict().values())
    assert (tags.sum(1) == 5).all()
    result = dict(seed=seed, initial_sha256=init_hash, heldout_sha256=digest([val, tags]),
                  train_sha256=digest(x for triple in batches for x in triple))
    rng = torch.random.get_rng_state()
    for arm, lam in (("lm", 0.), ("joint", 1.)):
        model = copy.deepcopy(base)
        torch.random.set_rng_state(rng)
        assert digest(model.state_dict().values()) == init_hash
        mem = model.model.layers[3].memory
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.02, weight_decay=.0001)
        trace = []
        for step in range(26):
            row = dict(step=step)
            if step:
                ids, labels, targets = batches[step-1]
                model.train()
                opt.zero_grad(set_to_none=True)
                losses = edgerock_training_loss(model, input_ids=ids, labels=labels,
                    utilities={3: targets.unsqueeze(-1).expand(-1, -1, cfg.num_key_value_heads)},
                    lambda_rank=lam, chunk_size=4)
                losses["total_loss"].backward()
                row["lm_loss"] = losses["lm_loss"].item()
                row["train_rank_loss"] = losses["rank_loss"].item() if lam else None
                for name in ("admission_down", "admission_up"):
                    grad = getattr(mem, name).weight.grad
                    row[name+"_grad_norm"] = None if grad is None else grad.norm().item()
                opt.step()
            row.update(_evaluate_scorer(model, val, tags, layer_idx=3, chunk_size=4))
            row["pairs"] = 16*5*3
            row["anchors"] = 16*5*cfg.num_key_value_heads
            row["correct"] = round(row["ranking_accuracy"]*row["pairs"])
            row["hits"] = round(row["anchor_hit_rate"]*row["anchors"])
            assert row["correct"]/row["pairs"] == row["ranking_accuracy"]
            assert row["hits"]/row["anchors"] == row["anchor_hit_rate"] <= .8
            trace.append(row)
        result[arm] = trace
    assert result["lm"][0] == result["joint"][0]
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    dest = Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/"revision/E1"
    dest.mkdir(parents=True, exist_ok=True)
    data = []
    for seed in range(42,47):
        trial = run(seed)
        (dest/f"pair-{seed}.json").write_text(json.dumps(trial, indent=2, allow_nan=False)+"\n")
        data.append(trial)
        print(seed, *(trial[a][-1]["ranking_accuracy"] for a in ("lm","joint")), flush=True)
    report = {}
    for metric in ("ranking_accuracy", "anchor_hit_rate"):
        vals = {a: [100*r[a][-1][metric] for r in data] for a in ("lm","joint")}
        vals["difference_pp"] = [b-a for a,b in zip(vals["lm"],vals["joint"])]
        report[metric] = {k: dict(values=v, mean=statistics.mean(v), sd=statistics.stdev(v))
                          for k,v in vals.items()}
    (dest/"summary.json").write_text(json.dumps(report, indent=2)+"\n")
