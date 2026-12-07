"""CPU regression checks for the paper. No checkpoint or GPU required."""
import math

import pytest
import torch

from evaluation.statistics import cluster_bootstrap_ci, paired_cluster_bootstrap_ci
from modeling_edgerock import _gqa_tile, merge_topk, select_topk
from serving.speculative import DraftProposer, TransactionalSpeculativeDecoder, ordinary_generate
from test_remediation_serving import assert_same_cache, model
from training.losses import pairwise_admission_ranking_loss, compute_posthoc_utility


def test_resampling_design():
    a = [dict(context_id=i, score=i % 2, s=i) for i in range(4)]
    assert paired_cluster_bootstrap_ci(a, a)["mean_diff"] == 0
    assert paired_cluster_bootstrap_ci(a, a[:-1])["reason"] == "incomplete_pair_coverage"
    for design, expected in [(a[:1], False), (a, False), (a+[dict(context_id=4, s=2, score=1)], True)]:
        for f, args in ((cluster_bootstrap_ci, [design]), (paired_cluster_bootstrap_ci, [design]*2)):
            result = f(*args, strata_key="s")
            assert result["estimable"] is expected


def test_topk_and_threshold():
    x = torch.tensor([[1., 3., 3., 1., 2., 5., 3., 4.]])
    t = torch.arange(8)[None]
    def part(i, j):
        return select_topk(x[:, i:j], t[:, i:j], t[:, i:j], 3)
    a, b, c = part(0, 2), part(2, 5), part(5, 8)
    ab = merge_topk(a, b, 3)
    abc = merge_topk(ab, c, 3)
    torch.testing.assert_close(abc, merge_topk(a, merge_topk(b, c, 3), 3))
    torch.testing.assert_close(abc, part(0, 8))
    assert abc[1].tolist() == [[5, 7, 1]]
    assert abc[0].min() >= ab[0].min()


@pytest.mark.parametrize("n", [0, 1, 1024])
def test_null_read(n):
    size = max(n, 1)
    q = torch.ones(1, 1, 1, 1, 1)
    k = torch.zeros(1, 1, 1, size, 1)
    v = torch.ones_like(k)
    refs = torch.arange(size).view(1, 1, 1, size)
    if not n:
        refs.fill_(-1)
    for bias, expected in [(None, n/(1+n)), (torch.zeros(1), .5 if n else 0.)]:
        assert _gqa_tile(q, k, v, refs, bias).item() == pytest.approx(expected, abs=2e-6)
    if n:
        k.fill_(-math.log(n))
        assert _gqa_tile(q, k, v, refs).item() == pytest.approx(.5, abs=2e-6)


def test_loo_limits_and_empty_pairs():
    for logit in (0., 14.):
        z = torch.tensor([logit, 1., 0.], dtype=torch.double)
        v = torch.tensor([2., -1., 0.], dtype=torch.double)
        w = z.softmax(0)
        r = w @ v
        removed = z[1:].softmax(0) @ v[1:]
        assert (r-removed).item() == pytest.approx((w[0]*(v[0]-r)/(1-w[0])).item())
        if logit > 10:
            assert (w[0]*(v[0]-r)/1e-4).item() < (r-removed).item()
        assert removed != torch.tensor([1., -math.log(2.)], dtype=torch.double).softmax(0) @ v[1:]
    scores = torch.tensor([[[1.], [2.]]], requires_grad=True)
    y = torch.ones(1, 2)
    assert pairwise_admission_ranking_loss(scores, y, None).item() == 2.5
    assert pairwise_admission_ranking_loss(scores, y, y*0).item() == 0.
    assert torch.isfinite(pairwise_admission_ranking_loss(scores, y*torch.arange(2), None))


def test_position_mask_and_horizon(model):
    ids = torch.arange(25)[None]
    for idx in model.config.fixed_memory_swa_layers:
        mem = model.model.layers[idx].memory
        torch.nn.init.zeros_(mem.q_proj.weight)
        torch.nn.init.constant_(mem.read_scale, .8)
    for q in (7, 8, 23, 24):
        labels = torch.full_like(ids, -100)
        labels[0, q] = 1
        targets = compute_posthoc_utility(model, ids, labels=labels, horizon_blocks=4)
        assert all(bool(t[0, 0].sum() > 0) == (8 <= q < 24) for t in targets.values())
        assert (labels[:, 1:] != -100).nonzero()[0, 1] == q - 1
    for idx in model.config.fixed_memory_swa_layers:
        mem = model.model.layers[idx].memory
        mem.window, mem.max_chunk = 1024, 256
    ids = torch.arange(2049)[None] % model.config.vocab_size
    for q in (1023, 1024, 2047, 2048):
        labels = torch.full_like(ids, -100)
        labels[0, q] = 1
        targets = compute_posthoc_utility(model, ids, labels=labels, horizon_blocks=4)
        assert targets and all(bool(t[0, 0].sum() > 0) == (q in (1024, 2047))
                               for t in targets.values())


class ReplayDraft(DraftProposer):
    def __init__(self, tokens, reject, vocab):
        self.tokens, self.reject, self.vocab = tokens, reject, vocab

    def reset(self, prompt_ids):
        self.start = prompt_ids.shape[-1]

    def propose(self, token_history, k, **kwargs):
        offset = len(token_history)-self.start
        cand = list(self.tokens[offset:offset+k])
        if not offset and self.reject is not None:
            cand[self.reject] = (cand[self.reject]+1) % self.vocab
        return cand, torch.nn.functional.one_hot(torch.tensor(cand), self.vocab).float()


@pytest.mark.parametrize("length", [3, 4, 5, 7])
@pytest.mark.parametrize("case", ["first", "last", "bonus", "eos", "stop", "budget"])
@torch.no_grad()
def test_consumed_prefix(model, length, case):
    ids = torch.arange(1, length+1)[None]
    args = dict(max_new_tokens=3 if case == "budget" else 5, temperature=0.)
    full = ordinary_generate(model, ids, **args)["tokens"]
    if case == "eos":
        args["eos_token_ids"] = (full[1],)
    if case == "stop":
        args["stop_condition"] = lambda tokens: len(tokens) >= 2
    ref = ordinary_generate(model, ids, **args)
    draft = ReplayDraft(full, {"first": 0, "last": 2}.get(case), model.config.vocab_size)
    actual = TransactionalSpeculativeDecoder(model, draft, draft_k=3).generate(ids, **args)
    assert actual["tokens"] == ref["tokens"]
    assert actual["stop_reason"] == ref["stop_reason"]
    assert torch.equal(actual["next_position_ids"], ref["next_position_ids"])
    err = (actual["last_logits"]-ref["last_logits"]).abs().max().item()
    print(length, case, "max_logit_abs_error", err)
    torch.testing.assert_close(actual["last_logits"], ref["last_logits"], atol=2e-5, rtol=2e-5)
    assert_same_cache(actual["cache"], ref["cache"])
    if case in ("bonus", "budget"):
        assert actual["metrics"].fast_commits > 0


def test_diagnostic_priority_and_abstention():
    from diagnostics.variable_binding import _classify_signatures
    base = dict(survived_to_query=True, predicted_token_id=0, read_at_query=True, margin=0.)
    force = dict(base, max_abs_gate=1., max_pre_gate_norm=1., max_post_gate_norm=1.,
                 mean_null_attention_weight=.1)
    def label(b=base, f=force, mask=1., ablate=0., refresh=0.):
        category, signals = _classify_signatures(
            b, f, dict(margin=mask), dict(margin=ablate), dict(margin=refresh), 1)
        print(category, signals)
        return category
    assert label() == 'insufficient_evidence'
    dropped = dict(base, survived_to_query=False)
    better = dict(force, margin=1.)
    assert label(dropped, better) == 'admission_failure'
    assert label(f=dict(force, max_abs_gate=0.)) == 'read_gate_closed'
    assert label(f=dict(force, max_pre_gate_norm=0.), mask=0.) == 'write_representation_failure'
    assert label(f=dict(force, mean_null_attention_weight=.5)) == 'read_routing_failure'
    assert label(ablate=-1., refresh=1.) == 'reasoning_utilization_failure'
    assert label(dropped, dict(better, max_abs_gate=0.)) == 'insufficient_evidence'
    assert label(dropped, dict(better, max_post_gate_norm=0.)) == 'insufficient_evidence'
    assert label(dict(dropped, predicted_token_id=1), better) == 'correct'
