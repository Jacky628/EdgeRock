import pytest
import torch

from test_audit_batch1_causality_and_state import make_tiny_config, _init_nonzero_rma
from modeling_edgerock import EdgeRockForCausalLM, IndependentMemoryState
from model.inference_kernels import enable_independent_memory_packed_projections


def test_block_end_training_future_independence():
    torch.manual_seed(0)
    model = EdgeRockForCausalLM(make_tiny_config(capacity=2, admission_timing='block_end')).train()
    _init_nonzero_rma(model)
    mask = torch.tensor([[0, 1, 1, 1, 1, 1, 1, 1, 1]])
    first = torch.tensor([[31, 113, 16, 67, 125, 51, 4, 118, 32]])
    other = first.clone()
    other[:, 6:] = torch.tensor([70, 36, 77])
    a, b = [model(input_ids=ids, attention_mask=mask, use_cache=False).logits for ids in (first, other)]
    torch.testing.assert_close(a[:, 1:6], b[:, 1:6], rtol=0, atol=1e-6)
    with torch.no_grad():
        reference = model.eval()(input_ids=first, attention_mask=mask, use_cache=False).logits
    torch.testing.assert_close(a, reference, rtol=1e-4, atol=1e-5)


def test_feedback_training_matches_decode_and_preserves_writer_gradient():
    torch.manual_seed(0)
    model = EdgeRockForCausalLM(make_tiny_config(capacity=2, feedback_enabled=True)).train()
    _init_nonzero_rma(model)
    ids = torch.randint(0, 128, (1, 16))
    logits = model(input_ids=ids, use_cache=False).logits
    logits[:, -1].square().sum().backward()
    assert model.model.layers[3].memory.v_proj.weight.grad.abs().sum() > 0
    with torch.no_grad():
        ref = model.eval()(input_ids=ids, use_cache=True).logits
    torch.testing.assert_close(logits, ref)


def test_constant_feedback_does_not_accumulate_at_commit():
    model = EdgeRockForCausalLM(make_tiny_config(capacity=1, max_commit_chunk=1, feedback_enabled=True,
                                                 feedback_rho=0, feedback_alpha=1, feedback_beta=0)).eval()
    mem = model.model.layers[3].memory
    state = IndependentMemoryState.empty(1, mem.groups, 1, 1, mem.dim, 'cpu', torch.float32)
    state.scores.fill_(1)
    state.positions.zero_()
    state.total.fill_(1)
    q = torch.zeros(1, 1, mem.heads, mem.dim)
    kv = torch.zeros(1, 1, mem.groups, mem.dim)
    with torch.no_grad():
        for _ in range(3):
            mem._decode(q, kv, kv, torch.full((1, 1, mem.groups), -100.), torch.ones(1, 1, dtype=torch.bool), 1, state)
            torch.testing.assert_close(state.scores, torch.full_like(state.scores, 1.5))
            torch.testing.assert_close(state._feedback_base_scores, torch.ones_like(state.scores))

        pooled = state.repeat(2)
        pooled.reset_(torch.tensor([0]))
        assert torch.isneginf(pooled._feedback_base_scores[0]).all()
        assert (pooled._feedback_base_scores[1] == 1).all()
        pooled.scatter_(state, torch.tensor([0]))
        restored = pooled.select(torch.tensor([0]))
        torch.testing.assert_close(restored.scores, state.scores)
        torch.testing.assert_close(restored._feedback_base_scores, state._feedback_base_scores)


@pytest.mark.parametrize('writer', ['swiglu', 'identity', 'shared_swa_kv'])
def test_pack_writer_matches_unpacked_logits(writer):
    model = EdgeRockForCausalLM(make_tiny_config(writer_mode=writer)).eval()
    torch.nn.init.constant_(model.model.layers[3].memory.read_scale, 0.9)
    ids = torch.randint(0, 128, (1, 12))
    with torch.no_grad():
        before = model(input_ids=ids, use_cache=False).logits
        enable_independent_memory_packed_projections(model)
        after = model(input_ids=ids, use_cache=False).logits
    torch.testing.assert_close(before, after)


def test_external_adapters_reject_shared_projection_writer_at_setup():
    from sglang_models.edgerock import validate_serving_layer_specs as sglang_specs
    from vllm_edgerock import validate_serving_layer_specs as vllm_specs

    for validate in (sglang_specs, vllm_specs):
        with pytest.raises(ValueError, match='shared_swa_kv'):
            validate(make_tiny_config(writer_mode='shared_swa_kv'))
        assert validate(make_tiny_config(writer_mode='identity'))
