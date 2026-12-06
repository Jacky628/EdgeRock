from __future__ import annotations

import copy
import json
from dataclasses import fields

import pytest
import torch

from test_audit_batch1_causality_and_state import make_tiny_config, _init_nonzero_rma
from modeling_edgerock import EdgeRockForCausalLM, FixedMemoryLinearAttentionLayer
from serving.prefix_cache import PrefixCacheKey, PrefixSnapshotCache
from serving.speculative import ModelDraftProposer, NGramPromptLookupProposer, TransactionalSpeculativeDecoder, audit_speculative_draft_support


@pytest.fixture
def model():
    torch.manual_seed(303)
    value = EdgeRockForCausalLM(make_tiny_config()).eval()
    _init_nonzero_rma(value)
    return value


def assert_same_cache(left, right):
    for a, b in zip(left.layers, right.layers):
        if isinstance(a, FixedMemoryLinearAttentionLayer):
            torch.testing.assert_close(a.conv_states, b.conv_states, atol=2e-5, rtol=2e-5)
            torch.testing.assert_close(a.recurrent_states, b.recurrent_states, atol=2e-5, rtol=2e-5)
        else:
            for name in ('keys', 'values', 'valid'):
                torch.testing.assert_close(getattr(a, name), getattr(b, name), atol=2e-5, rtol=2e-5)
            for field in fields(a.memory_state):
                # Invalid pending payload is allowed to be zeroed by boundary snapshots.
                if field.name.startswith('pending_'):
                    count = int(a.memory_state.count.max())
                    aa, bb = getattr(a.memory_state, field.name), getattr(b.memory_state, field.name)
                    torch.testing.assert_close(aa[:, :, :count], bb[:, :, :count], atol=2e-5, rtol=2e-5)
                else:
                    torch.testing.assert_close(getattr(a.memory_state, field.name), getattr(b.memory_state, field.name), atol=2e-5, rtol=2e-5)


def test_prefix_identity_tracks_all_weights_and_rejects_anonymous_fallback(model):
    ids = torch.tensor([[10, 20, 30, 40, 50, 60, 70, 80]])
    store = PrefixSnapshotCache()
    with torch.no_grad():
        store.prefill_with_cache(model, ids)
        model.model.layers[0].mlp.down_proj.weight.neg_()
        changed = store.prefill_with_cache(model, ids)
        assert not changed['cache_hit']
        torch.testing.assert_close(changed['last_logits'], model(input_ids=ids).logits[:, -1:])
        clone = copy.deepcopy(model)
        assert not store.prefill_with_cache(clone, ids)['cache_hit']
        anonymous = PrefixSnapshotCache()
        out = model(input_ids=ids)
        anonymous.put(PrefixCacheKey.from_tokens(ids[0], config=model.config), out.past_key_values, seq_len=8, last_logits=out.logits[:, -1:])
        assert not anonymous.prefill_with_cache(clone, ids)['cache_hit']


def test_prefix_identity_does_not_materialize_weight_values(model, monkeypatch):
    def forbidden_float(*args, **kwargs):
        raise AssertionError('Identity must not convert full model parameters')
    monkeypatch.setattr(torch.Tensor, 'float', forbidden_float)
    assert PrefixCacheKey.from_tokens([1, 2], model=model).model_signature


def test_prefix_identity_adapter_revision_and_explicit_external_invalidation(model):
    from serving.prefix_cache import invalidate_model_prefix_cache
    before = PrefixCacheKey.from_tokens([1, 2], model=model)
    model.active_adapter = 'adapter-a'
    adapter_a = PrefixCacheKey.from_tokens([1, 2], model=model)
    assert before != adapter_a
    model.active_adapter = 'adapter-b'
    adapter_b = PrefixCacheKey.from_tokens([1, 2], model=model)
    assert adapter_a != adapter_b
    model.model.layers[0].mlp.down_proj.weight.data.neg_()
    invalidate_model_prefix_cache(model)
    assert adapter_b != PrefixCacheKey.from_tokens([1, 2], model=model)


def test_speculative_baseline_preserves_the_original_prefix_hit_state(model):
    ids = torch.tensor([[10, 20, 30, 40]])
    store = PrefixSnapshotCache()
    decoder = TransactionalSpeculativeDecoder(model, NGramPromptLookupProposer(), draft_k=2)
    cold = decoder.generate(ids, max_new_tokens=2, prefix_cache=store, measure_baseline=True)
    assert not cold['cache_hit'] and cold['metrics'].ordinary_cache_hit is False
    warm = decoder.generate(ids, max_new_tokens=2, prefix_cache=store, measure_baseline=True)
    assert warm['cache_hit'] and warm['metrics'].ordinary_cache_hit is True
    assert store.hits == 1  # baseline uses a separate store and cannot inflate serving hit counts


def test_speculative_unequal_stopping_lengths_are_not_speedup_evidence(model, monkeypatch):
    import serving.speculative as speculative
    original = speculative.ordinary_generate
    def shorter_baseline(*args, **kwargs):
        result = original(*args, **kwargs)
        result['tokens'] = result['tokens'][:-1]
        return result
    monkeypatch.setattr(speculative, 'ordinary_generate', shorter_baseline)
    result = TransactionalSpeculativeDecoder(model, NGramPromptLookupProposer()).generate(torch.tensor([[10, 20, 30, 40]]), max_new_tokens=3, measure_baseline=True)
    assert result['metrics'].ordinary_emitted_tokens == 2
    assert result['metrics'].net_speedup_achieved is None


@pytest.mark.parametrize('speculative_mode', [False, True])
def test_generation_respects_tokenizer_vocab_boundary(model, monkeypatch, speculative_mode):
    from serving.speculative import ordinary_generate
    forward = model.forward
    def with_padded_logits(*args, **kwargs):
        output = forward(*args, **kwargs)
        output.logits[..., 64:] = 100
        return output
    monkeypatch.setattr(model, 'forward', with_padded_logits)
    generate = TransactionalSpeculativeDecoder(model, NGramPromptLookupProposer()).generate if speculative_mode else lambda ids, **kw: ordinary_generate(model, ids, **kw)
    result = generate(torch.tensor([[10, 20, 30, 40]]), max_new_tokens=4, sampling_vocab_size=64)
    assert all(token < 64 for token in result['tokens'])


@pytest.mark.parametrize('draft_kind', ['exact', 'ngram'])
@pytest.mark.parametrize('layout', ['offset', 'padded', 'mrope'])
def test_speculative_position_protocol_matches_ordinary_state(model, draft_kind, layout):
    ids = torch.tensor([[10, 20, 30, 40, 50, 60]])
    mask = torch.ones_like(ids)
    pos = torch.arange(100, 106).view(1, -1)
    if layout == 'padded':
        mask[:, :2] = 0
        pos = (mask.cumsum(-1) - 1).clamp_min(0)
    elif layout == 'mrope':
        pos = pos[None].expand(4, 1, -1).clone()
        pos[1] += 20
        pos[2] += 40
        pos[3] += 60
    next_pos = pos[..., -1:] + 1
    with torch.no_grad():
        ref = model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=True)
        tokens = []
        for i in range(6):
            logits = ref.logits[0, -1].clone()
            if tokens:
                logits[list(set(tokens))] -= 0.5
            token = int(logits.argmax())
            tokens.append(token)
            ref = model(input_ids=torch.tensor([[token]]), position_ids=next_pos + i, past_key_values=ref.past_key_values, use_cache=True)
        proposer = ModelDraftProposer(model) if draft_kind == 'exact' else NGramPromptLookupProposer()
        result = TransactionalSpeculativeDecoder(model, proposer, draft_k=3).generate(ids, attention_mask=mask, position_ids=pos, max_new_tokens=6, presence_penalty=0.5)
    assert result['tokens'] == tokens
    torch.testing.assert_close(result['last_logits'], ref.logits[:, -1:], atol=2e-5, rtol=2e-5)
    assert_same_cache(result['cache'], ref.past_key_values)


def test_speculative_costs_include_sampling_and_baseline_is_explicit(model):
    ids = torch.tensor([[10, 20, 30, 40]])
    decoder = TransactionalSpeculativeDecoder(model, NGramPromptLookupProposer(), draft_k=2)
    result = decoder.generate(ids, max_new_tokens=4, temperature=0.7, measure_baseline=True)
    metrics = result['metrics']
    assert metrics.acceptance_seconds > 0
    assert metrics.baseline_measured and metrics.ordinary_generation_seconds > 0
    assert metrics.generation_wall_seconds >= metrics.decode_wall_seconds > 0
    parts = sum((metrics.draft_seconds, metrics.verify_seconds, metrics.snapshot_restore_seconds, metrics.replay_seconds, metrics.acceptance_seconds, metrics.overhead_seconds))
    assert parts == pytest.approx(metrics.decode_wall_seconds)
    assert metrics.net_speedup_achieved == (metrics.generation_wall_seconds < metrics.ordinary_generation_seconds)
    assert metrics.workspace_bytes >= sum(metrics.workspace_components.values())
    unmeasured = decoder.generate(ids, max_new_tokens=1)['metrics']
    assert not unmeasured.baseline_measured and unmeasured.net_speedup_achieved is None


def test_mtp_requires_real_tensor_and_implemented_execution(model, tmp_path):
    model.mtp = torch.nn.Linear(1, 1)
    assert not audit_speculative_draft_support(model)['usable_builtin_mtp']
    (tmp_path / 'config.json').write_text(json.dumps({'mtp_num_hidden_layers': 1}))
    (tmp_path / 'fake.safetensors').write_bytes(b'not safetensors')
    (tmp_path / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': {'mtp.weight': 'fake.safetensors'}}))
    assert not audit_speculative_draft_support(tmp_path)['mtp_weights_present']


@pytest.mark.parametrize('draft_k', [0, 3])
def test_engine_real_requests_use_prefix_and_speculative_paths(model, draft_k):
    from inference import Engine
    class Tokenizer:
        pad_token_id = 0
        def __len__(self): return model.config.vocab_size
        def __call__(self, texts, **kwargs): return {'input_ids': [[10, 20, 30, 40] for _ in texts]}
        def decode(self, ids, **kwargs): return ' '.join(map(str, ids))
    engine = Engine.__new__(Engine)
    engine.model, engine.tokenizer, engine.torch = model, Tokenizer(), torch
    engine.device, engine.batch, engine.backend = torch.device('cpu'), 1, 'torch'
    engine.load_seconds, engine.operators = 0.0, {}
    engine.configure_serving(prefix_cache=True, prefix_cache_stride=2, speculative_draft_k=draft_k)
    callbacks = []
    rows, metrics = engine.generate([{'prompt_text': 'first'}, {'prompt_text': 'second'}], cap=5, temperature=0, mechanical=False, on_tokens=lambda attempt, toks: callbacks.append((attempt, toks)))
    assert len(rows) == 2 and all(row['generated_tokens'] == 5 for row in rows)
    assert rows[0]['response_ids'] == rows[1]['response_ids']
    assert metrics['prefix_cache_hits'] >= 1
    assert metrics['speculative_requests'] == (2 if draft_k else 0)
    assert sum(len(toks) for _, toks in callbacks) == 10
