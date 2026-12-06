# Portions adapted from vLLM Qwen3.5; licensed under Apache-2.0.
# Copyright contributors to the vLLM project.
from pathlib import Path
from types import SimpleNamespace
import sys
import torch
try:
    from vllm import ModelRegistry
    from vllm.forward_context import get_forward_context
    from vllm.model_executor.layers.mamba.abstract import MambaBase
    from vllm.model_executor.models.qwen3_5 import Qwen3_5ForCausalLM, Qwen3_5DecoderLayer
    from vllm.model_executor.model_loader.weight_utils import default_weight_loader
    from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
except ImportError:
    ModelRegistry = None
    get_forward_context = None
    MambaBase = object
    Qwen3_5ForCausalLM = torch.nn.Module
    Qwen3_5DecoderLayer = torch.nn.Module
    default_weight_loader = None
    MambaAttentionBackendEnum = SimpleNamespace(GDN_ATTN="gdn_attn")
from configuration_edgerock import LayerMemorySpec
from modeling_edgerock import IndependentGQAMemory, IndependentMemoryState, Qwen3_5TextRotaryEmbedding


def register():
    ModelRegistry.register_model('EdgeRockForCausalLM', 'vllm_edgerock:EdgeRockForCausalLM')


def validate_serving_layer_specs(config) -> dict[int, LayerMemorySpec]:
    swa_layers = [int(i) for i in getattr(config, 'fixed_memory_swa_layers', ())]
    specs: dict[int, LayerMemorySpec] = {}
    for idx in swa_layers:
        if hasattr(config, 'get_layer_memory_spec'):
            specs[idx] = config.get_layer_memory_spec(idx)
        else:
            specs[idx] = LayerMemorySpec(
                window=int(config.fixed_memory_swa_window),
                capacity=int(config.independent_memory['capacity']),
                max_commit_chunk=int(config.independent_memory['max_commit_chunk']),
            )
    windows = {s.window for s in specs.values()}
    if len(windows) > 1:
        raise ValueError(
            f'Heterogeneous SWA window sizes {sorted(windows)} are not supported by uniform serving page tables; '
            'keep window uniform and vary per-layer anchor capacity K_l.'
        )
    if hasattr(config, 'get_memory_settings'):
        settings = config.get_memory_settings()
        if settings.get('writer_mode') == 'shared_swa_kv' and any(spec.enabled for spec in specs.values()):
            raise ValueError('shared_swa_kv requires native EdgeRock SWA projections; use the native Engine.')
        if str(settings.get('admission_timing', 'arrival')) == 'block_end':
            raise ValueError('Serving adapter does not support admission_timing="block_end"; use arrival/write_time.')
        if bool(settings.get('feedback_enabled', False)):
            raise ValueError('Serving adapter does not support feedback_enabled=True in CUDA kernel decode.')
        if int(settings.get('quota_recent_slots', 0) or 0) != 0:
            raise ValueError('Serving adapter does not support quota_recent_slots > 0 in CUDA kernel decode.')
        if float(settings.get('age_decay_lambda', 0.0) or 0.0) != 0.0:
            raise ValueError('Serving adapter does not support age_decay_lambda != 0 in CUDA kernel decode.')
        if str(settings.get('admission_policy', 'learned')) != 'learned':
            raise ValueError('Serving adapter currently supports admission_policy="learned" only in CUDA kernel decode.')
    return specs


def memory_shapes(config, layer_idx=None):
    groups, dim = config.num_key_value_heads, config.head_dim
    specs = validate_serving_layer_specs(config)
    if layer_idx is not None and int(layer_idx) in specs:
        spec = specs[int(layer_idx)]
        capacity, chunk = spec.capacity, spec.max_commit_chunk
    elif specs:
        capacity = max(s.capacity for s in specs.values())
        chunk = max(s.max_commit_chunk for s in specs.values())
    else:
        capacity, chunk = config.independent_memory['capacity'], config.independent_memory['max_commit_chunk']
    return ((2 * groups * (capacity + chunk) * dim,), (groups * (2 * capacity + chunk) + 4,))


class EdgeRockMemory(IndependentGQAMemory, MambaBase):
    def __init__(self, config, vllm_config, prefix, layer_idx=None):
        IndependentGQAMemory.__init__(self, config, layer_idx=layer_idx)
        self.prefix = prefix
        self.state_shapes = memory_shapes(config)
        self.state_dtype = (vllm_config.model_config.dtype, torch.float32)
        self.rotary_emb = Qwen3_5TextRotaryEmbedding(config)
        self.backend = 'cuda' if torch.version.hip is None else 'torch'
        if self.backend == 'cuda':
            sys.path.insert(0, str(Path(__file__).parent / 'runtime'))
        vllm_config.compilation_config.static_forward_context[prefix] = self

    @property
    def mamba_type(self):
        return MambaAttentionBackendEnum.GDN_ATTN

    def get_state_shape(self):
        return self.state_shapes

    def get_state_dtype(self):
        return self.state_dtype

    def state(self):
        values, meta = self.kv_cache
        batch, groups, capacity, chunk, dim = values.shape[0], self.groups, self.capacity, self.max_chunk, self.dim
        tensors = []
        offset = 0
        for width in (capacity, capacity, chunk, chunk):
            size = groups * width * dim
            tensors.append(values[:, offset:offset+size].view(batch, groups, width, dim))
            offset += size
        width = groups * capacity
        p_width = groups * chunk
        scores = meta[:, :width].view(batch, groups, capacity)
        positions = meta[:, width:2*width].view(torch.int32).view(batch, groups, capacity)
        pending_scores = meta[:, 2*width:2*width+p_width].view(batch, groups, chunk)
        count = meta[:, -4:-2].view(torch.int64).squeeze(-1)
        total = meta[:, -2:].view(torch.int64).squeeze(-1)
        return IndependentMemoryState(tensors[0], tensors[1], scores, positions, tensors[2], tensors[3], pending_scores, count, total)

    def forward(self, hidden, positions):
        metadata = get_forward_context().attn_metadata
        angles = positions.unsqueeze(0).expand(3, -1) if positions.ndim == 1 else positions
        embeddings = self.rotary_emb(hidden.unsqueeze(0), angles[:, None])
        if metadata is None:
            return super().forward(hidden.unsqueeze(0), embeddings).squeeze(0)
        metadata = metadata[self.prefix]
        indices = metadata.non_spec_state_indices_tensor.long()
        pool = self.state()
        output = torch.empty_like(hidden)
        n = metadata.num_decodes
        if n:
            dec_indices = indices[:n]
            valid_mask = dec_indices >= 0
            state = pool if self.backend == 'cuda' else pool.select(dec_indices.clamp_min(0))
            local_angles = tuple(x[:, :n].transpose(0, 1) for x in embeddings)
            output[:n] = super().forward(hidden[:n, None], local_angles,
                attention_mask=None if self.backend == 'cuda' else valid_mask[:, None],
                cache_layer=SimpleNamespace(memory_state=state),
                state_indices=dec_indices if self.backend == 'cuda' else None).squeeze(1)
            if self.backend != 'cuda':
                valid_rows = valid_mask.nonzero(as_tuple=False).flatten()
                if valid_rows.numel() > 0:
                    pool.scatter_(state, dec_indices[valid_rows], valid_rows)
        starts = metadata.non_spec_query_start_loc.tolist() if metadata.num_prefills else ()
        for i in range(n, len(starts)-1):
            start, stop = starts[i:i+2]
            if stop == start:
                continue
            state = pool.select(indices[i:i+1])
            if positions[..., start].reshape(-1)[0].item() == 0:
                state.reset_()
            holder = SimpleNamespace(memory_state=state)
            output[start:stop] = super().forward(hidden[None, start:stop],
                tuple(x[:, start:stop] for x in embeddings), cache_layer=holder).squeeze(0)
            pool.scatter_(holder.memory_state, indices[i:i+1], torch.zeros(1, device=hidden.device, dtype=torch.long))
        return output


class EdgeRockDecoderLayer(Qwen3_5DecoderLayer):
    def forward(self, hidden_states, residual, positions=None, **kwargs):
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        hidden_states = self.self_attn(hidden_states=hidden_states, positions=positions) + self.memory(residual, positions)
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        return self.mlp(hidden_states), residual


class EdgeRockForCausalLM(Qwen3_5ForCausalLM):
    supports_lora = False
    supports_eagle3 = False

    def __init__(self, *, vllm_config, prefix=''):
        if vllm_config.speculative_config or vllm_config.cache_config.enable_prefix_caching:
            raise NotImplementedError('EdgeRock currently requires speculative decoding and prefix caching disabled.')
        config = vllm_config.model_config.hf_text_config
        specs = validate_serving_layer_specs(config)
        self._memory_prefix = None
        self._native_decode = [False]
        config.model_type = 'qwen3_5_text'
        vllm_config.cache_config.sliding_window = next(iter(specs.values())).window if specs else config.fixed_memory_swa_window
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        for index in config.fixed_memory_swa_layers:
            if self.model.start_layer <= index < self.model.end_layer and specs.get(int(index), LayerMemorySpec(1024, 1024, 256)).enabled:
                layer = self.model.layers[index]
                layer.__class__ = EdgeRockDecoderLayer
                layer.memory = EdgeRockMemory(config, vllm_config, f'{prefix + "." if prefix else ""}model.layers.{index}.memory', layer_idx=index)
                self._memory_prefix = layer.memory.prefix

    def forward(self, *args, **kwargs):
        metadata = get_forward_context().attn_metadata
        self._native_decode[0] = self._memory_prefix is not None and metadata is not None and metadata[self._memory_prefix].num_prefills == 0
        try:
            return super().forward(*args, **kwargs)
        finally:
            self._native_decode[0] = False

    @classmethod
    def get_mamba_state_shape_from_config(cls, vllm_config):
        return memory_shapes(vllm_config.model_config.hf_text_config)

    def load_weights(self, weights):
        parameters = dict(self.named_parameters())
        loaded = set()
        def ordinary_weights():
            for name, value in weights:
                if '.memory.' in name:
                    if name in parameters:
                        default_weight_loader(parameters[name], value)
                        loaded.add(name)
                else:
                    yield name, value
        loaded.update(super().load_weights(ordinary_weights()))
        if torch.version.hip is None:
            from model.inference_kernels import enable_independent_memory_packed_projections, enable_native_rmsnorm_inference, enable_framework_rmsnorm_inference
            from vllm.model_executor.layers.layernorm import GemmaRMSNorm
            enable_independent_memory_packed_projections(self)
            enable_native_rmsnorm_inference(self, torch_tree=True)
            enable_framework_rmsnorm_inference(self, GemmaRMSNorm)
        return loaded
