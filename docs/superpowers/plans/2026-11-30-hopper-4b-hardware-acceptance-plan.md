# EdgeRock-4B Hopper (SM90) 真机与全尺寸权重验收实施计划

> **适用范围：** 补齐 2026-11 维护升级（P0–P3 与 2026-11-30 审查修复）的遗留项 #1 —— 在 NVIDIA Hopper (SM90) GPU 上加载真实 `EdgeRock-4B` 权重，完成默认 CUDA `fast`/`reference` 推理、Triton 记忆内核、单请求前缀缓存/投机解码、多模态与四套评测流水线以及 vLLM/SGLang 原生服务框架的上机验收。  
> **前置基线：** 工作区已完成全部 104 项 CPU 回归测试（`104 passed`），冻结补丁 `runtime/optimizations/*.py` 哈希与 `modeling_edgerock.py` 源码锚点均未破坏。  
> **参考文档：** [USAGE.md](../../../USAGE.md) · [docs/runtime.md](../../runtime.md) · [docs/hardware-requirements.md](../../hardware-requirements.md) · [runtime/optimizations/SOURCE.json](../../../runtime/optimizations/SOURCE.json)

---

## 一、目标与验收边界

本计划旨在验证以下 **6 个无法在无卡 CPU 环境中覆盖的真实运行维度**：

1. **P0 修复真机验证（默认 Hopper `fast` / `reference` / `torch`）：** 验证 [modeling_edgerock.py](../../../modeling_edgerock.py#L864-L867) 的 `_query_scores` 2 参调用与冻结补丁 [b1_bf16_fusions.py](../../../runtime/optimizations/b1_bf16_fusions.py#L116-L154) 在真实 Hopper `B=1` / `B=32` / `B=512` 下零崩溃且输出等价。
2. **`SOURCE.json` 正式资格复验：** 在 `B=1` 与 `B=512`（`4K+2K`）及 `B=1`（`128K+4K`）下复测吞吐、重复性哈希、峰值显存与 B=512 权重共享（节省 `4.95 GiB`），同时验证 `--workload-mode` 四类负载在 CUDA 上的真实停止与动态补槽行为。
3. **P1/P2 实验特性 CUDA Triton 内核验证：** 在真实 BF16 CUDA 上验证 `null_logit_mode="capacity_aware"`（Triton `indexed_gqa` / `committed_gqa`）、`two_hop_enabled=True`、`writer_mode="identity"` 打包投影以及 `72.00 MiB` 等预算异构层容量。
4. **原生单请求服务路径（`--prefix-cache` 与 `--speculative-draft-k`）：** 验证 [inference.py](../../../runtime/inference.py#L332-L344) 传递 `attention_mask=None` 后保活 `flash_swa`（`all_valid_host=True`）、多轮对话增量前缀写回与 TTFT 加速，以及投机解码跨 `256` token 提交边界的贪心等价与真实墙钟成本。
5. **多模态视觉与四套评测闭环冒烟：** 实测 `Qwen3_5VisionModel`（4D MRoPE + `prefill_context`）以及 `stress` / `text` / `memory` / `vision` 四套 `evaluate -> worker -> score` 流水线（含 `g++` C++ 验证器与 `n_boot=1000` 簇级置信区间）。
6. **外部服务框架真机验收（vLLM & SGLang）：** 在真实服务进程中验证 CUDA Graph 填充批次（`BS=3 -> 4` 触发 `PAD_SLOT_ID = -1`）、跨多轮 `256` token 提交的长生成、EOS 后的 Mamba/RMA 槽位复用，以及逐层关闭 RMA 时的权重加载守卫。

---

## 二、硬件资源清单

| 资源项 | 单卡核心验收配置（**必选最低配置**） | 多卡全量评测配置（**可选扩展**） | 关键约束说明 |
| :--- | :--- | :--- | :--- |
| **GPU 型号与架构** | **1 × NVIDIA Hopper 80GB**（H100 / H800 / H200，Compute Capability **SM90 `9.0`**） | **8 × H100 / H800 80GB** | **硬性约束：** [inference.py](../../../runtime/inference.py#L36-L38) 仅对 SM90 自动启用 CUDA 优化后端；`runtime/fla_h100/` 针对 H100 调参；视觉链路 [vision.py](../../../runtime/vision.py#L58) 写死 `auto` + CUDA。H20（96GB, SM90）可完成功能与显存验收，但吞吐不可直接对标 H100/H800；A100（SM80）/ 4090（SM89）不满足验收要求。 |
| **单卡显存（VRAM）** | **≥ 80 GB** | **≥ 80 GB / 卡** | `B=1` 4K+2K 峰值 `14.27 GiB`；`B=1` 128K+128K 约 `16.02 GiB`；`B=512` 4K+2K 分配峰值 `63.55 GiB`（预留约 `67–70 GiB`），必须 80GB 级显存。 |
| **操作系统** | **Linux x86-64**（Ubuntu 22.04 / 24.04 LTS） | Linux x86-64 | [evaluate.py](../../../runtime/evaluate.py) 打分强制 `mp.get_context('fork')`；容器需支持 `--ipc=host` 与 NVIDIA Container Toolkit。 |
| **CPU 核心** | **≥ 16 核**（推荐 32 核） | **≥ 64 vCPU**（推荐 128+） | `run.py evaluate/score` 默认 `--cpu-workers 160` + 56 个验证器进程；小核数机器**必须显式传 `--cpu-workers 16`**。 |
| **系统内存（RAM）** | **≥ 64 GB**（跑 B=512 与视觉推荐 **≥ 128 GB**） | **≥ 256 GB** | 权重加载、B=512 批处理、图像并发解码与多进程打分需要充足宿主机内存。 |
| **本地磁盘（NVMe SSD）** | **≥ 150 GB 可用空间** | **≥ 300 GB 可用空间** | 文本权重 ~9 GB + 视觉权重 ~2 GB + `evaluation_data/*` ~20–50 GB + Docker/三套 Conda 环境 ~45 GB + 验收输出 ~30 GB。 |
| **系统基础依赖** | CUDA Toolkit `12.8` 或 `13.0`（`CUDA_HOME=/usr/local/cuda`）、NVIDIA 驱动（支持 CUDA 12.8/13.0）、`git`、`g++`、`curl`、`jq`、`ninja` | 同左 | `g++` 为 [code_verifier.py](../../../runtime/evaluation/code_verifier.py) 执行 C++ 评测题所必需；`ninja` 加速 `causal-conv1d` / `flash-attn` 编译。 |

---

## 三、软件栈与三套隔离环境准备

> [!CAUTION]
> **必须严格隔离三套 Python 环境（Native / vLLM / SGLang），严禁混装！**  
> 原因：原生 Hopper 运行时绑定仓库内置的 `./wheels/transformers-5.7.0.dev0-py3-none-any.whl` 与 `fla-core==0.5.1` / `tilelang==0.1.9` / `causal-conv1d==1.6.2.post1`；而 vLLM 依赖 `transformers==5.16.1` + `PyTorch 2.13+cu130`，SGLang 依赖 `transformers==5.12.1` + `PyTorch 2.13+cu130`。混装必然导致 `transformers` 版本冲突或 CUDA ABI 崩溃。

### 环境 A：原生 Hopper 运行时与评测环境（`edgerock-native`）

**方式 A1（推荐：基于仓库 `Dockerfile` 构建镜像）**

```bash
# 在仓库根目录执行
docker build -t edgerock-runtime:hopper-20261130 .

# 【关键校验】requirements.txt 未包含 flash-attn，且 Dockerfile 使用 --no-deps 安装本包，
# 必须确认基础镜像 nvcr.io/nvidia/pytorch:26.03-py3 已自带 flash_attn>=2.8,<3 且含 g++
docker run --rm --gpus all --ipc=host edgerock-runtime:hopper-20261130 \
  --version 2>/dev/null || true
docker run --rm --gpus all --ipc=host --entrypoint bash edgerock-runtime:hopper-20261130 -lc '
  python -c "import torch, triton, fla, flash_attn, causal_conv1d, tilelang; print(\"torch:\", torch.__version__, \"cap:\", torch.cuda.get_device_capability(), \"flash_attn:\", flash_attn.__version__)"
  which g++ && g++ --version | head -n 1
'
```

> [!WARNING]
> 若上述自检提示 `ModuleNotFoundError: No module named 'flash_attn'` 或缺少 `g++` / `pytest`，请基于该镜像追加一层（或在宿主机环境 A2 中执行）：
> ```bash
> apt-get update && apt-get install -y --no-install-recommends g++ curl jq
> MAX_JOBS=8 python -m pip install --no-cache-dir --no-build-isolation "flash-attn>=2.8,<3" pytest
> ```

**方式 A2（宿主机裸机 Conda 环境，历史验收基准：`H800 + PyTorch 2.11.0+cu130 + cuDNN 91900`）**

```bash
conda create -n edgerock-native python=3.12 -y
conda activate edgerock-native

# 1. 先安装与本机 CUDA 匹配的 PyTorch（参考 cu130 / cu128，要求 torch>=2.6）
#    示例（按本机 CUDA Toolkit 版本调整 index-url）：
#    python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install ninja packaging wheel setuptools>=77 pytest

# 2. 编译安装锁定依赖（含内置 transformers-5.7.0.dev0 wheel、fla-core、tilelang、causal-conv1d 与评测依赖）
export CUDA_HOME=/usr/local/cuda
CAUSAL_CONV1D_FORCE_BUILD=TRUE python -m pip install --no-build-isolation -r requirements.txt

# 3. 补齐 flash-attn（必须 >=2.8,<3）
MAX_JOBS=8 python -m pip install --no-build-isolation "flash-attn>=2.8,<3"

# 4. 以 --no-deps 可编辑模式安装本仓库
python -m pip install --no-deps --no-build-isolation -e .
```

---

### 环境 B：vLLM 原生服务适配器环境（`edgerock-vllm`）

- **参考已验证版本（[USAGE.md](../../../USAGE.md#L159)）：** Python `3.12`、`PyTorch 2.13.0+cu130`、`vllm==0.28.1rc1.dev13+g76c0c6530`（或同等支持 Qwen3.5 GDN / Mamba v1 的 vLLM `>= 0.28`）、`transformers==5.16.1`。

```bash
conda create -n edgerock-vllm python=3.12 -y
conda activate edgerock-vllm

# 1. 按 vLLM 官方 Hopper CUDA wheel 安装 vLLM、PyTorch 2.13+cu130 与 transformers==5.16.1
#    （请勿安装本仓库 requirements.txt 或 transformers-5.7.0.dev0 wheel）

# 2. 注册 vllm.general_plugins 入口（edgerock = vllm_edgerock:register）
python -m pip install --no-deps --no-build-isolation -e .

# 3. 验证插件可发现
python -c "from importlib.metadata import entry_points; print([ep for ep in entry_points(group='vllm.general_plugins') if ep.name == 'edgerock'])"
```

---

### 环境 C：SGLang 原生服务适配器环境（`edgerock-sglang`）

- **参考已验证版本（[USAGE.md](../../../USAGE.md#L178)）：** Python `3.12`、`PyTorch 2.13.0+cu130`、`sglang==0.5.20`、`transformers==5.12.1`。

```bash
conda create -n edgerock-sglang python=3.12 -y
conda activate edgerock-sglang

# 1. 按 SGLang 官方说明安装 sglang==0.5.20（含 FA3 与 Triton linear-attn 依赖）与 transformers==5.12.1
#    （请勿安装本仓库 requirements.txt 或 transformers-5.7.0.dev0 wheel）

# 2. 以 --no-deps 挂载本仓库（暴露 sglang_models 包）
python -m pip install --no-deps --no-build-isolation -e .

# 3. 验证外部模型包可导入
SGLANG_EXTERNAL_MODEL_PACKAGE=sglang_models python -c "import sglang_models.edgerock as m; print(m.EdgeRockForCausalLM)"
```

---

## 四、权重下载与本地修复代码同步（关键易错步）

```bash
# 在 edgerock-native 环境中执行，创建统一输出根目录
export ACCEPT_DIR="outputs/hw-acceptance-$(date +%Y%m%d)"
mkdir -p "$ACCEPT_DIR"

# 1. 下载 EdgeRock-4B 文本权重、视觉前端权重与评测数据（若国内网络慢可改用 ModelScope rockmatrix/EdgeRock）
hf download rockmatrix-ai/EdgeRock --local-dir checkpoints/EdgeRock-4B \
  --include '*.safetensors' '*.json' '*.jinja' 'tokenizer*' 'vocab*' 'merges*' 'vision/*' 'evaluation_data/*'

# 2. 【强制覆盖】将当前工作区修复后的配置与模型源码同步覆盖到权重目录
cp config.json configuration_edgerock.py modeling_edgerock.py checkpoints/EdgeRock-4B/

# 3. 校验同步一致（严禁跳过！）
cmp -s config.json checkpoints/EdgeRock-4B/config.json && \
cmp -s configuration_edgerock.py checkpoints/EdgeRock-4B/configuration_edgerock.py && \
cmp -s modeling_edgerock.py checkpoints/EdgeRock-4B/modeling_edgerock.py && \
echo "CHECKPOINT CODE SYNC OK"
```

> [!IMPORTANT]
> 远端 Hugging Face 仓库 `rockmatrix-ai/EdgeRock` 中的 `configuration_edgerock.py` 与 `modeling_edgerock.py` 为旧版本。**如果忘记执行上述 `cp` 覆盖**，通过 `--trust-remote-code` 加载的 Transformers / vLLM / SGLang 进程仍会加载未修复的旧代码，导致测试结果失真。

---

## 五、分阶段真机验收执行计划

每阶段使用独立子目录落盘结果，按序推进；任一阻断阶段失败应先定位根因再继续下一阶段。

### Phase 0：宿主机、CUDA 依赖与 104 项单元测试基线（`edgerock-native`）

- [ ] **0.1 硬件与依赖自检：**
  ```bash
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
  nvcc --version | tail -n 2
  python -c "
  import torch, triton, fla, flash_attn, causal_conv1d, tilelang
  print('PyTorch:', torch.__version__, 'CUDA:', torch.version.cuda, 'cuDNN:', torch.backends.cudnn.version())
  print('Device:', torch.cuda.get_device_name(0), 'Capability:', torch.cuda.get_device_capability(0))
  assert torch.cuda.get_device_capability(0) == (9, 0), 'Expected Hopper SM90'
  "
  ```
- [ ] **0.2 单元测试与账本基线：**
  ```bash
  PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider
  PYTHONDONTWRITEBYTECODE=1 python -I run.py audit --model checkpoints/EdgeRock-4B --batch 1 > "$ACCEPT_DIR/audit-b1.json"
  git diff runtime/optimizations/*.py
  ```
- **通过标准：**
  - GPU Compute Capability 必须为 `(9, 0)`，`fla`/`flash_attn`/`causal_conv1d`/`tilelang` 全部导入成功。
  - `pytest` 输出 **`104 passed, 0 failed`**。
  - `audit-b1.json` 中 `rma_parameters.total == 372310272`、`persistent_history_bytes == 102506680`（`97.76 MiB`），且 `git diff runtime/optimizations/*.py` 为空。

---

### Phase 1：P0 阻断修复真机验证 —— Hopper `fast` / `reference` / `torch` 对照（`edgerock-native`）

- [ ] **1.1 单请求默认 `--backend cuda --profile fast`（直击 `b1_bf16_fusions.fused_query` 3 参修复）：**
  ```bash
  python -I run.py demo --model checkpoints/EdgeRock-4B \
    --backend cuda --profile fast --batch 1 \
    --prompt 'Compute 17 × 23.' --max-new-tokens 1024 \
    --output "$ACCEPT_DIR/p1-demo-fast"
  ```
- [ ] **1.2 单请求 `--backend cuda --profile reference` 与 `--backend torch --device cuda` 贪心对照：**
  ```bash
  printf '{"prompt":"Compute 17 × 23.","max_tokens":512}\n' > "$ACCEPT_DIR/p1-one.jsonl"
  for cfg in "cuda fast" "cuda reference" "torch reference"; do
    read -r backend profile <<< "$cfg"
    python -I run.py generate --model checkpoints/EdgeRock-4B \
      --backend "$backend" --profile "$profile" --batch 1 \
      --input "$ACCEPT_DIR/p1-one.jsonl" --max-new-tokens 512 \
      --output "$ACCEPT_DIR/p1-gen-${backend}-${profile}"
  done
  ```
- [ ] **1.3 批量动态补槽验证（`B=32`，64 条提示词，触发 `cuda_graph_generate_top20_dynamic_refill`）：**
  ```bash
  python -c 'import json; print("\n".join(json.dumps({"prompt": f"Compute {10+i} × {20+i}.", "max_tokens": 512}) for i in range(64)))' > "$ACCEPT_DIR/p1-b32.jsonl"
  python -I run.py generate --model checkpoints/EdgeRock-4B \
    --backend cuda --profile fast --batch 32 \
    --input "$ACCEPT_DIR/p1-b32.jsonl" --max-new-tokens 512 \
    --output "$ACCEPT_DIR/p1-gen-b32-fast"
  ```
- **通过标准：**
  - `p1-demo-fast` 全程零异常（无 `TypeError: fused_query() takes 3 positional arguments`），`metrics.json` 含 `operators.selected_bf16_fusions == true`、GDN 状态为 `bf16_non_anchor`，输出含合法 `</think>` 与正确答案 `391`。
  - 三组单请求生成均正常闭合并得出 `391`；`p1-gen-b32-fast/metrics.json` 中 `stream_committed_groups == 64`、`refilled == 32`。

---

### Phase 2：固定长度基准、`B=512` 权重共享与四类负载验收（`edgerock-native`）

- [ ] **2.1 `B=1` 与 `B=512` 正式资格复验（`4K` 输入 + `2K` 输出，各跑 3 个独立进程，对齐 [SOURCE.json](../../../runtime/optimizations/SOURCE.json#L65-L120)）：**
  ```bash
  for b in 1 512; do
    for r in 1 2 3; do
      python -I run.py benchmark --model checkpoints/EdgeRock-4B \
        --backend cuda --profile fast --batch "$b" \
        --prefill 4096 --max-new-tokens 2048 --k 1 \
        --output "$ACCEPT_DIR/p2-bench-b${b}-4k-2k-r${r}.json"
    done
  done
  ```
- [ ] **2.2 128K 长上下文恒定显存验证（`B=1`，`128K` 输入 + `4K` 输出）：**
  ```bash
  python -I run.py benchmark --model checkpoints/EdgeRock-4B \
    --backend cuda --profile fast --batch 1 \
    --prefill 131072 --max-new-tokens 4096 \
    --output "$ACCEPT_DIR/p2-bench-b1-128k-4k.json"
  ```
- [ ] **2.3 四类 `--workload-mode` CUDA 实测（`B=8`，`2K` 输入 + `512` 输出）：**
  ```bash
  for mode in fixed_shared unique_prompts natural_stop mixed_length; do
    python -I run.py benchmark --model checkpoints/EdgeRock-4B \
      --backend cuda --profile fast --batch 8 \
      --prefill 2048 --max-new-tokens 512 --workload-mode "$mode" \
      --output "$ACCEPT_DIR/p2-workload-${mode}.json"
  done
  ```
- **通过标准：**
  - `B=1` 三次重复：`peak_allocated_gib <= 15.0 GiB`（参考基线 `14.27 GiB`），中位 `end_to_end_output_tokens_per_second` 在参考区间 `200–235 tok/s`（H800 基线 `210.7 tok/s`）。
  - `B=512` 三次重复：`operators.bitwise_weight_checks` 全部为 `true`、`shared_bf16_weight_bytes == 5315022848`（`4.95 GiB`）、`peak_allocated_gib <= 65.5 GiB`（参考基线 `63.55 GiB`），中位 TPS 在 `8,000–8,400 tok/s`（H800 基线 `8,217 tok/s`）。
  - `B=1 128K+4K`：`peak_allocated_gib <= 18.0 GiB`，证明长上下文显存保持 $O(1)$ 有界。
  - 四种 `--workload-mode` 全部退出码 `0`，`mixed_length` 的 `refilled > 0`、`unique_prefill_tokens` 与实际有效长度一致。

---

### Phase 3：P1/P2 实验特性 CUDA Triton 内核真机验证（`edgerock-native`）

- [ ] **3.1 在 GPU 上验证容量感知空项 Triton 核、两跳读取、Identity Writer 打包与异构 72 MiB 容量：**
  ```bash
  PYTHONPATH=.:runtime python -I - <<'PY'
  import copy, torch
  from configuration_edgerock import EdgeRockConfig
  from modeling_edgerock import EdgeRockForCausalLM, make_capacity_schedule
  from model.inference_kernels import enable_independent_memory_packed_projections
  from training.ablations import audit_architecture_and_state

  # 1. Triton capacity_aware null_bias (prefill indexed_gqa + decode committed_gqa) vs Torch CUDA BF16
  cfg_base = EdgeRockConfig.from_json_file("checkpoints/EdgeRock-4B/config.json")
  cfg_small = copy.deepcopy(cfg_base)
  cfg_small.num_hidden_layers = 4
  cfg_small.layer_types = ["linear_attention", "linear_attention", "linear_attention", "full_attention"]
  cfg_small.fixed_memory_swa_layers = [3]
  cfg_small.independent_memory = {**cfg_small.get_memory_settings(), "null_logit_mode": "capacity_aware"}

  cfg_cuda = copy.deepcopy(cfg_small); cfg_cuda.backend = "cuda"
  cfg_torch = copy.deepcopy(cfg_small); cfg_torch.backend = "torch"
  torch.manual_seed(0)
  m_cuda = EdgeRockForCausalLM(cfg_cuda).to(device="cuda", dtype=torch.bfloat16).eval()
  m_torch = copy.deepcopy(m_cuda).eval()
  m_torch.config.backend = "torch"
  m_torch.model.layers[3].memory.backend = "torch"
  m_torch.model.layers[3].self_attn.config.backend = "torch"
  torch.nn.init.constant_(m_cuda.model.layers[3].memory.read_scale, 0.8)
  torch.nn.init.constant_(m_torch.model.layers[3].memory.read_scale, 0.8)
  torch.nn.init.constant_(m_cuda.model.layers[3].memory.null_bias, -1.5)
  torch.nn.init.constant_(m_torch.model.layers[3].memory.null_bias, -1.5)

  ids = torch.randint(10, 1000, (1, 520), device="cuda")
  with torch.no_grad():
      out_c = m_cuda(input_ids=ids[:, :516], use_cache=True)
      out_t = m_torch(input_ids=ids[:, :516], use_cache=True)
      dec_c = m_cuda(input_ids=ids[:, 516:517], past_key_values=out_c.past_key_values, use_cache=True)
      dec_t = m_torch(input_ids=ids[:, 516:517], past_key_values=out_t.past_key_values, use_cache=True)
  prefill_diff = (out_c.logits[:, -1] - out_t.logits[:, -1]).abs().max().item()
  decode_diff = (dec_c.logits[:, -1] - dec_t.logits[:, -1]).abs().max().item()
  print(f"capacity_aware Triton vs Torch BF16: prefill_max_diff={prefill_diff:.4f}, decode_max_diff={decode_diff:.4f}")
  assert prefill_diff < 0.15 and decode_diff < 0.15

  # 2. Two-hop zero-gamma equivalence & single-commit on CUDA Triton
  cfg_2h = copy.deepcopy(cfg_cuda)
  cfg_2h.independent_memory = {**cfg_2h.get_memory_settings(), "null_logit_mode": "zero", "two_hop_enabled": True, "two_hop_init_gamma": 0.0}
  m_2h = EdgeRockForCausalLM(cfg_2h).to(device="cuda", dtype=torch.bfloat16).eval()
  with torch.no_grad():
      o2 = m_2h(input_ids=ids[:, :516], use_cache=True)
      d2 = m_2h(input_ids=ids[:, 516:517], past_key_values=o2.past_key_values, use_cache=True)
  assert int(d2.past_key_values.layers[3].memory_state.total.item()) == 517

  # 3. Identity writer packed projection install on CUDA BF16
  cfg_id = copy.deepcopy(cfg_cuda)
  cfg_id.independent_memory = {**cfg_id.get_memory_settings(), "null_logit_mode": "zero", "writer_mode": "identity"}
  m_id = EdgeRockForCausalLM(cfg_id).to(device="cuda", dtype=torch.bfloat16).eval()
  with torch.no_grad():
      before = m_id(input_ids=ids[:, :300], use_cache=False).logits
      enable_independent_memory_packed_projections(m_id)
      after = m_id(input_ids=ids[:, :300], use_cache=False).logits
  pack_diff = (before - after).abs().max().item()
  print(f"identity writer CUDA packed diff={pack_diff:.5f}")
  assert pack_diff < 0.05

  # 4. Heterogeneous 72.00 MiB schedule check on 4B config
  cfg_het = make_capacity_schedule(cfg_base, "early_window_late_anchor")
  ledger = audit_architecture_and_state(cfg_het, batch_size=1)
  assert ledger["memory_ledger"]["attention_kv_config_bound_mib"] == 72.0
  print("Phase 3 CUDA Triton checks PASSED")
  PY
  ```
- **通过标准：** 脚本退出码 `0`，打印 `Phase 3 CUDA Triton checks PASSED`，Triton `indexed_gqa`/`committed_gqa` 带 `null_bias` 与 Torch CUDA BF16 数值对齐，两跳 `total == 517`，`identity` 打包前向零崩溃。

---

### Phase 4：原生单请求前缀快照缓存与投机解码真机测量（`edgerock-native`）

- [ ] **4.1 前缀快照缓存（验证不写 `--batch` 自动默认 `batch=1`、保活 `flash_swa` 与多轮增量命中）：**
  ```bash
  # 构造 3 轮递增长对话（共享 >512 token 系统+历史前缀）
  python -c '
  import json
  sys_block = "Background ledger record: " + " ".join(f"ITEM-{i:03d}=VAL{i:04d}" for i in range(180))
  p1 = sys_block + "\nQuestion 1: What is ITEM-005?"
  p2 = p1 + "\nAnswer 1: VAL0005.\nQuestion 2: What is ITEM-042?"
  p3 = p2 + "\nAnswer 2: VAL0042.\nQuestion 3: What is ITEM-120?"
  with open("'$ACCEPT_DIR'/p4-multiturn.jsonl", "w") as f:
      for p in (p1, p1, p2, p3):
          f.write(json.dumps({"prompt": p, "max_tokens": 128}) + "\n")
  '
  python -I run.py generate --model checkpoints/EdgeRock-4B \
    --backend cuda --profile fast \
    --prefix-cache --prefix-cache-stride 256 \
    --input "$ACCEPT_DIR/p4-multiturn.jsonl" --max-new-tokens 128 \
    --output "$ACCEPT_DIR/p4-prefix-cache"
  ```
- [ ] **4.2 HTTP SSE 服务 + 前缀缓存实测：**
  ```bash
  python -I run.py serve --model checkpoints/EdgeRock-4B \
    --backend cuda --profile fast --batch 1 --prefix-cache --port 8000 \
    > "$ACCEPT_DIR/p4-serve.log" 2>&1 &
  SERVE_PID=$!
  # 等待健康后连续发送两次相同温度=0请求，记录第二次 TTFT / 耗时并比对输出一致
  sleep 20
  for i in 1 2; do
    curl -sS -w "\nHTTP_TIME=%{time_total}\n" http://127.0.0.1:8000/v1/chat/completions \
      -H 'Content-Type: application/json' \
      -d '{"model":"EdgeRock-4B","messages":[{"role":"user","content":"Compute 17 × 23 and explain briefly."}],"temperature":0,"max_tokens":256}' \
      > "$ACCEPT_DIR/p4-http-req${i}.txt"
  done
  kill "$SERVE_PID" && wait "$SERVE_PID" 2>/dev/null || true
  ```
- [ ] **4.3 事务性投机解码真机对照（跨 `256` token 提交边界 + 真实普通基线墙钟对比）：**
  ```bash
  python -I run.py generate --model checkpoints/EdgeRock-4B \
    --backend cuda --profile fast \
    --speculative-draft-k 3 --speculative-measure-baseline \
    --input "$ACCEPT_DIR/p1-one.jsonl" --max-new-tokens 512 \
    --output "$ACCEPT_DIR/p4-speculative"
  ```
- **通过标准：**
  - `p4-prefix-cache/metrics.json`：`prefix_cache_hits == 3`（第 2 次完全命中 + 第 3/4 次多轮增量命中），且第 1、2 次输出完全一致。
  - `p4-http-req1.txt` 与 `p4-http-req2.txt` 回答完全一致，且第 2 次 `HTTP_TIME` 明显低于第 1 次。
  - `p4-speculative/metrics.json` 完整记录 `speculative_metrics`（含 `generation_wall_seconds`、`ordinary_generation_seconds`、`net_speedup_achieved`、`peak_allocated_gib`、`workspace_bytes`），如实记录净加速或净开销结果，且不因跨 `256` token 提交边界产生输出错乱。

---

### Phase 5：多模态视觉与四套评测流水线冒烟（`edgerock-native`）

- [ ] **5.1 7 轨压力评测闭环（检验 `max_tokens=4096`、`prompt_opens_think`、`hallucination_rate` 与 `n_boot=1000`）：**
  ```bash
  python -I run.py evaluate --model checkpoints/EdgeRock-4B \
    --suite stress --gpus 0 --batch 4 --seq-len 4096 \
    --limit-per-source 2 --cpu-workers 16 \
    --output "$ACCEPT_DIR/p5-eval-stress"
  ```
- [ ] **5.2 文本评测冒烟（覆盖数学、C++/Python 代码与指令遵循验证器；source 名称对齐 `MANIFEST.json`，单卡 8 vCPU 云容器传 `--cpu-workers 8`）：**
  ```bash
  python -I run.py evaluate --model checkpoints/EdgeRock-4B \
    --suite text --sources AIME2025 LiveCodeBenchV6 IFEval \
    --gpus 0 --batch 8 --k 2 --limit-per-source 2 --max-new-tokens 16384 --cpu-workers 8 \
    --output "$ACCEPT_DIR/p5-eval-text"
  ```
- [ ] **5.3 记忆诊断评测冒烟（强制 `B=1, reference`）：**
  ```bash
  python -I run.py evaluate --model checkpoints/EdgeRock-4B \
    --suite memory --gpus 0 --limit-per-source 2 --cpu-workers 16 \
    --output "$ACCEPT_DIR/p5-eval-memory"
  ```
- [ ] **5.4 多模态视觉评测冒烟（验证 `Qwen3_5VisionModel` + 4D MRoPE + `prefill_context`）：**
  ```bash
  python -I run.py evaluate --model checkpoints/EdgeRock-4B \
    --suite vision --sources ai2d chartqa --gpus 0 --limit-per-source 2 --cpu-workers 16 \
    --output "$ACCEPT_DIR/p5-eval-vision"
  ```
- **通过标准：**
  - 四套 `RESULTS.json` 均满足 `status == "COMPLETE"` 且 `observed == expected`。
  - `p5-eval-stress/RESULTS.json` 包含 `unanswerable_abstention.hallucination_rate` 与全部 7 轨 `confidence_interval`；`p5-eval-text` 与 `p5-eval-vision` 均输出 `confidence_interval` 且无验证器异常。

---

### Phase 6：外部服务框架真机验收（`edgerock-vllm` & `edgerock-sglang`）

#### 6.1 vLLM 服务验收（切换至 `conda activate edgerock-vllm`）

- [ ] **启动服务（保持 `cudagraph_capture_sizes: [1,2,4]`）：**
  ```bash
  VLLM_PLUGINS=edgerock vllm serve "$PWD/checkpoints/EdgeRock-4B" \
    --trust-remote-code --served-model-name EdgeRock-4B \
    --chat-template "$PWD/runtime/chat_template.jinja" \
    --dtype bfloat16 --max-model-len 16384 \
    --max-num-batched-tokens 4096 --max-num-seqs 4 \
    --gpu-memory-utilization 0.6 --no-enable-prefix-caching \
    --mamba-cache-mode none --mamba-ssm-cache-dtype float32 \
    --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4]}' \
    --additional-config '{"gdn_prefill_backend":"triton"}' \
    --port 8001 > "$ACCEPT_DIR/p6-vllm.log" 2>&1 &
  VLLM_PID=$!
  ```
- [ ] **执行三类压力请求（直击 `BS=3 -> 4` `PAD_SLOT_ID = -1` 填充图与多轮槽位复用）：**
  ```bash
  python - <<'PY'
  import concurrent.futures, json, urllib.request

  def call(prompt, max_tokens=1600):
      req = urllib.request.Request(
          "http://127.0.0.1:8001/v1/chat/completions",
          data=json.dumps({
              "model": "EdgeRock-4B",
              "messages": [{"role": "user", "content": prompt}],
              "temperature": 0.0,
              "max_tokens": max_tokens,
          }).encode(),
          headers={"Content-Type": "application/json"},
      )
      with urllib.request.urlopen(req, timeout=300) as r:
          body = json.loads(r.read())
      return body["choices"][0]["message"]["content"], body["choices"][0]["finish_reason"], body["usage"]

  # (a) BS=1 单请求
  c1, fr1, u1 = call("Compute 17 * 23.", 512)
  assert "391" in c1, c1
  # (b) BS=3 并发请求（命中 cudagraph_capture_sizes=4，存在 1 个 PAD_SLOT_ID=-1 虚拟行）
  with concurrent.futures.ThreadPoolExecutor(3) as ex:
      res3 = list(ex.map(lambda i: call(f"Compute {11+i} * {23+i} step by step.", 600), range(3)))
  # (c) 8 并发长生成（超出 max-num-seqs=4，强制验证跨 256-token RMA 提交与槽位回收复用）
  with concurrent.futures.ThreadPoolExecutor(8) as ex:
      res8 = list(ex.map(lambda i: call(f"List primes up to {200 + i*10} and explain each check.", 1600), range(8)))
  print("vLLM checks OK:", u1, [r[1] for r in res3], [r[1] for r in res8])
  PY
  kill "$VLLM_PID" && wait "$VLLM_PID" 2>/dev/null || true
  ```

#### 6.2 SGLang 服务验收（切换至 `conda activate edgerock-sglang`）

- [ ] **启动服务（`--max-running-requests 4` 必须等于 `--max-mamba-cache-size 4`）：**
  ```bash
  SGLANG_EXTERNAL_MODEL_PACKAGE=sglang_models python -m sglang.launch_server \
    --model-path "$PWD/checkpoints/EdgeRock-4B" --trust-remote-code --served-model-name EdgeRock-4B \
    --chat-template "$PWD/runtime/chat_template.jinja" \
    --dtype bfloat16 --context-length 16384 --chunked-prefill-size 4096 \
    --max-running-requests 4 --max-mamba-cache-size 4 \
    --max-total-tokens 65536 --mem-fraction-static 0.6 \
    --disable-radix-cache --disable-prefill-cuda-graph \
    --cuda-graph-bs-decode 1 2 4 \
    --attention-backend fa3 --page-size 1 \
    --linear-attn-prefill-backend triton --linear-attn-decode-backend triton \
    --mamba-ssm-dtype float32 \
    --port 8002 > "$ACCEPT_DIR/p6-sglang.log" 2>&1 &
  SGLANG_PID=$!
  ```
- [ ] **复用 6.1 的三类请求脚本（端口改为 `8002`）执行 `(a) BS=1`、`(b) BS=3 -> 4 填充 CUDA Graph` 与 `(c) 8 并发槽位复用`，结束后关闭服务进程。**
- **通过标准：**
  - vLLM 与 SGLang 均零 CUDA device-side assert / `IndexError` / 内存泄漏；
  - `BS=1` 均返回正确数学结果 `391`；`BS=3` 填充图与 `8` 并发槽位回收全部正常返回 `stop` 或 `length` 且无跨请求串话。

---

### Phase 7：验收证据归档与 `SOURCE.json` 签收（`edgerock-native`）

- [ ] **7.1 汇总验收摘要：** 整理 `$ACCEPT_DIR/` 下所有 `metrics.json`、`p2-bench-*.json`、`RESULTS.json` 及 `p6-*.log`，确认无任何 `FAILED`/`ERROR`。
- [ ] **7.2 晋升 `SOURCE.json` 正式验收记录：** 将本次 H100/H800 的环境版本（GPU 型号、PyTorch/CUDA/cuDNN 版本）、`B=1` 与 `B=512` 的三轮实测中位 TPS、峰值显存、输出 token SHA-256 及 `inference_kernels.py` 当前哈希（`5329d864b0c3683214ec997d39d34ca711ee74c256211336628a73049be90fc2`）登记至 [runtime/optimizations/SOURCE.json](../../../runtime/optimizations/SOURCE.json)（保留 2026-10-18 历史记录不覆写）。
- [ ] **7.3 终态回归：** 再次运行 `PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider`，确认 **`104 passed`**。

---

## 六、常见排障速查表

| 症状 | 常见根因 | 处理方式 |
| :--- | :--- | :--- |
| `--backend auto` 跑出 `operators.backend == "torch"` | 缺少 `fla`/`flash_attn`/`causal_conv1d`/`tilelang` 之一，或非 SM90 显卡 | 执行 Phase 0.1 导入检查；确认 `flash-attn>=2.8,<3` 已安装且 `get_device_capability() == (9, 0)` |
| `causal_conv1d` / `flash_attn` 导入报 `undefined symbol` | 预编译 wheel 与当前 PyTorch/CUDA ABI 不匹配 | 设置 `CUDA_HOME=/usr/local/cuda`，以 `CAUSAL_CONV1D_FORCE_BUILD=TRUE pip install --no-build-isolation --force-reinstall ...` 源码重编 |
| `--trust-remote-code` 仍报 `fused_query() takes 3 positional arguments` 或缺字段 | 权重目录中保留了远端旧版 `modeling_edgerock.py` | 重新执行第四节 `cp config.json configuration_edgerock.py modeling_edgerock.py checkpoints/EdgeRock-4B/` 并用 `cmp -s` 核验 |
| SGLang 启动失败或并发请求越界 | `--max-running-requests` 与 `--max-mamba-cache-size` 不一致 | 确保两者严格相等（如均为 `4`），并保持 `--disable-radix-cache --disable-prefill-cuda-graph` |
| `evaluate` / `score` 触发宿主机 OOM 或进程数超限 | 默认 `--cpu-workers 160` 过高 | 显式传入 `--cpu-workers 8` 或 `16`（`runtime/evaluate.py` 的 `verifier_worker_counts` 会按 `--cpu-workers` 自动收敛外部验证器子进程，并在 `vision`/`memory` 套件上跳过验证器池） |
| C++ 代码评测题全部判错 | 容器/宿主机未安装 `g++` | `apt-get install -y g++` 后重新执行 `python -I run.py score` |
| `evaluate --suite vision` 报 `Qwen3VLVideoProcessor requires the Torchvision library` | `edgerock-native` 未安装与当前 PyTorch 匹配的 `torchvision` | 以 `--no-deps` 安装匹配版本的 `torchvision`（如 `uv pip install --no-deps torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128`）后重跑至新输出目录 |
| SGLang 安装报 `cuda-tile==1.6.0rc5` 无解或启动报 `NVCC version must be at least 12.9` | `uv` 默认拒绝预发布依赖；DeepGEMM FP8 JIT 要求 NVCC `>= 12.9`（BF16 推理无需该 JIT） | 安装时加 `--prerelease=allow` 与 `setuptools wheel`，启动时加 `SGLANG_ENABLE_JIT_DEEPGEMM=0`；Runpod 容器内避开 `:8001` 代理端口改用 `:18001`/`:18002` |
| PyPI `vllm==0.28.0 / 0.29.0` 在 `mode=0 + cudagraph_mode=FULL_DECODE_ONLY` 下 Decode 第 1 步输出错乱 | 上游 PyPI `vllm 0.28/0.29` 的 `Qwen3_5ForCausalLM` GDN 解码图回归（即使剥离全部 `EdgeRockMemory` 仍复现） | 改用 `--enforce-eager` 启动（经 H100 实测贪婪 token ID 与原生引擎 100% 对齐），并用独立 `IndependentGQAMemory` CUDA Graph 脚本验证 `PAD_SLOT_ID=-1` 安全 |

---

## 七、Runpod H100 云容器执行、实时日志与分级止损规程（Runbook）

当验收在 **Runpod 按秒计费 GPU Pod** 上执行时，须遵循以下云容器专属规程（配套脚本见 [pack_workspace.py](../scripts/runpod/pack_workspace.py) 与 [pod_runner.py](../scripts/runpod/pod_runner.py)）：

### 7.1 机型、数据中心与双层存储布局

- **机型与底座**：`NVIDIA H100 80GB HBM3`（`H100 SXM`, Secure Cloud, `$4.39 / hr`，强制设定 `minCudaVersion: "12.8"`），优先落北美 `US-CA-2` 或 `US-GA-2`（Hugging Face 拉取 `17.34 GiB` 权重最快），或亚太 `AP-JP-1`。
- **容器不能 `docker build`**：直接基于官方 PyTorch CUDA 镜像（如 `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404` / `nvcr.io/nvidia/pytorch:26.03-py3`）启动 Pod，采用第三节**方式 A2**以 `uv` 建立三套完全隔离的虚拟环境。
- **双层存储分层（兼顾速度与断点不丢）**：
  - **60 GB Network Volume（同数据中心，挂载 `/workspace`）**：月费约 `$4.2`（3 小时仅约 `$0.02`）。用于持久存放 `/workspace/EdgeRock`（含 `checkpoints/EdgeRock-4B/` `17.34 GiB` 权重）、每阶段验收结果 `/workspace/EdgeRock/outputs/hw-acceptance-*` 与远端日志 `/workspace/accept-logs/`。哪怕中途停止/销毁 Pod 排障或换机器，权重与已完成阶段产物 **100% 保留**。
  - **120 GB 本地 Container Disk（`/opt/envs`、`/tmp`）**：宿主机本地 NVMe（比网络 `/workspace` 快数倍）。用于存放三套 `uv` 虚拟环境（`/opt/envs/edgerock-native`、`/opt/envs/edgerock-vllm`、`/opt/envs/edgerock-sglang`）与 `uv`/`pip`/Triton 编译缓存。
- **单卡容器 CPU 并发对齐**：8 vCPU 单卡 Pod 运行 Phase 5 四套评测统一传 `--cpu-workers 8`（`verifier_worker_counts` 会将外部验证器子进程收敛至 `4 + 2 + 1 = 7` 个，且在 `vision`/`memory` 套件下为 `0` 个）。

### 7.2 开卡前打包与双通道实时日志监控

1. **开机前本地免费打包（`$0` 成本）**：
   ```bash
   python3 docs/superpowers/scripts/runpod/pack_workspace.py
   ```
   自动核验 8 个冻结文件 `runtime/optimizations/*.py` 的 `release_sha256` 与 `inference_kernels.py` 哈希，生成 `outputs/runpod-staging/edgerock-workspace.tar.gz` 与 `.sha256`。
2. **开卡后通过 `exec-pod` 同步与执行（免 SSH / 免公网 IP）**：
   ```bash
   # 上传并校验解压；若 checkpoints/EdgeRock-4B 已存在则自动覆盖 3 个模型源码并 cmp -s 校验
   python3 docs/superpowers/scripts/runpod/pod_runner.py push-tar --pod-id <POD_ID>

   # 后台启动任意长耗时阶段，并每 10 秒向本地实时流式镜像增量日志
   python3 docs/superpowers/scripts/runpod/pod_runner.py run-step \
     --pod-id <POD_ID> --step phase2-bench --cmd "cd /workspace/EdgeRock && ..."
   ```
3. **双通道实时查看运行日志**：
   - **通道 A（本机终端实时 `tail -f`）**：`pod_runner.py` 每 10 秒将 Pod 内的最新输出追加到本地 `/root/EdgeRock/outputs/runpod-live-logs/current.log` 及 `<step>.log`，并实时刷新 `status.json`（含阶段耗时、累计开机时长与按 `$4.39 / hr` 估算的当前算力消耗）。运行期间可随时在本地另开终端执行：
     ```bash
     tail -f /root/EdgeRock/outputs/runpod-live-logs/current.log
     cat /root/EdgeRock/outputs/runpod-live-logs/status.json
     ```
   - **通道 B（对话窗口里程碑播报）**：每完成一个阶段，在对话中直接汇报关键日志尾部摘录、实测 TPS / 峰值显存与累计估算费用；跑完 Phase 7 后通过 `pod_runner.py pull-dir` 拉回完整 `$ACCEPT_DIR` 归档。

### 7.3 首次上 H100 遇 Bug 的分级止损与热修闭环

1. **铁律**：严禁修改 8 个冻结文件 `runtime/optimizations/*.py`；所有代码修改必须以**本地 `/root/EdgeRock` 为唯一真源**并先通过本地回归测试，绝不在远程 Pod 中做未同步回本机的临时改动。
2. **分级控费策略**：
   - **轻度问题（预计 `< 10 分钟`，如脚本参数、Triton `constexpr`/dtype 细节）**：保持 Pod 在线，本地修复 + 单测验证 → 重新运行 `pack_workspace.py` + `pod_runner.py push-tar` 秒级热更（自动覆盖 `checkpoints/EdgeRock-4B/` 下 3 个模型文件）→ 重跑当前阶段。
   - **中重度问题（预计 `> 10–15 分钟`，如新版 vLLM/SGLang 内部接口变更需重构适配器）**：确认权重与已完成阶段产物已在 Network Volume `/workspace` 落盘后，**立即执行 `delete-pod` 切断 `$4.39 / hr` GPU 计费** → 本地免费定位修复并跑通全部单测 → 重新挂载同一块 Network Volume 开卡，从断点阶段继续执行。
   - **验收完成后强制止损**：所有产物拉回本机并校验 SHA-256 后，立即执行 `delete-pod` 与 `delete-network-volume`（仅限本次验收创建的资源），并以 `list-pods` / `list-network-volumes` 二次读取确认归零。

### 7.4 `H100 SXM` 对标 `H800` 历史基线的判据说明

- **硬性必过项**：零异常崩溃、数学与多轮回答正确、峰值显存达标（`B=1 <= 15.0 GiB`、`B=512 <= 65.5 GiB`、`B=1 128K <= 18.0 GiB`、`shared_bf16_weight_bytes == 5315022848`）、同一台 H100 上三次独立进程输出 token 哈希 100% 自洽可复现（`release_timed_tokens_repeatable == true`）。
- **跨硬件/跨栈登记项**：吞吐 TPS 与跨 CUDA/PyTorch 版本的 `output_token_sha256` 按本次 `H100 SXM` 环境如实作为新验收记录追加至 [SOURCE.json](../../../runtime/optimizations/SOURCE.json)，保留 `2026-10-18` H800 历史记录不覆写。
