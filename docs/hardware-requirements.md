# EdgeRock-4B 项目硬件条件评估报告

> 本文档基于对 EdgeRock 代码库、运行时配置及技术文档的审查整理，并已经过一轮逐条复核。
>
> **可信度标注**（每条结论后注明来源）：
> - 【实测】：仓库文档或技术报告中的实测数据（注明是历史报告数据还是当前 Runtime 数据）。
> - 【代码】：可由仓库源码直接证实的行为或约束。
> - 【估计】：仓库中无出处，由作者根据模型规模与代码行为推算，仅供参考，部署前需自行验证。
>
> 复核时未在本机实际运行（无 GPU、未安装 transformers），静态审查结论已于 `2026-12-02` 通过单卡 `NVIDIA H100 80GB HBM3`（SM90, Runpod `US-CA-2`）全量真机验收（`hw-acceptance-20261201`）补充实测验证；下文中历史报告数据、`2026-10-18` H800 验收数据与 `2026-12-02` H100 SXM 实测数据严格分层标注。

---

## 一、核心特征：显存由并发数决定，而非序列长度

- **模型权重**：未量化 BF16 约 **8.91 GiB**【实测，[`USAGE.md`](../USAGE.md)】；FP32 约 17.8 GiB【估计，按 2 倍换算】。视觉任务需额外加载 `vision/model.safetensors`【代码，[`runtime/vision.py`](../runtime/vision.py)】。
- **恒定 $O(1)$ 持久历史状态**：每条序列 **97.76 MiB**，不随上下文长度（4K → 256K）增长【实测/配置推导，技术报告 `tab:state-budget`】。分项如下（以技术报告为准）：

  | 组成 | 存储类型 | MiB / 序列 |
  | --- | --- | ---: |
  | 局部窗口 KV（1,023 个历史位置） | BF16 | 31.97 |
  | RMA 已提交锚点 | BF16 | 32.00 |
  | RMA 待提交候选 | BF16 | 8.00 |
  | GDN 循环矩阵 | 16-bit（报告为 FP16；当前 Runtime 为 BF16，字节数相同） | 24.00 |
  | 卷积状态 | BF16 | 1.50 |
  | 元数据 | — | 0.29 |
  | **合计** | | **97.76** |

- **显存构成**：模型权重 + 并发数 × ~100 MiB + 输入/输出缓冲区 + CUDA Graph 与工作空间。
- **便携 torch 后端同样有上界**：`backend == "torch"` 时按 `prefill_chunk_size=1024` 分块 prefill，长提示不会导致注意力显存爆炸【代码，[`modeling_edgerock.py`](../modeling_edgerock.py) `EdgeRockForCausalLM.forward`、[`configuration_edgerock.py`](../configuration_edgerock.py)】。

---

## 二、分场景硬件配置建议

| 使用场景 | GPU 要求 | 显存（VRAM） | CPU / 内存 / 磁盘【估计】 | 操作系统 |
| :--- | :--- | :--- | :--- | :--- |
| **1. 便携推理 / 调试**<br>`--backend torch` | 任选：CPU、Apple Silicon (MPS)、NVIDIA CUDA GPU、AMD ROCm【代码】 | • CUDA BF16：权重 8.91 GiB + 状态与工作空间，建议 **≥ 16 GB**【估计】<br>• 无原生 BF16 的老卡需 `--dtype float32`，建议 **≥ 24 GB**【估计】<br>• CPU / MPS 默认 FP32，建议 **≥ 32 GB 内存 / 统一内存**【估计】 | 8+ 核，≥ 32 GB RAM，磁盘 ≥ 30 GB | Linux / macOS；Windows 未经验证 |
| **2. Hopper 优化推理（单/小并发）**<br>`--backend cuda --profile fast`，B=1~64 | **NVIDIA Hopper（SM90）**：H100 / H800 / H20 / H200【代码 + 实测】 | 实际占用约 **14~22 GiB**（见第三节）【实测】；现有 Hopper 卡均 ≥ 80 GB，显存不构成限制 | 8~16 核，≥ 32~64 GB RAM，SSD ≥ 50 GB | Linux x86-64 + CUDA Toolkit（`CUDA_HOME` 默认 `/usr/local/cuda`）【代码】 |
| **3. Hopper 满载高并发 / 复现报告吞吐**<br>`--backend cuda --profile fast`，B=256~512 | **NVIDIA Hopper 80GB 级**；报告与验收均在单卡 Hopper 80GB / H800 / H100 SXM 上完成【实测】 | B=512 分配峰值 **60.71~63.58 GiB**，历史预留峰值 **66.97 GiB**（H100 SXM `4K+2K` 实测预留峰值 **66.23 GiB**）；需 **80 GB** 卡【实测】 | 16~32 核，≥ 64~128 GB RAM，SSD ≥ 100 GB | Linux x86-64 |
| **4. 视觉多模态推理 / 评测**<br>`--suite vision` | **实际上仅支持 Hopper（SM90）且 CUDA 依赖装全**（原因见 4.2）【代码】 | 评测固定 `batch=128`，参照第三节约 **27~28 GiB + 视觉编码器与图像激活**；建议 80 GB 卡【估计】 | ≥ 64 GB RAM，SSD ≥ 100 GB | Linux x86-64 |
| **5. 全量文本 / 记忆评测与打分**<br>`run.py evaluate` + `score` | 每张卡同场景 2/3；官方示例为 **8 卡**（`--gpus 0,…,7`）【代码/文档】，单卡亦可但耗时成倍增加 | 文本默认 `batch=320`：历史预留峰值约 **50.7 GiB**（≤32K 长度实测；评测上限 131,072 token，因状态恒定预计接近）【实测 + 估计】 | 默认 `--cpu-workers 160` + 验证器池（`verifier_worker_counts` 随 `--cpu-workers` 自动收敛，且在 `vision`/`memory` 跳过）【代码】；16 vCPU 实测 `--cpu-workers 8/16` 通过【实测】 | **必须 Linux / POSIX**（`fork`）【代码】 |
| **6. vLLM / SGLang 原生服务** | 单卡 NVIDIA GPU（**TP=1**）【代码/文档】；已验证环境为 PyTorch 2.13.0+cu130（PyPI `vllm 0.28/0.29` 需 `--enforce-eager`；CUDA 12.8 跑 SGLang 需 `SGLANG_ENABLE_JIT_DEEPGEMM=0`）【实测/文档】 | 由框架显存参数决定：示例命令设置 `--gpu-memory-utilization 0.6` / `--mem-fraction-static 0.6`，即占用 **GPU 总显存的 60%**【文档】 | 16+ 核，≥ 64 GB RAM | Linux x86-64 |

---

## 三、实测显存数据（单卡 Hopper 80GB，BF16）

> [!WARNING]
> 下表除特别注明外均为**历史技术报告数据**：当时 GDN 状态在 B=1 为 FP32、B>1 为 FP16，且早于当前版本的 BF16 状态与注意力改动（见 [`docs/runtime.md`](runtime.md)）。当前 Runtime（`bf16_non_anchor`）额外记录了两批正式验收实测点：
> - **`2026-10-18` H800（PyTorch 2.11.0+cu130）**：`B=1` 与 `B=512`（`4K+2K`）；
> - **`2026-12-02` H100 SXM（PyTorch 2.8.0+cu128）**：`B=1`（`4K+2K`、`128K+4K`）、`B=32`（动态补槽 64 提示）与 `B=512`（`4K+2K`）。

| Batch | 工作负载 | 分配峰值（GiB） | 预留峰值（GiB） | 数据来源 |
| ---: | :--- | ---: | ---: | :--- |
| 1 | 4K + 2K | 14.27 | — | 历史报告；`2026-10-18` H800 同为 14.27 |
| 1 | 4K + 2K | **14.27** | **14.44** | **H100 SXM 复验（`2026-12-02`）** |
| 1 | 128K + 128K | 16.02 | — | 历史报告（FP32 状态） |
| 1 | 128K + 4K | **16.00** | **16.53** | **H100 SXM 复验（`2026-12-02`，Decode 208.54 tok/s）** |
| 32 | 16 种长度组合（4K~32K）最大值 | 18.94 | 19.49 | 历史报告 |
| 32 | 动态补槽（64 提示，512 token 上限） | **18.31** | **18.89** | **H100 SXM 复验（`2026-12-02`）** |
| 64 | 16 种长度组合（4K~32K）最大值 | 20.16 | 21.80 | 历史报告 |
| 128 | 同上 | 26.74 | 27.92 | 历史报告 |
| 256 | 同上 | 39.90 | 41.77 | 历史报告 |
| 320 | 同上 | 46.49 | 50.69 | 历史报告 |
| 384 | 同上 | 53.06 | 57.27 | 历史报告 |
| 512 | 同上 | 61.26 | 66.97 | 历史报告 |
| 512 | 4K + 2K | 60.71 | — | 历史报告 |
| 512 | 4K + 2K | **63.55** | 未公布 | **H800 Runtime 验收（`2026-10-18`，[`SOURCE.json`](../runtime/optimizations/SOURCE.json)）** |
| 512 | 4K + 2K | **63.58** | **66.23** | **H100 SXM 复验（`2026-12-02`，[`SOURCE.json`](../runtime/optimizations/SOURCE.json)）** |

> [!NOTE]
> 当前 Runtime 在 `B=512, 4K+2K` 下的分配峰值比历史数据高约 2.8 GiB（H800 `63.55 GiB` / H100 SXM `63.58 GiB`），H100 SXM 实测预留峰值为 **`66.23 GiB`**（仍较 80 GB 显存保有约 13+ GiB 余量）【实测】。

---

## 四、代码级硬件约束与风险

### 4.1 GPU 架构与精度
- **自动选择仅认 Hopper**：`--backend auto` 只有在 `get_device_capability()[0] == 9`、非 ROCm（`torch.version.hip is None`）且 `fla`、`flash_attn`、`causal_conv1d`、`tilelang` 全部可导入时才选择 CUDA 优化后端，否则回退到 torch 后端【代码，[`runtime/inference.py`](../runtime/inference.py) L36-L38】。RTX 4090（SM89）、A100（SM80）、AMD GPU 在 `auto` 下都会走慢速 torch 路径。
- **显式 `--backend cuda` 不检查架构**：手动指定时代码不校验 SM 版本。`benchmark` 使用命令行选择的后端【代码，[`run.py`](../run.py)】。在 SM80/SM89 上强制使用**可能可以运行，但未经验证**；FLA 调参文件 `runtime/fla_h100` 针对 H100，TileLang 内核在非 Hopper 上的兼容性未知。
- **强制 BF16**：CUDA 优化后端要求 `torch.bfloat16` 权重，否则直接报错【代码，[`runtime/inference.py`](../runtime/inference.py) L40-L41, L49-L51、[`b1_bf16_selected.py`](../runtime/optimizations/b1_bf16_selected.py)】。
- **B=512 共享权重**：仅在 `batch >= 512` 且 `profile == 'fast'` 时启用，节省 **4.95 GiB**【代码 + 实测，[`b512_share_bf16_weights.py`](../runtime/optimizations/b512_share_bf16_weights.py)】。
- **非 H100 的 Hopper 卡**：H20、H200 满足架构与显存要求，但 H20 算力明显低于 H100，报告中的吞吐数字不能直接套用【估计】。

### 4.2 视觉链路实际上只支持 Hopper（重要）
- `generate_visual()` 调用 `Engine(args.model, args.batch, args.profile)` 时**未传入 `backend`**，因此命令行 `--backend` 对视觉任务无效，固定走 `auto`【代码，[`runtime/vision.py`](../runtime/vision.py) L58】。
- 在非 Hopper GPU 上 `auto` 回退到 torch 后端，而 `run_stream()` 转入 `run_torch_stream()` 时**不传 `prefill_context`**【代码，[`runtime/inference.py`](../runtime/inference.py) L139-L143, L204】，图像特征不会注入模型。**结果是可能不报错，但视觉输出无效。**
- 视觉编码器写死了 `.cuda()`、BF16 与 `flash_attention_2`【代码，[`runtime/vision.py`](../runtime/vision.py) L43、L60、L63】，CPU / MPS 无法运行。
- **显式依赖 `torchvision`（`2026-12-02` H100 实测）**：`transformers 5.7.0.dev0` 的 `Qwen3VLVideoProcessor` 在 `AutoProcessor.from_pretrained` 阶段硬依赖 `torchvision`。未安装时会直接报错；需安装与当前 PyTorch 版本匹配的 `torchvision`（例如 `torchvision==0.23.0+cu128 --no-deps` 配合 `PyTorch 2.8.0+cu128`）【实测】。
- 结论：视觉推理与评测需要 **Hopper（SM90）+ `fla` / `flash_attn` / `causal_conv1d` / `tilelang` + 匹配版 `torchvision` 全部安装**。图像解码线程池固定为 20（L68），这是并发设置，不是 CPU 核数下限。

### 4.3 Docker 镜像可能缺少 `flash-attn`（风险）
- [`requirements.txt`](../requirements.txt) **不包含 `flash-attn`**；[`Dockerfile`](../Dockerfile) 以 `--no-deps` 安装本项目，因此 [`pyproject.toml`](../pyproject.toml) 中 `cuda` 可选依赖里的 `flash-attn>=2.8,<3` 也不会被安装【代码】。
- 如果基础镜像 `nvcr.io/nvidia/pytorch:26.03-py3` 不自带 `flash_attn`：
  - `--backend auto` 会**静默回退**到 torch 后端，性能远低于预期；
  - `--backend cuda` 加载模型时会失败（`attn_implementation='flash_attention_2'`，[`runtime/inference.py`](../runtime/inference.py) L59-L60）。
- 构建后请在容器内执行 `python -c "import flash_attn, fla, causal_conv1d, tilelang"` 确认。仓库已登记的两次完整 Hopper 验收环境为：**`2026-10-18` H800 + PyTorch 2.11.0+cu130 + cuDNN 91900**，以及 **`2026-12-02` H100 SXM + PyTorch 2.8.0+cu128 + CUDA 12.8 + cuDNN 91002 + Triton 3.4.0 + `flash_attn 2.8.3` + `causal_conv1d 1.6.2.post1` + `tilelang 0.1.9` + `fla-core 0.5.1`**【实测，[`SOURCE.json`](../runtime/optimizations/SOURCE.json)】。

### 4.4 评测打分对 CPU 与操作系统的要求
- **必须 Linux / POSIX**：打分阶段写死 `mp.get_context('fork')`【代码，[`runtime/evaluate.py`](../runtime/evaluate.py)】。
- **CPU 并发与验证器自动收敛**：默认 `--cpu-workers 160`（同时用作 DuckDB 线程数与打分进程池大小）【代码，[`run.py`](../run.py)】；[`runtime/evaluate.py`](../runtime/evaluate.py) 中的 `verifier_worker_counts(suite, cpu_workers)` 会按 `--cpu-workers` 自动收敛外部验证器子进程数量：当 `suite` 为 `vision` 或 `memory` 时返回 `0/0/0`（跳过验证器池）；当 `cpu_workers >= 56` 时使用 `math=32 / code=16 / instruction=8`；当 `cpu_workers < 56` 时收敛为 `min(32, max(1, w//2))`、`min(16, max(1, w//4))`、`min(8, max(1, w//8))`【代码】。已在 16 vCPU H100 主机上以 `--cpu-workers 8/16` 完成四套评测冒烟验证【实测】。
- **系统依赖**：C++ 代码题需要系统安装 `g++`【代码，[`runtime/evaluation/code_verifier.py`](../runtime/evaluation/code_verifier.py)】。
- **记忆评测**：强制 `batch=1`、`profile='reference'`【代码，[`runtime/evaluate.py`](../runtime/evaluate.py)】，显存需求接近单并发推理。

### 4.5 vLLM / SGLang 适配器
- 仅支持单卡（TP=1），禁用 Prefix/Radix Cache 与投机解码【代码/文档，[`vllm_edgerock.py`](../vllm_edgerock.py)、[`sglang_models/edgerock.py`](../sglang_models/edgerock.py)】。
- GDN 循环状态为 **FP32**，仅这一项就使每条序列状态从 97.76 MiB 增至约 **121.76 MiB**（+24 MiB）【估计，算术推导】。
- 适配器中的滑动窗口 KV 由框架自身的显存池管理（SGLang 示例为 `--max-total-tokens 65536`），实际占用由框架显存参数决定，**不能直接套用 97.76 MiB / 序列的结论**。
- SGLang 示例使用 `--attention-backend fa3` 与 `--cuda-graph-bs-decode 1 2 4`，已在 **H100 SXM（SM90）+ SGLang `0.5.20` + PyTorch `2.13.0+cu130`** 实测通过 `BS=1`、`BS=3 -> 4` 填充图与 `8` 并发槽复用；在 CUDA 12.8 宿主机安装需 `--prerelease=allow` 与 `setuptools wheel`，启动需加 `SGLANG_ENABLE_JIT_DEEPGEMM=0`（跳过要求 NVCC `>= 12.9` 的仅 FP8 DeepGEMM JIT）【实测】。
- **PyPI `vllm 0.28.0 / 0.29.0` 上游回归实测边界**：在 H100 SXM 上验证 PyPI `vllm==0.28.0 / 0.29.0`（`PyTorch 2.13.0+cu130`）时，上游 `Qwen3_5ForCausalLM` 在 `mode=0 + cudagraph_mode=FULL_DECODE_ONLY` 下存在 Decode 首步 GDN 状态错乱（移除全部 `EdgeRockMemory` 与 `EdgeRockDecoderLayer` 仍复现）；改用 `--enforce-eager` 后与原生引擎 100% 逐 token 贪婪一致并通过 `BS=1/3/8` 并发复用，且独立 SM90 脚本证实 `IndependentGQAMemory` 自身在 CUDA Graph + `PAD_SLOT_ID=-1` 下 `valid_rows_max_diff == 0.0`【实测】。

### 4.6 训练
- [`runtime/training/`](../runtime/training/stages.py) 是轻量级参考 / 验证实现，`run.py train-demo` 在 CPU 上即可运行【代码】。
- 仓库与技术报告**均未披露**完整 4B 四阶段训练（M0 / R / S / RLVR，序列长度最长 64K~256K）的硬件规模。按 4B 全参数 AdamW 与长序列激活推算，需要多卡 80 GB 级 GPU 集群配合分布式训练框架【估计】。

### 4.7 低显存与端侧设备
- 本仓库运行时**不含权重量化**，仅支持未量化 BF16 / FP32【代码】。
- 小显存卡或端侧部署可参考 [`README_zh-CN.md`](../README_zh-CN.md) 列出的外部量化版本（NF4 / INT8 / FP8 / AWQ / GPTQ / MLX / GGUF / ONNX / LiteRT-LM）；它们各自需要专用加载器，验证范围见各模型卡，不属于本仓库主运行时。

---

## 五、部署前自检清单

```bash
# 1. GPU 架构（Hopper 应输出 (9, 0)）
python -c "import torch; print(torch.cuda.get_device_name(), torch.cuda.get_device_capability())"

# 2. CUDA 优化后端依赖是否齐全（任何一个缺失，auto 都会静默回退到 torch 后端）
python -c "import fla, flash_attn, causal_conv1d, tilelang; print('cuda backend deps OK')"

# 3. 查看实际选用的后端（输出的 metrics.json 中 operators 字段：torch 后端为 backend='torch'）
python -I run.py demo --model checkpoints/EdgeRock-4B --prompt 'Compute 17 × 23.' --max-new-tokens 64 --output outputs/hw-check

# 4. 小规模显存基准（报告中含 peak_allocated_gib / peak_reserved_gib）
python -I run.py benchmark --model checkpoints/EdgeRock-4B --profile fast --batch 1 \
  --prefill 4096 --max-new-tokens 2048 --output outputs/hw-check-b1.json
```
