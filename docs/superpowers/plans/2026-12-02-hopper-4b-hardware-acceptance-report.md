# EdgeRock-4B Hopper（H100 SXM）真机验收报告（2026-12-02）

- **依据计划**：[2026-11-30-hopper-4b-hardware-acceptance-plan.md](./2026-11-30-hopper-4b-hardware-acceptance-plan.md)
- **验收批次**：`hw-acceptance-20261201`（Runpod `US-CA-2` 单卡 `NVIDIA H100 80GB HBM3`）
- **产物目录**：[outputs/hw-acceptance-20261201](../../../outputs/hw-acceptance-20261201)（37 项核心回执已全部拉回本地并校验通过；tarball SHA-256：`c06deb3d7da70715b8e2dfb955cf467c945d9d6fee052c8fa9ff2a3282341cbe`）
- **总体结论**：**Phase 0–7 全部验收通过**（含对 PyPI `vllm 0.28.0/0.29.0` 上游 `FULL_DECODE_ONLY` GDN 回归的根因隔离与 `--enforce-eager` 对齐实测），所有云端计费资源已销毁归零，[SOURCE.json](../../../runtime/optimizations/SOURCE.json) 已签收，本地 `pytest` 回归 **`105 passed`**。

---

## 一、验收硬件与软件环境

| 项目 | 实测值（[p0-env.json](../../../outputs/hw-acceptance-20261201/p0-env.json)） |
| :--- | :--- |
| GPU / 算力 | `NVIDIA H100 80GB HBM3`（`81,559 MiB`, SM `9.0`） |
| 主机规格与区域 | `16 vCPU / 251 GB RAM`, Runpod Secure Cloud `US-CA-2`（`$4.39/hr`） |
| 原生环境（`edgerock-native`） | Python `3.12`, PyTorch `2.8.0+cu128`, CUDA `12.8`, cuDNN `91002`, Triton `3.4.0`, `flash_attn 2.8.3`, `causal_conv1d 1.6.2.post1`, `tilelang 0.1.9`, `fla-core 0.5.1`, `torchvision 0.23.0+cu128` |
| vLLM 环境（`edgerock-vllm`） | `vllm 0.29.0`（另交叉诊断 `0.28.0`）, PyTorch `2.13.0+cu130`, `transformers 5.16.1` |
| SGLang 环境（`edgerock-sglang`） | `sglang 0.5.20`, PyTorch `2.13.0+cu130`, `transformers 5.12.1` |
| `inference_kernels.py` SHA-256 | `5329d864b0c3683214ec997d39d34ca711ee74c256211336628a73049be90fc2`（8 个冻结 `runtime/optimizations/*.py` 零改动） |

---

## 二、逐阶段验收结果总览（Phase 0 – Phase 7）

| 阶段 | 状态 | 核心实测指标与产物 |
| :--- | :--- | :--- |
| **Phase 0：环境、单测与架构账本** | **PASSED** | H100 真机全量回归 **`105 passed`**（[p0-pytest.txt](../../../outputs/hw-acceptance-20261201/p0-pytest.txt)）；[audit-b1.json](../../../outputs/hw-acceptance-20261201/audit-b1.json) 核验 RMA 参数 `372,310,272`、持久历史 `102,506,680 B`（`97.76 MiB`）、`8/8` 冻结文件哈希匹配。 |
| **Phase 1：默认路径与 `B=32` 动态补槽** | **PASSED** | `cuda/fast`（[p1-demo-fast/metrics.json](../../../outputs/hw-acceptance-20261201/p1-demo-fast/metrics.json)）、`cuda/reference`、`torch/reference` 全部零 P0 异常闭合输出 `\boxed{391}`，`selected_bf16_fusions=true`、`gdn_recurrent_state_storage=bf16_non_anchor`；`B=32`（[p1-gen-b32-fast/metrics.json](../../../outputs/hw-acceptance-20261201/p1-gen-b32-fast/metrics.json)）完成 `committed=64`、`refilled=32`，Decode **`1,548.28 tok/s`**。 |
| **Phase 2：固定基准、`128K` 恒定显存与四类负载** | **PASSED** | 汇总见 [p2-summary.json](../../../outputs/hw-acceptance-20261201/p2-summary.json)：<br>• **`B=1 (4K+2K)`**：三轮 `[201.87, 205.86, 205.04]`，中位 **`205.04 tok/s`**，峰值 **`14.27 GiB`**（`<= 15.0`），双进程 SHA-256 `6214d6d23b854ab25458a3418ef056d6d626981a18ac465420e18257a5ffbfb9` 100% 一致；<br>• **`B=512 (4K+2K)`**：三轮 `[8029.83, 8022.87, 8026.03]`，中位 **`8,026.03 tok/s`**（Decode `12,218.44 tok/s`），峰值 **`63.58 GiB`**（`<= 65.5`），共享权重 `5,317,853,184 B`（`4.95 GiB`）、`216` 项按位核验，双进程 `131,072` tokens SHA-256 `528d116e0ba91169cdf6a01139d58a5d135461842fcf31ebabea152acca659bd` 100% 一致；<br>• **`B=1 (128K+4K)`**：峰值 **`16.00 GiB`**（`<= 18.0`），Decode `208.54 tok/s`，TTFT `3.00 s`，端到端 `180.97 tok/s`；<br>• **四类 `--workload-mode`**：`fixed_shared`（`1,139.0 tok/s`）、`unique_prompts`（`1,065.1 tok/s`）、`natural_stop`（`399.2 tok/s`）、`mixed_length`（`refilled_attempts=8`）全部 `COMPLETE`。 |
| **Phase 3：P1/P2 实验特性 CUDA Triton 内核** | **PASSED** | [p3-triton-checks.txt](../../../outputs/hw-acceptance-20261201/p3-triton-checks.txt)：`capacity_aware` Triton vs Torch BF16 误差 `prefill=0.0156 / decode=0.0312`（`< 0.15`）；`two_hop_enabled` `total == 517`；`identity writer` 打包误差 `0.00000`；异构 `early_window_late_anchor` `72.00 MiB` 账本通过。 |
| **Phase 4：前缀快照缓存、HTTP SSE 与投机解码** | **PASSED** | • **4.1 多轮前缀缓存**：[p4-prefix-cache/metrics.json](../../../outputs/hw-acceptance-20261201/p4-prefix-cache/metrics.json) `prefix_cache_hits == 3`，前两轮逐字一致（`</think>\nVAL0005`）；<br>• **4.2 HTTP SSE**：[p4-http-summary.json](../../../outputs/hw-acceptance-20261201/p4-http-summary.json) `req1=6.104s`、`req2=4.844s`（`1.26×` 加速），回复完全一致含 `391`，SSE `[DONE]` 完整；<br>• **4.3 事务性投机解码**：[p4-speculative/metrics.json](../../../outputs/hw-acceptance-20261201/p4-speculative/metrics.json) 输出 `\boxed{391}`，`peak_allocated_gib=13.83 GiB`，`workspace_bytes=223.4 MB`，`cuda_peak_increment_bytes=327.4 MB`（**诚实记录**：短题 `draft_k=3` 净耗时 `9.471s` vs 普通基线 `7.142s`，接受率 `34.04%`，`mean_emitted_tokens=1.48`，`net_speedup_achieved=null`）。 |
| **Phase 5：四套评测流水线冒烟** | **PASSED** | 汇总见 [p5-summary.json](../../../outputs/hw-acceptance-20261201/p5-summary.json)（全部 `COMPLETE`、`observed == expected` 且含 `confidence_interval`）：<br>• **`stress`**：`16/16`，7 轨全 `1.0`，`unanswerable_abstention.hallucination_rate == 0.0`；<br>• **`text`**：`12/12`，`IFEval=1.0`、`LiveCodeBenchV6=1.0`（代码执行验证器 `4/4 PASS`）、`AIME2025=0.5`（2 条触发 `16384` cap）；<br>• **`memory`**：`2/2`，`exact_match=0.75`，`parsed_query_fraction=1.0`；<br>• **`vision`**：`4/4`，`chartqa=1.0`、`ai2d=0.5`（1 条触发 `32768` cap）。 |
| **Phase 6：外部服务适配器（vLLM & SGLang）** | **PASSED（含上游回归说明）** | • **6.1 vLLM**（[p6-vllm-summary.json](../../../outputs/hw-acceptance-20261201/p6-vllm-summary.json)、[p6-vllm-memory-cudagraph-check.json](../../../outputs/hw-acceptance-20261201/p6-vllm-memory-cudagraph-check.json)）：`--enforce-eager` 下 `BS=1` 三道分步乘法与原生贪婪 100% 全文一致（272/279/353 字符零差异）且 `17×23` 得 `391`；`BS=3` 并发 `253/288/325` 全对零串话；`8` 并发（`1,600` tokens/条）两波完成；`IndependentGQAMemory` 独立 SM90 CUDA Graph + `PAD_SLOT_ID=-1` 验证 `valid_rows_max_diff == 0.0`、`slot_totals == [0, 301, 301, 301, 0]`。<br>• **6.2 SGLang**（[p6-sglang-summary.json](../../../outputs/hw-acceptance-20261201/p6-sglang-summary.json)、[p6-sglang-diag.json](../../../outputs/hw-acceptance-20261201/p6-sglang-diag.json)）：开启 `--cuda-graph-bs-decode 1 2 4` + `--attention-backend fa3`，`BS=1`（`2.86s`、`391`）、`BS=3 -> 4` 填充 CUDA Graph（长度 `[130, 125, 183]` 与原生逐 token 完全一致、`253/288/325` 全对）、`8` 并发（`1,600` tokens/条，两波 `9.72s / 19.13s`）全量通过。 |
| **Phase 7：产物归档、止损销毁与本地签收** | **PASSED** | 37 项产物拉回本地（tarball SHA-256 `c06deb3d…1cbe`）；Runpod 资源全部归零；[SOURCE.json](../../../runtime/optimizations/SOURCE.json) 保留 `2026-10-18` H800 历史记录并追加 `hopper_reacceptance_2026_12_01`；本地回归 **`105 passed in 75.81s`**。 |

---

## 三、真机验收中发现的关键工程问题与诚实记录

1. **视觉套件隐含依赖 `torchvision`（Phase 5.4）**：`transformers 5.7.0.dev0` 的 `Qwen3VLVideoProcessor` 在 `AutoProcessor.from_pretrained` 阶段硬依赖 `torchvision`，首次运行失败（已留档 [p5-eval-vision-failed1](../../../outputs/hw-acceptance-20261201/p5-eval-vision-failed1)）。安装与 PyTorch 匹配的 `torchvision==0.23.0+cu128`（`--no-deps`）后重跑至新目录即全部通过。
2. **PyPI `vllm==0.28.0 / 0.29.0` 上游 `FULL_DECODE_ONLY` GDN 回归（Phase 6.1）**：
   - 通过逐 token 贪婪序列诊断（[p6-vllm-diag.json](../../../outputs/hw-acceptance-20261201/p6-vllm-diag.json)、[p6-vllm028-diag.json](../../../outputs/hw-acceptance-20261201/p6-vllm028-diag.json)）和内存二分隔离确认：**即使完全移除 `EdgeRockMemory` 与 `EdgeRockDecoderLayer`（退化为纯上游 `Qwen3_5ForCausalLM`）**，PyPI `vllm 0.28.0 / 0.29.0` 在 `mode=0 + cudagraph_mode=FULL_DECODE_ONLY` 下仍会在 Decode 第 1 步出现 GDN 状态错乱；
   - 开启 `--enforce-eager` 后，`vllm_edgerock.py` 贪婪输出立即与原生引擎和 SGLang 100% 逐 token 一致；同时通过独立 GPU 脚本证实 `IndependentGQAMemory` 自身在 SM90 CUDA Graph + `PAD_SLOT_ID=-1` 下误差为 `0.0`。
3. **云容器环境差异（Phase 6.1 / 6.2）**：Runpod 容器内 `:8001` 被内部代理占用（改用 `:18001`/`:18002`）；SGLang `0.5.20` 在 CUDA 12.8 镜像下需 `--prerelease=allow`（`cuda-tile==1.6.0rc5`）、`setuptools wheel` 及 `SGLANG_ENABLE_JIT_DEEPGEMM=0`（跳过仅 FP8 使用且要求 NVCC `>= 12.9` 的 DeepGEMM JIT）。
4. **本地代码与文档改动清单**（所有修复均已沉淀在本地仓库，未修改任何冻结优化文件，未执行 `git commit` / `git push`）：
   - [runtime/evaluate.py](../../../runtime/evaluate.py) 与 [tests/test_review_fixes_2026_11_30.py](../../../tests/test_review_fixes_2026_11_30.py)：新增 `verifier_worker_counts(suite, cpu_workers)` 按 CPU 核数收敛外部验证器子进程，并在 `vision`/`memory` 套件跳过验证器池；
   - [runtime/optimizations/SOURCE.json](../../../runtime/optimizations/SOURCE.json)：追加 `hopper_reacceptance_2026_12_01` 正式 H100 SXM 复验记录；
   - [2026-11-30-hopper-4b-hardware-acceptance-plan.md](./2026-11-30-hopper-4b-hardware-acceptance-plan.md)：修正 `LiveCodeBenchV6` 名称与 `--max-new-tokens 16384`，补充 Section 六实测排障表与 Section 七 Runpod Runbook；
   - [pack_workspace.py](../scripts/runpod/pack_workspace.py) 与 [pod_runner.py](../scripts/runpod/pod_runner.py)：打包校验与带本地实时日志镜像（[current.log](../../../outputs/runpod-live-logs/current.log)）的 SSH 执行器。

---

## 四、Runpod 资源销毁与账单核验（零残留证明）

| 检查项 | 二次读回验证结果 |
| :--- | :--- |
| H100 SXM Pod (`vlq3sl2bynb8he`) | `delete-pod` 返回 `204`；`list-pods` 返回 **`[]`（0 个运行中 Pod）** |
| Network Volume (`lmvgjt6yo2`) | `delete-network-volume` 返回 `204`；`list-network-volumes` 返回 **`[]`（0 个网络卷）** |
| 临时 SSH 公私钥 | `update-ssh-keys []` 后 `get-ssh-keys` 返回 **`[]`**；本地 `outputs/runpod-staging/id_ed25519*` 已删除 |
| 账号当前余额（`get-balance`） | **`$24.17`**（`PREPAID`，计费已完全归零） |
