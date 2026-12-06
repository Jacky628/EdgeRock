# 新会话交接文档：Step 1 — H100 实测数据回填文档、重编技术报告 PDF 与 Git 基线整理

- **交接时间**：`2026-12-02`
- **工作目录**：`/root/EdgeRock`
- **前置任务状态**：**已完成且云端零残留**
  - 已在 Runpod `NVIDIA H100 80GB HBM3`（`H100 SXM`, SM90, `US-CA-2`）完成 [2026-11-30-hopper-4b-hardware-acceptance-plan.md](./2026-11-30-hopper-4b-hardware-acceptance-plan.md) 全部 Phase 0–7 验收；
  - 完整验收报告见 [2026-12-02-hopper-4b-hardware-acceptance-report.md](./2026-12-02-hopper-4b-hardware-acceptance-report.md)（产物备份：[outputs/hw-acceptance-20261201/ACCEPTANCE_REPORT.md](../../../outputs/hw-acceptance-20261201/ACCEPTANCE_REPORT.md)）；
  - 全部 37 项核心真机回执已保存在 `/root/EdgeRock/outputs/hw-acceptance-20261201/`；
  - 云端 Pod、Network Volume、临时 SSH 密钥均已销毁归零（`list-pods == []`、`list-network-volumes == []`、`get-ssh-keys == []`，余额 `$24.17`）；
  - [runtime/optimizations/SOURCE.json](../../../runtime/optimizations/SOURCE.json) 已保留 `2026-10-18` H800 历史记录并追加 `hopper_reacceptance_2026_12_01`；
  - 本地回归已验证 **`105 passed`**，8 个冻结文件 `runtime/optimizations/*.py` 零改动。
- **本会话目标（Step 1，纯本地 `$0` GPU 费用）**：
  1. 将本次 H100 SXM 真机实测数据与环境边界同步回填至仓库文档与技术报告 LaTeX；
  2. 使用本机 `/usr/bin/pdflatex` 重新编译 [docs/report/EdgeRock_Technical_Report.pdf](../../report/EdgeRock_Technical_Report.pdf) 并核查零 LaTeX 错误/缺引用；
  3. 跑完本地回归校验与冻结文件防线检查后，与用户确认工作区未跟踪文件边界并执行清晰的模块化 `git commit`（除非用户明确要求，不要 `git push`）。

---

## 一、核心真机数据真源（请直接以本地 JSON 为准，切勿凭记忆估算）

所有数据均位于 `/root/EdgeRock/outputs/hw-acceptance-20261201/`，关键文件与已核验数值如下：

1. **硬件与软件栈（`p0-env.json`）**：
   - GPU：`NVIDIA H100 80GB HBM3`（`81,559 MiB`, SM `9.0`），主机 `16 vCPU / 251 GB RAM`
   - 原生环境：`Python 3.12`、`PyTorch 2.8.0+cu128`、`CUDA 12.8`、`cuDNN 91002`、`Triton 3.4.0`、`flash_attn 2.8.3`、`causal_conv1d 1.6.2.post1`、`tilelang 0.1.9`、`fla-core 0.5.1`、`torchvision 0.23.0+cu128`
   - 外部框架：`vllm 0.29.0`（另交叉验证 `0.28.0`）+ `PyTorch 2.13.0+cu130` + `transformers 5.16.1`；`sglang 0.5.20` + `PyTorch 2.13.0+cu130` + `transformers 5.12.1`
   - `inference_kernels.py` SHA-256：`5329d864b0c3683214ec997d39d34ca711ee74c256211336628a73049be90fc2`
2. **正式资格复验与长上下文恒定显存（`p2-summary.json`、`p2-bench-b1-128k-4k.json`、`p2-workload-*.json`）**：
   - **`B=1`（`4K+2K`，3 次独立进程）**：端到端输出 TPS `[201.871, 205.864, 205.040]`，中位 **`205.040 tok/s`**，峰值分配 **`14.270 GiB`**；双进程复现（`4096+512`）SHA-256 `6214d6d23b854ab25458a3418ef056d6d626981a18ac465420e18257a5ffbfb9` 完全一致。
   - **`B=512`（`4K+2K`，3 次独立进程）**：端到端输出 TPS `[8029.830, 8022.867, 8026.025]`，中位 **`8,026.025 tok/s`**（Decode `12,218.44 tok/s`），峰值分配 **`63.578 GiB`**，`shared_bf16_weight_bytes = 5,317,853,184`（`4.95 GiB`），`bitwise_weight_checks = 216`；双进程复现（`1024+256`，131,072 tokens）SHA-256 `528d116e0ba91169cdf6a01139d58a5d135461842fcf31ebabea152acca659bd` 完全一致。
   - **`B=1`（`128K+4K`）**：峰值分配 **`16.000 GiB`**（`peak_reserved_gib = 16.529 GiB`），Decode **`208.54 tok/s`**，TTFT `2.997 s`，端到端 **`180.97 tok/s`**。
   - **四类 `--workload-mode`（`B=8, 2K+512`）**：`fixed_shared` `1,139.00 tok/s`；`unique_prompts` `1,065.05 tok/s`；`natural_stop` `399.25 tok/s`；`mixed_length` `335.97 tok/s`（`unique_prompts=16`, `refilled_attempts=8`）。
3. **Phase 3 CUDA Triton 实验核（`p3-triton-checks.txt`）**：
   - `capacity_aware` Triton vs Torch BF16：`prefill_max_diff=0.0156`, `decode_max_diff=0.0312`；
   - `two_hop_enabled` `total == 517`；`identity writer` CUDA 打包误差 `0.00000`；`early_window_late_anchor` `72.00 MiB` 账本通过。
4. **Phase 4 原生服务（`p4-prefix-cache/metrics.json`、`p4-http-summary.json`、`p4-speculative/metrics.json`）**：
   - 多轮前缀缓存：`prefix_cache_hits == 3`（4 轮递增长上下文），前两轮回答逐字一致；
   - HTTP SSE + 前缀缓存（1,632 prompt tokens）：`req1=6.1043 s` → `req2=4.8438 s`（`1.26×` 加速），回复完全一致含 `391`，SSE `[DONE]` 完整；
   - 事务性投机解码（`draft_k=3`, `--speculative-measure-baseline`）：输出 `\boxed{391}`，`generation_wall_seconds=9.471 s` vs `ordinary_generation_seconds=7.142 s`（短题未达净加速，`net_speedup_achieved=null`），`acceptance_rate=34.04%`，`mean_emitted_tokens=1.48`，`fast_commits=5`，`workspace_bytes=223,398,300`（`213.0 MiB`），`cuda_peak_increment_bytes=327,380,992`（`312.2 MiB`），`peak_allocated_gib=13.827 GiB`。
5. **Phase 5 四套评测冒烟（`p5-summary.json` 及 4 个 `RESULTS.json`）**：
   - 全部 `COMPLETE`、`observed == expected`、输出 `confidence_interval`：`stress` `16/16`（7 轨全 `1.0`，`hallucination_rate=0.0`）；`text` `12/12`（`IFEval=1.0`, `LiveCodeBenchV6=1.0`, `AIME2025=0.5`）；`memory` `2/2`（`exact_match=0.75`）；`vision` `4/4`（`chartqa=1.0`, `ai2d=0.5`；需安装匹配 PyTorch 版本的 `torchvision`）。
6. **Phase 6 外部服务框架（`p6-vllm-summary.json`、`p6-vllm-memory-cudagraph-check.json`、`p6-sglang-summary.json`、`p6-sglang-diag.json`）**：
   - **vLLM**：PyPI `vllm==0.28.0 / 0.29.0` 在 `mode=0 + cudagraph_mode=FULL_DECODE_ONLY` 下存在上游 `Qwen3_5ForCausalLM` GDN 解码状态回归（即使移除全部 `EdgeRockMemory` 与 `EdgeRockDecoderLayer` 仍复现）；加 `--enforce-eager` 后与原生引擎贪婪输出 100% 逐 token 一致，且 `BS=1/3/8` 并发全部通过；独立 GPU 测试证实 `IndependentGQAMemory` 自身在 SM90 CUDA Graph + `PAD_SLOT_ID=-1` 下 `valid_rows_max_diff == 0.0`。
   - **SGLang `0.5.20`**：在 CUDA 12.8 主机需 `--prerelease=allow`、`setuptools wheel` 与 `SGLANG_ENABLE_JIT_DEEPGEMM=0`；开启 `--cuda-graph-bs-decode 1 2 4` + `--attention-backend fa3` 下，贪婪输出与原生逐 token 对齐，`BS=1`（`2.859 s`）、`BS=3 -> 4` 填充图、`8` 并发（`1,600` tokens/条，两波 `9.72 s / 19.13 s`）全部通过。

---

## 二、Step 1 详细执行清单

### 任务 1：更新仓库用户文档（保持历史 H800 数据与本次 H100 复验严格分层）
1. **[docs/runtime.md](../../runtime.md)**：
   - 保留 `Current Runtime qualification (2026-10-18)`（H800）原文不覆写；
   - 在其后新增 `Hopper H100 SXM re-acceptance (2026-12-02)` 小节，登记 `B=1` / `B=512` 3 轮与中位 TPS、峰值显存、双进程 SHA-256、`B=1 128K+4K` 峰值显存（`16.000 GiB`）、四类 `--workload-mode` 实测表、以及 `B=1` 前缀缓存与 $n$-gram 投机解码真机实测结果（诚实写明短题无净加速）。
2. **[USAGE.md](../../../USAGE.md)**：
   - 核对是否存在旧版 `FP32 at B1 / FP16 at B>1` 状态口径并统一至 `BF16 across all batch sizes`（同时保留历史报告区分说明）；
   - 在 **Native single-request text generation**（约 L151）将 *"Throughput and memory on the 4B checkpoint require measurements on the intended hardware."* 补充为已实测数据摘要（指向 `docs/runtime.md`）；
   - 在 **Native serving frameworks — vLLM**（约 L159–L174）增补说明：PyPI `vllm==0.28.0 / 0.29.0` 存在上游 `Qwen3_5ForCausalLM` `FULL_DECODE_ONLY` GDN 回归，使用 PyPI `0.28/0.29` 时应改用 `--enforce-eager`；
   - 在 **Native serving frameworks — SGLang**（约 L178–L195）增补 CUDA 12.8 宿主机需 `SGLANG_ENABLE_JIT_DEEPGEMM=0` 与安装 `--prerelease=allow` 提示；
   - 在 **Evaluation**（约 L197–L215）增补 `--suite vision` 需要安装与当前 PyTorch 匹配的 `torchvision`（如 `torchvision==0.23.0+cu128`）以及低核数主机传入 `--cpu-workers 8/16` 的提示。
3. **[docs/hardware-requirements.md](../../hardware-requirements.md)**：
   - 更新顶部“复核时未在本机实际运行”注记与第三节显存表：补充本次 H100 SXM 实测点（`B=1 4K+2K: 14.27 GiB`、`B=1 128K+4K: 16.00 / 16.53 GiB`、`B=32: 18.31 / 18.89 GiB`、`B=512 4K+2K: 63.58 GiB`）；
   - 在 `4.2` 视觉章节补上 `torchvision` 依赖；在 `4.4` 补充 `verifier_worker_counts` 按 `--cpu-workers` 自动收敛的已实现逻辑；在 `4.5` 补上 PyPI `vllm 0.28/0.29` `--enforce-eager` 与 SGLang `SGLANG_ENABLE_JIT_DEEPGEMM=0` 实测边界。
4. **（可选）检查 [GEMINI.md](../../../GEMINI.md)**：确认其命令与 Gotchas 与最新文档无矛盾（目前第 1 条 Gotcha 提到 `USAGE.md` 有旧表，若修完 `USAGE.md` 顺手同步该句）。

### 任务 2：回填技术报告 LaTeX 并重编 PDF
1. 先检查以下 LaTeX 章节中所有与运行时资格、工作负载模式、前缀缓存、投机解码、vLLM/SGLang 相关的段落（保留历史报告图表与 `2026-10-18` H800 表不覆写）：
   - [docs/report/latex/chapters/systems.tex](../../report/latex/chapters/systems.tex)（约 L55–L61）
   - [docs/report/latex/chapters/runtime_appendix.tex](../../report/latex/chapters/runtime_appendix.tex)（约 L40–L68：`tab:release-qualification` 增加 H100 SXM 2026-12-02 行或并列小表，`tab:backend-matrix` 同步实测边界）
   - [docs/report/latex/chapters/extensions_appendix.tex](../../report/latex/chapters/extensions_appendix.tex)（补充 `prefix_cache` `1.26×` HTTP 命中与 `draft_k=3` $n$-gram 投机解码真实墙钟/工作区实测，明确诚实呈现无净加速事实）
   - 检查 [docs/report/latex/chapters/discussion.tex](../../report/latex/chapters/discussion.tex) 是否有“unmeasured on 4B hardware”等需要收紧/更新的表述。
2. 在 `/root/EdgeRock/docs/report/latex/` 下用本机已安装的 `/usr/bin/pdflatex` 完整编译（注意 2–3 遍以稳定交叉引用，清理临时 `.aux/.log/.out` 或输出到 `/tmp` 再复制 `main.pdf` 到 [docs/report/EdgeRock_Technical_Report.pdf](../../report/EdgeRock_Technical_Report.pdf)）：
   ```bash
   cd /root/EdgeRock/docs/report/latex
   pdflatex -interaction=nonstopmode -halt-on-error -output-directory=/tmp/edgerock-tex main.tex
   pdflatex -interaction=nonstopmode -halt-on-error -output-directory=/tmp/edgerock-tex main.tex
   cp /tmp/edgerock-tex/main.pdf /root/EdgeRock/docs/report/EdgeRock_Technical_Report.pdf
   ```
   检查 `/tmp/edgerock-tex/main.log` 确保无 `Undefined control sequence`、无 `LaTeX Warning: Reference .* undefined`、无严重 overfull hbox 崩版。
   *(注：`docs/report/EdgeRock_Technical_Report_zh-CN.pdf` 仓库内无中文 `.tex` 源码，保持原文件不动，勿误改。)*

### 任务 3：终态回归校验与 Git 提交整理
1. **必跑验证命令**（注意：`.venv/bin/python` 软链指向沙箱外 `/root/miniconda3/bin/python`，沙箱内可能报 `No such file`，按 `<terminal_sandbox>` 规则先试沙箱再提权）：
   - `git diff --stat runtime/optimizations/*.py` → **必须为空**（8 个冻结文件严禁任何修改）；
   - `python3 -c "import json; json.load(open('runtime/optimizations/SOURCE.json'))"` → JSON 合法；
   - `PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider` → **必须 `105 passed`**。
2. **Git 提交前先与用户确认未跟踪文件的去留**（重要！切勿盲目 `git add -A`）：
   - `.gitignore` 已忽略 `outputs/`、`checkpoints/`、`.venv/`、`__pycache__/`；
   - 但根目录与 `.superpowers/` 下存在一批早期审稿/规划过程文件，提交前请先列给用户确认哪些入库、哪些保持 untracked（或移入 `.gitignore`）：
     - `.superpowers/`
     - 根目录 `edgerock-p0-p3-*.md`、`edgerock-report-zh-review-*.md`、`edgerock-research-roadmap-2026-11-06.md`、`edgerock-report-en.pdf`、`edgerock-report-zh.pdf`
     - `AGENTS.md`、`GEMINI.md`、`docs/superpowers/`
   - 确认边界后，按 [AGENTS.md](../../../AGENTS.md) 的提交风格（简短祈使句，如 `Add P0-P3 training, diagnostics, and serving modules`、`docs: record 2026-12-02 H100 SXM hardware acceptance`）拆分清晰、聚焦的 `git commit`；**除非用户显式要求，不要执行 `git push`**。

---

## 三、约束与防踩坑提醒

- **严禁改动 8 个冻结文件**：`runtime/optimizations/*.py` 必须保持 `git diff` 为空；
- **品牌拼写**：全文使用 `Runpod`（仅首字母大写，不要写 `RunPod`）；
- **数字诚实原则**：不得混淆历史报告数据（`H800` / 预统一版）与当前全批次 BF16 资格数据（`2026-10-18 H800` 与 `2026-12-02 H100 SXM`）；投机解码 `draft_k=3` 必须如实报告短题 `9.471s vs 7.142s`（无净加速）；vLLM 必须如实说明 PyPI `0.28/0.29` 上游 `FULL_DECODE_ONLY` GDN 回归及 `--enforce-eager` 实测结论；
- **不得泄露凭证**：切勿打印或提交任何 API Key / `.bashrc` / `mcp_config.json`。
