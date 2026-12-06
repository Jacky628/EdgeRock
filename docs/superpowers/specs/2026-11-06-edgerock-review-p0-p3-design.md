# EdgeRock 综合审核报告（P0–P3）代码实现设计规范

- **日期：** 2026-11-06
- **依据文档：** [edgerock-report-zh-review-synthesized.md](../../../edgerock-report-zh-review-synthesized.md)、[methods.tex](../../report/latex/chapters/methods.tex)、[diagnostics.tex](../../report/latex/chapters/diagnostics.tex)、[runtime.md](../../runtime.md)
- **代码基准：** `63df0392d7f7a68a5c77bbfb3bbc30f95c845d71`

---

## 1. 背景与目标（Intent & Why）

综合审核报告指出，EdgeRock-4B 已证明有界持久历史状态（97.76 MiB/序列总持久历史；72.00 MiB 配置注意力 KV 上界）可以支撑较强数学推理与高并发长序列吞吐，但当前公开仓库（`edgerock-runtime`）仅包含冻结的推理与基准评测代码，存在四层关键工程与实验缺口：

1. **P0（复现、归因、诊断与发布口径）：**
   - 公开代码中准入评分器含 `u.detach()` 与 `scores.detach()` 且硬 `Top-K` 不可导，缺少可核验梯度的训练损失实现、四阶段配方配置与最小可运行训练闭环；
   - 缺少受控消融变体（保留全注意力的源模型对照、同底座无 RMA 模型、匹配 372,310,272 参数量的 FFN/旁路扩容对照、移除独立 SwiGLU 写入器或改用随机/最近性/启发式准入的因子消融）；
   - 变量绑定短板（53.1% 完整上下文成功率）缺少按提交边界与答题时刻的时序观测、空项权重与输出范数统计，以及因果干预（强制保留 oracle、屏蔽/恢复记录、分支输出替换）；
   - `USAGE.md` 仍残留旧版 FP32/FP16 循环状态说明，与 `inference_kernels.py`（全批次 `bf16_non_anchor`）及 `docs/runtime.md` 不一致，且基准工具仅支持合成共享提示与固定长度无 EOS 模式。
2. **P1（记忆机制独立消融与压力评测）：**
   - 缺少事后效用排序监督、容量感知可学习空项（$\ell_{0,h} = \log n + b_h$，覆盖 Torch 与 CUDA Triton 路径）、静态长期＋近期配额与可选反馈/年龄淘汰、等 KV 预算下全局与逐层异构 $(W_l, K_l, C_l)$ 容量配置（贯穿模型、缓存、内核与 vLLM/SGLang 适配器）；
   - 缺少覆盖长度、独立事实密度、状态覆盖更新、重复高分干扰、语义重述、无答案拒读及多模态槽位竞争的压力评测集生成器与上下文簇级 Bootstrap 置信区间统计。
3. **P2（两跳读取与完整混合状态前缀缓存）：**
   - 缺少面向“记录已留存但多跳寻址失败”的可选层内两跳读取（未旋转查询更新＋RMSNorm＋RoPE＋全库归约后二次读取，单次候选写入/提交）；
   - 缺少覆盖 GDN 循环/卷积状态、SWA 环、RMA 已提交/pending、位置坐标与末尾 logits 的完整混合状态前缀快照缓存原型（含 $t \bmod C = 0$ 省略 8 MiB pending 载荷优化、SHA-256 完整前缀键、容量预算与 LRU 淘汰）。
4. **P3（事务性投机解码与拒绝回滚）：**
   - 缺少对 `mtp_num_hidden_layers: 1` 草稿权重的显式可用性核查，以及在跨 $C=256$ 提交边界下仍严格保持 GDN/SWA/RMA 状态语义的事务性检查点、因果验证、贪心等价与随机目标分布保持（拒绝采样＋独立 counter-PRNG 子流）实现及净加速核算。

---

## 2. 目标、非目标与反目标（Goals, Non-Goals, Anti-Goals）

### 2.1 目标（Goals）
- **零回归兼容默认推理路径：** 在默认 `config.json` 配置下，`EdgeRockConfig`、`EdgeRockModel`、`EdgeRockForCausalLM`、`IndependentGQAMemory`、`FixedMemoryHybridDynamicCache`、`Engine`、`vllm_edgerock.py` 与 `sglang_models/edgerock.py` 的参数名、参数量（8 层 RMA 共 372,310,272 参数）、持久状态字节数与推理输出保持 100% 向后兼容。
- **双环境按项目与论文规范运行：**
  - **论文/生产环境（Linux Hopper SM90 80GB GPU）：** 完整支持 `--backend cuda`（BF16 权重/KV/GDN 存储、FP32 状态更新、FLA、TileLang、`causal-conv1d`、FlashAttention-2、Triton 预填充/解码内核、多卡 DuckDB/Parquet 评测及 vLLM/SGLang 适配器）与 PyTorch 多卡 BF16 训练/消融。
  - **便携/本地验证环境（`--backend torch`，CPU FP32 / CUDA BF16）：** 所有 P0–P3 模块均支持任意缩比 `EdgeRockConfig` 与标准 4B 配置，在无 GPU 机器上也可通过 `pytest` 对梯度、不变量、跨边界等价性、干预效应与统计置信区间完成端到端自动化验证。
- **单因素可组合开关：** P0 消融项、P1 记忆机制、P2 两跳读取/前缀缓存、P3 投机解码均通过显式配置字段或独立运行时组件启用，支持报告第 7.2 节要求的“先单因素、后组合”实验协议。

### 2.2 非目标（Non-Goals）
- 不在本仓库内打包数 TB 预训练语料或预跑完完整 4B 四阶段大规模集群训练权重（本工作提供完整可执行的训练目标、阶段控制器、数据接口及最小可复现实验闭环，供在集群挂载真实数据与检查点后直接运行）。
- 不重写 Qwen3.5 的 24 个 GDN 骨干算子为 Mamba-3 或高阶张量状态（遵循路线图建议，保持骨干受控以隔离 RMA 机制贡献）。
- 不修改外部 `vllm` 或 `sglang` 上游仓库源码；所有服务侧适配均在本仓库 `vllm_edgerock.py`、`sglang_models/edgerock.py` 与 `runtime/serving/` 内完成。

### 2.3 反目标（Anti-Goals — 即使“能跑”也视为失败的做法）
- **严禁伪造训练梯度：** 不能用直通随机噪声冒充评分器训练，辅助排序损失必须真实作用于未 detach 的 `admission_down` / `admission_up` 输出，且不得让未来查询信息泄漏进学生的前向因果输入。
- **严禁把诊断 Oracle 计入有界状态成绩：** 强制保留证据或全历史缓存上界必须带 `is_oracle_diagnostic=True` 标记，与正常有界状态结果严格隔离。
- **严禁在 CUDA 分片内部做局部两跳：** `committed_gqa` 采用 4-split 归约，两跳读取必须在第一次 `_read_parts + _read_reduce` 完成全库归一化后更新未旋转查询，再执行第二次全库读取，且候选写入与块提交只执行一次。
- **严禁不完整的前缀快照或投机回滚：** 前缀缓存不能只存 RMA 锚点或只哈希末尾块；投机验证跨 256 边界时不能跳过块提交，随机采样回滚不能无条件重置同一 RNG 步导致死循环重复拒绝。

---

## 3. 系统约束与仓库约定（Constraints）

1. **导入路径约束：** `run.py` 会移除 `PYTHONPATH` 并把 `<repo_root>` 与 `<repo_root>/runtime` 插入 `sys.path`。因此：
   - 顶层模块：`configuration_edgerock.py`、`modeling_edgerock.py`、`vllm_edgerock.py`、`sglang_models/edgerock.py`、`run.py`。
   - `runtime/` 下子包通过 `from model...`、`from training...`、`from diagnostics...`、`from serving...`、`from evaluation...` 互相导入；测试通过 `PYTHONPATH=.:runtime pytest -q` 运行。
2. **依赖与环境约束：** Python $\ge 3.10$，PyTorch $\ge 2.5/2.6$，配套 `./wheels/transformers-5.7.0.dev0-py3-none-any.whl`（提供 `transformers.models.qwen3_5`）。所有可选 CUDA 扩展（`fla`、`flash_attn`、`causal_conv1d`、`tilelang`、CUDA `triton`）均按需延迟导入，确保 `--backend torch` 在纯 CPU 环境零报错运行。
3. **代码风格：** 4 空格缩进，`snake_case` 函数/模块，`PascalCase` 类，`UPPER_SNAKE_CASE` 常量，保持可移植 Torch 逻辑与 CUDA Triton 优化清晰分层。

---

## 4. 模块化详细设计（Architecture & Component Specifications）

### 4.1 配置扩展：`configuration_edgerock.py`

保持默认 `config.json` 加载结果完全不变，在 `EdgeRockConfig` 中增加规范化的辅助解析方法与可选扩展字段（均存放在 `config.independent_memory` 字典或顶层可选属性中，未设置时取默认值）：

```python
DEFAULT_INDEPENDENT_MEMORY = {
    "enabled": True,                      # False -> P0 无 RMA 同底座对照 (GDN + SWA)
    "capacity": 1024,                     # 全局默认 K
    "max_commit_chunk": 256,              # 全局默认 C
    "admission_rank": 256,
    "writer_intermediate_size": 2560,
    # P0 训练与消融开关
    "detach_scorer_input": True,          # M0 为 True；联合适配可设为 False
    "writer_mode": "swiglu",              # "swiglu" | "identity" | "shared_swa_kv"
    "admission_policy": "learned",        # "learned" | "recency" | "random" | "heuristic_norm"
    "random_admission_seed": 20260923,
    "param_match_ffn_intermediate": 0,    # >0 时在无 RMA 模式下挂载参数匹配旁路 SwiGLU FFN
    # P1 记忆机制开关
    "null_logit_mode": "zero",            # "zero" | "capacity_aware" (l_{0,h} = log n_g + b_h)
    "quota_recent_slots": 0,              # >0 时启用静态长期(K - Q) + 近期(Q)配额，去重并双向补槽
    "quota_recent_blocks": 1,             # 近期配额覆盖的最近已完成块数（默认 1 块 = C tokens）
    "age_decay_lambda": 0.0,              # >0 时使用可扫描静态优先级 a_i + lambda * t_i
    "feedback_enabled": False,            # True 时启用逐块读取反馈/年龄惩罚重评分（退化为逐块顺序预填充）
    "feedback_rho": 0.9,
    "feedback_lambda": 0.0,
    "age_penalty_mu": 0.0,
    "admission_timing": "arrival",        # "arrival" | "block_end"（块结束因果局部汇聚评分）
    "per_layer_capacities": None,         # Optional[dict[str|int, dict(window, capacity, max_commit_chunk)]]
    # P2 两跳读取开关
    "two_hop_enabled": False,
    "two_hop_rank": 256,
    "two_hop_init_eta": 0.1,
    "two_hop_init_gamma": 0.0,            # 初始为 0，确保初始化时精确退化为单跳输出
    "two_hop_layers": None,               # None 表示所有启用 RMA 的层；或指定层索引列表如 [19, 23, 27, 31]
}
```

- 新增 `EdgeRockConfig.get_layer_memory_spec(layer_idx: int) -> LayerMemorySpec(window, capacity, max_commit_chunk, enabled, two_hop)`：
  - 校验每一层满足 $W_l \ge C_l > 0$ 且（当 `enabled=True` 时）$K_l > 0$，以及 $K_l \ge \text{quota\_recent\_slots} \ge 0$。
  - 提供预设构造函数（`make_capacity_schedule(preset, config)`）：支持 `"uniform"`、`"(1536,512)"`、`"(512,1536)"`、`"deep_anchor_heavy"`（前四层 `(1536,512)`、后四层 `(512,1536)`）与 `"shallow_anchor_heavy"`（反向），保证 $\sum W_l = \sum K_l = 8192$、$M_{KV} = 72\text{ MiB}$。

---

### 4.2 P0-1：评分器训练机制、四阶段配方与最小复现闭环（`runtime/training/`）

新建子包 `runtime/training/`：
- `runtime/training/__init__.py`
- `runtime/training/losses.py`
- `runtime/training/stages.py`
- `runtime/training/minimal_case.py`

#### 4.2.1 `modeling_edgerock.py` 中的训练前向支持（工程默认决策）
1. **原始准入分数暴露：** 在 `IndependentGQAMemory._query_scores` 中：
   - 若 `detach_scorer_input=True`（默认），计算 `scorer_in = u.detach()`；若 `False`，`scorer_in = u`。
   - 计算 FP32 `scores`（形状 `[B, T, G]`）。当 `self.training` 或上下文开启 `capture_admission_scores=True` 时，将未 detach 的 `scores` 保存在轻量瞬态属性 `self._last_raw_scores`（或通过可选收集器回调返回），供外部排序损失直接反向传播；而送入 `exclusive_prefix_topk` 选择算子的仍是 `scores.detach()`，严格保持前向硬 Top-K 因果选择语义。
2. **可训练的分块缓存传递与 CUDA 自动求导回退：**
   - 当 `cache_layer is not None` 时，仅在 `not (self.training and torch.is_grad_enabled())` 下进入 `with torch.no_grad():`。在训练态分块推进时，允许当前块的计算图保留梯度，而在写回 `cache_layer.memory_state` 时将状态张量 `.detach()` 存储（标准截断 BPTT 边界契约）；跨年龄候选对的排序训练按报告第 5.1 节要求，对抽样历史位置重算当前权重下的实时表示 `a_i` 后再与当前块 `a_j` 配对求损失，绝不把缓存中的历史 detached `scores` 充当可微张量。
   - 由于 `runtime/model/independent_memory.py` 中的 Triton `_indexed_forward` 是纯前向推理内核（不含自定义 `autograd.Function` 反向内核），当 `torch.is_grad_enabled()` 为真时，即使 `self.backend == "cuda"`，`IndependentGQAMemory` 亦自动走可微的 `indexed_gqa_torch` / PyTorch 算子路径（骨干 GDN/SWA 仍可使用 FLA/FlashAttention-2）；在 `eval()` / `no_grad` 推理态下则恢复全速 Triton 内核路径。

#### 4.2.2 事后效用提取与辅助损失（`runtime/training/losses.py`）
1. **离线教师事后效用标签（`compute_posthoc_utility`）：**
   - 输入：教师模型（全注意力源模型或长窗口模式模型）、序列 `input_ids` / `attention_mask`、局部窗口半径 $W$、未来观察上限 $H_{\text{future}}$、代理模式 `proxy_mode in {"attention_mass", "value_weighted_attention", "leave_one_out_loss"}`。
   - 在 `torch.no_grad()` 下计算每个候选位置 $i$ 在离开局部窗口后（查询位置 $t \in [i + W, \min(T, i + W + H_{\text{future}}))$）获得的按 KV 组聚合效用 $u_{i,g}^*$。**未来 token 仅用于生成离线标量标签 $u_{i,g}^*$，学生模型前向严格只看 $\le i$ 的因果前缀。**
2. **成对排序损失（`pairwise_admission_ranking_loss`）：**
   - 对同组候选对 $(i, j)$（$|u_{i,g}^* - u_{j,g}^* > \epsilon_{\text{tie}}$ 或 $|u_{i,g}^* - u_{j,g}^*| > \epsilon_{\text{tie}}$），令 $y_{ij} = \operatorname{sign}(u_{i,g}^* - u_{j,g}^*)$：
     $$\mathcal{L}_{\text{rank}} = \frac{1}{|\mathcal{P}|}\sum_{(i,j,g)\in\mathcal{P}} \log\left(1 + \exp\left(-y_{ij}\frac{a_{i,g} - a_{j,g}}{T_{\text{rank}}}\right)\right)$$
   - 支持同块内配对与重算历史候选的跨年龄配对，固定温度 $T_{\text{rank}}$ 与组内归一化策略。
3. **联合损失（`edgerock_training_loss`）：**
   $$\mathcal{L} = \mathcal{L}_{\text{LM}} + \lambda_r \mathcal{L}_{\text{rank}} + \lambda_d \mathcal{L}_{\text{distill}} + \lambda_q \mathcal{L}_{\text{delayed\_qa}}$$
   其中 $\mathcal{L}_{\text{distill}}$ 为教师与学生有效预测位置上的温度缩放前向 KL 散度；延迟提问分支（`delayed_qa`）在主历史快照的克隆副本上执行，**问答 token 不回写污染主历史状态**（对齐路线图第 5.3 节）。

#### 4.2.3 四阶段转换配方、权重转换器与最小复现案例（`stages.py`、`ablations.py` & `minimal_case.py`）
- **源模型检查点转换器（`convert_qwen35_to_edgerock`）：** 将原生 `Qwen3_5ForCausalLM` 权重一键转换为 `EdgeRockForCausalLM` 或任一 P0 消融变体配置（自动写入 `fixed_memory_revision` 并执行论文规定的零初始化：`write_down_proj`、`admission_up`、`read_scale/gate` 或旁路输出投影置零），打通从 `Qwen3.5-4B` 到四阶段训练的起点。
- `STAGE_RECIPES` 与轻量 `StageTrainer`（兼容单设备与 `torchrun` DDP 多卡 BF16 执行）明确定义四阶段可训练参数过滤器 `configure_stage_trainable_params(model, stage)` 与单步训练循环：
  - `M0`（RMA 适配）：冻结 `embed_tokens`、GDN、SWA、MLP、`lm_head`，仅训练 `layers.*.memory.*`（含评分器、写入器、RMA QKVO 与门控），开启 $\mathcal{L}_{\text{LM}} + \lambda_r \mathcal{L}_{\text{rank}} + \lambda_d \mathcal{L}_{\text{distill}}$。
  - `R`（联合适配）：解冻全模型参数，联合训练骨干与 RMA，可选 `detach_scorer_input=False`。
  - `S`（监督后训练）：仅对 `<|im_start|>assistant\n<think>\n...` 响应区间计算带掩码交叉熵（加可选保留排序正则）。
  - `RLVR`（可验证奖励强化学习）：实现组相对策略梯度（GRPO 风格 token-level 损失 + 参考模型 KL 惩罚），接入仓库现有 `scoring.verification` 验证器接口。
- `run_minimal_scorer_repro(...)`（同时暴露为 CLI 子命令 `python -I run.py train-demo`）：
  - 构建缩比 `EdgeRockForCausalLM` 与合成“写入键值事实—窗口外干扰填充—延迟查询”数据集；
  - 自动核验并输出 JSON 报告：（1）仅用 $\mathcal{L}_{\text{LM}}$ 时评分器参数梯度范数精确为 `0.0`；（2）加入 $\mathcal{L}_{\text{rank}}$ 后 `admission_down` 与 `admission_up` 梯度非零且参数实质更新；（3）若干步训练后，留出集上关键事实相对于干扰 token 的准入排序准确率（Pairwise Accuracy）与 Top-K 召回率显著上升，延迟回答交叉熵显著下降。

---

### 4.3 P0-2：参数/内存完整账本与公平归因消融（`runtime/training/ablations.py`）

1. **精确账本核算器（`audit_architecture_and_state`）：**
   - 参数账本：对任意 `EdgeRockConfig`（默认 4B 下精确输出 `q_k_v_o=209,715,200`、`writer=157,286,400`、`scorer=5,251,072`、`norms_and_gates=57,600`、`total_rma=372,310,272`）逐项核验。
   - 四个内存口径账本（对齐报告 2.2 节）：
     1. `attention_kv_config_bound_bytes`（4B 默认：`75,497,472` bytes = `72.00 MiB`）
     2. `decode_kv_payload_bytes`（局部环存 $W_l - 1$ 个历史位置：4B 默认约 `71.97 MiB`）
     3. `persistent_history_bytes`（注意力 KV + 24 层 GDN 循环状态 + 卷积状态 + 分数/位置/计数元数据；区分原生全批次 BF16、论文历史 B1 FP32 / B>1 FP16、适配器 FP32 口径）
     4. `measured_device_bytes`（运行时实测权重 + 图 + 工作区 + 分配器峰值）。
2. **受控对照模型构造器（`build_ablation_config` / `build_ablation_model`）：**
   - `"edgerock_full"`：完整 RMA 默认架构。
   - `"source_full_attention"`：8 个全注意力层保留无窗口截断因果注意力（设置 `fixed_memory_swa_window = max_position_embeddings` 且 `independent_memory.enabled = False`），用于隔离后训练配方贡献。
   - `"gdn_swa_no_rma"`：同底座 `GDN + SWA`，`independent_memory.enabled = False`（不实例化 `layer.memory`，也不分配 `IndependentMemoryState`）。
   - `"gdn_swa_param_matched"`：无 RMA（零远端 KV 状态），但在 8 个 SWA 解码层挂载参数匹配的并行 SwiGLU 旁路模块 `ParameterMatchedSidecarMLP`（按 4B 默认 $D=2560$，每个模块精确匹配 $372,310,272 / 8 = 46,538,784$ 参数：通过主旁路中间维 $I_{\text{side}} = 6068$ 配合低秩残差支路使每层参数量**精确等于** `46,538,784`，8 层合计误差为 `0` 参数！初始化输出投影为零以保持转换起点等价）。
   - **RMA 内部 2×2 因子与简单准入替代（在 `IndependentGQAMemory` 内原生支持）：**
     - `writer_mode="identity"`：跳过 `write_gate/up/down_proj`（节省 157.3M 参数），直接令 $w_t = u_t$ 投影生成独立 K/V。
     - `writer_mode="shared_swa_kv"`：解码层将当前 SWA 已计算的未旋转或已旋转 K/V 直接传入 RMA 写入通道，验证“独立写入表示 vs 复用原注意力 KV”。
     - `admission_policy`：
       - `"learned"`：原学习评分器；
       - `"recency"`：$a_{t,g} = \text{float}(t)$（保留最新滑出/提交的记录）；
       - `"random"`：基于无状态确定性哈希 `counter_uniform` 由 `(seed, group, causal_position)` 生成静态伪随机分数（保持静态 `merge_topk` 前缀可扫描性！）；
       - `"heuristic_norm"`：$a_{t,g} = \|w_t\|_2$（免训练表示范数启发式）。

---

### 4.4 P0-3：变量绑定时序因果诊断与干预框架（`runtime/diagnostics/`）

新建子包 `runtime/diagnostics/`：
- `runtime/diagnostics/__init__.py`
- `runtime/diagnostics/recorder.py`
- `runtime/diagnostics/interventions.py`
- `runtime/diagnostics/variable_binding.py`

1. **时序边界与查询观测器（`MemoryDiagnosticRecorder`）：**
   - 以非侵入上下文管理器 `with recorder.attach(model):` 挂载到所有 `IndependentGQAMemory` 层：
   - **提交边界快照（每个完成的 $C=256$ 块边界 $b$）：** 记录每层每组的准入阈值 $\tau_{b,g}$、单调性检查 $\tau_{b+1,g} \ge \tau_{b,g}$、新进入槽位数 $|\mathcal{M}_{b+1,g} \setminus \mathcal{M}_{b,g}|$、保留记录年龄均值/分位数、组间来源位置 Jaccard 重叠度、候选原始分数均值/标准差；若提供目标证据区间 `evidence_spans`，精确标记证据在各边界是 `admitted`、`evicted_before_query`、`retained_at_query` 还是 `evicted_after_query`。
   - **查询时刻与空项污染测量（对齐报告 4.1 节）：** 对指定查询位置（如 `<think>` 开始处及最终答案生成步）精确记录：
     - 每头空项注意力权重 $\alpha_{0,t,h} = (1 + \sum_i e^{\ell_{ti,h}})^{-1}$；
     - 门控前读取向量范数 $\|e_{t,h}\|_2$、门控标量 $g_{t,h}$、门控后残差贡献范数 $\|W_O(g_t \odot e_t)\|_2$；
     - 若存在目标证据槽位，记录目标证据获得的注意力权重之和与加权 value 投影贡献。
2. **因果干预执行器（`MemoryInterventionSpec`）：**
   - 在 `IndependentGQAMemory` 的提交与读取钩子点支持四类受控因果干预（对齐报告 3.4 节第 4 条）：
     1. **关键证据强制保留（`force_retain_positions`，诊断上界 `is_oracle_diagnostic=True`）：** 将指定证据位置的准入分数置为 `+1e30`（有限极大值以保持同分位置序确定性），检验“若关键变量绑定事实永不被淘汰，准确率恢复多少”。
     2. **相关记录查询期屏蔽 / 恢复（`mask_source_positions` / `inject_records`）：** 在查询读取已提交库时，屏蔽指定来源位置（logit 置 $-\infty$）或将预先备份的证据 KV 注入空闲/最低分槽位，直接测量证据槽位对输出的因果效应。
     3. **分支输出替换 / 置零（`ablate_layers` / `override_rma_output`）：** 对指定层或全部层的 RMA 输出置零或替换为参考激活，分离寻址失败与下游组合推理失败。
     4. **中间变量链提示构造器（`build_intermediate_binding_prompt`）：** 生成受控中间跳提示对照，区分“两步事实均在库内但模型未能链式消解”与“单步事实丢失”。

---

### 4.5 P0-4：文档发布口径对齐与基准工作负载扩展

1. **修订 `USAGE.md`（对齐 `docs/runtime.md` 与 `inference_kernels.py`）：**
   - 更新 `Precision profiles` 表格与说明：明确当前发布的原生 `--backend cuda`（含 `fast` 与 `reference`）在**所有批大小**下均采用 **BF16 GDN 循环状态存储（`bf16_non_anchor`）＋ FP32 状态更新累加**；将论文中的“B1 FP32、B>1 FP16”明确标注为历史报告基准配置，与当前发布版验收（4K+2K，含物理环 `EFFICIENT_ATTENTION` 确定性修正）分列说明。
   - 单独说明 vLLM 与 SGLang 适配器的循环状态精度（命令中显式配置 FP32），不与原生运行时混同。
   - 补充四个内存口径说明及“AIME 2024–2026 三年平均 pass@1 得分比 96.3%”的精确限定。
2. **扩展 `run.py benchmark` 与 `runtime/benchmark_workloads.py`：**
   - 保持现有命令行参数与默认行为（固定长度、无 EOS、合成共享提示 `--k min(8, batch)`）100% 不变；
   - 新增可选参数 `--workload-mode {fixed_shared, unique_prompts, natural_stop, mixed_length}`、`--enable-eos`、`--backend`（允许 `--backend torch` 在非 Hopper 环境验证基准流程），并在输出 JSON 回执中完整写入硬件/代码提交哈希、权重与循环状态精度、提示共享比例、EOS/截断统计及 P50/P95/P99 请求时延（在流式/混合长度模式下）。

---

### 4.6 P1-1：记忆机制改进与逐层异构容量（Torch + CUDA 双路径）

1. **容量感知空项（`null_logit_mode="capacity_aware"`，报告 5.2 节）：**
   - 当启用时，`IndependentGQAMemory` 注册 `self.null_logit_bias = nn.Parameter(torch.zeros(self.heads))`（每层 16 个 FP32/BF16 标量）。
   - 对有效槽位数 $n_g = \sum_{j=1}^K \mathbb{I}[\text{pos}_{g,j} \ge 0]$：
     - 当 $n_g = 0$ 时，输出精确为零向量；
     - 当 $n_g > 0$ 时，头 $h$（所属组 $g = g(h)$）的空项 logit 为 $\ell_{0,h} = \log n_g + b_{\text{null},h}$，读取输出为：
       $$e_h = \frac{\sum_{i: \text{pos}_{g,i} \ge 0} \exp(\ell_{i,h} - m_h)\, v_{g,i}}{\exp(\ell_{0,h} - m_h) + \sum_{i: \text{pos}_{g,i} \ge 0} \exp(\ell_{i,h} - m_h)}, \quad m_h = \max\bigl(\ell_{0,h},\ \max_i \ell_{i,h}\bigr).$$
   - **Torch 序列与解码路径：** 在 `indexed_gqa_torch` / `_gqa_tile` 与 `_decode` 中用带数值下溢保护的精确在线/分块 softmax 实现（不再受 `F.scaled_dot_product_attention` 固定零 logit 限制）。
   - **CUDA Triton 路径（`runtime/model/independent_memory.py`）：**
     - `_indexed_forward` / `indexed_gqa(query, key, value, references, null_bias=None)`：当 `null_bias is None` 时走原快路径；当传入 `null_bias` 时，先统计有效引用数 $n_g$，初始化 `maximum = tl.where(n_valid > 0, null_logit, 0.0)`、`denominator = tl.full((BM,), 1.0, tl.float32)`，并在存储前对 `n_valid == 0` 掩码置零。
     - `_read_parts` + `_read_reduce` / `committed_gqa(query, state, indices=None, null_bias=None)`：`_read_parts` 额外输出每个 split 的有效槽位计数 `CountPart`（形状 `[B*G, splits]`，int32）；`_read_reduce` 汇总 $n_g = \sum_s \text{CountPart}_s$，当 `null_bias is not None` 时对 $n_g > 0$ 计算 `null_logit = tl.log(n_g.to(tl.float32)) + b_h`，用 `maximum = tl.maximum(null_logit, tl.max(m, 0))` 与 `den = tl.exp(null_logit - maximum) + tl.sum(Den * scale, 0)` 稳定归约，$n_g == 0$ 直接写 `0.0`。

2. **静态长期＋近期配额与可选反馈淘汰（报告 5.3 节）：**
   - **可扫描线性时间偏置（`age_decay_lambda > 0`）：** 提交时将排序键设为 $\tilde{a}_{t,g} = a_{t,g} + \lambda t$（FP32，带大序列缩放保护），保留完整 `exclusive_prefix_topk` 并行前缀扫描性质。
   - **静态配额（`quota_recent_slots = Q > 0`）：**
     - 定义纯函数 `select_quota_topk(bank_tuple, cand_tuple, capacity=K, recent_quota=Q, recent_min_pos=...)`：
       1. 将合并池按 `pos >= recent_min_pos` 划分为近期池 $R$ 与远期池 $L$（按唯一 `(pos, ref)` 严格去重）；
       2. 从 $R$ 取 Top-$Q$，从剩余全部有效记录（$(L \cup R) \setminus \text{chosen}_R$）取 Top-$(K - |\text{chosen}_R|)$；若合并有效记录仍不足 $K$，空槽填充 `(-inf, -1, -1)`；若远期不足而近期有余，自动由剩余高分近期记录补满至 $K$。
     - 在 `_sequence`（当 `Q > 0` 时按块顺序推进以精确维护近期窗口语义）与 `_decode`（Torch 及 CUDA 辅助张量路径）统一调用，明确记录该模式放弃“全库等于全历史静态 Top-K”原不变量而换取近期槽位保底。
   - **可选读取反馈与年龄重评分（`feedback_enabled=True`）：**
     - 在 `IndependentMemoryState` 增加可选反馈统计张量（仅在 `feedback_enabled=True` 时分配，或通过侧挂字典维护以避免改动默认 dataclass 字段布局！**工程默认决策：保持 `IndependentMemoryState` 的 9 个 dataclass `fields()` 完全不变，以防破坏 `vllm_edgerock.py` 与 `sglang_models/edgerock.py` 对 `fields(state)` 的遍历契约；可选反馈状态挂载在非字段属性 `_feedback_ema` 上**）。
     - 按报告 5.3 节公式在每个块边界更新 $f_j^{b+1} = \rho f_j^b + (1-\rho)\bar{r}_j^b$ 与有效分数 $\tilde{a}_j^{b+1} = a_j + \lambda f_j^{b+1} - \mu ((b+1)C - t_j)/C$，并强制 `_sequence` 走逐块因果循环更新，诚实体现预填充无法静态并行扫描的真实开销。

3. **等 KV 预算与逐层异构容量（报告 5.4 节）：**
   - `Qwen3_5FixedWindowAttention(config, layer_idx)`、`IndependentGQAMemory(config, layer_idx)` 与 `FixedMemoryHybridDynamicCache(config)` 全部通过 `config.get_layer_memory_spec(layer_idx)` 获取本层的 `(W_l, K_l, C_l)`（兼容不传 `layer_idx` 的旧调用签名：`def __init__(self, config, layer_idx=None)`）。
   - `vllm_edgerock.py`：`memory_shapes(config)` 取各启用 RMA 层的 $(\max_l K_l, \max_l C_l)$ 作为统一 Mamba 状态池形状，同时各层 `EdgeRockMemory` 按本层实际 `(K_l, C_l)` 在池切片视图上读写；由于上游 vLLM V1 仅支持全局单一 `vllm_config.cache_config.sliding_window`，当各层 $(K_l, C_l)$ 异构而 $W_l$ 统一时直接运行，当 $W_l$ 跨层不等（如 `"deep_anchor_heavy"`）时默认抛出明确 `ValueError`（除非显式开启 `allow_vllm_max_window_envelope=True`），防止在 $W_l=512$ 层静默使用 $1536$ 局部注意力窗口；原生运行时（Torch/CUDA）与 `sglang_models/edgerock.py`（逐层独立 `sliding_window_size = spec.window - 1` 及 `MemorySlots`）则完整支持跨层异构 $(W_l, K_l, C_l)$。

4. **块结束准入（`admission_timing="block_end"`，路线图 5.2 节）：**
   - 当启用时，`IndependentGQAMemory` 增加因果块内局部评分混合层 `block_score_conv = nn.Conv1d(rank, rank, kernel_size=min(16, max_chunk), groups=rank, bias=False)`（仅看同一 $C$ 块内后续局部上下文或块聚合统计，在块填满提交时一次性定格块内全部 $C$ 个候选的最终分数，之后分数永久冻结），既允许块内后文澄清前文实体/赋值，又保持跨块 `merge_topk` 可扫描性，并在账本中明确计入待评分特征缓冲字节。

---

### 4.7 P1-2：多维压力评测集与簇级统计（`runtime/evaluation/stress_suite.py` & `statistics.py`）

1. **`runtime/evaluation/stress_suite.py`：**
   - 生成遵循现有 `memory_metrics.py` `Q1..Q4`（或任意 `Q1..Qm`）协议及 Parquet/JSONL 格式的可控压力评测样本，覆盖六类压力轨道：
     - `multi_fact_density`：在固定上下文长度下扫描独立事实数 $F \in \{4, 16, 64, 256\}$ 与证据距离；
     - `state_update_conflict`：同一键/实体经历 $U \in \{1, 3, 8\}$ 次覆盖修订，同时考察最新值准确率与旧值误用率（stale-value error rate）；
     - `salient_distractor_flood`：插入重复高显著性干扰段落，测试准入阈值单调抬升 $\tau_{b,g}$ 是否挤压晚到低频新事实；
     - `task_switch_and_revisit`：多话题切换后重访早期搁置约束；
     - `semantic_paraphrase_nolima`：低字面重叠同义改写检索；
     - `unanswerable_abstention`：上下文不含所问事实（或仅含强相似干扰），要求拒答（`INSUFFICIENT_EVIDENCE`），配合诊断器联合测量空项权重与误读率；
     - `multimodal_slot_competition`：构造图文交错序列（含 4D MRoPE 视觉网格占位与文本约束），统计视觉 token 与文本 token 在 RMA 各组中的入选比例、保留年龄及跨模态召回率。
2. **`runtime/evaluation/statistics.py`：**
   - 实现 `cluster_bootstrap_ci` 与 `paired_cluster_bootstrap_ci`（支持按 `context_id`、`pair_id` 或 `question_id` 聚类重采样）；
   - 实现分桶汇总器 `summarize_stress_buckets`：同时输出逐查询准确率、完整上下文成功率、截断率（`cap_hit_rate`）、格式解析成功率（`parsed_query_fraction`）、旧值误用率、拒答校准率及 95% 簇级置信区间，并集成进 `evaluate.py` 的 `score()` 汇总输出。

---

### 4.8 P2-1：有条件的两跳读取（`modeling_edgerock.py` + `runtime/model/independent_memory.py`）

当该层 `spec.two_hop == True` 时：
1. **模块参数：**
   - `self.two_hop_down = nn.Linear(self.heads * self.dim, two_hop_rank, bias=False)`
   - `self.two_hop_up = nn.Linear(two_hop_rank, self.heads * self.dim, bias=False)`
   - `self.q2_norm = Qwen3_5RMSNorm(self.dim, eps=config.rms_norm_eps)`
   - `self.two_hop_eta = nn.Parameter(torch.full((self.heads,), float(two_hop_init_eta)))`
   - `self.two_hop_gamma = nn.Parameter(torch.full((self.heads,), float(two_hop_init_gamma)))`（默认 `0.0`，零初始化保底）。
2. **两跳计算流（严格遵守报告 5.5 节公式）：**
   - 保留未旋转归一化查询 $\bar{q} = \operatorname{RMS}_{\gamma_Q}(W_Q u_t)$（形状 `[B, T, H, D]`），第一跳旋转查询 $q^{(1)} = R(\mathbf{p}_t)\bar{q}$。
   - **第一跳全库读取：**
     - 序列路径：调用 `indexed_gqa` / `indexed_gqa_torch` 得到完整归一化输出 $r^{(1)}$；
     - 解码路径：Torch 计算完整 softmax 加权输出 $r^{(1)}$；CUDA 调用完整 `committed_gqa(q^{(1)}, state, state_indices, null_bias)`（执行第一次 `_read_parts` + `_read_reduce` 得到全库归一化输出 $r^{(1)}$，**绝不在各 split 内做局部两跳**）。
   - **未旋转查询更新与二次 RoPE：**
     $$\Delta \bar{q} = W_{\text{up}}(W_{\text{down}}(\operatorname{flatten}_h(r^{(1)}))).\text{unflatten}(-1, (H, D))$$
     $$\bar{q}^{(2)} = \operatorname{RMS}_{\gamma_{Q2}}\bigl(\bar{q} + \eta_h \cdot \Delta \bar{q}\bigr), \qquad q^{(2)} = R(\mathbf{p}_t)\bar{q}^{(2)}$$
   - **第二跳全库读取与融合：**
     - 在**同一已提交库 $\mathcal{M}_b$** 上用 $q^{(2)}$ 读取得到 $r^{(2)}$，合成最终读取表示 $r = r^{(1)} + \gamma_h \cdot r^{(2)}$；
     - 随后仅执行**一次**候选写入与块提交（序列路径 `source_k/source_v` 与 `state` 提交只跑一次；解码路径 `commit_decode` 只跑一次），最后乘门控 `gate` 经 `o_proj` 输出。

---

### 4.9 P2-2：完整混合状态前缀快照缓存原型（`runtime/serving/prefix_cache.py`）

新建 `runtime/serving/prefix_cache.py`：

1. **键协议（`PrefixCacheKey`）：**
   - 由完整前缀 token 序列 `tuple(input_ids[:t])`、`model_revision`、层容量签名 `capacity_signature`、循环与 KV 精度签名 `dtype_signature`、位置模式 `position_mode`（`1d_text` 或 `4d_mrope` + 视觉网格哈希）生成确定性 SHA-256 摘要，并附带精确前缀 token 副本以防哈希碰撞。
2. **快照数据结构（`HybridPrefixSnapshot`）：**
   - 逐层保存：
     - GDN 层：`conv_states`、`recurrent_states`（只读克隆张量，支持存放在 GPU 或卸载至 CPU pinned/host 内存）。
     - SWA+RMA 层：SWA 逻辑时间序 `keys`、`values`、`valid`、`cumulative_length`、`all_valid_host`（若源缓存开启了物理环 `_qwen35_swa_physical_ring_*`，快照时先按时间序物化，恢复到物理环目标缓存时自动重新初始化环指针）；RMA `keys`、`values`、`scores`、`positions`、`count`、`total`。
     - **$t \bmod C == 0$ 对齐边界压缩：** 当所有 RMA 层 `count == 0` 时，自动设置 `pending_omitted = True`，不存储 `pending_keys`、`pending_values`、`pending_scores`（4B 模型每份快照节省 8.00 MiB），恢复时将目标槽位的 pending 张量显式置零 / `-inf`。非对齐边界（$t \bmod C \ne 0$）则完整保存 pending 载荷（`pending_omitted = False`）。
   - 顶层保存：`prefix_len = t`、下一位置坐标 `next_position_ids`（支持 1D 与 4D MRoPE）、以及 `last_logits`（形状 `[1, vocab_size]`，使完全命中 $L == t$ 时无需重复消费第 $t-1$ 个 token 即可直接采样第一个生成 token！）。
   - 提供精确字节统计 `nbytes()`（含元数据与 logits 账本）。
3. **缓存管理器（`PrefixSnapshotCache`）：**
   - 支持配置 `max_gpu_bytes`、`max_cpu_bytes`、`snapshot_stride`（默认 `C=256` 对齐边界保存，也支持稀疏步长如 `1024`/`4096` 或任意末尾端点保存）与 LRU 淘汰策略。
   - 核心方法：
     - `lookup_longest_prefix(token_ids, ...)`：按保存边界从长到短查找最长已缓存前缀 $t \le L$；
     - `capture_from_cache(cache, token_ids[:t], last_logits, next_position_ids, ...)`；
     - `restore_to_cache(snapshot, model, device)`：返回独立可写的 `FixedMemoryHybridDynamicCache` 副本；
     - `prefill_with_cache(model, input_ids, attention_mask=None, position_ids=None, ...)`：命中 $t == L$ 时零模型前向直接返回缓存状态与 `last_logits`；命中 $0 < t < L$ 时恢复 $t$ 处快照并仅对后缀 `input_ids[:, t:L]` 执行继续预填充；未命中时完整预填充并按策略写入边界快照；同时记录 `ttft_seconds`、`restore_seconds`、`suffix_prefill_seconds`、`saved_tokens`、`cache_hits/misses`。
   - 在 `Engine` 中提供可选 `prefix_cache` 集成钩子（默认关闭；开启后 `run_torch_stream` 与单请求服务可直接复用前缀快照）。

---

### 4.10 P3：草稿核查与事务性投机解码（`runtime/serving/speculative.py`）

新建 `runtime/serving/speculative.py`：

1. **草稿可用性核查（`audit_speculative_draft_support(model_or_path)`，报告 6.4 节）：**
   - 检查 `config.mtp_num_hidden_layers` 与模型检查点权重键集合（是否存在 `mtp.*` 权重张量、是否包含适配 RMA 的 MTP 层），返回诚实的诊断字典 `{"mtp_config_declared": ..., "mtp_weights_present": ..., "usable_builtin_mtp": False/True, "supported_proposers": [...]}`，杜绝把配置元数据误判为可用权重。
2. **可插拔草稿提议器（`DraftProposer` 协议）：**
   - `ModelDraftProposer(draft_model)`：使用独立小号 `EdgeRockForCausalLM`（或兼容因果 LM）在自身隔离缓存上自回归提议 $K$ 个草稿 token 及分布 $q_1, \dots, q_K$；
   - `NGramPromptLookupProposer(ngram_n=3)`：基于前缀/历史 token 匹配的零参数确定性草稿器（用于无额外权重环境下的功能验证与高重复代码/长文场景，草稿分布为 one-hot）。
3. **事务性状态检查点与精确回滚（`TransactionalSpeculativeDecoder`）：**
   - **事务快照 `SpeculativeCheckpoint`：** 复用混合状态快照机制，完整保存当前已确认位置 $t$ 的 `FixedMemoryHybridDynamicCache`（GDN 循环/卷积 + SWA + RMA committed/pending/count/total）、`position_ids`、`last_logits`、已生成 token 列表、`presence_penalty` 词表布尔掩码与停止统计。同时提供可选的轻量级增量备份模式（仅备份将被覆写的 SWA 槽、GDN 单步状态与跨界时的 RMA 库）与全量克隆参考模式，并核验二者逐张量等价。
   - **隔离因果验证：** 在克隆自检查点 $\mathcal{S}_t$ 的验证缓存 $\mathcal{S}_{\text{verify}}$ 上，将草稿序列 $[\hat{y}_1, \dots, \hat{y}_K]$ 一次性送入目标模型前向（应用与单步解码一致的 `presence_penalty` 演进规则）。若 $[t+1, t+K]$ 跨越 $C=256$ 提交边界，`IndependentGQAMemory._sequence` 自动在跨界处执行真实因果提交，使跨界后的草稿验证位置看到更新后的 $\mathcal{M}_{b+1}$。
   - **接受与纠正采样协议：**
     - **贪心模式（`temperature <= 0` 或 `top_k == 1`）：** 逐位比对 $\hat{y}_i == \arg\max p_i$，在首个不匹配处 $m+1$ 截断并取 $y^*_{m+1} = \arg\max p_{m+1}$（若中途命中 `eos_ids` 则在 EOS 处精确停止）。保证与普通贪心解码**逐 token 完全一致**。
     - **随机模式（`temperature > 0`）：** 采用标准拒绝采样，并使用独立单调递增的投机轮次计数 `(spec_step_counter, sub_pos)` 搭配专用子流号（`stream=101` 接受判定、`stream=102` 残差分布采样、`stream=103` 全接受额外采样），**回滚模型历史状态时绝不回退随机数计数器**，避免重复拒绝死锁：
       - 以概率 $\min\bigl(1, p_i(\hat{y}_i) / q_i(\hat{y}_i)\bigr)$ 接受 $\hat{y}_i$；
       - 若在第 $m+1$ 位拒绝，从归一化正残差分布 $\propto \max(0, p_{m+1} - q_{m+1})$ 采样纠正 token $y'_{m+1}$；
       - 若 $K$ 个草稿全部接受，从 $p_{K+1}$ 采样额外 token $y'_{K+1}$。
   - **状态提交与重放：**
     - **全接受快路径（$m == K$ 且未提前触发 EOS）：** 直接采纳已完成因果更新的 $\mathcal{S}_{\text{verify}}$ 作为 $t+K$ 状态，仅对额外 token $y'_{K+1}$（若未触发停止）推进一步以获得下一轮 `last_logits`；
     - **部分接受 / 全拒绝路径（$m < K$）：** 恢复检查点 $\mathcal{S}_t$，仅将本轮真正发射且需进入历史的接收序列（长度 $m+1$，或在 EOS 处截断）一次性重放进主缓存，确保 GDN、SWA 环、RMA `keys/values/scores/positions/pending/count/total` 与逐 token 普通解码**逐元素一致**。
   - **端到端净收益核算（`SpeculativeBenchmarkReport`）：**
     - 精确记录 $T_{\text{draft}}, T_{\text{verify}}, T_{\text{snapshot\_restore}}, T_{\text{replay}}$、平均每轮发射长度 $\mathbb{E}[L_{\text{emit}}]$、普通逐 token 耗时 $T_{\text{ordinary/token}}$ 与投机工作区字节数，显式判定报告 6.4 节不等式：
       $$T_{\text{draft}} + T_{\text{verify}} + T_{\text{snapshot/restore}} + T_{\text{replay}} < \mathbb{E}[L_{\text{emit}}] \cdot T_{\text{ordinary/token}}.$$

---

## 5. 工程默认决策清单（Builder Calls）

以下细节在项目与论文规范框架内由工程设计确定，供审阅确认：

1. **保持 `IndependentMemoryState` dataclass 字段列表不变：** `vllm_edgerock.py` 与 `sglang_models/edgerock.py` 遍历 `dataclasses.fields(state)` 映射缓存布局；因此所有可选实验元数据（如 P1 反馈 EMA、诊断追踪信息）均以非 dataclass 字段或外部侧挂字典存储，不破坏现有服务适配器二进制布局。
2. **默认 `config.json` 不开启任何探索性开关：** 所有新增参数（`null_logit_bias`、`two_hop_*`、`block_score_conv`、参数匹配旁路）仅在对应配置开关显式开启时才在 `nn.Module` 中注册，保证现有 `EdgeRock-4B` safetensors 检查点在 `strict=True` 下零缺失键、零多余键加载。
3. **冻结 `runtime/optimizations/*` 哈希与源码锚点：** `runtime/optimizations/SOURCE.json` 锁定了 8 个 Hopper `fast` 补丁文件的 SHA-256，且 `b1_bf16_crosslayer.py`、`b1_bf16_swa_prepare.py` 通过 `inspect.getsource` 精确匹配 `modeling_edgerock.py` 中的关键语句。本实现严禁修改 `runtime/optimizations/*.py`，在 `modeling_edgerock.py` 中完整保留全部源码匹配锚点（加单元测试守护）；当激活非默认 P0–P2 实验开关或缩比层数（$\ne 32$ 层）时，`Engine` 自动跳过硬编码 32 层单跳签名的 `b1_bf16_selected` 补丁，对容量感知空项与两跳读取启用扩展后的 `runtime/model/independent_memory.py` Triton 内核，对非静态提交策略（配额、反馈重评分、块结束准入）或挂载在线诊断钩子时自动切至非 CUDA-Graph 的参考执行路径（支持 CUDA BF16 与 CPU FP32）。
4. **P2 前缀缓存与 P3 投机解码的运行时集成边界：** `PrefixSnapshotCache` 与 `TransactionalSpeculativeDecoder` 在 `runtime/serving/` 中作为完整独立组件实现（支持 CPU FP32 与 CUDA BF16 下的 `FixedMemoryHybridDynamicCache` 及物理环物化），并在 `Engine`（`generate` / `serve`）中提供显式启用入口（开启时走快照复用或事务投机执行流，不影响默认 `cuda_graph_generate_top20_dynamic_refill` 高吞吐路径）；`vllm_edgerock.py` 与 `sglang_models/edgerock.py` 保留报告 6.2 节所述的构造期守卫，同时在槽位层补充 RMA 快照导出/导入辅助方法。
5. **CUDA Triton 与 Torch 参考双实现及容差契约：** 对容量感知空项与两跳读取同时实现 Torch 与 Triton 路径；训练前向开启梯度（`torch.is_grad_enabled()`）时记忆读取自动走可微 `indexed_gqa_torch`，推理态走 Triton；无 GPU 环境下测试套件运行完整 Torch 路径与数学不变量验证，有 CUDA GPU 时自动激活 Triton 与 Torch 数值一致性对比测试（BF16 容差 `atol=2e-2, rtol=2e-2`，FP32 容差 `atol=1e-5, rtol=1e-5`）。
6. **CLI 统一入口：** 在 `run.py` 中新增非破坏性子命令（保留原有 `demo`、`generate`、`serve`、`benchmark`、`evaluate`、`score`、`status`、`_worker`、`_verify` 全部行为不变）：
   - `train-demo`：运行 P0 评分器梯度与事后效用排序最小训练闭环并输出 JSON 验证报告；
   - `audit`：输出模型参数分项账本、四个内存口径账本及 MTP 草稿可用性核查报告；
   - `stress-gen`：生成 P1 多维压力评测数据供 `evaluate` / 诊断脚本消费。

---

## 6. 验证与测试矩阵（Verification Plan）

遵循 TDD 红-绿-重构纪律，在 `tests/` 下建立完整自动化测试套件（通过 `.venv/bin/python` 配合 `PYTHONPATH=.:runtime pytest -q` 运行）：

| 测试文件 | 覆盖优先级与核心验收断言 |
|---|---|
| `tests/test_p0_training_and_ablations.py` | （1）纯 LM 损失下评分器梯度严格为 0，启用 `pairwise_admission_ranking_loss` 后梯度非零且参数更新、留出排序准确率上升；（2）四阶段冻结掩码正确；（3）4B 配置下 RMA 参数分项精确等于 `372,310,272`，四个内存口径精确匹配 `72.00 / 71.97 / 97.76 MiB`；（4）无 RMA、全注意力、精确参数匹配旁路 FFN、2×2 写入×准入策略均可前向/解码运行。 |
| `tests/test_p0_diagnostics_and_docs.py` | （1）时序边界记录验证满库后准入阈值单调不降 $\tau_{b+1,g} \ge \tau_{b,g}$；（2）满库全零 logit 下默认空项权重精确等于 $1/(K+1)$；（3）因果干预（强制保留 oracle、屏蔽位置、置零分支）按预期改变证据保留与读取输出，且 oracle 标记为 `is_oracle_diagnostic=True`；（4）`USAGE.md` 与 `docs/runtime.md` 精度口径一致，`benchmark` 支持独立提示与自然停止模式。 |
| `tests/test_p1_memory_mechanisms.py` | （1）容量感知空项在 $n=0$ 返回全零，在全零 logit 下空项权重恒等于 $\sigma(b_h)$ 且不随 $n \in [1, K]$ 衰减（序列与解码一致）；（2）静态配额 `K_long + K_recent` 去重、保底与双向补槽正确，`age_decay_lambda` 保持前缀扫描与逐块提交一致，反馈重评分逐块因果运行；（3）逐层异构 `(W_l, K_l, C_l)` 在模型、缓存及 `vllm_edgerock.memory_shapes` 中正确生效且总 KV 字节精确守恒；（4）块结束准入保持跨块因果性。 |
| `tests/test_p1_stress_and_stats.py` | （1）压力评测集生成器覆盖多事实、覆盖更新、强干扰、语义改写、无答案拒读与多模态槽位竞争；（2）上下文簇级 Bootstrap 与配对 Bootstrap 置信区间统计正确分离截断率、解析失败率与记忆错误率。 |
| `tests/test_p2_two_hop_and_prefix_cache.py` | （1）两跳读取在 `gamma=0` 时与单跳逐位一致，`gamma!=0` 时在未旋转空间更新查询且仅推进一次候选提交，序列与逐 token 解码输出一致；（2）混合状态前缀快照明确验证 `C-1 / C / C+1 / 2C-1 / 2C / 2C+1` 边界，对齐边界自动省略 pending 载荷，恢复后续写 logits 及状态（GDN + SWA + RMA）与从头完整预填充在浮点容差内完全一致，支持共享前缀不同续写与 4D MRoPE 坐标。 |
| `tests/test_p3_speculative.py` | （1）MTP 可用性核查对无 `mtp.*` 权重的模型如实返回 `usable_builtin_mtp=False`；（2）跨 $C$ 提交边界（全接受、首 token 拒绝、中间跨界拒绝、EOS 提前终止）下，贪心投机解码与普通贪心解码逐 token + 逐状态张量完全一致；（3）随机投机解码在多轮拒绝下不复读同一随机数，且经验分布收敛于目标分布（TV 距离统计检验通过）；（4）净加速不等式核算字段完整。 |
