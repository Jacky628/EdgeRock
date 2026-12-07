# EdgeRock-4B 主体大修复核记录

工作分支为 paper/major-revision，基线为 Jacky628/EdgeRock 的 ed86d95357073763caa6f69cecf12a3bde4797d0。原始评审定位保留在 revision-tracker.csv 的链接列，修改后的定位见同表的证据路径及最终页码。所有复核由同一执行者完成，未代替作者确认或独立外审。没有发起投稿，也没有运行新的 GPU 实验。

## 关键问题复核

|编号|复核动作与结果|边界|
|---|---|---|
|1、2|对读[上游表](https://github.com/rockmatrix-ai/EdgeRock/blob/ef10366bc38df4434c99b91ca2ce28e0ae23bdba/README.md#L419-L457)、第 4 节与表 11。旧行错把 94.1% → 0.4% 归给 Qwen，并列出缺少来源的 96.9% → 96.4%。已删除该对照。EdgeRock 同一检查点的 RMA 开启与关闭对应 964/1024 和 4/1024 问，四问全对为 205/256 和 0/256 个上下文。|绑定成功 34/64，绑定失败占全部失败的 30/51。230/256 与 247/256 统计整套诊断中双答正确的配对。|
|4、5、6|从归档 p4-speculative/metrics.json 重算。67 步，投机与普通生成分别输出 99、189 个 token。按步比较等价于把 87.81 和 37.40 ms/token 分别乘 99/67，得到 129.75 和 55.27 ms/步。32/94 是已评估的接受率，32/201 是全部提议的接受率。|不同长度的净加速字段为 null。CPU 贪心解码在 4 种前缀长度与 6 种终止或接受情形下对照普通路径，最大 logits 绝对误差 1.79e−7。未据此推断 GPU 或随机采样逐位相同。|
|9|对照五次前向与分类代码。tests/cpu.txt 记录正确、准入、写入、门控、路由、利用和证据不足七类返回值及触发信号。多候选与投影不敏感均覆盖。|未取得原 64 个上下文的逐项标注，未估计真实机制占比。|
|10|旧流程留在 E1/legacy-seed42.json。新流程重置一次再复制模型，逐对共享训练批、留出集、初始化与随机状态。两臂同样执行 25 次更新。第二次独立运行的 5 个种子文件及汇总文件均逐字节相同。|只测四层模型的合成锚识别，无法证明完整 4B 的能力提升。|

## 双臂 CPU 实验

每个种子的留出集含 16 条序列，每次评估 240 个有序对与 160 个按组计数的锚。下表为第 25 步的百分比。标准差按五个种子的配对差计算。各步计数、损失、梯度和输入哈希见 E1/pair-*.json。第 0 步只评估。LM 臂的两层评分器梯度为 None，联合臂两层首次反传均有非零梯度。

|种子|LM 排序|联合排序|LM 保留|联合保留|
|---|---:|---:|---:|---:|
|42|42.50|100|24.375|80|
|43|62.92|100|18.750|80|
|44|39.58|100|16.875|80|
|45|67.92|100|25.000|80|
|46|51.25|100|16.875|80|
|均值|52.83|100|20.375|80|

排序提升 47.17 ± 12.39 个百分点，保留提升 59.625 ± 4.017 个百分点。每组容量 4，对应 5 个指定锚的上限为 80%。图 1a 阴影显示各臂跨种子样本标准差。

## 训练与统计边界

- 取源位置 0、窗口 1024、块长 256、期限 4 块。实际调用效用函数时，查询位置 1023、1024、2047、2048 的有效性依次为否、是、是、否。缩小配置的 7、8、23、24 同样通过。若先对两个等分候选和 null 做 softmax，再屏蔽一个候选，剩余候选仍为 1/3，事先删除被屏蔽者则为 1/2。二者对应不同的归一化集合。
- 只给位置 q 的标签时，效用选择 q，语言模型在 q−1 预测该标签。首个响应 token 的前一位置可有 LM 监督而没有效用监督，最后一个响应位置可相反。末位置没有下一标签。padding 由有效位置索引排除，见 tests/test_audit_batch2_training_and_diagnostics.py。保留历史掩码约定，未重训或宣称偏移无影响。
- 评估入口 runtime/evaluate.py 的文本、记忆、压力测试分别按 source_sample_id、pair_id、context_id 聚类，视觉依任务而定。配对比较要求覆盖一致，全单簇分层无法估计区间。29 项只做描述性统计。
- 旧套件初跑 110 通过、4 失败。三项缺 Triton，另有单工作进程评分器创建管理套接字受限。补齐依赖后，单工作进程直接调用同一评分引擎并关闭资源，多工作进程路径保留。详见 tests/。唯一告警来自 anyio 对 pytest 内部旧名称的使用。

## 复算入口

在仓库根目录使用 Python 3.12。主要版本见 tests/versions.txt，Transformers 使用仓库 wheels/ 中的开发版。Triton 只用于导入相关模块。完整测试所需依赖还包括仓库的评测依赖。使用已经配置好依赖的独立环境执行下列命令。

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python revision/edgerock_recheck.py .
python -m pytest -q -s tests/test_paper_revision.py
python -m pytest -q
dest=$(mktemp -d)
python revision/run_paired_scorer.py "$dest"
for f in "$dest"/*.json; do cmp "$f" "revision/E1/$(basename "$f")" || exit 1; done
SOURCE_DATE_EPOCH=1796601600 python docs/paper/make_figures.py
cd docs/paper
sha256sum -c ../../revision/source.sha256
for pass in 1 2 3; do pdflatex -recorder -interaction=nonstopmode -halt-on-error Paper.tex || exit 1; done
pdffonts Paper.pdf
```

如需重建 benchmarks.csv 与 release-hashes.txt，给复算命令追加 --export。图 2 使用这 29 行数据。图 3 与图 4 的输入可在 make_figures.py 逐项查到，均来自 docs/paper/receipts/hw-acceptance-20261201/。表 9 的完成数表示管线执行，不能当作准确率。vLLM 的无 RMA 复现说明该现象不依赖 RMA，尚不能定位具体算子。H100 复测、配对等长延迟、完整 4B 重训均不在本轮结果内。

## 编译复核

按记录文件打包 18 个源文件，使用独立空目录重建。tests/pages.txt 记录逐页文本与 72 dpi RGB 栅格比对，tests/fonts.txt 记录字体。先前检查发现旧辅助文件影响跳转，最终构建已隔离该目录。提交前仍需作者确认署名、实验范围和最终措辞。
