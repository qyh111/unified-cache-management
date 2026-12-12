# vLLM on Ascend · 从一轮推理到性能分析

**[下载单文件课程](https://raw.githubusercontent.com/qyh111/unified-cache-management/docs/vllm-step-lab/examples/vllm-step-lab/index.html)**。如果浏览器显示源码，保存为 `index.html` 后在浏览器打开。课程内嵌实验数据，离线学习无需模型、NPU 或 Python。每节有一道自测，答题进度保存在浏览器本地。配套源码链接需要联网。

也可以用命令下载到当前目录。

```sh
curl -fL https://raw.githubusercontent.com/qyh111/unified-cache-management/docs/vllm-step-lab/examples/vllm-step-lab/index.html -o vllm-step-lab.html
```

## 推理实验台

打开单文件后默认进入实验台。点击右上角「基础课程」或「进阶 08–18」进入对应内容，原有章节链接和自测进度继续有效。

**参数推演**　先选场景，再点同一轮的 Scheduler、MRV2、Sampler 和回写。点 MRV2 里的输入行，查看对应的物理块和槽位。每轮下方可以先猜下一轮的位置，再单步验证。

| 场景 | 动手试一次 | 看哪里 |
| --- | --- | --- |
| 前缀命中与分块预填 | 将 A 的外部命中从 8 改为 0 | 预算同为 8，B 第一轮从分到 7 行变成等待 |
| 异步调度与在途请求 | 对照异步开关 | 看排入第 2 轮时 A 的在途输入和占位数 |
| 三草稿验证与回退 | 第 2 轮将接受数从 1 改为 3 | 看第 3 块的失效槽位和下轮起点如何从 10 变成 12 |
| 显存不足与抢占 | 第 5 轮将块数从 4 改为 6 | 看 B 能否保留已有 KV，谁需要重算 |
| 图模式与补齐 | 在第 3 轮关闭 Graph | 比较真实行数、补齐行数与有效 KV 地址 |

推演采用单组 KV、每块 4 个位置、每条请求最多输出 6 个 token。简化了请求准入、抢占、异步流水和图档位。外部前缀按整块立即恢复，保留最后一个提示 token 参与计算。没有执行模型、真实 UCM IO 或 ACLGraph。模拟只用来练习推导，不用于判断生产环境性能或 Store 安全写入边界。

**A2 回放**　切换同步、异步、ACLGraph 三组实测记录，或从本地导入本课 `capture.py` 生成的 JSON。导入数据只在浏览器内存中读取。当前支持单个 KV 组视角、每请求一个物理块、最多 6 条请求、256 步、每步 1024 行、文件上限 5 MB。原始输出可能包含提示词与机器路径，请勿直接公开。`batch.json`、MTP 和性能记录沿用原课程的专用视图。


## 进阶课程 08–18

熟悉 Connector 的读者可以先按 **08 → 09 → 10 → 18** 学习。每章切换分支，先预测右侧计数，再看解释。页面内的「引擎」和「专项」可直接跳转。GitHub 如显示 HTML 源码，请先下载单文件，在本地浏览器打开。

| 章节 | 操作与验收 | 证据范围 |
| --- | --- | --- |
| [08 抢占与回收](index.html#8-1) · [延迟释放](index.html#8-2) | 同样缺块时分别制造可抢占、Dump 即将释放、队尾仍在写。找出哪一行停止分配 | Scheduler 的 FCFS 关键分支推演，普通调度路径 |
| [09 异步回写](index.html#9-1) · [迟到结果](index.html#9-2) | 观察排 2 与收 1 的顺序，再比较正常回退、两类抢占与取消 | 同步与异步事件实测，故障为源码推演 |
| [10 MRV2 状态](index.html#10-1) · [状态槽复用](index.html#10-2) | 区分批内序号、状态槽、块号和物理槽，找出 A 的完成通知 | 真机映射与通知，C 复用为推演 |
| [11 分块注意力](index.html#11-1) | 禁用历史重缩放，看误差在哪一块出现 | 首层真实 QKV 复算的权重，示例 V |
| [12 采样约束](index.html#12-1) | 改变扣分、top-k、top-p，追踪同一分位点 | 真机 Top 3 构造的三词示例 |
| [13 草稿验证](index.html#13-1) | 用错误公式分别回放第 5 轮和第 2 轮，找出漏检原因 | Qwen3.5 单草稿贪心 MTP |
| [14 图分派](index.html#14-1) | 比较 4×1 与 2×2，构造没有图可用的批次 | 档位推演与 ACLGraph 实测分列 |
| [15 量化存储](index.html#15-1) | 算上分组 scale，再看首层输出误差 | 假设格式的容量计算，误差沿用固定样本 |
| [16 TP 与 CP](index.html#16-1) | 改变行数和交错粒度，核对归约量与本地位置 | TP2 形状实测，通信与 CP 为推演 |
| [17 性能上界](index.html#17-1) | 将一类 kernel 提速两倍，再比较不同矩阵行数的算术强度 | 事件时长汇总和假设 Roofline，不估算真实加速比 |
| [18 UCM 联调](index.html#18-1) · [State 计划](index.html#18-2) | 让 R0 提前失败，再检查 R1 终态与引擎释放顺序。对照同步、异步目标和五种 State 保存边界 | TP2 回执为推演，State 调用 CPU 计划函数 |

### 源码与验证范围

vLLM 固定在 `62d4bc3c`，vLLM-Ascend 固定在 `db336867`，UCM v2 以 `feature_ucm_v2` 的 `31c46003` 为准。代码面板把关键分支简写为可点击的步骤，实际函数与行号见链接。第 08 章假设未启用 Ascend 的平衡调度专用路径。各自测在本地浏览器中保存，原有 7 题的索引保持不变。

第 18 章第二页使用 Python 3.12 和 NumPy 2.3.5，隔离调用该快照的 `dispatch_planner.py`，保留原计划类型及策略枚举。组描述、块表和键为合成输入。块号按 `10 × group_id + 表项下标 + 1` 构造。对比两种 Load 的主目标与附加 checkpoint 目标，以及 5 组 Dump 计划数。未运行真实哈希、Store、设备复制或联合服务。其余 A2 实测均复用原有采集。


## 基础课程 01–07

| 章节 | 先预测，再点开确认 | 记录 |
|---|---|---|
| **01 推理回放** | 混合批次中，哪两行会进入 LM Head？ | [同步](sync.json) |
| **02 分块预填** · **异步** | 预算 128，长请求到第几步才有输出？ | [三请求](batch.json) · [异步](async.json) |
| **03 Attention** · **图模式** | 两个 Q 头共用一份 KV，权重会相同吗？ | [逐头权重](attention.json) · [ACLGraph](graph.json) |
| **04 MTP** · **三草稿推演** | 第 5 轮拒绝后，进度回到 23、24 还是 25？ | [首都](mtp.json) · [对照](reference.json) · [故事](mtp_story.json) · [对照](reference_story.json) |
| **05 量化** · **手算** | 量化投影后，KV 占用会跟着变吗？ | [误差与尺度](quant.json) |
| **06 并行** | TP2 每卡的 QKV 权重有多少行？ | [两卡元数据](tp2.json) |
| **07 引擎耗时** · **算子** · **UCM** | 哪些时间能相加？前缀命中后还有哪些计算？ | [Host](profile.json) · [设备事件汇总](kernels.json) |

## 前 15 分钟，先盯住 Paris

1. **第 1 步**　A 输入 5 个 token，最后一行预测出带前导空格的 Paris，ID 12095。此时模型吃过 5 个 token，用户已经能看到第 6 个。把“采到 token”和“这个 token 的 KV 已写入”分开。
2. **第 2 步**　A 要把上次的 12095 喂回去，B 新到，要处理 14 个输入。Scheduler 给出的工作量是 A 1 行、B 14 行。Executor 把计划传给 Worker，Ascend 的 NPUModelRunner 通过上游 MRV2 主流程准备本轮的扁平输入。
3. **点行 0、行 7、行 14**　每个请求内独立计数。行 0 是 A 的位置 5，槽位 133。行 7 是 B 的位置 6，只能读到 B 的位置 0 到 6。行 14 是 B 的最后一行，位置 13，槽位 269。块大小为 128。这次两条请求各自只涉及一块，每步记录块表首列。
4. **展开“一次前向”**　两段的范围是 [0,1) 和 [1,15)。15 行都要经过 28 层 Transformer。这里两条请求都到达可采样边界，只取两段的末行 0 和 14，LM Head 将 2 × 1024 映射为 2 × 151936。
5. **看候选分数**　A 的句号和逗号分别为 19.25、19.125。temperature=0 时选择句号。B 选了一个空格，下一步把空格作为输入才得到 6。输出文本看上去很短也可能包含多次采样。下方条长取 exp(logit − 最大 logit)，只展示相对分数，不代表贪心采样有随机性。
6. **跳到第 5 步**　A 结束后，B 变为当前唯一一行，常驻槽仍是 2。比较请求槽、批次行和物理 KV 槽位。

## 后 15 分钟，每次只改一个条件

- **同步与异步**　看请求 A 在第 2 次 schedule 后的三个计数。异步时是 6、6、2。收回第 1 步结果后是 6、1、1。两次调度可先后发出，后一轮的实际输入仍依赖前一轮输出。计数记录的是调度器视角，不能据此推断算子正在运行多少微秒。
- **ACLGraph**　对照同步 Eager，前两步 NONE，后三步 FULL。模式来自运行时 batch_desc。两组输出相同只覆盖这两个短提示。当前配置没有观察到补齐行或 PIECEWISE 执行。
- **投机**　先猜接受 1 个草稿时能返回几个 token，再看被拒的 2 个位置如何回退。保持贪心且没有停止条件时，能返回 1 个接受的草稿和 1 个纠正 token。
- **量化**　比较普通输入和整体缩小，再加入大值。思考为什么对称动态量化在数值尺度改变后，误差取决于最大值和同一行其他值的比例。
- **并行**　先选 TP2，预估每个 rank 的 Q/K/V 宽度为 1024/512/512，再看 PP 和 DP 如何改变 KV 的归属。CP 与 EP 为概念演示。


## 实验边界

环境为 Ascend 910B3、vLLM 0.34.0、vLLM-Ascend 0.34.0rc1。源码导航使用 [vLLM](https://github.com/vllm-project/vllm/tree/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca) 和 [vLLM-Ascend](https://github.com/vllm-project/vllm-ascend/tree/db3368679d978d8ee27b0e153c8a4787fc751bbc) 的固定快照。镜像构建版本与链接中的提交可能有差异。

- Qwen3-0.6B 的主线使用 BF16。三请求实验先跑 7 步，后续首层实验使用单独请求。Attention 权重由首层真实 QKV 在 CPU 复算。W8A8 使用 NPU 算子重算首层投影，W4A8 与 K 的 INT8 对照采用 CPU 还原。
- Qwen3.5-0.8B 的 MTP 实验使用 BF16 和 FP32 SSM 状态，贪心解码，每轮一个草稿。故事样例记录 Worker 的真实验证输入和拒绝数。请求收尾时可能因长度上限而截断，单独标注。
- 两卡实验读取 TP2 两个 rank 的首层元数据。其他切分策略为教学推演。UCM 案例为独立的历史观测，本次采集没有验证 Store IO。
- 设备读取会引入同步。性能实验分开采集引擎耗时、主机调用区间和 NPU 事件。仅发布汇总和教学数据，未包含原始设备 trace。短请求的结果不能外推为线上服务吞吐。

## 检查数据或重新采集

在本目录执行 `python3 embed.py`，使用 Python 标准库校验固定样例并刷新 HTML。默认读取随附的 `kernels.json`。若存在新采集的 `device_trace.json.gz`，会从 Ascend Hardware 进程的 KERNEL 事件重新生成汇总。

重新采集为可选步骤，会写入同名记录。请使用独立副本和预先准备好模型的 Ascend 环境。以下路径为示例，每条命令在独立进程中运行。

```sh
export QWEN3_MODEL=/models/Qwen3-0.6B
export QWEN35_MODEL=/models/Qwen3.5-0.8B
# 单卡
python3 capture.py sync
python3 capture.py async
python3 capture.py graph
python3 advanced.py batch
python3 advanced.py profile
python3 advanced.py mtp
python3 advanced.py reference
python3 advanced.py mtp --story
python3 advanced.py reference --story

# 双卡
PYTHONPATH="$PWD:$PYTHONPATH" VLLM_WORKER_MULTIPROC_METHOD=spawn python3 tensor_parallel.py
python3 embed.py
```

采集依赖对应版本的内部接口。重新采集时先核对模型版本、tokenizer、执行设备和采样参数。新的原始 trace、日志和机器路径应留在采集环境中。
