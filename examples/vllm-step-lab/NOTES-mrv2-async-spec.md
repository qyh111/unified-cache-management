# MRV2 + 异步调度 + 投机解码：串读笔记

> 口径：vLLM `62d4bc3c`（v0.34.0，本地 `vllm/` 就是这个提交，行号可直接对照）。
> vLLM-Ascend `db336867`（0.34.0rc1）；本地 `vllm-ascend/` 在 `releases/v0.34.0`，比它新 116 个提交，
> Ascend 侧按函数名定位（例：`handle_preemptions` 已从 L806 移到 L834）。
> 本文行号除特别说明外均指 vLLM，均已对照源码核对；标"推演"的尚未在真机验证。

## 0. 一句话

调度器只管"有几个位置"，worker 的设备态管"是哪个 token"。异步调度让这两者解耦（先排后收），
投机解码让每轮多验证 K 行（多算几行，换更少的串行轮次）。

## 1. 主循环骨架

```
EngineCore.step（同步）core.py:713   /  step_with_batch_queue（异步）core.py:758
 ├─ Scheduler.schedule                scheduler.py:930 起
 ├─ execute_model                     gpu/model_runner.py:1826
 │    状态更新顺序 finish→free→add→update→apply_staged_writes   1840-1849
 │    无 token 时走 no_forward 返回                              1855-1860
 │    gather_batch_req_state 1376 → prepare_inputs 1458 → prepare_attn 1665 → 前向 2119
 ├─ sample_tokens                     gpu/model_runner.py:2216
 │    sample 1703 →（有草稿）rejection_sampler 1749-1761
 │    AsyncOutput 2311 → postprocess_sampled 2350 → speculator.propose 2368 → 存草稿 2390
 ├─ update_from_output                scheduler.py:2355-2410
 └─（仅同步）post_step → update_draft_token_ids   core.py:749 / scheduler.py:2995
```

## 2. 三个必须分开的量

### 2.1 五个索引

批内行号 / 请求内位置 / 常驻状态槽（`idx_mapping`）/ 物理块号 / KV 槽位。
批内行号每轮重排，状态槽在请求存活期间不变，物理块由块表决定——换行号不搬 KV。

### 2.2 调度器侧计数（`Request` 上）

| 字段 | 含义 | 加 | 减 |
|---|---|---|---|
| `num_computed_tokens` | 已排入（含在途）的 token 数 | schedule 结束 scheduler.py:1912 | 拒绝回退 2408 |
| `num_in_flight_tokens` | 已排入、尚未收回 | 1913 | 收回时 2364 |
| `num_output_placeholders` | 还没收回的输出位置数 | `AsyncScheduler._update_after_schedule` 36-38 | 收回时 2901-2904；拒绝时 2410 |
| `num_stale_output_tokens` | 抢占后旧轮次的在途份额 | `_preempt_request`（1853 起） | 2366-2368 |
| `spec_token_ids` | 下一轮要验证的草稿（异步下是 `-1` 占位） | async_scheduler.py:41 | `schedule` 里用完即清 1041 |

辅助：`num_tokens = len(all_token_ids)`（调度器**已收到**的 token，request.py:333）；
`num_tokens_with_spec` 再加上占位草稿的长度（request.py:337）。

### 2.3 worker 侧设备态（`req_states`，按状态槽索引）

- `last_sampled_tokens` `(max_num_reqs, 1)`：最近一次采出的 token，下一轮 decode 的**第一行**输入。states.py:68
- `draft_tokens` `(max_num_reqs, K)`：上一轮末尾提出的草稿，下一轮**第 2..K+1 行**输入。states.py:76；
  写入 model_runner.py:2390；新请求安装时清零（states.py:117）；提不满 K 个用 `-1` 补（model_runner.py:2388）
- `all_token_ids` / `num_computed_tokens` / `total_len`：worker 自己的一份，异步下比调度器**更超前**
  （调度器还没收到的输出，worker 已经写进去了）

## 3. 每轮输出几个 token

| 轮 | 输入行 | 进 LM Head 的行 | 输出 |
|---|---|---|---|
| 预填（完整） | prompt 全部 | 最后一行 | 1 |
| 分块预填（未算完） | prompt 的一部分 | 无 | 0 |
| 普通 decode | 1 | 1 | 1 |
| 验证轮 | 1 + K | K + 1 | 接受数 + 1（1..K+1） |

- **为什么预填只出 1 个**：每一行都在猜"它后面的下一个 token"。前 n-1 行的下一个 token 就在 prompt 里，
  已知；只有最后一行后面是未知的。但所有行都要跑完 28 层，因为最后一行要靠注意力读前面行的 K/V，
  而这些 K/V 正是前面行前向时存下来的——这就是 KV cache 的由来。
- **为什么验证轮是"接受数 + 1"**：K+1 行里，前 K 行的预测各自和一个草稿比对，一致就输出草稿本身，
  不一致就输出目标模型的预测并作废后面的行（它们的输入建立在错误前缀上）；最后一行没有草稿可比，
  一定输出（bonus）。`num_sampled_tokens_per_step = 1` 就是这个 bonus（scheduler.py:152，pooling/diffusion 为 0）。
- **分块预填未算完输出 0**：input_batch.py:517-542（`is_chunked_prefilling` 时 `num_sampled` / `num_rejected` 置 0）；
  调度侧对应 `is_prefill_chunk`（scheduler.py:1917），`AsyncScheduler` 直接 `continue`（async_scheduler.py:25）。
- 草稿是**输入**不是输出：预填轮结束后 MTP/EAGLE 头会提出 K 个草稿，存进 `req_states.draft_tokens`，
  留给下一轮验证；它们不返回给用户，也不进调度器的 token 列表。

## 4. 异步调度

- `step`（713）vs `step_with_batch_queue`（758）。队列长度 = `max_concurrent_batches` = `pp_size + 1`
  （config/vllm.py:559-566），队列在 core.py:222-228 建。
- 每次调用：能排就排，排完立刻**非阻塞**下发（`execute_model` + `sample_tokens`）并入队；
  队满或没得排，才弹出最老的一个、阻塞等它、`update_from_output`。
- `AsyncScheduler` 只覆写一个方法（28 行）：给每条非分块预填的请求加占位、把 `spec_token_ids` 写成 `-1`。
  **占位 = 1（bonus）+ 这一轮实际排进去的草稿数**，是这一轮输出数的上界。
- 收回时结算：`num_output_placeholders -= 实际交出的个数`（2901-2904）。
- 抢占与 stale：`_preempt_request` 把在途输入记成 stale 份额；旧结果回来时只扣在途、**不再回退进度**
  （2402-2410）；`drop_stale_output` 时整条丢弃（2384）。
- `no_forward`：这一步没有 token，也要走完状态清理和 connector 的 `no_forward`（1855-1860）。

## 5. 投机解码

- 调度侧：`spec_token_ids` → `scheduled_spec_decode_tokens`（1026-1041）→ 收回时按拒绝数回退（2392-2410）；
  同步模式下草稿经 `update_draft_token_ids` 回填（2995）；`_drafts_unused` 判断"草稿肯定用不上"
  （519-561），全批都如此时 `skip_drafts=True`，worker 本轮不提草稿（model_runner.py:2200-2202）。
- worker 侧：**只用长度**（`gather_batch_req_state` 1415-1420），真值从设备张量读
  （`combine_sampled_and_draft_tokens`，model_runner.py:1580 → input_batch.py:475）。
- 验证：`sample` → `rejection_sampler`（1749-1761）；设备侧 `num_rejected = num_logits - num_sampled`
  （input_batch.py:517-542）。
- 结构化输出例外：语法 bitmask 需要真实草稿 token，引擎会**推迟这一批的采样**（core.py:797-809），
  等上一轮结果回来再 `take_draft_token_ids` → `update_draft_token_ids_in_output`（scheduler.py:3016）
  补进已发出的 `SchedulerOutput`，然后才算 bitmask、才采样（core.py:852-869）。
  平时草稿只记宽度，不回传（`DraftTokensHandler`，spec_decode/utils.py:58-138）。
- 投机器继承链（只读这一条）：`DraftModelSpeculator`（speculator.py:151，`propose` 94 / `prepare_propose` 672）
  → `AutoRegressiveSpeculator`（autoregressive/speculator.py:24，`_run_multi_step_decode` 167）
  → `TargetDependentARSpeculator` → `MTPSpeculator`（mtp/speculator.py:12）。

## 6. 时间线例子（K=1，异步；按源码推演，未在真机核对）

| 时刻 | 调度器 | worker |
|---|---|---|
| 第 1 轮 `schedule()` 结束 | 已知 5 个 prompt；`num_computed_tokens=5`；`num_in_flight_tokens=5`；`num_output_placeholders=1`；`spec_token_ids=[-1]` | 还没跑 |
| 第 1 轮 worker 跑完 | 什么都不知道 | `last_sampled_tokens=Paris`；`draft_tokens=[X]`（真值） |
| 第 2 轮 `schedule()` | 排 2 行（`num_new_tokens = (5+1) + 1 - 5`，scheduler.py:855-859）；`scheduled_spec_decode_tokens[A] = [-1]`；清空 `spec_token_ids`；末尾又写 `[-1]` | — |
| 第 2 轮 worker | — | 不看 `-1`；输入 = `[Paris, X]`；验证；输出 1 或 2 个；再提新草稿 |

第 2 轮 `schedule()` 里（scheduler.py:1027-1032）：

```
num_scheduled_spec_tokens = num_new_tokens + num_computed_tokens - num_tokens - num_output_placeholders
                         = 2            + 5                    - 5           - 1                       = 1
```

第 1 轮结果收回后：`all_token_ids` 6 个、在途 5→2、占位 3→2（收回前第 2 轮末尾占位是 1 + (1+1) = 3）。
对照课程里 K=0 的异步实测："第 2 次调度后 6、6、2"，就是每轮 1 个占位、两轮叠加。

## 7. 四个咬合点

1. **草稿 ID 不跨进程**。异步下调度器只发 `-1` 占位（async_scheduler.py:22,41），MRV2 只取个数（1415-1420），
   真值在 `req_states.draft_tokens`（上一轮 sample_tokens 末尾写入，2390）。唯一回填的情况是结构化输出。
2. **回退要退两个计数**。`num_rejected = 草稿数 - 接受数`，`num_computed_tokens` 和
   `num_output_placeholders` 一起减（2400-2410）；stale 的旧结果不回退。反过来 `_drafts_unused`
   在异步下要多算一个在途输出（556-559）。
3. **图分派看每请求 query 长度**。`decode_query_len = num_speculative_steps + num_new_sampled_tokens_per_step`
   （model_runner.py:451-454），配合 `uniform_decode`（1908）和 `decode_graph_eligible`（1426-1438）。
   "4 行"可能是 4×1，也可能是 2×2，描述符不同。
4. **在途与释放的顺序**。`no_forward` 也要走完状态清理；Ascend 在进父类之前先 `handle_preemptions`
   （vllm-ascend worker/v2/model_runner.py:831-834），否则被抢占请求的物理块会被复用。

## 8. 两个容易忽略的字段

- `pending_structured_output_tokens`（output.py:272）：这一批有结构化输出请求、且它们的草稿还是占位，
  引擎必须推迟采样（见 §5）。置位条件：`use_structured_output and num_output_placeholders > 0`。
- `next_decode_eligible_step`（request.py:184）：只在 PP + async 下有意义。`decode_stagger = pp_size`，
  强制同一请求两次 decode 间隔 `pp_size` 步，对上 worker 侧广播采样结果的环形槽节奏（scheduler.py:832-836）。
  PP=1 时等于 `current_step + 1`，不起作用。

## 9. Ascend delta（本地 `vllm-ascend/` 的行号）

- `NPUModelRunner(GPUModelRunner)`（worker/v2/model_runner.py:164）覆写点：
  `execute_model` 815（先 `handle_preemptions`、`d2h_retire`，再 `super()`）、`gather_batch_req_state` 976、
  `_prepare_inputs_impl` 1014 / `prepare_inputs` 1299、`sample` 1343（只做 lmhead-TP 补齐，否则走父类）、
  `postprocess_sampled` 1593、`_can_skip_spec_cpu_length_sync` 1481。
- MTP：`AscendMTPSpeculator` 只有 29 行（worker/v2/spec_decode/mtp/speculator.py:25），真正逻辑在
  `AscendTargetDependentARSpeculator`（target_dependent_ar/speculator.py:71，`propose` 276）。
- 异步：`AscendAsyncOutput` 只包了一层容错屏障（patch/worker/patch_async_output.py），机制复用上游。
- 调度器类选择：platform.py:1475、1841-1854（按 `async_scheduling` 选 Async 变体）。

## 10. 读法

| 阶段 | 读什么 | 产出 |
|---|---|---|
| 0 骨架 | core.py:713-871；model_runner.py:1826-2411；states.py | 能复述两条请求 5 步里每步谁在动 |
| 1 MRV2 索引 | 1255-1375、1376-1456、1458-1663；input_batch.py:329/393/475；block_table.py | 五个索引各自在哪一步定下来 |
| 2 异步 | async_scheduler.py 全文；core.py:758-871；scheduler.py:1912/2364/2400-2410/2901；async_utils.py:117-227 | "排 2 收 1"时为什么 KV 可读边界推不出来 |
| 3 投机 | scheduler.py:1026-1041/2392-2410/2995-3048/519-561；model_runner.py:1415-1424/1481-1552/1749-1761/1782-1814/2358-2405；spec_decode/utils.py | 接受 1 个草稿为什么输出 2 个、进度回退多少 |
| 4 咬合 | §7 四个点 | 能预测改动一处会牵动哪几处 |
| 5 Ascend | §9 | Ascend 改了什么、为什么 |

三遍读法：第一遍只跟 happy path；第二遍只看计数与不变量；第三遍只看异常路径（抢占、取消、stale、
`no_forward`、`skip_drafts`）。先不碰 PP、PCP/DCP、ubatch、LoRA、batch-sharded sampling。

可跑的入口：`tests/v1/core/test_async_scheduler.py` 标了 `cpu_test`，里面已有 async + spec 的组合用例
（`create_scheduler(async_scheduling=True, num_speculative_tokens=1, speculative_method="ngram_gpu")`）；
`tests/v1/worker/test_draft_tokens_handler.py` 需要 CUDA。

## 11. 待办

- 真机验证 §6 的时间线：把 `examples/vllm-step-lab/advanced.py` 的 MTP 模式改成 `async_scheduling=True`，
  在 `trace_schedule` / `trace_update` 里多记 `num_output_placeholders`、`spec_token_ids`、
  `scheduled_spec_decode_tokens` 的长度，对照 worker 侧 `input_batch.num_draft_tokens` 和 `num_rejected`。
  课程里没有 async + spec 的组合记录（`capture.py` 不带投机，`advanced.py` 写死 `async_scheduling=False`）。
- 探针依赖 vllm-ascend 0.34 口径的镜像（import `vllm_ascend.worker.v2.model_runner`）。
- 2026-12-22：远端 npu-1 / npu-2 SSH 超时，实验待环境恢复。

## 12. 自测题

1. 异步第 2 轮已排入、第 1 轮未收回时，MRV2 为什么仍能拿到正确的草稿 token？
2. 接受 1 个草稿、无停止条件，调度器进度回退多少？输出几个 token？
3. `skip_drafts` 为真时 `sample_tokens` 还会 propose 吗？
4. 为什么"在途 6 − 2"不等于已写好的 KV 长度？
5. K=3，第 2 轮 X1 被接受、X2 被拒绝：输出几个 token？`num_computed_tokens` 回退几个位置？为什么？
6. 第 2 轮 `num_scheduled_spec_tokens` 的四个项分别是什么？如果第 1 轮结果已收回（已知 6 个 token、
   占位 0、`num_computed_tokens` 仍为 5），这四个数变成多少？草稿数还是 1 吗？
