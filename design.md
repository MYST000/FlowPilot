# FlowPilot、OpenHands 与 vLLM 的集成设计

本文描述本仓库的嵌入式实现，讨论一个 vLLM 实例服务多个 Agent 工作流的情形。OpenHands 把推理请求直接发给 vLLM。FlowPilot 的工作流逻辑运行在 vLLM API 进程里，推理排队和 KV 放置决策运行在 vLLM EngineCore 里，真实 Tool 调用与权威对话历史由 OpenHands 管理。

**工作流就绪**取决于 Tool 和依赖是否已满足。**推理请求排序**取决于请求已等待多久、其实际 prompt 的启动成本有多高。**响应后的 KV 放置**取决于 GPU 还有多少余量、放弃前缀的恢复成本，以及预计何时再次使用它。

## 1. 部署与模块边界

```text
OpenHands Agent / SDK
  |  Chat Completions、Responses、工作流和 Tool 事件
  v
vLLM API 进程
  |-- FlowPilot WorkflowRuntime
  |     工作流、Tool 结果复用、可选的延迟上下文同步和耗时预测
  |-- 原生 OpenAI Serving
  |     渲染 prompt、分词、提交推理、交付普通或流式响应
  |
  |  原生推理通道 / EngineCore utility IPC
  v
vLLM EngineCore
  |-- Scheduler + NativeAdmissionPolicy     原生等待队列、批次、排队统计
  |-- EngineRetentionRuntime               KEEP / OFFLOAD / DROP 决策
  |-- KVControlManager                     块归属、副本观测、控制操作与回执
  v
vLLM worker / KV connector                 模型计算、GPU 与 CPU 之间的实际传输
```

| 代码区域 | 所拥有的状态和职责 |
|---|---|
| `openhands/` | Agent 循环、会话事件、权限决定、真实 Tool 执行、Observation 写回和完整历史。SDK 为每次请求附带稳定身份，注册工作流并上报 Tool 生命周期。 |
| `flowpilot/flowpilot/embedded/`、`gateway/`、`frontier/` | 在 vLLM API 进程内校验请求与当前工作流状态，调用原生 Serving，跟踪响应和 Tool 事实。嵌入式前端的 `queue = None`。 |
| `flowpilot/flowpilot/reuse/`、`context/`、`scheduling/` | 保存可复用 Tool 结果、跟踪执行中的调用、保存委托上下文增量、计算就绪时间，提供可在 EngineCore 内调用的成本与策略函数。 |
| `predictor/` | 可选的 Tool 耗时模型、推理与反馈适配器。嵌入模式由 API 侧加载，服务端可在关闭 predictor 的情况下运行。 |
| `vllm/vllm/v1/flowpilot/`、`core/sched/`、`kv_control/` | 使用引擎实际请求、块池和运行负载做排序与放置。原生 scheduler 和 connector 负责分配资源，决定后继请求实际命中、恢复或重算哪些 token。 |
| `configs/`、`scripts/` | 提供服务配置、启动器及独立的验证入口。独立网关的 `AdmissionQueue` 和 HTTP 转发实现仍可在源码中找到。嵌入部署选择的是上图的进程内 Serving 和原生等待队列。 |

OpenHands 的 `FlowPilotConfig.gateway_url` 指向 vLLM 地址。同一地址提供 `/v1/chat/completions`、`/v1/responses` 和 `/flowpilot/v1/...`。带 `x-flowpilot-*` 头的推理请求进入工作流校验。普通客户端直接走原生 Serving。引擎启用 W−K 后，排序作用于该实例的合格原生请求，普通客户端也可能参与。部署约束为一个 API 进程和一个数据并行引擎，张量并行可以使用。[嵌入前端](flowpilot/flowpilot/embedded/frontend.py) · [原生 Serving 适配](flowpilot/flowpilot/embedded/backend.py) · [配置校验](flowpilot/flowpilot/embedded_config.py)

## 2. 一次 Agent 推理循环

1. **注册并提交。** 一个 `job_id` 可以包含多条 `line_id`，每条 line 表示可独立推进的执行分支。SDK 提交完整的历史和新输入，携带逻辑请求 `request_id`、本次调用 `llm_call_id`、`attempt`、当前 tail 版本及上下文标识。传输重试沿用逻辑请求身份，增加 attempt，使用新的调用身份。
2. **确认工作流状态。** Frontier 为每条 line 保存当前尾部。初始为 `EMPTY`，请求执行时为 `ACTIVE`，有待处理 Tool 或显式依赖时为 `BLOCKED`，具备继续条件后为 `READY`，结束后为 `TERMINAL`。父子 Agent 关系用于关联，显式的 `DEPENDS_ON` 才代表等待。对于委托续推或 Agent 已推进历史的情形，代码也允许通过版本及上下文校验后从 BLOCKED 提交。失败的未提交请求可以回滚 tail。
3. **进入 vLLM。** API 在进程内调用原生 Serving。EngineCore 收到分词后的新请求，记录入队时刻。调度器在每个可接纳新请求的 step 按第 4 节选择顺序，再按第 5 节分配序列槽、token 和 KV 块。
4. **结束本轮响应。** vLLM 返回模型输出。启用 KV 控制且请求带有绑定信息时，引擎为结束请求建立描述符（descriptor），记录引擎身份、已计算范围、前缀哈希和可控制对象。工作流侧解析完整的 Tool Calls，收集复用结果和适用的耗时估计。描述符和 Tool 事实可以先后到达。
5. **等待或执行 Tool。** OpenHands 执行需要本地执行的调用。已复用的结果可直接交付，跟随另一个在途调用时等待其结果。等待期间，EngineCore 可根据第 6 节保留、卸载或放弃上一轮前缀。
6. **发起后继请求。** OpenHands 或获授权的服务端委托逻辑提交包含 Tool 结果的完整后继请求。引擎检查此次实际 prompt 的前缀，按当时的 GPU/CPU 副本状态恢复或重算。同一 line 的新调用到达引擎，会使上一调用的描述符策略失效。共享缓存块和已完成的 CPU 副本仍按各自的引用、覆盖范围和容量管理。

工作流阶段、引擎请求状态、KV 操作状态各有独立的生命周期。例如，一条 line 已经 READY 时，请求可能尚未进入引擎。一个请求已经首次获配资源时，也可能仍在等待 CPU KV 加载。[SDK 请求生命周期](openhands/openhands-sdk/openhands/sdk/flowpilot.py) · [Frontier](flowpilot/flowpilot/frontier/store.py) · [描述符管理](vllm/vllm/v1/kv_control/manager.py)

## 3. Tool 复用、预测与工作流就绪

### 3.1 Tool 结果如何得到

复用控制器先检查 Tool 注册策略、适配器、作用域、版本和规范化参数。合格调用依次查找精确历史结果和已在执行的等价调用。历史命中直接交付结果。在途命中绑定为 follower，等待 leader 发布结果。启用语义复用时，精确匹配未命中后才进行限定范围、时限和阈值的候选检索与验证。`candidate` 模式记录候选，`active` 模式可实际复用。全部未命中后，合格调用成为 leader，由 OpenHands 执行并发布结果。不符合复用条件的调用直接本地执行。每个结果都与本轮的 `tool_call_id` 对应。[复用决策](flowpilot/flowpilot/reuse/controller.py) · [作用域与执行绑定](flowpilot/flowpilot/reuse/service.py)

Tool Cache 存储调用结果、有效期及发布信息，预算按 Tool 结果大小管理。KV Cache 存储模型前缀的张量与状态，预算按引擎块和 CPU 对象管理。Tool 结果的就绪时间把两种缓存联系起来。Tool 命中越早，后继请求通常越早需要上一轮的 KV。Tool 缓存命中本身不保证模型前缀命中。

### 3.2 延迟上下文同步（DCS）

开启 DCS 的非流式服务端续推路径中，Agent 授予带版本、租期和上限的委托。如果整批 Tool 调用都能由缓存或可等待的在途结果满足，服务端可将完整 assistant/Tool 消息追加到加密 SQLite WAL，再通过同一个原生 Serving 发起下一轮推理。遇到需要本地执行的调用、同步屏障或委托限制时，控制权交回 SDK。SDK 按分块、序号和摘要重建事件，在持久化历史后确认同步。流式接口按原生流交付，服务端的上述非流式自动续推循环有单独的入口条件。[服务端续推](flowpilot/flowpilot/gateway/service.py) · [委托与同步](flowpilot/flowpilot/context/manager.py)

重试和重启后，新保存的请求快照保留原始 Tool schema 字段顺序。SDK 将服务端处理过的 Tool Call 写回 Agent 历史前，校验身份和参数，并保留原始参数 JSON 字符串。这样，同一批消息在服务端续推和以后由 Agent 重新构造 prompt 时，能维持相同的 Tool 表示。[Agent 历史重建](openhands/openhands-sdk/openhands/sdk/agent/agent.py)

### 3.3 何时才算 READY，预计还要等多久

- **就绪是事实。** 投影检查当前 tail、显式依赖和所有相关 Tool 的解析记录。同一 LLM 调用声明的所有 Tool 均有就绪结果时，即使 Agent 的本地 Tool 结束事件尚未推进 BLOCKED tail，也可将投影置为 READY。只命中其中一项时继续等待。存在未释放的 line 依赖时，投影为未就绪，到达时间未知。
- **剩余 Tool 时间记作 G。** READY 时 G 取零。能估算时依据预计就绪时刻减去当前时间。SDK 集成要求单条 Agent 的 `tool_concurrency_limit=1`，同一响应内尚未执行的本地 Tool 耗时按执行顺序累加。已启动的调用扣除已消耗时间。follower 使用 leader 的预计就绪时刻。不同 Agent 可并行推理和执行 Tool。
- **预测是可选输入。** 请求发出时的 Top-N forecast 与响应后针对实际 Tool Call 的耗时估计是两个接口。嵌入入口默认没有实质的请求前 forecast 模型。配置 `predictor_config_path` 接入的是响应后的 `FrameworkPredictor`。它可与缓存匹配并行，根据配置把选定分位数的客户端 RTT 估计写回仍有效的本地执行记录。缓存已经满足调用时可直接使用真实结果。预测过期或失败时，后继就绪仍取决于真实事件。

关闭 predictor 后仍可验证 Tool 复用、真实推理和 KV 压力回收。需要研究纯事实输入时，还应检查 `workflow.synthetic_tool_duration_enabled`。它可以独立提供实验用的合成估计。[就绪投影](flowpilot/flowpilot/scheduling/projection.py) · [解析记录](flowpilot/flowpilot/scheduling/resolution.py) · [预测桥接](predictor/flowpilot_predictor_bridge/framework.py) · [预测与复用装配](flowpilot/flowpilot/app.py)

## 4. 请求排队算法（W−K）

### 4.1 排哪些请求

推理等待发生在 vLLM 原生的 `waiting` 和 `skipped_waiting` 容器中。启用 `admission.enabled` 时，原生调度策略须配置为 `fcfs`。在允许接纳新请求、仍有 token 预算和序列槽的调度步，`NativeAdmissionPolicy` 按原生遍历顺序连接两个容器（先 skipped，再 waiting），只替换可排序候选所占的位置。候选必须尚未首次获配资源、处于 WAITING、没有抢占或失效输出状态。已完成结构化输出语法准备的请求可在本轮进入候选。运行中、被抢占后恢复及已获配资源等待 KV 的请求保留原生处理顺序。[排序实现](vllm/vllm/v1/flowpilot/scheduling.py) · [接入原生调度器](vllm/vllm/v1/core/sched/scheduler.py)

### 4.2 怎样计算 K、怎样排序

设 `a` 为请求进入引擎队列的单调时钟时刻，`W = now − a` 为已等待时间，`K` 为服务这个**实际目标 prompt** 的预计启动时间。下式各时间量统一使用秒。设 `P` 为实际 prompt token 数，`F(P,h)` 为已有 h 个可用前缀 token 时的剩余 prefill 时间估计。

```text
K_gpu = F(P, GPU 当前可用的前缀 token 数)
K_cpu = H2D(实际需要加载的 CPU 对象字节数) + F(P, GPU 与 CPU 合计可恢复的前缀 token 数)
K     = min(K_gpu, K_cpu)                  当两种成本均可估算
优先级 = W − K                             从大到小
等价排序键 = (a + K, 入队序号)              从小到大
```

每轮对本次候选重新取目标观测。没有 CPU 观测或恢复校准时，可以使用有效的 GPU 重算成本。引擎没有 KV control 后端时也可只读本地 GPU 前缀。代码要求 GPU 成本有效才产生 K。若任一候选的 K 仍未知，**本轮全部候选按入队序号 FIFO**，下一次有接纳机会时重新判断。显式选择 `policy=fifo` 会直接使用 FIFO。排序不需要预测未来 decode 长度，也不会根据 K 下发恢复命令。[启动成本](flowpilot/flowpilot/scheduling/cost.py)

例如，同一轮中 A 已等 100 ms、K 为 80 ms，B 已等 60 ms、K 为 15 ms，A 与 B 的得分分别是 20 ms 和 45 ms，B 优先。如果另一个合格候选 C 缺少校准，则本轮 A、B、C 全部恢复到 FIFO 顺序。

**成本校准。** `admission.cost_model` 同时供请求排序和 KV 放置使用。实现支持按上下文长度分桶的 prefill 模型，或使用当前 decode 并发、上下文总长度和 token 预算的七特征分块模型。GPU→CPU 写入（D2H）和 CPU→GPU 恢复（H2D）分别校准。非零传输按固定耗时加每字节耗时估算。引擎身份、模型适用范围及所需负载信息决定观测是否可用。响应描述符只能提供假设后继的估价，实际目标请求到达后重新计算 K。[校准结构](flowpilot/flowpilot/scheduling/cost.py) · [分块 prefill 模型](flowpilot/flowpilot/scheduling/prefill.py)

### 4.3 怎样测量排队反馈 Q

引擎在请求**第一次成功获配资源**时记录一次 `首次获配时刻 − 入队时刻`，异步恢复 KV 的请求也在取得块时记录。等待期间取消的请求单独计数。Q 是近期已获配请求的等待时间滑动平均，默认窗口 30 秒。实例空闲、未暂停且空闲块高于原生 watermark 时可直接报告零。繁忙且窗口内没有样本时报未知。Q 供响应后的驻留估计使用，W 是当前候选已经等待的时间，两者使用不同的样本。[引擎采样点](vllm/vllm/v1/flowpilot/scheduling.py) · [滑动窗口](flowpilot/flowpilot/scheduling/wait_feedback.py)

## 5. Prefill、decode 与连续批处理

vLLM 以 **scheduler step** 为批次边界。Prefill 计算已有上下文中尚未覆盖的 token，产生 KV 以及预测后续 token 所需的输出。decode 复用已有 KV，在普通自回归路径上逐步生成新 token。同一个原生请求可以先经历多个 prefill chunk，再连续参与 decode。

1. 每个 step 先为 `running` 中仍需计算的请求分配 token 预算。这里既可以有 decode，也可以有尚未完成的 prefill。原生 scheduler 同时检查输入预算、序列长度和可分配 KV 块。分配失败时可触发原生抢占。
2. 若本步没有发生抢占、调度未暂停且资源允许，再从原生等待容器接纳新请求。引擎检查 GPU 前缀命中并向 connector 查询额外可恢复范围。CPU 异步加载路径先分配块，进入 `WAITING_FOR_REMOTE_KVS`，完成后再参与计算。未覆盖部分执行 prefill。
3. worker 执行本步合并的工作，引擎吸收输出，处理结束与取消，并回收相应的请求资源。下一次组批可以填入多个新请求，也可能暂时填不进任何请求。

因此，在 `max_num_seqs` 大于 1 时，可以同时执行多个 Agent 的推理。一个请求完成 **prefill** 后，通常还要占用序列槽继续 decode。一个请求完成**整个生成**后，后续调度步能否补入新请求还取决于 token 预算、KV 容量和请求状态。长 prompt 启用 chunked prefill 后，可跨步处理并与其他序列的 decode 共享批次。[调度与接纳](vllm/vllm/v1/core/sched/scheduler.py) · [EngineCore 执行循环](vllm/vllm/v1/engine/core.py)

## 6. 响应结束后的 KV 放置与压力回收

### 6.1 从描述符到首次放置

| 时刻或条件 | 当前行为 |
|---|---|
| 描述符刚建立 | 引擎记录本次调用的可匹配前缀。若配置了正数 `finish_grace_ttl_ms`，成功结束的有效请求可短时持有物理块引用，给控制决策留下交接时间。默认宽限期为 0。 |
| 描述符已到，Tool 匹配或必要的本地耗时预测仍在进行 | 在支持 GPU 保留偏好时先发一次 `awaiting_tool_inputs` KEEP。该前缀暂时排除在主动压力回收之外。临时 KEEP 使用原生分配优先级。宽限期持有的是实际引用，两者保护强度不同。 |
| 输入已到，GPU 有余量，前缀仍在 GPU | 启用 `headroom_keep` 时选 `KEEP / gpu_headroom`。 |
| GPU 有压力，前缀仍在 GPU，放弃 GPU 的损失可估算 | 先以 `KEEP / gpu_pressure_ranked` 纳入候选，与已有 KEEP 在同一轮按第 6.3 节竞争。可以立即处理，或合并到下一个重平衡时刻。 |
| 工作流终止，或观测完整且可恢复前缀为零 | 支持安全 DROP 时释放该前缀策略。后续 terminal 清理可覆盖已有动作。 |
| 未走上述分支 | 比较合法且可估价的动作。如果全部未知，无压力且后继预计很近时可 KEEP。其余情况在支持 CPU 缓存和恢复时偏向 OFFLOAD，再按 GPU 保留能力决定 KEEP 或返回不支持。 |

工作流侧按 `(job_id, line_id)` 找到受 Tool 或依赖变化影响的描述符，通过 utility IPC 传递事实。对于仍然 KEEP 的记录，更新的观测可修订 `BLOCKED/READY` 和预计复用时刻。首次决策输入仍可审计，重复 READY 不会重启等待倒计时。已做 OFFLOAD 或 DROP 的记录不会因普通 Tool 状态刷新而重新选址。[工作流采集](flowpilot/flowpilot/scheduling/embedded_retention.py) · [EngineCore 决策与快照](vllm/vllm/v1/flowpilot/retention.py)

### 6.2 驻留窗口与三种动作的成本

**驻留窗口 H** 表示从决策时刻到预计后继需要此前缀之间的时间。默认 `tool_and_queue` 使用 `H = G + Q`，其中 G 为扣除观测传递时间后的 Tool 剩余时间，Q 为第 4.3 节的引擎排队反馈，统一换算为秒。选择 `tool_only` 时令排队项为零。Tool 已就绪时 G 为零，繁忙实例仍可能有正的 Q。

完整三动作比较要求 H 已知，排序还允许使用部分时间信息。比如 G 已知、Q 未知时，完整 H 保持未知，压力排序可以只用 G 推算复用时刻。BLOCKED 的预计时刻未知或已经过去时，排序使用 `unknown_tool_seconds`。已确认 READY 且预计排队时间已过时，剩余取零。时间预测到期本身不产生 Tool 完成事件。[窗口计算](vllm/vllm/v1/flowpilot/retention.py) · [Tool 剩余时间投影](flowpilot/flowpilot/scheduling/projection.py)

响应结束时未来的 Tool 输出尚未确定。策略用 `P* = 描述符的 prefix_token_count + 1` 建立假设后继。记 `F_keep` 为复用当前 GPU 前缀后的剩余 prefill，`F_cold` 为冷 prefill，`F_after` 为恢复目标范围后的剩余 prefill，`T_write` 和 `T_read` 为新增写入与预计恢复时间。同一组估算量分别用于首次放置和压力回收。

| 用途 | KEEP | OFFLOAD | DROP |
|---|---|---|---|
| 首次放置走三动作成本分支时 | `F_keep` | `T_write + T_read + F_after`，还要求 `T_write ≤ H` | `F_cold` |
| 压力下评估放弃某个 KEEP 的增量损失 | 比较基准 | `T_write + max(0, T_read + F_after − F_keep)` | `max(0, F_cold − F_keep)` |

策略在可估算且能力允许的动作中取耗时较小者。压力比较得到的动作与损失用于第 6.3 节。GPU、CPU 的 GiB·秒驻留价格均不进入公式。压力比较本身不设 `T_write ≤ H` 这一门槛，预计复用时间在候选排序时起作用。[三动作成本与增量损失](flowpilot/flowpilot/scheduling/retention_policy.py)

`T_write` 按**当前真正需要新写入的 CPU 对象字节数**校准。副本均已完成时新增写入耗时为零。写入已在途时无需重复复制，但剩余耗时未知。缺少 GPU 源时也可能无法估价。预计恢复耗时使用目标对象总字节数。引擎在每次选回收动作时重新观察副本，能反映首次 KEEP 之后发生的 CPU 写入或 CPU 淘汰。[原生前缀与对象观测](vllm/vllm/v1/kv_control/manager.py) · [观测协议](vllm/vllm/v1/kv_control/protocol.py)

### 6.3 达到什么压力、回收谁、何时停止

**压力的单位是 GPU KV 物理块。** 启用保留偏好后，原生分配器优先使用空白块，然后使用已有完整 CPU 后备的空闲块、普通可淘汰缓存块，最后才使用受 KEEP 保护的空闲块。当前 `headroom` 是前三类之和，即在触及 KEEP 前还可分配的块数。总量 N 取池块数扣除一个 null block。

```text
进入阈值 = ceil(pressure_enter_ratio × N)
退出阈值 = ceil(pressure_exit_ratio × N)
未处于压力状态时，headroom < 进入阈值即进入
已处于压力状态时，headroom ≥ 退出阈值才退出
本轮缺口 = 退出阈值 − 当前 headroom
```

因此回收目标是**恢复到退出阈值所需的余量**。本次 prefill 或 decode 正要申请的块数不直接决定该目标。默认两个比例分别为 5% 和 10%，例如 1,000 个可用块对应 50 和 100。若已进入压力且 headroom 为 40，本轮目标为 60 块。[阈值函数](flowpilot/flowpilot/scheduling/retention_policy.py) · [块池容量统计](vllm/vllm/v1/kv_control/manager.py)

**每一轮的选择与停止条件**

1. 通过重平衡间隔与压力检查后，收集仍有效、非终止、已成功应用 KEEP、且具备替代动作的描述符。`awaiting_tool_inputs` 前缀继续等待。对这轮候选获取一次推理负载快照。
2. 对每个候选计算 **B**，即当前空闲、仅由这个 KEEP 保护的物理块数。共享同一块的多个 KEEP、活跃请求占用的块以及物理块的多个哈希别名都会影响计数。B 为零的候选本次无法单独缩小缺口。
3. 重新读取候选的 CPU/GPU 覆盖，选出 OFFLOAD 或 DROP，得到损失 L。记 R 为预计距离下次使用的剩余秒数，按下式取分数最低者。同分时依次优先 R 更长、B 更大、候选遍历顺序更早者。缺少损失估计的 READY 候选跳过。其他合格候选在缺少损失估计时可用 1.0 作为排序代值。

   ```text
   score = L / B / max(R, rebalance_interval_seconds)
   ```

4. 发出一个版本化动作。确认原生策略已替换该 KEEP 后，按 B 扣减缺口，并重新计算剩余候选的独占块与写入成本。若动作过期或未能替换 KEEP，该动作不能抵扣缺口。缺口补足或找不到可产生收益的候选时停止。没有每轮最多处理几个前缀的限制。

例如 A、B 共享一段前缀，B 起初可独自让出 0 块。A 先解除保护并让出 1 块后，共享段的 2 个物理块可能只剩 B 保护。若此时仍缺 2 块，下一次选择可回收 B，保留更快要使用的 C。反之，若所有候选的 B 都为零，当前贪心策略会停下，即使联合解除多个 KEEP 理论上可能腾出空间。[回收循环](vllm/vllm/v1/flowpilot/retention.py) · [共享块与单轮回收用例](vllm/tests/v1/engine/test_kv_control_manager.py)

### 6.4 物理执行、回执与开销

- **KEEP** 设置软保留偏好。真实请求持有的块引用由 vLLM 管理。其他可用块耗尽时，分配器可以重新使用空闲的 KEEP 块。
- **OFFLOAD** 请求建立或复用 CPU 副本。默认 `offload_reclaim=lazy`，CPU 写完后 GPU 副本仍可能命中，直到分配器重用该块。`eager` 在条件允许时主动回收 GPU 副本。策略修订记录中的 `released_blocks` 表示解除了多少独占软保护。异步传输仍可能暂时占用源块，物理回收量应看原生回执。
- **DROP** 请求清理可安全释放的 GPU/CPU 副本。共享需求、活跃引用和传输会限制即时释放。后继到达时原生引擎使用当时实际存在的前缀。即使上一轮做过 OFFLOAD，后继也可能 GPU 命中或需要重算。
- **异步完成与失败。** 命令携带 owner、引擎 epoch、描述符、策略版本和幂等身份。`ACCEPTED` 表示操作已受理。之后通过 operation 回执跟踪 `APPLIED`、`PARTIAL` 或 `FAILED`。EngineCore 在 step 后及空闲循环先推进原生操作，再更新未完成记录。可重试的 OFFLOAD 按 `refresh_seconds` 重试。源块丢失、描述符失效、被新策略取代或已终止时停止相应重试。空闲循环还考虑最近的重试或已安排的重平衡截止时间。

平时压力检测读取维护好的块分类计数。进入主动回收后，每执行一个动作，就重新统计空闲块归属并观察其余候选的对象。候选多且缺口大时，同一轮可能多次扫描。工作流事件按 line 定位描述符，回执维护跟踪未完成集合。这些路径的耗时可以分别观测。[操作执行和块选择](vllm/vllm/v1/kv_control/manager.py) · [connector 执行](vllm/vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py) · [EngineCore 维护](vllm/vllm/v1/engine/core.py)

## 7. 配置、运行与验证入口

下表是代码默认值。JSON 中 `admission`、`retention`、`workflow` 和 `predictor_config_path` 都位于 `flowpilot` 下。`kv_control` 与 `flowpilot` 同级。具体部署应以传给 vLLM 的 `additional_config` 和原生启动参数为准。

| 设置 | 默认或约束 | 影响 |
|---|---|---|
| `flowpilot.enabled`、`admission.enabled`、`retention.enabled` | 均为 `false` | 分别控制嵌入、原生等待队列重排、响应后的 KV 控制。启用 retention 需要 `kv_control.enabled=true`。 |
| `admission.policy`、`admission.cost_model` | `wait_cost`、空 | 前者也可选 `fifo`。后者提供 prefill 和传输校准，缺少可用 K 时整轮 FIFO。 |
| `admission.wait_feedback.window_seconds` | 30 s | Q 的历史样本窗口。原生 `max_num_seqs` 与每步 token 预算控制实际并发。旧网关的 `admission.limit` 不限制嵌入队列。 |
| `retention.headroom_keep`、`pressure_enter_ratio`、`pressure_exit_ratio` | `true`、0.05、0.10 | 余量优先保留和压力迟滞。关闭 `headroom_keep` 会跳过余量优先及主动回收循环。 |
| `retention.window_basis`、`unknown_tool_seconds`、`keep_horizon_seconds` | `tool_and_queue`、10 s、1 s | 分别用于窗口组成、未知或已逾期 BLOCKED 的排序、成本未知时对近期后继的判断。 |
| `retention.rebalance_interval_seconds`、`refresh_seconds` | 0.25 s、1 s | 分别限制压力重平衡频率、影响维护和失败 OFFLOAD 重试节奏。 |
| `retention.observation_ttl_seconds`、`timeout_seconds`、`max_concurrency` | 1 s、1 s、8 | 分别控制观测新鲜度、控制调用超时及前端控制并发。 |
| `kv_control.finish_grace_ttl_ms`、`metadata_ttl_seconds`、`offload_reclaim` | 0 ms、300 s、`lazy` | 响应结束引用交接的宽限期、描述符元数据寿命、CPU 写完后的 GPU 回收方式。 |
| `workflow.reuse_enabled`、`workflow.dcs_enabled`、`workflow.forecast_enabled`、`predictor_config_path` | `false`、`false`、`false`、空 | 分别控制 Tool 复用、委托上下文、请求前预测及响应后耗时预测器装载。DCS 依赖 Tool 复用和加密密钥，使用持久化 WAL。 |

此前的 `max_reclaim_actions_per_round` 已从配置移除，旧配置需删除该字段。没有固定的 128 块 headroom 下限。`gpu_seconds_per_gib_second` 和 `cpu_seconds_per_gib_second` 仅为旧配置兼容字段。[驻留配置](flowpilot/flowpilot/scheduling/retention_policy.py) · [原生 KV 配置](vllm/vllm/v1/kv_control/protocol.py) · [工作流配置](flowpilot/flowpilot/config.py)

**运行入口。** 在安装好本分支 FlowPilot、兼容的原生 vLLM 和模型的环境中，从仓库根目录执行。第一条命令只检查配置结构。第二条使用本地模型路径及已有的控制凭据 `FLOWPILOT_INGRESS_API_KEY`。仓库示例开启原生等待排序，未提供成本校准、未启用 retention。它适合检查请求入口和 FIFO 回退。要启用原生 KV 放置，还需配置受支持的 CPU offload connector 和 prefix caching。当前 KV 控制后端要求 PP、DP、DCP、PCP 均为 1，关闭 speculative decoding，支持的缓存组为 Full Attention 和对齐模式 Mamba。[配置示例](configs/embedded-flowpilot.example.json) · [启动器](scripts/embedded_vllm.py) · [后端约束](vllm/vllm/v1/kv_control/manager.py)

```bash
PYTHONPATH=flowpilot python scripts/embedded_vllm.py --config configs/embedded-flowpilot.example.json --check

python scripts/embedded_vllm.py --config configs/embedded-flowpilot.example.json -- \
  /path/to/model --scheduling-policy fcfs --enable-prefix-caching
```

**怎样判断策略是否生效。**

| 要回答的问题 | 观察位置 |
|---|---|
| 这轮是否真的用了 W−K？同时有多少请求在运行？ | `GET /flowpilot/v1/scheduling/state` 中的 `admission.last_sweep.ordering_basis`、`cost_unknown_reasons`、`running` 和 `queue_wait`。区分 `wait_cost`、`fifo:configured`、`fifo:cost_unknown`。 |
| 某个响应为什么保留或被改判？ | 同一接口的 `retention.sources` 中查看 `decision_inputs`、`demand_phase`、`reuse_deadline_monotonic`、`revisions`、`receipt`。区分初次输入、当前需求和实际动作结果。 |
| 工作流在等 Tool、依赖，还是推理？ | 用 `job_id/line_id/llm_call_id` 对照 frontier、`/flowpilot/v1/tool-resolutions`、`/flowpilot/v1/scheduling/projections/{line_id}` 和引擎排队状态。 |
| 压力回收付出了多少运行开销？ | `retention.metrics` 的 `rebalance_rounds`、`rebalance_actions`、`rebalance_seconds` 给出累计轮数、动作数和耗时。物理恢复需同时核对 connector 传输、GPU 命中及后继请求的实际 prefill。 |

原生 KV 控制启用时，可从 `GET /v1/kv/capabilities` 查看当前引擎能力，从 `POST /v1/kv/status` 跟踪单项操作，从 `POST /v1/kv/telemetry` 按事件序号读取变化。定位一次后继恢复时，先用工作流身份关联上一轮的描述符，再用 `action_id/operation_id` 核对策略与传输回执，最后检查后继实际命中了多少前缀。[KV 控制接口](vllm/vllm/v1/kv_control/api_router.py)

源码中的验证入口包括 [SDK 工作流与历史同步](openhands/tests/sdk/test_flowpilot.py)、[API 嵌入路径](flowpilot/tests/test_embedded_frontend.py)、[原生请求排序与 FIFO 回退](flowpilot/tests/test_native_admission.py)、[vLLM 调度器集成](vllm/tests/v1/core/test_flowpilot_scheduler.py)、[KV 块与共享前缀回收](vllm/tests/v1/engine/test_kv_control_manager.py) 和 [空闲引擎回执与重试](vllm/tests/v1/engine/test_retention_maintenance.py)。这些用例可以验证算法行为。延迟和吞吐收益需在同一模型、相同工作负载和相同引擎资源下测量。
