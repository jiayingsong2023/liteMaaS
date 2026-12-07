# 从零开发轻量级 LLM 推理引擎：PD 分离与分布式 Runtime 设计方案

**版本：** v1.2（Greenfield 全新项目 / 待实现）  
**日期：** 2026-12-07  
**适用平台：** AMD Ryzen AI Max+ 395 / Radeon 8060S / Linux / 单物理 GPU；面向未来多 GPU、多节点 Kubernetes 集群演进。  
**暂定项目名：** `mini-pd-engine`（Python 包名 `mini_pd_engine`；仅为示例，正式名称待定）  
**项目方式：** Greenfield，从空目录创建独立 Git 仓库；不 fork、不重构、不依赖任何现有个人推理引擎仓库。  
**文档性质：** 目标架构和实施规范；尚未创建代码仓库或执行硬件测试。

**本版修订**　第 4–5 节规定首 token 结束、Decode 重复提交和 TCP 提交回执丢失时的行为。第 6、8、9 节给出单 GPU 双进程的内存配额和准入规则。第 6.1 和第 12 节固定贪心对照配置、上下文长度边界及相应验收用例。

## 0. 从零开发的边界与最小起点

本项目是独立的新推理引擎，不需要迁移旧代码、兼容旧接口或沿用历史目录。参考成熟引擎的论文与公开文档，但不依赖 vLLM、SGLang、Ray 或其他完整推理 Runtime 实现核心功能。旧项目保持原样。

### 0.1 哪些自己实现，哪些复用

| 模块 | 首版实现方式 | 后续研究 |
|---|---|---|
| Tensor、GEMM、SDPA、设备运行时 | PyTorch + ROCm | 自定义 HIP/Triton Kernel（可选） |
| Tokenizer、模型配置、权重读取、Transformer Forward | Hugging Face 模型作为首个适配后端 | 自研 Qwen 类 Transformer Forward；与 HF 对照 |
| Prefill / Decode 生成循环、Greedy Sampling | 自研，不调用 generate 作为服务执行路径 | 温度、top-p、top-k、随机状态交接 |
| KV Cache 引用、所有权、分配策略 | 自研，首版复用 DynamicCache 的 Tensor 容器 | 自研连续/分页存储及 Attention |
| 调度、Executor、Cache 传输协议 | 自研 | 多 GPU 并行与拓扑感知 |
| HTTP/RPC/部署 | FastAPI、gRPC 等通用库按阶段引入 | Helm、K8s、高速网络 |

“从零”在本设计中指推理引擎 Runtime 从零开发，而不是从零实现张量库、GPU 驱动或训练基座模型。HF 仅用于第一版的模型计算适配器，不能接管生成循环和调度。若研究目标进一步延伸到 Transformer 算子，可按 6.3 替换该适配器，无须改动调度和传输层。

### 0.2 三次可运行的增量，而不是先搭大框架

| 版本 | 最小运行形态 | 此时不引入 |
|---|---|---|
| V0.0.1 | 一个 Python 进程，一个模型，Prefill + Decode 循环，CLI 输出 | HTTP、RPC、K3d、分布式 Registry、Helm |
| V0.0.2 | 一个 Hybrid Executor，逻辑 P/D 队列，自研 KVRef/Handle，单份权重 | 多进程、GPU IPC、分页 Attention |
| V0.1 | 独立 Controller/Executor、Handle 与 TCP 两种传输、K3d 部署 | TP、RDMA、复杂自动扩缩容 |

先确保每个版本都能独立运行、测试、测量，再增加下一层。文档中的完整架构是演进目标，不是首个 commit 的文件清单。

### 0.3 空仓库初始化（示例命令，尚未执行）

```bash
mkdir mini-pd-engine
cd mini-pd-engine
git init
python3 -m venv .venv
source .venv/bin/activate
# 按 AMD 官方兼容矩阵安装对应 ROCm 的 PyTorch；不要默认安装 CPU/CUDA wheel。
mkdir -p src/mini_pd_engine tests docs
touch src/mini_pd_engine/__init__.py
```

创建 `pyproject.toml`（含 src-layout、Python 版本及可编辑安装配置）、`.gitignore`、`README.md` 和 `docs/design.md`。实际 PyTorch、Transformers 版本在 M0 验证后固定并记录；使用 `python -m pip install -e .` 安装本地包。许可证与正式仓库名称由项目所有者决定，不在本设计中擅自选定。

首个可运行版本的目录只需：

```text
mini-pd-engine/
├── pyproject.toml
├── README.md
├── .gitignore
├── src/mini_pd_engine/
│   ├── __init__.py
│   ├── model.py          # 模型加载与 Forward adapter
│   ├── engine.py         # prefill / decode_step / generate loop
│   └── cli.py            # 单请求命令行入口
├── tests/
│   ├── test_generation.py
│   └── test_cache.py
└── docs/design.md
```

首个 commit 门禁：能够通过 `python -m mini_pd_engine.cli --prompt "Hello" --max-new-tokens 16`（需自行实现 CLI）生成 Token，并通过固定模型、固定输入的 HF greedy reference 对照测试。后续每一阶段独立 commit；仅在出现第二个具体实现时提取必要抽象，不提前创建所有空模块。

## 1. 摘要与架构决策

本项目定位为 Lightweight Distributed LLM Inference Runtime，以自研调度器、执行器抽象、KV Cache 管理与通信协议为研究核心，复用 PyTorch/ROCm 和 Hugging Face 模型实现作为初始计算后端。采用逻辑拓扑与物理拓扑解耦的设计，使同一套请求调度和 Cache 生命周期协议可运行于单 GPU 共享执行器、单机双执行器模拟和真实多 GPU PD 分离等环境。

核心决策：

| ID | 决策 | 理由 |
|---|---|---|
| ADR-01 | 单 GPU 默认使用 Shared Executor Mode | 只保留一份常驻 GPU 权重，集中管理 GPU 调度和 KV Cache |
| ADR-02 | 保留 Distributed PD Mode | 使用小模型在单 GPU 上验证真实 Tensor 序列化与传输，将来直接迁移至不同 GPU |
| ADR-03 | Prefill/Decode Controller 不持有模型 | 权重及物理 KV Cache 归 Executor 所有；Controller 负责阶段级编排 |
| ADR-04 | Global Scheduler 负责请求级调度；Local Scheduler 负责 token 级调度 | 避免每 token 跨进程 RPC 和全局调度热点 |
| ADR-05 | KVRef 与 Connector 分离 | 同一 Executor 只交接所有权，不同 Executor 传输真实 KV 数据 |
| ADR-06 | 先连续 Cache，后分页 Cache | 先验证正确性与通信语义，再优化内存管理及 Attention Kernel |
| ADR-07 | 先本地进程，再 Docker/K3d，后真实 K8s | 隔离模型正确性、GPU 兼容性、网络和部署问题 |
| ADR-08 | IPC/P2P/RDMA/TP 为可选扩展 | 不将未经验证的 APU 或高速通信能力作为首版前置条件 |

**重要边界：** 单 GPU Shared Executor 只实现控制面 PD 分离和统一计算，并非拥有独立计算资源的物理 PD 分离。K3d 节点是容器化的 Kubernetes 节点，不会增加物理 GPU 数量。两条实验路径缺一不可。

## 2. 项目目标、范围与非目标

### 2.1 功能目标

- 提供最小 OpenAI-compatible Chat Completions API（流式/非流式、取消、健康检查）。
- 自研 Prefill 和 Decode Forward Loop，不使用 `model.generate()` 作为实际推理执行路径（可作为测试基准）。
- 支持 Prefill/Decode 独立队列、阶段级调度、Cache 所有权交接与流式输出。
- 单 GPU Shared Executor 模式每个模型版本只加载一份常驻 GPU 权重，KV 数据不经过网络。
- 双 Executor 模式支持完整 KV Cache 的 TCP 传输，Decode 不重复执行 Prompt Forward。
- 支持 Executor 注册、心跳、资源与能力描述、拓扑路由、资源回收。
- 支持 K3d 多节点部署与 Helm 配置，保留迁移到真实 Kubernetes 集群的接口。
- 提供性能指标、正确性测试、故障注入以及可复现 Benchmark。

### 2.2 V1 范围

初始模型 Qwen2.5-0.5B-Instruct，BF16（若硬件不支持则用经过验证的 FP16 或 FP32），固定模型 revision。第一阶段 batch=1、无 padding、greedy sampling、普通 GQA 全注意力模型，逐步支持多个请求、EOS/停止条件和简单 batching。后续扩展到 1.5B、3B、7B，按实际内存预算决定。

V1 不要求自研完整 Transformer Kernel、量化 Kernel、PagedAttention、Speculative Decoding、Prefix Cache、MoE、TP/PP/EP、跨主机 RDMA、自动无损故障迁移或生产级多租户。相关功能只预留扩展契约，不构建无用空壳模块。

### 2.3 关键非功能要求

正确性优先于吞吐；GPU 内存有显式预算；请求和传输有 deadline、幂等 ID 与取消语义；Executor 重启可识别失效句柄；单机部署默认只允许可信内部组件访问；所有配置和 Benchmark 可复现。

## 3. 总体架构

```mermaid
flowchart TD
    C[Client / Agent] --> A[API Gateway / Router]
    A --> G[Global Scheduler]
    G --> R[Executor Registry / Resource & Topology Manager]
    G --> KD[Global KV Directory]
    G --> P[Prefill Controller]
    G --> D[Decode Controller]
    P -->|Prefill RPC| E[Executor Pool]
    D -->|Decode streaming RPC| E
    P -->|Stage result / KVRef| G
    D -->|Tokens / final status| A
    E --> ES[Local Scheduler / Model Executor]
    ES --> W[Weight Pool]
    ES --> K[Local KV Cache Manager]
    ES --> B[PyTorch / ROCm Backend]
    B --> GPU[Physical GPU or GPU Group]
    E <-->|KV Connector: Handle / TCP / future P2P| E2[Other Executor instances]
```

### 3.1 逻辑分层与边界

| 层 | 组件 | 职责 | 不承担的职责 |
|---|---|---|---|
| API | Gateway/Router | Tokenize、Chat Template、参数校验、SSE、取消 | 直接操作 GPU Tensor |
| 请求控制 | Global Scheduler | Admission、阶段编排、选择 Executor、超时和重试 | 每个 Token 的批次调度 |
| 阶段控制 | P/D Controller | 提交 Prefill/Decode 任务、阶段结果交接 | 加载模型、持有 GPU Cache |
| 资源控制 | Registry / Topology / KV Directory | 能力、容量、位置、所有权、epoch、可达性 | 存放真实 KV 数据 |
| 执行 | Local Scheduler / Model Executor | 批次构建、Forward、Sampling、GPU 同步 | 管理全局拓扑 |
| 存储 | Weight Pool / Local KV Manager | 权重常驻、Cache 分配/释放、pin、校验 | 跨集群路由 |
| 传输 | KV Connector | 交接或复制数据、确认完成、错误处理 | 决定全局调度策略 |
| 后端 | PyTorchBackend | 模型加载、Tensor、Attention、设备执行 | HTTP、Kubernetes、全局请求逻辑 |

Controller 是阶段编排角色，不是计算 Worker。Executor 自带 Local Scheduler，可以执行一类或两类任务，由 `role=prefill|decode|hybrid` 配置。单机可合并 Router、Global Scheduler、Controller；不同部署只改变进程/服务边界，不改变接口语义。

### 3.2 部署拓扑

| 拓扑 | Executor 布局 | 完整权重副本当量 | Cache 交接 | 用途 |
|---|---|---:|---|---|
| T0 单进程 | 一个 Hybrid Executor | 1 | Python 对象 / Handle | 正确性基准 |
| T1 单 GPU 共享 | 独立 P/D Controller + 一个 Hybrid Executor | 1 | Handle | 笔记本默认运行模式 |
| T2 单 GPU 双进程模拟 | P Executor + D Executor，共享物理 GPU | 2 | TCP | 验证真实跨进程 KV 传输 |
| T3 双 GPU 1P1D | 每个 Executor 独占一块 GPU | 2 | TCP / P2P（支持时） | 真实 PD 分离 |
| T4 多 GPU | 多个 P Executor + 多个 D Executor | P+D（若每实例完整模型） | 拓扑感知 Connector | 独立扩缩容 |
| T5 多 GPU Group | P/D 各自一个或多个 TP Group | 每组一份完整模型当量 | 分片传输/重分片 | 大模型、多节点 |

TP 将权重分片到多 GPU，部分参数可能仍复制；不是所有 GPU 共享一份完整权重。独立 P/D 计算组通常各自需要完整模型当量。T2 只是研究模拟，不宣称有两块 GPU 的并行性能。

## 4. 核心请求生命周期与所有权协议

### 4.1 Prefill/Decode 正确性

输入 N 个 prompt tokens，Prefill Forward 生成长度为 N 的 K/V 与最后位置 logits；采样出第一个输出 token T1。此时 Cache 并未包含 T1。Decode 第一次 Forward 输入 T1，位置为 N（零起始），使用长度 N+1 的正确 attention mask，随后 Cache 长度 N+1，并产生 T2。

Executor 负责采样。Router 保存每个请求的增量文本解码和 stop 匹配状态。Prefill 返回 T1 后，Scheduler 先请 Router 检查 T1，再决定是否交接。匹配 EOS 或完整 stop 字符串时，结束原因是 `stop`，输出截至匹配之前的可见文本；否则，达到生成上限时输出可见文本，结束原因是 `length`。EOS 与长度上限同时命中时优先 `stop`。匹配跨 token 的 stop 时，Router 暂存可能构成 stop 前缀的后缀，确认后再发布；遇到 EOS 或长度上限时刷出尚未构成匹配的可见后缀。以后引入随机采样时，Executor 还需交接请求级 RNG、历史 token 和采样器状态。

```mermaid
sequenceDiagram
    participant A as API/Router
    participant G as Global Scheduler
    participant P as Prefill Controller
    participant E as Prefill Executor
    participant D as Decode Controller
    participant F as Decode Executor
    A->>G: Submit(request_id, prompt_ids, sampling)
    G->>E: Reserve source KV
    opt Distinct executors and decode may be needed
        G->>F: Reserve destination KV and staging
    end
    G->>P: Dispatch prefill
    P->>E: Prefill(request)
    E-->>P: Source CacheRef, seq_len=N, T1
    P-->>G: PrefillDone
    G->>A: Inspect T1 once
    A-->>G: Finish reason or continue
    alt T1 ends the request
        G->>E: Release source CacheRef
        opt Destination reservation exists
            G->>F: ReleaseReservation(reservation_id)
        end
        G-->>A: Finish with buffered text and reason
    else More tokens needed
        alt Shared executor
            G->>E: Handoff owner P to D
            E-->>G: Committed decode CacheRef
        else Distinct executors
            G->>E: Seal and pin source
            G->>F: PrepareImport(metadata, reservation)
            E->>F: Export KV tensor chunks
            F-->>G: ImportReady after validation
            G->>F: CommitImport(transfer_id, import_id)
            alt ACK received
                F-->>G: COMMITTED with destination CacheRef
            else ACK lost
                G->>F: QueryTransfer(transfer_id, destination_epoch)
                F-->>G: COMMITTED with same destination CacheRef
            end
            G->>E: Release sealed source after confirming commit
        end
        G-->>A: Publish eligible T1 text under default policy
        G->>D: Dispatch decode(committed_ref, T1, state)
        D->>F: SubmitDecode
        F->>F: Claim attempt before enqueueing first GPU step
        F-->>D: Token events from T2 onward
        D-->>A: Forward token events
        F-->>G: Finished and release
    end
    A-->>A: Emit one terminal event and close SSE
```

T1 已结束请求时，Router 直接返回可见文本和结束原因，Scheduler 按请求终态回收源 Cache 及已有预留。此路径的 Handle 交接次数、TCP KV 字节数和 Decode Forward 次数均为 0。对于 `max_tokens=1`，调度时即可跳过目标预留。只有还需生成时才应用首 token 策略：默认提交交接后发布 T1 的可见部分，`eager-first-token` 可在 Prefill 后发布。两种策略共用一次文本检查和同一输出游标。Decode 中由 Router 匹配到文本 stop 时先确定客户端终态，再通知 Executor 停止并忽略后续在途 token。

### 4.2 请求与 Cache 状态机

```text
Request: RECEIVED -> QUEUED -> PREFILL_RUNNING -> PREFILL_DONE
         PREFILL_DONE -> FINISHED                         (T1 已结束)
         PREFILL_DONE -> HANDOFF_PENDING -> DECODE_READY -> DECODING -> FINISHED
         任意未终止状态 -> CANCELLED / FAILED / TIMED_OUT

Cache:   RESERVED -> WRITING -> SEALED -> TRANSFERRING (optional)
         -> COMMITTED -> ACTIVE -> RELEASED
         首 token 结束：源 Cache 写入完成后 -> RELEASED；目标预留（若有）-> RELEASED
         TCP 交接：已封存的源 Cache 在确认目标提交后 -> RELEASED
         未提交的目标副本 -> ABORTED -> RELEASED
```

- **Shared 模式：** `handoff(cache_ref, expected_version, from_owner, to_owner, transfer_id)` 在同一 Executor 内原子更新 owner 和 version；不复制、不移动 KV Tensor，返回新的 KVRef。旧 owner 不再能写入或释放新 owner 的 Cache。
- **TCP 交接。** 源端封存并 pin 住 Cache。目标端完成导入及校验后，在同一次本地原子操作中授予 Decode 所有权、生成目标 `CacheRef` 并保存提交结果。Scheduler 拿到该结果才更新目录并释放源副本。Decode 只接受目标端签发的引用。
- 每个请求由 `(request_id, attempt_id)` 标识，每次交接由 `transfer_id` 标识。Commit ACK 丢失时向原目标 epoch 查询。返回 `COMMITTED` 即采用记录中的同一引用；返回 `IMPORT_READY` 可用原 ID 重试提交；状态仍无法确认时保持源只读，等到 deadline 后终止 attempt，并按 lease 回收。目标 epoch 变化时原引用失效。
- V1 Global Scheduler 可为单实例内存态，异常时允许终止受影响请求并由 lease/TTL 回收；不宣称分布式事务强一致或无损恢复。Lease 到期的清理应先隔离写入者，等待 GPU operation/传输完成后释放。
- Client 断开、取消、EOS、超时、Executor 死亡均须经过统一终态清理。客户端已收到 token 时，不透明重启生成；返回明确流错误或由客户端主动重试。

## 5. 接口和数据模型

### 5.1 Executor 注册和能力

```python
@dataclass(frozen=True)
class ExecutorDescriptor:
    executor_id: str
    epoch: str                  # 每次启动新的 UUID
    host_id: str                # 物理主机标识，不是 k3d node 名
    node_id: str
    endpoint: str
    role: str                   # prefill | decode | hybrid
    backend: str                # rocm | cuda | cpu
    device_ids: tuple[str, ...] # 稳定设备标识，非仅 cuda:0
    model_fingerprint: str
    layout_id: str
    tp_size: int
    connectors: tuple[str, ...]
    cache_capacity_bytes: int
```

心跳上报 free/reserved cache、排队工作量、active sequences、running model revision、ready 状态、最近延迟；租约超时将 Executor 标为不可用。Registry 记录 k8s Pod UID、节点和物理主机/设备拓扑，避免把两处 `cuda:0` 误认为同一个设备。

### 5.2 Cache 引用与生成状态

```python
@dataclass(frozen=True)
class CacheRef:
    request_id: str
    attempt_id: str
    cache_id: str
    executor_id: str
    executor_epoch: str
    model_fingerprint: str
    layout_id: str
    seq_len: int
    version: int             # 所有权版本；decode step 只更新本地序列长度

@dataclass(frozen=True)
class PrefillResult:
    cache_ref: CacheRef
    first_token_id: int
    next_cache_position: int
    generation_state: bytes  # 版本化的 Executor 生成状态；文本输出游标归 Router

@dataclass(frozen=True)
class TransferResult:
    transfer_id: str
    destination_epoch: str
    status: TransferStatus
    committed_ref: CacheRef | None   # COMMITTED 时必填，记录提交瞬间的目标引用
```

CacheRef 是不透明的能力引用而不是 GPU 指针，必须绑定请求、Executor epoch、owner、版本及有效期。Global KV Directory 只持有位置/所有权/状态等元数据；Local KV Manager 是物理分配和访问权限的权威。真实导出 metadata 另包含 dtype、逐层 K/V 形状、offset、byte length、head/layer mapping、TP rank、block size、RoPE/config 标识、mask/position 语义、格式版本。不同模型、权重 revision、布局不匹配时 V1 拒绝传输。

### 5.3 控制面 RPC（建议 gRPC + Protobuf）

| RPC | 请求/返回 | 说明 |
|---|---|---|
| Register / Heartbeat | Descriptor / capacity | 注册、更新租约 |
| ReserveCache / ReleaseReservation | attempt、预算 / reservation_id | 按 ID 幂等预留或撤销，支持尚无 CacheRef 的预留 |
| SubmitPrefill | Prompt IDs, sampling -> PrefillResult | 单次阶段任务，可扩展 chunk |
| Handoff | KVRef, owner, expected_version, transfer_id -> CacheRef | 同一 Executor 原子交接，返回 Decode 所有者的引用 |
| PrepareImport | metadata, reservation_id, transfer_id -> import_id | 为这次交接绑定目标 Cache 和预留 |
| ExportCache | 源 CacheRef, transfer_id, destination | pin 后启动独立数据面传输 |
| CommitImport | transfer_id, import_id, destination_epoch -> TransferResult | 首次提交与重复提交返回同一提交记录 |
| QueryTransfer | transfer_id, destination_epoch -> TransferResult | 查询原目标的记录；已提交时返回完整的目标 CacheRef |
| SubmitDecode | 已提交的 CacheRef, T1, generation_state -> TokenEvent 流 | 原子登记后启动唯一的 Decode 循环；重复提交返回状态 |
| Cancel / Release | request_id、attempt_id / CacheRef | 幂等取消请求或释放授权的 Cache |

控制面只传 token ID、参数、状态和引用。大张量直接在 Executor 之间传输。RPC 携带协议版本、deadline 和操作对应的 ID。Router 按 `(request_id, attempt_id, token_index)` 处理输出，T1 的索引为 1，Decode 事件从 2 开始；流式和非流式响应共用同一份增量文本状态。

**提交结果的有效期。** `committed_ref` 包含目标 executor_id、executor_epoch、cache_id、所有权 version，以及提交时的 seq_len。相同 transfer_id 重复提交时校验 import_id 和绑定的请求，参数冲突即拒绝。提交记录至少保存至本次重试截止时间，活动期间继续保留。查询只读取记录。即使还能查到提交结果，已取消、释放或过期的 Cache 仍由目标端拒绝访问。

**Decode 重复提交。** 目标 Executor 按 `(request_id, attempt_id)` 建立运行记录，绑定已提交的 `(executor_id, executor_epoch, cache_id, version)` 和首个输入 T1、生成参数。首次提交在同一临界区内校验授权、登记运行记录并向本地队列发布一个任务；只有该任务可写入 Cache。相同提交遇到活动记录时以 gRPC `ALREADY_EXISTS` 结束重复调用，附 `already_started` 与当前状态。若已终止，返回记录中的终态；若绑定内容不同，拒绝冲突提交。任何重复提交均不再排队。取消和完成后保留终态记录至重试窗口结束，过期 RPC 按 deadline 或失效引用拒绝。

重复调用的返回不影响仍在传输的原始流。如果原始流已经丢失且请求尚未完成，V0.1 允许 Controller 取消原 attempt、报告流错误并回收 Cache。这样无需为 V0.1 实现 token 重放。

### 5.4 Executor 和 Connector 接口（伪代码）

```python
class Executor(Protocol):
    async def prefill(self, req: PrefillRequest) -> PrefillResult: ...
    def decode(self, req: DecodeRequest) -> AsyncIterator[TokenEvent]: ...
    async def reserve(self, req: ReserveRequest) -> Reservation: ...
    async def release_reservation(self, reservation_id: str) -> None: ...
    async def release(self, ref: CacheRef) -> None: ...
    async def cancel(self, request_id: str, attempt_id: str) -> None: ...

class KVConnector(Protocol):
    async def handoff(self, src: CacheRef, dst: ExecutorDescriptor,
                      transfer_id: str, reservation: Reservation | None) -> CacheRef: ...
    async def abort(self, transfer_id: str) -> None: ...
    async def query(self, transfer_id: str, destination_epoch: str) -> TransferResult: ...
```

`LocalExecutor` 直接调用 Runtime，`RemoteExecutorClient` 代理 RPC，二者实现同一契约。RPC 客户端和 GPU 计算后端是不同层，不应混在单一继承树中。V1 仅实现 SingleDeviceRuntime；未来 `TensorParallelRuntime` 等通过独立 Backend/DeviceGroup 接口实现。

## 6. 模型执行与单份权重

### 6.1 基础实现

- 每个 Hybrid Executor 启动时通过 Hugging Face 加载一次模型，`eval()`、`torch.inference_mode()`，权重只读。Pin 模型 revision、tokenizer、模型 config、dtype、PyTorch 与 Transformers 版本。
- Prefill 和 Decode 调用同一个 ModelExecutor，但 Cache 必须按请求隔离，不能使用全局可变 `past_key_values`。初期使用 `DynamicCache` 或后端适配器，明确 cache_position、position_ids、attention_mask。避免计算整段 Prompt 的巨大 vocabulary logits（后端支持时只取最后位置 logits）。
- GPU Runtime 采用单一所有者与专用执行线程/循环；asyncio/gRPC 负责 IO，阻塞 Forward 不在网络事件循环执行。初期一个 GPU step 同时只由 Local Scheduler 提交，CUDA/HIP 异步完成用 event 管理，避免把 CPU enqueue 完成误当成 GPU 完成。
- 模型运行与 API 解耦，SSE 不直接占 GPU execution lock；客户端过慢时采用有界缓冲和取消/背压。

```python
# 示例伪代码：实际依赖所固定的 Transformers 版本
class SingleDeviceRuntime:
    def __init__(self, model, cache_manager):
        self.model = model            # 单一常驻模型实例
        self.cache_manager = cache_manager

    @torch.inference_mode()
    def prefill(self, ids):
        out = self.model(input_ids=ids, use_cache=True)
        token = out.logits[:, -1, :].argmax(-1, keepdim=True)
        ref = self.cache_manager.store(out.past_key_values, ids.shape[1])
        return ref, token

    @torch.inference_mode()
    def step(self, token, ref):
        cache = self.cache_manager.get_authorized(ref)
        n = cache.seq_len
        out = self.model(input_ids=token, past_key_values=cache.data,
                         attention_mask=make_mask(n + 1),
                         cache_position=make_position(n), use_cache=True)
        self.cache_manager.update(ref, out.past_key_values, n + 1)
        return out.logits[:, -1, :].argmax(-1, keepdim=True)
```

该示例针对 batch=1、无 padding 的模型计算层。M1 根据锁定的 Transformers 版本实现 mask、position 和 Cache adapter，并按以下条件生成 HF 贪心对照。

- 从同一模型 revision 加载 tokenizer、chat template 和 `generation_config.json`。引擎和 HF 使用同一批已模板化的 `input_ids`、attention mask、dtype、设备和 `max_new_tokens`，避免模板二次添加特殊 token。
- 对照从全新的 `GenerationConfig` 开始，显式设 `do_sample=False`、`num_beams=1`、`repetition_penalty=1.0`，复制固定 revision 的完整 `eos_token_id` 集合及 pad/bos ID。禁用会改变 raw-logit argmax 的约束（例如强制 token、最小生成长度或自定义 logits processor）。两侧均取最后位置 raw logits 的 argmax。
- Qwen2.5-0.5B-Instruct 公布的配置启用了采样，重复惩罚为 1.1，EOS ID 包含 151645 和 151643。模型 revision 变更时重新读取配置。每次对照保留最终生效的生成配置、输入 ID、生成 ID、逐步 raw logits 误差及容差。[模型的生成配置](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/raw/main/generation_config.json)

### 6.2 内存与性能预算

普通 dense GQA 模型 BF16/FP16 权重近似为 `参数量 × 2 bytes`。以名义参数量计算：7B 约 14 GB；32B 约 64 GB；双副本分别约 28 GB、128 GB（十进制）。实际权重、激活、allocator 保留、工作区及临时加载峰值另计。

全注意力 KV Cache 理论容量：

`KV_bytes = 2 × num_layers × num_kv_heads × head_dim × seq_len × batch × bytes_per_element`

Qwen2.5-7B 例：28 层、4 个 KV heads、head_dim=128、BF16，每 token 56 KiB（以模型配置为准）。

| Context | 单请求 KV | 2 GB/s 理想传输时间 | Shared Handle 模式 |
|---:|---:|---:|---|
| 1,024 | 56 MiB | 29.4 ms | 不移动 KV Tensor |
| 4,096 | 224 MiB | 117.4 ms | 同上 |
| 8,192 | 448 MiB | 234.9 ms | 同上 |
| 32,768 | 1.75 GiB | 939.5 ms | 同上 |

带宽是示例假设，不是该笔记本实测；实际传输增加 export/import、同步、网络及临时副本开销。Handle 交接是元数据操作，不等于零延迟，也不意味着 Decode 不再读取 KV。

**T2 物理设备预算。** 在 M0 按 `(host_id, physical_device_id)` 记录单块 GPU 在该部署环境可给推理使用的预算 `B`。UMA 主机先为操作系统、桌面和其他进程留出空间。T2 中 P、D 使用同一个 `B`；同一物理页只计一次。离散显存与独立主机内存应分别验算。

| 启动时确定的字节数 | 计算口径 |
|---|---|
| `F` | 两个 Executor 的权重副本、Runtime context、工作区、DynamicCache 扩容时的临时峰值及 allocator 余量 |
| `QP`、`QD` | P 和 D 各自可预留的 KV 上限；传输期间源 KV 与目标 KV 同时占用配额 |
| `S` | 全部在途传输共用的 staging 上限，计入源、目标两端缓冲区；UMA 上的 host staging 也占用 `B` |

启动时必须满足 `F + QP + QD + S <= B`。每个 Executor 在本地原子检查 `已用 KV + 尚未兑现的预留 + 本次申请 <= 本端配额`，预留兑现为分配时从预留余额扣除。调度器按源、目标、staging 的固定顺序取得所需额度，部分失败则撤销已取得的额度后排队或拒绝。Prefill 前完成所需预留；首 token 结束、取消和失败都走同一回收路径。V0.1 的单实例 Scheduler 为同一物理设备维护一份 staging 预留账本，按 transfer_id 扣还；两端缓冲相关的 GPU event 和 I/O 均结束后再归还。进程上报的即时空闲内存只用于观测。Shared 模式只计一份权重和一份 KV，Handle 交接沿用同一分配。

长度准入在实际套用 chat template 后计算。令 `N` 为模型收到的 prompt token 数，`L` 为请求允许生成的最大 token 数。要求 `N + L <= max_model_len` 且 `1 <= L <= max_new_tokens`。V0.1 可按该总长度保守预留 KV；若已知 `L=1`，只申请源端 Prefill 所需资源。

主要瓶颈：低 batch Decode 受权重读取与 KV 访问影响；长 Prompt Prefill 受算力/Attention 开销影响，两者共享 GPU 仍竞争带宽和计算资源。共享权重解决容量重复，不自动提高有效带宽。理论 `BW / weight_bytes` 仅可作为低 batch dense 模型近似带宽上限，不能代替实测，也不适用于所有 MoE 或缓存复用情况。

### 6.3 从 HF 模型适配器到自研 Transformer（可选进阶路线）

为了保证独立开发的深度，模型执行接口应只暴露 logits、Cache 和必要的输入元数据，不向 Scheduler 泄露 HF 的具体 Cache 类型。首版在 adapter 内部使用 DynamicCache；后续可新增自研 `QwenBackend`。

1. 读取固定 revision 的 config 和 safetensors 权重；先支持一种普通 GQA 模型。
2. 用 PyTorch 实现 Embedding、RMSNorm、Q/K/V 投影、RoPE、GQA、SDPA、MLP/SwiGLU、残差和 LM Head；处理权重 tying、偏置和模型特定配置。
3. 自己管理逐层 K/V Tensor 与 position、mask，分别验证多 token Prefill 和单 token Decode。
4. 与固定版本 HF 逐层 hidden states、最终 logits 和 greedy token 对照；对 BF16 容差及近似并列 logits 明确记录。
5. 对照完成后通过同一后端接口接入原有 Executor、Scheduler 和 Connector；只在性能分析证明必要时才替换 SDPA 或 GEMM Kernel。

这条路线不是 V0.1 必须项；避免同时调试模型数值、网络协议和 GPU 设备注入。它也不要求自己训练模型或自己实现 GPU 编译器。

## 7. KV Cache 数据面

### 7.1 Connector 选择

| 条件 | 首选 | 说明 |
|---|---|---|
| 同一个 Executor epoch | HandleConnector | 原子逻辑所有权交接，无 Tensor copy |
| 不同 Executor，V1 通用 | TCPConnector | 可测试同机/跨主机，兼容性基线 |
| 同主机且共享内存命名空间可达 | SHMConnector | 省网络路径，可能仍需 CPU/GPU copy |
| 同 GPU、跨进程且经能力验证 | HIPIPCConnector | 可探索映射同一 GPU allocation；需生命周期和同步 |
| 同主机不同 GPU | P2PConnector | 检查 peer access 与实际互联，否则 TCP/host staging |
| 跨主机高速互联 | RDMA/NIXL/MoRIIO 等适配器 | 后续验证设备、协议与部署支持 |

选择时校验模型/布局、可达性、权限、传输容量与双方能力。失败回退必须在旧 attempt 明确中止后启动新 attempt，避免重复拥有可写 Cache。V1 不需要 HIP IPC。UMA 不保证跨进程 PyTorch GPU Tensor 共享或 `mmap` 后不复制；HIP IPC 能力需实际验证。

### 7.2 TCP Wire Protocol v1

控制面协商传输任务，数据面使用专用长连接或连接池，长度前缀+版本化 metadata+分块二进制 Tensor payload。定义网络字节序、dtype 枚举、tensor payload 字节序（V1 little-endian）、layout、offset、length、chunk sequence、total size、校验值。限制最大 header/帧/传输大小，校验整数溢出、shape 与实际 bytes、偏移不重叠、模型匹配，禁止 Pickle/任意对象反序列化。

```text
[magic/version][header_len][payload_len][metadata]
[chunk_index][chunk_len][chunk_crc32c][raw bytes] ...
[final_digest / end-of-transfer]
```

BF16 通过连续 Tensor 的 `uint8` 视图保存原始字节；不能假设 NumPy 可直接处理 BF16。接收端先校验再还原 dtype/shape 并导入后端 Cache。V1 将每层 K/V 以明确的 BHSD 布局顺序传输，非连续 Tensor 先 canonicalize；后续引入 block streaming。传输工作在线程/异步 IO 中执行，必要时以 event 等待源 GPU 写入结束。

```text
GPU source -> host staging -> TCP -> host staging -> GPU target
```

将 export、wire transfer、import、ACK 分别计时；限制同时在途传输数和 staging buffer 容量。初期可逐层传输，避免额外复制整个 Cache。

### 7.3 Cache Manager 演进

V1：连续 per-request DynamicCache；操作 `reserve/allocate/get/seal/pin/export/import/commit/release`。  
V2：固定 token 数 Block、BlockTable、free list、引用计数、watermark、可选 prefix reuse/COW。  
V3：真正的 PagedAttention Kernel，按 BlockTable 直接访问非连续 Cache。仅用 gather 将分页数据恢复为连续 Tensor 并调用 SDPA 不属于真正的 PagedAttention。  
V4：跨 Executor block streaming、量化 KV、layout conversion / resharding，按正确性与实测收益启用。

## 8. 调度器设计

### 8.1 Global Scheduler：请求级

1. 用实际模板化 token 数检查请求长度和生成上限（第 6.2 节）。越界在模型执行前返回参数错误。
2. 按角色、就绪状态、模型指纹、布局和可达性选择 Executor。生成上限为 1 时仅需选择 Prefill Executor。
3. 按物理设备和两端固定配额取得本请求所需预留。资源不足时先撤销部分预留，再排队或拒绝。
4. 提交 Prefill，按第 4.1 节处理 T1。还需生成时使用已提交的 Decode 引用提交一次流式任务，并按第 5.3 节处理重复请求。
5. 记录队列、传输及输出延迟，终态回收。单机 V1 可采用 FCFS。

`cost(e) = predicted_queue_ms + predicted_transfer_ms + predicted_execution_ms + SLO_penalty_ms`

硬性约束在评分之前检查。队列长度不等于工作量，优先估计待处理 tokens 和实际吞吐；迁移 Cache 时加入 export/import、带宽竞争、目标端资源成本。Global Scheduler 不进入每一步 token 执行循环。

### 8.2 Local Scheduler：GPU 级

初期有两个有界队列：prefill_queue 和 decode_queue。GPU 执行循环每轮取一个任务，先实现 FCFS 和带公平性的 Decode 优先；限制连续 Decode 轮数或设置 Prefill 等待上限，避免饥饿。之后增加 token budget、Chunked Prefill、Continuous Batching、Mixed Batching。

```text
loop:
    reap completed GPU events and cancelled requests
    admit tasks within token/cache budgets
    choose decode steps + optional prefill chunk under latency policy
    execute a supported batch using the same weights
    update caches / sample tokens / stream events
    free finished requests after completion events
```

Chunked Prefill 是将单个 Prompt 分段累积 Cache，不能对每个 chunk 独立重置位置或采样 T1。Continuous Batching 在 token 边界动态加入或移出请求。Mixed Batching 需要正确的变长序列、mask、位置与 Cache layout，不是简单拼接输入张量；首版先交替执行，再开发支持混合的后端。

## 9. 部署、配置和迁移

### 9.1 默认：K3d 两节点与四节点实验

默认 1 server + 1 GPU agent；Router/Global Scheduler/P/D Controller 部署为 CPU Pod，GPU Executor 只部署在 gpu agent。四节点实验 1 server + 3 agents，P/D/G 各自一个 agent，用于观察网络和服务发现；两者保持同样的组件 API。

```bash
# 创建逻辑节点，不自动注入 GPU
k3d cluster create mini-pd-engine --servers 1 --agents 1
kubectl label node k3d-mini-pd-engine-agent-0 mini-pd-engine.io/role=gpu
kubectl label node k3d-mini-pd-engine-server-0 mini-pd-engine.io/role=control
```

若初期 K3d GPU passthrough 失败，保留 Executor 在 host 或普通 Docker，K3d CPU 组件通过已验证的 host endpoint 访问；这是临时实验拓扑，不算完成全部 K3d 部署验收。GPU 注入有 Host -> k3d node 容器 -> Pod 两层；需确认设备节点、设备权限/cgroup、安全配置以及 runtime。不能仅凭 Pod hostPath 断言可用。只有 Executor Pod 应请求物理 GPU；避免将同一 GPU 在多个虚拟节点上重复上报为独立资源。

### 9.2 环境验收门禁

根据 AMD 官方 Ryzen Linux 支持矩阵选择配套 OS/kernel/ROCm/PyTorch 版本，并记录镜像 digest。当前具体版本及内存容量未知，不预设某个镜像一定兼容。

```bash
rocminfo
ls -l /dev/kfd /dev/dri/
# 普通 Docker 验证；替换为实际验证过的镜像及 render 节点
docker run --rm --device=/dev/kfd --device=/dev/dri/renderD128 \
  YOUR_ROCM_IMAGE python -c 'import torch; assert torch.version.hip; assert torch.cuda.is_available(); a=torch.randn(256,256,device="cuda"); b=a@a; torch.cuda.synchronize(); print(b.shape)'
```

按实际 render 设备路径、用户组及官方 runtime 安全要求调整。GPU Pod readiness 必须包含：GPU 可见、模型加载、Forward smoke test、容量报告、注册成功。liveness 不执行长推理；readiness 与 liveness 分开。开发排错时若使用 privileged 容器，应限制在可信本地实验并在最终部署去除或收敛到最小权限。

### 9.3 统一配置规范（建议，不是当前已实现格式）

```yaml
# values-single-gpu.yaml / runtime config
model:
  id: Qwen/Qwen2.5-0.5B-Instruct
  revision: PINNED_COMMIT
  dtype: bfloat16
  max_model_len: 4096
executors:
  - id: executor-0
    role: hybrid
    backend: rocm
    devices: [0]
    tensor_parallel_size: 1
routing:
  prefill: [executor-0]
  decode: [executor-0]
  policy: fcfs
kv_transfer:
  connector: auto
  allowed: [handle, tcp]
scheduler:
  max_num_seqs: 4
  max_new_tokens: 128
  policy: fair_decode_priority
```

T2 在单 GPU 上运行两个进程时，按稳定物理设备标识配置一组配额。下例仅用于演示校验算式和准入测试，单位均为 MiB。正式运行应填入 M0 测量值，并把两个 Executor ID 绑定到同一设备。

```yaml
# values-t2-budget.yaml（T2 配置片段，示例数值）
physical_device_budgets:
  - host_id: host-0
    physical_device_id: GPU_TEST_DEVICE
    budget_mib: 8192
    fixed_and_margin_mib: 4096
    kv_quota_mib:
      executor-p0: 1536
      executor-d0: 2048
    shared_staging_limit_mib: 512
```

此例满足 `4096 + 1536 + 2048 + 512 = 8192`。启动时拒绝总额超限的配置。运行时每个请求仍须取得本端 KV 预留和所需 staging 额度，每个传输窗口释放缓冲后才可复用该额度。

```yaml
# values-dual-gpu.yaml (在真实双 GPU 设备分配完成后使用)
executors:
  - id: executor-p0
    role: prefill
    backend: rocm
    devices: [0]
    tensor_parallel_size: 1
  - id: executor-d0
    role: decode
    backend: rocm
    devices: [0]
    tensor_parallel_size: 1
routing:
  prefill: [executor-p0]
  decode: [executor-d0]
  policy: topology_aware
kv_transfer:
  connector: auto
  allowed: [tcp, p2p]
```

这里两个 Executor 的 devices:[0] 表示各自 Pod 中分配的本地 GPU 编号；Helm/K8s 设备插件必须确保真实独占不同物理 GPU，Registry 记录稳定物理标识。在宿主机直接多进程运行时，可以分别用不同 device ordinal/visibility 配置。T2 模拟则显式共享同一设备，不误报资源。

Helm chart 包含 API、Scheduler、P/D Controller、Executor 的 deployment/service、node affinity、GPU 资源声明、模型 volume、health probe、NetworkPolicy、metrics endpoint。版本控制：模型 revision、镜像 digest、配置 schema、协议版本。将来的真实 K8s 根据设备插件/CDI、存储和网络能力替换 Values 与后端；无需强依赖 K3d 特有机制。K3d 与 Helm 只在 M5 引入，首版 CLI 不依赖任何容器环境。

### 9.4 多 GPU 的迁移顺序

- T1 -> T2：启用 TCP、增加小模型 Executor；验证真正的数据传输、失败回收、目标无需 Prefill。
- T2 -> T3：将 P/D Executor 分配到不同 GPU；先复用 TCP，不以 P2P/RDMA 为上线条件。测量物理 GPU 资源隔离与 SLO。
- T3 -> T4：增加 P/D replicas、Registry、拓扑调度与独立扩缩容。先 drain 在途请求再缩容，不默认迁移活动 Decode。
- T4 -> T5：实现 TP 后端（ROCm 上可研究 RCCL），先相同 TP/layout 的 KV 分片传输，再实现不同 TP size 的 resharding；不能仅靠 YAML 自动获得 TP 能力。

## 10. 建议项目目录（演进后的目标，不是首版脚手架）

```text
mini-pd-engine/
├── pyproject.toml
├── README.md
├── src/mini_pd_engine/
│   ├── api/              # OpenAI-compatible REST/SSE, tokenizer
│   ├── protocol/         # RPC schema, CacheRef, transfer metadata
│   ├── scheduler/        # global, local, admission, policies
│   ├── controller/       # prefill / decode orchestration
│   ├── topology/         # registry, resource/topology manager
│   ├── executor/         # runtime, local/remote clients
│   ├── backend/          # HF/PyTorch adapter; future self-built model
│   ├── cache/            # local manager, directory, layout, allocator
│   ├── transport/        # handle, TCP; later SHM/IPC/P2P
│   └── observability/    # logs, tracing, metrics
├── deploy/
│   ├── docker/
│   └── helm/mini-pd-engine/
├── benchmarks/
├── tests/
└── docs/
```

以上目录从空仓库逐步生成，不存在旧模块审查、接口兼容、代码迁移或重构任务。M1 采用第 0 节的最小结构；M2 增加 Cache/Executor/Scheduler；M3 才增加 RPC、Controller 与 Registry；M4 增加 TCP 数据面；M5 增加部署文件。初期各组件可以通过直接函数调用运行，网络适配器不应进入模型计算代码。

## 11. 开发里程碑与验收门禁

| 阶段 | 实施内容 | 必须交付 / 验收 |
|---|---|---|
| M-1 新仓库 | Git 初始化、src-layout、CLI 骨架、测试框架、设计文档 | 与任何旧仓库无代码依赖；可以独立安装本地包并执行测试 |
| M0 环境 | ROCm/PyTorch、模型 revision、host/Docker GPU smoke | `torch.cuda.is_available()` 为真，HIP 后端确认，真实矩阵运算及 0.5B forward 成功；记录 GPU/内存/版本 |
| M1 基准 | 单进程 Prefill/Decode、Greedy、DynamicCache | 按第 6.1 节保存生效配置；逐步 token ID 与 HF 一致，logits 在记录的容差内；两种 EOS 与长度上限均正确 |
| M2 Shared Runtime | 单份权重、LocalScheduler、KVRef、Handle、终态 | 模型加载一次；首 token 结束时直接完成；继续生成时 Handle 交接后旧引用失效，网络 KV 字节为 0 |
| M3 Remote Runtime | gRPC、Controller、Registry、流式 Decode | 本地与 Remote API 输出一致；重复提交同一 attempt 仅启动一次 Decode，取消后旧提交无法重新启动 |
| M4 TCP 真传输 | 双 Executor、Codec、物理设备预算、Prepare/Commit/Query | 目标端 Prompt Forward 为 0；KV 原始字节和 Decode 输出对照通过；丢失 Commit ACK 后能取回目标引用并生成 T2；并发配额与回收通过第 12.1 节用例 |
| M5 K3d | Docker 镜像、双/四节点 Helm、GPU readiness | 仅 GPU Executor 使用物理 GPU（Shared 模式）；跨 Pod SSE 与健康检查通过；T2 TCP 实验可在独立进程或 Pod 执行 |
| M6 性能 | 多请求、token budget、Chunked Prefill | 按第 12.2 节的合法负载测量 TTFT/ITL/吞吐/峰值内存，另报越界拒绝；验证公平性、取消、背压与持续稳定性 |
| M7 Paged Cache | Block allocator、Block table、block transfer | 随机分配/释放测试无泄露、所有权一致；对照连续 Cache 输出正确；注明尚未实现直接 PagedAttention 时的限制 |
| M8 高级 | P2P/HIP IPC/TP/RDMA 等 | 每项单独 capability test；获得相应硬件后再验证跨设备行为与实测收益 |

建议 M-1–M5 作为首个架构交付，M6–M7 作为性能版，M8 作为探索版。不设未经实测的 tok/s 承诺。可按约 12 周安排（M0–M1 两周、M2–M3 三周、M4 两周、M5 两周、M6 三周；M7/M8另排），仅是工作分解建议，非工期保证。

## 12. 测试与 Benchmark

### 12.1 正确性与故障用例

- 同样模型、tokenizer、revision、dtype、输入、mask、生成配置下，固定 prompts 的 greedy token 序列与参考实现对比；对数值误差记录绝对/相对误差，容忍度依据 dtype/后端实测，不声称跨 GPU 或不同 Kernel bitwise 一致。接近 logits 并列时分析数值敏感性，不掩盖差异。
- Cache codec roundtrip：各层 K/V shape/dtype/bytes、位置、模型指纹、序列长度保持一致；坏帧、越界 offset、layout mismatch、重复 chunk 拒绝。
- M2 测量模型实例/存储分配数；M4 通过 instrumentation 断言目标端没有 Prompt Forward。
- 注入 RPC 超时、ACK 丢失、断网、重复 Commit、旧 epoch、目标 OOM/空间不足、源/目标重启、取消、客户端慢读；验证终态与资源释放。
- 稳定性：建议 1,000 个串行/混合请求的压力回归，终止后 active requests/cache allocations 回到基线。PyTorch allocator reserved memory 可能保持高位，应区别 active allocation 与 allocator caching。

| 阶段 | 输入或故障注入 | 验收断言 |
|---|---|---|
| M1 | 固定 prompt、revision 和第 6.1 节的配置；另在单步测试中分别指定两个 EOS 为最高分 token | 端到端贪心 token ID 一致；两个 EOS 均以 `stop` 结束；固定 logits 用例中，重复出现的 token 仍按 raw argmax 选取 |
| M2 / M4 | 分别令 T1 为 EOS、完整 stop 字符串或普通 token 且 `max_tokens=1`；覆盖两种首 token 输出策略 | 返回一次终态；EOS 无可见文本，stop 仅保留匹配前文本，普通 token 只输出一次并返回 `length`；交接数、TCP KV 字节数、Decode Forward 数均为 0，源 Cache 和已有目标预留回到基线 |
| M3 | Executor 已登记任务且 T1 已完成首次 Decode Forward 时，丢弃原响应，用同一 attempt 再次提交；完成或取消后再发一次旧调用 | 重复调用返回活动状态或终态，队列只发布过一个任务，位置 N 的 T1 只消费一次；原流丢失时客户端收到显式错误，资源最终释放 |
| M4 | 目标已提交，丢弃 Commit ACK；查询同一 transfer_id，重复 Commit，再用取回的引用重复提交 Decode | 两次返回相同目标引用（含 epoch/version）；源只释放一次，Decode 仅在目标上消费 T1 一次且 T2 与参考一致；另将目标重启后验证旧引用被拒绝 |
| M4 | 用第 9.3 节示例预算保持请求 A 在传输中，令 A、B 各需 P、D 各 1024 MiB KV，再并发提交 B | P 的 1536 MiB 配额只够一个请求，B 在 Prefill 前排队或拒绝。另令 D 或 staging 不足，验证先取得的配额全部撤销；A 结束后 B 可重新准入 |
| M3 / M6 | 模板化长度分别为 3968、3969、4096，生成上限均为 128，部署上限为 4096，并保证资源充足 | 首组通过长度准入；后两组在分配 KV 和运行模型之前返回参数错误。分别记录合法负载结果与越界测试结果 |

### 12.2 性能对照组

| ID | 配置 | 研究问题 |
|---|---|---|
| E0 | 原生 HF 自回归或单进程自研基线 | 单机参考成本（两种基线分别记录） |
| E1 | 单 GPU Shared Executor（本地） | 逻辑交接成本、单权重 |
| E2 | 单 GPU Shared Executor（gRPC） | 控制面 RPC 与调度开销 |
| E3 | 同 GPU 双 Executor + TCP | 权重重复与真实 KV 传输成本 |
| E4 | Shared Executor + K3d | 容器/Service/跨节点控制面成本 |
| E5 | 双 Executor + K3d TCP | K3d 数据面额外开销，设备注入允许时 |
| E6 | 真双 GPU 1P1D + TCP / P2P | 物理 PD 并行与传输权衡（未来） |
| E7 | Shared / 双 Executor + SHM 或 HIP IPC | 优化 Connector 的收益（能力支持时） |

固定模型 revision、精度、输入 token ID、生成上限、首 token 输出策略、SLO 与负载分布。先 warmup，另列 cold start。0.5B 的默认部署使用 `max_model_len=4096`，表中 prompt 长度均包含 chat template 及特殊 token。运行前保存实际 `input_ids` 长度；记录实际生成长度和 EOS 提前结束的样本。

| 默认上限 4096 下的用例 | 模板化 prompt tokens | 生成上限 | 预期 | 并发 |
|---|---:|---:|---|---|
| 常规负载 | 128 / 512 / 1024 | 32 / 128 | 进入性能测量 | 1 / 2 / 4 |
| 长上下文边界 | 3968 | 128 | 合计 4096，允许执行 | 1 / 2 / 4 |
| 边界加一 | 3969 | 128 | 合计 4097，预期拒绝 | 1 |
| 超长输入加输出 | 4096 | 128 | 合计 4224，预期拒绝 | 1 |

越界用例单独统计，排除在成功吞吐和延迟分位数之外。如需测量 4096 输入加 128 输出，使用单独记录的 `max_model_len=4224` 配置，先确认模型与内存预算。后续按容量扩展至 1.5B/3B/7B、8K 或更长上下文及并发 8/16。固定到达过程的种子与到达率，分别测量开放环与封闭环负载，每组多轮报告 p50/p95/p99、吞吐和异常率。

### 12.3 指标与追踪

| 指标 | 定义 |
|---|---|
| TTFT | 从发出请求到客户端收到首个非空文本增量，含排队与首 token 输出策略；全程无可见文本的请求只记录完成延迟，另报样本数 |
| ITL | 相邻输出 Token 到达客户端的时间间隔，单列 T1→T2 |
| TPOT | (last_token_time-first_token_time)/(output_tokens-1)，单 token 请求不计算 |
| Goodput | 在预先定义 TTFT/TPOT/ITL SLO 内完成的请求数/秒 |
| Throughput | 输出 tokens/s、requests/s，注明统计窗口与分母 |
| Cache transfer | export / wire / import / commit 延迟和实际 payload bytes、有效带宽 |
| Memory | 按物理设备汇总固定开销、两端 KV 已用量与未兑现预留、两端 staging 实际峰值及 UMA 总量；同时记录每端配额拒绝次数 |
| Scheduler | P/D queue wait、batch size、chunk size、cache reservations、拒绝率 |
| Reliability | errors、cancel、deadline、orphan caches、invalid refs、retries |

GPU 时间用 events 或明确同步测量，CPU/网络用 monotonic clock；跨主机单向时间需同步时钟或避免直接减不同主机时间戳。Prometheus 标签保持有限基数，request_id 等放日志或 tracing，不放 metric labels。每次运行保留机器配置、软件版本、模型 revision、测试参数与原始结果。

## 13. 风险和应对

| 风险 | 应对 | 剩余限制 |
|---|---|---|
| ROCm/APU 支持差异 | 官方矩阵 + 最小真实 Forward 测试，固定配套版本 | 不保证 IPC/P2P/所有精度可用 |
| K3d GPU 注入不通 | Host -> Docker -> Node -> Pod 分层验证，host Executor 临时回退 | 需在本机实测；不将 privileged 当生产配置 |
| UMA 内存压力 | 单份权重、Cache admission、限制 staging，记录系统内存 | 仍与 CPU、GPU、显示及系统进程竞争 |
| 长 Prefill 干扰 Decode | Chunked Prefill、fair queue、token budget | 单 GPU 无法提供独立硬件隔离 |
| 网络与 RPC 过载 | token streaming、独立数据面、有界队列与 deadline | TCP 非零拷贝，仍有带宽成本 |
| Cache 生命周期错误 | epoch/version、pin、幂等 commit、lease、fault tests | V1 不保证任意故障下无损恢复 |
| Executor 单点 | readiness/liveness、失败上报、重启与 orphan cleanup | Shared 模式崩溃丢失活动 Cache |
| 多 GPU 布局不兼容 | 模型/布局校验、先同 TP 再 resharding | TP/PP/EP 本身仍需开发 |
| 过度架构 | 以 M0–M5 为 MVP，优先真实工作路径 | 不提前引入 Ray、Redis、NCCL/RCCL、复杂 HA |
| 数据泄露/资源滥用 | API 限长/并发、认证、NetworkPolicy，可信内部通信；不记录原始 prompt/KV | 生产跨租户隔离与 TLS/mTLS 需专门建设 |

## 14. 后续研究：HIP IPC 和共享权重

将此方向独立为实验分支，不阻塞主线：两个进程共享一个 `hipMalloc` allocation；验证对同一物理 allocation 的 kernel 读取、同步与生命周期；包装成 Tensor/Linear 权重；测试整个模型及 Docker/K3d 边界；最后研究 KV IPC 交接。Owner 在所有 importer 关闭映射前不能释放；进程间同步、指针映射、Allocator、Tensor storage 生命周期必须明确。当前 Radeon 8060S 的具体 IPC 支持没有在用户设备上验证，不应承诺实现成功。

即使未来 IPC 可用，单 GPU 双 Executor 仍共享同一个 GPU 的算力和带宽，并可能有两套 Runtime context。默认运行模式继续选择 Shared Executor，IPC 只在有测量收益或研究价值时启用。

## 15. 参考资料

以下公开资料用于确认概念和 API 边界；本设计中的接口、配置、状态机、分阶段目标是建议设计，不是这些项目的现成代码。

1. AMD Ryzen Linux ROCm 支持矩阵：https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/compatibility/compatibilityryz/native_linux/native_linux_compatibility.html
2. AMD ROCm Docker 设备访问：https://rocm.docs.amd.com/en/latest/install/docker-containers.html
3. AMD HIP IPC / Device Management：https://rocm.docs.amd.com/projects/HIP/en/latest/doxygen/html/group___device.html
4. Hugging Face Transformers Cache 说明（版本示例）：https://huggingface.co/docs/transformers/v4.57.0/cache_explanation
5. Qwen2.5-7B-Instruct 模型配置：https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/blob/main/config.json
6. vLLM Disaggregated Prefilling：https://docs.vllm.ai/en/stable/features/disagg_prefill/
7. vLLM KV Transfer 代码目录：https://github.com/vllm-project/vllm/tree/main/vllm/distributed/kv_transfer
8. DistServe（OSDI 2024）：https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin
9. Sarathi-Serve：https://arxiv.org/abs/2403.02310
10. PagedAttention：https://arxiv.org/abs/2309.06180
11. K3d node create：https://k3d.io/stable/usage/commands/k3d_node_create/
12. Mooncake：https://github.com/kvcache-ai/Mooncake
13. NVIDIA Dynamo：https://github.com/ai-dynamo/dynamo

## 16. 最终交付标准

完整架构 MVP（V0.1）必须同时交付两条可复现路径；V0.0.1 仅要求单进程正确性，不要求一次完成全部架构：

1. `Shared Executor Mode`：单 GPU 保有一份常驻权重；首 token 已结束时直接返回。需要继续生成时，P/D 阶段通过 Handle 交接，同一 attempt 只有一个 Decode 循环。
2. `Distributed PD Mode`：用同一物理设备预算约束两个独立 Executor 进程。小模型真实传输 KV Tensor，目标端使用已提交的目标引用继续生成。以第 12.1 节的组合故障用例验收 ACK 恢复、重复提交和最终回收。

只有第二条路径完成，才说明 KV 数据面已经为多 GPU 迁移建立了基础；真正多 GPU 的并行、TP、P2P/RDMA 和性能收益必须在获得相应硬件后另行验收。成功的标准不是把软件拆成更多 Pod，而是让拓扑变化不破坏模型正确性、调度与 Cache 协议，并以可测量的数据说明每种拓扑的成本。
