# InferRoute

基于 **Go** 与 **Kubernetes** 的大模型推理智能网关与自适应路由系统（OpenAI Compatible SSE Gateway）。

聚焦大模型推理数据面核心工程难题：**在低侵入、无法实时获取后端推理引擎完整显存状态的条件下，如何低成本预测前缀缓存复用收益，并在缓存亲和与热点排队过载之间实现动态权衡。**

---

## 核心架构

```text
Client / OpenAI SDK (HTTP / SSE)
              │
              ▼
┌─────────────────────────────────────────┐
│          InferRoute Gateway             │
│  · OpenAI SSE 即时 Flush 零攒包流式代理  │
│  · 建连/首包拆段超时 + 连接池复用        │
│  · Context 级联取消 + 独立 pprof 端口   │
└──────────────────┬──────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────┐
│             Routing Engine              │
│  rr | least-load | prefix-aware | hybrid│
│  · 阶段1：硬性过载保护（溢出 / 429 熔断）│
│  · 阶段2：软评分（负载代价 - 缓存收益） │
│  · 原子在途预占 max(Running, Inflight)  │
└──────────┬──────────────────┬───────────┘
           │                  │
     ┌─────▼─────┐      ┌─────▼─────┐
     │ vLLM Pod A│ ...  │ vLLM Pod N│
     └─────▲─────┘      └─────▲─────┘
           │  /metrics        │
┌──────────┴──────────────────┴───────────┐
│              Cluster State              │
│  · client-go EndpointSlice Informer     │
│  · Prometheus /metrics 并发采集 & 降权  │
│  · Per-Pod 链式分块哈希 + LRU/TTL 索引  │
└─────────────────────────────────────────┘
```

---

## 核心特性

- **高可靠 OpenAI 兼容 SSE 流式代理**（`internal/gateway`）
  - `FlushInterval: -1` 即时刷盘零攒包、`sync.Pool` 32KB 缓冲复用、共享连接池、禁用透明压缩。
  - 拆段超时控制（建连 + `ResponseHeaderTimeout`），严禁短全局超时误杀长流式生成。
  - 前端断连通过 `r.Context()` 级联取消上游推理并靠 `defer` 幂等归还在途预占计数。
- **白盒动态服务发现与最小权限 RBAC**（`internal/discovery`、`deploy/k8s/`）
  - 基于 `client-go` 监听目标 Service 的 `EndpointSlice`，自动过滤 `Ready=false` / `Terminating=true`。
  - 热路径采用 `atomic.Pointer` 无锁读取不可变实例快照；Pod 摘除时回调联动清理指标与前缀索引。
- **指标采集与防突发惊群**（`internal/metrics`）
  - 兼容真实 vLLM 稳定版 Prometheus `/metrics`（支持带 `{model_name=...}` 标签解析：`vllm:num_requests_running`、`vllm:num_requests_waiting`、`vllm:kv_cache_usage_perc`、`vllm:prefix_cache_hits/queries`）。
  - 派单瞬间原子预占 `Inflight` 并采用 `max(Running, Inflight)` 避免指标双计；采集失败或过期标 `Stale` 重权避开，绝不当 `0` 误判空闲。
- **Cache Drift 近似纠偏与两阶段 `Hybrid` 混合路由**（`internal/prefix`、`internal/router`）
  - 链式分块哈希（`H_k = Hash(H_{k-1}, Block_k)`），单遍零切片流式扫描；仅在后端返回 `200 OK`（Prefill 完成）后写入索引。
  - 每 Pod 独立 `LRU` 容量淘汰 + `TTL` 过期剪枝；支持通过单请求 `usage.prompt_tokens_details.cached_tokens` 量化 **MAE** 与 **False Hit Ratio**。
  - 两阶段决策：第一阶段硬红线（队列/显存上限）强制溢出并自然扩散热点缓存（全满可选返回 `429`）；第二阶段软评分权衡缓存复用与排队代价。
- **可复现仿真、压测与真机验证套件**（`internal/mockvllm`、`scripts/`）
  - 内置支持有限显存 LRU 淘汰与 TTFT 缩放的 Mock vLLM，支持 `kind` 集群实测、A/B/C/D 消融实验、`pprof` 剖析及单卡/双卡真实 vLLM 压测。

---

## 目录结构

```text
.
├── cmd/
│   ├── gateway/          # InferRoute 网关主进程（支持 static / k8s Informer / pprof）
│   └── mock-vllm/        # 对齐 vLLM 契约的 Mock 推理引擎（含有限显存 LRU 仿真）
├── internal/
│   ├── gateway/          # OpenAI SSE 流式反向代理、断连取消、Body 透传、BufferPool
│   ├── discovery/        # client-go EndpointSlice Informer 无锁动态实例池
│   ├── metrics/          # vLLM Prometheus /metrics 采集、解析、Stale 降权、Inflight 账本
│   ├── prefix/           # 单遍流式链式分块哈希 + Per-Pod LRU/TTL 近似前缀索引
│   ├── router/           # rr / least-load / prefix-aware / hybrid 路由引擎
│   └── mockvllm/         # Mock vLLM 核心实现与 TDD 测试
├── deploy/               # 无依赖 scratch Dockerfile 与 K8s / RBAC 部署清单
├── scripts/              # kind 冒烟、4 策略压测、W7 消融/pprof/故障套件、W5/W9 真机压测工具
└── docs/                 # 实验报告、真机 GPU 冒烟与双卡对照压测手册
```

---

## 快速开始与复现验证

### 1. 运行全量并发竞态测试（TDD 回归）
```bash
go test -race -count=3 ./...
go vet ./...
```

### 2. 运行 4 策略 × 4 场景基准压测（Mock 仿真）
```bash
go run ./scripts/bench_v1
```

### 3. 运行 A/B/C/D Cache Drift 消融 + `pprof` 压力采集 + 故障注入套件
```bash
go run ./scripts/w7_suite
```

### 4. 部署到 Kubernetes（`kind`）
```bash
CGO_ENABLED=0 GOOS=linux GOARCH=amd64 go build -o bin/mock-vllm ./cmd/mock-vllm
CGO_ENABLED=0 GOOS=linux GOARCH=amd64 go build -o bin/gateway ./cmd/gateway

docker build -f deploy/Dockerfile.mock-vllm -t inferroute/mock-vllm:v0.3 .
docker build -f deploy/Dockerfile.gateway -t inferroute/gateway:v1.0 .
kind load docker-image inferroute/mock-vllm:v0.3 inferroute/gateway:v1.0 --name k8s-lab

kubectl apply -f deploy/k8s/w2-discovery.yaml
kubectl apply -f deploy/k8s/v1.0-gateway.yaml
```

### 5. 真实 GPU vLLM 冒烟与双实例对照实验

v1.0.1 更新了 W5 和 W9 的实验校验。W9 外部后端必须逐次指定单个 `-workload` 和 `-strategy`，每轮开始前独立重置后端缓存。Mock 模式仍可一次运行全部组合。读取 CSV 时请同时检查 HTTP 状态与 `stream_error`，保留缺失缓存值的空单元格。

- 单卡冒烟验收清单与一键脚本：[docs/w5_gpu_smoke_checklist.md](docs/w5_gpu_smoke_checklist.md)
- 双实例双卡正式压测手册：[docs/w9_dual_gpu_guide.md](docs/w9_dual_gpu_guide.md)

---

## 本地实测亮点摘要（详情见 [docs/w7_experiment_report.md](docs/w7_experiment_report.md)）

- **`pprof` 真实性能剖析与优化**（32 并发 × 1,056-Token 负载压测网关数据面）：通过单遍流式零分配哈希、`sync.Pool` 代理缓冲复用及缩减 `Router.mu` 锁粒度，将累计堆分配降低 **22.3%**（`588MB → 457MB`）、GC 次数降低 **20.8%**、热路径 `Mutex` 等锁延迟降低 **46.7%**、吞吐提升 **13.2%**（达 `6,849 req/s`）。
- **Mock 消融与故障注入**：A/B/C/D 消融中 Per-Pod LRU + TTL 将 Cache Drift 误命中率由 `25.0%` 降至 `0.0%`，叠加 `Hybrid` 硬性过载保护在热点并发下将 P99 TTFT 降低 `27%`；25 并发中途断连实现 `25/25` 级联停火与协程零泄漏（`15 → 15`）。
- *注：上述路由延迟对比基于本地 Mock 仿真验证机制，真实 GPU 端到端收益数据待双实例真实 vLLM 压测完成后补充。*
