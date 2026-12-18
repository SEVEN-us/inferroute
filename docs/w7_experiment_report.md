# InferRoute W7 实验报告初稿（Mock 消融 · pprof 性能剖析 · 故障注入）

> **实验口径说明**：本文档数据全部基于本地可复现 Mock vLLM 仿真集群（`scripts/w7_suite` 与 `scripts/bench_v1`）及 `go tool pprof` 真实采样产出，用于验证架构机制、暴露并发/内存瓶颈与校准路由权重。**所有涉及 GPU 推理加速与端到端延迟收益的简历最终数据，须在 W9 双实例真实 GPU 实验完成后替换填入。**

---

## 一、A / B / C / D 四组 Cache Drift 消融实验

- **实验环境**：3 台有限显存 Mock vLLM Pod（`MaxKVBlocks=12 / Pod`，`BlockSize=16`，`MaxRunning=2 / Pod`，满载 Prefill `TTFT=100ms`）。
- **复合负载**：① 12 租户工作集溢出（触发真实 LRU 淘汰）→ ② 160ms 空闲窗口 + 后端隐式显存挤占（触发网关无感知漂移）→ ③ 单台预热超热点前缀后突袭 10 并发（24 请求）。
- **复现命令**：`go run ./scripts/w7_suite`

| 实验组 | LRU | TTL | 过载保护 + Hybrid | 实际命中率 | 预测误差 MAE (tok) | 误命中率 False Hit | TTFT P50 | TTFT P99 | 吞吐 (Req/s) | 索引条目 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A** | ❌ | ❌ | ❌ | `41.3%` | `8.82` | `25.0%` | `102ms` | `201ms` | `10.9` | `88`（无限增长） |
| **B** | ✅ | ❌ | ❌ | `41.3%` | `5.88` | `18.2%` | `102ms` | `201ms` | `10.9` | `36`（有界） |
| **C** | ✅ | ✅ | ❌ | `41.3%` | **`1.96`** | **`0.0%`** | `102ms` | `204ms` | `10.9` | `36`（有界） |
| **D** | ✅ | ✅ | ✅ | `35.2%` | `3.92` | **`0.0%`** | **`101ms`** | **`149ms (-27%)`** | **`11.6`** | `36`（有界） |

### 关键实验观察
1. **A → B（加入 Per-Pod LRU）**：索引条目被严格封顶在 `36`（防网关长期运行 OOM），容量溢出导致的幽灵误命中从 `25.0%` 降至 `18.2%`，MAE 下降 `33%`，且真实命中率零损耗。
2. **B → C（叠加 TTL 过期剪枝）**：清除空闲期后端显存被隐式挤占产生的过期记录，**False Hit 直接归零（`18.2% → 0.0%`）**，MAE 降至 `1.96 tokens`。
3. **C → D（叠加 Hybrid 硬性过载保护 + 软评分）**：在单热点 10 并发冲击下，组 D 主动触发过载溢出把热点复制到空闲 Pod——**刻意用轻微的短期命中率让步（`41.3% → 35.2%`），换取 P99 尾延迟暴降 `27%`（`204ms → 149ms`）与更高系统吞吐（`11.6 req/s`）**。

---

## 二、4 策略 × 4 场景基准对比（调优后，[bench_v1](../scripts/bench_v1/main.go)）

> **实证排雷记录（`Running + Inflight` 双计 Bug）**：首轮压测中 `Hybrid` 在多租户场景下 P99 反而劣于 `Prefix-Aware`（`206ms` vs `146ms`）。排查发现评分函数将定时采集的 `Running` 与本地预占 `Inflight` 直接相加，把同一批在途请求重复计费压倒了缓存加分；改为 **`effectiveActive = max(Running, Inflight)`** 后全面反转：

| 负载场景 | 关键对比 | 核心结论 |
| :--- | :--- | :--- |
| **1. 多租户共享长前缀 (C=6)** | `rr` 命中 `47.9%` vs `hybrid` **`60.4%`**（P50 `41ms`，MAE `0.00`） | 保持接近纯前缀路由的高命中率 |
| **2. 单超热点突发 (暖 1 Pod → C=12)** | `prefix-aware` P50 `372ms` / `29.5 req/s` vs `hybrid` **`103ms (-72%)` / `70.1 req/s (2.38×)`** | 过载溢出 + 缓存自然扩散彻底消除单机排爆 |
| **3. 全随机 Prompt (0% 复用)** | 4 策略 P50 均为 `142–144ms`，吞吐持平（`33.6–34.1 req/s`） | 无缓存复用场景下网关路由几乎零额外开销 |
| **4. 有限显存淘汰 (8 租户, Cap=12)** | `prefix-aware` P99 `365ms` / FH `10.5%` vs `hybrid` **`201ms (-45%)` / FH `0.0%` / 吞吐 `+20%`** | LRU + Hybrid 联合抑制漂移与排队 |

---

## 三、`pprof` 真实性能剖析与优化前后对比

- **压测条件**：1,500 次请求，每条携带 1,056-Token 长 System Prompt，32 并发直压网关数据面（Mock 0ms 延迟以纯化网关自身开销），采集 `cpu.prof` / `heap.prof` / `mutex.prof` / `goroutine.prof`。
- **首轮 `go tool pprof` 定位出的 3 个真实瓶颈**：
  1. **CPU Top 1（`19.59%`）& Heap `alloc_space` Top 1（`105.31 MB`）**：`strings.Fields` 在路由层被重复调用两次（先算 Token 数再算块哈希）且每次分配完整 `[]string` 切片。
  2. **Heap `alloc_space` Top 3 & 5（`96.60 MB` + `63.96 MB`）**：`strings.Builder` 未预估容量反复扩容，以及 `httputil.ReverseProxy` 未配 `BufferPool` 每次请求新建 32KB 缓冲。
  3. **Mutex 竞争（网关热路径 `2,876 ms` 累计等锁延迟）**：`Router.selectHybrid` 持 `Router.mu` 期间嵌套调用 `PrefixIndexer.MatchLongest`。
- **3 项定向优化**：① 流式单遍零切片分配 `HashBlocksAndCount`；② `ReverseProxy` 接入 `sync.Pool` 32KB `BufferPool` + `strings.Builder.Grow` 预分配；③ 将 `MatchLongest` 移出 `Router.mu` 临界区消除嵌套持锁。

| 指标（1,500 reqs × 1,056 tok, C=32） | 优化前 | 优化后 | 变化 |
| :--- | :---: | :---: | :---: |
| 网关转发吞吐 | `6,051 req/s` | **`6,849 req/s`** | **`+13.2%`** |
| 累计堆分配 `TotalAlloc` | `588.47 MB` | **`457.06 MB`** | **`-22.3%`（省 131 MB）** |
| GC 触发次数 `NumGC` | `120 次` | **`95 次`** | **`-20.8%`** |
| `ReverseProxy.copyBuffer` 分配 | `63.96 MB` | **从 Top 消失（`sync.Pool` 复用）** | **消除** |
| 网关热路径 `Mutex` 累计等锁延迟 | `2,875.96 ms` | **`1,532.14 ms`** | **`-46.7%`** |
| 稳态堆常驻 `Heap Inuse` | `6.21 MB` | `6.69 MB`（1,536 索引条目） | 有界、无泄漏 |

---

## 四、故障注入验收记录（4/4 全通过）

| 故障场景 | 验收结果 | 观测证据 |
| :--- | :---: | :--- |
| 1. 运行中 Pod 摘除与索引清理 | ✅ PASS | 摘除 `pod-1` 并联动清理指标与前缀索引，流量无缝切至 `pod-2`（HTTP 200） |
| 2. 全集群过载熔断保护 | ✅ PASS | 所有 Pod 踩满红线时网关立刻返回 **`HTTP 429 Too Many Requests`** |
| 3. 25 并发流式请求中途集体断连 | ✅ PASS | 后端取消 `25/25`，网关 `inflight=0`，协程数 **`15 → 15`** 零泄漏 |
| 4. 慢消费者背压隔离 | ✅ PASS | 1 个极慢 SSE 客户端卡顿时，并发正常用户请求 `58ms` 正常完成无阻塞 |

---

## 五、当前局限性与 W9 双卡真机实验计划

1. **分词与 Block 对齐偏差**：当前网关采用空白符近似分词，与真实模型 BPE Tokenizer 及 Chat Template 渲染存在偏移，将在 W5/W9 真机实验中通过 `prompt_tokens_details.cached_tokens` 实测该偏差对 MAE 的贡献。
2. **真实 Continuous Batching 与显存碎片**：Mock 未模拟真实 GPU 批处理显存碎片与 Prefill/Decode 互相抢占干扰，W9 将使用双实例真实 vLLM（如 `Qwen2.5-7B-Instruct`）复现 4 策略 × 多负载对照压测并产出最终简历数据。
