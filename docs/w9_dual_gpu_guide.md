# W9 双实例真实 GPU 对照实验操作手册（目标：产出 v1.1 最终简历实证数据）

## 一、实验拓扑（最省钱方案：单机双卡或两张独立 24GB 卡）
- **方案 A（推荐，最简单）**：租 1 台 **双卡机器**（如 2 × RTX 4090 / 2 × A10，约 4~6 元/小时），在端口 `8001` 和 `8002` 启动**两个完全独立的 vLLM 进程**（各绑 1 张卡，显存和 KV Cache 彻底物理隔离！）。
- **方案 B**：租 2 台独立单卡机器，分别监听 `http://<IP1>:8000` 和 `http://<IP2>:8000`。

## 二、启动两个独立真实 vLLM 实例（务必带齐 APC + `cached_tokens` 开关）

```bash
# 实例 1（绑定 GPU 0，监听 8001）
CUDA_VISIBLE_DEVICES=0 vllm serve Qwen/Qwen2.5-7B-Instruct \
  --host 0.0.0.0 --port 8001 \
  --gpu-memory-utilization 0.85 \
  --enable-prefix-caching \
  --enable-prompt-tokens-details

# 实例 2（绑定 GPU 1，监听 8002）
CUDA_VISIBLE_DEVICES=1 vllm serve Qwen/Qwen2.5-7B-Instruct \
  --host 0.0.0.0 --port 8002 \
  --gpu-memory-utilization 0.85 \
  --enable-prefix-caching \
  --enable-prompt-tokens-details
```

> **提示**：如果想加快实验或用 24GB 卡留更大 KV Cache 空间，可换成 `Qwen/Qwen2.5-3B-Instruct` 或 `Qwen/Qwen2.5-1.5B-Instruct`；如果要在同一实验里重点制造真机显存淘汰（Cache Drift），可把 `--gpu-memory-utilization` 调低（如 `0.35`~`0.45`）人为收紧 KV Cache 块数上限。

## 三、按负载和策略隔离缓存

### 本地 Mock

```bash
go run ./scripts/bench_gpu_w9 -dry-run-mock -workload all -strategy all \
  -requests 16 -concurrency 4 -max-tokens 4 -csv w9_mock.csv
```

每个「负载 × 策略」组合新建两个 Mock 实例，结束后立即关闭。组内保留正常的缓存复用。只有 `hotspot` 在计时前额外发一个预热请求，预热请求不进 CSV。`random` 使用固定序号生成不同的提示词，便于跨进程复用相同输入。

### 真实 vLLM

外部后端每次必须明确指定一种策略和一种负载。省略任一参数或传入 `all` 都会在访问后端前退出。脚本会提示 `cache state unverified`，不会自动清空或验证外部缓存。

1. 先按 [W5 手册](w5_gpu_smoke_checklist.md) 单独检查接口，保留原始响应和指标。W5 请求也会留下缓存。
2. 每个组合开始前，包括 W5 后的首轮，都要在专用测试环境重新启动两个独立实例或确认两端缓存已清空。等待两端就绪，避免其他业务流量。未核实起点时仅用于联调。
3. 下例只跑一次共享前缀负载。每轮更换输出文件名，记录实例重置方式、时间、模型版本、启动参数和轮次。

```bash
go run ./scripts/bench_gpu_w9 \
  -backends http://127.0.0.1:8001,http://127.0.0.1:8002 \
  -model Qwen/Qwen2.5-7B-Instruct \
  -workload shared -strategy rr \
  -concurrency 12 -requests 60 -prompt-blocks 64 -max-tokens 32 \
  -max-queue-per-pod 6 -csv w9_shared_rr_01.csv
```

4. 重复第 2、3 步，分别选择 `rr`、`least-load`、`prefix-aware`、`hybrid`，再对 `hotspot`、`random`、`mixed` 重复。每个组合保持相同的配置和预热规则，跨轮轮换顺序。

## 四、结果边界

- 60 个成功样本时当前 P99 等于最大值，仅供试跑。报告每轮样本数、错误率、实际输出长度和延迟分布。
- W9 只衡量文本生成。成功样本要求 HTTP 200、至少一个非空的 `delta.content`、以空行结束的 `data: [DONE]` 事件，且此前没有解析、读取或上游错误。仅返回角色、工具调用或空文本的流不计入成功样本。预热失败会终止本轮。
- CSV 保留 HTTP `status`，追加 `stream_error`。仅统计 `status=200` 且 `stream_error` 为空的行。失败原因包括 `missing_done`、`no_content`、`invalid_json`、`upstream_error`、`read_error`（含超过 1 MiB 的事件）和 `timeout`。请求在收到响应头前失败时 status 为 0。正式请求失败计入 Err，程序退出码不代表每个请求成功。
- `-request-timeout` 默认为 5m，覆盖每个请求从发起到读流结束的时间。它与只限制上游响应头等待时间的 `-header-timeout` 独立生效。
- 失败请求不参与 TTFT、TPOT、成功吞吐或逐请求 usage 统计。Prometheus 增量覆盖整个后端测量窗口，仍可能包含失败请求。任何实例抓取失败、缺少计数器、计数器回退、增量异常或全组查询增量为零时，Prom 命中率显示为 `N/A`。
- MAE 还受分词方式、Chat Template、缓存淘汰和并发时序影响。保留逐请求 CSV，避免将所有偏差归因于淘汰。

## 五、读取 v1.0.1 缓存统计

- `Cache n/OK` 展示有效缓存样本数与成功文本请求数。有效样本须含正数 `prompt_tokens`，且 `cached_tokens` 在 0 到输入量之间。命中率按这些样本的缓存总量除以输入总量。有效样本为零时显示 `N/A`。
- CSV 的 `actual_cached_tokens` 缺失、为 null、越界或流失败时留空。真实零命中写作 `0`。没有预测时 `predicted_cached_tokens` 留空，缺一方时 `abs_error_tokens` 留空。
- MAE 只使用预测值与实测值都可用的样本。FalseHit% 只在其中预测大于零的样本内计算实测为零的比例。分母为零时显示 `N/A`。RR 和 Least Load 不参与预测误差比较。
