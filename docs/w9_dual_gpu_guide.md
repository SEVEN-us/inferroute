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

## 三、一键跑完 4 策略 × 4 负载对照压测（自动输出 Markdown 表格 + 逐请求 CSV）

```bash
# 1. 先做 W5 单卡冒烟验证（确认单请求 cached_tokens、/metrics、断连取消全正常）
go run ./scripts/gpu_smoke_w5 \
  -vllm http://127.0.0.1:8001 \
  -model Qwen/Qwen2.5-7B-Instruct

# 2. 跑 W9 正式双实例对照实验（自动采集 TTFT P50/P99、TPOT、吞吐、双口径缓存命中率、MAE、FalseHit%）
go run ./scripts/bench_gpu_w9 \
  -backends http://127.0.0.1:8001,http://127.0.0.1:8002 \
  -model Qwen/Qwen2.5-7B-Instruct \
  -workload all \
  -concurrency 12 \
  -requests 60 \
  -prompt-blocks 64 \
  -max-tokens 32 \
  -max-queue-per-pod 6 \
  -csv w9_real_gpu_results.csv
```

## 四、控制变量与严谨性检查清单（面试必问！）
1. **每换一次策略前重置缓存或保持相同冷启动顺序**：确保 `rr`、`least-load`、`prefix-aware`、`hybrid` 在公平的缓存起点下对比（必要时重启两个 vLLM 实例或记录独立冷/暖窗口）。
2. **固定确定性生成**：脚本已自动传 `"temperature": 0.0` 和固定 `max_tokens`，消除随机输出长度引入的噪声。
3. **如实记录误差来源**：真实 GPU 上的 `MAE` 同时受 **BPE 分词/Chat Template 偏移** + **显存 LRU 淘汰** + **并发在途时序** 共同影响，分析报告里切忌把全部 MAE 简单归因于缓存淘汰！
4. **填回简历初稿**：拿到实测 Markdown 表格与 `w9_real_gpu_results.csv` 后，直接把真实 P99 TTFT 降幅和命中率提升填进 [resume_draft_v1.md](./resume_draft_v1.md)，**InferRoute v1.1 正式定稿！**
