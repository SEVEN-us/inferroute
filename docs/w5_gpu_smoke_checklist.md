# W5 单卡真实 GPU 冒烟联调清单（v1.0.1 · 5 项验收）

## 1. 租用建议（投入 ~3~5 元，1 小时内搞定）
- 任选 1 张 24GB 显存单卡（如 AutoDL RTX 4090 / A10），拉取小模型 `Qwen/Qwen2.5-1.5B-Instruct`（启动快、显存宽裕）。

## 2. 启动真实 vLLM（务必带齐两个官方关键参数）
```bash
vllm serve Qwen/Qwen2.5-1.5B-Instruct \
  --host 0.0.0.0 --port 8000 \
  --enable-prefix-caching \
  --enable-prompt-tokens-details
```
- `--enable-prefix-caching`：开启 Automatic Prefix Caching（APC）。
- `--enable-prompt-tokens-details`：让 `usage.prompt_tokens_details.cached_tokens` 返回单请求真实命中 Token 数（后续 MAE / False Hit 消融实验核心依据）。

## 3. 运行 5 项冒烟验收脚本
```bash
go run ./scripts/gpu_smoke_w5 \
  -vllm http://<GPU_IP>:8000 \
  -model Qwen/Qwen2.5-1.5B-Instruct
```

请使用独占、空闲的测试实例。脚本为每轮生成独立的长前缀，冷暖请求共用该前缀。命令退出码为 0 表示本轮五项均通过。失败时会打印 `FAIL` 并以非零状态退出。每次推理请求限时 2 分钟。

## 4. 验收记录表

| 验收项 | 通过条件 | 真实 GPU 结果 |
| --- | --- | --- |
| 指标 | HTTP 200，running、waiting、KV 使用率均可解析，初始运行和排队数为零 | 待测 |
| 非流式 | HTTP 200，JSON 可解析且首个选择含文本 | 待测 |
| SSE | 两次请求都收到非空文本和完整的 [DONE] 事件，无解析或读取错误 | 待测 |
| 前缀复用 | 两次都含有效的输入和缓存量，WARM 命中 token 数高于 COLD | 待测 |
| 断连取消 | 观察到首个文本、running=1、waiting=0、inflight=1。取消后 500ms 内重新抓取，三者均归零 | 待测 |

TTFT 和总时长只作为诊断记录。单次冷暖对照不足以证明延迟收益。指标更新过慢、缺项、生成提前完成或采集失败都可能导致取消检查无法验证，此时脚本按失败退出。计数回落只能验证外部可观测状态，因果分析还需结合推理引擎日志。运行 W9 前重新隔离缓存。
