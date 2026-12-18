# W5 单卡真实 GPU 冒烟联调清单（目标：15 分钟跑完 6 项验收）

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

## 3. 一键运行 6 项冒烟验收脚本
```bash
go run ./scripts/gpu_smoke_w5 \
  -vllm http://<GPU_IP>:8000 \
  -model Qwen/Qwen2.5-1.5B-Instruct
```

## 4. 验收记录表（上真机后如实填入，记录 Mock vs 真实差异）
| 验收项 | 预期标准 | 实测结果 | 备注（Mock vs 真机差异） |
| :--- | :--- | :--- | :--- |
| 1. `/metrics` 解析 | 正常读出 `running` / `waiting` / `kv_cache_usage_perc` | 待填 | 确认指标名及标签格式 |
| 2. OpenAI 非流式 | 返回 HTTP 200 及完整 JSON | 待填 | |
| 3. SSE 流式零攒包 | `TTFT << Total` | 待填 | |
| 4. Prefix Cache 命中 | `WARM` 实测 `real_cached_tokens > 0` 且 TTFT 显著下降 | 待填 | 记录文本分词 vs BPE 分词偏差 |
| 5. Context 断连取消 | 断连后 500ms 内后端 `running` 归 0、网关 `inflight` 归 0 | 待填 | |
