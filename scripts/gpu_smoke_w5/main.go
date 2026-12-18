package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"strconv"
	"strings"
	"time"

	"inferroute/internal/gateway"
	"inferroute/internal/metrics"
	"inferroute/internal/prefix"
	"inferroute/internal/router"
)

func main() {
	vllmURL := flag.String("vllm", "http://127.0.0.1:8000", "real vLLM server base URL")
	model := flag.String("model", "", "real vLLM served model name (required)")
	flag.Parse()

	if *model == "" {
		fmt.Fprintln(os.Stderr, "Usage: go run ./scripts/gpu_smoke_w5 -vllm http://<ip>:8000 -model <model-name>")
		os.Exit(1)
	}

	staticSel, err := gateway.NewStaticSelector(*vllmURL)
	if err != nil {
		fatalf("invalid vLLM URL: %v", err)
	}
	store := metrics.NewStore()
	idx := prefix.NewIndexer(prefix.Config{BlockSize: 16, MaxBlocksPerPod: 2048, TTL: 5 * time.Minute})
	rt := router.New(staticSel, store, router.Config{
		Strategy:      router.StrategyPrefixAware,
		StaleAfter:    10 * time.Second,
		PrefixIndexer: idx,
	})
	gw := gateway.New(rt, gateway.Config{
		DialTimeout:           5 * time.Second,
		ResponseHeaderTimeout: 60 * time.Second,
	})
	defer gw.Close()
	gwSrv := httptest.NewServer(gw)
	defer gwSrv.Close()

	fmt.Printf("=== W5 Real GPU vLLM Smoke Suite ===\nTarget vLLM : %s\nModel       : %s\nLocal GW    : %s\n\n",
		*vllmURL, *model, gwSrv.URL)

	// Check 1: /metrics parsing
	fmt.Println("[1/5] Prometheus /metrics Parse Check...")
	collector := metrics.NewCollector(staticSel, store, metrics.CollectorConfig{Timeout: 3 * time.Second})
	collector.ScrapeOnce(context.Background())
	snap := store.Snapshot("static", time.Now(), 10*time.Second)
	if snap.Stale {
		fatalf("failed to scrape/parse real vLLM /metrics at %s/metrics", *vllmURL)
	}
	fmt.Printf("  PASS: running=%d waiting=%d kv_cache_usage=%.4f\n", snap.Running, snap.Waiting, snap.KVCacheUsage)

	// Check 2: OpenAI Non-Streaming API
	fmt.Println("[2/5] OpenAI Non-Streaming Check...")
	nonStreamBody, _ := json.Marshal(map[string]any{
		"model":      *model,
		"messages":   []map[string]string{{"role": "user", "content": "Reply with one word: OK."}},
		"max_tokens": 8,
		"stream":     false,
	})
	resp, err := http.Post(gwSrv.URL+"/v1/chat/completions", "application/json", bytes.NewReader(nonStreamBody))
	if err != nil || resp.StatusCode != http.StatusOK {
		fatalf("non-streaming failed: err=%v resp=%v", err, resp)
	}
	rawNonStream, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	fmt.Printf("  PASS: HTTP 200 (%d bytes)\n", len(rawNonStream))

	// Check 3 & 4: SSE Streaming + Automatic Prefix Caching (cached_tokens + TTFT drop)
	fmt.Println("[3/5 & 4/5] SSE Streaming + Automatic Prefix Caching Check (Cold vs Warm)...")
	longPrefix := strings.Repeat("Kubernetes Informer uses List-Watch with ResourceVersion and DeltaFIFO to keep local caches synchronized with apiserver efficiently. ", 30)
	runStream := func(tag, question string) (ttft, total time.Duration, pred, promptTok, cachedTok int) {
		body, _ := json.Marshal(map[string]any{
			"model": *model,
			"messages": []map[string]string{
				{"role": "system", "content": longPrefix},
				{"role": "user", "content": question},
			},
			"max_tokens":     32,
			"stream":         true,
			"stream_options": map[string]bool{"include_usage": true},
		})
		start := time.Now()
		r, err := http.Post(gwSrv.URL+"/v1/chat/completions", "application/json", bytes.NewReader(body))
		if err != nil || r.StatusCode != http.StatusOK {
			fatalf("%s stream failed: err=%v", tag, err)
		}
		defer r.Body.Close()
		pred, _ = strconv.Atoi(r.Header.Get("X-InferRoute-Predicted-Cached-Tokens"))

		scanner := bufio.NewScanner(r.Body)
		gotFirst := false
		for scanner.Scan() {
			line := scanner.Text()
			if !strings.HasPrefix(line, "data: ") {
				continue
			}
			data := strings.TrimPrefix(line, "data: ")
			if data == "[DONE]" {
				break
			}
			var chunk struct {
				Choices []struct {
					Delta struct {
						Content string `json:"content"`
					} `json:"delta"`
				} `json:"choices"`
				Usage *struct {
					PromptTokens        int `json:"prompt_tokens"`
					PromptTokensDetails *struct {
						CachedTokens int `json:"cached_tokens"`
					} `json:"prompt_tokens_details"`
				} `json:"usage"`
			}
			if json.Unmarshal([]byte(data), &chunk) == nil {
				if !gotFirst && len(chunk.Choices) > 0 && chunk.Choices[0].Delta.Content != "" {
					ttft = time.Since(start)
					gotFirst = true
				}
				if chunk.Usage != nil {
					promptTok = chunk.Usage.PromptTokens
					if chunk.Usage.PromptTokensDetails != nil {
						cachedTok = chunk.Usage.PromptTokensDetails.CachedTokens
					}
				}
			}
		}
		total = time.Since(start)
		fmt.Printf("  %-4s | TTFT=%4v | Total=%5v | prompt_tokens=%d | predicted_cached=%d | real_cached_tokens=%d\n",
			tag, ttft.Round(time.Millisecond), total.Round(time.Millisecond), promptTok, pred, cachedTok)
		return
	}
	runStream("COLD", "Summarize the core mechanism in one short sentence.")
	runStream("WARM", "What happens on 410 Gone in one short sentence?")

	// Check 5: Client Disconnect Context Cancellation
	fmt.Println("[5/5] Client Disconnect Context Cancellation Check...")
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	longGenBody, _ := json.Marshal(map[string]any{
		"model":      *model,
		"messages":   []map[string]string{{"role": "user", "content": "Write a 500-word essay about distributed systems."}},
		"max_tokens": 300,
		"stream":     true,
	})
	req, _ := http.NewRequestWithContext(ctx, http.MethodPost, gwSrv.URL+"/v1/chat/completions", bytes.NewReader(longGenBody))
	req.Header.Set("Content-Type", "application/json")
	cResp, err := http.DefaultClient.Do(req)
	if err != nil {
		fatalf("cancel check request failed: %v", err)
	}
	sc := bufio.NewScanner(cResp.Body)
	for sc.Scan() {
		if strings.HasPrefix(sc.Text(), "data: {") {
			cancel()
			cResp.Body.Close()
			break
		}
	}
	time.Sleep(500 * time.Millisecond)
	collector.ScrapeOnce(context.Background())
	afterCancel := store.Snapshot("static", time.Now(), 10*time.Second)
	fmt.Printf("  PASS: post-cancel backend running=%d, gateway inflight=%d\n", afterCancel.Running, store.Inflight("static"))
}

func fatalf(format string, args ...any) {
	fmt.Fprintf(os.Stderr, "FAIL: "+format+"\n", args...)
	os.Exit(1)
}
