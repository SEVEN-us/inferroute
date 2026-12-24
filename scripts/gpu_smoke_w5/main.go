package main

import (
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

	"inferroute/internal/bench"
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
	client := &http.Client{Timeout: 2 * time.Minute}
	snap, err := loadMetrics(context.Background(), *vllmURL)
	if err != nil || snap.Running != 0 || snap.Waiting != 0 {
		fatalf("metrics require an idle, dedicated backend: running=%d waiting=%d err=%v", snap.Running, snap.Waiting, err)
	}
	store.UpdateMetrics("static", snap)
	fmt.Printf("  PASS: running=%d waiting=%d kv_cache_usage=%.4f\n", snap.Running, snap.Waiting, snap.KVCacheUsage)

	// Check 2: OpenAI Non-Streaming API
	fmt.Println("[2/5] OpenAI Non-Streaming Check...")
	nonStreamBody, _ := json.Marshal(map[string]any{
		"model":      *model,
		"messages":   []map[string]string{{"role": "user", "content": "Reply with one word: OK."}},
		"max_tokens": 8,
		"stream":     false,
	})
	resp, err := client.Post(gwSrv.URL+"/v1/chat/completions", "application/json", bytes.NewReader(nonStreamBody))
	if err != nil || resp.StatusCode != http.StatusOK {
		fatalf("non-streaming failed: err=%v resp=%v", err, resp)
	}
	rawNonStream, readErr := io.ReadAll(io.LimitReader(resp.Body, 2<<20))
	resp.Body.Close()
	var completion struct {
		Choices []struct{ Message struct{ Content string } }
	}
	if readErr != nil || json.Unmarshal(rawNonStream, &completion) != nil || len(completion.Choices) == 0 || completion.Choices[0].Message.Content == "" {
		fatalf("invalid non-streaming response")
	}
	fmt.Printf("  PASS: HTTP 200 (%d bytes)\n", len(rawNonStream))

	// Compare observed cache hits. A single TTFT pair is diagnostic only.
	fmt.Println("[3/5 & 4/5] SSE Streaming + Automatic Prefix Caching Check (Cold vs Warm)...")
	longPrefix := fmt.Sprintf("Probe %d. ", time.Now().UnixNano()) + strings.Repeat("Kubernetes Informer uses List-Watch with ResourceVersion and DeltaFIFO to keep local caches synchronized with apiserver efficiently. ", 30)
	runStream := func(tag, question string) int {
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
		r, err := client.Post(gwSrv.URL+"/v1/chat/completions", "application/json", bytes.NewReader(body))
		if err != nil || r.StatusCode != http.StatusOK {
			fatalf("%s stream failed: err=%v", tag, err)
		}
		defer r.Body.Close()
		pred, _ := strconv.Atoi(r.Header.Get("X-InferRoute-Predicted-Cached-Tokens"))

		var result bench.Stream
		if reason := result.ReadSSE(r.Body, start); reason != "" {
			fatalf("%s stream: %s", tag, reason)
		}
		if !result.ValidCache() {
			fatalf("%s invalid or missing cached_tokens", tag)
		}
		total := time.Since(start)
		ttft := time.Duration(result.TTFTMs * float64(time.Millisecond))
		fmt.Printf("  %-4s | TTFT=%4v | Total=%5v | prompt_tokens=%d | predicted_cached=%d | real_cached_tokens=%d\n",
			tag, ttft.Round(time.Millisecond), total.Round(time.Millisecond), result.PromptTokens, pred, *result.CachedTokens)
		return *result.CachedTokens
	}
	cold := runStream("COLD", "Summarize the core mechanism in one short sentence.")
	warm := runStream("WARM", "What happens on 410 Gone in one short sentence?")

	if warm <= cold {
		fatalf("WARM cached_tokens=%d must exceed COLD=%d", warm, cold)
	}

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
	cResp, err := client.Do(req)
	if err != nil {
		fatalf("cancel check request failed: %v", err)
	}
	defer cResp.Body.Close()
	if cResp.StatusCode != http.StatusOK {
		fatalf("cancel HTTP %d", cResp.StatusCode)
	}
	if reason := bench.ReadFirstText(cResp.Body); reason != "" {
		fatalf("cancel missing text: %s", reason)
	}
	active, err := loadMetrics(ctx, *vllmURL)
	if err != nil || active.Running != 1 || active.Waiting != 0 || store.Inflight("static") != 1 {
		fatalf("cancel cannot verify active generation: running=%d inflight=%d err=%v", active.Running, store.Inflight("static"), err)
	}
	const cancelBudget = 500 * time.Millisecond
	start := time.Now()
	cancel()
	cResp.Body.Close()
	deadline, stop := context.WithDeadline(context.Background(), start.Add(cancelBudget))
	defer stop()
	for {
		after, err := loadMetrics(deadline, *vllmURL)
		if err != nil {
			fatalf("cancel metrics unavailable: %v", err)
		}
		inflight := store.Inflight("static")
		if after.Running == 0 && after.Waiting == 0 && inflight == 0 && time.Since(start) <= cancelBudget {
			fmt.Printf("  PASS: post-cancel backend running=0, gateway inflight=0 after %v\n", time.Since(start))
			return
		}
		select {
		case <-deadline.Done():
			fatalf("cancel timeout: running=%d waiting=%d inflight=%d", after.Running, after.Waiting, inflight)
		case <-time.After(20 * time.Millisecond):
		}
	}
}

func loadMetrics(ctx context.Context, base string) (metrics.PodMetrics, error) {
	ctx, cancel := context.WithTimeout(ctx, 3*time.Second)
	defer cancel()
	m, err := bench.Scrape(ctx, base)
	if err != nil {
		return m, err
	}
	if !m.HasRunning || !m.HasWaiting || !m.HasKV || m.Running < 0 || m.Waiting < 0 || m.KVCacheUsage < 0 || m.KVCacheUsage > 1 {
		return m, fmt.Errorf("missing or invalid running, waiting or KV metrics")
	}
	return m, nil
}

func fatalf(format string, args ...any) {
	fmt.Fprintf(os.Stderr, "FAIL: "+format+"\n", args...)
	os.Exit(1)
}
