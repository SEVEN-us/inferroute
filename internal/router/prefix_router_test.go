package router

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"testing"
	"time"

	"inferroute/internal/gateway"
	"inferroute/internal/metrics"
	"inferroute/internal/mockvllm"
	"inferroute/internal/prefix"
)

func makeBlockText(tag string, words int) string {
	parts := make([]string, words)
	for i := 0; i < words; i++ {
		parts[i] = fmt.Sprintf("%s%d", tag, i)
	}
	return strings.Join(parts, " ")
}

func TestPrefixAware_PicksLongestMatchedPodWhenLoadEqual(t *testing.T) {
	lister := &memLister{eps: []*gateway.Endpoint{
		mustEndpoint("pod-a", "http://10.0.0.1:8000"),
		mustEndpoint("pod-b", "http://10.0.0.2:8000"),
		mustEndpoint("pod-c", "http://10.0.0.3:8000"),
	}}
	store := metrics.NewStore()
	for _, id := range []string{"pod-a", "pod-b", "pod-c"} {
		store.UpdateMetrics(id, metrics.PodMetrics{Running: 1, Waiting: 0, KVCacheUsage: 0.2})
	}

	indexer := prefix.NewIndexer(prefix.Config{BlockSize: 16})
	sysA := makeBlockText("sys", 16)
	sysB := makeBlockText("rule", 16)
	hist := makeBlockText("hist", 16)
	tail := makeBlockText("q", 16)

	// Pod A cached 2 blocks (32 tokens); Pod B cached 3 blocks (48 tokens).
	now := time.Now()
	indexer.Record("pod-a", prefix.HashBlocks("qwen", sysA+" "+sysB, 16), now)
	indexer.Record("pod-b", prefix.HashBlocks("qwen", sysA+" "+sysB+" "+hist, 16), now)

	rt := New(lister, store, Config{
		Strategy:      StrategyPrefixAware,
		StaleAfter:    5 * time.Second,
		PrefixIndexer: indexer,
	})

	ctx := gateway.WithPrompt(context.Background(), gateway.PromptInfo{
		Model: "qwen",
		Text:  sysA + " " + sysB + " " + hist + " " + tail,
	})

	ep, err := rt.Select(ctx, nil)
	if err != nil {
		t.Fatalf("Select failed: %v", err)
	}
	defer ep.Release()

	if ep.ID != "pod-b" {
		t.Fatalf("selected %q, want pod-b (longest prefix match)", ep.ID)
	}
	if ep.PredictedCachedTokens != 48 {
		t.Fatalf("PredictedCachedTokens = %d, want 48", ep.PredictedCachedTokens)
	}
}

func TestPrefixAware_NoCacheFallsBackToLeastLoad(t *testing.T) {
	lister := &memLister{eps: []*gateway.Endpoint{
		mustEndpoint("pod-busy", "http://10.0.0.1:8000"),
		mustEndpoint("pod-idle", "http://10.0.0.2:8000"),
	}}
	store := metrics.NewStore()
	store.UpdateMetrics("pod-busy", metrics.PodMetrics{Running: 4, Waiting: 3, KVCacheUsage: 0.8})
	store.UpdateMetrics("pod-idle", metrics.PodMetrics{Running: 0, Waiting: 0, KVCacheUsage: 0.0})

	indexer := prefix.NewIndexer(prefix.Config{BlockSize: 16})
	rt := New(lister, store, Config{
		Strategy:      StrategyPrefixAware,
		StaleAfter:    5 * time.Second,
		PrefixIndexer: indexer,
	})

	ctx := gateway.WithPrompt(context.Background(), gateway.PromptInfo{
		Model: "qwen",
		Text:  makeBlockText("fresh", 40),
	})

	ep, err := rt.Select(ctx, nil)
	if err != nil {
		t.Fatalf("Select failed: %v", err)
	}
	defer ep.Release()

	if ep.ID != "pod-idle" {
		t.Fatalf("expected fallback to pod-idle when no cache exists, got %q", ep.ID)
	}
	if ep.PredictedCachedTokens != 0 {
		t.Fatalf("PredictedCachedTokens = %d, want 0", ep.PredictedCachedTokens)
	}
}

func TestPrefixAware_RecordsOnlyOnSuccessNotOnSelect(t *testing.T) {
	lister := &memLister{eps: []*gateway.Endpoint{
		mustEndpoint("pod-a", "http://10.0.0.1:8000"),
		mustEndpoint("pod-b", "http://10.0.0.2:8000"),
	}}
	store := metrics.NewStore()
	store.UpdateMetrics("pod-a", metrics.PodMetrics{Running: 0})
	store.UpdateMetrics("pod-b", metrics.PodMetrics{Running: 2})

	indexer := prefix.NewIndexer(prefix.Config{BlockSize: 16})
	rt := New(lister, store, Config{
		Strategy:      StrategyPrefixAware,
		StaleAfter:    5 * time.Second,
		PrefixIndexer: indexer,
	})

	promptText := makeBlockText("shared", 48)
	ctx := gateway.WithPrompt(context.Background(), gateway.PromptInfo{
		Model: "qwen",
		Text:  promptText,
	})

	ep1, err := rt.Select(ctx, nil)
	if err != nil {
		t.Fatalf("Select #1 failed: %v", err)
	}
	// Before OnSuccess runs, indexer MUST remain empty (do not treat in-flight dispatch as cached!).
	if indexer.Size() != 0 {
		t.Fatalf("indexer recorded prefix prematurely before OnSuccess: size=%d", indexer.Size())
	}

	// Simulate successful backend Prefill response -> index gets populated.
	if ep1.OnSuccess == nil {
		t.Fatal("expected non-nil OnSuccess callback for prefix-aware route")
	}
	ep1.OnSuccess()
	ep1.Release()

	if indexer.Size() != 3 {
		t.Fatalf("indexer size after OnSuccess = %d, want 3 blocks", indexer.Size())
	}
}

func TestGateway_PrefixAware_EndToEndWithMockVLLM(t *testing.T) {
	mockA := mockvllm.NewServer(mockvllm.Config{
		ModelName:     "qwen2.5",
		TTFT:          80 * time.Millisecond,
		TokenInterval: 5 * time.Millisecond,
		DefaultTokens: 2,
		MaxRunning:    4,
		BlockSize:     16,
	})
	mockB := mockvllm.NewServer(mockvllm.Config{
		ModelName:     "qwen2.5",
		TTFT:          80 * time.Millisecond,
		TokenInterval: 5 * time.Millisecond,
		DefaultTokens: 2,
		MaxRunning:    4,
		BlockSize:     16,
	})
	srvA := httptest.NewServer(mockA)
	defer srvA.Close()
	srvB := httptest.NewServer(mockB)
	defer srvB.Close()

	lister := &memLister{eps: []*gateway.Endpoint{
		mustEndpoint("pod-a", srvA.URL),
		mustEndpoint("pod-b", srvB.URL),
	}}
	store := metrics.NewStore()
	store.UpdateMetrics("pod-a", metrics.PodMetrics{})
	store.UpdateMetrics("pod-b", metrics.PodMetrics{})

	indexer := prefix.NewIndexer(prefix.Config{BlockSize: 16})
	rt := New(lister, store, Config{
		Strategy:      StrategyPrefixAware,
		StaleAfter:    5 * time.Second,
		PrefixIndexer: indexer,
	})
	gw := gateway.New(rt, gateway.Config{})
	defer gw.Close()
	gwSrv := httptest.NewServer(gw)
	defer gwSrv.Close()

	sendChat := func(sysPrompt, userQ string) (backend string, predicted, actualCached int) {
		payload, _ := json.Marshal(map[string]any{
			"model": "qwen2.5",
			"messages": []map[string]string{
				{"role": "system", "content": sysPrompt},
				{"role": "user", "content": userQ},
			},
			"max_tokens": 2,
			"stream":     false,
		})
		resp, err := http.Post(gwSrv.URL+"/v1/chat/completions", "application/json", bytes.NewReader(payload))
		if err != nil {
			t.Fatalf("POST failed: %v", err)
		}
		defer resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("status = %d, want 200", resp.StatusCode)
		}
		backend = resp.Header.Get("X-InferRoute-Backend")
		predicted, _ = strconv.Atoi(resp.Header.Get("X-InferRoute-Predicted-Cached-Tokens"))

		var out struct {
			Usage struct {
				PromptTokensDetails struct {
					CachedTokens int `json:"cached_tokens"`
				} `json:"prompt_tokens_details"`
			} `json:"usage"`
		}
		if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
			t.Fatalf("decode response failed: %v", err)
		}
		return backend, predicted, out.Usage.PromptTokensDetails.CachedTokens
	}

	sharedSys := makeBlockText("companypolicy", 48)

	// Turn 1: cold miss -> populates cache on chosen Pod.
	b1, pred1, act1 := sendChat(sharedSys, makeBlockText("turnone", 16))
	if pred1 != 0 || act1 != 0 {
		t.Fatalf("turn 1 cold request expected 0/0 cache, got predicted=%d actual=%d", pred1, act1)
	}

	// Turn 2: same 48-token system prompt + different user question -> MUST hit same Pod with 48 cached tokens!
	b2, pred2, act2 := sendChat(sharedSys, makeBlockText("turntwo", 16))
	if b2 != b1 {
		t.Fatalf("turn 2 missed prefix affinity: turn1=%s, turn2=%s", b1, b2)
	}
	if pred2 < 48 || act2 != pred2 {
		t.Fatalf("turn 2 cache hit mismatch: predicted=%d actual=%d (want >=48 and exact match)", pred2, act2)
	}
}
