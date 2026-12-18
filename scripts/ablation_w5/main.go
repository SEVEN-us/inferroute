package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"net/http"
	"net/http/httptest"
	"net/url"
	"sort"
	"strconv"
	"strings"
	"time"

	"inferroute/internal/gateway"
	"inferroute/internal/metrics"
	"inferroute/internal/mockvllm"
	"inferroute/internal/prefix"
	"inferroute/internal/router"
)

type staticPool struct {
	eps []*gateway.Endpoint
}

func (p *staticPool) Endpoints() []*gateway.Endpoint { return p.eps }

func words(tag string, n int) string {
	parts := make([]string, n)
	for i := 0; i < n; i++ {
		parts[i] = fmt.Sprintf("%s%d", tag, i)
	}
	return strings.Join(parts, " ")
}

type ablationSpec struct {
	name            string
	maxBlocksPerPod int
	ttl             time.Duration
}

type ablationResult struct {
	name             string
	requests         int
	actualHitRatePct float64
	maeTokens        float64
	falseHitPct      float64
	avgTTFT          time.Duration
	p95TTFT          time.Duration
}

func runGroup(spec ablationSpec) ablationResult {
	// 2 finite-VRAM Mock vLLM Pods: each holds 12 KV blocks (192 tokens = ~3 prompts of 64 tokens).
	makeBackend := func() *httptest.Server {
		return httptest.NewServer(mockvllm.NewServer(mockvllm.Config{
			ModelName:     "qwen2.5",
			TTFT:          40 * time.Millisecond,
			TokenInterval: 2 * time.Millisecond,
			DefaultTokens: 2,
			MaxRunning:    4,
			BlockSize:     16,
			MaxKVBlocks:   12,
		}))
	}
	srvA := makeBackend()
	defer srvA.Close()
	srvB := makeBackend()
	defer srvB.Close()

	uA, _ := url.Parse(srvA.URL)
	uB, _ := url.Parse(srvB.URL)
	pool := &staticPool{eps: []*gateway.Endpoint{
		{ID: "pod-a", PodName: "pod-a", URL: uA},
		{ID: "pod-b", PodName: "pod-b", URL: uB},
	}}

	store := metrics.NewStore()
	store.UpdateMetrics("pod-a", metrics.PodMetrics{})
	store.UpdateMetrics("pod-b", metrics.PodMetrics{})

	idx := prefix.NewIndexer(prefix.Config{
		BlockSize:       16,
		MaxBlocksPerPod: spec.maxBlocksPerPod,
		TTL:             spec.ttl,
	})
	rt := router.New(pool, store, router.Config{
		Strategy:      router.StrategyPrefixAware,
		StaleAfter:    10 * time.Second,
		PrefixIndexer: idx,
	})
	gw := gateway.New(rt, gateway.Config{})
	defer gw.Close()
	gwSrv := httptest.NewServer(gw)
	defer gwSrv.Close()

	// 10 distinct 48-token system prompts (> combined VRAM of 2 pods => continuous real LRU eviction).
	tenants := make([]string, 10)
	for i := range tenants {
		tenants[i] = words(fmt.Sprintf("tenant_%d_sys_", i), 48)
	}

	// Deterministic workload:
	// Phase 1: hot tenants 0..3 build cache, then burst of tenants 4..9 causes real VRAM eviction,
	// plus brief idle + direct background noise on pod-a simulating decode KV growth evicting cold entries,
	// then Phase 2 revisits evicted tenants 0..3 and active tenants 6..9.
	var (
		totalPromptTok int
		totalCachedTok int
		maeSum         float64
		predHitReqs    int
		falseHitReqs   int
		ttfts          []time.Duration
		totalReqs      int
	)

	send := func(targetURL, sys, tail string, countStats bool) {
		payload, _ := json.Marshal(map[string]any{
			"model": "qwen2.5",
			"messages": []map[string]string{
				{"role": "system", "content": sys},
				{"role": "user", "content": tail},
			},
			"max_tokens": 2,
			"stream":     false,
		})
		start := time.Now()
		resp, err := http.Post(targetURL+"/v1/chat/completions", "application/json", bytes.NewReader(payload))
		if err != nil {
			panic(err)
		}
		defer resp.Body.Close()
		elapsed := time.Since(start)
		if !countStats {
			return
		}
		pred, _ := strconv.Atoi(resp.Header.Get("X-InferRoute-Predicted-Cached-Tokens"))
		var out struct {
			Usage struct {
				PromptTokens        int `json:"prompt_tokens"`
				PromptTokensDetails struct {
					CachedTokens int `json:"cached_tokens"`
				} `json:"prompt_tokens_details"`
			} `json:"usage"`
		}
		_ = json.NewDecoder(resp.Body).Decode(&out)
		actual := out.Usage.PromptTokensDetails.CachedTokens

		totalReqs++
		totalPromptTok += out.Usage.PromptTokens
		totalCachedTok += actual
		maeSum += math.Abs(float64(pred - actual))
		if pred > 0 {
			predHitReqs++
			if actual == 0 {
				falseHitReqs++
			}
		}
		ttfts = append(ttfts, elapsed)
	}

	// Deterministic multi-phase access trace:
	// Combines real multi-turn hot hits (within TTL) + working-set overflow (LRU drift) + idle eviction (TTL drift).
	trace := []int{
		0, 1, 0, 1, 0, 1, // hot multi-turn hits on 0 & 1
		2, 3, 4, 5, 6, 7, 8, 9, // working-set burst overflows finite 12-block VRAM per pod
		0, 1, 2, 3, // revisit LRU-evicted prefixes -> exposes Group A ghost entries!
		6, 7, 6, 7, // warm 6 & 7
	}

	turn := 0
	for _, tid := range trace {
		turn++
		send(gwSrv.URL, tenants[tid], words(fmt.Sprintf("q_%d_", turn), 16), true)
	}

	// Simulate variable decode KV pressure / untracked eviction during a 180ms idle gap
	// (hits backend directly without gateway knowing -> classic real-world Cache Drift source!).
	time.Sleep(180 * time.Millisecond)
	for n := 0; n < 3; n++ {
		noise := words(fmt.Sprintf("decode_pressure_%d_", n), 64)
		send(srvA.URL, noise, words("n", 16), false)
		send(srvB.URL, noise, words("n", 16), false)
	}

	// Phase 2: revisit previously cached prefixes right after idle + background VRAM pressure,
	// followed by fresh multi-turn hot conversations that MUST still achieve real cache hits!
	phase2 := []int{6, 7, 0, 1, 6, 7, 6, 7, 2, 3, 2, 3, 2, 3}
	for _, tid := range phase2 {
		turn++
		send(gwSrv.URL, tenants[tid], words(fmt.Sprintf("p2_%d_", turn), 16), true)
	}

	sort.Slice(ttfts, func(i, j int) bool { return ttfts[i] < ttfts[j] })
	var sumTTFT time.Duration
	for _, d := range ttfts {
		sumTTFT += d
	}
	p95Idx := int(math.Ceil(0.95*float64(len(ttfts)))) - 1
	if p95Idx < 0 {
		p95Idx = 0
	}

	fhPct := 0.0
	if predHitReqs > 0 {
		fhPct = 100.0 * float64(falseHitReqs) / float64(predHitReqs)
	}
	hitPct := 0.0
	if totalPromptTok > 0 {
		hitPct = 100.0 * float64(totalCachedTok) / float64(totalPromptTok)
	}

	return ablationResult{
		name:             spec.name,
		requests:         totalReqs,
		actualHitRatePct: hitPct,
		maeTokens:        maeSum / float64(totalReqs),
		falseHitPct:      fhPct,
		avgTTFT:          (sumTTFT / time.Duration(len(ttfts))).Round(time.Millisecond),
		p95TTFT:          ttfts[p95Idx].Round(time.Millisecond),
	}
}

func main() {
	groups := []ablationSpec{
		{name: "Group A (No LRU / No TTL)", maxBlocksPerPod: 0, ttl: 0},
		{name: "Group B (LRU=12 only)    ", maxBlocksPerPod: 12, ttl: 0},
		{name: "Group C (LRU=12 + TTL)   ", maxBlocksPerPod: 12, ttl: 150 * time.Millisecond},
	}

	fmt.Println("=== W5 Cache Drift Ablation Experiment (2 Finite-VRAM Pods, MaxKVBlocks=12 each) ===")
	fmt.Printf("%-26s | %9s | %10s | %11s | %8s | %8s\n",
		"Experiment Group", "HitRate%", "MAE(tok)", "FalseHit%", "AvgLat", "P95Lat")
	fmt.Println(strings.Repeat("-", 88))
	for _, g := range groups {
		r := runGroup(g)
		fmt.Printf("%-26s | %8.1f%% | %10.2f | %10.1f%% | %8v | %8v\n",
			r.name, r.actualHitRatePct, r.maeTokens, r.falseHitPct, r.avgTTFT, r.p95TTFT)
	}
}
