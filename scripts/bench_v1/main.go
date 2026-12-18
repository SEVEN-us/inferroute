package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"math"
	"net/http"
	"net/http/httptest"
	"net/url"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"inferroute/internal/gateway"
	"inferroute/internal/metrics"
	"inferroute/internal/mockvllm"
	"inferroute/internal/prefix"
	"inferroute/internal/router"
)

type fixedPool struct {
	eps []*gateway.Endpoint
}

func (p *fixedPool) Endpoints() []*gateway.Endpoint { return p.eps }

func genWords(tag string, n int) string {
	parts := make([]string, n)
	for i := 0; i < n; i++ {
		parts[i] = fmt.Sprintf("%s%d", tag, i)
	}
	return strings.Join(parts, " ")
}

type workloadItem struct {
	sys  string
	user string
}

type workloadSpec struct {
	name        string
	concurrency int
	maxKVBlocks int
	warmupItems []workloadItem // Optional warm-up before burst (e.g. seeding a single-Pod viral hotspot)
	items       []workloadItem
}

type benchMetrics struct {
	strategy   router.Strategy
	p50TTFT    time.Duration
	p99TTFT    time.Duration
	throughput float64
	hitRatePct float64
	maeTokens  float64
	falseHit   float64
	errRatePct float64
}

func runBenchmark(wl workloadSpec, strategy router.Strategy) benchMetrics {
	// 3 Mock vLLM Pods simulating realistic GPUs (MaxRunning=2 slots per GPU, 140ms full Prefill TTFT).
	const numPods = 3
	backends := make([]*httptest.Server, numPods)
	eps := make([]*gateway.Endpoint, numPods)
	store := metrics.NewStore()

	for i := 0; i < numPods; i++ {
		srv := httptest.NewServer(mockvllm.NewServer(mockvllm.Config{
			ModelName:     "qwen2.5-7b",
			TTFT:          140 * time.Millisecond,
			TokenInterval: 10 * time.Millisecond,
			DefaultTokens: 4,
			MaxRunning:    2,
			BlockSize:     16,
			MaxKVBlocks:   wl.maxKVBlocks,
		}))
		backends[i] = srv
		u, _ := url.Parse(srv.URL)
		id := fmt.Sprintf("pod-%d", i+1)
		eps[i] = &gateway.Endpoint{ID: id, PodName: id, URL: u}
		store.UpdateMetrics(id, metrics.PodMetrics{})
	}
	defer func() {
		for _, b := range backends {
			b.Close()
		}
	}()

	pool := &fixedPool{eps: eps}
	scrapeCtx, scrapeCancel := context.WithCancel(context.Background())
	defer scrapeCancel()
	collector := metrics.NewCollector(pool, store, metrics.CollectorConfig{
		Interval: 80 * time.Millisecond,
		Timeout:  200 * time.Millisecond,
	})
	go collector.Start(scrapeCtx)

	idx := prefix.NewIndexer(prefix.Config{
		BlockSize:       16,
		MaxBlocksPerPod: wl.maxKVBlocks,
		TTL:             30 * time.Second,
	})
	rt := router.New(pool, store, router.Config{
		Strategy:              strategy,
		StaleAfter:            5 * time.Second,
		PrefixIndexer:         idx,
		PrefixBonusWeight:     8.0,
		MaxQueuePerPod:        3,
		MaxKVUsage:            0.95,
		RejectOnAllOverloaded: false, // Soft fallback when all 3 Pods full so throughput/TTFT compare apples-to-apples
	})
	gw := gateway.New(rt, gateway.Config{
		DialTimeout:           2 * time.Second,
		ResponseHeaderTimeout: 10 * time.Second,
	})
	defer gw.Close()
	gwSrv := httptest.NewServer(gw)
	defer gwSrv.Close()

	client := &http.Client{
		Transport: &http.Transport{
			MaxIdleConns:        128,
			MaxIdleConnsPerHost: 128,
			DisableCompression:  true,
		},
	}

	var (
		mu             sync.Mutex
		ttfts          []time.Duration
		totalPromptTok int
		totalCachedTok int
		maeSum         float64
		predHits       int
		falseHits      int
		okCount        int
		errCount       int
	)

	// Run optional warm-up phase sequentially before measuring timed burst workload.
	for _, item := range wl.warmupItems {
		payload, _ := json.Marshal(map[string]any{
			"model": "qwen2.5-7b",
			"messages": []map[string]string{
				{"role": "system", "content": item.sys},
				{"role": "user", "content": item.user},
			},
			"max_tokens": 2,
			"stream":     false,
		})
		if resp, err := client.Post(gwSrv.URL+"/v1/chat/completions", "application/json", bytes.NewReader(payload)); err == nil {
			resp.Body.Close()
		}
	}

	jobs := make(chan workloadItem, len(wl.items))
	for _, it := range wl.items {
		jobs <- it
	}
	close(jobs)

	benchStart := time.Now()
	var wg sync.WaitGroup
	for w := 0; w < wl.concurrency; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for item := range jobs {
				payload, _ := json.Marshal(map[string]any{
					"model": "qwen2.5-7b",
					"messages": []map[string]string{
						{"role": "system", "content": item.sys},
						{"role": "user", "content": item.user},
					},
					"max_tokens":     4,
					"stream":         true,
					"stream_options": map[string]bool{"include_usage": true},
				})
				reqStart := time.Now()
				resp, err := client.Post(gwSrv.URL+"/v1/chat/completions", "application/json", bytes.NewReader(payload))
				if err != nil {
					mu.Lock()
					errCount++
					mu.Unlock()
					continue
				}
				if resp.StatusCode != http.StatusOK {
					resp.Body.Close()
					mu.Lock()
					errCount++
					mu.Unlock()
					continue
				}
				pred, _ := strconv.Atoi(resp.Header.Get("X-InferRoute-Predicted-Cached-Tokens"))

				var (
					ttft      time.Duration
					gotFirst  bool
					promptTok int
					cachedTok int
				)
				sc := bufio.NewScanner(resp.Body)
				for sc.Scan() {
					line := sc.Text()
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
							ttft = time.Since(reqStart)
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
				resp.Body.Close()

				mu.Lock()
				okCount++
				ttfts = append(ttfts, ttft)
				totalPromptTok += promptTok
				totalCachedTok += cachedTok
				maeSum += math.Abs(float64(pred - cachedTok))
				if pred > 0 {
					predHits++
					if cachedTok == 0 {
						falseHits++
					}
				}
				mu.Unlock()
			}
		}()
	}
	wg.Wait()
	elapsed := time.Since(benchStart)

	sort.Slice(ttfts, func(i, j int) bool { return ttfts[i] < ttfts[j] })
	pct := func(p float64) time.Duration {
		if len(ttfts) == 0 {
			return 0
		}
		i := int(math.Ceil(p*float64(len(ttfts)))) - 1
		if i < 0 {
			i = 0
		}
		if i >= len(ttfts) {
			i = len(ttfts) - 1
		}
		return ttfts[i].Round(time.Millisecond)
	}

	totalReqs := okCount + errCount
	hitPct := 0.0
	if totalPromptTok > 0 {
		hitPct = 100.0 * float64(totalCachedTok) / float64(totalPromptTok)
	}
	mae := 0.0
	if okCount > 0 {
		mae = maeSum / float64(okCount)
	}
	fhPct := 0.0
	if predHits > 0 {
		fhPct = 100.0 * float64(falseHits) / float64(predHits)
	}
	errPct := 0.0
	if totalReqs > 0 {
		errPct = 100.0 * float64(errCount) / float64(totalReqs)
	}

	return benchMetrics{
		strategy:   strategy,
		p50TTFT:    pct(0.50),
		p99TTFT:    pct(0.99),
		throughput: float64(okCount) / elapsed.Seconds(),
		hitRatePct: hitPct,
		maeTokens:  mae,
		falseHit:   fhPct,
		errRatePct: errPct,
	}
}

func buildWorkloads() []workloadSpec {
	// 1. Multi-Tenant Shared Long Prefix (3 tenants x 12 turns = 36 reqs, concurrency=6)
	sys3 := []string{genWords("tA_", 48), genWords("tB_", 48), genWords("tC_", 48)}
	var sharedItems []workloadItem
	for i := 0; i < 36; i++ {
		sharedItems = append(sharedItems, workloadItem{
			sys:  sys3[i%3],
			user: genWords(fmt.Sprintf("turn%d_", i), 16),
		})
	}

	// 2. Single Super-Hotspot Prefix Burst (1 viral prefix already warm on Pod 1, then 36 reqs at C=12!)
	viralSys := genWords("viral_hotspot_", 48)
	hotspotWarmup := []workloadItem{{sys: viralSys, user: genWords("seed_", 16)}}
	var hotspotItems []workloadItem
	for i := 0; i < 36; i++ {
		hotspotItems = append(hotspotItems, workloadItem{
			sys:  viralSys,
			user: genWords(fmt.Sprintf("burst%d_", i), 16),
		})
	}

	// 3. Fully Random Prompts (zero prefix sharing, 30 reqs, concurrency=6)
	var randItems []workloadItem
	for i := 0; i < 30; i++ {
		randItems = append(randItems, workloadItem{
			sys:  genWords(fmt.Sprintf("rand_sys_%d_", i), 48),
			user: genWords(fmt.Sprintf("rand_q_%d_", i), 16),
		})
	}

	// 4. Finite-VRAM Eviction Pressure (8 tenants, MaxKVBlocks=12/pod, 40 reqs, concurrency=6)
	sys8 := make([]string, 8)
	for i := range sys8 {
		sys8[i] = genWords(fmt.Sprintf("vram_t%d_", i), 48)
	}
	pattern := []int{0, 1, 2, 0, 1, 2, 3, 4, 5, 6, 7, 3, 4, 5, 0, 1, 2, 0, 1, 2}
	var vramItems []workloadItem
	for round := 0; round < 2; round++ {
		for idx, tid := range pattern {
			vramItems = append(vramItems, workloadItem{
				sys:  sys8[tid],
				user: genWords(fmt.Sprintf("r%d_i%d_", round, idx), 16),
			})
		}
	}

	return []workloadSpec{
		{name: "1. Multi-Tenant Shared Prefix (3 Tenants, C=6)", concurrency: 6, maxKVBlocks: 64, items: sharedItems},
		{name: "2. Single Super-Hotspot Burst (Warm 1 Pod -> C=12)", concurrency: 12, maxKVBlocks: 64, warmupItems: hotspotWarmup, items: hotspotItems},
		{name: "3. Fully Random Prompts (0% Sharing, C=6)", concurrency: 6, maxKVBlocks: 64, items: randItems},
		{name: "4. Finite-VRAM Eviction (8 Tenants, Cap=12, C=6)", concurrency: 6, maxKVBlocks: 12, items: vramItems},
	}
}

func main() {
	strategies := []router.Strategy{
		router.StrategyRoundRobin,
		router.StrategyLeastLoad,
		router.StrategyPrefixAware,
		router.StrategyHybrid,
	}

	fmt.Println("=== InferRoute v1.0 Reproducible 4-Strategy x 4-Workload Benchmark (3 Mock GPUs, MaxRunning=2/Pod) ===")
	for _, wl := range buildWorkloads() {
		fmt.Printf("\n[%s]\n", wl.name)
		fmt.Printf("%-13s | %8s | %8s | %9s | %8s | %8s | %9s | %5s\n",
			"Strategy", "TTFT P50", "TTFT P99", "Req/s", "HitRate%", "MAE(tok)", "FalseHit%", "Err%")
		fmt.Println(strings.Repeat("-", 90))
		for _, st := range strategies {
			m := runBenchmark(wl, st)
			fmt.Printf("%-13s | %8v | %8v | %9.1f | %7.1f%% | %8.2f | %8.1f%% | %4.1f%%\n",
				m.strategy, m.p50TTFT, m.p99TTFT, m.throughput, m.hitRatePct, m.maeTokens, m.falseHit, m.errRatePct)
		}
	}
}
