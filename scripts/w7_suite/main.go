package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"runtime"
	"runtime/pprof"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"inferroute/internal/gateway"
	"inferroute/internal/metrics"
	"inferroute/internal/mockvllm"
	"inferroute/internal/prefix"
	"inferroute/internal/router"
)

type dynamicPool struct {
	mu  sync.RWMutex
	eps []*gateway.Endpoint
}

func (p *dynamicPool) Endpoints() []*gateway.Endpoint {
	p.mu.RLock()
	defer p.mu.RUnlock()
	out := make([]*gateway.Endpoint, len(p.eps))
	copy(out, p.eps)
	return out
}

func (p *dynamicPool) Remove(id string) {
	p.mu.Lock()
	defer p.mu.Unlock()
	next := make([]*gateway.Endpoint, 0, len(p.eps))
	for _, ep := range p.eps {
		if ep.ID != id {
			next = append(next, ep)
		}
	}
	p.eps = next
}

func words(tag string, n int) string {
	parts := make([]string, n)
	for i := 0; i < n; i++ {
		parts[i] = fmt.Sprintf("%s%d", tag, i)
	}
	return strings.Join(parts, " ")
}

type groupCfg struct {
	label           string
	useLRU          bool
	useTTL          bool
	useOverload     bool
	strategy        router.Strategy
	maxBlocksPerPod int
	ttl             time.Duration
}

type groupResult struct {
	label        string
	hitRatePct   float64
	maeTokens    float64
	falseHitPct  float64
	p50TTFT      time.Duration
	p99TTFT      time.Duration
	throughput   float64
	indexEntries int
}

// runAblationGroup executes the roadmap A/B/C/D ablation workload:
// 3 finite-VRAM Mock Pods (MaxKVBlocks=12, MaxRunning=2) combining:
// (1) multi-tenant working-set overflow -> tests LRU
// (2) idle gap + untracked VRAM pressure -> tests TTL
// (3) concurrent viral hotspot burst (C=10) -> tests Stage-1 Overload Guard + Stage-2 Hybrid Scoring!
func runAblationGroup(cfg groupCfg) groupResult {
	const numPods = 3
	backends := make([]*httptest.Server, numPods)
	eps := make([]*gateway.Endpoint, numPods)
	store := metrics.NewStore()

	for i := 0; i < numPods; i++ {
		srv := httptest.NewServer(mockvllm.NewServer(mockvllm.Config{
			ModelName:     "qwen2.5-7b",
			TTFT:          100 * time.Millisecond,
			TokenInterval: 8 * time.Millisecond,
			DefaultTokens: 3,
			MaxRunning:    2,
			BlockSize:     16,
			MaxKVBlocks:   12,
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

	pool := &dynamicPool{eps: eps}
	sCtx, sCancel := context.WithCancel(context.Background())
	defer sCancel()
	collector := metrics.NewCollector(pool, store, metrics.CollectorConfig{
		Interval: 80 * time.Millisecond,
		Timeout:  200 * time.Millisecond,
	})
	go collector.Start(sCtx)

	idx := prefix.NewIndexer(prefix.Config{
		BlockSize:       16,
		MaxBlocksPerPod: cfg.maxBlocksPerPod,
		TTL:             cfg.ttl,
	})
	rtCfg := router.Config{
		Strategy:          cfg.strategy,
		StaleAfter:        5 * time.Second,
		PrefixIndexer:     idx,
		PrefixBonusWeight: 8.0,
	}
	if cfg.useOverload {
		rtCfg.MaxQueuePerPod = 3
		rtCfg.MaxKVUsage = 0.90
		rtCfg.RejectOnAllOverloaded = false // soft fallback for apples-to-apples latency measurement
	}
	rt := router.New(pool, store, rtCfg)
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
	)

	sendOne := func(targetURL, sys, tail string, recordStats bool) {
		payload, _ := json.Marshal(map[string]any{
			"model": "qwen2.5-7b",
			"messages": []map[string]string{
				{"role": "system", "content": sys},
				{"role": "user", "content": tail},
			},
			"max_tokens":     3,
			"stream":         true,
			"stream_options": map[string]bool{"include_usage": true},
		})
		start := time.Now()
		resp, err := client.Post(targetURL+"/v1/chat/completions", "application/json", bytes.NewReader(payload))
		if err != nil {
			return
		}
		defer resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			_, _ = io.Copy(io.Discard, resp.Body)
			return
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
		if !recordStats {
			return
		}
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

	tenants := make([]string, 12)
	for i := range tenants {
		tenants[i] = words(fmt.Sprintf("ablation_t%d_", i), 48)
	}

	benchStart := time.Now()

	// Phase 1: Working-set overflow (12 tenants across 3 pods of Cap=12 -> causes real LRU evictions).
	phase1 := []int{0, 1, 2, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 0, 1, 2}
	for i, tid := range phase1 {
		sendOne(gwSrv.URL, tenants[tid], words(fmt.Sprintf("p1_%d_", i), 16), true)
	}

	// Phase 2: Short idle window + direct background VRAM pressure (triggers untracked eviction -> tests TTL!).
	time.Sleep(160 * time.Millisecond)
	for n := 0; n < 3; n++ {
		noise := words(fmt.Sprintf("bg_evict_%d_", n), 64)
		for _, b := range backends {
			sendOne(b.URL, noise, words("bg", 16), false)
		}
	}
	// Revisit previously cached tenants right after idle drift.
	for i, tid := range []int{9, 10, 11, 0, 1, 2} {
		sendOne(gwSrv.URL, tenants[tid], words(fmt.Sprintf("p2_%d_", i), 16), true)
	}

	// Phase 3: Seed ONE Pod with viral hotspot prefix, then unleash 24 concurrent hotspot requests (C=10)!
	viral := words("viral_hot_sys_", 48)
	sendOne(gwSrv.URL, viral, words("seed", 16), true)

	jobs := make(chan int, 24)
	for i := 0; i < 24; i++ {
		jobs <- i
	}
	close(jobs)

	var wg sync.WaitGroup
	for w := 0; w < 10; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := range jobs {
				sendOne(gwSrv.URL, viral, words(fmt.Sprintf("hot_%d_", j), 16), true)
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

	hitPct := 0.0
	if totalPromptTok > 0 {
		hitPct = 100.0 * float64(totalCachedTok) / float64(totalPromptTok)
	}
	fhPct := 0.0
	if predHits > 0 {
		fhPct = 100.0 * float64(falseHits) / float64(predHits)
	}

	return groupResult{
		label:        cfg.label,
		hitRatePct:   hitPct,
		maeTokens:    maeSum / float64(okCount),
		falseHitPct:  fhPct,
		p50TTFT:      pct(0.50),
		p99TTFT:      pct(0.99),
		throughput:   float64(okCount) / elapsed.Seconds(),
		indexEntries: idx.Size(),
	}
}

func runPprofLoadAndCapture(profileDir string) {
	_ = os.MkdirAll(profileDir, 0o755)
	runtime.SetMutexProfileFraction(1)
	runtime.SetBlockProfileRate(1000)

	// Fast mock backends (0ms sleep) so CPU/Heap/Mutex profiles isolate GATEWAY overhead cleanly!
	const numPods = 3
	backends := make([]*httptest.Server, numPods)
	eps := make([]*gateway.Endpoint, numPods)
	store := metrics.NewStore()
	for i := 0; i < numPods; i++ {
		srv := httptest.NewServer(mockvllm.NewServer(mockvllm.Config{
			ModelName:     "qwen2.5-7b",
			TTFT:          0,
			TokenInterval: 0,
			DefaultTokens: 2,
			MaxRunning:    64,
			BlockSize:     16,
			MaxKVBlocks:   512,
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

	pool := &dynamicPool{eps: eps}
	idx := prefix.NewIndexer(prefix.Config{BlockSize: 16, MaxBlocksPerPod: 512, TTL: 5 * time.Minute})
	rt := router.New(pool, store, router.Config{
		Strategy:              router.StrategyHybrid,
		StaleAfter:            10 * time.Second,
		PrefixIndexer:         idx,
		PrefixBonusWeight:     8.0,
		MaxQueuePerPod:        64,
		MaxKVUsage:            0.95,
		RejectOnAllOverloaded: false,
	})
	gw := gateway.New(rt, gateway.Config{
		MaxIdleConns:        256,
		MaxIdleConnsPerHost: 128,
	})
	defer gw.Close()
	gwSrv := httptest.NewServer(gw)
	defer gwSrv.Close()

	// Pre-build 20 realistic ~1024-token system prompts to stress JSON parsing + chained block hashing.
	payloads := make([][]byte, 20)
	for i := range payloads {
		sys := words(fmt.Sprintf("pprof_tenant_%d_", i), 1024)
		p, _ := json.Marshal(map[string]any{
			"model": "qwen2.5-7b",
			"messages": []map[string]string{
				{"role": "system", "content": sys},
				{"role": "user", "content": words("question_", 32)},
			},
			"max_tokens": 2,
			"stream":     false,
		})
		payloads[i] = p
	}

	client := &http.Client{
		Transport: &http.Transport{
			MaxIdleConns:        256,
			MaxIdleConnsPerHost: 256,
			DisableCompression:  true,
		},
	}

	runtime.GC()
	var memBefore runtime.MemStats
	runtime.ReadMemStats(&memBefore)
	gorBefore := runtime.NumGoroutine()

	cpuFile, err := os.Create(filepath.Join(profileDir, "cpu.prof"))
	if err != nil {
		panic(err)
	}
	_ = pprof.StartCPUProfile(cpuFile)

	const totalReqs = 1500
	const workers = 32
	var done atomic.Int64
	start := time.Now()
	var wg sync.WaitGroup
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func(wid int) {
			defer wg.Done()
			for {
				n := int(done.Add(1)) - 1
				if n >= totalReqs {
					return
				}
				resp, err := client.Post(gwSrv.URL+"/v1/chat/completions", "application/json", bytes.NewReader(payloads[n%len(payloads)]))
				if err == nil {
					_, _ = io.Copy(io.Discard, resp.Body)
					resp.Body.Close()
				}
			}
		}(w)
	}
	wg.Wait()
	elapsed := time.Since(start)

	pprof.StopCPUProfile()
	_ = cpuFile.Close()

	// Capture Heap, Mutex, and Goroutine profiles.
	runtime.GC()
	var memAfter runtime.MemStats
	runtime.ReadMemStats(&memAfter)
	time.Sleep(80 * time.Millisecond)
	gorAfter := runtime.NumGoroutine()

	writeProf := func(name string, debug int) {
		f, err := os.Create(filepath.Join(profileDir, name+".prof"))
		if err != nil {
			return
		}
		defer f.Close()
		if p := pprof.Lookup(name); p != nil {
			_ = p.WriteTo(f, debug)
		}
	}
	writeProf("heap", 0)
	writeProf("mutex", 0)
	writeProf("goroutine", 0)

	fmt.Printf("Gateway Stress Profile: %d reqs (1056-tok prompts, C=%d) in %v (%.1f req/s)\n",
		totalReqs, workers, elapsed.Round(time.Millisecond), float64(totalReqs)/elapsed.Seconds())
	fmt.Printf("Heap Inuse: %.2f MB -> %.2f MB | TotalAlloc: %.2f MB | NumGC: %d\n",
		float64(memBefore.HeapInuse)/(1<<20), float64(memAfter.HeapInuse)/(1<<20),
		float64(memAfter.TotalAlloc-memBefore.TotalAlloc)/(1<<20), memAfter.NumGC-memBefore.NumGC)
	fmt.Printf("Goroutines: before=%d -> after=%d (index_entries=%d)\n", gorBefore, gorAfter, idx.Size())
}

func runFaultInjectionSuite() {
	// 1. Mid-traffic Pod removal + index cleanup
	s1 := httptest.NewServer(mockvllm.NewServer(mockvllm.Config{TTFT: 10 * time.Millisecond, DefaultTokens: 2, MaxRunning: 4, BlockSize: 16}))
	s2 := httptest.NewServer(mockvllm.NewServer(mockvllm.Config{TTFT: 10 * time.Millisecond, DefaultTokens: 2, MaxRunning: 4, BlockSize: 16}))
	defer s1.Close()
	defer s2.Close()

	u1, _ := url.Parse(s1.URL)
	u2, _ := url.Parse(s2.URL)
	pool := &dynamicPool{eps: []*gateway.Endpoint{
		{ID: "pod-1", PodName: "pod-1", URL: u1},
		{ID: "pod-2", PodName: "pod-2", URL: u2},
	}}
	store := metrics.NewStore()
	store.UpdateMetrics("pod-1", metrics.PodMetrics{})
	store.UpdateMetrics("pod-2", metrics.PodMetrics{})
	idx := prefix.NewIndexer(prefix.Config{BlockSize: 16, MaxBlocksPerPod: 64, TTL: time.Minute})
	rt := router.New(pool, store, router.Config{
		Strategy:              router.StrategyHybrid,
		StaleAfter:            5 * time.Second,
		PrefixIndexer:         idx,
		MaxQueuePerPod:        2,
		MaxKVUsage:            0.90,
		RejectOnAllOverloaded: true,
	})
	gw := gateway.New(rt, gateway.Config{})
	defer gw.Close()
	gwSrv := httptest.NewServer(gw)
	defer gwSrv.Close()

	body := fmt.Sprintf(`{"model":"qwen","messages":[{"role":"user","content":"%s"}],"max_tokens":2,"stream":false}`, words("fault_", 32))
	resp, err := http.Post(gwSrv.URL+"/v1/chat/completions", "application/json", bytes.NewBufferString(body))
	if err != nil || resp.StatusCode != 200 {
		panic("fault test warmup failed")
	}
	firstPod := resp.Header.Get("X-InferRoute-Backend")
	resp.Body.Close()

	// Fault 1: Remove pod-1 & trigger cleanup -> remaining pod-2 serves 100% traffic with 0 errors.
	pool.Remove("pod-1")
	store.RemovePod("pod-1")
	idx.RemovePod("pod-1")
	resp2, err := http.Post(gwSrv.URL+"/v1/chat/completions", "application/json", bytes.NewBufferString(body))
	if err != nil || resp2.StatusCode != 200 || !strings.Contains(resp2.Header.Get("X-InferRoute-Backend"), "pod-2") {
		panic(fmt.Sprintf("Fault 1 failed: err=%v status=%d", err, resp2.StatusCode))
	}
	resp2.Body.Close()
	fmt.Printf("  [PASS] Fault 1 (Pod removal & index cleanup): initial=%s -> post-removal routed cleanly to pod-2 (HTTP 200)\n", firstPod)

	// Fault 2: All Pods overloaded -> HTTP 429 fast reject!
	store.UpdateMetrics("pod-2", metrics.PodMetrics{Running: 2, Waiting: 2, KVCacheUsage: 0.95})
	resp3, err := http.Post(gwSrv.URL+"/v1/chat/completions", "application/json", bytes.NewBufferString(body))
	if err != nil || resp3.StatusCode != http.StatusTooManyRequests {
		panic(fmt.Sprintf("Fault 2 failed: expected 429, got %d", resp3.StatusCode))
	}
	resp3.Body.Close()
	fmt.Println("  [PASS] Fault 2 (All-Pod overload guard): returned HTTP 429 Too Many Requests immediately")

	// Fault 3: 25 concurrent streaming disconnects -> backend running=0, gateway inflight=0, no goroutine leak!
	store.UpdateMetrics("pod-2", metrics.PodMetrics{Running: 0, Waiting: 0, KVCacheUsage: 0.0})
	slowMock := mockvllm.NewServer(mockvllm.Config{TTFT: 15 * time.Millisecond, TokenInterval: 40 * time.Millisecond, DefaultTokens: 30, MaxRunning: 32})
	slowSrv := httptest.NewServer(slowMock)
	defer slowSrv.Close()
	uSlow, _ := url.Parse(slowSrv.URL)
	pool.eps = []*gateway.Endpoint{{ID: "pod-slow", PodName: "pod-slow", URL: uSlow}}
	store.UpdateMetrics("pod-slow", metrics.PodMetrics{})
	rtHigh := router.New(pool, store, router.Config{
		Strategy:              router.StrategyHybrid,
		StaleAfter:            5 * time.Second,
		PrefixIndexer:         idx,
		MaxQueuePerPod:        64,
		MaxKVUsage:            0.95,
		RejectOnAllOverloaded: true,
	})
	gwCancel := gateway.New(rtHigh, gateway.Config{})
	defer gwCancel.Close()
	gwCancelSrv := httptest.NewServer(gwCancel)
	defer gwCancelSrv.Close()

	gorBase := runtime.NumGoroutine()
	streamBody := `{"model":"qwen","messages":[{"role":"user","content":"cancel storm"}],"max_tokens":30,"stream":true}`
	var wg sync.WaitGroup
	for i := 0; i < 25; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			req, _ := http.NewRequestWithContext(ctx, http.MethodPost, gwCancelSrv.URL+"/v1/chat/completions", bytes.NewBufferString(streamBody))
			req.Header.Set("Content-Type", "application/json")
			r, err := http.DefaultClient.Do(req)
			if err != nil {
				return
			}
			sc := bufio.NewScanner(r.Body)
			for sc.Scan() {
				if strings.HasPrefix(sc.Text(), "data: {") {
					cancel()
					r.Body.Close()
					return
				}
			}
			r.Body.Close()
		}()
	}
	wg.Wait()
	time.Sleep(150 * time.Millisecond)
	gorNow := runtime.NumGoroutine()
	if store.Inflight("pod-slow") != 0 || slowMock.CanceledRequests() < 20 {
		panic(fmt.Sprintf("Fault 3 failed: inflight=%d canceled=%d", store.Inflight("pod-slow"), slowMock.CanceledRequests()))
	}
	fmt.Printf("  [PASS] Fault 3 (25 concurrent mid-stream disconnects): backend canceled=%d/25, inflight=0, goroutines %d->%d\n",
		slowMock.CanceledRequests(), gorBase, gorNow)

	// Fault 4: Slow consumer isolation (1 very slow SSE reader does NOT block fast concurrent requests!)
	slowDone := make(chan struct{})
	go func() {
		defer close(slowDone)
		ctx, cancel := context.WithTimeout(context.Background(), 400*time.Millisecond)
		defer cancel()
		req, _ := http.NewRequestWithContext(ctx, http.MethodPost, gwCancelSrv.URL+"/v1/chat/completions", bytes.NewBufferString(streamBody))
		req.Header.Set("Content-Type", "application/json")
		r, err := http.DefaultClient.Do(req)
		if err != nil {
			return
		}
		defer r.Body.Close()
		buf := make([]byte, 16)
		for {
			if _, err := r.Body.Read(buf); err != nil {
				return
			}
			time.Sleep(120 * time.Millisecond) // artificially slow reader
		}
	}()
	time.Sleep(30 * time.Millisecond)
	fastStart := time.Now()
	fastBody := `{"model":"qwen","messages":[{"role":"user","content":"fast user"}],"max_tokens":2,"stream":false}`
	fResp, err := http.Post(gwCancelSrv.URL+"/v1/chat/completions", "application/json", bytes.NewBufferString(fastBody))
	fastLat := time.Since(fastStart)
	if err != nil || fResp.StatusCode != 200 || fastLat > 250*time.Millisecond {
		panic(fmt.Sprintf("Fault 4 failed: slow consumer blocked fast user! lat=%v err=%v", fastLat, err))
	}
	fResp.Body.Close()
	<-slowDone
	fmt.Printf("  [PASS] Fault 4 (Slow consumer isolation): fast request finished in %v while slow reader stalled\n", fastLat.Round(time.Millisecond))
}

func main() {
	fmt.Println("=== 1. W7 Full A/B/C/D Ablation Experiment ===")
	groups := []groupCfg{
		{label: "A (No LRU/TTL/Guard)", strategy: router.StrategyPrefixAware, maxBlocksPerPod: 0, ttl: 0, useOverload: false},
		{label: "B (+LRU=12)         ", strategy: router.StrategyPrefixAware, maxBlocksPerPod: 12, ttl: 0, useOverload: false},
		{label: "C (+LRU=12 +TTL)    ", strategy: router.StrategyPrefixAware, maxBlocksPerPod: 12, ttl: 150 * time.Millisecond, useOverload: false},
		{label: "D (+LRU+TTL+Hybrid) ", strategy: router.StrategyHybrid, maxBlocksPerPod: 12, ttl: 150 * time.Millisecond, useOverload: true},
	}
	fmt.Printf("%-21s | %8s | %8s | %9s | %8s | %8s | %7s | %7s\n",
		"Group", "HitRate%", "MAE(tok)", "FalseHit%", "TTFT P50", "TTFT P99", "Req/s", "Entries")
	fmt.Println(strings.Repeat("-", 96))
	for _, g := range groups {
		r := runAblationGroup(g)
		fmt.Printf("%-21s | %7.1f%% | %8.2f | %8.1f%% | %8v | %8v | %7.1f | %7d\n",
			r.label, r.hitRatePct, r.maeTokens, r.falseHitPct, r.p50TTFT, r.p99TTFT, r.throughput, r.indexEntries)
	}

	fmt.Println("\n=== 2. W7 Gateway pprof Stress Capture ===")
	runPprofLoadAndCapture("profiles")

	fmt.Println("\n=== 3. W7 Fault Injection Verification ===")
	runFaultInjectionSuite()
}
