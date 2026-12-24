package main

import (
	"bytes"
	"context"
	"encoding/csv"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"slices"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"inferroute/internal/bench"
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

type reqSample struct {
	bench.Stream
	workload      string
	strategy      string
	reqIdx        int
	backend       string
	status        int
	streamError   string
	totalMs       float64
	predCached    int
	hasPrediction bool
}

type workloadItem struct {
	sys       string
	user      string
	maxTokens int
}

type workloadDef struct {
	id     string
	title  string
	warmup []workloadItem
	items  []workloadItem
}

type runSummary struct {
	strategy       string
	reqsOK         int
	cacheCount     int
	reqsErr        int
	p50TTFTMs      float64
	p99TTFTMs      float64
	avgTPOTMs      float64
	throughputRPS  float64
	outTokPerSec   float64
	reqHitRatePct  float64
	promHitRatePct float64
	maeTokens      float64
	falseHitPct    float64
}

func (s reqSample) hasCacheMeasurement() bool {
	return s.successful() && s.ValidCache()
}

func scrapeCounters(urls []string) []metrics.PodMetrics {
	readings := make([]metrics.PodMetrics, len(urls))
	for i, u := range urls {
		ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
		m, err := bench.Scrape(ctx, u)
		cancel()
		if err != nil || !m.HasHits || !m.HasQueries || m.PrefixCacheHits < 0 || m.PrefixCacheQueries < m.PrefixCacheHits {
			return nil
		}
		readings[i] = m
	}
	return readings
}

func counterRate(before, after []metrics.PodMetrics) float64 {
	if len(before) != len(after) {
		return math.NaN()
	}
	var hits, queries int64
	for i, m := range after {
		h := m.PrefixCacheHits - before[i].PrefixCacheHits
		q := m.PrefixCacheQueries - before[i].PrefixCacheQueries
		if h < 0 || q < h {
			return math.NaN()
		}
		hits += h
		queries += q
	}
	if queries == 0 {
		return math.NaN()
	}
	return 100 * float64(hits) / float64(queries)
}

func metric(v float64, suffix string) string {
	if math.IsNaN(v) {
		return "N/A"
	}
	return fmt.Sprintf("%.1f%s", v, suffix)
}

func makeRealisticSystemPrompt(tag string, approxBlocks int) string {
	base := fmt.Sprintf("Tenant %s Architecture Guidelines: ", tag)
	var sb strings.Builder
	sb.WriteString(base)
	// Each sentence is ~16 words (~1 block). Repeat to build long realistic shared prompts.
	for i := 0; i < approxBlocks; i++ {
		fmt.Fprintf(&sb, "Section %d for %s defines strict Kubernetes Informer List-Watch consistency, streaming SSE flush rules, and KV cache isolation policy. ", i+1, tag)
	}
	return sb.String()
}

func buildWorkloads(selector string, reqsPerWorkload, promptBlocks, maxOutTokens int) []workloadDef {
	// 1. Multi-Tenant Shared Long Prefix (4 distinct long system prompts)
	sys4 := []string{
		makeRealisticSystemPrompt("Alpha", promptBlocks),
		makeRealisticSystemPrompt("Beta", promptBlocks),
		makeRealisticSystemPrompt("Gamma", promptBlocks),
		makeRealisticSystemPrompt("Delta", promptBlocks),
	}
	shared := make([]workloadItem, reqsPerWorkload)
	for i := 0; i < reqsPerWorkload; i++ {
		shared[i] = workloadItem{
			sys:       sys4[i%len(sys4)],
			user:      fmt.Sprintf("Turn %d: summarize requirement #%d briefly in one short sentence.", i+1, (i%7)+1),
			maxTokens: maxOutTokens,
		}
	}

	// 2. Single Super-Hotspot Burst (seed 1 Pod with viral prompt, then slam with concurrent burst)
	viralSys := makeRealisticSystemPrompt("ViralHotspot", promptBlocks)
	hotspot := make([]workloadItem, reqsPerWorkload)
	for i := 0; i < reqsPerWorkload; i++ {
		hotspot[i] = workloadItem{
			sys:       viralSys,
			user:      fmt.Sprintf("Hotspot request %d: explain item %d concisely.", i+1, i+1),
			maxTokens: maxOutTokens,
		}
	}

	// 3. Random Prompts (zero shared prefix baseline)
	randomItems := make([]workloadItem, reqsPerWorkload)
	for i := 0; i < reqsPerWorkload; i++ {
		randomItems[i] = workloadItem{
			sys:       makeRealisticSystemPrompt(fmt.Sprintf("UniqueReq_%d", i), promptBlocks),
			user:      fmt.Sprintf("Unique question %d: give a concise answer.", i+1),
			maxTokens: maxOutTokens,
		}
	}

	// 4. Mixed Long-Short Requests (half long-input/short-output, half short-input/long-output)
	mixed := make([]workloadItem, reqsPerWorkload)
	for i := 0; i < reqsPerWorkload; i++ {
		if i%2 == 0 {
			mixed[i] = workloadItem{
				sys:       sys4[i%2],
				user:      fmt.Sprintf("Short conclusion for case %d.", i+1),
				maxTokens: maxOutTokens,
			}
		} else {
			mixed[i] = workloadItem{
				sys:       "You are a concise technical writer.",
				user:      fmt.Sprintf("Write a detailed explanation of topic %d.", i+1),
				maxTokens: maxOutTokens * 3,
			}
		}
	}

	all := []workloadDef{
		{id: "shared", title: "1. Multi-Tenant Shared Long Prefix (4 Tenants)", items: shared},
		{
			id:     "hotspot",
			title:  "2. Single Super-Hotspot Burst (Warm 1 Instance -> Concurrent Burst)",
			warmup: []workloadItem{{sys: viralSys, user: "Warmup seed turn: reply OK.", maxTokens: 4}},
			items:  hotspot,
		},
		{id: "random", title: "3. Random Unique Prompts (0% Prefix Sharing Overhead Check)", items: randomItems},
		{id: "mixed", title: "4. Mixed Long/Short Requests", items: mixed},
	}

	if selector == "" || selector == "all" {
		return all
	}
	var filtered []workloadDef
	for _, w := range all {
		if w.id == selector {
			filtered = append(filtered, w)
		}
	}
	return filtered
}

func (s reqSample) successful() bool {
	return s.status == http.StatusOK && s.streamError == ""
}

func runSingleStrategy(
	backendURLs []string,
	model string,
	wl workloadDef,
	strategy router.Strategy,
	concurrency int,
	blockSize int,
	maxBlocksPerPod int,
	prefixTTL time.Duration,
	maxQueuePerPod int64,
	maxKVUsage float64,
	prefixBonus float64,
	headerTimeout, requestTimeout time.Duration,
) (runSummary, []reqSample) {
	eps := make([]*gateway.Endpoint, 0, len(backendURLs))
	store := metrics.NewStore()
	for i, raw := range backendURLs {
		u, err := url.Parse(strings.TrimSpace(raw))
		if err != nil {
			fatalf("invalid backend URL %q: %v", raw, err)
		}
		id := fmt.Sprintf("vllm-%d", i+1)
		eps = append(eps, &gateway.Endpoint{ID: id, PodName: id, URL: u})
	}

	pool := &staticPool{eps: eps}
	scrapeCtx, scrapeCancel := context.WithCancel(context.Background())
	defer scrapeCancel()
	collector := metrics.NewCollector(pool, store, metrics.CollectorConfig{
		Interval: 500 * time.Millisecond,
		Timeout:  2 * time.Second,
	})
	collector.ScrapeOnce(scrapeCtx)
	go collector.Start(scrapeCtx)

	idx := prefix.NewIndexer(prefix.Config{
		BlockSize:       blockSize,
		MaxBlocksPerPod: maxBlocksPerPod,
		TTL:             prefixTTL,
	})
	rt := router.New(pool, store, router.Config{
		Strategy:              strategy,
		StaleAfter:            10 * time.Second,
		PrefixIndexer:         idx,
		PrefixBonusWeight:     prefixBonus,
		MaxQueuePerPod:        maxQueuePerPod,
		MaxKVUsage:            maxKVUsage,
		RejectOnAllOverloaded: false, // Soft fallback so all strategies process identical request count
	})
	gw := gateway.New(rt, gateway.Config{
		DialTimeout:           5 * time.Second,
		ResponseHeaderTimeout: headerTimeout,
		MaxIdleConns:          256,
		MaxIdleConnsPerHost:   128,
	})
	defer gw.Close()
	gwSrv := httptest.NewServer(gw)
	defer gwSrv.Close()

	client := &http.Client{
		Timeout: requestTimeout,
		Transport: &http.Transport{
			MaxIdleConns:        256,
			MaxIdleConnsPerHost: 256,
			DisableCompression:  true,
		},
	}

	sendStream := func(idxNum int, item workloadItem) reqSample {
		payload, _ := json.Marshal(map[string]any{
			"model": model,
			"messages": []map[string]string{
				{"role": "system", "content": item.sys},
				{"role": "user", "content": item.user},
			},
			"max_tokens":     item.maxTokens,
			"temperature":    0.0,
			"stream":         true,
			"stream_options": map[string]bool{"include_usage": true},
		})

		reqStart := time.Now()
		resp, err := client.Post(gwSrv.URL+"/v1/chat/completions", "application/json", bytes.NewReader(payload))
		if err != nil {
			return reqSample{workload: wl.id, strategy: string(strategy), reqIdx: idxNum, status: 0}
		}
		defer resp.Body.Close()

		pred, predErr := strconv.Atoi(resp.Header.Get("X-InferRoute-Predicted-Cached-Tokens"))
		sample := reqSample{
			workload:      wl.id,
			strategy:      string(strategy),
			reqIdx:        idxNum,
			backend:       resp.Header.Get("X-InferRoute-Backend"),
			status:        resp.StatusCode,
			predCached:    pred,
			hasPrediction: predErr == nil && pred >= 0 && (strategy == router.StrategyPrefixAware || strategy == router.StrategyHybrid),
		}
		if resp.StatusCode != http.StatusOK {
			_, _ = io.Copy(io.Discard, resp.Body)
			return sample
		}

		sample.streamError = sample.ReadSSE(resp.Body, reqStart)
		sample.totalMs = float64(time.Since(reqStart).Microseconds()) / 1000
		return sample
	}

	// Sequential warmup (if defined)
	for i, wItem := range wl.warmup {
		sample := sendStream(-(i + 1), wItem)
		if !sample.successful() {
			fatalf("warmup failed: status=%d stream_error=%s", sample.status, sample.streamError)
		}
	}

	before := scrapeCounters(backendURLs)

	type job struct {
		idx  int
		item workloadItem
	}
	jobs := make(chan job, len(wl.items))
	for i, it := range wl.items {
		jobs <- job{idx: i + 1, item: it}
	}
	close(jobs)

	var (
		mu      sync.Mutex
		samples = make([]reqSample, 0, len(wl.items))
		wg      sync.WaitGroup
	)

	start := time.Now()
	for w := 0; w < concurrency; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := range jobs {
				s := sendStream(j.idx, j.item)
				mu.Lock()
				samples = append(samples, s)
				mu.Unlock()
			}
		}()
	}
	wg.Wait()
	elapsed := time.Since(start)

	after := scrapeCounters(backendURLs)

	var (
		ttfts              []float64
		tpotSum            float64
		tpotCount          int
		promptTokSum       int
		cachedTokSum       int
		compTokSum         int
		maeSum             float64
		cacheCount, paired int
		predHits           int
		falseHits          int
		okCount            int
		errCount           int
	)
	for _, s := range samples {
		if !s.successful() {
			errCount++
			continue
		}
		okCount++
		ttfts = append(ttfts, s.TTFTMs)
		if s.TPOTMs > 0 {
			tpotSum += s.TPOTMs
			tpotCount++
		}
		compTokSum += s.CompletionTokens
		if !s.hasCacheMeasurement() {
			continue
		}
		cacheCount++
		promptTokSum += s.PromptTokens
		cachedTokSum += *s.CachedTokens
		if !s.hasPrediction {
			continue
		}
		paired++
		maeSum += math.Abs(float64(s.predCached - *s.CachedTokens))
		if s.predCached > 0 {
			predHits++
			if *s.CachedTokens == 0 {
				falseHits++
			}
		}
	}

	sort.Float64s(ttfts)
	pct := func(p float64) float64 {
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
		return ttfts[i]
	}

	avgTPOT := 0.0
	if tpotCount > 0 {
		avgTPOT = tpotSum / float64(tpotCount)
	}
	reqHitPct := math.NaN()
	if promptTokSum > 0 {
		reqHitPct = 100.0 * float64(cachedTokSum) / float64(promptTokSum)
	}
	promHitPct := counterRate(before, after)
	mae := math.NaN()
	if paired > 0 {
		mae = maeSum / float64(paired)
	}
	fhPct := math.NaN()
	if predHits > 0 {
		fhPct = 100.0 * float64(falseHits) / float64(predHits)
	}

	return runSummary{
		strategy: string(strategy),
		reqsOK:   okCount, cacheCount: cacheCount,
		reqsErr:        errCount,
		p50TTFTMs:      pct(0.50),
		p99TTFTMs:      pct(0.99),
		avgTPOTMs:      avgTPOT,
		throughputRPS:  float64(okCount) / elapsed.Seconds(),
		outTokPerSec:   float64(compTokSum) / elapsed.Seconds(),
		reqHitRatePct:  reqHitPct,
		promHitRatePct: promHitPct,
		maeTokens:      mae,
		falseHitPct:    fhPct,
	}, samples
}

func writeCSV(path string, all []reqSample) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer f.Close()
	w := csv.NewWriter(f)
	defer w.Flush()

	_ = w.Write([]string{
		"workload", "strategy", "req_idx", "backend", "status",
		"ttft_ms", "tpot_ms", "total_ms", "prompt_tokens", "completion_tokens",
		"predicted_cached_tokens", "actual_cached_tokens", "abs_error_tokens", "stream_error",
	})
	for _, s := range all {
		var pred, actual, delta string
		if s.hasPrediction {
			pred = strconv.Itoa(s.predCached)
		}
		if s.hasCacheMeasurement() {
			actual = strconv.Itoa(*s.CachedTokens)
			if s.hasPrediction {
				delta = strconv.Itoa(int(math.Abs(float64(s.predCached - *s.CachedTokens))))
			}
		}
		_ = w.Write([]string{
			s.workload, s.strategy, strconv.Itoa(s.reqIdx), s.backend, strconv.Itoa(s.status),
			fmt.Sprintf("%.2f", s.TTFTMs), fmt.Sprintf("%.2f", s.TPOTMs), fmt.Sprintf("%.2f", s.totalMs),
			strconv.Itoa(s.PromptTokens), strconv.Itoa(s.CompletionTokens),
			pred, actual, delta, s.streamError,
		})
	}
	return w.Error()
}

func main() {
	backendsFlag := flag.String("backends", "", "comma-separated real vLLM URLs (e.g. http://ip1:8000,http://ip2:8000)")
	dryRunMock := flag.Bool("dry-run-mock", false, "spin up 2 local Mock vLLM instances to verify the W9 harness offline")
	model := flag.String("model", "Qwen/Qwen2.5-7B-Instruct", "served model name")
	workloadFlag := flag.String("workload", "all", "workload to run: shared | hotspot | random | mixed | all (mock only)")
	strategyFlag := flag.String("strategy", "all", "strategy to run: rr | least-load | prefix-aware | hybrid | all (mock only)")
	concurrency := flag.Int("concurrency", 8, "concurrent client workers")
	reqsPerWorkload := flag.Int("requests", 32, "number of requests per workload")
	promptBlocks := flag.Int("prompt-blocks", 32, "approximate 16-token blocks in shared system prompt (~32 blocks = ~512 tokens)")
	maxOutTokens := flag.Int("max-tokens", 24, "max output completion tokens per request")
	blockSize := flag.Int("block-size", 16, "vLLM prefix cache block size")
	maxBlocksPerPod := flag.Int("prefix-max-blocks", 2048, "gateway per-Pod LRU block cap")
	prefixTTL := flag.Duration("prefix-ttl", 5*time.Minute, "gateway prefix index TTL")
	maxQueuePerPod := flag.Int64("max-queue-per-pod", 6, "hybrid Stage-1 hard queue threshold per Pod")
	maxKVUsage := flag.Float64("max-kv-usage", 0.90, "hybrid Stage-1 hard KV usage threshold")
	prefixBonus := flag.Float64("prefix-bonus-weight", 8.0, "hybrid Stage-2 soft cache bonus weight")
	headerTimeout := flag.Duration("header-timeout", 90*time.Second, "upstream response header timeout for heavy GPU loads")
	requestTimeout := flag.Duration("request-timeout", 5*time.Minute, "total timeout per request including SSE body")
	csvOut := flag.String("csv", "", "optional path to write raw per-request CSV log")
	flag.Parse()
	if *requestTimeout <= 0 {
		fatalf("-request-timeout must be positive")
	}

	var backendURLs []string
	if *dryRunMock {
		fmt.Println("[DRY-RUN MOCK MODE] Fresh mock pair per workload and strategy")
	} else {
		for _, part := range strings.Split(*backendsFlag, ",") {
			if s := strings.TrimSpace(part); s != "" {
				backendURLs = append(backendURLs, s)
			}
		}
		if len(backendURLs) < 2 {
			fatalf("provide at least 2 comma-separated vLLM URLs via -backends (or use -dry-run-mock)")
		}
	}

	strategies := []router.Strategy{
		router.StrategyRoundRobin,
		router.StrategyLeastLoad,
		router.StrategyPrefixAware,
		router.StrategyHybrid,
	}
	if *strategyFlag != "" && *strategyFlag != "all" {
		selected := router.Strategy(*strategyFlag)
		if !slices.Contains(strategies, selected) {
			fatalf("unknown strategy %q", *strategyFlag)
		}
		strategies = []router.Strategy{selected}
	}

	workloads := buildWorkloads(*workloadFlag, *reqsPerWorkload, *promptBlocks, *maxOutTokens)
	if len(workloads) == 0 {
		fatalf("unknown workload %q", *workloadFlag)
	}

	if !*dryRunMock {
		if len(strategies) != 1 || len(workloads) != 1 {
			fatalf("external backends require one -strategy and one -workload per run; reset both caches between runs")
		}
		fmt.Printf("Backends=%v | cache state unverified: use fresh instances for each run\n", backendURLs)
	}
	fmt.Printf("=== InferRoute W9 Dual-Instance Benchmark ===\nModel=%s | C=%d | Reqs/WL=%d | PromptBlocks=%d\n",
		*model, *concurrency, *reqsPerWorkload, *promptBlocks)

	// Keep backend lifetime scoped to a single pair, including its own warmup.
	runPair := func(wl workloadDef, st router.Strategy) (runSummary, []reqSample) {
		urls := backendURLs
		if *dryRunMock {
			cfg := mockvllm.Config{
				ModelName: *model, TTFT: 60 * time.Millisecond, TokenInterval: 6 * time.Millisecond,
				DefaultTokens: 8, MaxRunning: 2, BlockSize: *blockSize, MaxKVBlocks: 256,
			}
			for range 2 {
				srv := httptest.NewServer(mockvllm.NewServer(cfg))
				defer srv.Close()
				urls = append(urls, srv.URL)
			}
		}
		return runSingleStrategy(
			urls, *model, wl, st, *concurrency, *blockSize, *maxBlocksPerPod,
			*prefixTTL, *maxQueuePerPod, *maxKVUsage, *prefixBonus, *headerTimeout, *requestTimeout,
		)
	}

	var allSamples []reqSample
	for _, wl := range workloads {
		fmt.Printf("\n### %s\n", wl.title)
		fmt.Println("| Strategy | TTFT P50 | TTFT P99 | TPOT | Req/s | Out Tok/s | Hit%(Usage) | Hit%(Prom Δ) | MAE(tok) | FalseHit% | Cache n/OK | Err |")
		fmt.Println("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
		for _, st := range strategies {
			sum, samples := runPair(wl, st)
			allSamples = append(allSamples, samples...)
			fmt.Printf("| `%s` | %.1fms | %.1fms | %.1fms | %.1f | %.1f | %s | %s | %s | %s | %d/%d | %d |\n",
				sum.strategy, sum.p50TTFTMs, sum.p99TTFTMs, sum.avgTPOTMs,
				sum.throughputRPS, sum.outTokPerSec, metric(sum.reqHitRatePct, "%"), metric(sum.promHitRatePct, "%"),
				metric(sum.maeTokens, ""), metric(sum.falseHitPct, "%"), sum.cacheCount, sum.reqsOK, sum.reqsErr)
		}
	}

	if *csvOut != "" {
		if err := writeCSV(*csvOut, allSamples); err != nil {
			fatalf("write CSV %q failed: %v", *csvOut, err)
		}
		fmt.Printf("\nSaved %d per-request records to %s\n", len(allSamples), *csvOut)
	}
}

func fatalf(format string, args ...any) {
	fmt.Fprintf(os.Stderr, "ERROR: "+format+"\n", args...)
	os.Exit(1)
}
