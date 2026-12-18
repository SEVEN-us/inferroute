package main

import (
	"bufio"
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

type staticPool struct {
	eps []*gateway.Endpoint
}

func (p *staticPool) Endpoints() []*gateway.Endpoint { return p.eps }

type reqSample struct {
	workload     string
	strategy     string
	reqIdx       int
	backend      string
	status       int
	ttftMs       float64
	tpotMs       float64
	totalMs      float64
	promptTok    int
	compTok      int
	predCached   int
	actualCached int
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

func scrapeCounterTotals(urls []string) (hits, queries int64) {
	client := &http.Client{Timeout: 3 * time.Second}
	for _, u := range urls {
		resp, err := client.Get(strings.TrimRight(u, "/") + "/metrics")
		if err != nil {
			continue
		}
		raw, _ := io.ReadAll(io.LimitReader(resp.Body, 2<<20))
		resp.Body.Close()
		if parsed, err := metrics.ParsePrometheus(string(raw)); err == nil {
			hits += parsed.PrefixCacheHits
			queries += parsed.PrefixCacheQueries
		}
	}
	return hits, queries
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
			sys:       makeRealisticSystemPrompt(fmt.Sprintf("UniqueReq_%d_%d", time.Now().UnixNano()%10000, i), promptBlocks),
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
	headerTimeout time.Duration,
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

		pred, _ := strconv.Atoi(resp.Header.Get("X-InferRoute-Predicted-Cached-Tokens"))
		sample := reqSample{
			workload:   wl.id,
			strategy:   string(strategy),
			reqIdx:     idxNum,
			backend:    resp.Header.Get("X-InferRoute-Backend"),
			status:     resp.StatusCode,
			predCached: pred,
		}
		if resp.StatusCode != http.StatusOK {
			_, _ = io.Copy(io.Discard, resp.Body)
			return sample
		}

		var (
			firstTokAt time.Time
			lastTokAt  time.Time
			tokenEvts  int
		)
		sc := bufio.NewScanner(resp.Body)
		sc.Buffer(make([]byte, 64*1024), 1024*1024)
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
					CompletionTokens    int `json:"completion_tokens"`
					PromptTokensDetails *struct {
						CachedTokens int `json:"cached_tokens"`
					} `json:"prompt_tokens_details"`
				} `json:"usage"`
			}
			if json.Unmarshal([]byte(data), &chunk) == nil {
				if len(chunk.Choices) > 0 && chunk.Choices[0].Delta.Content != "" {
					now := time.Now()
					if firstTokAt.IsZero() {
						firstTokAt = now
					}
					lastTokAt = now
					tokenEvts++
				}
				if chunk.Usage != nil {
					sample.promptTok = chunk.Usage.PromptTokens
					sample.compTok = chunk.Usage.CompletionTokens
					if chunk.Usage.PromptTokensDetails != nil {
						sample.actualCached = chunk.Usage.PromptTokensDetails.CachedTokens
					}
				}
			}
		}

		totalDur := time.Since(reqStart)
		sample.totalMs = float64(totalDur.Microseconds()) / 1000.0
		if !firstTokAt.IsZero() {
			sample.ttftMs = float64(firstTokAt.Sub(reqStart).Microseconds()) / 1000.0
			decodeSteps := sample.compTok - 1
			if decodeSteps <= 0 {
				decodeSteps = tokenEvts - 1
			}
			if decodeSteps > 0 && lastTokAt.After(firstTokAt) {
				sample.tpotMs = (float64(lastTokAt.Sub(firstTokAt).Microseconds()) / 1000.0) / float64(decodeSteps)
			}
		} else {
			sample.ttftMs = sample.totalMs
		}
		if sample.compTok == 0 {
			sample.compTok = tokenEvts
		}
		return sample
	}

	// Sequential warmup (if defined)
	for i, wItem := range wl.warmup {
		_ = sendStream(-(i + 1), wItem)
	}

	hitsBefore, queriesBefore := scrapeCounterTotals(backendURLs)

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

	hitsAfter, queriesAfter := scrapeCounterTotals(backendURLs)

	var (
		ttfts        []float64
		tpotSum      float64
		tpotCount    int
		promptTokSum int
		cachedTokSum int
		compTokSum   int
		maeSum       float64
		predHits     int
		falseHits    int
		okCount      int
		errCount     int
	)
	for _, s := range samples {
		if s.status != http.StatusOK {
			errCount++
			continue
		}
		okCount++
		ttfts = append(ttfts, s.ttftMs)
		if s.tpotMs > 0 {
			tpotSum += s.tpotMs
			tpotCount++
		}
		promptTokSum += s.promptTok
		cachedTokSum += s.actualCached
		compTokSum += s.compTok
		maeSum += math.Abs(float64(s.predCached - s.actualCached))
		if s.predCached > 0 {
			predHits++
			if s.actualCached == 0 {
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
	reqHitPct := 0.0
	if promptTokSum > 0 {
		reqHitPct = 100.0 * float64(cachedTokSum) / float64(promptTokSum)
	}
	promHitPct := 0.0
	if dQ := queriesAfter - queriesBefore; dQ > 0 {
		promHitPct = 100.0 * float64(hitsAfter-hitsBefore) / float64(dQ)
	}
	mae := 0.0
	if okCount > 0 {
		mae = maeSum / float64(okCount)
	}
	fhPct := 0.0
	if predHits > 0 {
		fhPct = 100.0 * float64(falseHits) / float64(predHits)
	}

	return runSummary{
		strategy:       string(strategy),
		reqsOK:         okCount,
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
		"predicted_cached_tokens", "actual_cached_tokens", "abs_error_tokens",
	})
	for _, s := range all {
		_ = w.Write([]string{
			s.workload, s.strategy, strconv.Itoa(s.reqIdx), s.backend, strconv.Itoa(s.status),
			fmt.Sprintf("%.2f", s.ttftMs), fmt.Sprintf("%.2f", s.tpotMs), fmt.Sprintf("%.2f", s.totalMs),
			strconv.Itoa(s.promptTok), strconv.Itoa(s.compTok),
			strconv.Itoa(s.predCached), strconv.Itoa(s.actualCached),
			strconv.Itoa(int(math.Abs(float64(s.predCached - s.actualCached)))),
		})
	}
	return w.Error()
}

func main() {
	backendsFlag := flag.String("backends", "", "comma-separated real vLLM URLs (e.g. http://ip1:8000,http://ip2:8000)")
	dryRunMock := flag.Bool("dry-run-mock", false, "spin up 2 local Mock vLLM instances to verify the W9 harness offline")
	model := flag.String("model", "Qwen/Qwen2.5-7B-Instruct", "served model name")
	workloadFlag := flag.String("workload", "all", "workload to run: all | shared | hotspot | random | mixed")
	strategyFlag := flag.String("strategy", "all", "strategy to run: all | rr | least-load | prefix-aware | hybrid (run individually after vLLM restart for strict cold-start fairness)")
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
	csvOut := flag.String("csv", "", "optional path to write raw per-request CSV log")
	flag.Parse()

	var backendURLs []string
	if *dryRunMock {
		m1 := httptest.NewServer(mockvllm.NewServer(mockvllm.Config{
			ModelName: *model, TTFT: 60 * time.Millisecond, TokenInterval: 6 * time.Millisecond,
			DefaultTokens: 8, MaxRunning: 2, BlockSize: *blockSize, MaxKVBlocks: 256,
		}))
		defer m1.Close()
		m2 := httptest.NewServer(mockvllm.NewServer(mockvllm.Config{
			ModelName: *model, TTFT: 60 * time.Millisecond, TokenInterval: 6 * time.Millisecond,
			DefaultTokens: 8, MaxRunning: 2, BlockSize: *blockSize, MaxKVBlocks: 256,
		}))
		defer m2.Close()
		backendURLs = []string{m1.URL, m2.URL}
		fmt.Printf("[DRY-RUN MOCK MODE] Local dual mock vLLM: %v\n", backendURLs)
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
		strategies = []router.Strategy{router.Strategy(*strategyFlag)}
	}

	workloads := buildWorkloads(*workloadFlag, *reqsPerWorkload, *promptBlocks, *maxOutTokens)
	if len(workloads) == 0 {
		fatalf("unknown workload %q", *workloadFlag)
	}

	fmt.Printf("=== InferRoute W9 Dual-Instance Benchmark ===\nBackends=%v | Model=%s | C=%d | Reqs/WL=%d | PromptBlocks=%d\n",
		backendURLs, *model, *concurrency, *reqsPerWorkload, *promptBlocks)

	var allSamples []reqSample
	for _, wl := range workloads {
		fmt.Printf("\n### %s\n", wl.title)
		fmt.Println("| Strategy | TTFT P50 | TTFT P99 | TPOT | Req/s | Out Tok/s | Hit%(Usage) | Hit%(Prom Δ) | MAE(tok) | FalseHit% | Err |")
		fmt.Println("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
		for _, st := range strategies {
			sum, samples := runSingleStrategy(
				backendURLs, *model, wl, st, *concurrency, *blockSize, *maxBlocksPerPod,
				*prefixTTL, *maxQueuePerPod, *maxKVUsage, *prefixBonus, *headerTimeout,
			)
			allSamples = append(allSamples, samples...)
			fmt.Printf("| `%s` | %.1fms | %.1fms | %.1fms | %.1f | %.1f | %.1f%% | %.1f%% | %.1f | %.1f%% | %d |\n",
				sum.strategy, sum.p50TTFTMs, sum.p99TTFTMs, sum.avgTPOTMs,
				sum.throughputRPS, sum.outTokPerSec, sum.reqHitRatePct, sum.promHitRatePct,
				sum.maeTokens, sum.falseHitPct, sum.reqsErr)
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
