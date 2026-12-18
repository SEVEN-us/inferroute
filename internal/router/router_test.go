package router

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"sync"
	"testing"
	"time"

	"inferroute/internal/gateway"
	"inferroute/internal/metrics"
	"inferroute/internal/mockvllm"
)

type memLister struct {
	eps []*gateway.Endpoint
}

func (m *memLister) Endpoints() []*gateway.Endpoint { return m.eps }

func mustEndpoint(id, rawURL string) *gateway.Endpoint {
	u, err := url.Parse(rawURL)
	if err != nil {
		panic(err)
	}
	return &gateway.Endpoint{ID: id, PodName: id, URL: u}
}

func TestRoundRobin_EvenDistribution(t *testing.T) {
	lister := &memLister{eps: []*gateway.Endpoint{
		mustEndpoint("pod-a", "http://10.0.0.1:8000"),
		mustEndpoint("pod-b", "http://10.0.0.2:8000"),
		mustEndpoint("pod-c", "http://10.0.0.3:8000"),
	}}
	store := metrics.NewStore()
	rt := New(lister, store, Config{Strategy: StrategyRoundRobin})

	hits := map[string]int{}
	for i := 0; i < 9; i++ {
		ep, err := rt.Select(context.Background(), nil)
		if err != nil {
			t.Fatalf("Select #%d failed: %v", i, err)
		}
		hits[ep.ID]++
		if ep.Release != nil {
			ep.Release()
		}
	}
	if hits["pod-a"] != 3 || hits["pod-b"] != 3 || hits["pod-c"] != 3 {
		t.Fatalf("unexpected RR distribution: %+v", hits)
	}
}

func TestLeastLoad_PicksLowestQueueAndKVPressure(t *testing.T) {
	lister := &memLister{eps: []*gateway.Endpoint{
		mustEndpoint("pod-busy", "http://10.0.0.1:8000"),
		mustEndpoint("pod-idle", "http://10.0.0.2:8000"),
		mustEndpoint("pod-kv-hot", "http://10.0.0.3:8000"),
	}}
	store := metrics.NewStore()
	store.UpdateMetrics("pod-busy", metrics.PodMetrics{Running: 4, Waiting: 6, KVCacheUsage: 0.7})
	store.UpdateMetrics("pod-idle", metrics.PodMetrics{Running: 0, Waiting: 0, KVCacheUsage: 0.1})
	store.UpdateMetrics("pod-kv-hot", metrics.PodMetrics{Running: 1, Waiting: 0, KVCacheUsage: 0.95})

	rt := New(lister, store, Config{
		Strategy:   StrategyLeastLoad,
		StaleAfter: 5 * time.Second,
	})

	ep, err := rt.Select(context.Background(), nil)
	if err != nil {
		t.Fatalf("Select failed: %v", err)
	}
	defer ep.Release()

	if ep.ID != "pod-idle" {
		t.Fatalf("selected %q, want pod-idle", ep.ID)
	}
	if store.Inflight("pod-idle") != 1 {
		t.Fatalf("expected atomic inflight=1 on pod-idle, got %d", store.Inflight("pod-idle"))
	}
}

func TestLeastLoad_BurstConcurrency_AtomicInflightPreventsHerd(t *testing.T) {
	lister := &memLister{eps: []*gateway.Endpoint{
		mustEndpoint("pod-a", "http://10.0.0.1:8000"),
		mustEndpoint("pod-b", "http://10.0.0.2:8000"),
		mustEndpoint("pod-c", "http://10.0.0.3:8000"),
	}}
	store := metrics.NewStore()
	// Metrics frozen inside 1s scrape blind window: pod-a looks completely idle!
	store.UpdateMetrics("pod-a", metrics.PodMetrics{Running: 0, Waiting: 0, KVCacheUsage: 0.0})
	store.UpdateMetrics("pod-b", metrics.PodMetrics{Running: 2, Waiting: 0, KVCacheUsage: 0.0})
	store.UpdateMetrics("pod-c", metrics.PodMetrics{Running: 4, Waiting: 0, KVCacheUsage: 0.0})

	rt := New(lister, store, Config{
		Strategy:   StrategyLeastLoad,
		StaleAfter: 5 * time.Second,
	})

	const burst = 9
	start := make(chan struct{})
	var (
		wg       sync.WaitGroup
		mu       sync.Mutex
		counts   = map[string]int{}
		releases []func()
	)

	for i := 0; i < burst; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			<-start
			ep, err := rt.Select(context.Background(), nil)
			if err != nil {
				t.Errorf("Select failed: %v", err)
				return
			}
			mu.Lock()
			counts[ep.ID]++
			if ep.Release != nil {
				releases = append(releases, ep.Release)
			}
			mu.Unlock()
		}()
	}
	close(start)
	wg.Wait()

	// Without atomic inflight reservation, pod-a would get all 9 requests!
	// With atomic reservation, pod-a should get at most 5 (0+5=5, 2+3=5, 4+1=5 -> balanced!).
	if counts["pod-a"] >= 7 || counts["pod-b"] == 0 {
		t.Fatalf("herd effect occurred despite atomic inflight: counts=%+v", counts)
	}
	if store.Inflight("pod-a")+store.Inflight("pod-b")+store.Inflight("pod-c") != burst {
		t.Fatalf("total inflight mismatch: a=%d b=%d c=%d",
			store.Inflight("pod-a"), store.Inflight("pod-b"), store.Inflight("pod-c"))
	}

	// Releasing all leases (including duplicate call) must cleanly return inflight to 0.
	for _, rel := range releases {
		rel()
		rel() // verify idempotent release
	}
	if store.Inflight("pod-a") != 0 || store.Inflight("pod-b") != 0 || store.Inflight("pod-c") != 0 {
		t.Fatalf("inflight leaked after release: a=%d b=%d c=%d",
			store.Inflight("pod-a"), store.Inflight("pod-b"), store.Inflight("pod-c"))
	}
}

func TestLeastLoad_StaleMetricsPenalizedAndGracefulFallback(t *testing.T) {
	lister := &memLister{eps: []*gateway.Endpoint{
		mustEndpoint("pod-stale", "http://10.0.0.1:8000"),
		mustEndpoint("pod-ok-1", "http://10.0.0.2:8000"),
		mustEndpoint("pod-ok-2", "http://10.0.0.3:8000"),
	}}
	store := metrics.NewStore()
	// pod-stale failed scrape -> must NOT be treated as 0/idle!
	store.MarkScrapeFailed("pod-stale")
	store.UpdateMetrics("pod-ok-1", metrics.PodMetrics{Running: 3, Waiting: 1, KVCacheUsage: 0.4})
	store.UpdateMetrics("pod-ok-2", metrics.PodMetrics{Running: 3, Waiting: 1, KVCacheUsage: 0.4})

	rt := New(lister, store, Config{
		Strategy:   StrategyLeastLoad,
		StaleAfter: 5 * time.Second,
	})

	for i := 0; i < 6; i++ {
		ep, err := rt.Select(context.Background(), nil)
		if err != nil {
			t.Fatalf("Select failed: %v", err)
		}
		if ep.ID == "pod-stale" {
			t.Fatalf("routed to stale pod-stale when healthy pods were available")
		}
		ep.Release()
	}

	// When ALL pods are stale, router must still degrade gracefully to least-inflight (no 503!).
	store.MarkScrapeFailed("pod-ok-1")
	store.MarkScrapeFailed("pod-ok-2")
	var leases []func()
	seen := map[string]int{}
	for i := 0; i < 3; i++ {
		ep, err := rt.Select(context.Background(), nil)
		if err != nil {
			t.Fatalf("expected graceful fallback when all metrics stale, got err: %v", err)
		}
		seen[ep.ID]++
		leases = append(leases, ep.Release)
	}
	for _, rel := range leases {
		rel()
	}
	if len(seen) != 3 {
		t.Fatalf("expected all-stale fallback to spread across 3 pods via inflight, got %+v", seen)
	}
}

func TestGatewayWithLeastLoad_DisconnectAndCrashReleaseInflight(t *testing.T) {
	mock := mockvllm.NewServer(mockvllm.Config{
		ModelName:     "qwen2.5-7b",
		TTFT:          10 * time.Millisecond,
		TokenInterval: 35 * time.Millisecond,
		DefaultTokens: 20,
		MaxRunning:    4,
	})
	backend := httptest.NewServer(mock)
	defer backend.Close()

	lister := &memLister{eps: []*gateway.Endpoint{
		mustEndpoint("pod-1", backend.URL),
	}}
	store := metrics.NewStore()
	store.UpdateMetrics("pod-1", metrics.PodMetrics{Running: 0, Waiting: 0, KVCacheUsage: 0.0})

	rt := New(lister, store, Config{
		Strategy:   StrategyLeastLoad,
		StaleAfter: 5 * time.Second,
	})
	gw := gateway.New(rt, gateway.Config{})
	defer gw.Close()
	gwSrv := httptest.NewServer(gw)
	defer gwSrv.Close()

	// 1. Mid-stream client disconnect must release inflight back to 0.
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	body := `{"model":"qwen2.5-7b","messages":[{"role":"user","content":"cancel inflight test"}],"max_tokens":20,"stream":true}`
	req, _ := http.NewRequestWithContext(ctx, http.MethodPost, gwSrv.URL+"/v1/chat/completions", bytes.NewBufferString(body))
	req.Header.Set("Content-Type", "application/json")

	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("request failed: %v", err)
	}
	if resp.StatusCode != http.StatusOK {
		resp.Body.Close()
		t.Fatalf("status = %d, want 200", resp.StatusCode)
	}
	sawActiveToken := false
	scanner := bufio.NewScanner(resp.Body)
	for scanner.Scan() {
		line := scanner.Text()
		if strings.HasPrefix(line, "data: ") {
			var chunk struct {
				Choices []struct {
					Delta struct {
						Content string `json:"content"`
					} `json:"delta"`
				} `json:"choices"`
			}
			if json.Unmarshal([]byte(strings.TrimPrefix(line, "data: ")), &chunk) == nil &&
				len(chunk.Choices) > 0 && chunk.Choices[0].Delta.Content != "" {
				// While streaming is active, inflight must be 1!
				if got := store.Inflight("pod-1"); got != 1 {
					t.Fatalf("inflight during active stream = %d, want 1", got)
				}
				sawActiveToken = true
				cancel()
				resp.Body.Close()
				break
			}
		}
	}
	if !sawActiveToken {
		t.Fatal("never observed an active streaming token before disconnect")
	}

	deadline := time.Now().Add(400 * time.Millisecond)
	for time.Now().Before(deadline) {
		if store.Inflight("pod-1") == 0 {
			break
		}
		time.Sleep(10 * time.Millisecond)
	}
	if got := store.Inflight("pod-1"); got != 0 {
		t.Fatalf("inflight leaked after client disconnect: got %d, want 0", got)
	}

	// 2. Backend mid-stream crash must also release inflight back to 0.
	crashHit := make(chan int64, 1)
	crashSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		crashHit <- store.Inflight("pod-crash")
		flusher := w.(http.Flusher)
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		_, _ = io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n")
		flusher.Flush()
		if hj, ok := w.(http.Hijacker); ok {
			if conn, _, err := hj.Hijack(); err == nil {
				_ = conn.Close()
			}
		}
	}))
	defer crashSrv.Close()

	lister.eps = []*gateway.Endpoint{mustEndpoint("pod-crash", crashSrv.URL)}
	store.UpdateMetrics("pod-crash", metrics.PodMetrics{})
	resp2, err := http.Post(gwSrv.URL+"/v1/chat/completions", "application/json", bytes.NewBufferString(body))
	if err == nil {
		_, _ = io.ReadAll(resp2.Body)
		resp2.Body.Close()
	}
	select {
	case inf := <-crashHit:
		if inf != 1 {
			t.Fatalf("expected inflight=1 inside crashing backend handler, got %d", inf)
		}
	case <-time.After(300 * time.Millisecond):
		t.Fatal("crashing backend was never reached")
	}
	deadline = time.Now().Add(400 * time.Millisecond)
	for time.Now().Before(deadline) {
		if store.Inflight("pod-crash") == 0 {
			break
		}
		time.Sleep(10 * time.Millisecond)
	}
	if got := store.Inflight("pod-crash"); got != 0 {
		t.Fatalf("inflight leaked after backend mid-stream crash: got %d, want 0", got)
	}
}
