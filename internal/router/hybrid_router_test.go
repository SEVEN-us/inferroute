package router

import (
	"bytes"
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"sync"
	"testing"
	"time"

	"inferroute/internal/gateway"
	"inferroute/internal/metrics"
	"inferroute/internal/prefix"
)

func TestHybrid_Stage1HardOverloadGuard_OverflowsHotPrefixToIdlePod(t *testing.T) {
	lister := &memLister{eps: []*gateway.Endpoint{
		mustEndpoint("pod-hot", "http://10.0.0.1:8000"),
		mustEndpoint("pod-idle", "http://10.0.0.2:8000"),
	}}
	store := metrics.NewStore()
	// pod-hot holds the hot prefix, but crossed hard queue limit (waiting=4 >= MaxQueuePerPod=3)!
	store.UpdateMetrics("pod-hot", metrics.PodMetrics{Running: 2, Waiting: 4, KVCacheUsage: 0.5})
	store.UpdateMetrics("pod-idle", metrics.PodMetrics{Running: 0, Waiting: 0, KVCacheUsage: 0.0})

	idx := prefix.NewIndexer(prefix.Config{BlockSize: 16})
	hotPrompt := makeBlockText("hotprefix", 64)
	idx.Record("pod-hot", prefix.HashBlocks("qwen", hotPrompt, 16), time.Now())

	rt := New(lister, store, Config{
		Strategy:              StrategyHybrid,
		StaleAfter:            5 * time.Second,
		PrefixIndexer:         idx,
		PrefixBonusWeight:     100.0, // Even huge cache bonus must NOT override Stage 1 hard guard!
		MaxQueuePerPod:        3,
		MaxKVUsage:            0.90,
		RejectOnAllOverloaded: true,
	})

	ctx := gateway.WithPrompt(context.Background(), gateway.PromptInfo{Model: "qwen", Text: hotPrompt})
	ep, err := rt.Select(ctx, nil)
	if err != nil {
		t.Fatalf("Select failed: %v", err)
	}
	defer ep.Release()

	if ep.ID != "pod-idle" {
		t.Fatalf("expected hard overload guard to overflow from pod-hot to pod-idle, got %q", ep.ID)
	}
	if ep.PredictedCachedTokens != 0 {
		t.Fatalf("overflow target pod-idle should have PredictedCachedTokens=0, got %d", ep.PredictedCachedTokens)
	}
}

func TestHybrid_Stage1KVMemoryGuard_OverflowsWhenKVSaturated(t *testing.T) {
	lister := &memLister{eps: []*gateway.Endpoint{
		mustEndpoint("pod-kv-full", "http://10.0.0.1:8000"),
		mustEndpoint("pod-healthy", "http://10.0.0.2:8000"),
	}}
	store := metrics.NewStore()
	store.UpdateMetrics("pod-kv-full", metrics.PodMetrics{Running: 1, Waiting: 0, KVCacheUsage: 0.94})
	store.UpdateMetrics("pod-healthy", metrics.PodMetrics{Running: 1, Waiting: 0, KVCacheUsage: 0.20})

	idx := prefix.NewIndexer(prefix.Config{BlockSize: 16})
	p := makeBlockText("kvguard", 48)
	idx.Record("pod-kv-full", prefix.HashBlocks("qwen", p, 16), time.Now())

	rt := New(lister, store, Config{
		Strategy:              StrategyHybrid,
		StaleAfter:            5 * time.Second,
		PrefixIndexer:         idx,
		PrefixBonusWeight:     50.0,
		MaxQueuePerPod:        10,
		MaxKVUsage:            0.90,
		RejectOnAllOverloaded: true,
	})

	ctx := gateway.WithPrompt(context.Background(), gateway.PromptInfo{Model: "qwen", Text: p})
	ep, err := rt.Select(ctx, nil)
	if err != nil {
		t.Fatalf("Select failed: %v", err)
	}
	defer ep.Release()

	if ep.ID != "pod-healthy" {
		t.Fatalf("expected KV hard guard (>=0.90) to overflow to pod-healthy, got %q", ep.ID)
	}
}

func TestHybrid_Stage2SoftScoring_BalancesCacheBonusAgainstLoad(t *testing.T) {
	lister := &memLister{eps: []*gateway.Endpoint{
		mustEndpoint("pod-cached", "http://10.0.0.1:8000"),
		mustEndpoint("pod-idle", "http://10.0.0.2:8000"),
	}}
	store := metrics.NewStore()
	idx := prefix.NewIndexer(prefix.Config{BlockSize: 16})

	sys := makeBlockText("longsys", 48)
	tail := makeBlockText("q", 16)
	fullPrompt := sys + " " + tail
	idx.Record("pod-cached", prefix.HashBlocks("qwen", sys, 16), time.Now())

	rt := New(lister, store, Config{
		Strategy:          StrategyHybrid,
		StaleAfter:        5 * time.Second,
		PrefixIndexer:     idx,
		PrefixBonusWeight: 6.0, // 48/64=0.75 => bonus = 4.5
		MaxQueuePerPod:    10,
		MaxKVUsage:        0.95,
	})
	ctx := gateway.WithPrompt(context.Background(), gateway.PromptInfo{Model: "qwen", Text: fullPrompt})

	// Case A: pod-cached lightly loaded (load=1.0 < bonus=4.5 -> net score -3.5 < 0) => picks pod-cached!
	store.UpdateMetrics("pod-cached", metrics.PodMetrics{Running: 1, Waiting: 0, KVCacheUsage: 0.0})
	store.UpdateMetrics("pod-idle", metrics.PodMetrics{Running: 0, Waiting: 0, KVCacheUsage: 0.0})

	ep1, err := rt.Select(ctx, nil)
	if err != nil {
		t.Fatalf("Case A Select failed: %v", err)
	}
	ep1.Release()
	if ep1.ID != "pod-cached" || ep1.PredictedCachedTokens != 48 {
		t.Fatalf("Case A: got pod=%s pred=%d, want pod-cached pred=48", ep1.ID, ep1.PredictedCachedTokens)
	}

	// Case B: pod-cached moderately busy below hard limit (waiting=3, running=2 => load=8.0 > bonus=4.5 -> net +3.5 > 0) => picks pod-idle!
	store.UpdateMetrics("pod-cached", metrics.PodMetrics{Running: 2, Waiting: 3, KVCacheUsage: 0.0})
	store.UpdateMetrics("pod-idle", metrics.PodMetrics{Running: 0, Waiting: 0, KVCacheUsage: 0.0})

	ep2, err := rt.Select(ctx, nil)
	if err != nil {
		t.Fatalf("Case B Select failed: %v", err)
	}
	ep2.Release()
	if ep2.ID != "pod-idle" {
		t.Fatalf("Case B: soft score should prefer pod-idle when queue cost exceeds cache bonus, got %q", ep2.ID)
	}
}

func TestHybrid_AllPodsOverloaded_RejectsWith429ThroughGateway(t *testing.T) {
	lister := &memLister{eps: []*gateway.Endpoint{
		mustEndpoint("pod-a", "http://10.0.0.1:8000"),
		mustEndpoint("pod-b", "http://10.0.0.2:8000"),
	}}
	store := metrics.NewStore()
	store.UpdateMetrics("pod-a", metrics.PodMetrics{Running: 2, Waiting: 4, KVCacheUsage: 0.5})
	store.UpdateMetrics("pod-b", metrics.PodMetrics{Running: 2, Waiting: 4, KVCacheUsage: 0.5})

	rt := New(lister, store, Config{
		Strategy:              StrategyHybrid,
		StaleAfter:            5 * time.Second,
		MaxQueuePerPod:        3,
		MaxKVUsage:            0.90,
		RejectOnAllOverloaded: true,
	})

	// Direct router check returns ErrAllBackendsOverloaded.
	if _, err := rt.Select(context.Background(), nil); !errors.Is(err, gateway.ErrAllBackendsOverloaded) {
		t.Fatalf("expected ErrAllBackendsOverloaded, got %v", err)
	}

	// End-to-end through Gateway returns HTTP 429 Too Many Requests!
	gw := gateway.New(rt, gateway.Config{})
	defer gw.Close()
	gwSrv := httptest.NewServer(gw)
	defer gwSrv.Close()

	body := `{"model":"qwen","messages":[{"role":"user","content":"overloaded check"}],"stream":false}`
	resp, err := http.Post(gwSrv.URL+"/v1/chat/completions", "application/json", bytes.NewBufferString(body))
	if err != nil {
		t.Fatalf("POST failed: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusTooManyRequests {
		t.Fatalf("status = %d, want 429 Too Many Requests", resp.StatusCode)
	}
}

func TestHybrid_HotspotBurst_SpreadsAcrossAllPodsAndReplicatesCache(t *testing.T) {
	lister := &memLister{eps: []*gateway.Endpoint{
		mustEndpoint("pod-a", "http://10.0.0.1:8000"),
		mustEndpoint("pod-b", "http://10.0.0.2:8000"),
		mustEndpoint("pod-c", "http://10.0.0.3:8000"),
	}}
	store := metrics.NewStore()
	for _, id := range []string{"pod-a", "pod-b", "pod-c"} {
		store.UpdateMetrics(id, metrics.PodMetrics{Running: 0, Waiting: 0, KVCacheUsage: 0.0})
	}

	idx := prefix.NewIndexer(prefix.Config{BlockSize: 16})
	hotPrompt := makeBlockText("viral", 64)
	idx.Record("pod-a", prefix.HashBlocks("qwen", hotPrompt, 16), time.Now())

	rt := New(lister, store, Config{
		Strategy:              StrategyHybrid,
		StaleAfter:            5 * time.Second,
		PrefixIndexer:         idx,
		PrefixBonusWeight:     8.0,
		MaxQueuePerPod:        3,
		MaxKVUsage:            0.90,
		RejectOnAllOverloaded: true,
	})

	// Fire 9 concurrent requests carrying the EXACT same hot prefix!
	// Hard limit is 3 per pod -> must spread 3/3/3 instead of slamming all 9 into pod-a!
	ctx := gateway.WithPrompt(context.Background(), gateway.PromptInfo{Model: "qwen", Text: hotPrompt})
	start := make(chan struct{})
	var (
		wg       sync.WaitGroup
		mu       sync.Mutex
		hits     = map[string]int{}
		releases []func()
	)
	for i := 0; i < 9; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			<-start
			ep, err := rt.Select(ctx, nil)
			if err != nil {
				t.Errorf("Select failed: %v", err)
				return
			}
			mu.Lock()
			hits[ep.ID]++
			releases = append(releases, ep.Release)
			mu.Unlock()
		}()
	}
	close(start)
	wg.Wait()
	for _, rel := range releases {
		rel()
	}

	if hits["pod-a"] != 3 || hits["pod-b"] != 3 || hits["pod-c"] != 3 {
		t.Fatalf("expected 3/3/3 hotspot overflow spread, got %+v", hits)
	}
}
