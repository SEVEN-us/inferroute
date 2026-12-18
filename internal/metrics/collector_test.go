package metrics

import (
	"context"
	"net/http"
	"net/http/httptest"
	"net/url"
	"sync"
	"testing"
	"time"

	"inferroute/internal/gateway"
	"inferroute/internal/mockvllm"
)

type staticLister struct {
	eps []*gateway.Endpoint
}

func (l *staticLister) Endpoints() []*gateway.Endpoint { return l.eps }

func TestParsePrometheusMetrics_PlainAndLabeled(t *testing.T) {
	t.Run("plain mock vllm format", func(t *testing.T) {
		raw := `
# HELP vllm:num_requests_running Number running
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running 3
vllm:num_requests_waiting 5
vllm:kv_cache_usage_perc 0.6250
vllm:prefix_cache_hits_total 2048
vllm:prefix_cache_queries_total 4096
`
		got, err := ParsePrometheus(raw)
		if err != nil {
			t.Fatalf("ParsePrometheus failed: %v", err)
		}
		if got.Running != 3 || got.Waiting != 5 || got.KVCacheUsage != 0.625 || got.PrefixCacheHits != 2048 || got.PrefixCacheQueries != 4096 {
			t.Fatalf("unexpected parsed metrics: %+v", got)
		}
	})

	t.Run("real vllm labeled format", func(t *testing.T) {
		raw := `
vllm:num_requests_running{engine="0",model_name="Qwen/Qwen2.5-1.5B"} 2.0
vllm:num_requests_waiting{engine="0",model_name="Qwen/Qwen2.5-1.5B"} 7.0
vllm:kv_cache_usage_perc{engine="0",model_name="Qwen/Qwen2.5-1.5B"} 0.85
vllm:prefix_cache_hits{engine="0",model_name="Qwen/Qwen2.5-1.5B"} 1024.0
vllm:prefix_cache_queries{engine="0",model_name="Qwen/Qwen2.5-1.5B"} 2048.0
`
		got, err := ParsePrometheus(raw)
		if err != nil {
			t.Fatalf("ParsePrometheus labeled failed: %v", err)
		}
		if got.Running != 2 || got.Waiting != 7 || got.KVCacheUsage != 0.85 || got.PrefixCacheHits != 1024 || got.PrefixCacheQueries != 2048 {
			t.Fatalf("unexpected labeled metrics: %+v", got)
		}
	})
}

func TestStore_InflightReserveReleaseAndCleanup(t *testing.T) {
	store := NewStore()
	var wg sync.WaitGroup
	for i := 0; i < 50; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			store.Reserve("pod-a")
			time.Sleep(time.Millisecond)
			store.Release("pod-a")
		}()
	}
	wg.Wait()

	if got := store.Inflight("pod-a"); got != 0 {
		t.Fatalf("inflight after balanced reserve/release = %d, want 0", got)
	}
	// Extra release must never underflow below 0.
	store.Release("pod-a")
	if got := store.Inflight("pod-a"); got != 0 {
		t.Fatalf("inflight underflowed to %d", got)
	}

	store.UpdateMetrics("pod-a", PodMetrics{Running: 2, Waiting: 1, KVCacheUsage: 0.5})
	st := store.Snapshot("pod-a", time.Now(), 5*time.Second)
	if st.Stale || st.Running != 2 || st.Waiting != 1 {
		t.Fatalf("expected fresh snapshot, got %+v", st)
	}

	// Stale check after TTL expires.
	staleSnap := store.Snapshot("pod-a", time.Now().Add(10*time.Second), 5*time.Second)
	if !staleSnap.Stale {
		t.Fatalf("expected snapshot to be stale after 10s > 5s TTL")
	}

	store.RemovePod("pod-a")
	afterRemove := store.Snapshot("pod-a", time.Now(), 5*time.Second)
	if !afterRemove.Stale || afterRemove.Running != 0 {
		t.Fatalf("expected cleared state after RemovePod, got %+v", afterRemove)
	}
}

func TestCollector_ScrapesHealthyAndMarksFailedStale(t *testing.T) {
	healthySrv := httptest.NewServer(mockvllm.NewServer(mockvllm.Config{MaxRunning: 4}))
	defer healthySrv.Close()

	failingSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, "overloaded", http.StatusInternalServerError)
	}))
	defer failingSrv.Close()

	u1, _ := url.Parse(healthySrv.URL)
	u2, _ := url.Parse(failingSrv.URL)
	lister := &staticLister{eps: []*gateway.Endpoint{
		{ID: "pod-ok", PodName: "mock-ok", URL: u1},
		{ID: "pod-fail", PodName: "mock-fail", URL: u2},
	}}

	store := NewStore()
	// Seed pod-fail with prior metrics; failed scrape must mark it stale instead of resetting to 0.
	store.UpdateMetrics("pod-fail", PodMetrics{Running: 3, Waiting: 4, KVCacheUsage: 0.9})

	collector := NewCollector(lister, store, CollectorConfig{
		Interval: 50 * time.Millisecond,
		Timeout:  200 * time.Millisecond,
	})
	collector.ScrapeOnce(context.Background())

	okSnap := store.Snapshot("pod-ok", time.Now(), 5*time.Second)
	if okSnap.Stale {
		t.Fatalf("expected pod-ok to have fresh scraped metrics, got %+v", okSnap)
	}

	failSnap := store.Snapshot("pod-fail", time.Now(), 5*time.Second)
	if !failSnap.Stale {
		t.Fatalf("expected pod-fail to be marked stale after 500 scrape failure, got %+v", failSnap)
	}
}
