package metrics

import (
	"bufio"
	"context"
	"fmt"
	"io"
	"math"
	"net/http"
	"strconv"
	"strings"
	"sync"
	"time"

	"inferroute/internal/gateway"
)

// PodMetrics holds scraped vLLM Prometheus metrics for one Pod.
type PodMetrics struct {
	Running                       int64
	Waiting                       int64
	KVCacheUsage                  float64
	PrefixCacheHits               int64
	PrefixCacheQueries            int64
	HasHits, HasQueries           bool
	HasRunning, HasWaiting, HasKV bool
}

// PodState combines scraped metrics with real-time local inflight reservations.
type PodState struct {
	PodID        string    `json:"pod_id"`
	Running      int64     `json:"running"`
	Waiting      int64     `json:"waiting"`
	Inflight     int64     `json:"inflight"`
	KVCacheUsage float64   `json:"kv_cache_usage_perc"`
	LastUpdate   time.Time `json:"last_update"`
	Stale        bool      `json:"stale"`
}

// ParsePrometheus parses vLLM /metrics Prometheus text format (supporting both plain and labeled lines).
func ParsePrometheus(body string) (PodMetrics, error) {
	var (
		out      PodMetrics
		kvSum    float64
		kvCount  int
		parsedOK bool
	)

	scanner := bufio.NewScanner(strings.NewReader(body))
	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}

		name, valStr, ok := splitMetricLine(line)
		if !ok {
			continue
		}
		val, err := strconv.ParseFloat(valStr, 64)
		if err != nil || math.IsNaN(val) || math.IsInf(val, 0) {
			continue
		}

		switch name {
		case "vllm:num_requests_running":
			out.HasRunning = true
			out.Running += int64(math.Round(val))
			parsedOK = true
		case "vllm:num_requests_waiting":
			out.HasWaiting = true
			out.Waiting += int64(math.Round(val))
			parsedOK = true
		case "vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc":
			out.HasKV = true
			kvSum += val
			kvCount++
			parsedOK = true
		case "vllm:prefix_cache_hits", "vllm:prefix_cache_hits_total":
			out.HasHits = true
			out.PrefixCacheHits += int64(math.Round(val))
			parsedOK = true
		case "vllm:prefix_cache_queries", "vllm:prefix_cache_queries_total":
			out.HasQueries = true
			out.PrefixCacheQueries += int64(math.Round(val))
			parsedOK = true
		}
	}
	if err := scanner.Err(); err != nil {
		return PodMetrics{}, err
	}
	if kvCount > 0 {
		out.KVCacheUsage = kvSum / float64(kvCount)
	}
	if !parsedOK {
		return PodMetrics{}, fmt.Errorf("no recognized vLLM metrics found")
	}
	return out, nil
}

// splitMetricLine extracts the metric name (stripping optional {...} labels) and numeric value.
func splitMetricLine(line string) (name, value string, ok bool) {
	var rest string
	if braceOpen := strings.IndexByte(line, '{'); braceOpen >= 0 {
		braceClose := strings.LastIndexByte(line, '}')
		if braceClose < braceOpen {
			return "", "", false
		}
		name = strings.TrimSpace(line[:braceOpen])
		rest = strings.TrimSpace(line[braceClose+1:])
	} else {
		fields := strings.Fields(line)
		if len(fields) < 2 {
			return "", "", false
		}
		return fields[0], fields[1], true
	}

	fields := strings.Fields(rest)
	if len(fields) < 1 || name == "" {
		return "", "", false
	}
	return name, fields[0], true
}

type podRecord struct {
	running      int64
	waiting      int64
	inflight     int64
	kvCacheUsage float64
	hits         int64
	queries      int64
	lastUpdate   time.Time
	hasScraped   bool
	scrapeFailed bool
}

// Store maintains concurrency-safe Pod load states and real-time local inflight reservations.
type Store struct {
	mu   sync.RWMutex
	pods map[string]*podRecord
}

// NewStore creates an empty concurrency-safe metrics Store.
func NewStore() *Store {
	return &Store{
		pods: make(map[string]*podRecord),
	}
}

func (s *Store) getOrCreateLocked(podID string) *podRecord {
	rec, ok := s.pods[podID]
	if !ok {
		rec = &podRecord{}
		s.pods[podID] = rec
	}
	return rec
}

// UpdateMetrics records freshly scraped vLLM metrics for podID.
func (s *Store) UpdateMetrics(podID string, m PodMetrics) {
	s.mu.Lock()
	defer s.mu.Unlock()
	rec := s.getOrCreateLocked(podID)
	rec.running = m.Running
	rec.waiting = m.Waiting
	rec.kvCacheUsage = m.KVCacheUsage
	rec.hits = m.PrefixCacheHits
	rec.queries = m.PrefixCacheQueries
	rec.lastUpdate = time.Now()
	rec.hasScraped = true
	rec.scrapeFailed = false
}

// MarkScrapeFailed flags podID's metrics as failed/stale without resetting prior values to 0.
func (s *Store) MarkScrapeFailed(podID string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	rec := s.getOrCreateLocked(podID)
	rec.scrapeFailed = true
}

// Reserve atomically increments the local inflight reservation for podID.
func (s *Store) Reserve(podID string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	rec := s.getOrCreateLocked(podID)
	rec.inflight++
}

// Release decrements the local inflight reservation for podID, clamped at 0.
func (s *Store) Release(podID string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	rec, ok := s.pods[podID]
	if !ok {
		return
	}
	if rec.inflight > 0 {
		rec.inflight--
	}
}

// RemovePod evicts all state associated with a deleted or permanently removed Pod.
func (s *Store) RemovePod(podID string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	delete(s.pods, podID)
}

// Inflight returns the current local inflight reservation count for podID.
func (s *Store) Inflight(podID string) int64 {
	s.mu.RLock()
	defer s.mu.RUnlock()
	rec, ok := s.pods[podID]
	if !ok {
		return 0
	}
	return rec.inflight
}

// Snapshot returns a point-in-time state for podID including staleness evaluation.
func (s *Store) Snapshot(podID string, now time.Time, staleAfter time.Duration) PodState {
	s.mu.RLock()
	defer s.mu.RUnlock()
	rec, ok := s.pods[podID]
	if !ok {
		return PodState{PodID: podID, Stale: true}
	}
	stale := !rec.hasScraped || rec.scrapeFailed || (staleAfter > 0 && now.Sub(rec.lastUpdate) > staleAfter)
	return PodState{
		PodID:        podID,
		Running:      rec.running,
		Waiting:      rec.waiting,
		Inflight:     rec.inflight,
		KVCacheUsage: rec.kvCacheUsage,
		LastUpdate:   rec.lastUpdate,
		Stale:        stale,
	}
}

// CollectorConfig controls background /metrics scraping.
type CollectorConfig struct {
	Interval time.Duration
	Timeout  time.Duration
}

// Collector periodically scrapes /metrics from every discovered backend Pod.
type Collector struct {
	lister gateway.EndpointLister
	store  *Store
	cfg    CollectorConfig
	client *http.Client
}

// NewCollector builds a new Prometheus /metrics scraper for backend Pods.
func NewCollector(lister gateway.EndpointLister, store *Store, cfg CollectorConfig) *Collector {
	if cfg.Interval <= 0 {
		cfg.Interval = 1 * time.Second
	}
	if cfg.Timeout <= 0 {
		cfg.Timeout = 500 * time.Millisecond
	}
	return &Collector{
		lister: lister,
		store:  store,
		cfg:    cfg,
		client: &http.Client{Timeout: cfg.Timeout},
	}
}

// Start runs periodic scraping until ctx is canceled.
func (c *Collector) Start(ctx context.Context) {
	c.ScrapeOnce(ctx)
	ticker := time.NewTicker(c.cfg.Interval)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			c.ScrapeOnce(ctx)
		}
	}
}

// ScrapeOnce scrapes all current endpoints concurrently.
func (c *Collector) ScrapeOnce(ctx context.Context) {
	if c.lister == nil || c.store == nil {
		return
	}
	eps := c.lister.Endpoints()
	var wg sync.WaitGroup
	for _, ep := range eps {
		if ep == nil || ep.URL == nil {
			continue
		}
		wg.Add(1)
		go func(ep *gateway.Endpoint) {
			defer wg.Done()
			c.scrapeOne(ctx, ep)
		}(ep)
	}
	wg.Wait()
}

func (c *Collector) scrapeOne(ctx context.Context, ep *gateway.Endpoint) {
	reqCtx, cancel := context.WithTimeout(ctx, c.cfg.Timeout)
	defer cancel()

	metricsURL := strings.TrimRight(ep.URL.String(), "/") + "/metrics"
	req, err := http.NewRequestWithContext(reqCtx, http.MethodGet, metricsURL, nil)
	if err != nil {
		c.store.MarkScrapeFailed(ep.ID)
		return
	}

	resp, err := c.client.Do(req)
	if err != nil {
		c.store.MarkScrapeFailed(ep.ID)
		return
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		_, _ = io.Copy(io.Discard, resp.Body)
		c.store.MarkScrapeFailed(ep.ID)
		return
	}

	raw, err := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if err != nil {
		c.store.MarkScrapeFailed(ep.ID)
		return
	}

	parsed, err := ParsePrometheus(string(raw))
	if err != nil {
		c.store.MarkScrapeFailed(ep.ID)
		return
	}
	c.store.UpdateMetrics(ep.ID, parsed)
}
