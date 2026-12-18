package router

import (
	"context"
	"math"
	"net/http"
	"sync"
	"sync/atomic"
	"time"

	"inferroute/internal/gateway"
	"inferroute/internal/metrics"
	"inferroute/internal/prefix"
)

// Strategy defines supported routing policies.
type Strategy string

const (
	StrategyRoundRobin  Strategy = "rr"
	StrategyLeastLoad   Strategy = "least-load"
	StrategyPrefixAware Strategy = "prefix-aware"
	StrategyHybrid      Strategy = "hybrid"
)

const (
	stalePenalty    = 1e6
	waitingWeight   = 2.0
	activeWeight    = 1.0
	inflightWeight  = 1.0
	defaultKVWeight = 4.0
	defaultBonus    = 6.0
	defaultStaleTTL = 5 * time.Second
)

// Config configures the routing engine.
type Config struct {
	Strategy              Strategy
	StaleAfter            time.Duration
	KVCacheWeight         float64
	PrefixIndexer         *prefix.Indexer
	PrefixBonusWeight     float64
	MaxQueuePerPod        int64
	MaxKVUsage            float64
	RejectOnAllOverloaded bool
}

// Router selects an upstream inference backend and coordinates atomic inflight reservations.
type Router struct {
	lister gateway.EndpointLister
	store  *metrics.Store
	cfg    Config

	// mu serializes score evaluation + atomic inflight reservation
	// so concurrent burst requests never stampede one Pod.
	mu sync.Mutex
	rr atomic.Uint64

	overloadRejects atomic.Int64
	overflowRoutes  atomic.Int64
}

// New builds a Router backed by an EndpointLister and metrics Store.
func New(lister gateway.EndpointLister, store *metrics.Store, cfg Config) *Router {
	if cfg.Strategy == "" {
		cfg.Strategy = StrategyHybrid
	}
	if cfg.StaleAfter <= 0 {
		cfg.StaleAfter = defaultStaleTTL
	}
	if cfg.KVCacheWeight <= 0 {
		cfg.KVCacheWeight = defaultKVWeight
	}
	if cfg.PrefixBonusWeight <= 0 {
		cfg.PrefixBonusWeight = defaultBonus
	}
	return &Router{
		lister: lister,
		store:  store,
		cfg:    cfg,
	}
}

// Endpoints exposes the live discovered endpoints for inspection.
func (rt *Router) Endpoints() []*gateway.Endpoint {
	if rt.lister == nil {
		return nil
	}
	return rt.lister.Endpoints()
}

// Select chooses a backend according to the configured strategy and reserves an inflight slot.
func (rt *Router) Select(ctx context.Context, r *http.Request) (*gateway.Endpoint, error) {
	eps := rt.Endpoints()
	if len(eps) == 0 {
		return nil, gateway.ErrNoAvailableBackend
	}

	var (
		chosen          *gateway.Endpoint
		predictedCached int
		hashes          []uint64
		promptTokens    int
		selErr          error
	)

	if rt.cfg.PrefixIndexer != nil && (rt.cfg.Strategy == StrategyPrefixAware || rt.cfg.Strategy == StrategyHybrid) {
		if info, ok := gateway.PromptFromContext(ctx); ok {
			hashes, promptTokens = prefix.HashBlocksAndCount(info.Model, info.Text, rt.cfg.PrefixIndexer.BlockSize())
		}
	}

	switch rt.cfg.Strategy {
	case StrategyRoundRobin:
		idx := (rt.rr.Add(1) - 1) % uint64(len(eps))
		chosen = eps[idx]
		if rt.store != nil {
			rt.store.Reserve(chosen.ID)
		}
	case StrategyPrefixAware:
		chosen, predictedCached = rt.selectPrefixAware(eps, hashes)
	case StrategyHybrid:
		chosen, predictedCached, selErr = rt.selectHybrid(eps, hashes, promptTokens)
		if selErr != nil {
			return nil, selErr
		}
	default:
		chosen = rt.selectLeastLoad(eps)
	}

	if chosen == nil {
		return nil, gateway.ErrNoAvailableBackend
	}

	out := *chosen
	out.PredictedCachedTokens = predictedCached

	if rt.store != nil {
		podID := chosen.ID
		out.Release = sync.OnceFunc(func() {
			rt.store.Release(podID)
		})
	}
	if rt.cfg.PrefixIndexer != nil && len(hashes) > 0 {
		podID := chosen.ID
		indexer := rt.cfg.PrefixIndexer
		hashesCopy := hashes
		out.OnSuccess = sync.OnceFunc(func() {
			indexer.Record(podID, hashesCopy, time.Now())
		})
	}
	return &out, nil
}

func (rt *Router) selectHybrid(eps []*gateway.Endpoint, hashes []uint64, promptTokens int) (*gateway.Endpoint, int, error) {
	now := time.Now()

	// Perform prefix index lookup BEFORE acquiring rt.mu to avoid nested lock contention.
	var matches map[string]int
	if rt.cfg.PrefixIndexer != nil && len(hashes) > 0 {
		allowed := make(map[string]struct{}, len(eps))
		for _, ep := range eps {
			allowed[ep.ID] = struct{}{}
		}
		matches = rt.cfg.PrefixIndexer.MatchLongest(hashes, allowed, now)
	}

	rt.mu.Lock()
	defer rt.mu.Unlock()

	// Stage 1: Hard overload guard — disqualify Pods exceeding queue or KV VRAM thresholds.
	candidates := make([]*gateway.Endpoint, 0, len(eps))
	for _, ep := range eps {
		if !rt.isOverloaded(ep.ID, now) {
			candidates = append(candidates, ep)
		}
	}

	if len(candidates) == 0 {
		if rt.cfg.RejectOnAllOverloaded {
			rt.overloadRejects.Add(1)
			return nil, 0, gateway.ErrAllBackendsOverloaded
		}
		candidates = eps
	}

	// Stage 2: Soft tradeoff scoring across non-overloaded candidates.
	n := len(candidates)
	offset := int((rt.rr.Add(1) - 1) % uint64(n))

	var (
		bestEp      *gateway.Endpoint
		bestMatched int
		bestScore   = math.Inf(1)
	)

	for i := 0; i < n; i++ {
		ep := candidates[(offset+i)%n]
		load := rt.scorePod(ep.ID, now)
		matched := 0
		if matches != nil {
			matched = matches[ep.ID]
		}

		bonus := 0.0
		if matched > 0 && promptTokens > 0 {
			ratio := float64(matched) / float64(promptTokens)
			if ratio > 1.0 {
				ratio = 1.0
			}
			bonus = rt.cfg.PrefixBonusWeight * ratio
		}

		score := load - bonus
		if score < bestScore {
			bestScore = score
			bestEp = ep
			bestMatched = matched
		}
	}

	if bestEp == nil {
		return nil, 0, gateway.ErrNoAvailableBackend
	}
	if bestMatched == 0 && len(candidates) < len(eps) && len(hashes) > 0 {
		rt.overflowRoutes.Add(1)
	}
	if rt.store != nil {
		rt.store.Reserve(bestEp.ID)
	}
	return bestEp, bestMatched, nil
}

func (rt *Router) isOverloaded(podID string, now time.Time) bool {
	if rt.store == nil {
		return false
	}
	st := rt.store.Snapshot(podID, now, rt.cfg.StaleAfter)
	// Avoid double-counting requests tracked by both scraped Running and local Inflight.
	effectiveOccupancy := st.Running + st.Waiting
	if st.Inflight > effectiveOccupancy {
		effectiveOccupancy = st.Inflight
	}
	if rt.cfg.MaxQueuePerPod > 0 && effectiveOccupancy >= rt.cfg.MaxQueuePerPod {
		return true
	}
	if rt.cfg.MaxKVUsage > 0 && !st.Stale && st.KVCacheUsage >= rt.cfg.MaxKVUsage {
		return true
	}
	return false
}

func (rt *Router) selectPrefixAware(eps []*gateway.Endpoint, hashes []uint64) (*gateway.Endpoint, int) {
	rt.mu.Lock()
	defer rt.mu.Unlock()

	now := time.Now()
	if rt.cfg.PrefixIndexer == nil || len(hashes) == 0 {
		chosen := rt.selectLeastLoadLocked(eps, now)
		return chosen, 0
	}

	allowed := make(map[string]struct{}, len(eps))
	for _, ep := range eps {
		allowed[ep.ID] = struct{}{}
	}
	matches := rt.cfg.PrefixIndexer.MatchLongest(hashes, allowed, now)

	var (
		bestEp      *gateway.Endpoint
		bestMatched int
		bestLoad    = math.Inf(1)
	)
	n := len(eps)
	offset := int((rt.rr.Add(1) - 1) % uint64(n))

	for i := 0; i < n; i++ {
		ep := eps[(offset+i)%n]
		m := matches[ep.ID]
		if m <= 0 {
			continue
		}
		load := rt.scorePod(ep.ID, now)
		if m > bestMatched || (m == bestMatched && load < bestLoad) {
			bestMatched = m
			bestLoad = load
			bestEp = ep
		}
	}

	if bestEp == nil {
		chosen := rt.selectLeastLoadLocked(eps, now)
		return chosen, 0
	}
	if rt.store != nil {
		rt.store.Reserve(bestEp.ID)
	}
	return bestEp, bestMatched
}

func (rt *Router) selectLeastLoad(eps []*gateway.Endpoint) *gateway.Endpoint {
	rt.mu.Lock()
	defer rt.mu.Unlock()
	return rt.selectLeastLoadLocked(eps, time.Now())
}

func (rt *Router) selectLeastLoadLocked(eps []*gateway.Endpoint, now time.Time) *gateway.Endpoint {
	n := len(eps)
	offset := int((rt.rr.Add(1) - 1) % uint64(n))

	bestIdx := offset
	bestScore := math.Inf(1)

	for i := 0; i < n; i++ {
		idx := (offset + i) % n
		ep := eps[idx]
		score := rt.scorePod(ep.ID, now)
		if score < bestScore {
			bestScore = score
			bestIdx = idx
		}
	}

	chosen := eps[bestIdx]
	if rt.store != nil {
		rt.store.Reserve(chosen.ID)
	}
	return chosen
}

func (rt *Router) scorePod(podID string, now time.Time) float64 {
	if rt.store == nil {
		return 0
	}
	st := rt.store.Snapshot(podID, now, rt.cfg.StaleAfter)
	if st.Stale {
		return stalePenalty + float64(st.Inflight)*inflightWeight
	}
	// Use max(Running, Inflight) so requests already reflected in /metrics are not double-counted,
	// while sudden bursts within the scrape blind window immediately lift the score via Inflight.
	active := st.Running
	if st.Inflight > active {
		active = st.Inflight
	}
	return float64(st.Waiting)*waitingWeight +
		float64(active)*activeWeight +
		st.KVCacheUsage*rt.cfg.KVCacheWeight
}

// DebugState returns live per-Pod routing state for gateway diagnostics (/endpoints).
func (rt *Router) DebugState() map[string]any {
	now := time.Now()
	eps := rt.Endpoints()
	type podView struct {
		ID           string  `json:"id"`
		PodName      string  `json:"pod_name,omitempty"`
		URL          string  `json:"url"`
		Running      int64   `json:"running"`
		Waiting      int64   `json:"waiting"`
		Inflight     int64   `json:"inflight"`
		KVCacheUsage float64 `json:"kv_cache_usage_perc"`
		Stale        bool    `json:"stale"`
		Overloaded   bool    `json:"overloaded"`
	}
	views := make([]podView, 0, len(eps))
	for _, ep := range eps {
		if ep == nil || ep.URL == nil {
			continue
		}
		v := podView{
			ID:      ep.ID,
			PodName: ep.PodName,
			URL:     ep.URL.String(),
		}
		if rt.store != nil {
			st := rt.store.Snapshot(ep.ID, now, rt.cfg.StaleAfter)
			v.Running = st.Running
			v.Waiting = st.Waiting
			v.Inflight = st.Inflight
			v.KVCacheUsage = st.KVCacheUsage
			v.Stale = st.Stale
			v.Overloaded = rt.isOverloaded(ep.ID, now)
		}
		views = append(views, v)
	}
	res := map[string]any{
		"strategy":         rt.cfg.Strategy,
		"count":            len(views),
		"overload_rejects": rt.overloadRejects.Load(),
		"overflow_routes":  rt.overflowRoutes.Load(),
		"endpoints":        views,
	}
	if rt.cfg.PrefixIndexer != nil {
		res["prefix_index_entries"] = rt.cfg.PrefixIndexer.Size()
		res["prefix_lru_evictions"] = rt.cfg.PrefixIndexer.Evictions()
	}
	return res
}
