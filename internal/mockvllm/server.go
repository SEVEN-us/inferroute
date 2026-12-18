package mockvllm

import (
	"container/list"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"inferroute/internal/prefix"
)

// Config controls the simulated inference engine behavior.
type Config struct {
	ModelName     string
	TTFT          time.Duration
	TokenInterval time.Duration
	DefaultTokens int
	MaxRunning    int
	BlockSize     int
	MaxKVBlocks   int
}

// Server simulates a vLLM OpenAI-compatible inference engine with Prometheus metrics.
type Server struct {
	cfg Config
	mux *http.ServeMux

	slots chan struct{}

	running            atomic.Int64
	waiting            atomic.Int64
	canceled           atomic.Int64
	prefixCacheHits    atomic.Int64
	prefixCacheQueries atomic.Int64
	reqSeq             atomic.Uint64

	cacheMu  sync.Mutex
	kvOrder  *list.List // front = MRU, back = LRU (elements hold uint64 blockHash)
	kvBlocks map[uint64]*list.Element
}

// NewServer creates a new mock vLLM server.
func NewServer(cfg Config) *Server {
	if cfg.ModelName == "" {
		cfg.ModelName = "mock-model"
	}
	if cfg.DefaultTokens <= 0 {
		cfg.DefaultTokens = 16
	}
	if cfg.MaxRunning <= 0 {
		cfg.MaxRunning = 4
	}
	if cfg.BlockSize <= 0 {
		cfg.BlockSize = 16
	}
	if cfg.TTFT < 0 {
		cfg.TTFT = 0
	}
	if cfg.TokenInterval < 0 {
		cfg.TokenInterval = 0
	}

	s := &Server{
		cfg:      cfg,
		mux:      http.NewServeMux(),
		slots:    make(chan struct{}, cfg.MaxRunning),
		kvOrder:  list.New(),
		kvBlocks: make(map[uint64]*list.Element),
	}
	s.mux.HandleFunc("/health", s.handleHealth)
	s.mux.HandleFunc("/metrics", s.handleMetrics)
	s.mux.HandleFunc("/v1/chat/completions", s.handleChatCompletions)
	return s
}

func (s *Server) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	s.mux.ServeHTTP(w, r)
}

// CanceledRequests returns the total number of requests aborted due to client disconnect.
func (s *Server) CanceledRequests() int64 {
	return s.canceled.Load()
}

func (s *Server) handleHealth(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write([]byte(`{"status":"ok"}`))
}

func (s *Server) handleMetrics(w http.ResponseWriter, r *http.Request) {
	running := s.running.Load()
	waiting := s.waiting.Load()
	// Model realistic active KV pressure: running slots consume up to 0.75; queuing pushes toward 1.0.
	kvUsage := 0.0
	if running > 0 || waiting > 0 {
		kvUsage = 0.75*(float64(running)/float64(s.cfg.MaxRunning)) + 0.125*float64(waiting)
		if kvUsage > 1.0 {
			kvUsage = 1.0
		}
	}

	w.Header().Set("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
	fmt.Fprintf(w, "# HELP vllm:num_requests_running Number of requests currently running on GPU.\n")
	fmt.Fprintf(w, "# TYPE vllm:num_requests_running gauge\n")
	fmt.Fprintf(w, "vllm:num_requests_running %d\n", running)
	fmt.Fprintf(w, "# HELP vllm:num_requests_waiting Number of requests waiting to be processed.\n")
	fmt.Fprintf(w, "# TYPE vllm:num_requests_waiting gauge\n")
	fmt.Fprintf(w, "vllm:num_requests_waiting %d\n", waiting)
	fmt.Fprintf(w, "# HELP vllm:kv_cache_usage_perc KV-cache usage. 1 means 100 percent usage.\n")
	fmt.Fprintf(w, "# TYPE vllm:kv_cache_usage_perc gauge\n")
	fmt.Fprintf(w, "vllm:kv_cache_usage_perc %.4f\n", kvUsage)
	fmt.Fprintf(w, "# HELP vllm:prefix_cache_hits_total Prefix cache hits, in terms of number of cached tokens.\n")
	fmt.Fprintf(w, "# TYPE vllm:prefix_cache_hits_total counter\n")
	fmt.Fprintf(w, "vllm:prefix_cache_hits_total %d\n", s.prefixCacheHits.Load())
	fmt.Fprintf(w, "# HELP vllm:prefix_cache_queries_total Prefix cache queries, in terms of number of queried tokens.\n")
	fmt.Fprintf(w, "# TYPE vllm:prefix_cache_queries_total counter\n")
	fmt.Fprintf(w, "vllm:prefix_cache_queries_total %d\n", s.prefixCacheQueries.Load())
}

type apiChatRequest struct {
	Model         string            `json:"model"`
	Messages      []apiChatMessage  `json:"messages"`
	MaxTokens     int               `json:"max_tokens,omitempty"`
	Stream        bool              `json:"stream,omitempty"`
	StreamOptions *apiStreamOptions `json:"stream_options,omitempty"`
}

type apiChatMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type apiStreamOptions struct {
	IncludeUsage bool `json:"include_usage"`
}

type apiUsage struct {
	PromptTokens        int                     `json:"prompt_tokens"`
	CompletionTokens    int                     `json:"completion_tokens"`
	TotalTokens         int                     `json:"total_tokens"`
	PromptTokensDetails *apiPromptTokensDetails `json:"prompt_tokens_details,omitempty"`
}

type apiPromptTokensDetails struct {
	CachedTokens int `json:"cached_tokens"`
}

func (s *Server) handleChatCompletions(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}

	var req apiChatRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, "invalid json payload", http.StatusBadRequest)
		return
	}

	ctx := r.Context()
	if ctx.Err() != nil {
		s.canceled.Add(1)
		return
	}

	// Acquire a simulated GPU execution slot; abort cleanly if client disconnects while queued.
	s.waiting.Add(1)
	select {
	case s.slots <- struct{}{}:
		s.waiting.Add(-1)
	case <-ctx.Done():
		s.waiting.Add(-1)
		s.canceled.Add(1)
		return
	}

	s.running.Add(1)
	defer func() {
		s.running.Add(-1)
		<-s.slots
	}()

	// Guard against the select tie-break case where both slot and ctx.Done() were ready.
	if ctx.Err() != nil {
		s.canceled.Add(1)
		return
	}

	model := req.Model
	if model == "" {
		model = s.cfg.ModelName
	}
	numTokens := req.MaxTokens
	if numTokens <= 0 {
		numTokens = s.cfg.DefaultTokens
	}
	promptText := canonicalizeMessages(req.Messages)
	promptTokens := len(prefix.Tokenize(promptText))
	if promptTokens == 0 {
		promptTokens = 1
	}
	hashes := prefix.HashBlocks(model, promptText, s.cfg.BlockSize)
	cachedTokens := s.lookupPrefixCache(hashes, promptTokens)

	s.prefixCacheQueries.Add(int64(promptTokens))
	s.prefixCacheHits.Add(int64(cachedTokens))

	reqID := fmt.Sprintf("chatcmpl-mock-%d", s.reqSeq.Add(1))
	created := time.Now().Unix()

	// Scale simulated Prefill TTFT proportionally to uncached prompt ratio.
	effectiveTTFT := s.effectiveTTFT(promptTokens, cachedTokens)
	if !sleepWithContext(ctx, effectiveTTFT) {
		s.canceled.Add(1)
		return
	}

	// Store computed KV blocks in this Pod's simulated APC cache after Prefill completes.
	s.storePrefixCache(hashes)

	if req.Stream {
		s.serveStreaming(w, ctx, reqID, created, model, promptTokens, cachedTokens, numTokens, req.StreamOptions != nil && req.StreamOptions.IncludeUsage)
		return
	}
	s.serveNonStreaming(w, ctx, reqID, created, model, promptTokens, cachedTokens, numTokens)
}

func (s *Server) lookupPrefixCache(hashes []uint64, promptTokens int) int {
	if len(hashes) == 0 {
		return 0
	}
	s.cacheMu.Lock()
	defer s.cacheMu.Unlock()
	matchedBlocks := 0
	for _, bh := range hashes {
		if elem, ok := s.kvBlocks[bh]; ok {
			s.kvOrder.MoveToFront(elem)
			matchedBlocks++
		} else {
			break
		}
	}
	cached := matchedBlocks * s.cfg.BlockSize
	if cached > promptTokens {
		cached = promptTokens
	}
	return cached
}

func (s *Server) storePrefixCache(hashes []uint64) {
	if len(hashes) == 0 {
		return
	}
	s.cacheMu.Lock()
	defer s.cacheMu.Unlock()
	for _, bh := range hashes {
		if elem, ok := s.kvBlocks[bh]; ok {
			s.kvOrder.MoveToFront(elem)
			continue
		}
		elem := s.kvOrder.PushFront(bh)
		s.kvBlocks[bh] = elem
		if s.cfg.MaxKVBlocks > 0 {
			for s.kvOrder.Len() > s.cfg.MaxKVBlocks {
				oldest := s.kvOrder.Back()
				if oldest == nil {
					break
				}
				oldHash := oldest.Value.(uint64)
				s.kvOrder.Remove(oldest)
				delete(s.kvBlocks, oldHash)
			}
		}
	}
}

func (s *Server) effectiveTTFT(promptTokens, cachedTokens int) time.Duration {
	if s.cfg.TTFT <= 0 || cachedTokens <= 0 || promptTokens <= 0 {
		return s.cfg.TTFT
	}
	uncachedRatio := float64(promptTokens-cachedTokens) / float64(promptTokens)
	if uncachedRatio < 0 {
		uncachedRatio = 0
	}
	scaled := time.Duration(float64(s.cfg.TTFT) * uncachedRatio)
	minFloor := 5 * time.Millisecond
	if s.cfg.TTFT < minFloor {
		minFloor = s.cfg.TTFT
	}
	if scaled < minFloor {
		return minFloor
	}
	return scaled
}

func canonicalizeMessages(messages []apiChatMessage) string {
	var sb strings.Builder
	for i, m := range messages {
		if i > 0 {
			sb.WriteByte(' ')
		}
		sb.WriteString(m.Role)
		sb.WriteByte(':')
		sb.WriteString(m.Content)
	}
	return sb.String()
}

func (s *Server) serveNonStreaming(w http.ResponseWriter, ctx context.Context, reqID string, created int64, model string, promptTokens, cachedTokens, numTokens int) {
	var b strings.Builder
	for i := 0; i < numTokens; i++ {
		if i > 0 {
			if !sleepWithContext(ctx, s.cfg.TokenInterval) {
				s.canceled.Add(1)
				return
			}
			b.WriteByte(' ')
		}
		fmt.Fprintf(&b, "tok%d", i+1)
	}

	resp := map[string]any{
		"id":      reqID,
		"object":  "chat.completion",
		"created": created,
		"model":   model,
		"choices": []map[string]any{
			{
				"index": 0,
				"message": map[string]any{
					"role":    "assistant",
					"content": b.String(),
				},
				"finish_reason": "stop",
			},
		},
		"usage": apiUsage{
			PromptTokens:     promptTokens,
			CompletionTokens: numTokens,
			TotalTokens:      promptTokens + numTokens,
			PromptTokensDetails: &apiPromptTokensDetails{
				CachedTokens: cachedTokens,
			},
		},
	}

	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusOK)
	_ = json.NewEncoder(w).Encode(resp)
}

func (s *Server) serveStreaming(w http.ResponseWriter, ctx context.Context, reqID string, created int64, model string, promptTokens, cachedTokens, numTokens int, includeUsage bool) {
	flusher, ok := w.(http.Flusher)
	if !ok {
		http.Error(w, "streaming unsupported", http.StatusInternalServerError)
		return
	}

	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")
	w.Header().Set("X-Accel-Buffering", "no")
	w.WriteHeader(http.StatusOK)
	flusher.Flush()

	for i := 0; i < numTokens; i++ {
		if i > 0 {
			if !sleepWithContext(ctx, s.cfg.TokenInterval) {
				s.canceled.Add(1)
				return
			}
		}

		tokenText := fmt.Sprintf("tok%d", i+1)
		if i > 0 {
			tokenText = " " + tokenText
		}

		delta := map[string]any{"content": tokenText}
		if i == 0 {
			delta["role"] = "assistant"
		}

		chunk := map[string]any{
			"id":      reqID,
			"object":  "chat.completion.chunk",
			"created": created,
			"model":   model,
			"choices": []map[string]any{
				{
					"index":         0,
					"delta":         delta,
					"finish_reason": nil,
				},
			},
		}
		if err := writeSSEChunk(w, flusher, chunk); err != nil || ctx.Err() != nil {
			s.canceled.Add(1)
			return
		}
	}

	// Emit stop marker chunk.
	stopChunk := map[string]any{
		"id":      reqID,
		"object":  "chat.completion.chunk",
		"created": created,
		"model":   model,
		"choices": []map[string]any{
			{
				"index":         0,
				"delta":         map[string]any{},
				"finish_reason": "stop",
			},
		},
	}
	if err := writeSSEChunk(w, flusher, stopChunk); err != nil || ctx.Err() != nil {
		s.canceled.Add(1)
		return
	}

	// Emit final usage chunk when requested (OpenAI / vLLM contract).
	if includeUsage {
		usageChunk := map[string]any{
			"id":      reqID,
			"object":  "chat.completion.chunk",
			"created": created,
			"model":   model,
			"choices": []any{},
			"usage": apiUsage{
				PromptTokens:     promptTokens,
				CompletionTokens: numTokens,
				TotalTokens:      promptTokens + numTokens,
				PromptTokensDetails: &apiPromptTokensDetails{
					CachedTokens: cachedTokens,
				},
			},
		}
		if err := writeSSEChunk(w, flusher, usageChunk); err != nil || ctx.Err() != nil {
			s.canceled.Add(1)
			return
		}
	}

	if _, err := fmt.Fprint(w, "data: [DONE]\n\n"); err != nil {
		s.canceled.Add(1)
		return
	}
	flusher.Flush()
}

func writeSSEChunk(w http.ResponseWriter, flusher http.Flusher, payload any) error {
	raw, err := json.Marshal(payload)
	if err != nil {
		return err
	}
	if _, err := fmt.Fprintf(w, "data: %s\n\n", raw); err != nil {
		return err
	}
	flusher.Flush()
	return nil
}

func sleepWithContext(ctx context.Context, d time.Duration) bool {
	if d <= 0 {
		return ctx.Err() == nil
	}
	timer := time.NewTimer(d)
	defer timer.Stop()
	select {
	case <-timer.C:
		return ctx.Err() == nil
	case <-ctx.Done():
		return false
	}
}

func estimatePromptTokens(messages []apiChatMessage) int {
	total := 0
	for _, m := range messages {
		total += len(strings.Fields(m.Content))
	}
	if total == 0 {
		return 1
	}
	return total
}
