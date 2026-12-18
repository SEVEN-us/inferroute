package gateway

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"net"
	"net/http"
	"net/http/httputil"
	"net/url"
	"strconv"
	"strings"
	"sync"
	"time"
)

type proxyBufferPool struct {
	pool sync.Pool
}

func newProxyBufferPool() *proxyBufferPool {
	return &proxyBufferPool{
		pool: sync.Pool{
			New: func() any {
				buf := make([]byte, 32*1024)
				return &buf
			},
		},
	}
}

func (p *proxyBufferPool) Get() []byte {
	return *(p.pool.Get().(*[]byte))
}

func (p *proxyBufferPool) Put(b []byte) {
	if cap(b) >= 32*1024 {
		b = b[:32*1024]
		p.pool.Put(&b)
	}
}

// ErrNoAvailableBackend indicates no healthy inference backend is available.
var ErrNoAvailableBackend = errors.New("no available backend")

// ErrAllBackendsOverloaded indicates all healthy backends crossed hard overload limits.
var ErrAllBackendsOverloaded = errors.New("all backends overloaded")

// Endpoint represents a single upstream inference backend.
type Endpoint struct {
	ID      string
	PodName string
	URL     *url.URL
	// PredictedCachedTokens is the router's estimated prefix cache hit count for observability / MAE experiments.
	PredictedCachedTokens int
	// OnSuccess is an optional idempotent hook invoked once upstream returns HTTP 200 OK
	// (after Prefill succeeds, never before forwarding or on upstream error).
	OnSuccess func()
	// Release is an optional idempotent cleanup hook (e.g. decrementing local inflight count)
	// guaranteed to run via defer when request forwarding ends, disconnects, or aborts.
	Release func()
}

// PromptInfo carries parsed model & canonical prompt text for prefix-aware routing.
type PromptInfo struct {
	Model string
	Text  string
}

type promptCtxKey struct{}

// WithPrompt attaches PromptInfo to a context (useful in tests and Gateway request handling).
func WithPrompt(ctx context.Context, info PromptInfo) context.Context {
	return context.WithValue(ctx, promptCtxKey{}, info)
}

// PromptFromContext extracts PromptInfo attached by Gateway, if present.
func PromptFromContext(ctx context.Context) (PromptInfo, bool) {
	if ctx == nil {
		return PromptInfo{}, false
	}
	info, ok := ctx.Value(promptCtxKey{}).(PromptInfo)
	return info, ok
}

// EndpointLister is an optional interface implemented by dynamic pools for inspection.
type EndpointLister interface {
	Endpoints() []*Endpoint
}

// StateInspector is an optional interface implemented by routers exposing rich Pod load state.
type StateInspector interface {
	DebugState() map[string]any
}

// Selector chooses an upstream backend for an incoming request.
// W1 uses StaticSelector; W2+ swaps in K8s Informer / Load-Aware / Prefix-Aware routers.
type Selector interface {
	Select(ctx context.Context, r *http.Request) (*Endpoint, error)
}

// StaticSelector always selects a fixed backend endpoint (or returns ErrNoAvailableBackend if nil).
type StaticSelector struct {
	ep *Endpoint
}

// NewStaticSelector builds a Selector pointing to a single static URL.
func NewStaticSelector(rawURL string) (*StaticSelector, error) {
	if rawURL == "" {
		return &StaticSelector{}, nil
	}
	u, err := url.Parse(rawURL)
	if err != nil {
		return nil, err
	}
	return &StaticSelector{ep: &Endpoint{ID: "static", URL: u}}, nil
}

func (s *StaticSelector) Select(ctx context.Context, r *http.Request) (*Endpoint, error) {
	if s == nil || s.ep == nil {
		return nil, ErrNoAvailableBackend
	}
	return s.ep, nil
}

func (s *StaticSelector) Endpoints() []*Endpoint {
	if s == nil || s.ep == nil {
		return nil
	}
	return []*Endpoint{s.ep}
}

// Config configures the InferRoute streaming proxy gateway.
type Config struct {
	DialTimeout           time.Duration
	ResponseHeaderTimeout time.Duration
	IdleConnTimeout       time.Duration
	MaxIdleConns          int
	MaxIdleConnsPerHost   int
}

type endpointCtxKey struct{}

// Gateway proxies OpenAI-compatible inference requests to selected backends.
type Gateway struct {
	selector  Selector
	transport *http.Transport
	proxy     *httputil.ReverseProxy
	mux       *http.ServeMux
}

// New creates a new Gateway instance with split timeouts, connection pooling, and immediate SSE flush.
func New(selector Selector, cfg Config) *Gateway {
	if cfg.DialTimeout <= 0 {
		cfg.DialTimeout = 3 * time.Second
	}
	if cfg.ResponseHeaderTimeout <= 0 {
		cfg.ResponseHeaderTimeout = 30 * time.Second
	}
	if cfg.IdleConnTimeout <= 0 {
		cfg.IdleConnTimeout = 90 * time.Second
	}
	if cfg.MaxIdleConns <= 0 {
		cfg.MaxIdleConns = 256
	}
	if cfg.MaxIdleConnsPerHost <= 0 {
		cfg.MaxIdleConnsPerHost = 64
	}

	transport := &http.Transport{
		DialContext: (&net.Dialer{
			Timeout:   cfg.DialTimeout,
			KeepAlive: 30 * time.Second,
		}).DialContext,
		ResponseHeaderTimeout: cfg.ResponseHeaderTimeout,
		IdleConnTimeout:       cfg.IdleConnTimeout,
		MaxIdleConns:          cfg.MaxIdleConns,
		MaxIdleConnsPerHost:   cfg.MaxIdleConnsPerHost,
		DisableCompression:    true,
	}

	g := &Gateway{
		selector:  selector,
		transport: transport,
		mux:       http.NewServeMux(),
	}

	g.proxy = &httputil.ReverseProxy{
		Transport:     transport,
		BufferPool:    newProxyBufferPool(),
		FlushInterval: -1, // Immediate flush on every write for low-TTFT SSE streaming.
		Rewrite: func(pr *httputil.ProxyRequest) {
			ep, _ := pr.In.Context().Value(endpointCtxKey{}).(*Endpoint)
			if ep != nil && ep.URL != nil {
				pr.SetURL(ep.URL)
				pr.SetXForwarded()
			}
		},
		ModifyResponse: func(res *http.Response) error {
			if res.StatusCode == http.StatusOK && res.Request != nil {
				if ep, _ := res.Request.Context().Value(endpointCtxKey{}).(*Endpoint); ep != nil && ep.OnSuccess != nil {
					ep.OnSuccess()
				}
			}
			return nil
		},
		ErrorHandler: func(w http.ResponseWriter, r *http.Request, err error) {
			if errors.Is(err, context.Canceled) || r.Context().Err() != nil {
				return
			}
			var netErr net.Error
			if errors.Is(err, context.DeadlineExceeded) || (errors.As(err, &netErr) && netErr.Timeout()) {
				writeJSONError(w, http.StatusGatewayTimeout, "timeout_error", "upstream response timeout")
				return
			}
			writeJSONError(w, http.StatusBadGateway, "bad_gateway", "upstream backend unavailable")
		},
	}

	g.mux.HandleFunc("/health", g.handleHealth)
	g.mux.HandleFunc("/endpoints", g.handleEndpoints)
	g.mux.HandleFunc("/v1/chat/completions", g.handleChatCompletions)
	return g
}

func (g *Gateway) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	g.mux.ServeHTTP(w, r)
}

// Close releases idle connections held by the shared transport.
func (g *Gateway) Close() {
	if g.transport != nil {
		g.transport.CloseIdleConnections()
	}
}

func (g *Gateway) handleHealth(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write([]byte(`{"status":"ok"}`))
}

func (g *Gateway) handleEndpoints(w http.ResponseWriter, r *http.Request) {
	if insp, ok := g.selector.(StateInspector); ok {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_ = json.NewEncoder(w).Encode(insp.DebugState())
		return
	}
	type epView struct {
		ID      string `json:"id"`
		PodName string `json:"pod_name,omitempty"`
		URL     string `json:"url"`
	}
	views := make([]epView, 0)
	if lister, ok := g.selector.(EndpointLister); ok {
		for _, ep := range lister.Endpoints() {
			if ep != nil && ep.URL != nil {
				views = append(views, epView{ID: ep.ID, PodName: ep.PodName, URL: ep.URL.String()})
			}
		}
	}
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusOK)
	_ = json.NewEncoder(w).Encode(map[string]any{
		"count":     len(views),
		"endpoints": views,
	})
}

func (g *Gateway) handleChatCompletions(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeJSONError(w, http.StatusMethodNotAllowed, "invalid_request_error", "method not allowed")
		return
	}
	if g.selector == nil {
		writeJSONError(w, http.StatusServiceUnavailable, "service_unavailable", "no available inference backend")
		return
	}

	ctx := r.Context()
	if info, ok := extractAndRestorePrompt(r); ok {
		ctx = WithPrompt(ctx, info)
	}

	ep, err := g.selector.Select(ctx, r)
	if errors.Is(err, ErrAllBackendsOverloaded) {
		writeJSONError(w, http.StatusTooManyRequests, "rate_limit_error", "all inference backends overloaded")
		return
	}
	if err != nil || ep == nil || ep.URL == nil {
		writeJSONError(w, http.StatusServiceUnavailable, "service_unavailable", "no available inference backend")
		return
	}
	if ep.Release != nil {
		defer ep.Release()
	}

	if ep.PodName != "" {
		w.Header().Set("X-InferRoute-Backend", ep.PodName+"("+ep.URL.Host+")")
	} else {
		w.Header().Set("X-InferRoute-Backend", ep.URL.Host)
	}
	w.Header().Set("X-InferRoute-Predicted-Cached-Tokens", strconv.Itoa(ep.PredictedCachedTokens))

	// Derive child context from r.Context() so client disconnect cascades to upstream.
	reqWithTarget := r.WithContext(context.WithValue(ctx, endpointCtxKey{}, ep))
	g.proxy.ServeHTTP(w, reqWithTarget)
}

const maxInspectBodyBytes = 4 << 20 // 4 MiB safety cap for body inspection

func extractAndRestorePrompt(r *http.Request) (PromptInfo, bool) {
	if r.Body == nil {
		return PromptInfo{}, false
	}
	raw, err := io.ReadAll(io.LimitReader(r.Body, maxInspectBodyBytes+1))
	_ = r.Body.Close()
	if err != nil {
		r.Body = io.NopCloser(bytes.NewReader(raw))
		return PromptInfo{}, false
	}
	// Restore exact original bytes for upstream ReverseProxy.
	r.Body = io.NopCloser(bytes.NewReader(raw))
	r.ContentLength = int64(len(raw))
	if len(raw) == 0 || len(raw) > maxInspectBodyBytes {
		return PromptInfo{}, false
	}

	var parsed struct {
		Model    string `json:"model"`
		Messages []struct {
			Role    string `json:"role"`
			Content string `json:"content"`
		} `json:"messages"`
		Prompt string `json:"prompt"`
	}
	if err := json.Unmarshal(raw, &parsed); err != nil {
		return PromptInfo{}, false
	}

	var sb strings.Builder
	totalCap := 0
	for _, m := range parsed.Messages {
		totalCap += len(m.Role) + len(m.Content) + 2
	}
	if totalCap > 0 {
		sb.Grow(totalCap)
	}
	for i, m := range parsed.Messages {
		if i > 0 {
			sb.WriteByte(' ')
		}
		sb.WriteString(m.Role)
		sb.WriteByte(':')
		sb.WriteString(m.Content)
	}
	if sb.Len() == 0 && parsed.Prompt != "" {
		sb.WriteString(parsed.Prompt)
	}
	if sb.Len() == 0 {
		return PromptInfo{}, false
	}
	return PromptInfo{
		Model: parsed.Model,
		Text:  sb.String(),
	}, true
}

func writeJSONError(w http.ResponseWriter, status int, errType, message string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(map[string]any{
		"error": map[string]string{
			"type":    errType,
			"message": message,
		},
	})
}
