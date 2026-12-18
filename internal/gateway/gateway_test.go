package gateway

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"runtime"
	"strings"
	"testing"
	"time"

	"inferroute/internal/mockvllm"
)

func buildChatBody(stream bool, maxTokens int, includeUsage bool) []byte {
	payload := map[string]any{
		"model": "qwen2.5-7b",
		"messages": []map[string]string{
			{"role": "user", "content": "hello inferroute gateway"},
		},
		"max_tokens": maxTokens,
		"stream":     stream,
	}
	if includeUsage {
		payload["stream_options"] = map[string]bool{"include_usage": true}
	}
	raw, _ := json.Marshal(payload)
	return raw
}

func newTestGatewayServer(t *testing.T, backendURL string, cfg Config) *httptest.Server {
	t.Helper()
	sel, err := NewStaticSelector(backendURL)
	if err != nil {
		t.Fatalf("NewStaticSelector(%q) failed: %v", backendURL, err)
	}
	gw := New(sel, cfg)
	srv := httptest.NewServer(gw)
	t.Cleanup(func() {
		srv.Close()
		gw.Close()
	})
	return srv
}

func TestGateway_Health(t *testing.T) {
	gwSrv := newTestGatewayServer(t, "", Config{})

	resp, err := http.Get(gwSrv.URL + "/health")
	if err != nil {
		t.Fatalf("GET /health failed: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("GET /health status = %d, want 200", resp.StatusCode)
	}
}

func TestGateway_NonStreamingPassThrough(t *testing.T) {
	backend := httptest.NewServer(mockvllm.NewServer(mockvllm.Config{
		ModelName:     "qwen2.5-7b",
		TTFT:          5 * time.Millisecond,
		TokenInterval: 2 * time.Millisecond,
		DefaultTokens: 4,
		MaxRunning:    4,
	}))
	defer backend.Close()

	gwSrv := newTestGatewayServer(t, backend.URL, Config{})

	resp, err := http.Post(gwSrv.URL+"/v1/chat/completions", "application/json", bytes.NewReader(buildChatBody(false, 4, false)))
	if err != nil {
		t.Fatalf("POST via gateway failed: %v", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		raw, _ := io.ReadAll(resp.Body)
		t.Fatalf("status = %d, want 200; body=%s", resp.StatusCode, string(raw))
	}

	var parsed struct {
		Object  string `json:"object"`
		Choices []struct {
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
		Usage struct {
			CompletionTokens int `json:"completion_tokens"`
		} `json:"usage"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&parsed); err != nil {
		t.Fatalf("decode response failed: %v", err)
	}
	if parsed.Object != "chat.completion" || len(parsed.Choices) != 1 || parsed.Usage.CompletionTokens != 4 {
		t.Fatalf("unexpected proxied non-streaming response: %+v", parsed)
	}
}

func TestGateway_StreamingImmediateFlush(t *testing.T) {
	backend := httptest.NewServer(mockvllm.NewServer(mockvllm.Config{
		ModelName:     "qwen2.5-7b",
		TTFT:          20 * time.Millisecond,
		TokenInterval: 50 * time.Millisecond,
		DefaultTokens: 6,
		MaxRunning:    4,
	}))
	defer backend.Close()

	gwSrv := newTestGatewayServer(t, backend.URL, Config{})

	start := time.Now()
	resp, err := http.Post(gwSrv.URL+"/v1/chat/completions", "application/json", bytes.NewReader(buildChatBody(true, 6, true)))
	if err != nil {
		t.Fatalf("POST streaming via gateway failed: %v", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, want 200", resp.StatusCode)
	}
	if ct := resp.Header.Get("Content-Type"); !strings.HasPrefix(ct, "text/event-stream") {
		t.Fatalf("Content-Type = %q, want prefix text/event-stream", ct)
	}

	scanner := bufio.NewScanner(resp.Body)
	var firstTokenAt time.Duration
	tokens := 0
	sawUsage := false
	sawDone := false
	for scanner.Scan() {
		line := scanner.Text()
		if !strings.HasPrefix(line, "data: ") {
			continue
		}
		data := strings.TrimPrefix(line, "data: ")
		if data == "[DONE]" {
			sawDone = true
			break
		}
		var chunk struct {
			Choices []struct {
				Delta struct {
					Content string `json:"content"`
				} `json:"delta"`
			} `json:"choices"`
			Usage map[string]any `json:"usage"`
		}
		if err := json.Unmarshal([]byte(data), &chunk); err != nil {
			t.Fatalf("invalid SSE chunk %q: %v", data, err)
		}
		if len(chunk.Choices) > 0 && chunk.Choices[0].Delta.Content != "" {
			if tokens == 0 {
				firstTokenAt = time.Since(start)
			}
			tokens++
		}
		if chunk.Usage != nil {
			sawUsage = true
		}
	}
	totalElapsed := time.Since(start)

	if tokens != 6 || !sawUsage || !sawDone {
		t.Fatalf("incomplete stream: tokens=%d, sawUsage=%v, sawDone=%v", tokens, sawUsage, sawDone)
	}
	// Total stream takes ~270ms; first token must flush through gateway well before total ends.
	if firstTokenAt == 0 || firstTokenAt >= totalElapsed/2 {
		t.Fatalf("gateway buffered SSE chunks: firstTokenAt=%v, totalElapsed=%v", firstTokenAt, totalElapsed)
	}
}

func TestGateway_SplitTimeout_AllowsLongStreamAndAbortsHungHeader(t *testing.T) {
	t.Run("long stream succeeds even when total exceeds ResponseHeaderTimeout", func(t *testing.T) {
		backend := httptest.NewServer(mockvllm.NewServer(mockvllm.Config{
			ModelName:     "qwen2.5-7b",
			TTFT:          30 * time.Millisecond, // Header arrives well within 150ms
			TokenInterval: 45 * time.Millisecond, // 8 tokens => ~345ms total (> 150ms!)
			DefaultTokens: 8,
			MaxRunning:    4,
		}))
		defer backend.Close()

		gwSrv := newTestGatewayServer(t, backend.URL, Config{
			DialTimeout:           1 * time.Second,
			ResponseHeaderTimeout: 150 * time.Millisecond,
		})

		resp, err := http.Post(gwSrv.URL+"/v1/chat/completions", "application/json", bytes.NewReader(buildChatBody(true, 8, false)))
		if err != nil {
			t.Fatalf("long stream request failed: %v", err)
		}
		defer resp.Body.Close()

		if resp.StatusCode != http.StatusOK {
			t.Fatalf("status = %d, want 200", resp.StatusCode)
		}
		raw, err := io.ReadAll(resp.Body)
		if err != nil {
			t.Fatalf("read full long stream failed: %v", err)
		}
		if !strings.Contains(string(raw), "data: [DONE]") {
			t.Fatalf("long stream truncated prematurely: %s", string(raw))
		}
	})

	t.Run("hung backend exceeding ResponseHeaderTimeout returns 504", func(t *testing.T) {
		hungBackend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			_, _ = io.Copy(io.Discard, r.Body)
			select {
			case <-time.After(1 * time.Second):
				w.WriteHeader(http.StatusOK)
			case <-r.Context().Done():
			}
		}))
		defer hungBackend.Close()

		gwSrv := newTestGatewayServer(t, hungBackend.URL, Config{
			DialTimeout:           1 * time.Second,
			ResponseHeaderTimeout: 120 * time.Millisecond,
		})

		start := time.Now()
		resp, err := http.Post(gwSrv.URL+"/v1/chat/completions", "application/json", bytes.NewReader(buildChatBody(true, 4, false)))
		if err != nil {
			t.Fatalf("request to gateway failed: %v", err)
		}
		defer resp.Body.Close()
		elapsed := time.Since(start)

		if resp.StatusCode != http.StatusGatewayTimeout {
			body, _ := io.ReadAll(resp.Body)
			t.Fatalf("status = %d, want 504; body=%s", resp.StatusCode, string(body))
		}
		if elapsed > 600*time.Millisecond {
			t.Fatalf("expected prompt 504 timeout, took %v", elapsed)
		}
	})
}

func TestGateway_ClientDisconnectCancelsUpstreamBackend(t *testing.T) {
	mock := mockvllm.NewServer(mockvllm.Config{
		ModelName:     "qwen2.5-7b",
		TTFT:          10 * time.Millisecond,
		TokenInterval: 40 * time.Millisecond,
		DefaultTokens: 30, // Would take > 1.2s if cancellation did not propagate
		MaxRunning:    2,
	})
	backend := httptest.NewServer(mock)
	defer backend.Close()

	gwSrv := newTestGatewayServer(t, backend.URL, Config{})

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, gwSrv.URL+"/v1/chat/completions", bytes.NewReader(buildChatBody(true, 30, false)))
	if err != nil {
		t.Fatalf("build request failed: %v", err)
	}
	req.Header.Set("Content-Type", "application/json")

	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("do request via gateway failed: %v", err)
	}

	scanner := bufio.NewScanner(resp.Body)
	readTokens := 0
	for scanner.Scan() {
		line := scanner.Text()
		if !strings.HasPrefix(line, "data: ") {
			continue
		}
		var chunk struct {
			Choices []struct {
				Delta struct {
					Content string `json:"content"`
				} `json:"delta"`
			} `json:"choices"`
		}
		if err := json.Unmarshal([]byte(strings.TrimPrefix(line, "data: ")), &chunk); err == nil {
			if len(chunk.Choices) > 0 && chunk.Choices[0].Delta.Content != "" {
				readTokens++
				if readTokens == 2 {
					cancel()
					resp.Body.Close()
					break
				}
			}
		}
	}
	if readTokens != 2 {
		t.Fatalf("readTokens = %d, want 2", readTokens)
	}

	// Verify cancellation penetrated through gateway all the way to Mock vLLM!
	deadline := time.Now().Add(450 * time.Millisecond)
	for time.Now().Before(deadline) {
		if mock.CanceledRequests() == 1 {
			mResp, err := http.Get(backend.URL + "/metrics")
			if err == nil {
				raw, _ := io.ReadAll(mResp.Body)
				mResp.Body.Close()
				if strings.Contains(string(raw), "vllm:num_requests_running 0") {
					return
				}
			}
		}
		time.Sleep(15 * time.Millisecond)
	}
	t.Fatalf("upstream mock backend did not stop promptly after client disconnect: canceled=%d", mock.CanceledRequests())
}

func TestGateway_BackendCrashMidStream_NoPanicNoLeak(t *testing.T) {
	crashingBackend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		flusher := w.(http.Flusher)
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		_, _ = io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"tok1\"}}]}\n\n")
		flusher.Flush()

		// Simulate sudden backend process crash by hijacking and forcefully closing raw TCP socket.
		if hj, ok := w.(http.Hijacker); ok {
			if conn, _, err := hj.Hijack(); err == nil {
				_ = conn.Close()
			}
		}
	}))
	defer crashingBackend.Close()

	gwSrv := newTestGatewayServer(t, crashingBackend.URL, Config{})

	baseGoroutines := runtime.NumGoroutine()
	for i := 0; i < 5; i++ {
		resp, err := http.Post(gwSrv.URL+"/v1/chat/completions", "application/json", bytes.NewReader(buildChatBody(true, 5, false)))
		if err != nil {
			continue
		}
		_, _ = io.ReadAll(resp.Body)
		resp.Body.Close()
	}

	// Gateway must still be healthy after multiple mid-stream backend crashes.
	healthResp, err := http.Get(gwSrv.URL + "/health")
	if err != nil || healthResp.StatusCode != http.StatusOK {
		t.Fatalf("gateway unhealthy after mid-stream backend crash: err=%v", err)
	}
	healthResp.Body.Close()

	// Allow short GC/cleanup settle window and verify no runaway goroutine leak.
	time.Sleep(100 * time.Millisecond)
	afterGoroutines := runtime.NumGoroutine()
	if afterGoroutines > baseGoroutines+12 {
		t.Fatalf("suspected goroutine leak after mid-stream crashes: before=%d, after=%d", baseGoroutines, afterGoroutines)
	}
}

func TestGateway_NoAvailableBackendOrUnreachable(t *testing.T) {
	t.Run("empty selector returns 503", func(t *testing.T) {
		gwSrv := newTestGatewayServer(t, "", Config{})
		resp, err := http.Post(gwSrv.URL+"/v1/chat/completions", "application/json", bytes.NewReader(buildChatBody(false, 4, false)))
		if err != nil {
			t.Fatalf("POST failed: %v", err)
		}
		defer resp.Body.Close()
		if resp.StatusCode != http.StatusServiceUnavailable {
			t.Fatalf("status = %d, want 503", resp.StatusCode)
		}
	})

	t.Run("dead backend returns 502", func(t *testing.T) {
		// Create and immediately close a backend so its port refuses connections.
		dead := httptest.NewServer(http.NotFoundHandler())
		deadURL := dead.URL
		dead.Close()

		gwSrv := newTestGatewayServer(t, deadURL, Config{
			DialTimeout:           500 * time.Millisecond,
			ResponseHeaderTimeout: 500 * time.Millisecond,
		})
		resp, err := http.Post(gwSrv.URL+"/v1/chat/completions", "application/json", bytes.NewReader(buildChatBody(false, 4, false)))
		if err != nil {
			t.Fatalf("POST failed: %v", err)
		}
		defer resp.Body.Close()
		if resp.StatusCode != http.StatusBadGateway {
			t.Fatalf("status = %d, want 502", resp.StatusCode)
		}
	})
}
