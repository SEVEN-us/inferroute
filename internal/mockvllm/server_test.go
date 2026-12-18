package mockvllm

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"
)

type chatRequest struct {
	Model         string          `json:"model"`
	Messages      []chatMessage   `json:"messages"`
	MaxTokens     int             `json:"max_tokens,omitempty"`
	Stream        bool            `json:"stream,omitempty"`
	StreamOptions *streamOptions  `json:"stream_options,omitempty"`
}

type chatMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type streamOptions struct {
	IncludeUsage bool `json:"include_usage"`
}

type usagePayload struct {
	PromptTokens        int                  `json:"prompt_tokens"`
	CompletionTokens    int                  `json:"completion_tokens"`
	TotalTokens         int                  `json:"total_tokens"`
	PromptTokensDetails *promptTokensDetails `json:"prompt_tokens_details,omitempty"`
}

type promptTokensDetails struct {
	CachedTokens int `json:"cached_tokens"`
}

type nonStreamResponse struct {
	ID      string `json:"id"`
	Object  string `json:"object"`
	Model   string `json:"model"`
	Choices []struct {
		Index   int `json:"index"`
		Message struct {
			Role    string `json:"role"`
			Content string `json:"content"`
		} `json:"message"`
		FinishReason string `json:"finish_reason"`
	} `json:"choices"`
	Usage *usagePayload `json:"usage"`
}

type streamChunk struct {
	ID      string `json:"id"`
	Object  string `json:"object"`
	Model   string `json:"model"`
	Choices []struct {
		Index int `json:"index"`
		Delta struct {
			Role    string `json:"role,omitempty"`
			Content string `json:"content,omitempty"`
		} `json:"delta"`
		FinishReason *string `json:"finish_reason"`
	} `json:"choices"`
	Usage *usagePayload `json:"usage,omitempty"`
}

func parseMetricGauge(t *testing.T, body, name string) float64 {
	t.Helper()
	scanner := bufio.NewScanner(strings.NewReader(body))
	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		fields := strings.Fields(line)
		if len(fields) == 2 && fields[0] == name {
			v, err := strconv.ParseFloat(fields[1], 64)
			if err != nil {
				t.Fatalf("failed to parse metric %s value %q: %v", name, fields[1], err)
			}
			return v
		}
	}
	t.Fatalf("metric %s not found in /metrics output:\n%s", name, body)
	return 0
}

func fetchMetrics(t *testing.T, baseURL string) string {
	t.Helper()
	resp, err := http.Get(baseURL + "/metrics")
	if err != nil {
		t.Fatalf("GET /metrics failed: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("GET /metrics status = %d, want 200", resp.StatusCode)
	}
	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatalf("read /metrics failed: %v", err)
	}
	return string(raw)
}

func TestHealthEndpoint(t *testing.T) {
	srv := httptest.NewServer(NewServer(Config{}))
	defer srv.Close()

	resp, err := http.Get(srv.URL + "/health")
	if err != nil {
		t.Fatalf("GET /health failed: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("GET /health status = %d, want 200", resp.StatusCode)
	}
}

func TestChatCompletions_NonStreaming(t *testing.T) {
	srv := httptest.NewServer(NewServer(Config{
		ModelName:     "qwen2.5-7b",
		TTFT:          5 * time.Millisecond,
		TokenInterval: 2 * time.Millisecond,
		DefaultTokens: 4,
		MaxRunning:    4,
	}))
	defer srv.Close()

	payload, _ := json.Marshal(chatRequest{
		Model: "qwen2.5-7b",
		Messages: []chatMessage{
			{Role: "user", Content: "hello inferroute mock server"},
		},
		MaxTokens: 4,
		Stream:    false,
	})

	resp, err := http.Post(srv.URL+"/v1/chat/completions", "application/json", bytes.NewReader(payload))
	if err != nil {
		t.Fatalf("POST /v1/chat/completions failed: %v", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(resp.Body)
		t.Fatalf("status = %d, want 200; body = %s", resp.StatusCode, string(body))
	}

	var got nonStreamResponse
	if err := json.NewDecoder(resp.Body).Decode(&got); err != nil {
		t.Fatalf("decode non-stream response failed: %v", err)
	}
	if got.Object != "chat.completion" {
		t.Errorf("object = %q, want chat.completion", got.Object)
	}
	if len(got.Choices) != 1 || got.Choices[0].Message.Content == "" {
		t.Fatalf("expected 1 non-empty choice, got %+v", got.Choices)
	}
	if got.Usage == nil || got.Usage.CompletionTokens != 4 || got.Usage.PromptTokens <= 0 {
		t.Fatalf("unexpected usage: %+v", got.Usage)
	}
	if got.Usage.PromptTokensDetails == nil {
		t.Fatalf("expected prompt_tokens_details to be populated")
	}
}

func TestChatCompletions_StreamingImmediateFlush(t *testing.T) {
	srv := httptest.NewServer(NewServer(Config{
		ModelName:     "qwen2.5-7b",
		TTFT:          20 * time.Millisecond,
		TokenInterval: 45 * time.Millisecond,
		DefaultTokens: 6,
		MaxRunning:    4,
	}))
	defer srv.Close()

	payload, _ := json.Marshal(chatRequest{
		Model:     "qwen2.5-7b",
		Messages:  []chatMessage{{Role: "user", Content: "stream test"}},
		MaxTokens: 6,
		Stream:    true,
	})

	start := time.Now()
	resp, err := http.Post(srv.URL+"/v1/chat/completions", "application/json", bytes.NewReader(payload))
	if err != nil {
		t.Fatalf("POST streaming failed: %v", err)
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
	tokenCount := 0
	for scanner.Scan() {
		line := scanner.Text()
		if !strings.HasPrefix(line, "data: ") {
			continue
		}
		data := strings.TrimPrefix(line, "data: ")
		if data == "[DONE]" {
			break
		}
		var chunk streamChunk
		if err := json.Unmarshal([]byte(data), &chunk); err != nil {
			t.Fatalf("invalid chunk json %q: %v", data, err)
		}
		if len(chunk.Choices) > 0 && chunk.Choices[0].Delta.Content != "" {
			if tokenCount == 0 {
				firstTokenAt = time.Since(start)
			}
			tokenCount++
		}
	}
	totalElapsed := time.Since(start)

	if tokenCount != 6 {
		t.Fatalf("tokenCount = %d, want 6", tokenCount)
	}
	// Total takes ~20ms + 5*45ms = ~245ms. First token must arrive well before total completes.
	if firstTokenAt == 0 || firstTokenAt >= totalElapsed/2 {
		t.Fatalf("expected immediate streaming flush: firstTokenAt=%v, totalElapsed=%v", firstTokenAt, totalElapsed)
	}
}

func TestChatCompletions_StreamingIncludeUsageAndDone(t *testing.T) {
	srv := httptest.NewServer(NewServer(Config{
		ModelName:     "qwen2.5-7b",
		TTFT:          5 * time.Millisecond,
		TokenInterval: 5 * time.Millisecond,
		DefaultTokens: 3,
		MaxRunning:    4,
	}))
	defer srv.Close()

	payload, _ := json.Marshal(chatRequest{
		Model:         "qwen2.5-7b",
		Messages:      []chatMessage{{Role: "user", Content: "check usage chunk"}},
		MaxTokens:     3,
		Stream:        true,
		StreamOptions: &streamOptions{IncludeUsage: true},
	})

	resp, err := http.Post(srv.URL+"/v1/chat/completions", "application/json", bytes.NewReader(payload))
	if err != nil {
		t.Fatalf("POST streaming failed: %v", err)
	}
	defer resp.Body.Close()

	scanner := bufio.NewScanner(resp.Body)
	var gotUsage *usagePayload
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
		var chunk streamChunk
		if err := json.Unmarshal([]byte(data), &chunk); err != nil {
			t.Fatalf("unmarshal chunk failed: %v", err)
		}
		if chunk.Usage != nil {
			gotUsage = chunk.Usage
		}
	}

	if !sawDone {
		t.Fatal("missing final data: [DONE] marker")
	}
	if gotUsage == nil {
		t.Fatal("expected usage chunk when stream_options.include_usage=true")
	}
	if gotUsage.CompletionTokens != 3 || gotUsage.PromptTokensDetails == nil {
		t.Fatalf("unexpected usage payload: %+v", gotUsage)
	}
}

func TestChatCompletions_ClientDisconnectStopsGeneration(t *testing.T) {
	mock := NewServer(Config{
		ModelName:     "qwen2.5-7b",
		TTFT:          10 * time.Millisecond,
		TokenInterval: 35 * time.Millisecond,
		DefaultTokens: 30, // Would take > 1s if not canceled
		MaxRunning:    2,
	})
	srv := httptest.NewServer(mock)
	defer srv.Close()

	payload, _ := json.Marshal(chatRequest{
		Model:     "qwen2.5-7b",
		Messages:  []chatMessage{{Role: "user", Content: "abort me early"}},
		MaxTokens: 30,
		Stream:    true,
	})

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, srv.URL+"/v1/chat/completions", bytes.NewReader(payload))
	if err != nil {
		t.Fatalf("build request failed: %v", err)
	}
	req.Header.Set("Content-Type", "application/json")

	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("do request failed: %v", err)
	}

	// Read 2 content tokens then abruptly cancel client context and close body.
	scanner := bufio.NewScanner(resp.Body)
	readTokens := 0
	for scanner.Scan() {
		line := scanner.Text()
		if !strings.HasPrefix(line, "data: ") {
			continue
		}
		var chunk streamChunk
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
		t.Fatalf("readTokens = %d, want 2 before cancel", readTokens)
	}

	// Wait briefly for server goroutine to observe disconnect and release slot.
	deadline := time.Now().Add(400 * time.Millisecond)
	for time.Now().Before(deadline) {
		m := fetchMetrics(t, srv.URL)
		running := parseMetricGauge(t, m, "vllm:num_requests_running")
		if running == 0 && mock.CanceledRequests() == 1 {
			return
		}
		time.Sleep(15 * time.Millisecond)
	}
	m := fetchMetrics(t, srv.URL)
	t.Fatalf("server did not abort promptly after client disconnect: canceled=%d, metrics:\n%s", mock.CanceledRequests(), m)
}

func TestMetrics_ConcurrencySlotsAndQueueing(t *testing.T) {
	mock := NewServer(Config{
		ModelName:     "qwen2.5-7b",
		TTFT:          120 * time.Millisecond,
		TokenInterval: 30 * time.Millisecond,
		DefaultTokens: 4,
		MaxRunning:    2,
	})
	srv := httptest.NewServer(mock)
	defer srv.Close()

	payload, _ := json.Marshal(chatRequest{
		Model:     "qwen2.5-7b",
		Messages:  []chatMessage{{Role: "user", Content: "queue test"}},
		MaxTokens: 4,
		Stream:    false,
	})

	var wg sync.WaitGroup
	for i := 0; i < 4; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			resp, err := http.Post(srv.URL+"/v1/chat/completions", "application/json", bytes.NewReader(payload))
			if err != nil {
				t.Errorf("concurrent request failed: %v", err)
				return
			}
			defer resp.Body.Close()
			if resp.StatusCode != http.StatusOK {
				t.Errorf("concurrent request status = %d, want 200", resp.StatusCode)
			}
			_, _ = io.Copy(io.Discard, resp.Body)
		}()
	}

	// Poll briefly to observe 2 running + 2 waiting at peak concurrency.
	sawPeak := false
	deadline := time.Now().Add(500 * time.Millisecond)
	for time.Now().Before(deadline) {
		m := fetchMetrics(t, srv.URL)
		running := parseMetricGauge(t, m, "vllm:num_requests_running")
		waiting := parseMetricGauge(t, m, "vllm:num_requests_waiting")
		kv := parseMetricGauge(t, m, "vllm:kv_cache_usage_perc")
		if running == 2 && waiting == 2 && kv > 0 {
			sawPeak = true
			break
		}
		time.Sleep(10 * time.Millisecond)
	}
	if !sawPeak {
		t.Fatalf("never observed running=2, waiting=2, kv>0; latest metrics:\n%s", fetchMetrics(t, srv.URL))
	}

	wg.Wait()

	finalMetrics := fetchMetrics(t, srv.URL)
	if r := parseMetricGauge(t, finalMetrics, "vllm:num_requests_running"); r != 0 {
		t.Fatalf("final running = %v, want 0", r)
	}
	if w := parseMetricGauge(t, finalMetrics, "vllm:num_requests_waiting"); w != 0 {
		t.Fatalf("final waiting = %v, want 0", w)
	}
	if kv := parseMetricGauge(t, finalMetrics, "vllm:kv_cache_usage_perc"); kv != 0 {
		t.Fatalf("final kv_cache_usage_perc = %v, want 0", kv)
	}
}

func TestChatCompletions_DisconnectWhileWaitingInQueue(t *testing.T) {
	mock := NewServer(Config{
		ModelName:     "qwen2.5-7b",
		TTFT:          200 * time.Millisecond,
		TokenInterval: 40 * time.Millisecond,
		DefaultTokens: 4,
		MaxRunning:    1,
	})
	srv := httptest.NewServer(mock)
	defer srv.Close()

	payload, _ := json.Marshal(chatRequest{
		Model:     "qwen2.5-7b",
		Messages:  []chatMessage{{Role: "user", Content: "block single slot"}},
		MaxTokens: 4,
		Stream:    false,
	})

	// Request 1 occupies the only slot.
	var wg sync.WaitGroup
	wg.Add(1)
	go func() {
		defer wg.Done()
		resp, err := http.Post(srv.URL+"/v1/chat/completions", "application/json", bytes.NewReader(payload))
		if err == nil {
			_, _ = io.Copy(io.Discard, resp.Body)
			resp.Body.Close()
		}
	}()

	// Wait until request 1 is running.
	deadline := time.Now().Add(300 * time.Millisecond)
	for time.Now().Before(deadline) {
		if parseMetricGauge(t, fetchMetrics(t, srv.URL), "vllm:num_requests_running") == 1 {
			break
		}
		time.Sleep(10 * time.Millisecond)
	}

	// Request 2 enters waiting queue, then cancels after 40ms before slot frees.
	ctx, cancel := context.WithTimeout(context.Background(), 40*time.Millisecond)
	defer cancel()
	req, _ := http.NewRequestWithContext(ctx, http.MethodPost, srv.URL+"/v1/chat/completions", bytes.NewReader(payload))
	req.Header.Set("Content-Type", "application/json")
	resp, err := http.DefaultClient.Do(req)
	if err == nil {
		resp.Body.Close()
		t.Fatal("expected queued request to fail after context timeout")
	}

	// Waiting count should drop back to 0 even while request 1 is still running!
	deadline = time.Now().Add(200 * time.Millisecond)
	for time.Now().Before(deadline) {
		w := parseMetricGauge(t, fetchMetrics(t, srv.URL), "vllm:num_requests_waiting")
		if w == 0 && mock.CanceledRequests() >= 1 {
			break
		}
		time.Sleep(10 * time.Millisecond)
	}
	if w := parseMetricGauge(t, fetchMetrics(t, srv.URL), "vllm:num_requests_waiting"); w != 0 {
		t.Fatalf("waiting gauge leaked after queued client canceled: got %v, want 0", w)
	}

	wg.Wait()
}
