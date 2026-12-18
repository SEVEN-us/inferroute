package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"net/http"
	"os"
	"strings"
	"time"
)

func main() {
	gwURL := flag.String("gateway", "http://127.0.0.1:18080", "gateway base URL")
	mockURL := flag.String("mock", "http://127.0.0.1:18000", "mock-vllm base URL")
	flag.Parse()

	fmt.Println("=== 1. Streaming SSE TTFT vs Total Check ===")
	runStreamingCheck(*gwURL)

	fmt.Println("\n=== 2. Mid-Stream Client Disconnect -> Backend Release Check ===")
	runCancelCheck(*gwURL, *mockURL)
}

func runStreamingCheck(gwURL string) {
	body := `{"model":"qwen2.5-7b-mock","messages":[{"role":"user","content":"k8s smoke test"}],"max_tokens":8,"stream":true,"stream_options":{"include_usage":true}}`
	start := time.Now()
	resp, err := http.Post(gwURL+"/v1/chat/completions", "application/json", bytes.NewBufferString(body))
	if err != nil {
		fatalf("streaming request failed: %v", err)
	}
	defer resp.Body.Close()

	scanner := bufio.NewScanner(resp.Body)
	var ttft time.Duration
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
			Usage *struct {
				PromptTokens     int `json:"prompt_tokens"`
				CompletionTokens int `json:"completion_tokens"`
			} `json:"usage"`
		}
		if err := json.Unmarshal([]byte(data), &chunk); err == nil {
			if len(chunk.Choices) > 0 && chunk.Choices[0].Delta.Content != "" {
				if tokens == 0 {
					ttft = time.Since(start)
				}
				tokens++
			}
			if chunk.Usage != nil {
				sawUsage = true
			}
		}
	}
	total := time.Since(start)
	fmt.Printf("HTTP=%d | Tokens=%d | TTFT=%v | Total=%v | Usage=%v | DONE=%v\n",
		resp.StatusCode, tokens, ttft.Round(time.Millisecond), total.Round(time.Millisecond), sawUsage, sawDone)
	if resp.StatusCode != 200 || tokens != 8 || !sawUsage || !sawDone || ttft >= total/2 {
		fatalf("streaming check failed")
	}
}

func runCancelCheck(gwURL, mockURL string) {
	body := `{"model":"qwen2.5-7b-mock","messages":[{"role":"user","content":"cancel me mid stream"}],"max_tokens":40,"stream":true}`
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	req, _ := http.NewRequestWithContext(ctx, http.MethodPost, gwURL+"/v1/chat/completions", bytes.NewBufferString(body))
	req.Header.Set("Content-Type", "application/json")

	start := time.Now()
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		fatalf("cancel test request failed: %v", err)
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
					fmt.Printf("Client read 2 tokens at %v -> disconnecting now!\n", time.Since(start).Round(time.Millisecond))
					cancel()
					resp.Body.Close()
					break
				}
			}
		}
	}

	cancelAt := time.Now()
	for time.Now().Before(cancelAt.Add(1 * time.Second)) {
		mResp, err := http.Get(mockURL + "/metrics")
		if err == nil {
			raw, _ := io.ReadAll(mResp.Body)
			mResp.Body.Close()
			text := string(raw)
			if strings.Contains(text, "vllm:num_requests_running 0") {
				fmt.Printf("Backend /metrics confirmed vllm:num_requests_running=0 in %v after disconnect (40 tokens would have taken ~4.8s!)\n",
					time.Since(cancelAt).Round(time.Millisecond))
				return
			}
		}
		time.Sleep(20 * time.Millisecond)
	}
	fatalf("backend did not release running slot promptly after disconnect")
}

func fatalf(format string, args ...any) {
	fmt.Fprintf(os.Stderr, "FAIL: "+format+"\n", args...)
	os.Exit(1)
}
