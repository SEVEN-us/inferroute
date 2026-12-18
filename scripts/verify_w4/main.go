package main

import (
	"bufio"
	"bytes"
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"net/http"
	"os"
	"strconv"
	"strings"
	"time"
)

func makeWords(tag string, n int) string {
	parts := make([]string, n)
	for i := 0; i < n; i++ {
		parts[i] = fmt.Sprintf("%s%d", tag, i)
	}
	return strings.Join(parts, " ")
}

type reqResult struct {
	backend   string
	ttft      time.Duration
	predicted int
	actual    int
	promptTok int
}

func sendStream(gwURL, sysPrompt, userQ string) reqResult {
	payload, _ := json.Marshal(map[string]any{
		"model": "qwen2.5-7b-mock",
		"messages": []map[string]string{
			{"role": "system", "content": sysPrompt},
			{"role": "user", "content": userQ},
		},
		"max_tokens":     4,
		"stream":         true,
		"stream_options": map[string]bool{"include_usage": true},
	})

	start := time.Now()
	resp, err := http.Post(gwURL+"/v1/chat/completions", "application/json", bytes.NewReader(payload))
	if err != nil {
		fmt.Fprintf(os.Stderr, "POST failed: %v\n", err)
		os.Exit(1)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		fmt.Fprintf(os.Stderr, "unexpected status %d\n", resp.StatusCode)
		os.Exit(1)
	}

	pred, _ := strconv.Atoi(resp.Header.Get("X-InferRoute-Predicted-Cached-Tokens"))
	res := reqResult{
		backend:   resp.Header.Get("X-InferRoute-Backend"),
		predicted: pred,
	}

	scanner := bufio.NewScanner(resp.Body)
	gotFirst := false
	for scanner.Scan() {
		line := scanner.Text()
		if !strings.HasPrefix(line, "data: ") {
			continue
		}
		data := strings.TrimPrefix(line, "data: ")
		if data == "[DONE]" {
			break
		}
		var chunk struct {
			Choices []struct {
				Delta struct {
					Content string `json:"content"`
				} `json:"delta"`
			} `json:"choices"`
			Usage *struct {
				PromptTokens        int `json:"prompt_tokens"`
				PromptTokensDetails *struct {
					CachedTokens int `json:"cached_tokens"`
				} `json:"prompt_tokens_details"`
			} `json:"usage"`
		}
		if err := json.Unmarshal([]byte(data), &chunk); err == nil {
			if !gotFirst && len(chunk.Choices) > 0 && chunk.Choices[0].Delta.Content != "" {
				res.ttft = time.Since(start)
				gotFirst = true
			}
			if chunk.Usage != nil {
				res.promptTok = chunk.Usage.PromptTokens
				if chunk.Usage.PromptTokensDetails != nil {
					res.actual = chunk.Usage.PromptTokensDetails.CachedTokens
				}
			}
		}
	}
	return res
}

func main() {
	gwURL := flag.String("gateway", "http://127.0.0.1:8080", "gateway base URL")
	flag.Parse()

	tenants := []struct {
		name string
		sys  string
	}{
		{"Alpha", makeWords("alpha_sys_policy_", 48)},
		{"Beta", makeWords("beta_sys_policy_", 48)},
		{"Gamma", makeWords("gamma_sys_policy_", 48)},
	}

	var (
		coldTTFT   []time.Duration
		warmTTFT   []time.Duration
		warmHits   int
		warmTotal  int
		maeSum     float64
		totalReqs  int
		homePod    = map[string]string{}
		affinityOK int
	)

	fmt.Println("=== Multi-Tenant Prefix-Aware Routing Verification (3 Tenants x 4 Turns) ===")
	for turn := 1; turn <= 4; turn++ {
		for _, tn := range tenants {
			q := makeWords(fmt.Sprintf("%s_turn%d_q_", tn.name, turn), 16)
			r := sendStream(*gwURL, tn.sys, q)
			totalReqs++
			maeSum += math.Abs(float64(r.predicted - r.actual))

			if turn == 1 {
				homePod[tn.name] = r.backend
				coldTTFT = append(coldTTFT, r.ttft)
			} else {
				warmTotal++
				warmTTFT = append(warmTTFT, r.ttft)
				if r.backend == homePod[tn.name] {
					affinityOK++
				}
				if r.actual > 0 {
					warmHits++
				}
			}
			fmt.Printf("Turn %d | %-5s -> %-42s | TTFT=%4v | pred=%2d actual=%2d/%2d\n",
				turn, tn.name, r.backend, r.ttft.Round(time.Millisecond), r.predicted, r.actual, r.promptTok)
		}
	}

	avg := func(ds []time.Duration) time.Duration {
		var sum time.Duration
		for _, d := range ds {
			sum += d
		}
		if len(ds) == 0 {
			return 0
		}
		return (sum / time.Duration(len(ds))).Round(time.Millisecond)
	}

	fmt.Printf("\nSummary:\n")
	fmt.Printf("  Warm Affinity Accuracy : %d / %d (%.0f%%)\n", affinityOK, warmTotal, 100*float64(affinityOK)/float64(warmTotal))
	fmt.Printf("  Warm Cache Hit Reqs    : %d / %d\n", warmHits, warmTotal)
	fmt.Printf("  Cold Avg TTFT          : %v\n", avg(coldTTFT))
	fmt.Printf("  Warm Avg TTFT          : %v\n", avg(warmTTFT))
	fmt.Printf("  Cache Prediction MAE   : %.2f tokens\n", maeSum/float64(totalReqs))
}
