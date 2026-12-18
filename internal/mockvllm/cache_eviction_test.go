package mockvllm

import (
	"bytes"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

func genBlockWords(tag string, n int) string {
	parts := make([]string, n)
	for i := 0; i < n; i++ {
		parts[i] = fmt.Sprintf("%s%d", tag, i)
	}
	return strings.Join(parts, " ")
}

func TestMockVLLM_FiniteKVBlocks_LRUEviction(t *testing.T) {
	// Capacity = 6 blocks (16 tokens/block) => fits exactly TWO 48-token prefixes (3 blocks each).
	mock := NewServer(Config{
		ModelName:     "qwen2.5",
		TTFT:          5 * time.Millisecond,
		TokenInterval: 1 * time.Millisecond,
		DefaultTokens: 2,
		MaxRunning:    4,
		BlockSize:     16,
		MaxKVBlocks:   6,
	})
	srv := httptest.NewServer(mock)
	defer srv.Close()

	send := func(prompt string) int {
		payload, _ := json.Marshal(chatRequest{
			Model:     "qwen2.5",
			Messages:  []chatMessage{{Role: "user", Content: prompt}},
			MaxTokens: 2,
			Stream:    false,
		})
		resp, err := http.Post(srv.URL+"/v1/chat/completions", "application/json", bytes.NewReader(payload))
		if err != nil {
			t.Fatalf("POST failed: %v", err)
		}
		defer resp.Body.Close()
		var got nonStreamResponse
		if err := json.NewDecoder(resp.Body).Decode(&got); err != nil {
			t.Fatalf("decode failed: %v", err)
		}
		return got.Usage.PromptTokensDetails.CachedTokens
	}

	pA := genBlockWords("pa_", 48)
	pB := genBlockWords("pb_", 48)
	pC := genBlockWords("pc_", 48)

	if c := send(pA); c != 0 {
		t.Fatalf("first pA cached=%d, want 0", c)
	}
	if c := send(pB); c != 0 {
		t.Fatalf("first pB cached=%d, want 0", c)
	}
	// Re-access pA -> hits 48 AND refreshes pA so pB becomes LRU!
	if c := send(pA); c != 48 {
		t.Fatalf("second pA cached=%d, want 48", c)
	}
	// pC arrives -> capacity exceeded -> MUST evict pB, NOT pA!
	if c := send(pC); c != 0 {
		t.Fatalf("first pC cached=%d, want 0", c)
	}
	if c := send(pA); c != 48 {
		t.Fatalf("pA after pC should still be cached (48), got %d", c)
	}
	if c := send(pB); c != 0 {
		t.Fatalf("pB should have been LRU-evicted (0), got %d", c)
	}
}
