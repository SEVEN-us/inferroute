package main

import (
	"bytes"
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"net/http"
	"os"
	"sort"
	"sync"
	"time"
)

type epState struct {
	Strategy  string `json:"strategy"`
	Count     int    `json:"count"`
	Endpoints []struct {
		ID           string  `json:"id"`
		PodName      string  `json:"pod_name"`
		URL          string  `json:"url"`
		Running      int64   `json:"running"`
		Waiting      int64   `json:"waiting"`
		Inflight     int64   `json:"inflight"`
		KVCacheUsage float64 `json:"kv_cache_usage_perc"`
		Stale        bool    `json:"stale"`
	} `json:"endpoints"`
}

func fetchState(gwURL string) epState {
	resp, err := http.Get(gwURL + "/endpoints")
	if err != nil {
		fmt.Fprintf(os.Stderr, "GET /endpoints failed: %v\n", err)
		os.Exit(1)
	}
	defer resp.Body.Close()
	var st epState
	_ = json.NewDecoder(resp.Body).Decode(&st)
	return st
}

func main() {
	gwURL := flag.String("gateway", "http://127.0.0.1:8080", "gateway base URL")
	flag.Parse()

	// 1. Wait until all 3 pods have fresh scraped metrics.
	var st epState
	for i := 0; i < 20; i++ {
		st = fetchState(*gwURL)
		allFresh := st.Count >= 3
		for _, ep := range st.Endpoints {
			if ep.Stale {
				allFresh = false
			}
		}
		if allFresh {
			break
		}
		time.Sleep(250 * time.Millisecond)
	}
	fmt.Printf("Strategy=%s | ReadyPods=%d\n", st.Strategy, st.Count)
	if st.Count < 3 {
		fmt.Fprintf(os.Stderr, "expected at least 3 pods, got %d\n", st.Count)
		os.Exit(1)
	}

	// 2. Directly jam Pod #0 with 4 slow background requests so running=2, waiting=2, kv=1.0!
	jamTarget := st.Endpoints[0]
	fmt.Printf("\n=== Jamming %s (%s) directly with 4 slow requests ===\n", jamTarget.PodName, jamTarget.URL)
	jamCtx, jamCancel := context.WithCancel(context.Background())
	defer jamCancel()
	var jamWG sync.WaitGroup
	jamBody := `{"model":"qwen2.5-7b-mock","messages":[{"role":"user","content":"jam load"}],"max_tokens":50,"stream":true}`
	for i := 0; i < 4; i++ {
		jamWG.Add(1)
		go func() {
			defer jamWG.Done()
			req, _ := http.NewRequestWithContext(jamCtx, http.MethodPost, jamTarget.URL+"/v1/chat/completions", bytes.NewBufferString(jamBody))
			req.Header.Set("Content-Type", "application/json")
			resp, err := http.DefaultClient.Do(req)
			if err == nil {
				_, _ = io.Copy(io.Discard, resp.Body)
				resp.Body.Close()
			}
		}()
	}

	// Wait for gateway's 1s /metrics collector to observe Pod #0 saturated.
	for i := 0; i < 15; i++ {
		st = fetchState(*gwURL)
		if len(st.Endpoints) > 0 && st.Endpoints[0].Waiting >= 1 {
			break
		}
		time.Sleep(250 * time.Millisecond)
	}
	fmt.Println("Gateway live /endpoints view before burst:")
	for _, ep := range st.Endpoints {
		fmt.Printf("  %-28s running=%d waiting=%d kv=%.2f inflight=%d stale=%v\n",
			ep.PodName, ep.Running, ep.Waiting, ep.KVCacheUsage, ep.Inflight, ep.Stale)
	}

	// 3. Fire 6 concurrent burst requests into Gateway simultaneously!
	fmt.Println("\n=== Firing 6 concurrent burst requests via Gateway ===")
	burstBody := `{"model":"qwen2.5-7b-mock","messages":[{"role":"user","content":"burst test"}],"max_tokens":4,"stream":false}`
	startGate := make(chan struct{})
	var (
		wg     sync.WaitGroup
		mu     sync.Mutex
		hits   = map[string]int{}
		status = map[int]int{}
	)
	for i := 0; i < 6; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			<-startGate
			resp, err := http.Post(*gwURL+"/v1/chat/completions", "application/json", bytes.NewBufferString(burstBody))
			if err != nil {
				return
			}
			_, _ = io.Copy(io.Discard, resp.Body)
			resp.Body.Close()
			mu.Lock()
			status[resp.StatusCode]++
			hits[resp.Header.Get("X-InferRoute-Backend")]++
			mu.Unlock()
		}()
	}
	close(startGate)
	wg.Wait()

	jamCancel()
	jamWG.Wait()

	fmt.Printf("Burst HTTP statuses: %v\n", status)
	keys := make([]string, 0, len(hits))
	for k := range hits {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		fmt.Printf("  Routed to %-44s : %d reqs\n", k, hits[k])
	}

	// 4. Confirm inflight returns cleanly to 0 across all Pods.
	time.Sleep(150 * time.Millisecond)
	after := fetchState(*gwURL)
	var totalInflight int64
	for _, ep := range after.Endpoints {
		totalInflight += ep.Inflight
	}
	fmt.Printf("Post-burst total inflight across all pods: %d\n", totalInflight)
	if totalInflight != 0 {
		fmt.Fprintf(os.Stderr, "FAIL: inflight leaked (%d)\n", totalInflight)
		os.Exit(1)
	}
}
