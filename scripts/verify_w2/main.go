package main

import (
	"bytes"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"net/http"
	"os"
	"sort"
)

func main() {
	gwURL := flag.String("gateway", "http://127.0.0.1:8080", "gateway base URL")
	count := flag.Int("count", 6, "number of requests to send")
	flag.Parse()

	// 1. Inspect gateway's live EndpointSlice pool.
	epResp, err := http.Get(*gwURL + "/endpoints")
	if err != nil {
		fmt.Fprintf(os.Stderr, "GET /endpoints failed: %v\n", err)
		os.Exit(1)
	}
	epRaw, _ := io.ReadAll(epResp.Body)
	epResp.Body.Close()

	var epList struct {
		Count     int `json:"count"`
		Endpoints []struct {
			ID      string `json:"id"`
			PodName string `json:"pod_name"`
			URL     string `json:"url"`
		} `json:"endpoints"`
	}
	_ = json.Unmarshal(epRaw, &epList)
	fmt.Printf("Discovered Ready Pods: %d\n", epList.Count)
	for _, ep := range epList.Endpoints {
		fmt.Printf("  - %s -> %s\n", ep.PodName, ep.URL)
	}

	// 2. Send requests and count backend distribution + HTTP status codes.
	body := `{"model":"qwen2.5-7b-mock","messages":[{"role":"user","content":"w2 discovery verify"}],"max_tokens":2,"stream":false}`
	hits := map[string]int{}
	statuses := map[int]int{}
	for i := 0; i < *count; i++ {
		resp, err := http.Post(*gwURL+"/v1/chat/completions", "application/json", bytes.NewBufferString(body))
		if err != nil {
			fmt.Fprintf(os.Stderr, "req #%d failed: %v\n", i+1, err)
			continue
		}
		_, _ = io.Copy(io.Discard, resp.Body)
		resp.Body.Close()
		statuses[resp.StatusCode]++
		if b := resp.Header.Get("X-InferRoute-Backend"); b != "" {
			hits[b]++
		}
	}

	fmt.Printf("HTTP Statuses: %v\n", statuses)
	keys := make([]string, 0, len(hits))
	for k := range hits {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		fmt.Printf("  Backend %-45s : %d reqs\n", k, hits[k])
	}
}
