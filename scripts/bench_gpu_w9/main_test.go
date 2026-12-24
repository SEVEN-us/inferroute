package main

import (
	"encoding/csv"
	"flag"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"inferroute/internal/mockvllm"
)

// Run the real CLI in a subprocess so fatalf and global flags stay isolated.
func TestMain(m *testing.M) {
	if os.Getenv("W9_TEST_CLI") == "1" {
		flag.CommandLine = flag.NewFlagSet("w9", flag.ExitOnError)
		main()
		return
	}
	os.Exit(m.Run())
}

func runCLI(t *testing.T, args ...string) (string, error) {
	t.Helper()
	cmd := exec.CommandContext(t.Context(), os.Args[0], append([]string{
		"-requests=1", "-concurrency=1", "-prompt-blocks=4", "-max-tokens=1",
	}, args...)...)
	cmd.Env = append(os.Environ(), "W9_TEST_CLI=1")
	out, err := cmd.CombinedOutput()
	return string(out), err
}

func TestMockCacheIsolation(t *testing.T) {
	path := filepath.Join(t.TempDir(), "results.csv")
	out, err := runCLI(t, "-dry-run-mock", "-csv", path)
	if err != nil {
		t.Fatalf("%v: %s", err, out)
	}
	file, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer file.Close()
	rows, err := csv.NewReader(file).ReadAll()
	if err != nil {
		t.Fatal(err)
	}
	if len(rows) != 17 {
		t.Fatalf("want header + 16 measured rows, got %d", len(rows))
	}
	col := func(name string) int {
		i := slices.Index(rows[0], name)
		if i < 0 {
			t.Fatalf("missing %s", name)
		}
		return i
	}
	for _, row := range rows[1:] {
		wl, st := row[col("workload")], row[col("strategy")]
		if row[col("status")] != "200" || row[col("prompt_tokens")] == "0" {
			t.Fatalf("invalid sample %v", row)
		}
		cached := row[col("actual_cached_tokens")]
		if wl != "hotspot" && cached != "0" {
			t.Errorf("%s/%s first request inherited %s cached tokens", wl, st, cached)
		}
		if wl == "hotspot" && st == "prefix-aware" && cached == "0" {
			t.Error("hotspot must retain its own warmup")
		}
	}
}

func TestExternalCacheIsolation(t *testing.T) {
	var calls atomic.Int32
	handler := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		http.Error(w, "unexpected backend traffic", 500)
	})
	a, b := httptest.NewServer(handler), httptest.NewServer(handler)
	defer a.Close()
	defer b.Close()
	for _, tc := range []struct{ strategy, workload, want string }{
		{"all", "shared", "-strategy"},
		{"rr", "all", "-workload"},
		{"typo", "shared", "unknown strategy"},
	} {
		calls.Store(0)
		out, err := runCLI(t, "-backends", a.URL+","+b.URL, "-strategy", tc.strategy, "-workload", tc.workload)
		if err == nil || !strings.Contains(out, tc.want) || calls.Load() != 0 {
			t.Errorf("%s/%s: want rejection containing %q before traffic, got err=%v calls=%d output=%.120s", tc.workload, tc.strategy, tc.want, err, calls.Load(), out)
		}
	}
}

func TestExternalSinglePair(t *testing.T) {
	a := httptest.NewServer(mockvllm.NewServer(mockvllm.Config{ModelName: "test"}))
	b := httptest.NewServer(mockvllm.NewServer(mockvllm.Config{ModelName: "test"}))
	defer a.Close()
	defer b.Close()
	out, err := runCLI(t, "-backends", a.URL+","+b.URL, "-model=test", "-strategy=rr", "-workload=shared")
	if err != nil || !strings.Contains(out, "cache state unverified") || !strings.Contains(out, "| `rr` |") {
		t.Fatalf("expected single run with explicit cache warning, got %v: %s", err, out)
	}
}

func TestRepeatableRandomWorkload(t *testing.T) {
	a := buildWorkloads("random", 8, 4, 1)[0].items
	b := buildWorkloads("random", 8, 4, 1)[0].items
	if !slices.Equal(a, b) {
		t.Error("separate strategy runs generated different prompts")
	}
	if a[0].sys == a[1].sys {
		t.Error("unique workload reused a prompt")
	}
}

const textEvent = "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\n"
const doneEvent = "data: [DONE]\n\n"

func streamBackends(t *testing.T, respond http.HandlerFunc) string {
	t.Helper()
	mux := http.NewServeMux()
	mux.HandleFunc("/metrics", func(w http.ResponseWriter, r *http.Request) {
		w.Write([]byte("vllm:num_requests_running 0\n"))
	})
	mux.HandleFunc("/v1/chat/completions", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		respond(w, r)
	})
	a, b := httptest.NewServer(mux), httptest.NewServer(mux)
	t.Cleanup(a.Close)
	t.Cleanup(b.Close)
	return a.URL + "," + b.URL
}

func TestSSEIntegrity(t *testing.T) {
	cases := []struct{ body, want string }{
		{textEvent + doneEvent, ""},
		{textEvent, "missing_done"},
		{doneEvent, "no_content"},
		{textEvent + "data: {broken}\n\n" + doneEvent, "invalid_json"},
		{textEvent + "data: {\"error\":{\"message\":\"failed\"}}\n\n" + doneEvent, "upstream_error"},
		{textEvent + "data: [DONE]\n", "missing_done"},
		{textEvent + "data: " + strings.Repeat("x", 1<<20) + "\n\n" + doneEvent, "read_error"},
		{": ping\r\n\r\ndata:{\"choices\":\r\ndata:[{\"delta\":{\"content\":\"ok\"}}]}\r\n\r\ndata:[DONE]\r\n\r\n", ""},
	}
	var n atomic.Int32
	urls := streamBackends(t, func(w http.ResponseWriter, r *http.Request) {
		i := int(n.Add(1)) - 1
		w.Write([]byte(cases[i].body))
	})
	path := filepath.Join(t.TempDir(), "results.csv")
	out, err := runCLI(t, "-backends", urls, "-strategy=rr", "-workload=shared", "-requests=8", "-csv", path)
	if err != nil {
		t.Fatalf("%v: %s", err, out)
	}
	if !strings.Contains(out, "| 6 |\n") {
		t.Errorf("want six failed streams, got %s", out)
	}
	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	rows, err := csv.NewReader(f).ReadAll()
	if err != nil || len(rows) != 1+len(cases) {
		t.Fatalf("CSV rows=%d err=%v", len(rows), err)
	}
	reason := slices.Index(rows[0], "stream_error")
	if reason < 0 {
		t.Fatal("CSV lacks stream_error for HTTP 200 failures")
	}
	for i, row := range rows[1:] {
		if row[slices.Index(rows[0], "status")] != "200" || row[reason] != cases[i].want {
			t.Errorf("case %d: want %q, got %v", i, cases[i].want, row)
		}
	}
}

func TestSSEIncompleteExcluded(t *testing.T) {
	urls := streamBackends(t, func(w http.ResponseWriter, r *http.Request) {
		w.Write([]byte(textEvent + "data: {\"usage\":{\"prompt_tokens\":50,\"completion_tokens\":5,\"prompt_tokens_details\":{\"cached_tokens\":50}}}\n\n"))
	})
	out, err := runCLI(t, "-backends", urls, "-strategy=rr", "-workload=shared")
	if err != nil || !strings.Contains(out, "| 0.0ms | 0.0ms | 0.0ms | 0.0 | 0.0 | N/A |") || !strings.Contains(out, "| 1 |\n") {
		t.Fatalf("truncated request should contribute no throughput, latency or usage: %v %s", err, out)
	}
}

func TestSSEWarmupFailure(t *testing.T) {
	var calls atomic.Int32
	urls := streamBackends(t, func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		w.Write([]byte(textEvent))
	})
	out, err := runCLI(t, "-backends", urls, "-strategy=rr", "-workload=hotspot")
	if err == nil || calls.Load() != 1 || !strings.Contains(out, "warmup") || !strings.Contains(out, "missing_done") {
		t.Fatalf("invalid warmup must stop before measurement: calls=%d err=%v %s", calls.Load(), err, out)
	}
}

func TestSSEStalledBody(t *testing.T) {
	canceled := make(chan struct{})
	urls := streamBackends(t, func(w http.ResponseWriter, r *http.Request) {
		w.Write([]byte(textEvent))
		w.(http.Flusher).Flush()
		select {
		case <-r.Context().Done():
			close(canceled)
		case <-time.After(3 * time.Second):
			w.Write([]byte(doneEvent))
		}
	})
	path := filepath.Join(t.TempDir(), "timeout.csv")
	out, err := runCLI(t, "-backends", urls, "-strategy=rr", "-workload=shared", "-request-timeout=300ms", "-csv", path)
	if err != nil {
		t.Fatalf("expected finite request budget: %v %.150s", err, out)
	}
	select {
	case <-canceled:
	case <-time.After(time.Second):
		t.Fatal("upstream was not canceled")
	}
	raw, err := os.ReadFile(path)
	if err != nil || !strings.Contains(string(raw), ",200,") || !strings.Contains(string(raw), ",timeout\n") || !strings.Contains(out, "| 1 |\n") {
		t.Fatalf("expected canceled upstream and timeout, got %v %s %s", err, raw, out)
	}
}

func TestSSEEventLimit(t *testing.T) {
	urls := streamBackends(t, func(w http.ResponseWriter, r *http.Request) {
		w.Write([]byte(textEvent + strings.Repeat("data: "+strings.Repeat(" ", 65536)+"\n", 17) + "data: {}\n\n" + doneEvent))
	})
	out, err := runCLI(t, "-backends", urls, "-strategy=rr", "-workload=shared")
	if err != nil || !strings.Contains(out, "| 1 |\n") {
		t.Fatalf("oversized multiline event counted as success: %v %s", err, out)
	}
}

func TestCacheCoverage(t *testing.T) {
	details := []string{"{}", `{"cached_tokens":null}`, `{"cached_tokens":0}`, `{"cached_tokens":5}`, `{"cached_tokens":11}`}
	var n atomic.Int32
	urls := streamBackends(t, func(w http.ResponseWriter, r *http.Request) {
		d := details[n.Add(1)-1]
		w.Write([]byte(textEvent + "data: {\"usage\":{\"prompt_tokens\":10,\"prompt_tokens_details\":" + d + "}}\n\n" + doneEvent))
	})
	path := filepath.Join(t.TempDir(), "cache.csv")
	out, err := runCLI(t, "-backends", urls, "-strategy=rr", "-workload=shared", "-requests=5", "-csv", path)
	if err != nil || !strings.Contains(out, "| 25.0% | N/A | N/A | N/A | 2/5 | 0 |") {
		t.Errorf("want valid-only hit rate and no RR prediction stats: %v %s", err, out)
	}
	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	rows, err := csv.NewReader(f).ReadAll()
	if err != nil || len(rows) != 6 {
		t.Fatal(err, len(rows))
	}
	for i, want := range []string{"", "", "0", "5", ""} {
		row := rows[i+1]
		if row[slices.Index(rows[0], "actual_cached_tokens")] != want || row[slices.Index(rows[0], "abs_error_tokens")] != "" || row[slices.Index(rows[0], "predicted_cached_tokens")] != "" {
			t.Errorf("want actual %q without prediction, got %v", want, row)
		}
	}
}

func TestMissingUsageAndFalseHits(t *testing.T) {
	var n atomic.Int32
	urls := streamBackends(t, func(w http.ResponseWriter, r *http.Request) {
		usage := ""
		if n.Add(1) == 2 {
			usage = "data: {\"usage\":{\"prompt_tokens\":100,\"prompt_tokens_details\":{\"cached_tokens\":0}}}\n\n"
		}
		w.Write([]byte(textEvent + usage + doneEvent))
	})
	out, err := runCLI(t, "-backends", urls, "-strategy=prefix-aware", "-workload=hotspot", "-requests=2")
	if err != nil || !strings.Contains(out, "| 0.0% | N/A | 80.0 | 100.0% | 1/2 | 0 |") {
		t.Fatalf("missing usage must not increase false hits or dilute MAE: %v %s", err, out)
	}
}

func TestCacheUnavailable(t *testing.T) {
	urls := streamBackends(t, func(w http.ResponseWriter, r *http.Request) { w.Write([]byte(textEvent + doneEvent)) })
	out, err := runCLI(t, "-backends", urls, "-strategy=hybrid", "-workload=shared")
	if err != nil || !strings.Contains(out, "| N/A | N/A | N/A | N/A | 0/1 | 0 |") {
		t.Fatalf("no cache measurements: %v %s", err, out)
	}
}

func TestCounterWindows(t *testing.T) {
	for _, tc := range []struct{ name, after, want string }{
		{"normal", "vllm:prefix_cache_hits_total 15\nvllm:prefix_cache_queries_total 30", "50.0%"},
		{"missing", "vllm:prefix_cache_queries_total 30", "N/A"},
		{"reset", "vllm:prefix_cache_hits_total 2\nvllm:prefix_cache_queries_total 4", "N/A"},
		{"failed", "", "N/A"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var sent atomic.Bool
			server := func(after string) *httptest.Server {
				s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					if r.URL.Path == "/metrics" {
						if !sent.Load() {
							w.Write([]byte("vllm:prefix_cache_hits_total 10\nvllm:prefix_cache_queries_total 20"))
							return
						}
						if after == "" {
							w.WriteHeader(500)
							return
						}
						w.Write([]byte(after))
						return
					}
					sent.Store(true)
					w.Header().Set("Content-Type", "text/event-stream")
					w.Write([]byte(textEvent + doneEvent))
				}))
				t.Cleanup(s.Close)
				return s
			}
			a, b := server(tc.after), server("vllm:prefix_cache_hits_total 30\nvllm:prefix_cache_queries_total 60")
			out, err := runCLI(t, "-backends", a.URL+","+b.URL, "-strategy=rr", "-workload=shared")
			if err != nil || !strings.Contains(out, "| N/A | "+tc.want+" | N/A | N/A |") {
				t.Fatalf("invalid counter window: %v %s", err, out[strings.LastIndex(out, "\n| ")+1:])
			}
		})
	}
}
