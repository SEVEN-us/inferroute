package main

import (
	"flag"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"inferroute/internal/mockvllm"
)

func TestMain(m *testing.M) {
	if os.Getenv("W5_TEST_CLI") == "1" {
		flag.CommandLine = flag.NewFlagSet("w5", flag.ExitOnError)
		main()
		return
	}
	os.Exit(m.Run())
}

func TestSmokeCLI(t *testing.T) {
	for _, tc := range []struct{ scenario, want string }{
		{"healthy", "PASS: post-cancel"},
		{"partial_metrics", "metrics"},
		{"invalid_json", "non-streaming"},
		{"truncated", "missing_done"},
		{"missing_cache", "cached_tokens"},
		{"warm_miss", "WARM"},
		{"unchanged_hits", "WARM"},
		{"no_text", "cancel"},
		{"stuck", "cancel"},
		{"scrape_failed", "cancel"},
		{"not_active", "cancel"},
	} {
		t.Run(tc.scenario, func(t *testing.T) {
			mock := mockvllm.NewServer(mockvllm.Config{ModelName: "test", TokenInterval: 2 * time.Millisecond})
			var requests atomic.Int32
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path == "/metrics" {
					switch {
					case tc.scenario == "partial_metrics":
						w.Write([]byte("vllm:num_requests_running 0\n"))
						return
					case tc.scenario == "scrape_failed" && mock.CanceledRequests() > 0:
						w.WriteHeader(503)
						return
					case tc.scenario == "stuck" && requests.Load() == 4:
						w.Write([]byte("vllm:num_requests_running 1\nvllm:num_requests_waiting 0\nvllm:kv_cache_usage_perc 0.5\n"))
						return
					case tc.scenario == "not_active" && requests.Load() == 4:
						w.Write([]byte("vllm:num_requests_running 0\nvllm:num_requests_waiting 0\nvllm:kv_cache_usage_perc 0\n"))
						return
					}
					mock.ServeHTTP(w, r)
					return
				}
				n := requests.Add(1)
				if n == 1 && tc.scenario == "invalid_json" {
					w.Write([]byte("{"))
					return
				}
				if n == 4 && tc.scenario == "no_text" {
					w.Write([]byte("data: [DONE]\n\n"))
					return
				}
				if (n == 2 || n == 3) && tc.scenario == "unchanged_hits" {
					w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\ndata: {\"usage\":{\"prompt_tokens\":100,\"prompt_tokens_details\":{\"cached_tokens\":16}}}\n\ndata: [DONE]\n\n"))
					return
				}
				if n == 3 {
					const text = "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\n"
					switch tc.scenario {
					case "truncated":
						w.Write([]byte(text))
						return
					case "missing_cache":
						w.Write([]byte(text + "data: [DONE]\n\n"))
						return
					case "warm_miss":
						w.Write([]byte(text + "data: {\"usage\":{\"prompt_tokens\":100,\"prompt_tokens_details\":{\"cached_tokens\":0}}}\n\ndata: [DONE]\n\n"))
						return
					}
				}
				mock.ServeHTTP(w, r)
			}))
			defer srv.Close()
			cmd := exec.CommandContext(t.Context(), os.Args[0], "-vllm", srv.URL, "-model=test")
			cmd.Env = append(os.Environ(), "W5_TEST_CLI=1")
			raw, err := cmd.CombinedOutput()
			out := string(raw)
			if tc.scenario == "healthy" {
				if err != nil || mock.CanceledRequests() != 1 || !strings.Contains(out, tc.want) {
					t.Fatalf("%v %s", err, out)
				}
				return
			}
			_, failure, _ := strings.Cut(out, "FAIL:")
			if err == nil || !strings.Contains(failure, tc.want) || strings.Contains(out, "PASS: post-cancel") {
				t.Fatalf("want failure %q, got %v ...%s", tc.want, err, out[max(0, len(out)-115):])
			}
		})
	}
}
