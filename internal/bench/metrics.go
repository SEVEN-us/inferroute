// Package bench contains shared checks for the W5 and W9 benchmark clients.
package bench

import (
	"context"
	"fmt"
	"io"
	"net/http"
	"strings"

	"inferroute/internal/metrics"
)

func Scrape(ctx context.Context, base string) (metrics.PodMetrics, error) {
	var zero metrics.PodMetrics
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, strings.TrimRight(base, "/")+"/metrics", nil)
	if err != nil {
		return zero, err
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return zero, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return zero, fmt.Errorf("metrics HTTP %d", resp.StatusCode)
	}
	const limit = 2 << 20
	raw, err := io.ReadAll(io.LimitReader(resp.Body, limit+1))
	if err != nil {
		return zero, err
	}
	if len(raw) > limit {
		return zero, fmt.Errorf("metrics exceed %d bytes", limit)
	}
	return metrics.ParsePrometheus(string(raw))
}
