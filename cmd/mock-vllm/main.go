package main

import (
	"context"
	"flag"
	"log"
	"net/http"
	"os/signal"
	"syscall"
	"time"

	"inferroute/internal/mockvllm"
)

func main() {
	addr := flag.String("addr", ":8000", "HTTP listen address")
	model := flag.String("model", "qwen2.5-7b-mock", "simulated model name")
	ttft := flag.Duration("ttft", 120*time.Millisecond, "simulated time-to-first-token")
	tokenInterval := flag.Duration("token-interval", 35*time.Millisecond, "interval between generated tokens")
	defaultTokens := flag.Int("default-tokens", 24, "default number of tokens when max_tokens is omitted")
	maxRunning := flag.Int("max-running", 4, "maximum concurrent running inference slots")
	blockSize := flag.Int("block-size", 16, "simulated APC prefix block size in tokens")
	maxKVBlocks := flag.Int("max-kv-blocks", 0, "simulated VRAM LRU block capacity (0 = unlimited)")
	flag.Parse()

	srv := mockvllm.NewServer(mockvllm.Config{
		ModelName:     *model,
		TTFT:          *ttft,
		TokenInterval: *tokenInterval,
		DefaultTokens: *defaultTokens,
		MaxRunning:    *maxRunning,
		BlockSize:     *blockSize,
		MaxKVBlocks:   *maxKVBlocks,
	})

	httpServer := &http.Server{
		Addr:              *addr,
		Handler:           srv,
		ReadHeaderTimeout: 10 * time.Second,
	}

	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()

	go func() {
		log.Printf("mock-vllm listening on %s (model=%s, ttft=%v, interval=%v, maxRunning=%d)",
			*addr, *model, *ttft, *tokenInterval, *maxRunning)
		if err := httpServer.ListenAndServe(); err != nil && err != http.ErrServerClosed {
			log.Fatalf("mock-vllm server error: %v", err)
		}
	}()

	<-ctx.Done()
	log.Printf("mock-vllm shutting down...")
	shutdownCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	_ = httpServer.Shutdown(shutdownCtx)
}
