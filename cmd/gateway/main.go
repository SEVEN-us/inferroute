package main

import (
	"context"
	"flag"
	"log"
	"net/http"
	netpprof "net/http/pprof"
	"os"
	"os/signal"
	"runtime"
	"syscall"
	"time"

	"inferroute/internal/discovery"
	"inferroute/internal/gateway"
	"inferroute/internal/metrics"
	"inferroute/internal/prefix"
	"inferroute/internal/router"

	"k8s.io/client-go/kubernetes"
	"k8s.io/client-go/rest"
	"k8s.io/client-go/tools/clientcmd"
)

func main() {
	defaultBackend := os.Getenv("BACKEND_URL")
	if defaultBackend == "" {
		defaultBackend = "http://127.0.0.1:8000"
	}

	addr := flag.String("addr", ":8080", "gateway HTTP listen address")
	backendURL := flag.String("backend", defaultBackend, "static upstream vLLM URL (used when -service is empty)")
	namespace := flag.String("namespace", "", "Kubernetes namespace to watch EndpointSlices")
	serviceName := flag.String("service", "", "Kubernetes Service name to discover backend Pods via EndpointSlice Informer")
	backendPort := flag.Int("backend-port", 8000, "fallback backend port if not specified in EndpointSlice")
	kubeconfig := flag.String("kubeconfig", "", "optional path to kubeconfig (defaults to in-cluster config)")
	strategy := flag.String("strategy", string(router.StrategyHybrid), "routing strategy: rr | least-load | prefix-aware | hybrid")
	blockSize := flag.Int("block-size", 16, "prefix cache token block size")
	prefixMaxBlocks := flag.Int("prefix-max-blocks", 2048, "per-Pod LRU block cap for prefix index (0 = unlimited)")
	prefixTTL := flag.Duration("prefix-ttl", 5*time.Minute, "TTL expiry for prefix index entries (0 = no expiry)")
	prefixBonus := flag.Float64("prefix-bonus-weight", 6.0, "hybrid soft scoring weight for prefix cache match ratio")
	maxQueuePerPod := flag.Int64("max-queue-per-pod", 8, "hard overload threshold for waiting+inflight per Pod (0 = disabled)")
	maxKVUsage := flag.Float64("max-kv-usage", 0.90, "hard overload threshold for KV cache usage ratio (0 = disabled)")
	rejectOnOverload := flag.Bool("reject-on-overload", true, "return HTTP 429 when all Pods exceed overload thresholds")
	scrapeInterval := flag.Duration("scrape-interval", 1*time.Second, "interval for scraping backend /metrics")
	scrapeTimeout := flag.Duration("scrape-timeout", 500*time.Millisecond, "per-pod /metrics scrape timeout")
	staleAfter := flag.Duration("stale-after", 5*time.Second, "duration after which unrefreshed metrics become stale")
	dialTimeout := flag.Duration("dial-timeout", 3*time.Second, "upstream TCP dial timeout")
	headerTimeout := flag.Duration("response-header-timeout", 30*time.Second, "upstream response header timeout")
	pprofAddr := flag.String("pprof-addr", "", "optional isolated pprof listen address (e.g. 127.0.0.1:6060)")
	flag.Parse()

	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()

	store := metrics.NewStore()
	prefixIndexer := prefix.NewIndexer(prefix.Config{
		BlockSize:       *blockSize,
		MaxBlocksPerPod: *prefixMaxBlocks,
		TTL:             *prefixTTL,
	})
	var lister gateway.EndpointLister

	if *serviceName != "" {
		ns := *namespace
		if ns == "" {
			ns = "default"
		}
		k8sClient, err := buildKubeClient(*kubeconfig)
		if err != nil {
			log.Fatalf("init kubernetes client failed: %v", err)
		}
		pool := discovery.NewEndpointSlicePool(k8sClient, discovery.Config{
			Namespace:   ns,
			ServiceName: *serviceName,
			DefaultPort: int32(*backendPort),
			OnPodRemoved: func(podID string) {
				store.RemovePod(podID)
				prefixIndexer.RemovePod(podID)
				log.Printf("endpointslice discovery: removed pod %s (metrics + prefix cache cleaned)", podID)
			},
		})
		if err := pool.Start(ctx); err != nil {
			log.Fatalf("start endpointslice discovery failed: %v", err)
		}
		lister = pool
		log.Printf("inferroute gateway discovery mode=k8s (namespace=%s, service=%s, readyPods=%d, strategy=%s)",
			ns, *serviceName, len(pool.Endpoints()), *strategy)
	} else {
		staticSel, err := gateway.NewStaticSelector(*backendURL)
		if err != nil {
			log.Fatalf("invalid backend URL %q: %v", *backendURL, err)
		}
		lister = staticSel
		log.Printf("inferroute gateway discovery mode=static (backend=%s, strategy=%s)", *backendURL, *strategy)
	}

	collector := metrics.NewCollector(lister, store, metrics.CollectorConfig{
		Interval: *scrapeInterval,
		Timeout:  *scrapeTimeout,
	})
	go collector.Start(ctx)

	rt := router.New(lister, store, router.Config{
		Strategy:              router.Strategy(*strategy),
		StaleAfter:            *staleAfter,
		PrefixIndexer:         prefixIndexer,
		PrefixBonusWeight:     *prefixBonus,
		MaxQueuePerPod:        *maxQueuePerPod,
		MaxKVUsage:            *maxKVUsage,
		RejectOnAllOverloaded: *rejectOnOverload,
	})

	gw := gateway.New(rt, gateway.Config{
		DialTimeout:           *dialTimeout,
		ResponseHeaderTimeout: *headerTimeout,
	})
	defer gw.Close()

	httpServer := &http.Server{
		Addr:              *addr,
		Handler:           gw,
		ReadHeaderTimeout: 10 * time.Second,
	}

	var pprofServer *http.Server
	if *pprofAddr != "" {
		runtime.SetMutexProfileFraction(5)
		runtime.SetBlockProfileRate(1000)
		pprofMux := http.NewServeMux()
		pprofMux.HandleFunc("/debug/pprof/", netpprof.Index)
		pprofMux.HandleFunc("/debug/pprof/cmdline", netpprof.Cmdline)
		pprofMux.HandleFunc("/debug/pprof/profile", netpprof.Profile)
		pprofMux.HandleFunc("/debug/pprof/symbol", netpprof.Symbol)
		pprofMux.HandleFunc("/debug/pprof/trace", netpprof.Trace)
		pprofServer = &http.Server{
			Addr:              *pprofAddr,
			Handler:           pprofMux,
			ReadHeaderTimeout: 10 * time.Second,
		}
		go func() {
			log.Printf("inferroute pprof listening on %s (isolated admin mux)", *pprofAddr)
			if err := pprofServer.ListenAndServe(); err != nil && err != http.ErrServerClosed {
				log.Printf("pprof server error: %v", err)
			}
		}()
	}

	go func() {
		log.Printf("inferroute gateway listening on %s", *addr)
		if err := httpServer.ListenAndServe(); err != nil && err != http.ErrServerClosed {
			log.Fatalf("gateway server error: %v", err)
		}
	}()

	<-ctx.Done()
	log.Printf("inferroute gateway shutting down...")
	shutdownCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	_ = httpServer.Shutdown(shutdownCtx)
	if pprofServer != nil {
		_ = pprofServer.Shutdown(shutdownCtx)
	}
}

func buildKubeClient(kubeconfigPath string) (kubernetes.Interface, error) {
	if kubeconfigPath != "" {
		cfg, err := clientcmd.BuildConfigFromFlags("", kubeconfigPath)
		if err != nil {
			return nil, err
		}
		return kubernetes.NewForConfig(cfg)
	}
	cfg, err := rest.InClusterConfig()
	if err != nil {
		return nil, err
	}
	return kubernetes.NewForConfig(cfg)
}
