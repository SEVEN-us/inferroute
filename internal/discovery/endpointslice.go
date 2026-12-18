package discovery

import (
	"context"
	"fmt"
	"net"
	"net/http"
	"net/url"
	"sort"
	"strconv"
	"sync"
	"sync/atomic"
	"time"

	"inferroute/internal/gateway"

	corev1 "k8s.io/api/core/v1"
	discoveryv1 "k8s.io/api/discovery/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/labels"
	"k8s.io/client-go/informers"
	"k8s.io/client-go/kubernetes"
	discoverylisters "k8s.io/client-go/listers/discovery/v1"
	"k8s.io/client-go/tools/cache"
)

// Config controls EndpointSlice Informer discovery for a target inference Service.
type Config struct {
	Namespace    string
	ServiceName  string
	DefaultPort  int32
	PortName     string
	ResyncPeriod time.Duration
	OnPodRemoved func(podID string)
}

// EndpointSlicePool maintains a live, lock-free-read pool of ready inference Pods
// backed by a scoped client-go EndpointSlice Informer.
type EndpointSlicePool struct {
	client kubernetes.Interface
	cfg    Config

	snapshot atomic.Pointer[[]*gateway.Endpoint]
	rr       atomic.Uint64

	mu        sync.Mutex
	activeIDs map[string]struct{}
}

// NewEndpointSlicePool builds an EndpointSlicePool (call Start to run the Informer).
func NewEndpointSlicePool(client kubernetes.Interface, cfg Config) *EndpointSlicePool {
	if cfg.DefaultPort <= 0 {
		cfg.DefaultPort = 8000
	}
	if cfg.ResyncPeriod <= 0 {
		cfg.ResyncPeriod = 30 * time.Second
	}
	p := &EndpointSlicePool{
		client:    client,
		cfg:       cfg,
		activeIDs: make(map[string]struct{}),
	}
	empty := make([]*gateway.Endpoint, 0)
	p.snapshot.Store(&empty)
	return p
}

// Start runs the scoped EndpointSlice Informer and waits for initial cache sync.
func (p *EndpointSlicePool) Start(ctx context.Context) error {
	if p.client == nil {
		return fmt.Errorf("kubernetes client is nil")
	}
	if p.cfg.Namespace == "" || p.cfg.ServiceName == "" {
		return fmt.Errorf("namespace and service name are required")
	}

	labelSelector := discoveryv1.LabelServiceName + "=" + p.cfg.ServiceName
	factory := informers.NewSharedInformerFactoryWithOptions(
		p.client,
		p.cfg.ResyncPeriod,
		informers.WithNamespace(p.cfg.Namespace),
		informers.WithTweakListOptions(func(opts *metav1.ListOptions) {
			opts.LabelSelector = labelSelector
		}),
	)

	informer := factory.Discovery().V1().EndpointSlices().Informer()
	lister := factory.Discovery().V1().EndpointSlices().Lister()

	_, err := informer.AddEventHandler(cache.ResourceEventHandlerFuncs{
		AddFunc:    func(_ any) { p.rebuild(lister) },
		UpdateFunc: func(_, _ any) { p.rebuild(lister) },
		DeleteFunc: func(_ any) { p.rebuild(lister) },
	})
	if err != nil {
		return fmt.Errorf("register endpointslice event handler: %w", err)
	}

	factory.Start(ctx.Done())
	if !cache.WaitForCacheSync(ctx.Done(), informer.HasSynced) {
		return fmt.Errorf("endpointslice informer failed to sync cache")
	}

	// Ensure snapshot is immediately populated before Start returns.
	p.rebuild(lister)
	return nil
}

// Endpoints returns the current immutable snapshot of healthy backend endpoints.
func (p *EndpointSlicePool) Endpoints() []*gateway.Endpoint {
	ptr := p.snapshot.Load()
	if ptr == nil {
		return nil
	}
	return *ptr
}

// Select implements gateway.Selector with atomic round-robin over currently ready endpoints.
func (p *EndpointSlicePool) Select(ctx context.Context, r *http.Request) (*gateway.Endpoint, error) {
	eps := p.Endpoints()
	if len(eps) == 0 {
		return nil, gateway.ErrNoAvailableBackend
	}
	idx := (p.rr.Add(1) - 1) % uint64(len(eps))
	return eps[idx], nil
}

func (p *EndpointSlicePool) rebuild(lister discoverylisters.EndpointSliceLister) {
	slices, err := lister.EndpointSlices(p.cfg.Namespace).List(labels.Everything())
	if err != nil {
		return
	}

	seen := make(map[string]*gateway.Endpoint)
	nextIDs := make(map[string]struct{})

	for _, slice := range slices {
		if slice.Labels[discoveryv1.LabelServiceName] != p.cfg.ServiceName {
			continue
		}
		port := resolvePort(slice.Ports, p.cfg.PortName, p.cfg.DefaultPort)
		for _, ep := range slice.Endpoints {
			if !isEndpointEligible(ep.Conditions) || len(ep.Addresses) == 0 {
				continue
			}
			addr := ep.Addresses[0]
			hostPort := net.JoinHostPort(addr, strconv.Itoa(int(port)))
			u, err := url.Parse("http://" + hostPort)
			if err != nil {
				continue
			}

			podID := hostPort
			podName := ""
			if ep.TargetRef != nil {
				podName = ep.TargetRef.Name
				if ep.TargetRef.UID != "" {
					podID = string(ep.TargetRef.UID)
				} else if podName != "" {
					podID = podName
				}
			}

			seen[podID] = &gateway.Endpoint{
				ID:      podID,
				PodName: podName,
				URL:     u,
			}
			nextIDs[podID] = struct{}{}
		}
	}

	next := make([]*gateway.Endpoint, 0, len(seen))
	for _, ep := range seen {
		next = append(next, ep)
	}
	sort.Slice(next, func(i, j int) bool {
		if next[i].ID != next[j].ID {
			return next[i].ID < next[j].ID
		}
		return next[i].URL.String() < next[j].URL.String()
	})

	var removed []string
	p.mu.Lock()
	for oldID := range p.activeIDs {
		if _, stillActive := nextIDs[oldID]; !stillActive {
			removed = append(removed, oldID)
		}
	}
	p.activeIDs = nextIDs
	p.snapshot.Store(&next)
	p.mu.Unlock()

	if p.cfg.OnPodRemoved != nil {
		for _, id := range removed {
			p.cfg.OnPodRemoved(id)
		}
	}
}

func isEndpointEligible(cond discoveryv1.EndpointConditions) bool {
	if cond.Ready != nil && !*cond.Ready {
		return false
	}
	if cond.Terminating != nil && *cond.Terminating {
		return false
	}
	return true
}

func resolvePort(ports []discoveryv1.EndpointPort, portName string, fallback int32) int32 {
	if portName != "" {
		for _, p := range ports {
			if p.Name != nil && *p.Name == portName && p.Port != nil && *p.Port > 0 {
				return *p.Port
			}
		}
	}
	for _, p := range ports {
		if p.Port != nil && *p.Port > 0 && (p.Protocol == nil || *p.Protocol == corev1.ProtocolTCP) {
			return *p.Port
		}
	}
	return fallback
}
