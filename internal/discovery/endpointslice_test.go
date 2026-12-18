package discovery

import (
	"bytes"
	"context"
	"net"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strconv"
	"sync"
	"testing"
	"time"

	"inferroute/internal/gateway"
	"inferroute/internal/mockvllm"

	corev1 "k8s.io/api/core/v1"
	discoveryv1 "k8s.io/api/discovery/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/kubernetes/fake"
)

func boolPtr(v bool) *bool    { return &v }
func int32Ptr(v int32) *int32 { return &v }
func strPtr(v string) *string { return &v }

func makeEndpoint(ip, podName, uid string, ready, terminating bool) discoveryv1.Endpoint {
	return discoveryv1.Endpoint{
		Addresses: []string{ip},
		Conditions: discoveryv1.EndpointConditions{
			Ready:       boolPtr(ready),
			Terminating: boolPtr(terminating),
		},
		TargetRef: &corev1.ObjectReference{
			Kind: "Pod",
			Name: podName,
			UID:  types.UID(uid),
		},
	}
}

func makeSlice(ns, name, svc string, port int32, endpoints ...discoveryv1.Endpoint) *discoveryv1.EndpointSlice {
	proto := corev1.ProtocolTCP
	return &discoveryv1.EndpointSlice{
		ObjectMeta: metav1.ObjectMeta{
			Name:      name,
			Namespace: ns,
			Labels: map[string]string{
				discoveryv1.LabelServiceName: svc,
			},
		},
		AddressType: discoveryv1.AddressTypeIPv4,
		Ports: []discoveryv1.EndpointPort{
			{
				Name:     strPtr("http"),
				Port:     int32Ptr(port),
				Protocol: &proto,
			},
		},
		Endpoints: endpoints,
	}
}

func waitUntil(t *testing.T, timeout time.Duration, cond func() bool, desc string) {
	t.Helper()
	deadline := time.Now().Add(timeout)
	for time.Now().Before(deadline) {
		if cond() {
			return
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatalf("timed out waiting for: %s", desc)
}

func TestDiscovery_InitialSync_ReadyPods(t *testing.T) {
	slice := makeSlice("inferroute", "mock-vllm-abc", "mock-vllm", 8000,
		makeEndpoint("10.244.1.10", "mock-vllm-0", "uid-0", true, false),
		makeEndpoint("10.244.2.11", "mock-vllm-1", "uid-1", true, false),
	)
	// Unrelated service slice must be ignored.
	otherSlice := makeSlice("inferroute", "other-svc-xyz", "other-svc", 9000,
		makeEndpoint("10.244.9.99", "other-0", "uid-other", true, false),
	)

	client := fake.NewSimpleClientset(slice, otherSlice)
	pool := NewEndpointSlicePool(client, Config{
		Namespace:   "inferroute",
		ServiceName: "mock-vllm",
		DefaultPort: 8000,
	})

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	if err := pool.Start(ctx); err != nil {
		t.Fatalf("Start failed: %v", err)
	}

	eps := pool.Endpoints()
	if len(eps) != 2 {
		t.Fatalf("got %d endpoints, want 2: %+v", len(eps), eps)
	}
	seen := map[string]string{}
	for _, ep := range eps {
		seen[ep.ID] = ep.URL.String()
	}
	if seen["uid-0"] != "http://10.244.1.10:8000" || seen["uid-1"] != "http://10.244.2.11:8000" {
		t.Fatalf("unexpected endpoints: %+v", seen)
	}
}

func TestDiscovery_FiltersNotReadyAndTerminating(t *testing.T) {
	slice := makeSlice("inferroute", "mock-vllm-abc", "mock-vllm", 8000,
		makeEndpoint("10.244.1.10", "mock-vllm-ready", "uid-ready", true, false),
		makeEndpoint("10.244.1.11", "mock-vllm-notready", "uid-notready", false, false),
		makeEndpoint("10.244.1.12", "mock-vllm-term", "uid-term", true, true),
	)
	client := fake.NewSimpleClientset(slice)
	pool := NewEndpointSlicePool(client, Config{
		Namespace:   "inferroute",
		ServiceName: "mock-vllm",
		DefaultPort: 8000,
	})

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	if err := pool.Start(ctx); err != nil {
		t.Fatalf("Start failed: %v", err)
	}

	eps := pool.Endpoints()
	if len(eps) != 1 || eps[0].ID != "uid-ready" {
		t.Fatalf("expected only uid-ready in pool, got %+v", eps)
	}
}

func TestDiscovery_ScaleOutAddsNewPod(t *testing.T) {
	slice := makeSlice("inferroute", "mock-vllm-abc", "mock-vllm", 8000,
		makeEndpoint("10.244.1.10", "mock-vllm-0", "uid-0", true, false),
		makeEndpoint("10.244.2.11", "mock-vllm-1", "uid-1", true, false),
	)
	client := fake.NewSimpleClientset(slice)
	pool := NewEndpointSlicePool(client, Config{
		Namespace:   "inferroute",
		ServiceName: "mock-vllm",
		DefaultPort: 8000,
	})

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	if err := pool.Start(ctx); err != nil {
		t.Fatalf("Start failed: %v", err)
	}

	// Simulate scale-out to 3 replicas by updating the EndpointSlice.
	updated := slice.DeepCopy()
	updated.Endpoints = append(updated.Endpoints,
		makeEndpoint("10.244.2.12", "mock-vllm-2", "uid-2", true, false),
	)
	if _, err := client.DiscoveryV1().EndpointSlices("inferroute").Update(ctx, updated, metav1.UpdateOptions{}); err != nil {
		t.Fatalf("Update EndpointSlice failed: %v", err)
	}

	waitUntil(t, 2*time.Second, func() bool {
		return len(pool.Endpoints()) == 3
	}, "pool grows to 3 endpoints after scale-out")

	// Verify round-robin Select distributes across all 3 discovered pods.
	hits := map[string]int{}
	for i := 0; i < 6; i++ {
		ep, err := pool.Select(ctx, nil)
		if err != nil {
			t.Fatalf("Select failed: %v", err)
		}
		hits[ep.ID]++
	}
	if hits["uid-0"] != 2 || hits["uid-1"] != 2 || hits["uid-2"] != 2 {
		t.Fatalf("expected even distribution across 3 pods, got %+v", hits)
	}
}

func TestDiscovery_FaultOrDeleteRemovesPodAndFiresCallback(t *testing.T) {
	var (
		mu      sync.Mutex
		removed []string
	)

	slice := makeSlice("inferroute", "mock-vllm-abc", "mock-vllm", 8000,
		makeEndpoint("10.244.1.10", "mock-vllm-0", "uid-0", true, false),
		makeEndpoint("10.244.2.11", "mock-vllm-1", "uid-1", true, false),
	)
	client := fake.NewSimpleClientset(slice)
	pool := NewEndpointSlicePool(client, Config{
		Namespace:   "inferroute",
		ServiceName: "mock-vllm",
		DefaultPort: 8000,
		OnPodRemoved: func(podID string) {
			mu.Lock()
			removed = append(removed, podID)
			mu.Unlock()
		},
	})

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	if err := pool.Start(ctx); err != nil {
		t.Fatalf("Start failed: %v", err)
	}

	// Pod 1 becomes NotReady -> must be evicted immediately and trigger OnPodRemoved.
	faulted := slice.DeepCopy()
	faulted.Endpoints[1].Conditions.Ready = boolPtr(false)
	if _, err := client.DiscoveryV1().EndpointSlices("inferroute").Update(ctx, faulted, metav1.UpdateOptions{}); err != nil {
		t.Fatalf("Update EndpointSlice failed: %v", err)
	}

	waitUntil(t, 2*time.Second, func() bool {
		eps := pool.Endpoints()
		return len(eps) == 1 && eps[0].ID == "uid-0"
	}, "faulted uid-1 removed from pool")

	mu.Lock()
	gotRemoved := append([]string(nil), removed...)
	mu.Unlock()
	if len(gotRemoved) != 1 || gotRemoved[0] != "uid-1" {
		t.Fatalf("OnPodRemoved = %v, want [uid-1]", gotRemoved)
	}

	// Deleting the entire EndpointSlice removes remaining pod too.
	if err := client.DiscoveryV1().EndpointSlices("inferroute").Delete(ctx, "mock-vllm-abc", metav1.DeleteOptions{}); err != nil {
		t.Fatalf("Delete EndpointSlice failed: %v", err)
	}

	waitUntil(t, 2*time.Second, func() bool {
		return len(pool.Endpoints()) == 0
	}, "pool becomes empty after EndpointSlice deletion")
}

func TestDiscovery_AllPodsDown_GatewayReturns503(t *testing.T) {
	backend := httptest.NewServer(mockvllm.NewServer(mockvllm.Config{
		ModelName:     "qwen2.5-7b",
		TTFT:          5 * time.Millisecond,
		TokenInterval: 2 * time.Millisecond,
		DefaultTokens: 2,
		MaxRunning:    2,
	}))
	defer backend.Close()

	u, _ := url.Parse(backend.URL)
	host, portStr, _ := net.SplitHostPort(u.Host)
	portNum, _ := strconv.Atoi(portStr)

	slice := makeSlice("inferroute", "mock-vllm-live", "mock-vllm", int32(portNum),
		makeEndpoint(host, "mock-vllm-0", "uid-live-0", true, false),
	)
	client := fake.NewSimpleClientset(slice)
	pool := NewEndpointSlicePool(client, Config{
		Namespace:   "inferroute",
		ServiceName: "mock-vllm",
		DefaultPort: int32(portNum),
	})

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	if err := pool.Start(ctx); err != nil {
		t.Fatalf("Start failed: %v", err)
	}

	gw := gateway.New(pool, gateway.Config{})
	defer gw.Close()
	gwSrv := httptest.NewServer(gw)
	defer gwSrv.Close()

	body := `{"model":"qwen2.5-7b","messages":[{"role":"user","content":"ping"}],"max_tokens":2,"stream":false}`

	// 1. With 1 Ready pod -> Gateway returns 200 OK.
	resp1, err := http.Post(gwSrv.URL+"/v1/chat/completions", "application/json", bytes.NewBufferString(body))
	if err != nil {
		t.Fatalf("POST #1 failed: %v", err)
	}
	resp1.Body.Close()
	if resp1.StatusCode != http.StatusOK {
		t.Fatalf("status #1 = %d, want 200", resp1.StatusCode)
	}

	// 2. Flip pod to NotReady -> pool drains -> Gateway immediately returns 503.
	down := slice.DeepCopy()
	down.Endpoints[0].Conditions.Ready = boolPtr(false)
	if _, err := client.DiscoveryV1().EndpointSlices("inferroute").Update(ctx, down, metav1.UpdateOptions{}); err != nil {
		t.Fatalf("Update to NotReady failed: %v", err)
	}
	waitUntil(t, 2*time.Second, func() bool {
		return len(pool.Endpoints()) == 0
	}, "pool drains when all pods become NotReady")

	resp2, err := http.Post(gwSrv.URL+"/v1/chat/completions", "application/json", bytes.NewBufferString(body))
	if err != nil {
		t.Fatalf("POST #2 failed: %v", err)
	}
	resp2.Body.Close()
	if resp2.StatusCode != http.StatusServiceUnavailable {
		t.Fatalf("status #2 = %d, want 503", resp2.StatusCode)
	}
}
