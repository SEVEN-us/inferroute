package prefix

import (
	"testing"
	"time"
)

func TestIndexer_PerPodLRU_EvictsOldestAndIsolatesPods(t *testing.T) {
	// Each Pod holds at most 4 blocks (= 2 prefixes of 32 tokens each).
	idx := NewIndexer(Config{
		BlockSize:       16,
		MaxBlocksPerPod: 4,
	})
	now := time.Now()
	allowed := map[string]struct{}{"pod-a": {}, "pod-b": {}}

	h1 := HashBlocks("qwen", repeatWords("p1_", 32), 16) // 2 blocks
	h2 := HashBlocks("qwen", repeatWords("p2_", 32), 16) // 2 blocks
	h3 := HashBlocks("qwen", repeatWords("p3_", 32), 16) // 2 blocks
	hX := HashBlocks("qwen", repeatWords("px_", 32), 16) // 2 blocks on pod-b

	idx.Record("pod-a", h1, now)
	idx.Record("pod-a", h2, now.Add(time.Second))
	idx.Record("pod-b", hX, now.Add(time.Second))

	// Touch h1 again on pod-a so h2 becomes the least-recently-used prefix!
	idx.Record("pod-a", h1, now.Add(2*time.Second))

	// Recording h3 on pod-a exceeds 4-block limit -> MUST evict h2 (LRU), keeping h1 and h3!
	idx.Record("pod-a", h3, now.Add(3*time.Second))

	if m := idx.MatchLongest(h2, allowed, now.Add(4*time.Second)); m["pod-a"] != 0 {
		t.Fatalf("expected LRU prefix h2 to be evicted from pod-a, got matched=%d", m["pod-a"])
	}
	if m := idx.MatchLongest(h1, allowed, now.Add(4*time.Second)); m["pod-a"] != 32 {
		t.Fatalf("expected recently-touched h1 to remain on pod-a (32), got %d", m["pod-a"])
	}
	if m := idx.MatchLongest(h3, allowed, now.Add(4*time.Second)); m["pod-a"] != 32 {
		t.Fatalf("expected newly-recorded h3 to remain on pod-a (32), got %d", m["pod-a"])
	}
	// Pod A eviction must NEVER evict Pod B's independent cache!
	if m := idx.MatchLongest(hX, allowed, now.Add(4*time.Second)); m["pod-b"] != 32 {
		t.Fatalf("pod-a eviction wrongly affected pod-b cache: got %d", m["pod-b"])
	}
	if idx.Size() != 6 { // 4 blocks on pod-a + 2 blocks on pod-b
		t.Fatalf("indexer size = %d, want 6", idx.Size())
	}
}

func TestIndexer_TTL_ExpiresStaleEntriesAndRefreshes(t *testing.T) {
	idx := NewIndexer(Config{
		BlockSize: 16,
		TTL:       200 * time.Millisecond,
	})
	t0 := time.Now()
	allowed := map[string]struct{}{"pod-a": {}}
	h := HashBlocks("qwen", repeatWords("ttl_", 32), 16)

	idx.Record("pod-a", h, t0)

	// Within TTL -> hits 32 tokens.
	if m := idx.MatchLongest(h, allowed, t0.Add(100*time.Millisecond)); m["pod-a"] != 32 {
		t.Fatalf("expected hit within TTL, got %d", m["pod-a"])
	}
	// Past TTL -> expired (0 tokens).
	if m := idx.MatchLongest(h, allowed, t0.Add(250*time.Millisecond)); m["pod-a"] != 0 {
		t.Fatalf("expected expired entry to return 0 after TTL, got %d", m["pod-a"])
	}
	// Re-recording refreshes TTL.
	idx.Record("pod-a", h, t0.Add(300*time.Millisecond))
	if m := idx.MatchLongest(h, allowed, t0.Add(400*time.Millisecond)); m["pod-a"] != 32 {
		t.Fatalf("expected refreshed entry to hit 32, got %d", m["pod-a"])
	}
}
