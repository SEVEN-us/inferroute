package prefix

import (
	"fmt"
	"strings"
	"sync"
	"testing"
	"time"
)

func repeatWords(prefix string, n int) string {
	words := make([]string, n)
	for i := 0; i < n; i++ {
		words[i] = fmt.Sprintf("%s%d", prefix, i)
	}
	return strings.Join(words, " ")
}

func TestHashBlocks_ChainedBehavior(t *testing.T) {
	b1 := repeatWords("sys", 16)
	b2 := repeatWords("rule", 16)
	b3 := repeatWords("hist", 16)
	b4a := repeatWords("qa", 16)
	b4b := repeatWords("qb", 16)

	hA := HashBlocks("qwen2.5", b1+" "+b2+" "+b3+" "+b4a, 16)
	hB := HashBlocks("qwen2.5", b1+" "+b2+" "+b3+" "+b4b, 16)
	if len(hA) != 4 || len(hB) != 4 {
		t.Fatalf("expected 4 full blocks, got len(hA)=%d len(hB)=%d", len(hA), len(hB))
	}

	// Tail change: first 3 chained hashes MUST match, 4th MUST differ.
	for i := 0; i < 3; i++ {
		if hA[i] != hB[i] {
			t.Fatalf("block %d hash mismatch on tail-only edit: %x vs %x", i, hA[i], hB[i])
		}
	}
	if hA[3] == hB[3] {
		t.Fatalf("block 3 hash should differ when tail changed")
	}

	// Head change (single token changed in Block 1): ALL 4 hashes MUST avalanche and differ!
	b1Edited := strings.Replace(b1, "sys0", "sysX", 1)
	hHead := HashBlocks("qwen2.5", b1Edited+" "+b2+" "+b3+" "+b4a, 16)
	for i := 0; i < 4; i++ {
		if hHead[i] == hA[i] {
			t.Fatalf("block %d hash did not avalanche after head edit", i)
		}
	}

	// Different model ID MUST isolate hashes even for identical text.
	hOtherModel := HashBlocks("llama3", b1+" "+b2+" "+b3+" "+b4a, 16)
	if hOtherModel[0] == hA[0] {
		t.Fatalf("different model IDs produced identical H1 hash")
	}

	// Short prompt (< blockSize) yields 0 full blocks.
	if short := HashBlocks("qwen2.5", "hello world", 16); len(short) != 0 {
		t.Fatalf("expected 0 hashes for prompt shorter than blockSize, got %d", len(short))
	}
}

func TestIndexer_MatchLongestAndPodCleanup(t *testing.T) {
	idx := NewIndexer(Config{BlockSize: 16})
	now := time.Now()

	b1 := repeatWords("a", 16)
	b2 := repeatWords("b", 16)
	b3 := repeatWords("c", 16)
	b4 := repeatWords("d", 16)

	h2 := HashBlocks("qwen", b1+" "+b2, 16)
	h4 := HashBlocks("qwen", b1+" "+b2+" "+b3+" "+b4, 16)

	// Pod A cached 2 blocks (32 tokens); Pod B cached 4 blocks (64 tokens).
	idx.Record("pod-a", h2, now)
	idx.Record("pod-b", h4, now)

	allowed := map[string]struct{}{"pod-a": {}, "pod-b": {}, "pod-c": {}}
	matches := idx.MatchLongest(h4, allowed, now)
	if matches["pod-a"] != 32 || matches["pod-b"] != 64 || matches["pod-c"] != 0 {
		t.Fatalf("unexpected longest matches: %+v", matches)
	}

	// Removing pod-b must clean all its prefix entries immediately.
	idx.RemovePod("pod-b")
	matchesAfter := idx.MatchLongest(h4, allowed, now)
	if matchesAfter["pod-b"] != 0 || matchesAfter["pod-a"] != 32 {
		t.Fatalf("pod-b entries leaked after RemovePod: %+v", matchesAfter)
	}
}

func TestIndexer_ConcurrentAccessRaceFree(t *testing.T) {
	idx := NewIndexer(Config{BlockSize: 16})
	hashes := HashBlocks("qwen", repeatWords("tok", 64), 16)
	allowed := map[string]struct{}{"pod-1": {}, "pod-2": {}}

	var wg sync.WaitGroup
	for i := 0; i < 20; i++ {
		wg.Add(1)
		go func(n int) {
			defer wg.Done()
			now := time.Now()
			pod := fmt.Sprintf("pod-%d", (n%2)+1)
			idx.Record(pod, hashes, now)
			_ = idx.MatchLongest(hashes, allowed, now)
			if n%5 == 0 {
				idx.RemovePod("pod-2")
			}
		}(i)
	}
	wg.Wait()
}
