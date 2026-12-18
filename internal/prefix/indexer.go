package prefix

import (
	"container/list"
	"encoding/binary"
	"hash/fnv"
	"strings"
	"sync"
	"time"
)

const defaultBlockSize = 16

// Config configures chained block hashing and local prefix cache indexing.
type Config struct {
	BlockSize       int
	MaxBlocksPerPod int           // <= 0 means unlimited (baseline without LRU)
	TTL             time.Duration // <= 0 means no TTL expiry
}

// Entry represents a cached prefix block recorded on a specific Pod.
type Entry struct {
	BlockHash  uint64
	PodUID     string
	TokenCount int
	LastAccess time.Time
	ExpireAt   time.Time
}

// Tokenize splits text into approximate whitespace-delimited tokens (v1 text-level approximation).
func Tokenize(text string) []string {
	return strings.Fields(text)
}

// HashBlocks splits text into fixed-size token blocks and computes chained 64-bit FNV-1a hashes:
// H1 = Hash(modelID, Block1), H2 = Hash(H1, Block2), ...
// Only full blocks of size blockSize are hashed (aligning with vLLM APC full-block caching).
func HashBlocks(modelID, text string, blockSize int) []uint64 {
	hashes, _ := HashBlocksAndCount(modelID, text, blockSize)
	return hashes
}

// HashBlocksAndCount computes chained block hashes and total whitespace-delimited token count
// in a single zero-slice streaming pass (avoiding strings.Fields heap allocations on hot paths).
func HashBlocksAndCount(modelID, text string, blockSize int) ([]uint64, int) {
	if blockSize <= 0 {
		blockSize = defaultBlockSize
	}

	h := fnv.New64a()
	var prevBuf [8]byte
	h.Write([]byte(modelID))
	prev := h.Sum64()

	var (
		hashes     []uint64
		totalTok   int
		inBlock    int
		n          = len(text)
		i          = 0
	)

	h.Reset()
	binary.LittleEndian.PutUint64(prevBuf[:], prev)
	h.Write(prevBuf[:])

	for i < n {
		// Skip ASCII whitespace quickly; fall back for non-ASCII runes only if needed.
		for i < n && isSpaceByte(text[i]) {
			i++
		}
		if i >= n {
			break
		}
		start := i
		for i < n && !isSpaceByte(text[i]) {
			i++
		}
		tok := text[start:i]
		totalTok++

		h.Write([]byte{0})
		h.Write([]byte(tok))
		inBlock++

		if inBlock == blockSize {
			prev = h.Sum64()
			hashes = append(hashes, prev)
			inBlock = 0
			h.Reset()
			binary.LittleEndian.PutUint64(prevBuf[:], prev)
			h.Write(prevBuf[:])
		}
	}
	return hashes, totalTok
}

func isSpaceByte(c byte) bool {
	return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f'
}

type podLRU struct {
	order *list.List // front = MRU, back = LRU; elements store uint64 blockHash
	nodes map[uint64]*list.Element
}

func newPodLRU() *podLRU {
	return &podLRU{
		order: list.New(),
		nodes: make(map[uint64]*list.Element),
	}
}

// Indexer maintains a concurrency-safe per-Pod LRU + TTL approximate prefix cache index.
type Indexer struct {
	cfg Config

	mu        sync.RWMutex
	byBlock   map[uint64]map[string]*Entry // blockHash -> podUID -> Entry
	byPod     map[string]*podLRU
	total     int
	evictions int64
}

// NewIndexer builds an Indexer with the given configuration.
func NewIndexer(cfg Config) *Indexer {
	if cfg.BlockSize <= 0 {
		cfg.BlockSize = defaultBlockSize
	}
	return &Indexer{
		cfg:     cfg,
		byBlock: make(map[uint64]map[string]*Entry),
		byPod:   make(map[string]*podLRU),
	}
}

// BlockSize returns the configured token block size.
func (idx *Indexer) BlockSize() int {
	return idx.cfg.BlockSize
}

// Record stores or refreshes chained prefix block hashes for podUID, enforcing per-Pod LRU capacity.
func (idx *Indexer) Record(podUID string, hashes []uint64, now time.Time) {
	if podUID == "" || len(hashes) == 0 {
		return
	}

	idx.mu.Lock()
	defer idx.mu.Unlock()

	pl, ok := idx.byPod[podUID]
	if !ok {
		pl = newPodLRU()
		idx.byPod[podUID] = pl
	}

	var expireAt time.Time
	if idx.cfg.TTL > 0 {
		expireAt = now.Add(idx.cfg.TTL)
	}

	for i, bh := range hashes {
		podsMap, ok := idx.byBlock[bh]
		if !ok {
			podsMap = make(map[string]*Entry)
			idx.byBlock[bh] = podsMap
		}

		if existing, exists := podsMap[podUID]; exists {
			existing.LastAccess = now
			existing.ExpireAt = expireAt
			if elem, ok := pl.nodes[bh]; ok {
				pl.order.MoveToFront(elem)
			}
			continue
		}

		podsMap[podUID] = &Entry{
			BlockHash:  bh,
			PodUID:     podUID,
			TokenCount: (i + 1) * idx.cfg.BlockSize,
			LastAccess: now,
			ExpireAt:   expireAt,
		}
		elem := pl.order.PushFront(bh)
		pl.nodes[bh] = elem
		idx.total++

		if idx.cfg.MaxBlocksPerPod > 0 {
			for pl.order.Len() > idx.cfg.MaxBlocksPerPod {
				oldest := pl.order.Back()
				if oldest == nil {
					break
				}
				oldHash := oldest.Value.(uint64)
				pl.order.Remove(oldest)
				delete(pl.nodes, oldHash)
				if oldPods, exists := idx.byBlock[oldHash]; exists {
					if _, had := oldPods[podUID]; had {
						delete(oldPods, podUID)
						idx.total--
						idx.evictions++
					}
					if len(oldPods) == 0 {
						delete(idx.byBlock, oldHash)
					}
				}
			}
		}
	}
}

// MatchLongest returns the longest contiguous non-expired cached prefix token count for each allowed Pod.
func (idx *Indexer) MatchLongest(hashes []uint64, allowedPods map[string]struct{}, now time.Time) map[string]int {
	if len(hashes) == 0 || len(allowedPods) == 0 {
		return nil
	}

	idx.mu.RLock()
	defer idx.mu.RUnlock()

	matched := make(map[string]int)
	for i, bh := range hashes {
		podsMap, ok := idx.byBlock[bh]
		if !ok {
			break
		}
		tokens := (i + 1) * idx.cfg.BlockSize
		anyAlive := false
		for podUID, entry := range podsMap {
			if _, ok := allowedPods[podUID]; !ok {
				continue
			}
			if i > 0 && matched[podUID] != i*idx.cfg.BlockSize {
				continue
			}
			if !entry.ExpireAt.IsZero() && now.After(entry.ExpireAt) {
				continue
			}
			matched[podUID] = tokens
			anyAlive = true
		}
		if !anyAlive {
			break
		}
	}
	return matched
}

// RemovePod deletes all prefix cache index entries belonging to podUID.
func (idx *Indexer) RemovePod(podUID string) {
	if podUID == "" {
		return
	}

	idx.mu.Lock()
	defer idx.mu.Unlock()

	pl, ok := idx.byPod[podUID]
	if !ok {
		return
	}
	for bh := range pl.nodes {
		if podsMap, exists := idx.byBlock[bh]; exists {
			if _, had := podsMap[podUID]; had {
				delete(podsMap, podUID)
				idx.total--
			}
			if len(podsMap) == 0 {
				delete(idx.byBlock, bh)
			}
		}
	}
	delete(idx.byPod, podUID)
}

// Size returns the total number of (blockHash, podUID) entries currently stored.
func (idx *Indexer) Size() int {
	idx.mu.RLock()
	defer idx.mu.RUnlock()
	return idx.total
}

// Evictions returns the cumulative count of LRU-evicted entries.
func (idx *Indexer) Evictions() int64 {
	idx.mu.RLock()
	defer idx.mu.RUnlock()
	return idx.evictions
}
