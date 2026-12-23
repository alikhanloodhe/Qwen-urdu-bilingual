"""Near-duplicate detection with MinHash + LSH (numpy only).

Settings follow FineWeb: word 5-gram shingles, 14 bands x 8 rows = 112 hash functions.
Candidate pairs from LSH are confirmed by signature agreement >= VERIFY_THRESHOLD,
which estimates Jaccard similarity of the shingle sets.
"""
import numpy as np
import xxhash

NGRAM = 5
BANDS, ROWS = 14, 8
NUM_PERM = BANDS * ROWS
VERIFY_THRESHOLD = 0.75
SEED = 417

_rng = np.random.default_rng(SEED)
_A = (_rng.integers(1, 2**63, NUM_PERM, dtype=np.uint64) << np.uint64(1)) | np.uint64(1)  # odd multipliers
_B = _rng.integers(0, 2**63, NUM_PERM, dtype=np.uint64)
_MIX = np.uint64(0x100000001B3)
_word_cache: dict = {}


def _word_hash(w: str) -> int:
    h = _word_cache.get(w)
    if h is None:
        h = xxhash.xxh64_intdigest(w.encode("utf-8"))
        if len(_word_cache) < 5_000_000:
            _word_cache[w] = h
    return h


def signature(text: str) -> np.ndarray:
    """MinHash signature (NUM_PERM uint64 values) of the document's word 5-gram set."""
    words = text.lower().split()
    if not words:
        return np.full(NUM_PERM, np.iinfo(np.uint64).max, dtype=np.uint64)
    wh = np.fromiter((_word_hash(w) for w in words), dtype=np.uint64, count=len(words))
    if len(wh) >= NGRAM:
        sh = wh[: len(wh) - NGRAM + 1].copy()
        for k in range(1, NGRAM):  # rolling combination of 5 consecutive word hashes (wraps mod 2^64)
            sh = sh * _MIX + wh[k: len(wh) - NGRAM + 1 + k]
    else:
        sh = wh
    sh = np.unique(sh)
    sig = np.full(NUM_PERM, np.iinfo(np.uint64).max, dtype=np.uint64)
    for start in range(0, len(sh), 20_000):  # bound memory for very long documents
        block = sh[start: start + 20_000, None] * _A[None, :] + _B[None, :]
        np.minimum(sig, block.min(axis=0), out=sig)
    return sig


class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, x):
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def cluster(signatures: np.ndarray) -> np.ndarray:
    """Cluster id per document: documents in one cluster are near-duplicates."""
    n = len(signatures)
    uf = UnionFind(n)
    for b in range(BANDS):
        band = np.ascontiguousarray(signatures[:, b * ROWS:(b + 1) * ROWS])
        buckets = {}
        for i in range(n):
            key = band[i].tobytes()
            j = buckets.setdefault(key, i)
            if j != i and uf.find(i) != uf.find(j):
                if np.mean(signatures[i] == signatures[j]) >= VERIFY_THRESHOLD:
                    uf.union(i, j)
    return np.array([uf.find(i) for i in range(n)])
