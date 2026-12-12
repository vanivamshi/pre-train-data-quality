"""MinHash-LSH fuzzy deduplication, written from scratch (numpy + scipy).

Signature: word 5-gram shingles of normalized text -> 32-bit shingle hashes -> 112 universal hash
permutations h_i(x) = (a_i * x + b_i) mod (2^61 - 1), truncated to 32 bits, minimized over shingles.

LSH: 14 bands x 8 rows. Two docs with Jaccard similarity s collide in at least one band with probability
1 - (1 - s^8)^14:  s=0.70 -> 0.45,  s=0.75 -> 0.68,  s=0.80 -> 0.89,  s=0.85 -> 0.98 (FineWeb's setting).

Clustering: every bucket with >1 doc contributes edges (first member <-> others); connected components of
that graph are duplicate clusters and we keep exactly one doc (the earliest) per cluster.
"""
from __future__ import annotations

import re
import unicodedata

import numpy as np
import xxhash

MERSENNE = np.uint64((1 << 61) - 1)
MAX32 = np.uint64(0xFFFFFFFF)
_NONWORD = re.compile(r"[^\w\s]+")
_DIGITS = re.compile(r"\d")


def normalize(text: str) -> str:
    """Lowercase, strip accents/punctuation, map digits to 0, collapse whitespace (datatrove-style)."""
    text = unicodedata.normalize("NFD", text.lower())
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    text = _DIGITS.sub("0", _NONWORD.sub(" ", text))
    return " ".join(text.split())


def exact_hash(text: str) -> int:
    """64-bit hash of normalized text, for exact dedup (returned as signed int64 for parquet)."""
    return np.int64(np.uint64(xxhash.xxh64_intdigest(normalize(text).encode()))).item()


class MinHasher:
    def __init__(self, num_perm: int = 112, ngram: int = 5, seed: int = 1):
        rng = np.random.RandomState(seed)
        self.a = rng.randint(1, 1 << 32, size=num_perm, dtype=np.uint64)
        self.b = rng.randint(0, 1 << 32, size=num_perm, dtype=np.uint64)
        self.ngram = ngram
        self.num_perm = num_perm
        # positional multipliers to combine n consecutive word hashes into one shingle hash (vectorized)
        self.pos = np.array([pow(1_000_003, ngram - 1 - i, 1 << 64) for i in range(ngram)], dtype=np.uint64)

    def shingles(self, text: str) -> np.ndarray:
        words = normalize(text).split()
        if not words:
            return np.zeros(1, dtype=np.uint64)
        wh = np.fromiter((xxhash.xxh32_intdigest(w.encode()) for w in words), dtype=np.uint64, count=len(words))
        n = self.ngram
        if len(wh) < n:
            wh = np.pad(wh, (0, n - len(wh)))
        win = np.lib.stride_tricks.sliding_window_view(wh, n)          # (m, n)
        sh = (win * self.pos).sum(axis=1, dtype=np.uint64)             # wraps mod 2^64 (intended)
        sh = (sh ^ (sh >> np.uint64(29))) & MAX32                      # fold to 32 bits
        return np.unique(sh)

    def signature(self, text: str) -> np.ndarray:
        sh = self.shingles(text)
        # (m,1)*(1,P): 32-bit * 32-bit fits in uint64; "+ b" may wrap mod 2^64, which is still a valid hash
        h = (sh[:, None] * self.a[None, :] + self.b[None, :]) % MERSENNE
        return (h & MAX32).min(axis=0).astype(np.uint32)


def lsh_edges(sigs: np.ndarray, bands: int, rows: int) -> np.ndarray:
    """sigs: (N, bands*rows) uint32 -> (E, 2) int64 edges between docs sharing any band bucket."""
    n = sigs.shape[0]
    assert sigs.shape[1] >= bands * rows
    edges = []
    mult = np.array([pow(0x9E3779B97F4A7C15, r + 1, 1 << 64) for r in range(rows)], dtype=np.uint64)
    idx = np.arange(n, dtype=np.int64)
    for b in range(bands):
        band = sigs[:, b * rows:(b + 1) * rows].astype(np.uint64)
        key = (band * mult).sum(axis=1, dtype=np.uint64) ^ np.uint64(b)
        order = np.argsort(key, kind="stable")
        k = key[order]
        same = np.flatnonzero(k[1:] == k[:-1]) + 1                      # positions equal to their predecessor
        if same.size == 0:
            continue
        # run start for each position: the first index of the run of equal keys
        starts = np.flatnonzero(np.r_[True, k[1:] != k[:-1]])
        run_start = starts[np.searchsorted(starts, same, side="right") - 1]
        edges.append(np.stack([idx[order[run_start]], idx[order[same]]], axis=1))
    if not edges:
        return np.zeros((0, 2), dtype=np.int64)
    return np.unique(np.concatenate(edges), axis=0)


def clusters(n: int, edges: np.ndarray) -> np.ndarray:
    """Connected-component label per doc (labels are arbitrary ints)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    if len(edges) == 0:
        return np.arange(n)
    g = coo_matrix((np.ones(len(edges), dtype=np.int8), (edges[:, 0], edges[:, 1])), shape=(n, n))
    _, labels = connected_components(g, directed=False)
    return labels


def keep_first_per_cluster(labels: np.ndarray) -> np.ndarray:
    """Boolean mask keeping the lowest-index member of each cluster."""
    _, first = np.unique(labels, return_index=True)
    keep = np.zeros(len(labels), dtype=bool)
    keep[first] = True
    return keep
