"""Training mixes over token pools, and a reader for them.

A pool (see scripts/data/tokenize_pools.py) is a flat uint32 token array. It is cut into
non-overlapping blocks of `seq_len` tokens (documents are packed, separated by EOS).
A mix is an index of (pool_id, block) pairs, which yields the requested token budget and language
ratio without copying data.

Block choice is nested by design: each pool's blocks are permuted once with a seed that depends only
on the pool name, and a mix takes a prefix of that permutation. A 90%-Urdu mix therefore contains
every Urdu block of the 75% mix plus more, so ratio ablations differ only in the ratio, not in which
documents were drawn.
"""
import json
import os
import zlib

import numpy as np

SOURCE_SHORT = {"a1_corpus": "ur_a1", "fineweb2_urd": "ur_fw2", "fineweb_edu": "en_fwedu"}
POOL_NAMES = {"ur_a1_train", "ur_a1_val", "ur_a1_test", "ur_fw2_train", "ur_fw2_val",
              "en_fwedu_train", "en_fwedu_val"}


def pool_name(source: str, split: str) -> str:
    return f"{SOURCE_SHORT[source]}_{split}"


def load_pool(pools_dir: str, name: str) -> np.ndarray:
    return np.memmap(os.path.join(pools_dir, f"{name}.bin"), dtype=np.uint32, mode="r")


def block_order(name: str, n_blocks: int, seed: int) -> np.ndarray:
    """Fixed permutation of a pool's blocks; depends only on (seed, pool name, n_blocks)."""
    rng = np.random.default_rng([seed, zlib.crc32(name.encode())])
    return rng.permutation(n_blocks)


def plan_mix(cfg: dict, pool_tokens: dict) -> dict:
    """Number of blocks to take from each pool.

    cfg: {total_tokens, seq_len, languages: {lang: {ratio, pools: {pool: weight | null}}}}
    A null weight means "proportional to the pool's size" within that language.
    """
    seq_len, total = cfg["seq_len"], cfg["total_tokens"]
    ratios = [v["ratio"] for v in cfg["languages"].values()]
    if abs(sum(ratios) - 1) > 1e-6:
        raise ValueError(f"language ratios sum to {sum(ratios)}, expected 1")
    plan = {}
    for lang, spec in cfg["languages"].items():
        if spec["ratio"] == 0:
            continue
        pools = spec["pools"]
        if all(w is None for w in pools.values()):
            weights = {p: pool_tokens[p] for p in pools}
        else:
            weights = {p: float(w) for p, w in pools.items()}
        wsum = sum(weights.values())
        for p, w in weights.items():
            need = round(total * spec["ratio"] * w / wsum / seq_len)
            have = pool_tokens[p] // seq_len
            if need > have:
                raise ValueError(f"{p}: mix needs {need:,} blocks but the pool has only {have:,}")
            plan[p] = need
    return plan


def build_mix(cfg: dict, pools_dir: str, out_dir: str) -> dict:
    with open(os.path.join(pools_dir, "manifest.json")) as f:
        pools_manifest = json.load(f)
    pool_tokens = {p: v["tokens"] for p, v in pools_manifest["pools"].items()}
    seed, seq_len = cfg["seed"], cfg["seq_len"]
    plan = plan_mix(cfg, pool_tokens)
    pool_ids = sorted(plan)
    parts = []
    for pid, p in enumerate(pool_ids):
        blocks = block_order(p, pool_tokens[p] // seq_len, seed)[:plan[p]]
        parts.append(np.stack([np.full(len(blocks), pid), blocks], axis=1))
    index = np.concatenate(parts).astype(np.int64)
    index = index[np.random.default_rng(seed).permutation(len(index))]

    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, "index.npy"), index)
    n_tokens = {p: int(plan[p] * seq_len) for p in pool_ids}
    total = sum(n_tokens.values())
    manifest = {
        "name": cfg["name"], "config": cfg, "seq_len": seq_len, "pools": pool_ids,
        "pools_dir": pools_dir, "pools_manifest_created": pools_manifest["created"],
        "blocks": len(index), "tokens": total,
        "tokens_per_pool": n_tokens,
        "fraction_of_pool_used": {p: round(n_tokens[p] / pool_tokens[p], 4) for p in pool_ids},
        "language_share": {lang: round(sum(n_tokens.get(p, 0) for p in spec["pools"]) / total, 4)
                           for lang, spec in cfg["languages"].items()},
    }
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    return manifest


class _LazyPools:
    """Opens pool memmaps on first use in each process, so DataLoader workers never pickle them."""

    def __init__(self, pools_dir: str, names):
        self.pools_dir, self.names, self._pools = pools_dir, list(names), None

    def __getitem__(self, pid: int) -> np.ndarray:
        if self._pools is None:
            self._pools = [load_pool(self.pools_dir, n) for n in self.names]
        return self._pools[pid]

    def __getstate__(self):
        return {"pools_dir": self.pools_dir, "names": self.names, "_pools": None}


class MixedBlockDataset:
    """Map-style dataset over a built mix: item i is an int64 array of `seq_len` token ids.

    Works directly with torch.utils.data.DataLoader (numpy arrays are collated into tensors);
    use the tokens as both input_ids and labels, since HF causal LMs shift labels internally.
    """

    def __init__(self, mix_dir: str, pools_dir: str | None = None):
        with open(os.path.join(mix_dir, "manifest.json")) as f:
            m = json.load(f)
        self.seq_len = m["seq_len"]
        self.pool_names = m["pools"]
        self.pools = _LazyPools(pools_dir or m["pools_dir"], self.pool_names)
        self.index = np.load(os.path.join(mix_dir, "index.npy"))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        pid, block = self.index[i]
        start = int(block) * self.seq_len
        return np.asarray(self.pools[int(pid)][start:start + self.seq_len], dtype=np.int64)


class PoolBlockDataset:
    """Consecutive blocks of one pool, in order: for perplexity on val/test pools."""

    def __init__(self, pools_dir: str, name: str, seq_len: int, max_blocks: int | None = None):
        self.pools = _LazyPools(pools_dir, [name])
        self.seq_len = seq_len
        n = len(load_pool(pools_dir, name)) // seq_len
        self.n = min(n, max_blocks) if max_blocks else n

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        if not 0 <= i < self.n:
            raise IndexError(i)
        s = i * self.seq_len
        return np.asarray(self.pools[0][s:s + self.seq_len], dtype=np.int64)
