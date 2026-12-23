"""Readers and writers for the corpus formats used in this project."""
import hashlib
import json
import os
from typing import Iterable, Iterator

EOT = "<|endoftext|>"


def read_eot_txt(path: str) -> Iterator[str]:
    """Documents from a text file with an `<|endoftext|>` line after each document (Assignment 1 format)."""
    buf = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip() == EOT:
                doc = "\n".join(buf).strip()
                buf = []
                if doc:
                    yield doc
            else:
                buf.append(line.rstrip("\n"))
    doc = "\n".join(buf).strip()
    if doc:
        yield doc


def read_jsonl(path: str) -> Iterator[dict]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path: str, records: Iterable[dict]) -> int:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    n = 0
    tmp = path + ".partial"
    with open(tmp, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    os.replace(tmp, path)
    return n


def sha256_file(path: str, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def text_hash(text: str) -> str:
    return hashlib.blake2b(text.encode("utf-8"), digest_size=12).hexdigest()
