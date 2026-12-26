# -*- coding: utf-8 -*-
"""Public open-source corpus streaming loaders via hf-mirror.com (China-fast, zero auth).
Each loader streams only the requested number of clean sentences (plus natural previous-sentence context!)
so both local smoke runs (e.g. 20k-50k) and full cloud runs (2M) are fast and low-RAM.
"""
from __future__ import annotations
import json
import os
import re
from pathlib import Path
from typing import Dict, Iterator, List, Tuple

import pyarrow.parquet as pq
import requests

HF_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com").rstrip("/")

_RE_CJK = re.compile(r"[\u4e00-\u9fff]")
_RE_LATIN = re.compile(r"[A-Za-z]{2,}")
_RE_SENT_SPLIT_ZH = re.compile(r"(?<=[。！？!?])\s*|\n+")
_RE_SENT_SPLIT_EN = re.compile(r"(?<=[.!?])\s+|\n+")
_RE_BAD_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\uFFFD]|```|http[s]?://\S{60,}")


def _resolve_url(repo: str, filename: str) -> str:
    return f"{HF_ENDPOINT}/datasets/{repo}/resolve/main/{filename}"


def _clean_zh_or_mixed_sent(s: str) -> str | None:
    s = re.sub(r"\s+", " ", s.strip())
    if len(s) < 6 or len(s) > 90:
        return None
    if _RE_BAD_CHARS.search(s):
        return None
    # Strip leading bullet / list markers
    s = re.sub(r"^(?:[-*•·]|\d+[\.、\)])\s*", "", s).strip()
    if len(s) < 6 or len(s) > 85:
        return None
    if not _RE_CJK.search(s):
        return None
    # Reject markdown tables / excessive symbols
    if s.count("|") >= 2 or s.count("#") >= 2 or s.count("{") >= 2:
        return None
    return s


def _clean_en_sent(s: str) -> str | None:
    s = re.sub(r"\s+", " ", s.strip())
    s = re.sub(r"\s+([,.;:!?])", r"\1", s)
    if len(s) < 10 or len(s) > 120:
        return None
    if _RE_CJK.search(s) or _RE_BAD_CHARS.search(s):
        return None
    # Must be mostly printable ASCII
    ascii_ratio = sum(1 for c in s if 0x20 <= ord(c) < 0x7F) / max(1, len(s))
    if ascii_ratio < 0.98:
        return None
    if s.startswith("=") or s.count("@-@") > 0:
        return None
    return s


def _extract_pairs_from_paragraph(text: str, require_mixed: bool = False) -> List[Tuple[str, str]]:
    """Split a paragraph into clean (prev_context, sentence) pairs."""
    raw_sents = [x.strip() for x in _RE_SENT_SPLIT_ZH.split(text) if x.strip()]
    out: List[Tuple[str, str]] = []
    prev = ""
    for raw in raw_sents:
        s = _clean_zh_or_mixed_sent(raw)
        if not s:
            prev = ""
            continue
        if require_mixed and not _RE_LATIN.search(s):
            prev = s[-40:]
            continue
        out.append((prev[-40:], s))
        prev = s[-40:]
    return out


def stream_hf_jsonl(
    repo: str,
    filename: str,
    text_fields: Tuple[str, ...],
    max_pairs: int,
    require_mixed: bool = False,
    cache_dir: Path | None = None,
) -> Iterator[Tuple[str, str]]:
    """Stream JSONL directly over HTTP (or from local cached file) until max_pairs yielded."""
    url = _resolve_url(repo, filename)
    yielded = 0
    local_file = (cache_dir / f"{repo.replace('/', '__')}__{Path(filename).name}") if cache_dir else None

    def iter_lines():
        if local_file and local_file.exists():
            with local_file.open("r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    yield line
        else:
            with requests.get(url, stream=True, timeout=30) as r:
                r.raise_for_status()
                for raw_line in r.iter_lines(decode_unicode=True):
                    if raw_line:
                        yield raw_line

    for line in iter_lines():
        if yielded >= max_pairs:
            break
        try:
            obj = json.loads(line)
        except Exception:
            continue
        for field in text_fields:
            val = obj.get(field)
            if not isinstance(val, str) or len(val) < 8:
                continue
            for ctx, sent in _extract_pairs_from_paragraph(val, require_mixed=require_mixed):
                yield (ctx, sent)
                yielded += 1
                if yielded >= max_pairs:
                    return


def stream_hf_parquet_en(
    repo: str,
    filename: str,
    text_fields: Tuple[str, ...],
    max_sents: int,
    cache_dir: Path,
) -> Iterator[Tuple[str, str]]:
    """Download a compact parquet shard (cached locally) and yield clean pure-English (ctx, sent) pairs."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    local_file = cache_dir / f"{repo.replace('/', '__')}__{Path(filename).name}"
    if not local_file.exists():
        url = _resolve_url(repo, filename)
        with requests.get(url, stream=True, timeout=(15, 30)) as r:
            r.raise_for_status()
            tmp = local_file.with_suffix(".part")
            with tmp.open("wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 18):
                    if chunk:
                        f.write(chunk)
            tmp.replace(local_file)

    table = pq.read_table(local_file, columns=[f for f in text_fields])
    yielded = 0
    for col_name in text_fields:
        col = table[col_name]
        for item in col:
            if yielded >= max_sents:
                return
            val = item.as_py()
            if not isinstance(val, str) or len(val) < 12:
                continue
            prev = ""
            for raw in _RE_SENT_SPLIT_EN.split(val):
                s = _clean_en_sent(raw)
                if not s:
                    prev = ""
                    continue
                yield (prev[-40:], s)
                prev = s[-40:]
                yielded += 1
                if yielded >= max_sents:
                    return


def stream_hf_code_lines(
    repo: str,
    filename: str,
    max_lines: int,
    cache_dir: Path | None = None,
) -> Iterator[Tuple[str, str]]:
    """Stream single-line real code snippets from bigcode/the-stack-smol JSON files."""
    url = _resolve_url(repo, filename)
    yielded = 0
    local_file = (cache_dir / f"{repo.replace('/', '__')}__{Path(filename).name}") if cache_dir else None

    def iter_lines():
        if local_file and local_file.exists():
            with local_file.open("r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    yield line
        else:
            with requests.get(url, stream=True, timeout=30) as r:
                r.raise_for_status()
                for raw_line in r.iter_lines(decode_unicode=True):
                    if raw_line:
                        yield raw_line

    for line in iter_lines():
        if yielded >= max_lines:
            break
        try:
            obj = json.loads(line)
        except Exception:
            continue
        content = obj.get("content", "")
        if not isinstance(content, str):
            continue
        for raw in content.splitlines():
            s = raw.strip()
            if len(s) < 12 or len(s) > 100:
                continue
            if _RE_CJK.search(s) or _RE_BAD_CHARS.search(s):
                continue
            if s.startswith(("#", "//", "/*", "*", "<!--")):
                continue
            ascii_ratio = sum(1 for c in s if 0x20 <= ord(c) < 0x7F) / len(s)
            if ascii_ratio < 0.99:
                continue
            if any(k in s for k in ("(", "=", ";", "import ", "def ", "const ", "SELECT ", "git ", "docker ", "http", "./", "--")):
                yield ("", s)
                yielded += 1
                if yielded >= max_lines:
                    return


def stream_hf_parquet_code(
    repo: str,
    filename: str,
    code_field: str,
    max_lines: int,
    cache_dir: Path,
) -> Iterator[Tuple[str, str]]:
    """Download an open parquet code dataset and extract clean single-line code statements."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    local_file = cache_dir / f"{repo.replace('/', '__')}__{Path(filename).name}"
    if not local_file.exists():
        url = _resolve_url(repo, filename)
        with requests.get(url, stream=True, timeout=(15, 30)) as r:
            r.raise_for_status()
            tmp = local_file.with_suffix(".part")
            with tmp.open("wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 18):
                    if chunk:
                        f.write(chunk)
            tmp.replace(local_file)

    table = pq.read_table(local_file, columns=[code_field])
    yielded = 0
    for item in table[code_field]:
        if yielded >= max_lines:
            return
        content = item.as_py()
        if not isinstance(content, str):
            continue
        for raw in content.splitlines():
            s = raw.strip()
            if len(s) < 12 or len(s) > 100:
                continue
            if _RE_CJK.search(s) or _RE_BAD_CHARS.search(s):
                continue
            if s.startswith(("#", "//", "/*", "*", "<!--", "'''", '"""')):
                continue
            ascii_ratio = sum(1 for c in s if 0x20 <= ord(c) < 0x7F) / len(s)
            if ascii_ratio < 0.99:
                continue
            if any(k in s for k in ("(", "=", ";", "import ", "def ", "return ", "class ", "if ", "for ")):
                yield ("", s)
                yielded += 1
                if yielded >= max_lines:
                    return


def stream_hf_json_array_zh(
    repo: str,
    filename: str,
    text_fields: Tuple[str, ...],
    max_pairs: int,
    require_mixed: bool = False,
    cache_dir: Path | None = None,
) -> Iterator[Tuple[str, str]]:
    """Download/cache JSON array (e.g. pleisto/wikipedia-cn) or NDJSON and yield (ctx, sent)."""
    if cache_dir is None:
        cache_dir = Path("raw_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    local_file = cache_dir / f"{repo.replace('/', '__')}__{Path(filename).name}"
    if not local_file.exists():
        url = _resolve_url(repo, filename)
        with requests.get(url, stream=True, timeout=120) as r:
            r.raise_for_status()
            tmp = local_file.with_suffix(".part")
            with tmp.open("wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    if chunk:
                        f.write(chunk)
            tmp.replace(local_file)

    data = json.loads(local_file.read_text(encoding="utf-8", errors="ignore"))
    yielded = 0
    for obj in data:
        if yielded >= max_pairs:
            break
        for field in text_fields:
            val = obj.get(field)
            if not isinstance(val, str) or len(val) < 8:
                continue
            for ctx, sent in _extract_pairs_from_paragraph(val, require_mixed=require_mixed):
                yield (ctx, sent)
                yielded += 1
                if yielded >= max_pairs:
                    return


# Verified live hf-mirror.com source registry
PUBLIC_SOURCES: Dict[str, Dict[str, object]] = {
    "firefly_zh": {
        "kind": "jsonl_zh",
        "repo": "YeungNLP/firefly-train-1.1M",
        "file": "firefly-train-1.1M.jsonl",
        "fields": ("input", "target"),
    },
    "belle_zh": {
        "kind": "jsonl_zh",
        "repo": "BelleGroup/train_0.5M_CN",
        "file": "Belle_open_source_0.5M.json",
        "fields": ("instruction", "output"),
    },
    "mxode_qa_zh": {
        "kind": "jsonl_zh",
        "repo": "Mxode/Chinese-Instruct",
        "file": "Chinese-QA-AFAF/Chinese-QA-AFAF.jsonl",
        "fields": ("prompt", "response"),
    },
    "mxode_reason_zh": {
        "kind": "jsonl_zh",
        "repo": "Mxode/Chinese-Instruct",
        "file": "chinese-reasoning-distil/train-1.jsonl",
        "fields": ("prompt", "response"),
    },
    "wiki_cn": {
        "kind": "json_array_zh",
        "repo": "pleisto/wikipedia-cn-20230720-filtered",
        "file": "wikipedia-cn-20230720-filtered.json",
        "fields": ("completion",),
    },
    "alpaca_en": {
        "kind": "parquet_en",
        "repo": "tatsu-lab/alpaca",
        "file": "data/train-00000-of-00001-a09b74b3ef9c3b56.parquet",
        "fields": ("instruction", "output"),
    },
    "wikitext_en": {
        "kind": "parquet_en",
        "repo": "wikitext",
        "file": "wikitext-2-raw-v1/train-00000-of-00001.parquet",
        "fields": ("text",),
    },
    "py_code_open": {
        "kind": "parquet_code",
        "repo": "iamtarun/python_code_instructions_18k_alpaca",
        "file": "data/train-00000-of-00001-8b6e212f3e1ece96.parquet",
        "field": "output",
    },
}
