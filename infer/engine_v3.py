# -*- coding: utf-8 -*-
"""Pure CPU ONNX Runtime Inference Engine for v3_neural (0 MB VRAM, < 150 MB RAM, < 100 ms P50).
Pipeline:
  0. L0 Guard (< 1ms): pure English / code / CLI / path / URL / noise -> immediate verbatim passthrough.
  1. LRU Cache (< 0.1ms)
  2. Model A Encoder (once per sentence, precomputes cross_k / cross_v)
  3. Model A Incremental Decoder (KV-cache batched Beam Search, default beam_size=5)
  4. Anti-Hallucination & Verbatim Fallback Guard (always appends raw_input as safe fallback candidate)
"""
from __future__ import annotations
import json
import re
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from common.domain_lexicon import DomainLexiconManager
from common.en_complete import EnglishWordPredictor
from common.jianpin_index import JianpinIdiomPoetryIndex
from common.zh_word_ranker import ZhWordFreqRanker
from common.l0_guard import CODE_KEYWORDS, STRONG_EN_WORDS, check_l0_passthrough
from common.norm_eval import is_hallucination
from wordfreq import zipf_frequency
BOS_ID = 1
EOS_ID = 2


def segment_pinyin_flexible(s: str, valid_pinyin: set) -> List[Tuple[str, bool]]:
    s = (s or "").lower().replace("ü", "v")
    n = len(s)
    out: List[Tuple[str, bool]] = []
    i = 0
    while i < n:
        found = None
        for j in range(min(n, i + 6), i, -1):
            if s[i:j] in valid_pinyin:
                found = s[i:j]
                break
        if found:
            out.append((found, True))
            i += len(found)
        else:
            out.append((s[i], False))
            i += 1
    return out


def _detect_v13_gguf(model_dir: Path) -> Optional[Path]:
    """Return path to UER-102M-Bi Single-Brain GGUF if `model_dir` is a v13.0 GGUF directory (or direct .gguf file)."""
    if model_dir.is_file() and model_dir.suffix.lower() == ".gguf":
        return model_dir
    for fn in ("uer102m_bi_q8_0.gguf", "uer102m_bi_q5_k_m.gguf", "uer102m_bi.gguf"):
        p = model_dir / fn
        if p.exists():
            return p
    return None

# Safe zero-false-positive Chinese typing habit normalizer (runs ONLY after L0 guard allows conversion):
# 1. j/q/x/y + v -> u (e.g. qvan -> quan, xve -> xue, jve -> jue, yvn -> yun): never occurs in English words.
# 2. Collapse repeated whitespace (e.g. double-space word delimiters) and stray space before `,?!;:`.
_RE_JQXY_V = re.compile(r"(?<![A-Za-z0-9_@/\.:-])([jqxy])v(e|an|n)?(?![A-Za-z0-9_@/\.:-])")
_RE_JQXY_V_GLUED = re.compile(r"([jqxy])v")
_RE_MULTI_SP = re.compile(r"[ \t]{2,}")
_RE_STRAY_PUNCT_SP = re.compile(r"(?<=[A-Za-z0-9\u4e00-\u9fff])\s+([,?!;:])")


def normalize_neural_input(raw_input: str) -> str:
    """Lossless pre-encoder normalization for common Chinese pinyin typing habits (zero impact on L0 pure EN/CLI)."""
    s = _RE_MULTI_SP.sub(" ", raw_input).strip()
    s = _RE_STRAY_PUNCT_SP.sub(r"\1", s)
    # Only normalize lowercase j/q/x/y+v inside tokens that don't look like URLs/emails/paths/identifiers
    if "v" in s:
        parts = s.split(" ")
        fixed = []
        for tok in parts:
            if tok and not any(ch in tok for ch in ("@", "/", "\\", "_", ":", ".", "`")):
                if tok.islower():
                    tok = _RE_JQXY_V_GLUED.sub(r"\1u", tok)
                else:
                    tok = _RE_JQXY_V.sub(lambda m: f"{m.group(1)}u{m.group(2) or ''}", tok)
            fixed.append(tok)
        s = " ".join(fixed)
    return s or raw_input


def _log_softmax(x: np.ndarray) -> np.ndarray:
    m = np.max(x, axis=-1, keepdims=True)
    y = x - m
    return y - np.log(np.sum(np.exp(y), axis=-1, keepdims=True) + 1e-12)


_ZH_PUNCT_MAP = {",": "，", ".": "。", "?": "？", "!": "！", ";": "；", ":": "："}
_RE_ZH_CLAUSE_SPLIT = re.compile(r"([,\.\?!;:])")
_RE_V12_CLAUSE_SPLIT = re.compile(r"((?<!\d),(?!\d)|\.{3,}|[;?!，；？！。]+|\.(?=\s|$))")
_RE_HAS_ASCII_ALNUM = re.compile(r"[A-Za-z0-9]")
_RE_CLI_OR_CODE_SIG = re.compile(r"(--|[\\/\_\=\$\{\}\(\)\[\]\<\>\|\&\`\@\#\*\+\~\^])")

# Curated display casing for high-frequency glued English/tech/brand terms embedded in Chinese pinyin
# (e.g. `xiufubug` -> `修复 bug`, `kanpdf` -> `看 PDF`, `woyongpythonxiedaima` -> `我用 Python 写代码`)
_GLUED_EN_DISPLAY: Dict[str, str] = {
    "bug": "bug", "bugs": "bugs", "app": "App", "api": "API", "sdk": "SDK", "sql": "SQL",
    "pdf": "PDF", "ppt": "PPT", "doc": "Word", "docx": "docx", "xlsx": "xlsx", "csv": "CSV",
    "word": "Word", "excel": "Excel", "email": "email", "mail": "mail", "wifi": "Wi-Fi",
    "cpu": "CPU", "gpu": "GPU", "ram": "RAM", "vram": "VRAM", "ssd": "SSD", "hdd": "HDD",
    "usb": "USB", "hdmi": "HDMI", "vpn": "VPN", "dns": "DNS", "cdn": "CDN", "ssh": "SSH",
    "http": "HTTP", "https": "HTTPS", "html": "HTML", "css": "CSS", "json": "JSON", "yaml": "YAML",
    "xml": "XML", "git": "Git", "github": "GitHub", "gitlab": "GitLab", "docker": "Docker",
    "linux": "Linux", "windows": "Windows", "macos": "macOS", "ios": "iOS", "android": "Android",
    "python": "Python", "pytorch": "PyTorch", "onnx": "ONNX", "cuda": "CUDA", "rust": "Rust",
    "java": "Java", "golang": "Go", "node": "Node", "react": "React", "vue": "Vue",
    "vscode": "VS Code", "cursor": "Cursor", "figma": "Figma", "notion": "Notion", "slack": "Slack",
    "discord": "Discord", "chrome": "Chrome", "edge": "Edge", "safari": "Safari", "steam": "Steam",
    "wechat": "WeChat", "youtube": "YouTube", "netflix": "Netflix", "spotify": "Spotify",
    "starbucks": "Starbucks", "iphone": "iPhone", "ipad": "iPad", "macbook": "MacBook",
    "chatgpt": "ChatGPT", "openai": "OpenAI", "claude": "Claude", "gemini": "Gemini",
    "deepseek": "DeepSeek", "copilot": "Copilot", "ollama": "Ollama", "comfyui": "ComfyUI",
    "blender": "Blender", "autocad": "AutoCAD", "cad": "CAD", "photoshop": "Photoshop",
    "exe": "EXE", "zip": "ZIP", "png": "PNG", "jpg": "JPG", "mp4": "MP4", "mp3": "MP3",
    "vip": "VIP", "kfc": "KFC", "llm": "LLM", "rag": "RAG", "tsf": "TSF", "ime": "IME",
    "ui": "UI", "ux": "UX", "pr": "PR", "ok": "OK", "pc": "PC", "ps": "PS", "ae": "AE",
    "fps": "FPS", "dpi": "DPI", "rgb": "RGB", "hdr": "HDR", "cli": "CLI", "ide": "IDE",
    "log": "log", "url": "URL", "jwt": "JWT", "tls": "TLS", "ssl": "SSL", "tcp": "TCP",
    "udp": "UDP", "ip": "IP", "mac": "Mac", "web": "Web", "code": "code", "test": "test",
    "demo": "demo", "chat": "chat", "link": "link", "file": "file", "push": "push", "pull": "pull",
}


def _find_glued_en_split(s: str, vp: set) -> Optional[Tuple[str, str, str]]:
    """Detect a single non-pinyin English/tech word embedded inside a glued lowercase Chinese pinyin string
    (e.g. `xiufubug` -> (`xiufu`, `bug`, ``), `woyongpythonxiedaima` -> (`woyong`, `Python`, `xiedaima`)).
    Strictly requires `left` and `right` (when non-empty) to be 100% valid full-syllable Chinese pinyin!"""
    if " " in s or "'" in s or len(s) < 5 or not s.isalpha():
        return None
    n = len(s)
    # Precompute forward/backward full-pinyin reachability on `s`
    fwd = [False] * (n + 1)
    fwd[0] = True
    for i in range(n):
        if not fwd[i]:
            continue
        for j in range(i + 1, min(n, i + 6) + 1):
            if s[i:j] in vp:
                fwd[j] = True
    bwd = [False] * (n + 1)
    bwd[n] = True
    for i in range(n - 1, -1, -1):
        for j in range(min(n, i + 6), i, -1):
            if s[i:j] in vp and bwd[j]:
                bwd[i] = True
                break

    best: Optional[Tuple[int, str, str, str]] = None  # (score_len, left, disp_en, right)
    for i in range(n):
        if not fwd[i]:
            continue
        for j in range(min(n, i + 14), i + 1, -1):
            if not bwd[j]:
                continue
            if i == 0 and j == n:
                continue  # Full string is pure EN, not glued ZH+EN
            sub = s[i:j]
            # Must NOT be a valid full-pinyin sequence itself (prevents splitting `fangan`/`beijing`!)
            if _is_full_pinyin_parts([sub], vp):
                continue
            disp = _GLUED_EN_DISPLAY.get(sub)
            if disp is None:
                if len(sub) >= 3 and (sub in CODE_KEYWORDS or zipf_frequency(sub, "en", wordlist="small") >= 3.8):
                    disp = sub
                else:
                    continue
            # Require at least 2 chars of Chinese pinyin around the English word
            if (i + (n - j)) < 2:
                continue
            cand = (len(sub), s[:i], disp, s[j:])
            if best is None or cand[0] > best[0]:
                best = cand
    if best is None:
        return None
    return (best[1], best[2], best[3])


def _find_glued_en_prefix_split(
    s: str, vp: set, en_pred: Optional[EnglishWordPredictor]
) -> Optional[Tuple[str, str, List[str]]]:
    """Detect a Chinese pinyin prefix followed by an unfinished English/brand word prefix at the tail
    (glued OR spaced: `woxianghestarb` -> (`woxianghe`, `starb`, ['Starbucks']),
    `woxianghe starb` -> (`woxianghe`, `starb`, ['Starbucks']),
    `woyongpyth` -> (`woyong`, `pyth`, ['Python']),
    `woxiangheStarb` -> (`woxianghe`, `Starb`, ['Starbucks'])).
    Strictly requires `left_py` to be 100% valid full-syllable pinyin and `tail_en` to be non-pinyin
    with a genuine English prefix match in `en_pred` (zero false positives on `nihaowsm` / `jintain`!)."""
    if en_pred is None or not s or len(s) < 5:
        return None
    s_strip = s.strip()
    if not s_strip.isascii():
        return None
    if not all(("a" <= ch.lower() <= "z") or ch in (" ", "'") for ch in s_strip):
        return None

    # Case A: Spaced tail (`woxianghe starb`, `wo yong pyth`)
    if " " in s_strip:
        parts = [p for p in s_strip.split(" ") if p]
        if len(parts) >= 2:
            tail = parts[-1]
            left_parts = parts[:-1]
            if 3 <= len(tail) <= 16 and tail.isalpha():
                tail_low = tail.lower()
                left_low_parts = [p.lower() for p in left_parts]
                if (
                    all(p.isalpha() for p in left_low_parts)
                    and _is_full_pinyin_parts(left_low_parts, vp)
                    and (not _is_full_pinyin_parts([tail_low], vp))
                ):
                    preds = en_pred.predict_word(tail, limit=3)
                    if preds:
                        return (" ".join(left_low_parts), tail, preds)
        return None

    # Case B: Glued (`woxianghestarb`, `woxiangheStarb`, `woyongpyth`, `woyongcurs`, `dakaifigm`)
    if not s_strip.isalpha():
        return None
    s_low = s_strip.lower()
    n = len(s_low)
    fwd = [False] * (n + 1)
    fwd[0] = True
    for i in range(n):
        if not fwd[i]:
            continue
        for j in range(i + 1, min(n, i + 6) + 1):
            if s_low[i:j] in vp:
                fwd[j] = True

    # Try longest valid English tail first (len 3..14) where prefix 0..i is 100% valid full pinyin
    # Require curated brands/tech (`rank < 500`) or top-1800 common English words (`rank < 2000` at len >= 4)
    # so Chinese typos like `jintain` (`jin` + `tain` -> `tainted`, rank > 10000) NEVER misfire!
    for i in range(2, n - 2):
        if not fwd[i]:
            continue
        tail_orig = s_strip[i:]
        tail_low = s_low[i:]
        if len(tail_low) < 3 or len(tail_low) > 14:
            continue
        if _is_full_pinyin_parts([tail_low], vp):
            continue
        preds = en_pred.predict_word(tail_orig, limit=3)
        if not preds:
            continue
        top_k = preds[0].lower()
        rank = en_pred._vocab.get(top_k, ("", 99999))[1]
        if tail_orig.islower():
            if len(tail_low) == 3 and rank >= 500:
                continue
            if len(tail_low) >= 4 and rank >= 2000:
                continue
        return (s_low[:i], tail_orig, preds)
    return None


def _is_full_pinyin_parts(parts: List[str], vp: set) -> bool:
    for part in parts:
        n = len(part)
        can = [False] * (n + 1)
        can[n] = True
        for i in range(n - 1, -1, -1):
            for j in range(min(n, i + 6), i, -1):
                if part[i:j] in vp and can[j]:
                    can[i] = True
                    break
        if not can[0]:
            return False
    return True


def _looks_english_token(tok: str) -> bool:
    if tok in STRONG_EN_WORDS or tok in CODE_KEYWORDS:
        return True
    if len(tok) >= 2:
        zf = zipf_frequency(tok, "en", wordlist="small")
        if (len(tok) >= 3 and zf >= 2.5) or (len(tok) == 2 and zf >= 4.0):
            return True
    return False


def _classify_charlm_route(text: str, charlm, en_pred: Optional[EnglishWordPredictor] = None) -> str:
    """Classify pure lowercase pinyin for Dual-Track v11/v12 CharLM routing:
      - 'FULL': 100% valid full-syllable Mandarin pinyin (len >= 4, zero typos/English)
      - 'FULL_PUNCT': multi-clause 100% valid full-syllable Mandarin pinyin separated by `, . ? ! ; :`
      - 'GLUED_MIX': valid pinyin + complete embedded English word (`xiufubug`, `woyongpythonxiedaima`)
      - 'GLUED_EN_PREFIX': valid pinyin + trailing unfinished English prefix (`woxianghestarb`, `woyongpyth`)
      - 'PARTIAL_JP': mixed full-syllable + initial-letter partial jianpin (e.g. `nihaowsm`, `wojtqchifan`)
      - 'FUZZY': clean pure-ZH sentence with a single localized 1-edit typo island (`jintain`, `zhogguo`)
      - '': route to fallback Seq2Seq (1-syl short words, mixed ZH+EN, CLI, code, heavy typos)
    """
    s = (text or "").strip()
    if len(s) < 4 or len(s) > 140:
        return ""
    if not s.isascii():
        return ""
    vp = charlm.valid_pinyin

    # Mixed-case glued Chinese + English prefix (`woxiangheStarb`, `woyongPyth`) -> fast GLUED_EN_PREFIX!
    if not s.islower():
        if _find_glued_en_prefix_split(s, vp, en_pred) is not None:
            return "GLUED_EN_PREFIX"
        return ""

    # Punctuated pure-Chinese clauses (e.g. `woquxianlvyou,shunbiankankanbingmayong`)
    if any(ch in _ZH_PUNCT_MAP for ch in s):
        if not all(("a" <= ch <= "z") or ch in (" ", "'", ",", ".", "?", "!", ";", ":") for ch in s):
            return ""
        chunks = [c.strip() for c in _RE_ZH_CLAUSE_SPLIT.split(s)]
        alpha_clauses = [c for c in chunks if c and c not in _ZH_PUNCT_MAP]
        if not alpha_clauses:
            return ""
        total_alpha = 0
        for cl in alpha_clauses:
            pts = [p for p in re.split(r"[\s']+", cl) if p]
            if not pts or not _is_full_pinyin_parts(pts, vp):
                return ""
            # Guard against English sentences with commas (e.g. `he can, she can`)
            if all(_looks_english_token(p) for p in pts):
                return ""
            total_alpha += sum(len(p) for p in pts)
        return "FULL_PUNCT" if total_alpha >= 4 else ""

    if not all(("a" <= ch <= "z") or ch in (" ", "'") for ch in s):
        return ""
    parts = [p for p in re.split(r"[\s']+", s) if p]
    if not parts:
        return ""
    all_full = _is_full_pinyin_parts(parts, vp)
    if all_full:
        # 1-syllable inputs (`zu`, `zhi`, `ni`, `zhuang`, `chuang`, `shuang`) are better served by Rime 105-char recall + v9
        if len(parts) == 1 and parts[0] in vp:
            return ""
        # Guard against multi-word pure English collision phrases (`he can fan`)
        if len(parts) >= 2 and all(_looks_english_token(p) for p in parts):
            return ""
        return "FULL"

    # Never hijack real English words (`hello`, `world`, `docker`, `discord`, `market`) into PARTIAL_JP or FUZZY!
    if any(_looks_english_token(p) for p in parts):
        return ""

    # If user's personal/domain lexicon covers a mixed-word span inside `s` (e.g. `woyongcursorbianjiqi`),
    # let CharLM's Lattice Shortcut DAG try exact+shortcut reachability!
    if getattr(charlm, "lexicon", None) is not None and getattr(charlm.lexicon, "has_entries", False):
        tot_l, test_edges = charlm._build_dag_edges(s, allow_fuzzy=False, use_lexicon=True)
        has_non_full = any((not is_f) and (fids is None) for row in test_edges for _, _, is_f, _, fids in row)
        if tot_l > 0 and test_edges and (not has_non_full) and any(e[4] is not None for row in test_edges for e in row):
            return "LEX_SHORTCUT"

    # Glued Chinese+English detection (`xiufubug`, `gaibug`, `kanpdf`, `daexcel`, `woyongpythonxiedaima`)
    # MUST run BEFORE PARTIAL_JP so `xiufubug` (`xiu+fu+bu+g`) is NEVER hijacked as pure-Chinese `修复不过`!
    if _find_glued_en_split(s, vp) is not None:
        return "GLUED_MIX"

    # Glued or spaced Chinese + trailing unfinished English prefix (`woxianghestarb`, `woxianghe starb`, `woyongpyth`)
    # MUST run BEFORE PARTIAL_JP so `starb` is NEVER chopped into `水他人不`!
    if _find_glued_en_prefix_split(s, vp, en_pred) is not None:
        return "GLUED_EN_PREFIX"

    # Surgical 1-edit localized fuzzy-island check (`jintain`, `zhogguo`, `womingtianqushaghai`)
    if hasattr(charlm, "can_fuzzy_repair") and len(s) >= 6:
        if charlm.can_fuzzy_repair(s):
            return "FUZZY"

    # Mixed partial jianpin check (`nihaowsm`, `wojtqchifan`): require >= 6 chars and >= 2 full multi-char syllables
    # (prevents English/typo strings like `hello`=`he+l+l+o` from ever triggering PARTIAL_JP!)
    if len(s) >= 6 and segment_pinyin_flexible is not None:
        segs = segment_pinyin_flexible(s, valid_pinyin=vp)
        if segs and len(segs) >= 3:
            n_full = sum(1 for tok, is_f in segs if is_f and len(tok) >= 2)
            n_init = sum(1 for _, is_f in segs if not is_f)
            if n_full >= 2 and n_init >= 1 and (n_full + n_init) == len(segs):
                return "PARTIAL_JP"
    return ""


class EngineV3:
    def __init__(
        self,
        onnx_dir: str | Path,
        num_threads: int = 4,
        beam_size: int = 5,
        cache_size: int = 2048,
        rime_engine=None,
        rime_pure_zh_bonus: float = 3.5,
        rime_ctx_zh_bonus: float = 2.0,
        jianpin_index=None,
        enable_jianpin: bool = True,
        charlm_decoder=None,
        enable_charlm: bool = True,
        domain_lexicon=None,
        uer_reranker=None,
        enable_uer_rerank: bool = True,
        en_pred: Optional[EnglishWordPredictor] = None,
    ):
        self._infer_lock = threading.RLock()
        self.en_pred = en_pred if en_pred is not None else EnglishWordPredictor(top_n=20000)
        self.onnx_dir = Path(onnx_dir)
        v13_gguf = _detect_v13_gguf(self.onnx_dir)
        self.is_v13_gguf = v13_gguf is not None
        if self.is_v13_gguf and self.onnx_dir.is_file():
            self.onnx_dir = self.onnx_dir.parent
        self.uer_bi_decoder = None
        self.v12_decoder = None
        self.charlm_decoder = None
        self.uer_reranker = None
        self.enc_sess = None
        self.dec_sess = None
        self.rerank_sess = None
        self.rerank_tok = None
        self.alpha_a = 1.0
        self.beta_b = 0.0

        self.is_v12 = False
        self.is_v9 = False
        if self.is_v13_gguf:
            self.cfg = {"arch": "uer102m_bi_gguf", "max_src_len": 256, "max_ctx_toks": 120}
            self.enc_tok = None
            self.dec_tok = None
        else:
            try:
                from infer.v12_unified_decoder import V12UnifiedDecoder
            except Exception:
                V12UnifiedDecoder = None  # type: ignore
            self.is_v12 = (
                V12UnifiedDecoder is not None
                and (self.onnx_dir / "v12_unified_config.json").exists()
                and (
                    (self.onnx_dir / "v12_unified_int8.onnx").exists()
                    or (self.onnx_dir / "v12_unified_fp32.onnx").exists()
                )
            )
            self.is_v9 = (not self.is_v12) and (self.onnx_dir / "v9_model_config.json").exists()
            if self.is_v12:
                self.cfg = json.loads((self.onnx_dir / "v12_unified_config.json").read_text(encoding="utf-8"))
                self.enc_tok = None
                self.dec_tok = None
            elif self.is_v9:
                from common.tokenizers import DecoderTokenizer
                from common.v9_tokenizer import V9SpanAwareEncoderTokenizer
                self.cfg = json.loads((self.onnx_dir / "v9_model_config.json").read_text(encoding="utf-8"))
                self.enc_tok = V9SpanAwareEncoderTokenizer.load(self.onnx_dir / "v9_enc_vocab.json")
                self.dec_tok = DecoderTokenizer.load(self.onnx_dir)
            else:
                from common.tokenizers import DecoderTokenizer, EncoderTokenizer
                self.cfg = json.loads((self.onnx_dir / "model_config.json").read_text(encoding="utf-8"))
                self.enc_tok = EncoderTokenizer.load(self.onnx_dir / "encoder_vocab.json")
                self.dec_tok = DecoderTokenizer.load(self.onnx_dir)
        self.beam_size = beam_size
        self.cache_size = cache_size
        self.rime_engine = rime_engine
        self.rime_pure_zh_bonus = float(rime_pure_zh_bonus)
        self.rime_ctx_zh_bonus = float(rime_ctx_zh_bonus)
        self.jianpin_index = jianpin_index
        if self.jianpin_index is None and enable_jianpin:
            for cand_jp in (
                self.onnx_dir / "jianpin_idiom_poetry.sqlite",
                self.onnx_dir.parent / "assets" / "jianpin_idiom_poetry.sqlite",
                Path(__file__).resolve().parents[1] / "assets" / "jianpin_idiom_poetry.sqlite",
                self.onnx_dir / "jianpin_idiom_poetry.json.gz",
                self.onnx_dir.parent / "assets" / "jianpin_idiom_poetry.json.gz",
                Path(__file__).resolve().parents[1] / "assets" / "jianpin_idiom_poetry.json.gz",
            ):
                if cand_jp.exists():
                    try:
                        self.jianpin_index = JianpinIdiomPoetryIndex(cand_jp)
                    except Exception:
                        self.jianpin_index = None
                    break
        self.word_ranker: Optional[ZhWordFreqRanker] = None
        for cand_wf in (
            self.onnx_dir / "word_freq_zh.sqlite",
            self.onnx_dir.parent / "assets" / "word_freq_zh.sqlite",
            Path(__file__).resolve().parents[1] / "assets" / "word_freq_zh.sqlite",
        ):
            if cand_wf.exists():
                try:
                    wr = ZhWordFreqRanker(cand_wf)
                    if wr.available:
                        self.word_ranker = wr
                        break
                except Exception:
                    self.word_ranker = None
        self.domain_lexicon = domain_lexicon
        if self.domain_lexicon is None:
            for cand_dicts in (
                self.onnx_dir.parent / "dicts",
                Path(__file__).resolve().parents[1] / "dicts",
            ):
                if cand_dicts.exists() and cand_dicts.is_dir():
                    try:
                        self.domain_lexicon = DomainLexiconManager(cand_dicts)
                    except Exception:
                        self.domain_lexicon = None
                    break
        self.max_src_len = int(self.cfg.get("max_src_len", 256))
        self.max_ctx_toks = int(self.cfg.get("max_ctx_toks", 40))
        self._cache: OrderedDict[Tuple[str, str, int], Dict[str, object]] = OrderedDict()

        if self.is_v13_gguf:
            # Phase 2 Single-Brain v13.0 Mode: ONE 105.2M UER-102M-Bi GGUF on native C++ llama.cpp (ZERO onnxruntime!)
            from infer.uer_bi_gguf_decoder import DEFAULT_BIN_DIR, UERBiGGUFDecoder

            assert v13_gguf is not None
            vocab_path = None
            for cand_v in (
                self.onnx_dir / "vocab.txt",
                self.onnx_dir.parent / "ckpt_v14_uer_bi_full" / "vocab.txt",
                self.onnx_dir.parent / "ckpt_v14_uer_bi_pilot" / "vocab.txt",
                Path(__file__).resolve().parents[1] / "ckpt_v14_uer_bi_full" / "vocab.txt",
                Path(__file__).resolve().parents[1] / "ckpt_v14_uer_bi_pilot" / "vocab.txt",
            ):
                if cand_v.exists():
                    vocab_path = cand_v
                    break
            if vocab_path is None:
                raise FileNotFoundError(f"vocab.txt not found for UER-102M-Bi GGUF in {self.onnx_dir}")

            py_table = None
            for cand_pt in (
                self.onnx_dir / "py_table.json",
                self.onnx_dir / "v12_unified_vocab_12288.json",
                self.onnx_dir.parent / "onnx_v12_unified" / "v12_unified_vocab_12288.json",
                Path(__file__).resolve().parents[1] / "onnx_v12_unified" / "v12_unified_vocab_12288.json",
            ):
                if cand_pt.exists():
                    py_table = cand_pt
                    break

            bin_dir = DEFAULT_BIN_DIR
            for cand_b in (
                self.onnx_dir / "llama_bin",
                self.onnx_dir.parent / "llama_bin",
                self.onnx_dir.parent / "raw_cache" / "llama_cpp_win_avx2",
                Path(__file__).resolve().parents[1] / "raw_cache" / "llama_cpp_win_avx2",
                DEFAULT_BIN_DIR,
            ):
                if (cand_b / "llama.dll").exists():
                    bin_dir = cand_b
                    break

            self.uer_bi_decoder = UERBiGGUFDecoder(
                gguf_path=v13_gguf,
                vocab_path=vocab_path,
                py_table_json=py_table,
                bin_dir=bin_dir,
                n_threads=num_threads,
                lexicon=self.domain_lexicon,
            )
            self.v12_decoder = self.uer_bi_decoder
            self.charlm_decoder = self.uer_bi_decoder
            self.warmup()
            return

        # Non-GGUF ONNX modes: lazy-import onnxruntime & legacy ONNX decoders only here!
        import onnxruntime as ort
        try:
            from infer.charlm_pinyin_decoder import V11CharLMPinyinDecoder
        except Exception:
            V11CharLMPinyinDecoder = None  # type: ignore
        try:
            from infer.v12_unified_decoder import V12UnifiedDecoder
        except Exception:
            V12UnifiedDecoder = None  # type: ignore
        try:
            from infer.uer_gpt2_reranker import UerGpt2Reranker
        except Exception:
            UerGpt2Reranker = None  # type: ignore

        if self.is_v12:
            # Single-Brain v12.0 Unified Mode: ONE single 87 MB ONNX session (ZERO v9.0, ZERO v11!)
            self.v12_decoder = V12UnifiedDecoder(
                self.onnx_dir, num_threads=num_threads, lexicon=self.domain_lexicon
            )
            self.charlm_decoder = self.v12_decoder
            self.uer_reranker = None
            self.enc_sess = None
            self.dec_sess = None
            self.rerank_sess = None
            self.rerank_tok = None
            self.alpha_a = 1.0
            self.beta_b = 0.0
            self.warmup()
            return

        # Flagship v12.2 Bilingual Tri-Engine: auto-load unified bilingual v12.0 (87 MB, 12,288 ZH+EN vocab) FIRST!
        # Fall back to legacy pure-ZH v11 CharLM ONLY when `onnx_v12_unified` is not present.
        self.charlm_decoder = charlm_decoder
        if self.charlm_decoder is None and enable_charlm and V12UnifiedDecoder is not None:
            for cand_v12 in (
                self.onnx_dir.parent / "onnx_v12_unified",
                self.onnx_dir / "onnx_v12_unified",
                Path(__file__).resolve().parents[1] / "onnx_v12_unified",
            ):
                if (
                    (cand_v12 / "v12_unified_config.json").exists()
                    and (cand_v12 / "v12_unified_vocab_12288.json").exists()
                    and ((cand_v12 / "v12_unified_int8.onnx").exists() or (cand_v12 / "v12_unified_fp32.onnx").exists())
                ):
                    try:
                        self.v12_decoder = V12UnifiedDecoder(
                            cand_v12, num_threads=num_threads, lexicon=self.domain_lexicon
                        )
                        self.charlm_decoder = self.v12_decoder
                    except Exception:
                        self.v12_decoder = None
                        self.charlm_decoder = None
                    break

        if self.charlm_decoder is None and enable_charlm and V11CharLMPinyinDecoder is not None:
            for cand_clm in (
                self.onnx_dir.parent / "onnx_v11_charlm",
                self.onnx_dir / "onnx_v11_charlm",
                Path(__file__).resolve().parents[1] / "onnx_v11_charlm",
            ):
                if (cand_clm / "v11_charlm_int8.onnx").exists() and (cand_clm / "v11_char_vocab_8192.json").exists():
                    try:
                        self.charlm_decoder = V11CharLMPinyinDecoder(
                            cand_clm, num_threads=num_threads, lexicon=self.domain_lexicon
                        )
                    except Exception:
                        self.charlm_decoder = None
                    break

        self.uer_reranker = uer_reranker
        if self.uer_reranker is None and enable_uer_rerank and UerGpt2Reranker is not None:
            for cand_uer in (
                self.onnx_dir.parent / "onnx_uer_gpt2",
                self.onnx_dir / "onnx_uer_gpt2",
                Path(__file__).resolve().parents[1] / "onnx_uer_gpt2",
                Path(__file__).resolve().parents[1] / "raw_cache" / "uer_gpt2_clue",
            ):
                if (cand_uer / "uer_gpt2_int8.onnx").exists() and (cand_uer / "vocab.txt").exists():
                    try:
                        self.uer_reranker = UerGpt2Reranker(cand_uer, num_threads=num_threads)
                    except Exception:
                        self.uer_reranker = None
                    break

        so = ort.SessionOptions()
        so.intra_op_num_threads = num_threads
        so.inter_op_num_threads = 1
        # Use ORT_ENABLE_BASIC + disable CPU arena so FP16-packed weights are NOT unfolded back to FP32 in RAM (-80 MB RSS, 0 ms slowdown!)
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        so.enable_cpu_mem_arena = False
        so.enable_mem_pattern = False

        if self.is_v9:
            enc_path = self.onnx_dir / "v9_encoder_int8.onnx"
            if not enc_path.exists():
                enc_path = self.onnx_dir / "v9_encoder.onnx"
            dec_path = self.onnx_dir / "v9_decoder_step_int8.onnx"
            if not dec_path.exists():
                dec_path = self.onnx_dir / "v9_decoder_step.onnx"
            self.dec_layers = int(self.cfg["dec_layers"])
            self.n_heads = int(self.cfg["dec_n_heads"])
            self.head_dim = int(self.cfg["dec_d_model"]) // self.n_heads
        else:
            enc_path = self.onnx_dir / "model_a_encoder_int8.onnx"
            if not enc_path.exists():
                enc_path = self.onnx_dir / "model_a_encoder.onnx"
            dec_path = self.onnx_dir / "model_a_decoder_step_int8.onnx"
            if not dec_path.exists():
                dec_path = self.onnx_dir / "model_a_decoder_step.onnx"
            self.dec_layers = int(self.cfg["dec_layers"])
            self.n_heads = int(self.cfg["n_heads"])
            self.head_dim = int(self.cfg["d_model"]) // self.n_heads
        # Prefer zero-copy file path load; fall back to bytes only if Unicode path fails on older ORT
        try:
            self.enc_sess = ort.InferenceSession(str(enc_path), sess_options=so, providers=["CPUExecutionProvider"])
            self.dec_sess = ort.InferenceSession(str(dec_path), sess_options=so, providers=["CPUExecutionProvider"])
        except Exception:
            self.enc_sess = ort.InferenceSession(enc_path.read_bytes(), sess_options=so, providers=["CPUExecutionProvider"])
            self.dec_sess = ort.InferenceSession(dec_path.read_bytes(), sess_options=so, providers=["CPUExecutionProvider"])

        # Optional Stage-2 Model B Cased Pretrained Cross-Encoder Reranker
        self.rerank_sess = None
        self.rerank_tok = None
        self.alpha_a = 1.0
        self.beta_b = 0.3
        rb_onnx = self.onnx_dir / "model_b_reranker.onnx"
        rb_vocab = self.onnx_dir / "reranker_vocab.txt"
        if rb_onnx.exists() and rb_vocab.exists():
            from common.cased_wp import CasedWordPieceTokenizer
            self.rerank_sess = ort.InferenceSession(str(rb_onnx), sess_options=so, providers=["CPUExecutionProvider"])
            self.rerank_tok = CasedWordPieceTokenizer(rb_vocab)
            fcfg = self.onnx_dir / "fusion_config.json"
            if fcfg.exists():
                fc = json.loads(fcfg.read_text(encoding="utf-8"))
                self.alpha_a = float(fc.get("alpha_model_a", 1.0))
                self.beta_b = float(fc.get("beta_model_b", 0.3))
        self.warmup()

    def close(self) -> None:
        if getattr(self, "uer_bi_decoder", None) is not None:
            try:
                self.uer_bi_decoder.close()
            except Exception:
                pass
            self.uer_bi_decoder = None

    def warmup(self) -> None:
        # Warm ALL loaded engines so there is ZERO cold-start spike on the user's first pure-ZH OR mixed sentence!
        self.predict("nihao", context="", beam_size=1, use_cache=False, rerank=False)
        if self.v12_decoder is not None:
            self.predict("woyongpyth", context="", beam_size=1, use_cache=False, rerank=False)
        if (not self.is_v12) and (not self.is_v13_gguf) and self.enc_sess is not None:
            self.predict("zuo  ti  an", context="", beam_size=1, use_cache=False, rerank=False)
        if self.uer_reranker is not None:
            try:
                self.uer_reranker.score_candidates("", ["你好世界", "你好事件"])
            except Exception:
                pass

    def rerank_pure_zh(
        self,
        context: str,
        scored_cands: List[Tuple[str, float]],
        cancel_fn=None,
    ) -> Optional[List[Tuple[str, float]]]:
        """Thread-safe Stage-2 UER-102M WordPiece fusion reranker (pure-ZH + eligible mixed ZH+EN)."""
        if self.uer_reranker is None or len(scored_cands) < 2:
            return scored_cands
        is_mix = any(_RE_HAS_ASCII_ALNUM.search(t) for t, _ in scored_cands[:2])
        w_ov = None
        if is_mix:
            if not (hasattr(self.uer_reranker, "can_score_mixed") and self.uer_reranker.can_score_mixed([t for t, _ in scored_cands[:2]])):
                return scored_cands
            w_ov = float(self.v12_decoder.wfst.uer_w_mixed) if (self.v12_decoder is not None and hasattr(self.v12_decoder, "wfst")) else 0.45
        with self._infer_lock:
            fused = self.uer_reranker.fuse_v11_candidates(
                context, scored_cands, top_k=5, margin_skip=8.0 if is_mix else 6.0, cancel_fn=cancel_fn, weight_override=w_ov
            )
            if fused and len(fused) >= 3:
                t0_asc = bool(_RE_HAS_ASCII_ALNUM.search(fused[0][0]))
                if bool(_RE_HAS_ASCII_ALNUM.search(fused[1][0])) == t0_asc:
                    for idx_o in range(2, len(fused)):
                        if bool(_RE_HAS_ASCII_ALNUM.search(fused[idx_o][0])) != t0_asc:
                            out_l = list(fused)
                            opp = out_l.pop(idx_o)
                            out_l.insert(1, opp)
                            return out_l
            return fused

    def _score_candidate_with_mem(
        self,
        cross_k_1: np.ndarray,
        cross_v_1: np.ndarray,
        mask_arr: np.ndarray,
        cand_text: str,
    ) -> float:
        """Fast 2-layer decoder log-prob scoring reusing already-computed encoder memory (zero extra encoder cost!)."""
        tgt_ids = self.dec_tok.encode(cand_text, add_bos=True, add_eos=True)
        L, H, Dh = self.dec_layers, self.n_heads, self.head_dim
        pk = np.zeros((L, 1, H, 0, Dh), dtype=np.float32)
        pv = np.zeros((L, 1, H, 0, Dh), dtype=np.float32)
        tot_lp = 0.0
        max_t = min(len(tgt_ids) - 1, int(self.cfg["max_tgt_len"]) - 2)
        for step in range(max_t):
            tid = np.array([[tgt_ids[step]]], dtype=np.int64)
            pos = np.array([step], dtype=np.int64)
            logits, pk, pv = self.dec_sess.run(
                None,
                {
                    "tgt_id": tid,
                    "step_pos": pos,
                    "src_mask": mask_arr,
                    "cross_k": cross_k_1,
                    "cross_v": cross_v_1,
                    "past_k": pk,
                    "past_v": pv,
                },
            )
            lps = _log_softmax(logits)[0]
            tot_lp += float(lps[tgt_ids[step + 1]])
        return tot_lp / (((5.0 + (max_t + 1)) / 6.0) ** 0.6)

    def _beam_decode(self, src_ids: List[int], beam_size: int, max_steps: int) -> List[Tuple[str, float]]:
        out, _, _, _, _ = self._beam_decode_with_mem(src_ids, beam_size, max_steps)
        return out

    def _beam_decode_with_mem(self, src_ids: List[int], beam_size: int, max_steps: int, cancel_fn=None):
        S = len(src_ids)
        src_arr = np.array([src_ids], dtype=np.int64)
        mask_arr = np.ones((1, S), dtype=np.float32)

        cross_k_1, cross_v_1 = self.enc_sess.run(None, {"src_ids": src_arr, "src_mask": mask_arr})

        L, H, Dh = self.dec_layers, self.n_heads, self.head_dim
        # Step 0 (batch=1)
        pk = np.zeros((L, 1, H, 0, Dh), dtype=np.float32)
        pv = np.zeros((L, 1, H, 0, Dh), dtype=np.float32)
        tgt0 = np.array([[BOS_ID]], dtype=np.int64)
        pos0 = np.array([0], dtype=np.int64)
        logits0, pk1, pv1 = self.dec_sess.run(
            None,
            {
                "tgt_id": tgt0,
                "step_pos": pos0,
                "src_mask": mask_arr,
                "cross_k": cross_k_1,
                "cross_v": cross_v_1,
                "past_k": pk,
                "past_v": pv,
            },
        )
        lp0 = _log_softmax(logits0[0])
        K = min(beam_size, lp0.shape[0])
        top_ids = np.argpartition(-lp0, K)[:K]
        top_ids = top_ids[np.argsort(-lp0[top_ids])]

        beams_seq: List[List[int]] = [[int(t)] for t in top_ids]
        beams_score = lp0[top_ids].astype(np.float64)
        finished: List[Tuple[List[int], float]] = []

        # Tile KV caches to active beam count
        active_indices = []
        for idx in range(K):
            if beams_seq[idx][-1] == EOS_ID:
                finished.append((beams_seq[idx], float(beams_score[idx])))
            else:
                active_indices.append(idx)

        if not active_indices:
            return [(self.dec_tok.decode(s), sc) for s, sc in finished], cross_k_1, cross_v_1, mask_arr, False

        beams_seq = [beams_seq[i] for i in active_indices]
        beams_score = beams_score[active_indices]
        B = len(beams_seq)
        pk_cur = np.repeat(pk1, B, axis=1)
        pv_cur = np.repeat(pv1, B, axis=1)
        cross_k_b = np.repeat(cross_k_1, B, axis=1)
        cross_v_b = np.repeat(cross_v_1, B, axis=1)
        mask_b = np.repeat(mask_arr, B, axis=0)

        cancelled = False
        for step in range(1, max_steps):
            if B == 0:
                break
            if cancel_fn is not None and cancel_fn():
                cancelled = True
                break
            tgt_step = np.array([[seq[-1]] for seq in beams_seq], dtype=np.int64)
            pos_step = np.array([step], dtype=np.int64)
            logits, pk_next, pv_next = self.dec_sess.run(
                None,
                {
                    "tgt_id": tgt_step,
                    "step_pos": pos_step,
                    "src_mask": mask_b,
                    "cross_k": cross_k_b,
                    "cross_v": cross_v_b,
                    "past_k": pk_cur,
                    "past_v": pv_cur,
                },
            )
            log_probs = _log_softmax(logits)  # [B, V]
            V = log_probs.shape[1]

            # Per-beam top-K expansion
            cand_scores = []
            cand_meta = []  # (beam_idx, token_id)
            per_k = min(beam_size, V)
            for bi in range(B):
                row = log_probs[bi]
                tids = np.argpartition(-row, per_k)[:per_k]
                for tid in tids:
                    cand_scores.append(float(beams_score[bi]) + float(row[tid]))
                    cand_meta.append((bi, int(tid)))

            order = np.argsort(cand_scores)[::-1]
            next_seqs: List[List[int]] = []
            next_scores: List[float] = []
            parent_idxs: List[int] = []

            for oi in order:
                bi, tid = cand_meta[oi]
                sc = cand_scores[oi]
                new_seq = beams_seq[bi] + [tid]
                if tid == EOS_ID:
                    # Length-normalized score (alpha=0.6)
                    norm_sc = sc / (((5.0 + len(new_seq)) / 6.0) ** 0.6)
                    finished.append((new_seq, norm_sc))
                else:
                    next_seqs.append(new_seq)
                    next_scores.append(sc)
                    parent_idxs.append(bi)
                    if len(next_seqs) >= beam_size:
                        break

            if len(finished) >= beam_size and (not next_scores or max(s for _, s in finished) >= max(next_scores) / (((5.0 + step + 2) / 6.0) ** 0.6)):
                break

            beams_seq = next_seqs
            beams_score = np.array(next_scores, dtype=np.float64)
            new_B = len(beams_seq)
            if new_B == 0:
                break
            p_arr = np.array(parent_idxs, dtype=np.int64)
            pk_cur = pk_next[:, p_arr, :, :, :]
            pv_cur = pv_next[:, p_arr, :, :, :]
            if new_B != B:
                B = new_B
                cross_k_b = np.repeat(cross_k_1, B, axis=1)
                cross_v_b = np.repeat(cross_v_1, B, axis=1)
                mask_b = np.repeat(mask_arr, B, axis=0)

        # Include any unfinished beams if finished is empty
        if not finished:
            for seq, sc in zip(beams_seq, beams_score):
                norm_sc = float(sc) / (((5.0 + len(seq)) / 6.0) ** 0.6)
                finished.append((seq, norm_sc))

        finished.sort(key=lambda x: x[1], reverse=True)
        out: List[Tuple[str, float]] = []
        seen = set()
        for seq, sc in finished:
            txt = self.dec_tok.decode(seq).strip()
            if txt and txt not in seen:
                seen.add(txt)
                out.append((txt, sc))
        return out, cross_k_1, cross_v_1, mask_arr, cancelled

    def predict(
        self,
        raw_input: str,
        context: str = "",
        beam_size: int | None = None,
        use_cache: bool = True,
        cancel_fn=None,
        rerank: bool = True,
    ) -> Dict[str, object]:
        t0 = time.perf_counter()
        bs = beam_size or self.beam_size
        lex_ver = getattr(self.domain_lexicon, "version", 0) if self.domain_lexicon is not None else 0
        fuzzy_sig = len(getattr(self.charlm_decoder, "southern_fuzzy", {}) or {}) if self.charlm_decoder is not None else 0
        wfst_sig = self.v12_decoder.wfst.sig() if (self.v12_decoder is not None and hasattr(self.v12_decoder, "wfst")) else ()
        cache_key = (context[-160:] if context else "", raw_input, bs, lex_ver, fuzzy_sig, bool(rerank), wfst_sig)
        with self._infer_lock:
            if use_cache and cache_key in self._cache:
                self._cache.move_to_end(cache_key)
                res = dict(self._cache[cache_key])
                res["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
                res["cache_hit"] = True
                return res
            return self._predict_unlocked(
                raw_input=raw_input,
                context=context,
                bs=bs,
                cache_key=cache_key,
                use_cache=use_cache,
                cancel_fn=cancel_fn,
                rerank=rerank,
                t0=t0,
            )

    def _predict_unlocked(
        self,
        raw_input: str,
        context: str,
        bs: int,
        cache_key: Tuple,
        use_cache: bool,
        cancel_fn,
        rerank: bool,
        t0: float,
    ) -> Dict[str, object]:

        # 1. L0 Fast Guard (< 1ms)
        locked, reason = check_l0_passthrough(raw_input, context=context)
        if locked:
            cands_l0 = [raw_input]
            raw_st = raw_input.strip()
            if (
                self.en_pred is not None
                and " " not in raw_st
                and raw_st.isascii()
                and raw_st.isalpha()
                and 3 <= len(raw_st) <= 16
            ):
                en_hits_l0 = self.en_pred.predict_word(raw_st, limit=4)
                for w in en_hits_l0:
                    if w != raw_input and w not in cands_l0:
                        cands_l0.append(w)
            res = {
                "pred": raw_input,
                "candidates": cands_l0,
                "route": "L0_EN_LOCK",
                "reason": reason,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "cache_hit": False,
            }
            if use_cache:
                self._put_cache(cache_key, res)
            return res

        # 1.5 Fast 4-7 Char Idiom & Classical Poetry Initial-Letter Jianpin (< 0.05 ms, zero English/full-pinyin hijack!)
        jp_secondary: List[str] = []
        if self.jianpin_index is not None:
            jp_cands, jp_mode = self.jianpin_index.lookup(raw_input, context=context, limit=max(6, bs))
            if jp_mode == "PRIMARY" and jp_cands:
                cands_out = list(jp_cands)
                if raw_input not in cands_out:
                    cands_out.append(raw_input)
                res = {
                    "pred": cands_out[0],
                    "candidates": cands_out[: max(6, bs)],
                    "route": "L1_JIANPIN_IDIOM_POETRY",
                    "reason": "jianpin_4_7_primary",
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "cache_hit": False,
                }
                if use_cache:
                    self._put_cache(cache_key, res)
                return res
            elif jp_mode == "SECONDARY" and jp_cands:
                jp_secondary = jp_cands

        # 1.55 Standalone Non-Pinyin English Prefix Autocomplete (< 0.2 ms, BOTH Desktop Tray & TSF Shell!)
        # Restores crisp prefix prediction (`pyth` -> `Python`, `starb` -> `Starbucks`, `hel` -> `help`/`hello`,
        # `engl` -> `english`, `wor` -> `Word`/`work`/`world`) while leaving Chinese typos (`jintain`) & jianpin (`wsm`) untouched!
        raw_s = raw_input.strip()
        if (
            self.en_pred is not None
            and " " not in raw_s
            and raw_s.isascii()
            and raw_s.isalpha()
            and 3 <= len(raw_s) <= 16
            and (self.charlm_decoder is None or not _is_full_pinyin_parts([raw_s.lower()], self.charlm_decoder.valid_pinyin))
        ):
            # Do not steal a 1-edit Chinese typo like `jintain` (`今天`)!
            is_zh_typo = (
                raw_s.islower()
                and len(raw_s) >= 6
                and self.charlm_decoder is not None
                and hasattr(self.charlm_decoder, "can_fuzzy_repair")
                and self.charlm_decoder.can_fuzzy_repair(raw_s)
            )
            if not is_zh_typo:
                en_hits = self.en_pred.predict_word(raw_s, limit=5)
                if en_hits:
                    top_rank = self.en_pred._vocab.get(en_hits[0].lower(), ("", 99999))[1]
                    if (not raw_s.islower()) or top_rank < 3000:
                        cands_out = [raw_s] + [w for w in en_hits if w != raw_s]
                        res = {
                            "pred": raw_s,
                            "candidates": cands_out[: max(6, bs)],
                            "route": "L0_EN_PREFIX",
                            "reason": "en_word_prefix_predict",
                            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                            "cache_hit": False,
                        }
                        if use_cache:
                            self._put_cache(cache_key, res)
                        return res

                # 1.56 Standalone 1-Edit English Typo Auto-Correction (< 0.05 ms!)
                # Runs even if `can_fuzzy_repair` accidentally found a gibberish pinyin split (`foriegn` -> `fo+ri+gen` = `仸日根`)!
                # Safe against real Chinese typos (`jintain`, `zhogguo`, `shaghai`) because they are never 1-edit from English words!
            if len(raw_s) >= 5:
                typo_hits = self.en_pred.correct_typo(raw_s, limit=4)
                if typo_hits:
                    cands_out = list(typo_hits)
                    if raw_s not in cands_out:
                        cands_out.insert(1, raw_s)
                    res = {
                        "pred": cands_out[0],
                        "candidates": cands_out[: max(6, bs)],
                        "route": "L0_EN_TYPO",
                        "reason": "en_word_typo_correct",
                        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                        "cache_hit": False,
                    }
                    if use_cache:
                        self._put_cache(cache_key, res)
                    return res
        norm_in = normalize_neural_input(raw_input)
        if self.is_v13_gguf and self.uer_bi_decoder is not None:
            v13_out = self._predict_v13_single_brain(
                raw_input=raw_input,
                norm_in=norm_in,
                context=context,
                bs=bs,
                jp_secondary=jp_secondary,
                cancel_fn=cancel_fn,
                t0=t0,
            )
            if use_cache and not v13_out.get("cancelled"):
                self._put_cache(cache_key, v13_out)
            return v13_out

        if self.is_v12 and self.v12_decoder is not None:
            if cancel_fn is not None and cancel_fn():
                return {
                    "pred": raw_input,
                    "candidates": [raw_input],
                    "route": "CANCELLED",
                    "reason": "preempted_by_newer_keystroke",
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "cache_hit": False,
                    "cancelled": True,
                }
            # Preserve raw double-space streams for Mode-2 denoiser; normalize j/q/x/y+v for normal input
            v12_in = raw_input if "  " in raw_input else norm_in
            v12_res = self.v12_decoder.decode_unified(
                v12_in,
                context=context,
                beam_size=bs,
                use_incremental=True,
                en_pred=self.en_pred,
                cancel_fn=cancel_fn,
            )
            if cancel_fn is not None and cancel_fn():
                return {
                    "pred": raw_input,
                    "candidates": [raw_input],
                    "route": "CANCELLED",
                    "reason": "preempted_by_newer_keystroke",
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "cache_hit": False,
                    "cancelled": True,
                }
            cands_out = list(v12_res.get("candidates") or [raw_input])
            if jp_secondary:
                ins = min(len(cands_out), 2)
                for jc in reversed(jp_secondary[:3]):
                    if jc and jc not in cands_out:
                        cands_out.insert(ins, jc)
            if raw_input not in cands_out:
                cands_out.append(raw_input)
            res = {
                "pred": cands_out[0],
                "candidates": cands_out[: max(6, bs)],
                "route": str(v12_res.get("route", "V12_SINGLE_BRAIN")),
                "reason": str(v12_res.get("reason", "v12_unified")),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "cache_hit": False,
            }
            if use_cache:
                self._put_cache(cache_key, res)
            return res

        # 1.7 Flagship Unified Noisy-Channel WFST Route (`v12 WFST Dual-Lane` + `UER-102M WordPiece Bilingual Rerank`)
        # Handles pure-ZH, glued/spaced ZH+EN, single-letter A-Z, inline backtick `` ` `` zero-Shift pins,
        # double-space bracketed EN spans (`wohenaikan  ai  duanju`), 1-edit EN/ZH typos, and 1-shot learned spans!
        has_backtick_pin = ("`" in raw_input and "```" not in raw_input)
        allow_dbl_sp_wfst = False
        if "  " in raw_input:
            _dbl_cnt = len(re.findall(r"\s{2,}", raw_input.strip()))
            _sp_parts = [p for p in re.split(r"\s+", raw_input.strip()) if p]
            if _dbl_cnt <= 2 and any(len(p) >= 5 for p in _sp_parts):
                allow_dbl_sp_wfst = True
        if (
            self.v12_decoder is not None
            and (not self.is_v12)
            and (("  " not in raw_input) or allow_dbl_sp_wfst or has_backtick_pin)
            and ((2 <= len(raw_input.strip()) <= 160) if has_backtick_pin else (4 <= len(norm_in) <= 160))
            and (has_backtick_pin or (not _RE_CLI_OR_CODE_SIG.search(norm_in)))
        ):
            v12_route_in = raw_input.strip() if (allow_dbl_sp_wfst or has_backtick_pin) else norm_in
            v12_out = self._try_v12_bilingual_tri_route(
                raw_input=raw_input,
                norm_in=v12_route_in,
                context=context,
                bs=bs,
                rerank=rerank,
                jp_secondary=jp_secondary,
                cancel_fn=cancel_fn,
                t0=t0,
            )
            if v12_out is not None:
                if use_cache and not v12_out.get("cancelled"):
                    self._put_cache(cache_key, v12_out)
                return v12_out

        # 1.8 Legacy Dual-Track v11 CharLM Fallback (ONLY runs if `onnx_v12_unified` is absent!)
        if self.charlm_decoder is not None and self.v12_decoder is None and ("  " not in raw_input):
            clm_kind = _classify_charlm_route(norm_in, self.charlm_decoder, self.en_pred)
            if clm_kind == "GLUED_EN_PREFIX":
                sp_p = _find_glued_en_prefix_split(norm_in, self.charlm_decoder.valid_pinyin, self.en_pred)
                if sp_p is not None:
                    left_py, tail_en, en_preds = sp_p
                    lr, _ = self.charlm_decoder.decode_pinyin_beam(
                        left_py, context=context, beam_size=max(5, min(bs, 6)), eos_w=0.0, cancel_fn=cancel_fn, use_incremental=False
                    )
                    if cancel_fn is not None and cancel_fn():
                        return {
                            "pred": raw_input,
                            "candidates": [raw_input],
                            "route": "CANCELLED",
                            "reason": "preempted_by_newer_keystroke",
                            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                            "cache_hit": False,
                            "cancelled": True,
                        }
                    if self.uer_reranker is not None and len(lr) >= 2 and len(lr[0][0]) >= 3:
                        fused_l = self.uer_reranker.fuse_v11_candidates(context, lr, top_k=5, margin_skip=6.0, cancel_fn=cancel_fn)
                        if fused_l:
                            lr = fused_l
                    left_cands = [t for t, _ in lr[:4] if t] if lr else [""]
                    top_en = en_preds[0]
                    cands_out: List[str] = []
                    for lc in left_cands[:2]:
                        v = f"{lc} {top_en}".strip()
                        if v and v not in cands_out:
                            cands_out.append(v)
                    for w_en in en_preds[1:2]:
                        v = f"{left_cands[0]} {w_en}".strip()
                        if v and v not in cands_out:
                            cands_out.append(v)
                    raw_tail_v = f"{left_cands[0]} {tail_en}".strip()
                    if raw_tail_v and raw_tail_v not in cands_out:
                        cands_out.append(raw_tail_v)
                    if raw_input not in cands_out:
                        cands_out.append(raw_input)
                    res = {
                        "pred": cands_out[0],
                        "candidates": cands_out[: max(6, bs)],
                        "route": "L2_V11_CHARLM_GLUED_EN_PREFIX",
                        "reason": "v11_charlm_glued_en_prefix",
                        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                        "cache_hit": False,
                    }
                    if use_cache:
                        self._put_cache(cache_key, res)
                    return res
            elif clm_kind == "GLUED_MIX":
                sp = _find_glued_en_split(norm_in, self.charlm_decoder.valid_pinyin)
                if sp is not None:
                    left_py, disp_en, right_py = sp
                    left_cands: List[str] = [""]
                    if left_py:
                        lr, _ = self.charlm_decoder.decode_pinyin_beam(
                            left_py, context=context, beam_size=max(4, min(bs, 5)), eos_w=0.0, cancel_fn=cancel_fn, use_incremental=False
                        )
                        if cancel_fn is not None and cancel_fn():
                            return {
                                "pred": raw_input,
                                "candidates": [raw_input],
                                "route": "CANCELLED",
                                "reason": "preempted_by_newer_keystroke",
                                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                                "cache_hit": False,
                                "cancelled": True,
                            }
                        if lr:
                            left_cands = [t for t, _ in lr[:3] if t] or [""]
                    cands_out: List[str] = []
                    if right_py:
                        top_left = left_cands[0]
                        mid_ctx = (context + (top_left + " " if top_left else "") + disp_en + " ")[-188:]
                        rr, _ = self.charlm_decoder.decode_pinyin_beam(
                            right_py, context=mid_ctx, beam_size=max(4, min(bs, 5)), eos_w=0.0, cancel_fn=cancel_fn, use_incremental=False
                        )
                        if cancel_fn is not None and cancel_fn():
                            return {
                                "pred": raw_input,
                                "candidates": [raw_input],
                                "route": "CANCELLED",
                                "reason": "preempted_by_newer_keystroke",
                                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                                "cache_hit": False,
                                "cancelled": True,
                            }
                        right_cands = [t for t, _ in rr[:3] if t] if rr else [""]
                        for lc in left_cands[:2]:
                            for rc in right_cands[:2]:
                                sp_v = f"{lc} {disp_en} {rc}".strip()
                                tight_v = f"{lc}{disp_en}{rc}".strip()
                                for v in (sp_v, tight_v):
                                    if v and v not in cands_out:
                                        cands_out.append(v)
                    else:
                        for lc in left_cands[:3]:
                            tight_v = f"{lc}{disp_en}".strip()
                            sp_v = f"{lc} {disp_en}".strip()
                            for v in (sp_v, tight_v):
                                if v and v not in cands_out:
                                    cands_out.append(v)
                    if raw_input not in cands_out:
                        cands_out.append(raw_input)
                    if cands_out:
                        res = {
                            "pred": cands_out[0],
                            "candidates": cands_out[: max(6, bs)],
                            "route": "L2_V11_CHARLM_GLUED_MIX",
                            "reason": "v11_charlm_glued_zh_en",
                            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                            "cache_hit": False,
                        }
                        if use_cache:
                            self._put_cache(cache_key, res)
                        return res
            elif clm_kind == "FULL_PUNCT":
                chunks = _RE_ZH_CLAUSE_SPLIT.split(norm_in)
                cur_ctx = context
                out_pieces: List[str] = []
                cancelled_mid = False
                for ch_tok in chunks:
                    t_strip = ch_tok.strip()
                    if not t_strip:
                        continue
                    if t_strip in _ZH_PUNCT_MAP:
                        zh_p = _ZH_PUNCT_MAP[t_strip]
                        out_pieces.append(zh_p)
                        cur_ctx = (cur_ctx + zh_p)[-188:]
                    else:
                        sub_res, _ = self.charlm_decoder.decode_pinyin_beam(
                            t_strip, context=cur_ctx, beam_size=max(5, min(bs, 6)), eos_w=0.0, cancel_fn=cancel_fn, use_incremental=False
                        )
                        if cancel_fn is not None and cancel_fn():
                            cancelled_mid = True
                            break
                        if not sub_res:
                            out_pieces = []
                            break
                        if rerank and self.uer_reranker is not None and len(sub_res) >= 2 and len(sub_res[0][0]) >= 3:
                            fused_sub = self.uer_reranker.fuse_v11_candidates(
                                cur_ctx, sub_res, top_k=5, margin_skip=6.0, cancel_fn=cancel_fn
                            )
                            if fused_sub is None:
                                cancelled_mid = True
                                break
                            sub_res = fused_sub
                        top_cl = sub_res[0][0]
                        out_pieces.append(top_cl)
                        cur_ctx = (cur_ctx + top_cl)[-188:]
                if cancelled_mid:
                    return {
                        "pred": raw_input,
                        "candidates": [raw_input],
                        "route": "CANCELLED",
                        "reason": "preempted_by_newer_keystroke",
                        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                        "cache_hit": False,
                        "cancelled": True,
                    }
                if out_pieces:
                    joined = "".join(out_pieces)
                    cands_out = [joined]
                    if raw_input not in cands_out:
                        cands_out.append(raw_input)
                    res = {
                        "pred": joined,
                        "candidates": cands_out,
                        "route": "L2_V11_CHARLM_DAG",
                        "reason": "v11_charlm_full_punct",
                        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                        "cache_hit": False,
                    }
                    if use_cache:
                        self._put_cache(cache_key, res)
                    return res
            elif clm_kind:
                clm_beam = max(5, min(bs, 10)) if clm_kind in ("FULL", "FUZZY", "LEX_SHORTCUT") else max(6, min(bs, 8))
                clm_res, _ = self.charlm_decoder.decode_pinyin_beam(
                    norm_in,
                    context=context,
                    beam_size=clm_beam,
                    eos_w=0.0,
                    cancel_fn=cancel_fn,
                    allow_fuzzy=(clm_kind == "FUZZY"),
                )
                if cancel_fn is not None and cancel_fn():
                    return {
                        "pred": raw_input,
                        "candidates": [raw_input],
                        "route": "CANCELLED",
                        "reason": "preempted_by_newer_keystroke",
                        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                        "cache_hit": False,
                        "cancelled": True,
                    }
                if clm_res:
                    used_uer = False
                    # Tri-Engine Stage-2 UER-102M Rerank (skip on LEX_SHORTCUT so custom domain words stay #1!)
                    if (
                        rerank
                        and self.uer_reranker is not None
                        and clm_kind in ("FULL", "FUZZY")
                        and len(clm_res) >= 2
                        and len(clm_res[0][0]) >= 3
                    ):
                        fused_res = self.uer_reranker.fuse_v11_candidates(
                            context, clm_res, top_k=5, margin_skip=6.0, cancel_fn=cancel_fn
                        )
                        if fused_res is None:
                            return {
                                "pred": raw_input,
                                "candidates": [raw_input],
                                "route": "CANCELLED",
                                "reason": "preempted_by_newer_keystroke",
                                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                                "cache_hit": False,
                                "cancelled": True,
                            }
                        if fused_res is not clm_res:
                            used_uer = True
                        clm_res = fused_res

                    cands_out: List[str] = [t for t, _ in clm_res if t]
                    for js in jp_secondary:
                        if js and js not in cands_out:
                            cands_out.append(js)
                    if raw_input not in cands_out:
                        cands_out.append(raw_input)
                    route_tag = (
                        "L2_V11_UER_TRI_DAG"
                        if used_uer
                        else (
                            "L2_V11_CHARLM_DAG"
                            if clm_kind in ("FULL", "LEX_SHORTCUT")
                            else ("L2_V11_CHARLM_FUZZY" if clm_kind == "FUZZY" else "L2_V11_CHARLM_PARTIAL_JP")
                        )
                    )
                    res = {
                        "pred": cands_out[0],
                        "candidates": cands_out,
                        "scored_cands": list(clm_res[:6]) if clm_kind in ("FULL", "FUZZY") else [],
                        "route": route_tag,
                        "reason": f"v11_charlm_{clm_kind.lower()}{'_uer' if used_uer else ''}",
                        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                        "cache_hit": False,
                    }
                    if use_cache:
                        self._put_cache(cache_key, res)
                    return res

        # 2. Neural Seq2Seq Beam Decoding (with safe Chinese typing-habit normalization + optional v8/v9 Rime draft)
        rime_draft = ""
        is_clean_pure_zh = False
        if self.rime_engine is not None and (self.is_v9 or self.max_src_len >= 384):
            if hasattr(self.rime_engine, "generate_draft_info"):
                rime_draft, is_clean_pure_zh = self.rime_engine.generate_draft_info(norm_in)
            else:
                rime_draft = self.rime_engine.generate_draft(norm_in)
        if self.is_v9:
            src_ids = self.enc_tok.encode_segments(
                context=context,
                raw_input=norm_in,
                draft=rime_draft,
                max_src_len=self.max_src_len,
                max_ctx_toks=self.max_ctx_toks,
                max_draft_toks=80,
            )
        else:
            max_in = 200 if self.max_src_len >= 384 else 168
            max_dr = 120 if self.max_src_len >= 384 else 0
            src_ids = self.enc_tok.encode_pair(
                context, norm_in, max_ctx=40, max_in=max_in, draft=rime_draft, max_draft=max_dr
            )
            if len(src_ids) > self.max_src_len:
                src_ids = src_ids[: self.max_src_len - 1] + [EOS_ID]
        max_steps = min(int(self.cfg["max_tgt_len"]) - 2, max(16, len(norm_in) + 16))
        beam_cands, cross_k_1, cross_v_1, mask_arr, was_cancelled = self._beam_decode_with_mem(
            src_ids, beam_size=bs, max_steps=max_steps, cancel_fn=cancel_fn
        )
        if was_cancelled:
            return {
                "pred": raw_input,
                "candidates": [raw_input],
                "route": "CANCELLED",
                "reason": "preempted_by_newer_keystroke",
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "cache_hit": False,
                "cancelled": True,
            }

        # 2.5 Clean Pure-ZH Rime Synergy: reuse encoder memory (~6ms) to co-score Rime's billion-char draft
        #     when input is 100% valid Mandarin pinyin without explicit context, and always retain in Top-5!
        rime_clean = ""
        if is_clean_pure_zh and rime_draft:
            rime_clean = (
                rime_draft.replace(", ", "，")
                .replace(",", "，")
                .replace(". ", "。")
                .replace("?", "？")
                .replace("!", "！")
            )
            if not is_hallucination(raw_input, rime_clean):
                active_bonus = self.rime_pure_zh_bonus if (not context) else self.rime_ctx_zh_bonus
                if active_bonus > 0.0:
                    existing = {t: lp for t, lp in beam_cands}
                    if rime_clean in existing:
                        r_sc = existing[rime_clean] + active_bonus
                    else:
                        r_sc = self._score_candidate_with_mem(cross_k_1, cross_v_1, mask_arr, rime_clean) + active_bonus
                    existing[rime_clean] = max(existing.get(rime_clean, -1e9), r_sc)
                    beam_cands = sorted(existing.items(), key=lambda kv: kv[1], reverse=True)
                elif all(t != rime_clean for t, _ in beam_cands):
                    min_lp = min((lp for _, lp in beam_cands), default=-5.0) - 0.1
                    beam_cands.append((rime_clean, min_lp))

        # 3. Anti-hallucination filter + optional Stage-2 Model B Cased Reranking
        filtered: List[Tuple[str, float]] = []
        for txt, lp in beam_cands:
            if not is_hallucination(raw_input, txt):
                filtered.append((txt, lp))
        if not any(t == raw_input for t, _ in filtered):
            min_lp = min((lp for _, lp in filtered), default=-5.0) - 1.5
            filtered.append((raw_input, min_lp))

        if self.rerank_sess is not None and self.rerank_tok is not None and self.beta_b > 0.0 and len(filtered) > 1 and bs > 1:
            # Rerank ONLY genuine neural candidates (exclude synthetic raw_input fallback from Model B)
            neural_cands = [x for x in filtered if x[0] != raw_input] or filtered
            enc_list = [self.rerank_tok.encode_triple(context, raw_input, t, 96) for t, _ in neural_cands]
            max_l = max(len(x[0]) for x in enc_list)
            K = len(enc_list)
            ids_np = np.zeros((K, max_l), dtype=np.int64)
            mask_np = np.zeros((K, max_l), dtype=np.float32)
            seg_np = np.zeros((K, max_l), dtype=np.int64)
            case_np = np.zeros((K, max_l), dtype=np.int64)
            for j, (ii, ss, cc) in enumerate(enc_list):
                n = len(ii)
                ids_np[j, :n] = ii
                mask_np[j, :n] = 1.0
                seg_np[j, :n] = ss
                case_np[j, :n] = cc
            b_scores = self.rerank_sess.run(
                None,
                {"input_ids": ids_np, "attention_mask": mask_np, "token_type_ids": seg_np, "case_ids": case_np},
            )[0]
            fused = [(t, self.alpha_a * lp + self.beta_b * float(bs_val)) for (t, lp), bs_val in zip(neural_cands, b_scores)]
            fused.sort(key=lambda x: x[1], reverse=True)
            clean_cands = [t for t, _ in fused]
            reason_tag = "seq2seq_plus_reranker"
        else:
            clean_cands = [t for t, _ in filtered]
            reason_tag = "seq2seq_beam"

        if jp_secondary:
            for jc in jp_secondary:
                if jc not in clean_cands:
                    clean_cands.append(jc)
        if raw_input not in clean_cands:
            clean_cands.append(raw_input)
        pred = clean_cands[0] if clean_cands else raw_input

        res = {
            "pred": pred,
            "candidates": clean_cands[: max(5, bs)],
            "route": "L2_SLM_MIX",
            "reason": reason_tag,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "cache_hit": False,
        }
        if use_cache:
            self._put_cache(cache_key, res)
        return res

    def _decode_v12_tri_clause(
        self,
        clause: str,
        context: str,
        bs: int,
        rerank: bool,
        use_incremental: bool,
        cancel_fn,
    ) -> Optional[Tuple[List[Tuple[str, float]], str, bool, bool]]:
        """Decode one punctuation-free clause via v12.0 Unified Dual-Lane DAG (+ optional UER-102M on pure-ZH ONLY).
        Returns `(scored_cands, route_tag, expose_uer_scored, was_cancelled)` or `None` to fall through to v9.0-4L."""
        v12 = self.v12_decoder
        if v12 is None:
            return None
        cl = clause.strip()
        if not cl or len(cl) < 2:
            return None
        # Skip 1-syllable pure lowercase pinyin (`zu`, `zhi`, `ni`, `e`) so Rime 105-char recall + v9 stay crisp
        if cl.islower() and cl.isalpha() and cl in v12.valid_pinyin:
            return None
        # Guard against multi-word pure English collision phrases (`he can fan`), but NEVER block Chinese apostrophe pinyin (`xi'an fang'an`)!
        ws_pts = [p for p in re.split(r"[\s']+", cl.lower()) if p]
        if ("'" not in cl) and len(ws_pts) >= 2 and all(p.isalpha() and _looks_english_token(p) for p in ws_pts) and cl.islower():
            return None

        tot_l, edges = v12._build_dual_lane_edges(
            cl, allow_en_lane=True, allow_fuzzy=False, use_lexicon=True, en_pred=self.en_pred
        )
        if tot_l <= 0 or not edges or not edges[0]:
            return None

        # Non-full positions that do NOT share a node with a full/forced edge (ignores C/出 competition edges!)
        non_full_pos = [
            (pos, nxt_p, syl)
            for pos, row in enumerate(edges)
            for nxt_p, syl, is_f, _, fids in row
            if (not is_f) and (fids is None) and not any(e[2] or e[4] is not None for e in row)
        ]

        # Check if user's custom or 1-shot learned lexicon matched inside this clause (protect learned spans from UER overwrite!)
        has_lex_edge = False
        if self.domain_lexicon is not None and getattr(self.domain_lexicon, "has_entries", False):
            compact_cl = re.sub(r"[\s'`]+", "", cl.lower())
            for pos in range(max(0, len(compact_cl) - 2)):
                if self.domain_lexicon.probe_spans(compact_cl, pos, max_span_len=24, per_span_limit=1):
                    has_lex_edge = True
                    break

        has_backtick = ("`" in cl)
        clm_beam = max(5, min(bs, 10))
        if not non_full_pos:
            # Clean Dual-Lane Coverage: pure ZH, mixed ZH+EN, single-letter A-Z, backtick-pinned EN, 1-edit EN typo, or learned span!
            v12_cands, _ = v12.decode_dual_lane_beam(
                cl,
                context=context,
                beam_size=clm_beam,
                allow_en_lane=True,
                allow_fuzzy=False,
                use_incremental=use_incremental,
                use_lexicon=True,
                en_pred=self.en_pred,
                cancel_fn=cancel_fn,
            )
            if cancel_fn is not None and cancel_fn():
                return ([], "CANCELLED", False, True)
            if not v12_cands:
                return None

            def _preserve_bilingual_slot2(c_list: List[Tuple[str, float]]) -> List[Tuple[str, float]]:
                if len(c_list) < 3 or has_backtick:
                    return c_list
                t0_asc = bool(_RE_HAS_ASCII_ALNUM.search(c_list[0][0]))
                if bool(_RE_HAS_ASCII_ALNUM.search(c_list[1][0])) != t0_asc:
                    return c_list
                for idx_o in range(2, len(c_list)):
                    if bool(_RE_HAS_ASCII_ALNUM.search(c_list[idx_o][0])) != t0_asc:
                        out_l = list(c_list)
                        opp = out_l.pop(idx_o)
                        out_l.insert(1, opp)
                        return out_l
                return c_list

            top_has_ascii = bool(_RE_HAS_ASCII_ALNUM.search(v12_cands[0][0]))
            if top_has_ascii:
                # Bilingual WordPiece UER-102M Rerank: fixes `倒出Excel表格 -> 导出Excel表格`, `地铁饿口 -> 地铁E口`,
                # `修复巴格 -> 修复bug`, `AI短句 -> AI短剧` whenever top-2 ASCII tokens are native UER WordPieces or shared!
                used_uer_mix = False
                can_uer_mix = (
                    (not has_lex_edge)
                    and (not has_backtick)
                    and len(v12_cands) >= 2
                    and len(v12_cands[0][0]) >= 3
                    and self.uer_reranker is not None
                    and hasattr(self.uer_reranker, "can_score_mixed")
                    and self.uer_reranker.can_score_mixed([t for t, _ in v12_cands[:2]])
                )
                if rerank and can_uer_mix:
                    w_mix = float(v12.wfst.uer_w_mixed) if hasattr(v12, "wfst") else 0.45
                    fused_m = self.uer_reranker.fuse_v11_candidates(
                        context,
                        v12_cands,
                        top_k=6,
                        margin_skip=8.0,
                        cancel_fn=cancel_fn,
                        weight_override=w_mix,
                    )
                    if fused_m is None:
                        return ([], "CANCELLED", False, True)
                    if fused_m is not v12_cands:
                        used_uer_mix = True
                    v12_cands = _preserve_bilingual_slot2(fused_m)
                rt_mix = "L2_V12_UER_BILINGUAL_DAG" if used_uer_mix else "L2_V12_BILINGUAL_DAG"
                return (v12_cands, rt_mix, can_uer_mix, False)

            # Pure-ZH Compound Synergy: if Rime Lite confirms a verified full-span dictionary compound
            # (e.g. `shurufapifu` -> `输入法皮肤`, `shurufaguajian` -> `输入法挂件`), either inject it (if pruned)
            # or apply a gentle calibrated compound prior (+1.2) when v12's top margin is tight so BOTH fast-Space
            # Stage-1 AND Stage-2 UER-102M get everyday compounds right without hurting confident neural wins!
            if (
                (not has_lex_edge)
                and self.rime_engine is not None
                and hasattr(self.rime_engine, "decode_pinyin_all")
                and cl.islower()
                and 6 <= len(cl) <= 36
                and len(v12_cands[0][0]) >= 3
                and all(("a" <= ch <= "z") or ch in (" ", "'") for ch in cl)
            ):
                try:
                    r_hits, _ = self.rime_engine.decode_pinyin_all(cl, limit=2)
                    if r_hits:
                        rc0 = r_hits[0]
                        top_len = len(v12_cands[0][0])
                        if (
                            rc0
                            and abs(len(rc0) - top_len) <= 1
                            and all("\u4e00" <= ch <= "\u9fff" for ch in rc0)
                        ):
                            existing_map = {t: sc for t, sc in v12_cands}
                            if rc0 in existing_map:
                                if rc0 != v12_cands[0][0] and (v12_cands[0][1] - existing_map[rc0]) <= 3.5:
                                    v12_cands = sorted(
                                        [(t, sc + (1.8 if t == rc0 else 0.0)) for t, sc in v12_cands],
                                        key=lambda kv: -kv[1],
                                    )
                            else:
                                _, pair_sc, _ = v12.score_candidates(
                                    context, [v12_cands[0][0], rc0], full_span_only=False, eos_w=0.0, len_norm=0.0
                                )
                                sc_map = dict(pair_sc)
                                if rc0 in sc_map:
                                    r_sc = float(sc_map[rc0]) + 1.8
                                    v12_cands = sorted(v12_cands + [(rc0, r_sc)], key=lambda kv: -kv[1])[: max(6, clm_beam)]
                except Exception:
                    pass

            used_uer = False
            can_uer = (not has_lex_edge) and len(v12_cands) >= 2 and len(v12_cands[0][0]) >= 3
            if rerank and can_uer and self.uer_reranker is not None:
                fused = self.uer_reranker.fuse_v11_candidates(
                    context, v12_cands, top_k=6, margin_skip=6.0, cancel_fn=cancel_fn
                )
                if fused is None:
                    return ([], "CANCELLED", False, True)
                if fused is not v12_cands:
                    used_uer = True
                v12_cands = _preserve_bilingual_slot2(fused)
            rt = "L2_V12_UER_TRI_DAG" if used_uer else "L2_V12_CHARLM_DAG"
            return (v12_cands, rt, can_uer, False)

        # Subcase A: 1-edit localized pure-ZH typo (`jintain`, `zhogguo`, `womingtianqushaghai`)
        if cl.islower() and len(cl) >= 6 and v12.can_fuzzy_repair(cl):
            v12_cands, _ = v12.decode_dual_lane_beam(
                cl,
                context=context,
                beam_size=clm_beam,
                allow_en_lane=False,
                allow_fuzzy=True,
                use_incremental=False,
                use_lexicon=True,
                en_pred=None,
                cancel_fn=cancel_fn,
            )
            if cancel_fn is not None and cancel_fn():
                return ([], "CANCELLED", False, True)
            if not v12_cands:
                return None
            used_uer = False
            can_uer = len(v12_cands) >= 2 and len(v12_cands[0][0]) >= 3
            if rerank and can_uer and self.uer_reranker is not None:
                fused = self.uer_reranker.fuse_v11_candidates(
                    context, v12_cands, top_k=5, margin_skip=6.0, cancel_fn=cancel_fn
                )
                if fused is None:
                    return ([], "CANCELLED", False, True)
                if fused is not v12_cands:
                    used_uer = True
                v12_cands = fused
            rt = "L2_V12_UER_TRI_DAG" if used_uer else "L2_V12_FUZZY_DAG"
            return (v12_cands, rt, can_uer, False)

        # Subcase B: Clean partial jianpin (`wojtqchifan`, `nihaowsm`) OR live mid-syllable trailing prefix (`womingt`)
        if cl.islower() and all(("a" <= ch <= "z") or ch in (" ", "'") for ch in cl):
            if not any(_looks_english_token(p) for p in ws_pts):
                only_trailing_prefix = (
                    len(non_full_pos) == 1
                    and non_full_pos[0][1] == tot_l
                    and (non_full_pos[0][2] or "") in v12.valid_prefixes
                )
                is_partial_jp = False
                if (not only_trailing_prefix) and len(cl) >= 6 and segment_pinyin_flexible is not None:
                    segs = segment_pinyin_flexible(cl, valid_pinyin=v12.valid_pinyin)
                    if segs and len(segs) >= 3:
                        n_full = sum(1 for tok, is_f in segs if is_f and len(tok) >= 2)
                        n_init = sum(1 for _, is_f in segs if not is_f)
                        if n_full >= 2 and n_init >= 1 and (n_full + n_init) == len(segs):
                            is_partial_jp = True
                if only_trailing_prefix or is_partial_jp:
                    v12_cands, _ = v12.decode_dual_lane_beam(
                        cl,
                        context=context,
                        beam_size=max(6, min(bs, 8)),
                        allow_en_lane=True,
                        allow_fuzzy=False,
                        use_incremental=use_incremental,
                        use_lexicon=True,
                        en_pred=self.en_pred,
                        cancel_fn=cancel_fn,
                    )
                    if cancel_fn is not None and cancel_fn():
                        return ([], "CANCELLED", False, True)
                    if v12_cands:
                        return (v12_cands, "L2_V12_PARTIAL_JP", False, False)

        # Otherwise fall cleanly through to v9.0-4L + SpanShield!
        return None

    def _try_v12_bilingual_tri_route(
        self,
        raw_input: str,
        norm_in: str,
        context: str,
        bs: int,
        rerank: bool,
        jp_secondary: List[str],
        cancel_fn,
        t0: float,
    ) -> Optional[Dict[str, object]]:
        """Route single-clause and punctuated inputs through v12.0 Unified Dual-Lane + pure-ZH UER-102M."""
        tokens = _RE_V12_CLAUSE_SPLIT.split(norm_in)
        if len(tokens) == 1:
            cl_res = self._decode_v12_tri_clause(
                norm_in, context=context, bs=bs, rerank=rerank, use_incremental=True, cancel_fn=cancel_fn
            )
            if cl_res is None:
                return None
            scored_cands, rt, expose_uer, was_cancelled = cl_res
            if was_cancelled:
                return {
                    "pred": raw_input,
                    "candidates": [raw_input],
                    "route": "CANCELLED",
                    "reason": "preempted_by_newer_keystroke",
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "cache_hit": False,
                    "cancelled": True,
                }
            cands_out = [t for t, _ in scored_cands if t]
            if not cands_out:
                return None
            for js in jp_secondary:
                if js and js not in cands_out:
                    cands_out.append(js)
            if raw_input not in cands_out:
                cands_out.append(raw_input)
            return {
                "pred": cands_out[0],
                "candidates": cands_out,
                "scored_cands": list(scored_cands[:6]) if expose_uer else [],
                "route": rt,
                "reason": rt.lower(),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "cache_hit": False,
            }

        # Multi-clause punctuated sentence (`womingtianqubeijing, niyaobuyaoqu?`)
        _PUNC_ZH = {",": "，", ".": "。", "?": "？", "!": "！", ";": "；"}
        cur_ctx = context or ""
        out_parts: List[str] = []
        routes: List[str] = []
        last_had_cjk = False
        for idx, tok in enumerate(tokens):
            if not tok:
                continue
            if idx % 2 == 1:
                if last_had_cjk:
                    if len(tok) >= 3 and set(tok) == {"."}:
                        p_out = "……"
                    elif all(ch in _PUNC_ZH for ch in tok):
                        p_out = "".join(_PUNC_ZH[ch] for ch in tok)
                    else:
                        p_out = tok
                else:
                    p_out = tok
                out_parts.append(p_out)
                cur_ctx = (cur_ctx + p_out)[-180:]
            else:
                st = tok.strip()
                if not st:
                    continue
                cl_res = self._decode_v12_tri_clause(
                    st, context=cur_ctx, bs=min(bs, 6), rerank=rerank, use_incremental=False, cancel_fn=cancel_fn
                )
                if cl_res is None:
                    # If any clause isn't cleanly handled by v12 Dual-Lane, fall back whole sentence to v9.0-4L!
                    return None
                scored_cands, rt, _, was_cancelled = cl_res
                if was_cancelled:
                    return {
                        "pred": raw_input,
                        "candidates": [raw_input],
                        "route": "CANCELLED",
                        "reason": "preempted_by_newer_keystroke",
                        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                        "cache_hit": False,
                        "cancelled": True,
                    }
                if not scored_cands:
                    return None
                dec = scored_cands[0][0]
                if out_parts and not last_had_cjk and out_parts[-1][-1] in ",;.!?":
                    out_parts.append(" ")
                out_parts.append(dec)
                routes.append(rt)
                last_had_cjk = any("\u4e00" <= ch <= "\u9fff" for ch in dec)
                cur_ctx = (cur_ctx + dec)[-180:]

        if not out_parts:
            return None
        joined = "".join(out_parts)
        cands_out = [joined]
        if raw_input not in cands_out:
            cands_out.append(raw_input)
        main_rt = "L2_V12_BILINGUAL_DAG" if any(r == "L2_V12_BILINGUAL_DAG" for r in routes) else (routes[0] if routes else "L2_V12_CHARLM_DAG")
        return {
            "pred": joined,
            "candidates": cands_out,
            "scored_cands": [],
            "route": main_rt,
            "reason": "v12_multi_clause",
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "cache_hit": False,
        }

    def _decode_v13_clause(
        self,
        clause: str,
        context: str,
        bs: int,
        use_incremental: bool,
        cancel_fn,
    ) -> Tuple[List[Tuple[str, float]], str, bool]:
        """Single-Brain UER-102M-Bi native C++ WFST clause decoder (ZERO ONNX, ZERO Stage-2 flicker!)."""
        dec = self.uer_bi_decoder
        assert dec is not None
        cl = clause.strip()
        if not cl:
            return ([], "V13_EMPTY", False)

        # Pure 1-syllable lowercase pinyin (`wo`, `ni`, `zu`, `e`): fast contextual top-K single Hanzi (~10ms)
        if cl.islower() and cl.isalpha() and cl in dec.valid_pinyin:
            res1, _ = dec.decode_dual_lane_beam(
                cl,
                context=context,
                beam_size=max(8, bs),
                allow_en_lane=False,
                allow_fuzzy=False,
                use_incremental=use_incremental,
                use_lexicon=True,
                en_pred=None,
                cancel_fn=cancel_fn,
            )
            if cancel_fn is not None and cancel_fn():
                return ([], "CANCELLED", True)
            return (res1, "L2_V13_SINGLE_BRAIN", False)

        tot_l, edges = dec._build_dual_lane_edges(
            cl, allow_en_lane=True, allow_fuzzy=False, use_lexicon=True, en_pred=self.en_pred
        )
        if tot_l <= 0 or not edges or not edges[0]:
            return ([(cl, 0.0)], "V13_VERBATIM", False)

        non_full_pos = [
            (pos, nxt_p, syl)
            for pos, row in enumerate(edges)
            for nxt_p, syl, is_f, _, fids in row
            if (not is_f) and (fids is None) and not any(e[2] or e[4] is not None for e in row)
        ]

        clm_beam = max(7, min(bs + 2, 8))
        if not non_full_pos:
            cands, _ = dec.decode_dual_lane_beam(
                cl,
                context=context,
                beam_size=clm_beam,
                allow_en_lane=True,
                allow_fuzzy=False,
                use_incremental=use_incremental,
                use_lexicon=True,
                en_pred=self.en_pred,
                cancel_fn=cancel_fn,
            )
            if cancel_fn is not None and cancel_fn():
                return ([], "CANCELLED", True)
            if not cands:
                return ([(cl, 0.0)], "V13_VERBATIM", False)
            top_has_ascii = bool(_RE_HAS_ASCII_ALNUM.search(cands[0][0]))
            rt = "L2_V13_BILINGUAL_DAG" if top_has_ascii else "L2_V13_SINGLE_BRAIN"
            return (cands, rt, False)

        # Subcase A: 1-edit localized pure-ZH typo (`jintain`, `zhogguo`, `womingtianqushaghai`)
        if cl.islower() and len(cl) >= 6 and dec.can_fuzzy_repair(cl):
            cands, _ = dec.decode_dual_lane_beam(
                cl,
                context=context,
                beam_size=clm_beam,
                allow_en_lane=False,
                allow_fuzzy=True,
                use_incremental=False,
                use_lexicon=True,
                en_pred=None,
                cancel_fn=cancel_fn,
            )
            if cancel_fn is not None and cancel_fn():
                return ([], "CANCELLED", True)
            if cands:
                return (cands, "L2_V13_FUZZY_DAG", False)

        # Subcase B: Partial jianpin, live trailing prefix, or general mixed clause
        cands, _ = dec.decode_dual_lane_beam(
            cl,
            context=context,
            beam_size=clm_beam,
            allow_en_lane=True,
            allow_fuzzy=False,
            use_incremental=use_incremental,
            use_lexicon=True,
            en_pred=self.en_pred,
            cancel_fn=cancel_fn,
        )
        if cancel_fn is not None and cancel_fn():
            return ([], "CANCELLED", True)
        if cands:
            rt = "L2_V13_BILINGUAL_DAG" if _RE_HAS_ASCII_ALNUM.search(cands[0][0]) else "L2_V13_PARTIAL_JP"
            return (cands, rt, False)
        return ([(cl, 0.0)], "V13_VERBATIM", False)

    def _predict_v13_single_brain(
        self,
        raw_input: str,
        norm_in: str,
        context: str,
        bs: int,
        jp_secondary: List[str],
        cancel_fn,
        t0: float,
    ) -> Dict[str, object]:
        """Unified Single-Brain v13.0 predictor (single clause + multi-clause punctuation + backtick + double-space)."""
        has_backtick = ("`" in raw_input and "```" not in raw_input)
        allow_dbl_sp = False
        collapse_broken_py = False
        if "  " in raw_input:
            _dbl_cnt = len(re.findall(r"\s{2,}", raw_input.strip()))
            _sp_parts = [p for p in re.split(r"\s+", raw_input.strip()) if p]
            if _dbl_cnt <= 2 and any(len(p) >= 5 for p in _sp_parts):
                allow_dbl_sp = True
            elif (
                _dbl_cnt >= 3
                and len(_sp_parts) >= 3
                and all(p.islower() and p.isalpha() and len(p) <= 6 for p in _sp_parts)
                and not any(p in STRONG_EN_WORDS for p in _sp_parts)
                and _is_full_pinyin_parts(["".join(_sp_parts)], self.uer_bi_decoder.valid_pinyin)
            ):
                collapse_broken_py = True
        route_in = "".join(re.split(r"\s+", raw_input.strip())) if collapse_broken_py else (raw_input.strip() if (allow_dbl_sp or has_backtick) else norm_in)
        tokens = _RE_V12_CLAUSE_SPLIT.split(route_in)

        if len(tokens) == 1:
            scored_cands, rt, was_cancelled = self._decode_v13_clause(
                route_in, context=context, bs=bs, use_incremental=True, cancel_fn=cancel_fn
            )
            if was_cancelled:
                return {
                    "pred": raw_input,
                    "candidates": [raw_input],
                    "route": "CANCELLED",
                    "reason": "preempted_by_newer_keystroke",
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "cache_hit": False,
                    "cancelled": True,
                }
            cands_out = [t for t, _ in scored_cands if t] or [raw_input]
            for js in jp_secondary:
                if js and js not in cands_out:
                    cands_out.append(js)
            if raw_input not in cands_out:
                cands_out.append(raw_input)
            return {
                "pred": cands_out[0],
                "candidates": cands_out[: max(6, bs)],
                "scored_cands": list(scored_cands[:6]),
                "route": rt,
                "reason": rt.lower(),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "cache_hit": False,
            }

        _PUNC_ZH = {",": "，", ".": "。", "?": "？", "!": "！", ";": "；"}
        cur_ctx = context or ""
        out_parts: List[str] = []
        routes: List[str] = []
        last_had_cjk = False
        for idx, tok in enumerate(tokens):
            if not tok:
                continue
            if idx % 2 == 1:
                if last_had_cjk:
                    if len(tok) >= 3 and set(tok) == {"."}:
                        p_out = "……"
                    elif all(ch in _PUNC_ZH for ch in tok):
                        p_out = "".join(_PUNC_ZH[ch] for ch in tok)
                    else:
                        p_out = tok
                else:
                    p_out = tok
                out_parts.append(p_out)
                cur_ctx = (cur_ctx + p_out)[-180:]
            else:
                st = tok.strip()
                if not st:
                    continue
                scored_cands, rt, was_cancelled = self._decode_v13_clause(
                    st, context=cur_ctx, bs=min(bs, 5), use_incremental=False, cancel_fn=cancel_fn
                )
                if was_cancelled:
                    return {
                        "pred": raw_input,
                        "candidates": [raw_input],
                        "route": "CANCELLED",
                        "reason": "preempted_by_newer_keystroke",
                        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                        "cache_hit": False,
                        "cancelled": True,
                    }
                dec_txt = scored_cands[0][0] if scored_cands else st
                if out_parts and not last_had_cjk and out_parts[-1][-1] in ",;.!?":
                    out_parts.append(" ")
                out_parts.append(dec_txt)
                routes.append(rt)
                last_had_cjk = any("\u4e00" <= ch <= "\u9fff" for ch in dec_txt)
                cur_ctx = (cur_ctx + dec_txt)[-180:]

        joined = "".join(out_parts) if out_parts else raw_input
        cands_out = [joined]
        if raw_input not in cands_out:
            cands_out.append(raw_input)
        main_rt = "L2_V13_BILINGUAL_DAG" if any(r == "L2_V13_BILINGUAL_DAG" for r in routes) else (routes[0] if routes else "L2_V13_SINGLE_BRAIN")
        return {
            "pred": joined,
            "candidates": cands_out,
            "scored_cands": [],
            "route": main_rt,
            "reason": "v13_multi_clause",
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "cache_hit": False,
        }

    def _put_cache(self, key, val):
        self._cache[key] = val
        if len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
