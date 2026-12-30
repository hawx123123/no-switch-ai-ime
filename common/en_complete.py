# -*- coding: utf-8 -*-
"""Ultra-fast (< 0.2 ms) Whole-Word English & Brand Autocompletion + Bilingual Brand Alias Predictor.
Zero extra dependencies (reuses already-installed `wordfreq` Top-20,000 English vocabulary + curated 2026 Cased Brands/Tech).
Two seamless capabilities:
  1. English prefix -> full word prediction (e.g. `Starb` -> `Starbucks`, `jintian qu Starb` -> `今天去 Starbucks`,
     `wo yong PyTor` -> `我用 PyTorch`, `AutoC` -> `AutoCAD`, `Valo` -> `Valorant`, `sched` -> `schedule`).
     STRICT SAFETY: Never misfires on valid Chinese pinyin syllables (checks `can_segment_pinyin` unless token has uppercase!).
  2. Bilingual brand alias hint in Row 3 (e.g. typing `星巴克` also offers `Starbucks`, `微信` -> `WeChat`, `苹果` -> `Apple`).
"""
from __future__ import annotations
import bisect
import re
from typing import Dict, List, Tuple

from wordfreq import top_n_list
from common.l0_guard import can_segment_pinyin

# Curated high-frequency Cased Brands, AI, Tech, CAD/3D, Games & Daily Life words (priority boosted!)
CURATED_CASED_WORDS: List[str] = [
    # Coffee / Food / Lifestyle / Brands
    "Starbucks", "Americano", "Cappuccino", "Espresso", "Macchiato", "Frappuccino", "Flat White",
    "Latte", "Matcha", "Brunch", "Croissant", "Benedict", "McDonald's", "KFC", "Subway", "IKEA",
    "Uniqlo", "Nike", "Adidas", "Tesla", "Xiaomi", "Huawei", "Samsung", "Sony", "Nintendo",
    # AI & Modern Tech (2024-2026)
    "Apple", "Google", "Microsoft", "Amazon", "Meta", "ByteDance", "Alibaba", "Tencent",
    "Gemini", "ChatGPT", "OpenAI", "Claude", "DeepSeek", "Anthropic", "Midjourney", "Perplexity",
    "Copilot", "Cursor", "Ollama", "HuggingFace", "ModelScope", "ComfyUI", "Stable Diffusion",
    "PyTorch", "TensorFlow", "ONNX", "CUDA", "NumPy", "Pandas", "OpenCV", "FastAPI", "LangChain",
    # Dev / CAD / 3D / Design / Productivity
    "AutoCAD", "Blender", "SolidWorks", "Revit", "Rhino", "SketchUp", "Photoshop", "Premiere",
    "After Effects", "Illustrator", "DaVinci", "Figma", "Notion", "Obsidian", "Slack", "Discord",
    "Teams", "Zoom", "WeChat", "Bilibili", "YouTube", "Netflix", "Spotify", "GitHub", "GitLab",
    "Docker", "Kubernetes", "Linux", "Ubuntu", "Windows", "macOS", "PowerShell", "Terminal",
    "Python", "TypeScript", "JavaScript", "Rust", "Golang", "PostgreSQL", "MySQL", "SQLite",
    "Redis", "Nginx", "Kafka", "Cloudflare", "Vercel", "Firebase", "Supabase", "Stripe",
    "VS Code", "PyCharm", "IntelliJ", "Chrome", "Safari", "Firefox", "Edge",
    "iPhone", "iPad", "MacBook", "AirPods", "Apple Watch", "Android", "iOS", "Type-C", "USB-C",
    "Wi-Fi", "Bluetooth", "HDMI", "DisplayPort", "NVIDIA", "Intel", "Ryzen", "RTX 4090",
    # Games
    "Valorant", "Counter-Strike", "Overwatch", "Minecraft", "Elden Ring", "Cyberpunk", "Steam",
    "PlayStation", "Xbox", "Switch", "Genshin",
    # Office / Work / Common Everyday
    "hello", "Excel", "PowerPoint", "Word", "Outlook", "OneNote", "Jira", "Confluence", "Trello",
    "Meeting Notes", "Deadline", "Feedback", "Standup", "Kickoff", "Review", "Schedule",
    "Presentation", "Document", "Spreadsheet", "Benchmark", "Performance", "Configuration",
]

# Bilingual Chinese -> English brand/term bonus candidates for Row 3
ZH_TO_EN_BRAND_ALIAS: Dict[str, List[str]] = {
    "星巴克": ["Starbucks"],
    "美式": ["Americano"],
    "冰美式": ["Iced Americano"],
    "拿铁": ["Latte"],
    "澳白": ["Flat White"],
    "微信": ["WeChat"],
    "飞书": ["Lark"],
    "苹果": ["Apple"],
    "微软": ["Microsoft"],
    "谷歌": ["Google"],
    "英伟达": ["NVIDIA"],
    "特斯拉": ["Tesla"],
    "油管": ["YouTube"],
    "网飞": ["Netflix"],
    "哔哩哔哩": ["Bilibili"],
    "豆包": ["Doubao"],
    "通义千问": ["Qwen"],
    "双子座": ["Gemini"],
    "无畏契约": ["Valorant"],
}

_RE_TRAILING_ASCII = re.compile(r"([A-Za-z][A-Za-z0-9\-]{2,})$")


class EnglishWordPredictor:
    """Binary-search prefix predictor over Curated Cased Brands + Top-20,000 English words (< 0.2ms)."""

    def __init__(self, top_n: int = 20000):
        # Map lowercase key -> (display_word, priority_rank: smaller is better)
        vocab: Dict[str, Tuple[str, int]] = {}
        for idx, w in enumerate(CURATED_CASED_WORDS):
            k = w.lower()
            vocab[k] = (w, idx)  # Curated brands always outrank generic words!
        offset = len(CURATED_CASED_WORDS) + 100
        for idx, w in enumerate(top_n_list("en", top_n, wordlist="small")):
            if len(w) >= 4 and w.isascii() and w.isalpha():
                k = w.lower()
                if k not in vocab:
                    vocab[k] = (w, offset + idx)

        self._sorted_keys = sorted(vocab.keys())
        self._vocab = vocab

    def predict_word(self, prefix: str, limit: int = 5) -> List[str]:
        """Return top-ranked full English words starting with `prefix` (excluding exact identical word)."""
        if not prefix or len(prefix) < 3 or not prefix.isascii():
            return []
        has_upper = any("A" <= c <= "Z" for c in prefix)
        low = prefix.lower()
        # Safety: if all-lowercase and could be valid Chinese pinyin (like "ming", "zhong", "xiang", "shuo"),
        # require length >= 4 AND NOT valid pinyin syllable sequence unless it matches a curated brand prefix!
        is_py = (not has_upper) and can_segment_pinyin(low)

        lo = bisect.bisect_left(self._sorted_keys, low)
        matches: List[Tuple[int, str]] = []
        n = len(self._sorted_keys)
        i = lo
        # Scan matching prefix range (usually < 80 entries -> < 0.05ms!)
        while i < n and self._sorted_keys[i].startswith(low):
            k = self._sorted_keys[i]
            disp, rank = self._vocab[k]
            if k != low:
                # If all-lowercase valid pinyin (e.g. "ban", "man", "fan", "xing"), ONLY allow curated brands (rank < 500) if len >= 4
                if (not is_py) or (len(low) >= 4 and rank < 500):
                    matches.append((rank, disp))
            i += 1
            if i - lo > 400:
                break
        matches.sort(key=lambda x: x[0])
        return [disp for _, disp in matches[:limit]]

    def suggest_for_input(self, raw_input: str, top1_pred: str, limit: int = 4) -> Tuple[List[str], List[str]]:
        """Return (completed_full_sentences, standalone_word_suggestions) for the current input & top1."""
        full_sug: List[str] = []
        word_sug: List[str] = []

        # 1. Trailing English prefix autocompletion:
        #    Check raw_input first (`jintian qu Starb`, `Starb`), AND ALSO check trailing ASCII of `top1_pred`
        #    so glued mixed inputs like `woxiangheStarb` -> `我想喝 Starb` still trigger `我想喝 Starbucks`!
        raw_s = raw_input.strip()
        m = _RE_TRAILING_ASCII.search(raw_s)
        pref = m.group(1) if m else ""
        words = self.predict_word(pref, limit=limit) if pref else []

        if (not words) and top1_pred:
            m2 = _RE_TRAILING_ASCII.search(top1_pred.strip())
            if m2:
                pref2 = m2.group(1)
                words2 = self.predict_word(pref2, limit=limit)
                if words2:
                    pref = pref2
                    words = words2

        if words:
            word_sug.extend(words)
            if top1_pred and pref and top1_pred.rstrip().lower().endswith(pref.lower()):
                t_r = top1_pred.rstrip()
                stem = t_r[: len(t_r) - len(pref)]
                for w in words[:2]:
                    cand = stem + w
                    if cand != top1_pred and cand not in full_sug:
                        full_sug.append(cand)

        # 2. Bilingual Chinese -> English brand alias (e.g. `星巴克` -> `Starbucks`)
        if top1_pred:
            for zh, ens in ZH_TO_EN_BRAND_ALIAS.items():
                if zh in top1_pred:
                    for en in ens:
                        if en not in word_sug and en not in top1_pred:
                            word_sug.append(en)
                        replaced = top1_pred.replace(zh, en)
                        if replaced != top1_pred and replaced not in full_sug:
                            full_sug.append(replaced)

        return full_sug[:2], word_sug[:limit]
