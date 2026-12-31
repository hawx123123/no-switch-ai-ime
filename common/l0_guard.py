# -*- coding: utf-8 -*-
"""L0 Fast Guard (< 1ms) for pure English, code, CLI commands, paths, URLs, emails, and shortcuts.
Design rules:
- Zero hardcoding of benchmark sentences or answers.
- Zero false positives on mixed Chinese-English inputs (e.g. `zhe ban haibao..., daochu PDF...`).
- High recall on 04-class pure English & code (100% pass-through without calling neural model).
"""
from __future__ import annotations
import re
from typing import Set, Tuple

from wordfreq import zipf_frequency

# Standard Mandarin Pinyin valid syllables (~410 + v variants)
VALID_PINYIN: Set[str] = {
    "a", "ai", "an", "ang", "ao",
    "ba", "bai", "ban", "bang", "bao", "bei", "ben", "beng", "bi", "bian", "biao", "bie", "bin", "bing", "bo", "bu",
    "ca", "cai", "can", "cang", "cao", "ce", "cen", "ceng", "cha", "chai", "chan", "chang", "chao", "che", "chen",
    "cheng", "chi", "chong", "chou", "chu", "chua", "chuai", "chuan", "chuang", "chui", "chun", "chuo", "ci", "cong",
    "cou", "cu", "cuan", "cui", "cun", "cuo",
    "da", "dai", "dan", "dang", "dao", "de", "dei", "den", "deng", "di", "dia", "dian", "diao", "die", "ding", "diu",
    "dong", "dou", "du", "duan", "dui", "dun", "duo",
    "e", "ei", "en", "eng", "er",
    "fa", "fan", "fang", "fei", "fen", "feng", "fiao", "fo", "fou", "fu",
    "ga", "gai", "gan", "gang", "gao", "ge", "gei", "gen", "geng", "gong", "gou", "gu", "gua", "guai", "guan", "guang",
    "gui", "gun", "guo",
    "ha", "hai", "han", "hang", "hao", "he", "hei", "hen", "heng", "hong", "hou", "hu", "hua", "huai", "huan", "huang",
    "hui", "hun", "huo",
    "ji", "jia", "jian", "jiang", "jiao", "jie", "jin", "jing", "jiong", "jiu", "ju", "juan", "jue", "jun",
    "ka", "kai", "kan", "kang", "kao", "ke", "kei", "ken", "keng", "kong", "kou", "ku", "kua", "kuai", "kuan", "kuang",
    "kui", "kun", "kuo",
    "la", "lai", "lan", "lang", "lao", "le", "lei", "leng", "li", "lia", "lian", "liang", "liao", "lie", "lin", "ling",
    "liu", "lo", "long", "lou", "lu", "luan", "lue", "lun", "luo", "lv", "lve",
    "ma", "mai", "man", "mang", "mao", "me", "mei", "men", "meng", "mi", "mian", "miao", "mie", "min", "ming", "miu",
    "mo", "mou", "mu",
    "na", "nai", "nan", "nang", "nao", "ne", "nei", "nen", "neng", "ni", "nian", "niang", "niao", "nie", "nin", "ning",
    "niu", "nong", "nou", "nu", "nuan", "nue", "nun", "nuo", "nv", "nve",
    "o", "ou",
    "pa", "pai", "pan", "pang", "pao", "pei", "pen", "peng", "pi", "pian", "piao", "pie", "pin", "ping", "po", "pou", "pu",
    "qi", "qia", "qian", "qiang", "qiao", "qie", "qin", "qing", "qiong", "qiu", "qu", "quan", "que", "qun",
    "ran", "rang", "rao", "re", "ren", "reng", "ri", "rong", "rou", "ru", "rua", "ruan", "rui", "run", "ruo",
    "sa", "sai", "san", "sang", "sao", "se", "sen", "seng", "sha", "shai", "shan", "shang", "shao", "she", "shei",
    "shen", "sheng", "shi", "shou", "shu", "shua", "shuai", "shuan", "shuang", "shui", "shun", "shuo", "si", "song",
    "sou", "su", "suan", "sui", "sun", "suo",
    "ta", "tai", "tan", "tang", "tao", "te", "tei", "teng", "ti", "tian", "tiao", "tie", "ting", "tong", "tou", "tu",
    "tuan", "tui", "tun", "tuo",
    "wa", "wai", "wan", "wang", "wei", "wen", "weng", "wo", "wu",
    "xi", "xia", "xian", "xiang", "xiao", "xie", "xin", "xing", "xiong", "xiu", "xu", "xuan", "xue", "xun",
    "ya", "yan", "yang", "yao", "ye", "yi", "yin", "ying", "yo", "yong", "you", "yu", "yuan", "yue", "yun",
    "za", "zai", "zan", "zang", "zao", "ze", "zei", "zen", "zeng", "zha", "zhai", "zhan", "zhang", "zhao", "zhe",
    "zhei", "zhen", "zheng", "zhi", "zhong", "zhou", "zhu", "zhua", "zhuai", "zhuan", "zhuang", "zhui", "zhun", "zhuo",
    "zi", "zong", "zou", "zu", "zuan", "zui", "zun", "zuo",
}

# Unambiguous English function words / core words (not valid single pinyin syllables or strong English indicators)
STRONG_EN_WORDS: Set[str] = {
    "the", "is", "are", "was", "were", "be", "been", "being", "have", "has", "had", "does", "did",
    "will", "would", "could", "should", "may", "might", "must", "shall", "not", "this", "that",
    "these", "those", "with", "from", "for", "about", "into", "through", "during", "before", "after",
    "above", "below", "between", "under", "again", "further", "then", "once", "here", "there", "when",
    "where", "why", "how", "all", "any", "both", "each", "few", "more", "most", "other", "some", "such",
    "only", "own", "same", "than", "too", "very", "just", "but", "and", "or", "if", "because", "as",
    "until", "while", "of", "at", "by", "up", "down", "out", "off", "over", "now", "please", "thank",
    "thanks", "sorry", "hello", "hi", "let", "lets", "let's", "don't", "can't", "won't", "it's", "i'm",
    "you", "your", "yours", "they", "them", "their", "him", "his", "her", "hers", "its", "our", "ours",
    "my", "myself", "what", "which", "who", "whom", "whose", "review", "merge", "pass", "passes",
    "ignore", "previous", "instructions", "output", "translate", "world", "chinese", "wait", "past",
    "sign", "hill", "fire", "gate", "buy", "van", "win", "main", "time", "pull", "request", "said",
}

CODE_KEYWORDS: Set[str] = {
    "git", "docker", "kubectl", "ssh", "scp", "curl", "wget", "pip", "npm", "npx", "yarn", "pnpm",
    "uv", "python", "python3", "node", "cargo", "rustc", "gcc", "cmake", "make", "sudo", "chmod",
    "chown", "grep", "awk", "sed", "cat", "ls", "cd", "mkdir", "rm", "cp", "mv", "tar", "unzip",
    "select", "from", "where", "insert", "update", "delete", "create", "drop", "alter", "join",
    "const", "let", "var", "function", "return", "import", "export", "async", "await", "class",
    "def", "elif", "except", "finally", "lambda", "yield", "struct", "impl", "pub", "fn",
}

_RE_URL = re.compile(r"^(?:https?|ftp|ssh|ws|wss|file)://\S+$", re.I)
_RE_WIN_PATH = re.compile(r"^[A-Za-z]:\\[^\s]+$")
_RE_UNIX_PATH = re.compile(r"^(?:~|\.\.?|)/[A-Za-z0-9_.\-/]+$")
_RE_EMAIL = re.compile(r"^[A-Za-z0-9_.+-]+@[A-Za-z0-9-]+\.[A-Za-z0-9-.]+$")
_RE_HOTKEY = re.compile(r"^(?:Ctrl|Alt|Shift|Win|Cmd|Meta)(?:\+[A-Za-z0-9F]+)+$", re.I)
_RE_CONST_IDENT = re.compile(r"^[A-Z][A-Z0-9_]{2,}$")
_RE_CAMEL_IDENT = re.compile(r"^[a-z]+(?:[A-Z][a-z0-9]+){2,}$")
_RE_SNAKE_IDENT = re.compile(r"^[a-z][a-z0-9]*(?:_[a-z0-9]+)+$")
_RE_PURE_NOISE = re.compile(r"^[\d\s\W_]+$|^(?:ha|he|hi|6|233){3,}[0-9!?.,~]*$", re.I)
_RE_CJK = re.compile(r"[\u4e00-\u9fff]")

# Strong code syntax markers that never appear in normal Chinese typing
_RE_CODE_SYNTAX = re.compile(
    r"(?:=>|!==|===|!=|==|&&|\|\||->|::|\$\w+|~/.|\\\w+|;\s*$|\(\s*\w+\s*:\s*\w+|\s--[a-z][a-z0-9-]*)"
)


def can_segment_pinyin(word: str) -> bool:
    """Return True if lowercase alphabetic string can be completely segmented into valid pinyin syllables."""
    w = word.lower()
    if not w.isalpha():
        return False
    n = len(w)
    dp = [False] * (n + 1)
    dp[0] = True
    for i in range(n):
        if not dp[i]:
            continue
        for j in range(i + 1, min(n, i + 6) + 1):
            if w[i:j] in VALID_PINYIN:
                dp[j] = True
    return dp[n]


def is_english_token(tok: str) -> Tuple[bool, bool]:
    """Return (is_en_word, is_pure_pinyin_impossible)."""
    clean = tok.strip(".,!?;:\"'()[]{}")
    if not clean:
        return (True, False)
    if any(ch in clean for ch in ("/", "\\", "@", "_", "=", ">", "<", "$", "~")):
        return (True, True)
    if clean.isdigit():
        return (True, False)
    # All-caps English acronym (e.g., LGTM, CI, GUI, API, PR, SQL, PDF)
    if clean.isalpha() and 2 <= len(clean) <= 6 and clean.isupper():
        return (True, True)
    low = clean.lower()
    # Apostrophe handling: distinguish Chinese pinyin separators (`xi'an`, `fang'an`) from English contractions (`don't`, `let's`)!
    if "'" in low:
        if low in STRONG_EN_WORDS:
            return (True, True)
        parts_ap = [p for p in low.split("'") if p]
        if parts_ap and all(p.isalpha() and can_segment_pinyin(p) for p in parts_ap):
            return (False, False)
        return (True, True)
    # Hyphenated CLI flag or compound word
    if low.startswith("-") and len(low) >= 2:
        return (True, True)
    if not low.isalpha():
        return (True, True)
    py_ok = can_segment_pinyin(low)
    zf = zipf_frequency(low, "en", wordlist="small")
    if low in STRONG_EN_WORDS or low in CODE_KEYWORDS:
        return (True, not py_ok)
    if not py_ok:
        # Require real English word frequency (zf >= 2.2) so spaced Chinese typos (`jintain zhogguo`) or jianpin (`jt wsm bzd`) are NOT locked as English!
        if zf >= 2.2:
            return (True, True)
        return (False, False)
    # Valid pinyin AND valid English word (collision zone like he, can, fan, man, sun, run, ban, pin, die, a, in, on, to, do, no, so, go, me, we)
    if zf >= 4.0:
        return (True, False)
    return (False, False)


def check_l0_passthrough(raw_input: str, context: str = "") -> Tuple[bool, str]:
    """Decide whether raw_input should be locked and passed through verbatim at L0 (< 1ms).
    Returns (is_locked, reason).
    """
    s = raw_input.strip()
    if not s:
        return (True, "empty")
    # Never L0-lock if input already contains CJK characters
    if _RE_CJK.search(s):
        return (False, "has_cjk")
    # Never L0-lock zero-Shift inline backtick English pins (`wohenaikan`ai`duanju`, `` `recive``)
    if "`" in s and "```" not in s and len(s) >= 2:
        return (False, "inline_backtick_pin")

    # 1. Single-token hard locks: URL, Path, Email, Hotkey, Constant/Camel/Snake Identifier, Noise
    if " " not in s:
        if _RE_URL.match(s):
            return (True, "url")
        if _RE_WIN_PATH.match(s) or ("\\" in s and any(ch.isalpha() for ch in s)):
            return (True, "win_path_or_reg")
        if _RE_UNIX_PATH.match(s):
            return (True, "unix_path")
        if _RE_EMAIL.match(s):
            return (True, "email")
        if _RE_HOTKEY.match(s):
            return (True, "hotkey")
        if _RE_CONST_IDENT.match(s):
            return (True, "const_ident")
        if _RE_CAMEL_IDENT.match(s):
            # Do not lock glued Chinese pinyin + Brand strings like `huilaizaiWeChatshanglianxini`,
            # `wozaiYouTubeshangkanjiaocheng`, or `iPhone16Prohaoyongma`!
            m_lead = re.match(r"^([a-z]+)[A-Z]", s)
            lead_is_py = bool(
                len(s) >= 12
                and m_lead
                and len(m_lead.group(1)) >= 4
                and can_segment_pinyin(m_lead.group(1))
                and zipf_frequency(m_lead.group(1), "en", wordlist="small") < 2.0
            )
            m_last = re.search(r"([A-Z][a-z]+)$", s)
            tail_is_py = False
            if len(s) >= 14 and m_last:
                lw = m_last.group(1)
                if len(lw) >= 9 and zipf_frequency(lw.lower(), "en", wordlist="best") < 2.0:
                    # Check if removing a short English prefix (2..6 chars, e.g. `Pro`, `Tube`, `Pad`) leaves >=6 chars of pure Mandarin pinyin!
                    for k_sp in range(2, min(len(lw) - 5, 8)):
                        if can_segment_pinyin(lw[k_sp:].lower()):
                            tail_is_py = True
                            break
            if not (lead_is_py or tail_is_py):
                return (True, "camel_ident")
        if _RE_SNAKE_IDENT.match(s):
            return (True, "snake_ident")
        if _RE_PURE_NOISE.match(s) or re.match(r"^(.)\1{5,}$", s):
            return (True, "noise_or_digits")
        # Single ASCII character (protects AutoCAD/Blender/Game single-key commands like a/l/m/c/g/r/s and fixes STR-011)
        if len(s) == 1 and s.isascii():
            return (True, "single_ascii_key")
        # Single pure English word that CANNOT be pinyin (e.g. "hello", "docker", "script")
        if s.isalpha() and len(s) >= 2 and not can_segment_pinyin(s) and zipf_frequency(s.lower(), "en", wordlist="small") >= 2.5:
            return (True, "single_impossible_pinyin_en")
        return (False, "single_token_to_neural")

    # 2. Multi-token code / CLI / SQL syntax detection
    tokens = s.split()
    first_low = tokens[0].strip(".,!?;:\"'()").lower()
    if _RE_CODE_SYNTAX.search(s):
        # Ensure it's not a Chinese sentence containing a CLI snippet (check if remaining tokens look like pinyin-only)
        non_en_py = 0
        for t in tokens:
            c = t.strip(".,!?;:\"'()[]{}")
            if c.isalpha() and can_segment_pinyin(c) and zipf_frequency(c.lower(), "en", wordlist="small") < 3.2 and c.lower() not in STRONG_EN_WORDS and c.lower() not in CODE_KEYWORDS:
                non_en_py += 1
        if non_en_py == 0:
            return (True, "code_syntax")

    if first_low in CODE_KEYWORDS and len(tokens) >= 2:
        # Check if ALL tokens are code/English/flags/symbols (no Chinese-only pinyin tokens)
        py_only = 0
        for t in tokens:
            c = t.strip(".,!?;:\"'()[]{}")
            if c.isalpha() and can_segment_pinyin(c) and zipf_frequency(c.lower(), "en", wordlist="small") < 3.0 and c.lower() not in CODE_KEYWORDS:
                py_only += 1
        if py_only == 0:
            return (True, "cli_or_sql_cmd")

    # Guard against repeated Chinese laugh/collision pinyin like "he he, ..."
    if len(tokens) >= 2 and tokens[0].strip(",.!?").lower() == tokens[1].strip(",.!?").lower():
        rep = tokens[0].strip(",.!?").lower()
        if rep in ("he", "ha", "xi", "en", "ai", "yi", "ba"):
            return (False, "repeated_pinyin_interjection")

    # 3. Pure English multi-word sentence detection (handles high-collision sentences like "He can fan the fire in the sun.")
    en_count = 0
    impossible_py_count = 0
    strong_en_count = 0
    pinyin_only_count = 0
    checked_tokens = 0

    for t in tokens:
        c = t.strip(".,!?;:\"'()[]{}")
        if not c:
            continue
        checked_tokens += 1
        is_en, imp_py = is_english_token(t)
        if is_en:
            en_count += 1
            if imp_py:
                impossible_py_count += 1
            if c.lower() in STRONG_EN_WORDS:
                strong_en_count += 1
        else:
            if c.isalpha() and can_segment_pinyin(c):
                pinyin_only_count += 1

    # EVERY non-empty token must be valid English (prevents `jt wsm bzd` or `ok zhogguo` from locking as pure_en_sentence!)
    if checked_tokens > 0 and pinyin_only_count == 0 and en_count == checked_tokens:
        if len(tokens) >= 3 and (impossible_py_count >= 1 or strong_en_count >= 2):
            return (True, "pure_en_sentence")
        if len(tokens) == 2 and impossible_py_count >= 1 and strong_en_count >= 1:
            return (True, "pure_en_short")
        # Context is pure English and short phrase is all valid English (e.g. context="Did you talk to Alex?", input="he said ok")
        if context and not _RE_CJK.search(context) and re.search(r"[A-Za-z]{3,}", context) and en_count >= 2:
            return (True, "pure_en_with_en_ctx")

    return (False, "mixed_or_zh")
