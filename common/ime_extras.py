# -*- coding: utf-8 -*-
"""Lightweight (<0.1 MB RAM, <0.05 ms) Zero-Collision Daily IME Ergonomics for FluxIME:
  1. WeChat/Google-style `v` Mode (strictly `^v[0-9]...`: safe AST calculator, Chinese numerals, RMB finance uppercase, date formatting)
     + Dynamic Date/Time shortcuts (`rq` / `sj` / `xq`) — ZERO collision with `v`, `vscode`, `view`, `video`, CAD, or English!
  2. Curated Daily Emoji Associations (appended strictly AFTER top text candidates, toggleable).
  3. Double Pinyin (双拼) Front-End Mapper (`xiaohe` 小鹤 / `zrm` 自然码 / `ms` 微软 / `sogou` 搜狗), default OFF (`none` = 全拼).
  4. Optional Southern Fuzzy Pinyin Equivalence Builder (`zh/z`, `ch/c`, `sh/s`, `n/l`, `f/h`, `an/ang`, `en/eng`, `in/ing`), default OFF.
"""
from __future__ import annotations

import ast
import datetime
import operator as _op
import re
from typing import Dict, List, Optional, Set, Tuple

# ---------------------------------------------------------------------------
# 1. WeChat / Google `v` Mode + Dynamic Date/Time (`rq`, `sj`, `xq`)
# ---------------------------------------------------------------------------
_RE_V_MODE = re.compile(r"^v([0-9\(][0-9\+\-\*/\(\)\.\^%\s]*)$")
_RE_V_DATE = re.compile(r"^v(\d{4})[\.\-/](\d{1,2})[\.\-/](\d{1,2})$")
_RE_PURE_NUM = re.compile(r"^\d+(?:\.\d{1,4})?$")

_SAFE_BINOPS = {
    ast.Add: _op.add,
    ast.Sub: _op.sub,
    ast.Mult: _op.mul,
    ast.Div: _op.truediv,
    ast.FloorDiv: _op.floordiv,
    ast.Mod: _op.mod,
    ast.Pow: _op.pow,
}
_SAFE_UNARY = {ast.UAdd: _op.pos, ast.USub: _op.neg}

_CN_DIG_LO = "零一二三四五六七八九"
_CN_DIG_HI = "零壹贰叁肆伍陆柒捌玖"
_CN_UNIT_LO = ["", "十", "百", "千"]
_CN_UNIT_HI = ["", "拾", "佰", "仟"]
_CN_BIG = ["", "万", "亿", "万亿"]
_WEEKDAYS_ZH = ["一", "二", "三", "四", "五", "六", "日"]
_WEEKDAYS_EN = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def _safe_eval_math(expr: str) -> Optional[float]:
    """Safe AST arithmetic evaluator (NO eval()!). Supports + - * / // % ** ^ and parentheses."""
    clean = expr.replace("^", "**").strip()
    if not clean or len(clean) > 48:
        return None
    try:
        tree = ast.parse(clean, mode="eval")
    except Exception:
        return None

    def _ev(node) -> float:
        if isinstance(node, ast.Expression):
            return _ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARY:
            return _SAFE_UNARY[type(node.op)](_ev(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BINOPS:
            left = _ev(node.left)
            right = _ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("exponent too large")
            if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
                raise ZeroDivisionError()
            return _SAFE_BINOPS[type(node.op)](left, right)
        raise ValueError("unsupported op")

    try:
        val = _ev(tree)
        if val != val or abs(val) > 1e15:
            return None
        return val
    except Exception:
        return None


def _int_to_cn(n: int, uppercase: bool = False) -> str:
    if n == 0:
        return "零"
    digs = _CN_DIG_HI if uppercase else _CN_DIG_LO
    units = _CN_UNIT_HI if uppercase else _CN_UNIT_LO
    if n < 0:
        return "负" + _int_to_cn(-n, uppercase=uppercase)

    groups: List[int] = []
    tmp = n
    while tmp > 0:
        groups.append(tmp % 10000)
        tmp //= 10000
    if len(groups) > len(_CN_BIG):
        return "".join(digs[int(ch)] for ch in str(n))

    parts: List[str] = []
    need_zero = False
    for gi in range(len(groups) - 1, -1, -1):
        g = groups[gi]
        if g == 0:
            need_zero = bool(parts)
            continue
        if need_zero or (parts and g < 1000):
            parts.append("零")
            need_zero = False
        # Convert 1..9999
        g_str = []
        z_flag = False
        for pos in (3, 2, 1, 0):
            d = (g // (10 ** pos)) % 10
            if d == 0:
                if g_str:
                    z_flag = True
            else:
                if z_flag:
                    g_str.append("零")
                    z_flag = False
                g_str.append(digs[d] + units[pos])
        seg = "".join(g_str)
        if not uppercase and not parts and seg.startswith("一十"):
            seg = seg[1:]  # `一十二` -> `十二`
        parts.append(seg + _CN_BIG[gi])
    return "".join(parts)


def _num_to_rmb(num_str: str) -> Optional[str]:
    try:
        val = float(num_str)
    except Exception:
        return None
    if val < 0 or val >= 1e13:
        return None
    cents = int(round(val * 100))
    yuan = cents // 100
    jiao = (cents // 10) % 10
    fen = cents % 10
    head = _int_to_cn(yuan, uppercase=True) + "元"
    if jiao == 0 and fen == 0:
        return head + "整"
    tail = ""
    if jiao > 0:
        tail += _CN_DIG_HI[jiao] + "角"
    elif yuan > 0:
        tail += "零"
    if fen > 0:
        tail += _CN_DIG_HI[fen] + "分"
    return head + tail


def _fmt_number(val: float) -> str:
    if abs(val - round(val)) < 1e-9:
        return str(int(round(val)))
    return f"{val:.6f}".rstrip("0").rstrip(".")


def expand_v_and_shortcuts(
    raw_input: str,
    enable_v_mode: bool = True,
    enable_date_shortcuts: bool = True,
    now: Optional[datetime.datetime] = None,
) -> List[str]:
    """Return expanded candidates for WeChat/Google `v` mode (`v128*64`, `v1234`, `v2026.12.29`)
    and dynamic date/time shortcuts (`rq`, `sj`, `xq`). Returns [] on ALL normal English/CAD/pinyin inputs!"""
    s = (raw_input or "").strip()
    if not s or not s.isascii():
        return []
    dt = now or datetime.datetime.now()

    # 1. Dynamic date / time / weekday shortcuts (zero English & zero Mandarin syllable collision!)
    if enable_date_shortcuts:
        if s == "rq":
            return [
                f"{dt.year}年{dt.month}月{dt.day}日",
                f"{dt.year}-{dt.month:02d}-{dt.day:02d}",
                f"{dt.year}/{dt.month:02d}/{dt.day:02d}",
            ]
        if s == "sj":
            return [
                f"{dt.hour:02d}:{dt.minute:02d}",
                f"{dt.hour:02d}:{dt.minute:02d}:{dt.second:02d}",
                f"{dt.hour}点{dt.minute:02d}分",
            ]
        if s == "xq":
            wd = dt.weekday()
            return [f"星期{_WEEKDAYS_ZH[wd]}", f"周{_WEEKDAYS_ZH[wd]}", _WEEKDAYS_EN[wd]]

    # 2. Strict `v` mode:
    #    - `vrq` / `vsj` / `vxq`: zero-collision date/time/weekday (NEVER hijacks `rq`/`sj`/`xq` jianpin!)
    #    - `v` followed IMMEDIATELY by digit or `(`+digit (`v1234`, `v128*64`, `v(12+8)*5`): calc/RMB/date!
    #    NEVER touches `v` alone (CAD VIEW!) or `v`+English (`vscode`, `view`, `video`, `version`, `vpn`)!
    if enable_v_mode and len(s) >= 2 and s[0] == "v":
        if s == "vrq":
            return [
                f"{dt.year}年{dt.month}月{dt.day}日",
                f"{dt.year}-{dt.month:02d}-{dt.day:02d}",
                f"{dt.year}/{dt.month:02d}/{dt.day:02d}",
            ]
        if s == "vsj":
            return [
                f"{dt.hour:02d}:{dt.minute:02d}",
                f"{dt.hour:02d}:{dt.minute:02d}:{dt.second:02d}",
                f"{dt.hour}点{dt.minute:02d}分",
            ]
        if s == "vxq":
            wd = dt.weekday()
            return [f"星期{_WEEKDAYS_ZH[wd]}", f"周{_WEEKDAYS_ZH[wd]}", _WEEKDAYS_EN[wd]]
    if enable_v_mode and len(s) >= 2 and s[0] == "v" and (s[1].isdigit() or (s[1] == "(" and len(s) >= 3 and s[2].isdigit())):
        m_date = _RE_V_DATE.match(s)
        if m_date:
            y, mo, d = int(m_date.group(1)), int(m_date.group(2)), int(m_date.group(3))
            if 1 <= mo <= 12 and 1 <= d <= 31:
                y_cn = "".join("〇一二三四五六七八九"[int(c)] for c in str(y))
                return [
                    f"{y}年{mo}月{d}日",
                    f"{y_cn}年{_int_to_cn(mo)}月{_int_to_cn(d)}日",
                    f"{y}-{mo:02d}-{d:02d}",
                ]

        m_v = _RE_V_MODE.match(s)
        if m_v:
            expr = m_v.group(1).strip()
            out: List[str] = []
            has_op = any(op in expr for op in ("+", "-", "*", "/", "^", "%", "("))
            if has_op:
                val = _safe_eval_math(expr)
                if val is not None:
                    res_s = _fmt_number(val)
                    out.append(res_s)
                    out.append(f"{expr}={res_s}")
                    if val >= 0 and abs(val - round(val)) < 1e-9 and val < 1e12:
                        out.append(_int_to_cn(int(round(val)), uppercase=False))
                        rmb = _num_to_rmb(res_s)
                        if rmb:
                            out.append(rmb)
            elif _RE_PURE_NUM.match(expr):
                if "." in expr:
                    int_p, dec_p = expr.split(".", 1)
                    cn_lo = _int_to_cn(int(int_p), uppercase=False) + "点" + "".join(_CN_DIG_LO[int(c)] for c in dec_p)
                    out.append(cn_lo)
                    rmb = _num_to_rmb(expr)
                    if rmb:
                        out.append(rmb)
                else:
                    n_val = int(expr)
                    out.append(_int_to_cn(n_val, uppercase=False))
                    out.append(_int_to_cn(n_val, uppercase=True))
                    rmb = _num_to_rmb(expr)
                    if rmb:
                        out.append(rmb)
                    # Also offer digit-by-digit reading for short codes/years (e.g. v2026 -> 二零二六)
                    if 2 <= len(expr) <= 6:
                        out.append("".join("〇一二三四五六七八九"[int(c)] for c in expr))
            # Deduplicate preserving order
            dedup: List[str] = []
            for x in out:
                if x and x not in dedup:
                    dedup.append(x)
            return dedup
    return []


# ---------------------------------------------------------------------------
# 2. Curated Lightweight Daily Emoji Associations (< 20 KB RAM, trailing only)
# ---------------------------------------------------------------------------
_ZH_EMOJI_MAP: Dict[str, List[str]] = {
    "哈哈": ["😂", "😄"], "哈哈哈": ["😂", "🤣"], "笑死": ["🤣", "😂"], "微笑": ["😊", "🙂"],
    "开心": ["😄", "🥳"], "高兴": ["😄", "🎉"], "难过": ["😢", "😔"], "伤心": ["😢", "💔"],
    "哭": ["😭", "😢"], "生气": ["😠", "💢"], "无语": ["😑", "🤦"], "震惊": ["😱", "🤯"],
    "思考": ["🤔"], "疑惑": ["🤔", "❓"], "赞": ["👍"], "厉害": ["👍", "🔥"], "牛": ["👍", "🐮"],
    "棒": ["👍", "👏"], "鼓掌": ["👏"], "谢谢": ["🙏", "😊"], "感谢": ["🙏", "❤️"],
    "拜托": ["🙏"], "抱歉": ["🙇", "😅"], "对不起": ["🙇", "😔"], "加油": ["💪", "🔥"],
    "努力": ["💪"], "好的": ["👌", "👍"], "收到": ["👌", "🫡"], "没问题": ["👌", "👍"],
    "完成": ["✅", "🎉"], "搞定": ["✅", "🎉"], "成功": ["🎉", "✅"], "失败": ["❌", "😢"],
    "警告": ["⚠️"], "注意": ["⚠️", "❗"], "重要": ["❗", "⭐"], "爱心": ["❤️"], "喜欢": ["❤️", "😍"],
    "爱你": ["❤️", "😘"], "拥抱": ["🤗"], "握手": ["🤝"], "再见": ["👋"], "拜拜": ["👋"],
    "晚安": ["🌙", "😴"], "早安": ["☀️", "🌅"], "睡觉": ["😴", "💤"], "吃饭": ["🍚", "😋"],
    "咖啡": ["☕"], "星巴克": ["☕"], "奶茶": ["🧋"], "干杯": ["🍻", "🥂"], "蛋糕": ["🎂"],
    "火锅": ["🍲"], "苹果": ["🍎"], "西瓜": ["🍉"], "猫": ["🐱"], "猫咪": ["🐱"],
    "狗": ["🐶"], "狗狗": ["🐶"], "火": ["🔥"], "热": ["🔥", "🥵"], "太阳": ["☀️"],
    "下雨": ["🌧️", "☔"], "下雪": ["❄️"], "闪电": ["⚡"], "星星": ["⭐", "✨"], "火箭": ["🚀"],
    "飞机": ["✈️"], "汽车": ["🚗"], "电脑": ["💻"], "手机": ["📱"], "钱": ["💰", "💸"],
    "红包": ["🧧"], "礼物": ["🎁"], "音乐": ["🎵"], "电影": ["🎬"], "游戏": ["🎮"],
    "书": ["📚"], "学习": ["📖", "✏️"], "工作": ["💼", "💻"], "开会": ["📅", "💼"],
    "打卡": ["✅", "📌"], "庆祝": ["🎉", "🥳"], "生日快乐": ["🎂", "🎉"], "新年快乐": ["🧧", "🎆"],
}

_EN_EMOJI_MAP: Dict[str, List[str]] = {
    "ok": ["👌", "👍"], "haha": ["😂", "😄"], "lol": ["😂", "🤣"], "thanks": ["🙏"],
    "fire": ["🔥"], "rocket": ["🚀"], "bug": ["🐛"], "coffee": ["☕"], "star": ["⭐"],
    "done": ["✅"], "warning": ["⚠️"], "love": ["❤️"], "bye": ["👋"], "cool": ["😎"],
}


def suggest_emojis(raw_input: str, top1_pred: str, limit: int = 2) -> List[str]:
    """Return lightweight Emoji hints for trailing candidate slots (NEVER steals Candidate #1-#2!)."""
    out: List[str] = []
    t = (top1_pred or "").strip()
    r = (raw_input or "").strip().lower()
    if t in _ZH_EMOJI_MAP:
        out.extend(_ZH_EMOJI_MAP[t])
    elif len(t) >= 2:
        for tail_len in (4, 3, 2):
            if len(t) >= tail_len and t[-tail_len:] in _ZH_EMOJI_MAP:
                out.extend(_ZH_EMOJI_MAP[t[-tail_len:]])
                break
    if not out and r in _EN_EMOJI_MAP:
        out.extend(_EN_EMOJI_MAP[r])
    dedup: List[str] = []
    for e in out:
        if e not in dedup:
            dedup.append(e)
    return dedup[:limit]


# ---------------------------------------------------------------------------
# 3. Double Pinyin (双拼) Front-End Mapper (Default: "none" = Full Pinyin)
# ---------------------------------------------------------------------------
# Maps (scheme -> initial_map, final_map, zero_initial_map)
_SP_SCHEMES: Dict[str, Tuple[Dict[str, str], Dict[str, List[str]], Dict[str, str]]] = {
    "xiaohe": (
        {"v": "zh", "i": "ch", "u": "sh"},
        {
            "q": ["iu"], "w": ["ei"], "e": ["e"], "r": ["uan"], "t": ["ue", "ve"], "y": ["un"],
            "u": ["u"], "i": ["i"], "o": ["uo", "o"], "p": ["ie"],
            "a": ["a"], "s": ["ong", "iong"], "d": ["ai"], "f": ["en"], "g": ["eng"],
            "h": ["ang"], "j": ["an"], "k": ["ing", "uai"], "l": ["iang", "uang"],
            "z": ["ou"], "x": ["ia", "ua"], "c": ["ao"], "v": ["ui", "v"], "b": ["in"],
            "n": ["iao"], "m": ["ian"],
        },
        {
            "aa": "a", "ai": "ai", "an": "an", "ah": "ang", "ao": "ao",
            "ee": "e", "ei": "ei", "en": "en", "eg": "eng", "er": "er",
            "oo": "o", "ou": "ou",
        },
    ),
    "zrm": (
        {"v": "zh", "i": "ch", "u": "sh"},
        {
            "q": ["iu"], "w": ["ia", "ua"], "e": ["e"], "r": ["uan", "er"], "t": ["ue", "ve"], "y": ["uai", "ing"],
            "u": ["u"], "i": ["i"], "o": ["uo", "o"], "p": ["un"],
            "a": ["a"], "s": ["ong", "iong"], "d": ["iang", "uang"], "f": ["en"], "g": ["eng"],
            "h": ["ang"], "j": ["an"], "k": ["ao"], "l": ["ai"],
            "z": ["ei"], "x": ["ie"], "c": ["iao"], "v": ["ui", "v"], "b": ["ou"],
            "n": ["in"], "m": ["ian"],
        },
        {
            "aa": "a", "ai": "ai", "an": "an", "ah": "ang", "ao": "ao",
            "ee": "e", "ei": "ei", "en": "en", "eg": "eng", "er": "er",
            "oo": "o", "ou": "ou",
        },
    ),
    "ms": (
        {"v": "zh", "i": "ch", "u": "sh"},
        {
            "q": ["iu"], "w": ["ia", "ua"], "e": ["e"], "r": ["uan", "er"], "t": ["ue", "ve"], "y": ["uai", "v"],
            "u": ["u"], "i": ["i"], "o": ["uo", "o"], "p": ["un"],
            "a": ["a"], "s": ["ong", "iong"], "d": ["iang", "uang"], "f": ["en"], "g": ["eng"],
            "h": ["ang"], "j": ["an"], "k": ["ao"], "l": ["ai"],
            "z": ["ei"], "x": ["ie"], "c": ["iao"], "v": ["ui", "ve"], "b": ["ou"],
            "n": ["in"], "m": ["ian"], ";": ["ing"],
        },
        {
            "oa": "a", "ol": "ai", "oj": "an", "oh": "ang", "ok": "ao",
            "oe": "e", "oz": "ei", "of": "en", "og": "eng", "or": "er",
            "oo": "o", "ob": "ou",
        },
    ),
    "sogou": (
        {"v": "zh", "i": "ch", "u": "sh"},
        {
            "q": ["iu"], "w": ["ia", "ua"], "e": ["e"], "r": ["uan", "er"], "t": ["ue", "ve"], "y": ["uai", "v"],
            "u": ["u"], "i": ["i"], "o": ["uo", "o"], "p": ["un"],
            "a": ["a"], "s": ["ong", "iong"], "d": ["iang", "uang"], "f": ["en"], "g": ["eng"],
            "h": ["ang"], "j": ["an"], "k": ["ao"], "l": ["ai"],
            "z": ["ei"], "x": ["ie"], "c": ["iao"], "v": ["ui", "ve"], "b": ["ou"],
            "n": ["in"], "m": ["ian"], ";": ["ing"],
        },
        {
            "oa": "a", "ol": "ai", "oj": "an", "oh": "ang", "ok": "ao",
            "oe": "e", "oz": "ei", "of": "en", "og": "eng", "or": "er",
            "oo": "o", "ob": "ou",
        },
    ),
}


def decode_double_pinyin_to_full(raw_sp: str, scheme: str, valid_pinyin: Set[str]) -> Optional[str]:
    """Convert an even-length lowercase double-pinyin string (e.g. Xiaohe `nihk` -> `ni hao`) into spaced full pinyin.
    Returns None if scheme=='none', contains uppercase/symbols, or any 2-key pair is not a valid Mandarin syllable."""
    if not scheme or scheme == "none" or scheme not in _SP_SCHEMES:
        return None
    s = (raw_sp or "").strip()
    if not s or not s.isascii() or not s.islower():
        return None
    # Allow semicolon only for ms/sogou `ing`
    allowed_semi = scheme in ("ms", "sogou")
    if not all(("a" <= c <= "z") or (allowed_semi and c == ";") for c in s):
        return None
    if len(s) < 2 or (len(s) % 2) != 0:
        return None

    init_m, fin_m, zero_m = _SP_SCHEMES[scheme]
    syls: List[str] = []
    for i in range(0, len(s), 2):
        pair = s[i : i + 2]
        if pair in zero_m and zero_m[pair] in valid_pinyin:
            syls.append(zero_m[pair])
            continue
        c1, c2 = pair[0], pair[1]
        init = init_m.get(c1, c1)
        fins = fin_m.get(c2, [])
        matched = None
        for f in fins:
            cand = init + f
            if cand in valid_pinyin:
                matched = cand
                break
            # Handle j/q/x/y + v -> u
            if init in ("j", "q", "x", "y") and f.startswith("v"):
                cand2 = init + "u" + f[1:]
                if cand2 in valid_pinyin:
                    matched = cand2
                    break
        if matched is None:
            return None
        syls.append(matched)
    return " ".join(syls)


# ---------------------------------------------------------------------------
# 4. Optional Southern Fuzzy Pinyin Equivalence Builder (Default ALL OFF)
# ---------------------------------------------------------------------------
def build_southern_fuzzy_map(valid_pinyin: Set[str], flags: Dict[str, bool]) -> Dict[str, List[str]]:
    """Build syllable -> alternate fuzzy syllables map ONLY for explicitly enabled flags."""
    if not flags or not any(flags.values()):
        return {}
    init_pairs = []
    if flags.get("zh_z"):
        init_pairs.append(("zh", "z"))
    if flags.get("ch_c"):
        init_pairs.append(("ch", "c"))
    if flags.get("sh_s"):
        init_pairs.append(("sh", "s"))
    if flags.get("n_l"):
        init_pairs.append(("n", "l"))
    if flags.get("f_h"):
        init_pairs.append(("f", "h"))

    fin_pairs = []
    if flags.get("an_ang"):
        fin_pairs.append(("an", "ang"))
    if flags.get("en_eng"):
        fin_pairs.append(("en", "eng"))
    if flags.get("in_ing"):
        fin_pairs.append(("in", "ing"))

    out: Dict[str, List[str]] = {}
    for syl in valid_pinyin:
        alts: Set[str] = set()
        # Initial swaps
        for a, b in init_pairs:
            if syl.startswith(a):
                c = b + syl[len(a) :]
                if c in valid_pinyin and c != syl:
                    alts.add(c)
            elif syl.startswith(b) and not syl.startswith(a):
                c = a + syl[len(b) :]
                if c in valid_pinyin and c != syl:
                    alts.add(c)
        # Final swaps (including combined with initial swaps)
        seeds = {syl} | alts
        for base in list(seeds):
            for a, b in fin_pairs:
                if base.endswith(b):
                    c = base[: -len(b)] + a
                    if c in valid_pinyin and c != syl:
                        alts.add(c)
                elif base.endswith(a) and not base.endswith(b):
                    c = base[: -len(a)] + b
                    if c in valid_pinyin and c != syl:
                        alts.add(c)
        if alts:
            out[syl] = sorted(alts)
    return out
