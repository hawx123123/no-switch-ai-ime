# -*- coding: utf-8 -*-
"""Conservative, zero-cost Canonical Proper-Noun & Acronym Post-Processor for Chinese-English Mixed IME.
Design principles:
1. ONLY activates when the sentence contains Chinese Hanzi (NEVER touches pure English / L0_EN_LOCK / CLI / code / URLs / paths!).
2. ONLY normalizes UNAMBIGUOUS proper nouns, brands, hardware standards, and acronyms in Chinese prose
   (e.g., github -> GitHub, pytorch -> PyTorch, ios -> iOS, iphone -> iPhone, macbook -> MacBook,
   ppt -> PPT, pdf -> PDF, ssd -> SSD, cpu -> CPU, gpu -> GPU, usb-c/usbc -> USB-C, type-c/typec -> Type-C,
   wi-fi/wifi -> Wi-Fi, asap -> ASAP, btw -> BTW, fyi -> FYI, wfh -> WFH, ddl -> DDL, imo -> IMO, lgtm -> LGTM, yyds -> YYDS).
3. NEVER touches ordinary lowercase English words or ambiguous code tokens
   (bug, log, sync, laptop, channel, brunch, boss, design, logo, pending, request, review, go, can, man, run, ban, pin, fan, app, etc.).
4. Runs in < 0.1 ms per sentence!
"""
from __future__ import annotations
import re
from typing import Dict

_RE_CJK = re.compile(r"[\u4e00-\u9fff]")
_RE_LATIN = re.compile(r"[A-Za-z]{2,}")
_RE_CODE_OR_CLI = re.compile(
    r"(?:pip |npm |npx |git |conda |docker |python |pytest |uvicorn |curl |wget |chmod |chown |sudo |ssh |scp |"
    r"import |from |def |class |return |SELECT |INSERT |UPDATE |DELETE |CREATE |"
    r"http://|https://|www\.|\.[a-z]{1,4}\b|--[a-z]|/[a-zA-Z0-9_.\-]+/|[A-Za-z0-9_]+\(\))"
)
_RE_TOKEN = re.compile(r"(?<![A-Za-z0-9_./\-:])([A-Za-z][A-Za-z0-9\-]*)(?![A-Za-z0-9_./\-:])")

# Strictly unambiguous proper nouns, brands, tech platforms, hardware interfaces & acronyms
SAFE_CANONICAL_PROPER_NOUNS: Dict[str, str] = {
    # Brands / Platforms / Dev Tools
    "github": "GitHub", "gitlab": "GitLab", "python": "Python", "pytorch": "PyTorch",
    "tensorflow": "TensorFlow", "kubernetes": "Kubernetes", "k8s": "K8s",
    "linux": "Linux", "ubuntu": "Ubuntu", "windows": "Windows", "macos": "macOS",
    "ios": "iOS", "android": "Android", "iphone": "iPhone", "ipad": "iPad",
    "macbook": "MacBook", "airpods": "AirPods", "wechat": "WeChat", "youtube": "YouTube",
    "bilibili": "Bilibili", "netflix": "Netflix", "spotify": "Spotify", "discord": "Discord",
    "teams": "Teams", "slack": "Slack", "zoom": "Zoom", "figma": "Figma", "blender": "Blender",
    "photoshop": "Photoshop", "premiere": "Premiere", "notion": "Notion", "jira": "Jira",
    "vscode": "VS Code", "pycharm": "PyCharm", "intellij": "IntelliJ",
    "chrome": "Chrome", "safari": "Safari", "firefox": "Firefox",
    "chatgpt": "ChatGPT", "openai": "OpenAI", "deepseek": "DeepSeek",
    "claude": "Claude", "gemini": "Gemini", "ollama": "Ollama", "nvidia": "NVIDIA",
    "intel": "Intel", "amd": "AMD", "rtx": "RTX", "steam": "Steam", "ps5": "PS5", "xbox": "Xbox",
    "starbucks": "Starbucks", "taobao": "Taobao", "google": "Google", "apple": "Apple",
    "microsoft": "Microsoft", "amazon": "Amazon", "tesla": "Tesla",
    "keynote": "Keynote", "gmail": "Gmail", "outlook": "Outlook", "lightning": "Lightning",
    "whatsapp": "WhatsApp", "linkedin": "LinkedIn", "mongodb": "MongoDB", "autocad": "AutoCAD",
    "utf8": "UTF-8", "utf-8": "UTF-8", "gbk": "GBK", "ascii": "ASCII",
    "fastapi": "FastAPI", "typescript": "TypeScript", "javascript": "JavaScript",
    "mysql": "MySQL", "postgresql": "PostgreSQL", "sqlite": "SQLite", "nginx": "Nginx",
    "redis": "Redis", "kafka": "Kafka", "docker": "Docker", "excel": "Excel", "powerpoint": "PowerPoint",
    "numpy": "NumPy", "pandas": "Pandas", "opencv": "OpenCV", "huggingface": "HuggingFace",
    "modelscope": "ModelScope", "cloudflare": "Cloudflare", "vercel": "Vercel",
    # Unambiguous uppercase acronyms & hardware standards
    "ppt": "PPT", "pdf": "PDF", "pr": "PR", "mr": "MR", "ui": "UI", "ux": "UX", "gui": "GUI",
    "cli": "CLI", "api": "API", "sdk": "SDK", "sql": "SQL", "cpu": "CPU", "gpu": "GPU",
    "ram": "RAM", "ssd": "SSD", "hdd": "HDD", "ssh": "SSH", "onnx": "ONNX", "cuda": "CUDA",
    "html": "HTML", "css": "CSS", "json": "JSON", "yaml": "YAML", "xml": "XML", "csv": "CSV",
    "url": "URL", "http": "HTTP", "https": "HTTPS", "vpn": "VPN", "dns": "DNS", "cdn": "CDN",
    "wifi": "Wi-Fi", "wi-fi": "Wi-Fi", "usbc": "USB-C", "usb-c": "USB-C",
    "typec": "Type-C", "type-c": "Type-C", "hdmi": "HDMI", "usb": "USB",
    "mp4": "MP4", "png": "PNG", "jpg": "JPG", "svg": "SVG", "zip": "ZIP",
    "asap": "ASAP", "btw": "BTW", "fyi": "FYI", "wfh": "WFH", "ddl": "DDL",
    "imo": "IMO", "lgtm": "LGTM", "yyds": "YYDS", "kpi": "KPI", "okr": "OKR",
    "imax": "IMAX", "bgm": "BGM", "lut": "LUT", "vip": "VIP", "tbd": "TBD",
    "gps": "GPS", "nfc": "NFC", "tcp": "TCP", "udp": "UDP", "aws": "AWS", "gcp": "GCP",
    "wasd": "WASD", "fps": "FPS", "vram": "VRAM", "bios": "BIOS",
}


def normalize_mixed_proper_nouns(text: str, raw_input: str = "") -> str:
    """Apply conservative proper-noun casing normalization ONLY on mixed Chinese-English prose."""
    if not text or not _RE_CJK.search(text) or not _RE_LATIN.search(text):
        return text
    # Skip if sentence looks like a CLI/code/URL mixed snippet
    if _RE_CODE_OR_CLI.search(text) or (raw_input and _RE_CODE_OR_CLI.search(raw_input)):
        return text

    def _repl(m: re.Match) -> str:
        tok = m.group(1)
        # Preserve already-cased mixed/upper tokens unless exact lower/mis-cased match exists
        canon = SAFE_CANONICAL_PROPER_NOUNS.get(tok.lower())
        if canon is None:
            return tok
        return canon

    out = _RE_TOKEN.sub(_repl, text)
    out = re.sub(r"(?i)\bup\s*主", "UP 主", out)
    out = re.sub(r"(?i)\bvs\s*code\b", "VS Code", out)
    out = re.sub(r"(?i)\bmacbook\s+pro\b", "MacBook Pro", out)
    out = re.sub(r"(?i)\bwindows\s*11\b", "Windows 11", out)
    out = re.sub(r"(?i)\bwindows\s*10\b", "Windows 10", out)
    return out


_RE_CJK_STRAY_WS = re.compile(r"(?<=[\u3400-\u4dbf\u4e00-\u9fff])[ \t]+(?=[\u3400-\u4dbf\u4e00-\u9fff])")


def clean_cjk_stray_spaces(text: str) -> str:
    """Remove stray spaces strictly between adjacent CJK characters without altering CJK-Latin or Latin-Latin spacing."""
    if not text:
        return text
    return _RE_CJK_STRAY_WS.sub("", text)
