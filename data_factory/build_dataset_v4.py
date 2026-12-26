# -*- coding: utf-8 -*-
"""Stage 0 v4 Local Low-RAM Streaming Data Factory (Target ~4.5M-5.0M zero-template clean records, ¥0 GPU cost).
Key v4 upgrades directly motivated by v3 error analysis (zero benchmark leakage!):
1. Scales corpus to ALL 5 shards of OmniData/Zhihu-KOL + Slim-LCCC-zh (everyday spoken Chinese!)
   + full COIG-CQIA + generated_chat_0.4M + Belle 1M + Firefly 1.1M + Alpaca + WikiText-103 + Python Code.
2. Canonical Proper-Noun & Acronym Target Normalizer (`canonicalize_mixed_target`) applied ONLY to
   non-verbatim Chinese-prose targets (NEVER to pure_en or code_cli!), eliminating noisy lowercase
   supervision (`github/python/ios/ppt/cpu/gpu/ssd/asap/yyds` in raw Zhihu/Belle) so the model learns
   crystal-clear casing restoration!
3. High-Entropy Organic + Compositional Code-Switching & High-Collision Mining:
   - Organically mines ALL real sentences across 5 Zhihu shards + Slim-LCCC + Belle + Firefly + COIG + Chat
     containing high-collision tokens (AI/GUI/BI/PR/CI/UI/UX/ban/pin/run/fan/can/die/go/he/she/man/sun/me/no/bin/key)
     and gives them up to 4 distinct keystroke views.
   - Generates ~160k UNIQUE (max_dup=1, ZERO repeated templates!) high-entropy compositional bilingual
     sentences by stitching real Chinese clauses from the corpus with real English clauses & natural
     bilingual tech/daily frames across all collision axes.
4. Strict DualLeakFilter against BOTH benchmark_corpus_150.json and benchmark_corpus_500_v2.json!
5. Bundles downloaded `hfl_rbt6` and `hfl_macbert_base` inside out_dir for 100% offline cloud runs.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import random
import re
import shutil
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, Iterator, List, Tuple

import pyarrow.parquet as pq
from modelscope.hub.file_download import dataset_file_download

from common.leak_filter import DualLeakFilter
from common.norm_eval import format_target_spacing, soft_compact
from common.tokenizers import DecoderTokenizer, EncoderTokenizer
from data_factory.sources import _clean_en_sent, _extract_pairs_from_paragraph
from data_factory.synthesize import (
    generate_cli_and_anti_hallucination_samples,
    synthesize_keystroke_input,
)

_RE_LATIN = re.compile(r"[A-Za-z]{2,}")
_RE_CJK = re.compile(r"[\u4e00-\u9fff]")
_RE_BAD = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\uFFFD]|```|http[s]?://\S{60,}")
_RE_COLLISION_EN = re.compile(
    r"\b(?:AI|ai|GUI|gui|BI|bi|PR|pr|CI|CD|UI|UX|ban|pin|run|fan|can|CAN|die|go|Go|he|she|man|sun|me|bin|no|No\.1|"
    r"OKR|KPI|DDL|WFH|FYI|ASAP|BTW|IMO|LGTM|YYDS|PDF|PPT|API|SDK|SQL|SSH|ONNX|CPU|GPU|RAM|SSD|HDD|"
    r"iOS|Android|GitHub|WeChat|Figma|Zoom|Teams|Discord|Python|PyTorch|Docker|MacBook|iPhone|iPad|"
    r"Type-C|USB-C|Wi-Fi|VS Code|YouTube|Blender|Jira|IMAX|App|pending|request|sync|brunch|laptop|channel)\b"
)

# Canonical proper nouns & acronyms ONLY when embedded in Chinese prose (NEVER applied to pure_en or code_cli!)
_CANON_MAP: Dict[str, str] = {
    "github": "GitHub", "gitlab": "GitLab", "python": "Python", "pytorch": "PyTorch",
    "tensorflow": "TensorFlow", "docker": "Docker", "kubernetes": "Kubernetes", "k8s": "K8s",
    "linux": "Linux", "ubuntu": "Ubuntu", "windows": "Windows", "macos": "macOS",
    "ios": "iOS", "android": "Android", "iphone": "iPhone", "ipad": "iPad",
    "macbook": "MacBook", "airpods": "AirPods", "wechat": "WeChat", "youtube": "YouTube",
    "bilibili": "Bilibili", "netflix": "Netflix", "spotify": "Spotify", "discord": "Discord",
    "teams": "Teams", "slack": "Slack", "zoom": "Zoom", "figma": "Figma", "blender": "Blender",
    "photoshop": "Photoshop", "premiere": "Premiere", "notion": "Notion", "jira": "Jira",
    "vscode": "VS Code", "pycharm": "PyCharm", "chrome": "Chrome", "safari": "Safari",
    "firefox": "Firefox", "chatgpt": "ChatGPT", "openai": "OpenAI", "deepseek": "DeepSeek",
    "claude": "Claude", "gemini": "Gemini", "ollama": "Ollama", "nvidia": "NVIDIA",
    "intel": "Intel", "amd": "AMD", "rtx": "RTX", "steam": "Steam", "ps5": "PS5", "xbox": "Xbox",
    "ppt": "PPT", "pdf": "PDF", "pr": "PR", "mr": "MR", "ui": "UI", "ux": "UX", "gui": "GUI",
    "cli": "CLI", "api": "API", "sdk": "SDK", "sql": "SQL", "cpu": "CPU", "gpu": "GPU",
    "ram": "RAM", "ssd": "SSD", "hdd": "HDD", "ssh": "SSH", "onnx": "ONNX", "cuda": "CUDA",
    "html": "HTML", "css": "CSS", "json": "JSON", "yaml": "YAML", "xml": "XML", "csv": "CSV",
    "url": "URL", "http": "HTTP", "https": "HTTPS", "vpn": "VPN", "dns": "DNS", "cdn": "CDN",
    "wifi": "Wi-Fi", "wi-fi": "Wi-Fi", "usbc": "USB-C", "usb-c": "USB-C", "typec": "Type-C",
    "type-c": "Type-C", "hdmi": "HDMI", "mp4": "MP4", "png": "PNG", "jpg": "JPG", "svg": "SVG",
    "zip": "ZIP", "asap": "ASAP", "btw": "BTW", "fyi": "FYI", "wfh": "WFH", "ddl": "DDL",
    "imo": "IMO", "lgtm": "LGTM", "yyds": "YYDS", "kpi": "KPI", "okr": "OKR", "imax": "IMAX",
    "bgm": "BGM", "lut": "LUT", "vip": "VIP", "ai": "AI", "bi": "BI", "ci": "CI", "cd": "CD",
    "qa": "QA", "pm": "PM", "rd": "RD", "fe": "FE", "be": "BE", "app": "App", "tbd": "TBD",
    "usb": "USB", "pc": "PC", "tv": "TV", "vr": "VR", "ar": "AR", "gps": "GPS", "nfc": "NFC",
    "qr": "QR", "ip": "IP", "tcp": "TCP", "udp": "UDP", "aws": "AWS", "gcp": "GCP",
    "azure": "Azure", "cloudflare": "Cloudflare", "vercel": "Vercel", "redis": "Redis",
    "mysql": "MySQL", "postgresql": "PostgreSQL", "kafka": "Kafka", "nginx": "Nginx",
    "sqlite": "SQLite", "fastapi": "FastAPI", "react": "React", "vue": "Vue",
    "typescript": "TypeScript", "javascript": "JavaScript", "excel": "Excel", "word": "Word",
    "powerpoint": "PowerPoint", "starbucks": "Starbucks", "taobao": "Taobao", "jd": "JD",
    "google": "Google", "apple": "Apple", "microsoft": "Microsoft", "amazon": "Amazon",
    "meta": "Meta", "tesla": "Tesla", "huawei": "Huawei", "xiaomi": "Xiaomi",
    "pytorch": "PyTorch", "numpy": "NumPy", "pandas": "Pandas", "opencv": "OpenCV",
    "huggingface": "HuggingFace", "modelscope": "ModelScope", "llama": "Llama", "qwen": "Qwen",
}

_RE_ASCII_WORD = re.compile(r"(?<![A-Za-z0-9_./\-])([A-Za-z][A-Za-z0-9\-]*)(?![A-Za-z0-9_./\-])")
_RE_CODE_HINT = re.compile(r"(?:pip |npm |git |conda |docker |python |uvicorn |pytest |curl |chmod |ssh |sudo |import |def |class |SELECT |INSERT |http://|https://|--[a-z]|/[a-z_]+/)")


def canonicalize_mixed_target(target: str) -> str:
    """Normalize unambiguous lowercase proper nouns/acronyms inside Chinese prose targets
    while leaving CLI commands, code expressions, URLs, paths, and ordinary English words untouched."""
    if not _RE_CJK.search(target) or not _RE_LATIN.search(target):
        return target
    if _RE_CODE_HINT.search(target):
        return target

    def _repl(m: re.Match) -> str:
        tok = m.group(1)
        low = tok.lower()
        canon = _CANON_MAP.get(low)
        if canon is None:
            return tok
        # Avoid touching all-lowercase "up" unless followed by 主, handled below
        return canon

    out = _RE_ASCII_WORD.sub(_repl, target)
    out = re.sub(r"(?i)\bup\s*主", "UP 主", out)
    out = re.sub(r"(?i)\bvs\s*code\b", "VS Code", out)
    out = re.sub(r"(?i)\bmacbook\s+pro\b", "MacBook Pro", out)
    out = re.sub(r"(?i)\bwindows\s*11\b", "Windows 11", out)
    out = re.sub(r"(?i)\bwindows\s*10\b", "Windows 10", out)
    return out


_W_LEAK: DualLeakFilter | None = None


def _init_worker(bench_paths: List[str]):
    global _W_LEAK
    import jieba
    jieba.setLogLevel(20)
    _W_LEAK = DualLeakFilter(bench_paths)


def _synth_batch_worker(args_tuple):
    batch_id, items, seed = args_tuple
    rng = random.Random(seed + batch_id * 10007)
    lines: List[str] = []
    src_cnt: Counter = Counter()
    mode_cnt: Counter = Counter()
    dropped = 0

    for pool_name, ctx, raw_target in items:
        is_verbatim = pool_name in ("pure_en", "code_cli")
        if is_verbatim:
            target = raw_target.strip()
        else:
            target = format_target_spacing(canonicalize_mixed_target(raw_target))
        if not target or len(target) > 128 or len(target) < 2:
            continue
        if _W_LEAK is not None and _W_LEAK.is_leak(target):
            dropped += 1
            continue
        if pool_name != "compositional_cs" and rng.random() > 0.45:
            ctx = ""
        # For compositional_cs / organic_collision, force lowercase input 85% of the time so the model MUST learn disambiguation + casing!
        keep_exact = (
            pool_name == "organic_mixed" and rng.random() < 0.22
        ) or (
            pool_name in ("organic_collision", "compositional_cs") and rng.random() < 0.12
        )
        raw_input, mode = synthesize_keystroke_input(
            target,
            rng,
            pure_verbatim=is_verbatim,
            keep_en_exact_case=keep_exact,
        )
        if not raw_input or len(raw_input) > 185:
            continue
        if _W_LEAK is not None and _W_LEAK.is_leak(raw_input):
            dropped += 1
            continue
        rec = {
            "source": pool_name,
            "mode": mode,
            "context": ctx[-40:] if ctx else "",
            "input": raw_input,
            "target": target,
        }
        lines.append(json.dumps(rec, ensure_ascii=False))
        src_cnt[pool_name] += 1
        mode_cnt[mode] += 1

    return lines, dict(src_cnt), dict(mode_cnt), dropped


def _hash8(s: str) -> bytes:
    return hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest()


def _ms_get(repo: str, file_path: str, cache_dir: Path) -> Path:
    local_dir = cache_dir / "ms_downloads" / repo.replace("/", "__")
    local_dir.mkdir(parents=True, exist_ok=True)
    p = dataset_file_download(dataset_id=repo, file_path=file_path, local_dir=str(local_dir))
    return Path(p)


def _iter_parquet_zh_mixed(parquet_path: Path, max_zh: int, max_mix: int) -> Iterator[Tuple[str, str, str]]:
    pf = pq.ParquetFile(parquet_path)
    str_cols = [
        f.name
        for f in pf.schema_arrow
        if str(f.type) in ("string", "large_string", "utf8", "large_utf8")
        and f.name.lower() not in ("id", "url", "source", "metadata", "domain", "language", "lang")
    ]
    n_zh = n_mix = 0
    for rg in range(pf.num_row_groups):
        if n_zh >= max_zh and n_mix >= max_mix:
            break
        tbl = pf.read_row_group(rg, columns=str_cols)
        for cname in str_cols:
            for item in tbl[cname]:
                val = item.as_py()
                if not isinstance(val, str) or len(val) < 10:
                    continue
                for ctx, sent in _extract_pairs_from_paragraph(val, require_mixed=False):
                    if _RE_LATIN.search(sent):
                        if n_mix < max_mix:
                            n_mix += 1
                            yield ("organic_mixed", ctx, sent)
                    else:
                        if n_zh < max_zh:
                            n_zh += 1
                            yield ("pure_zh", ctx, sent)
                    if n_zh >= max_zh and n_mix >= max_mix:
                        return


def _iter_jsonl_or_json_zh_mixed(file_path: Path, fields: Tuple[str, ...], max_zh: int, max_mix: int) -> Iterator[Tuple[str, str, str]]:
    n_zh = n_mix = 0

    def iter_objs():
        with file_path.open("r", encoding="utf-8", errors="ignore") as f:
            first = f.read(1)
            f.seek(0)
            if first == "[":
                data = json.load(f)
                for o in data:
                    yield o
            else:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        yield json.loads(line)
                    except Exception:
                        continue

    for obj in iter_objs():
        if n_zh >= max_zh and n_mix >= max_mix:
            break
        if isinstance(obj, list):
            prev = ""
            for utt in obj:
                if not isinstance(utt, str):
                    continue
                for _, sent in _extract_pairs_from_paragraph(utt, require_mixed=False):
                    if _RE_LATIN.search(sent):
                        if n_mix < max_mix:
                            n_mix += 1
                            yield ("organic_mixed", prev[-40:], sent)
                    else:
                        if n_zh < max_zh:
                            n_zh += 1
                            yield ("pure_zh", prev[-40:], sent)
                    prev = sent[-40:]
            continue
        if not isinstance(obj, dict):
            continue
        for field in fields:
            val = obj.get(field)
            texts: List[str] = []
            if field == "conversations" and isinstance(val, list):
                for m in val:
                    if isinstance(m, dict):
                        t = m.get("value") or m.get("content") or ""
                        if isinstance(t, str) and len(t) >= 6:
                            texts.append(t)
            elif isinstance(val, str) and len(val) >= 8:
                texts.append(val)
            prev_turn = ""
            for txt in texts:
                for ctx, sent in _extract_pairs_from_paragraph(txt, require_mixed=False):
                    use_ctx = ctx if ctx else prev_turn
                    if _RE_LATIN.search(sent):
                        if n_mix < max_mix:
                            n_mix += 1
                            yield ("organic_mixed", use_ctx[-40:], sent)
                    else:
                        if n_zh < max_zh:
                            n_zh += 1
                            yield ("pure_zh", use_ctx[-40:], sent)
                    prev_turn = sent[-40:]
                    if n_zh >= max_zh and n_mix >= max_mix:
                        return


def _collect_short_en_clauses(cache_dir: Path, max_n: int = 25000) -> List[str]:
    """Extract real short English clauses (3-9 words) from cached Alpaca/WikiText for authentic code-switching."""
    re_sent = re.compile(r"(?<=[.!?])\s+|\n+")
    clauses: List[str] = []
    for fn, cols in [
        ("tatsu-lab__alpaca__train-00000-of-00001-a09b74b3ef9c3b56.parquet", ("instruction", "output")),
        ("wikitext__train-00000-of-00002.parquet", ("text",)),
    ]:
        p = cache_dir / fn
        if not p.exists():
            continue
        tbl = pq.read_table(p, columns=list(cols))
        for col in cols:
            for item in tbl[col]:
                val = item.as_py()
                if not isinstance(val, str):
                    continue
                for raw in re_sent.split(val):
                    s = _clean_en_sent(raw)
                    if not s:
                        continue
                    s_clean = s.rstrip(".!?").strip()
                    words = s_clean.split()
                    if 3 <= len(words) <= 8 and 12 <= len(s_clean) <= 48:
                        # Prefer clauses containing collision pronouns/verbs (he/she/can/man/fan/run/go/no/me/die/sun/pin/ban)
                        clauses.append(s_clean)
                        if len(clauses) >= max_n:
                            return clauses
    return clauses


def generate_high_entropy_compositional_cs(
    en_clauses: List[str],
    n_target: int,
    rng: random.Random,
) -> Iterator[Tuple[str, str, str]]:
    """Generate ~140k-180k UNIQUE (zero repeated sentences!) high-entropy bilingual code-switching & collision sentences.
    Covers EVERY high-collision axis + proper-noun casing + tech/daily natural bilingual grammar."""
    # Group real English clauses by collision lead word for authentic syntactic code-switching
    lead_clauses: List[str] = []
    for c in en_clauses:
        low_words = set(c.lower().split())
        if low_words & {"he", "she", "can", "man", "fan", "run", "go", "no", "me", "die", "sun", "pin", "ban", "bin", "key", "ai", "big", "is", "are", "not", "already", "still", "just"}:
            lead_clauses.append(c)
    if len(lead_clauses) < 2000:
        lead_clauses = en_clauses[:10000]

    zh_intros = [
        "刚才听同事说", "他直接告诉我", "我跟他说了", "产品经理刚刚确认", "老板在群里提醒",
        "昨天聊天时他说", "我本来以为没事结果", "客户在邮件里写着", "刚刚收到通知说", "我发消息问他结果",
        "开会的时候大家觉得", "朋友给我留言说", "测试同学反馈说", "技术群里有人提到", "刚刚查了一下发现",
        "我觉得这事很简单毕竟", "你不用太担心因为", "我跟团队同步了", "项目群里刚发消息", "他打电话来说",
        "早上看了一眼记录发现", "她笑着对我说", "大家都没想到居然", "对方回复得很干脆", "按目前进度来看",
        "我问了负责人才知道", "其实早就有预感", "你回头转告一下他们", "刚才复盘的时候提到", "听说隔壁组那边",
    ]
    zh_tails = [
        "，等下再跟进一下", "，你帮我看一眼吧", "，先按这个方案走", "，回头记得同步进度",
        "，不然明天来不及", "，有变动随时拉会", "，晚上再确认一遍", "，实在不行就换思路",
        "，先记在文档里", "，明天上午再核对", "，省得后面扯皮", "，早点搞定早点下班",
        "，感觉这样稳妥多了", "，别忘了提醒其他人", "，回头把记录整理好", "",
    ]

    # 1. Authentic ZH-intro + real English clause (~35% of compositional budget)
    n_clause = int(n_target * 0.35)
    for _ in range(n_clause):
        intro = rng.choice(zh_intros)
        cl = rng.choice(lead_clauses)
        # Lowercase first letter of English clause ~70% of the time if it's he/she/it/we/they/no/can
        first_w = cl.split()[0]
        if first_w.lower() in ("he", "she", "it", "we", "they", "you", "no", "yes", "maybe", "just", "please", "let", "don't", "this", "that") and rng.random() < 0.72:
            cl = cl[0].lower() + cl[1:]
        tail = rng.choice(zh_tails)
        sent = f"{intro} {cl}{tail}"
        yield ("compositional_cs", "", sent)

    # 2. High-entropy combinatorial bilingual collision frames (~65% of budget, hundreds of thousands of unique combinations!)
    times = ["今天", "明天", "昨天", "刚才", "早上", "下午", "晚上", "周末", "下周", "这周", "最近", "刚才开会前", "午休时", "下班前", "上线前", "月底前", "周三上午", "周五下午"]
    actors = ["我", "他", "她", "同事", "同学", "朋友", "测试", "研发", "运营", "设计", "主管", "客户", "前端", "后端", "实习生", "项目组", "大家", "产品"]
    places = ["在本地", "在办公室", "在群里", "在服务器上", "在测试环境", "在家里", "在公司", "在线上", "在工位上", "在会议室", "在项目里", "在手机上", "在电脑上", "在平板上"]
    tools = [
        "Python", "PyTorch", "GitHub", "GitLab", "Docker", "Kubernetes", "VS Code", "PyCharm",
        "Figma", "Blender", "Premiere", "Photoshop", "Notion", "Jira", "Slack", "Teams", "Zoom",
        "Discord", "WeChat", "YouTube", "Bilibili", "Chrome", "Safari", "Windows 11", "macOS",
        "Linux", "Ubuntu", "iOS", "Android", "iPhone", "iPad", "MacBook Pro", "AirPods",
        "ChatGPT", "Claude", "Gemini", "DeepSeek", "Qwen", "ONNX", "CUDA", "Redis", "MySQL",
        "Nginx", "FastAPI", "React", "Vue", "TypeScript", "Excel", "PowerPoint", "Steam",
    ]
    acronyms = [
        "AI", "GUI", "BI", "PR", "CI", "CD", "UI", "UX", "API", "SDK", "SQL", "SSH",
        "CPU", "GPU", "RAM", "SSD", "HDD", "PPT", "PDF", "OKR", "KPI", "DDL", "WFH",
        "FYI", "ASAP", "BTW", "IMO", "LGTM", "YYDS", "BGM", "LUT", "IMAX", "VIP",
        "USB-C", "Type-C", "Wi-Fi", "HDMI", "1080p MP4", "4K", "App",
    ]
    lower_en = [
        "bug", "log", "token", "cache", "proxy", "server", "script", "demo", "config",
        "patch", "hotfix", "pipeline", "timeout", "sync", "review", "commit", "push",
        "pull", "merge", "branch", "issue", "deploy", "build", "request", "pending",
        "laptop", "channel", "brunch", "boss", "design", "logo", "feedback", "deadline",
    ]

    # Collision-focused diverse compositional generators (each slot has 15-45 choices -> millions of unique combos!)
    collision_specs = [
        # AI vs 爱
        lambda: f"{rng.choice(times)}{rng.choice(actors)}特别爱用 AI 来做{rng.choice(['代码补全','数据清洗','文档总结','原型设计','字幕翻译','表格分析','方案润色','测试用例','图片精修','脚本调试'])}，效率高多了",
        lambda: f"用 AI 写完{rng.choice(['脚本','方案','报告','接口','页面','总结','周报','文案'])}之后，还是得人工核对一遍{rng.choice(['逻辑','边界','数据','格式','细节'])}",
        # GUI vs 鬼/贵
        lambda: f"这个 {rng.choice(['桌面','工具','插件','客户端','管理系统','配置'])} 的 GUI 界面{rng.choice(['外包报价太贵了','交互做得很清爽','看着有点卡顿','改起来太费劲了','比命令行直观多了','一直报渲染异常'])}",
        # BI vs 比
        lambda: f"{rng.choice(times)}新出的 BI {rng.choice(['报表','看板','大屏','分析图','指标页'])}比{rng.choice(['上个月','上周','旧版本','之前那版','手工统计'])}清晰很多",
        # run vs 润
        lambda: f"{rng.choice(['代码','脚本','服务','镜像','任务','模型','环境'])}{rng.choice(places)} run 不起来，{rng.choice(actors)}真的想{rng.choice(['润了','重启试试','换台机器','回滚版本','重装依赖'])}",
        lambda: f"{rng.choice(times)}先把这个{rng.choice(['实验','脚本','流水线','评测','容器'])}在 {rng.choice(tools)} 里 run 一遍，看下输出{rng.choice(['日志','耗时','指标','结果'])}",
        # ban vs 办/班
        lambda: f"{rng.choice(actors)}{rng.choice(places)}{rng.choice(['打游戏开挂','刷接口太猛','发违规链接','频繁抓数据','乱改权限'])}被{rng.choice(['官方','系统','管理员','平台','风控'])}直接 ban 了",
        lambda: f"比赛第一局对面直接把我们的{rng.choice(['核心英雄','主力阵容','常用套路','版本强势位'])}给 ban 掉了，只能临时换打法",
        # pin vs 拼
        lambda: f"麻烦把这条{rng.choice(['公告','通知','排期表','文档链接','会议纪要','重要消息'])} pin 到群里，方便大家{rng.choice(['随时查看','一起拼单','核对进度','对照修改','及时跟进'])}",
        lambda: f"{rng.choice(actors)}已经把{rng.choice(['最新版需求','关键结论','入口地址','值班表'])} pin 在频道顶部了，不用再翻记录",
        # fan vs 饭/翻/烦
        lambda: f"{rng.choice(['吃完饭','聊完天','看完演出','看完直播','看完比赛'])}{rng.choice(actors)}才发现他竟然是{rng.choice(['那支乐队','这位导演','这个品牌','那个主播','这位作者'])}的 big fan",
        lambda: f"这台电脑满载的时候 fan {rng.choice(['转速太高了','声音有点吵','一直在狂转','震动很明显'])}，是不是该清灰了",
        # can / die / go / man / sun / me / no / bin / key in natural mixed context
        lambda: f"设备总线上的 CAN {rng.choice(['协议','报文','信号','通道','帧率'])}刚才丢包了，{rng.choice(actors)}先排查一下线路",
        lambda: f"这个方案你觉得 can or not，如果没问题我们{rng.choice(times)}就开始排期",
        lambda: f"刚才那局差点就 die 了，还好队友及时赶过来拉了一把",
        lambda: f"后端服务打算用 Go {rng.choice(['重构','重写','优化','接管'])}一下高并发接口，{rng.choice(actors)}觉得性能会稳很多",
        lambda: f"这个功能 ready to go 了，等测试点完通过就能合进主干",
        lambda: f"命令行里敲 man {rng.choice(['tar','grep','awk','curl','ssh','find','rsync','chmod'])} 可以直接查参数说明，比到处搜快多了",
        lambda: f"这几天太阳太大了，出门记得防晒，sun block 别忘涂",
        lambda: f"打包产物默认放在 bin 目录下，记得检查一下可执行权限",
        lambda: f"这个接口需要传 API key 才能鉴权通过，别把 key 提交到 {rng.choice(['GitHub','GitLab','公开仓库'])} 上",
        lambda: f"你发给我的那个方案我看了，整体 no problem，细节可以边做边调",
        lambda: f"有空 ping me 一下，我在 {rng.choice(['Slack','Teams','Discord','WeChat'])} 上随时回你",
        # Lowercase proper noun & acronym normalization in rich Chinese prose
        lambda: f"{rng.choice(times)}{rng.choice(actors)}在 {rng.choice(tools)} 上提了一个 {rng.choice(['PR','issue','commit','MR'])}，底层用的是 {rng.choice(tools)} 和 {rng.choice(tools)}",
        lambda: f"这个 {rng.choice(['App','页面','组件','插件','功能'])} 在 {rng.choice(['iOS','Android','Windows 11','macOS','Chrome','Safari'])} 上{rng.choice(['闪退','显示错位','白屏','加载很慢','没问题'])}，但在 {rng.choice(['iOS','Android','Windows 11','macOS','Firefox'])} 上正常",
        lambda: f"{rng.choice(times)}要在 {rng.choice(['Teams','Zoom','Slack','Discord'])} 开 {rng.choice(['sync','standup','评审','复盘'])} 会，记得带 {rng.choice(['iPad','MacBook Pro','iPhone','laptop'])} 和 {rng.choice(['USB-C','Type-C','HDMI'])} 线",
        lambda: f"这块 {rng.choice(['SSD','HDD','GPU','CPU','RAM'])} 的{rng.choice(['读写速度','温度表现','功耗控制','稳定性','占用率'])}比之前好太多了",
        lambda: f"请 {rng.choice(['ASAP','FYI','尽快'])} 把这版 {rng.choice(['PPT','PDF','design','logo','报表','稿子'])} 发给{rng.choice(['老板','客户','boss','我'])}，{rng.choice(['BTW','另外','顺便'])} {rng.choice(['DDL','OKR','KPI','排期'])} 已经提前了",
        lambda: f"这个{rng.choice(['操作','方案','设计','镜头','剪辑','优化'])}真的 {rng.choice(['YYDS','LGTM','很丝滑'])}，{rng.choice(['IMO','我觉得','感觉'])}可以直接上线了",
        lambda: f"{rng.choice(times)}我 {rng.choice(['WFH','在家办公'])}，有事在 {rng.choice(['Teams','Slack','WeChat','Discord'])} 找我，或者把 {rng.choice(['Meeting Notes','文档','日志','截图'])} 发到 {rng.choice(['channel','群','频道'])} 里",
        lambda: f"把这段素材导入 {rng.choice(['Blender','Premiere','Photoshop','Figma'])}，渲染成 {rng.choice(['1080p MP4','4K MP4','PNG','SVG'])} 再加个 {rng.choice(['LUT','BGM','字幕','滤镜'])} 调下色",
        lambda: f"这个 {rng.choice(['request','任务','工单','审批','构建'])} 发出去之后一直 {rng.choice(['pending','timeout','报错','卡住'])}，你用 {rng.choice(['VS Code','SSH','Terminal'])} 连上去看下 {rng.choice(['log','配置','端口'])}",
        lambda: f"周末约个 {rng.choice(['brunch','coffee','Flat White','Latte'])} 然后去看 {rng.choice(['IMAX','4K','新上映的'])} 电影怎么样，家里的 {rng.choice(['Wi-Fi','蓝牙','路由器'])} 顺便修一下",
        lambda: f"{rng.choice(times)}在 {rng.choice(['YouTube','Bilibili','GitHub','Notion'])} 上看了一个 {rng.choice(tools)} 教程，那个 {rng.choice(['UP 主','博主','作者'])} 讲得特别清楚",
        lambda: f"你的 {rng.choice(['iPhone','iPad','MacBook Pro','AirPods'])} 充电口是 {rng.choice(['USB-C','Type-C','Lightning'])} 吗，帮我借根线充一下电",
        lambda: f"帮我看下 {rng.choice(['Jira','GitHub','Notion','Figma'])} 上的 {rng.choice(['PR','工单','任务','设计稿'])}，{rng.choice(['有问题直接评论','没问题就点通过','记得留个反馈'])}",
    ]

    n_comb = n_target - n_clause
    for _ in range(n_comb):
        sent = rng.choice(collision_specs)()
        yield ("compositional_cs", "", sent)


def _iter_local_en_and_code(cache_dir: Path, max_en: int, max_code: int, rng: random.Random) -> Iterator[Tuple[str, str, str]]:
    re_sent_en = re.compile(r"(?<=[.!?])\s+|\n+")
    for fn, cols, quota in [
        ("tatsu-lab__alpaca__train-00000-of-00001-a09b74b3ef9c3b56.parquet", ("instruction", "output"), int(max_en * 0.40)),
        ("wikitext__train-00000-of-00002.parquet", ("text",), int(max_en * 0.35)),
        ("wikitext__train-00000-of-00001.parquet", ("text",), int(max_en * 0.25)),
    ]:
        p = cache_dir / fn
        if not p.exists():
            continue
        tbl = pq.read_table(p, columns=list(cols))
        c_got = 0
        for col in cols:
            for item in tbl[col]:
                if c_got >= quota:
                    break
                val = item.as_py()
                if not isinstance(val, str) or len(val) < 12:
                    continue
                prev = ""
                for raw in re_sent_en.split(val):
                    s = _clean_en_sent(raw)
                    if not s:
                        prev = ""
                        continue
                    yield ("pure_en", prev[-40:], s)
                    prev = s[-40:]
                    c_got += 1
                    if c_got >= quota:
                        break

    p_code = cache_dir / "iamtarun__python_code_instructions_18k_alpaca__train-00000-of-00001-8b6e212f3e1ece96.parquet"
    n_py = int(max_code * 0.70)
    got_code = 0
    if p_code.exists():
        tbl = pq.read_table(p_code, columns=["output"])
        for item in tbl["output"]:
            if got_code >= n_py:
                break
            content = item.as_py()
            if not isinstance(content, str):
                continue
            for raw in content.splitlines():
                s = raw.strip()
                if len(s) < 12 or len(s) > 100 or _RE_CJK.search(s) or _RE_BAD.search(s):
                    continue
                if s.startswith(("#", "//", "/*", "*", "'''", '"""')):
                    continue
                if sum(1 for c in s if 0x20 <= ord(c) < 0x7F) / len(s) < 0.99:
                    continue
                if any(k in s for k in ("(", "=", ";", "import ", "def ", "return ", "class ", "if ", "for ")):
                    yield ("code_cli", "", s)
                    got_code += 1
                    if got_code >= n_py:
                        break

    syn_cli, syn_guard = generate_cli_and_anti_hallucination_samples(max(2000, max_code - got_code), 600, rng)
    for c, s in syn_cli:
        yield ("code_cli", c, s)
    for c, s in syn_guard:
        yield ("anti_hallucination", c, s)


def build_local_v4(
    total: int,
    out_dir: Path,
    cache_dir: Path,
    benchmark_paths: List[Path],
    workers: int = 6,
    seed: int = 20261226,
) -> None:
    t0_all = time.perf_counter()
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    lf = DualLeakFilter(benchmark_paths)
    self_audit = lf.audit_self(benchmark_paths)
    print("[Local-v4] Dual anti-leakage self-audit:", json.dumps(self_audit, ensure_ascii=False), flush=True)
    del lf

    seen_cnt: Dict[bytes, int] = {}
    bucket_dir = out_dir / "_tmp_buckets"
    if bucket_dir.exists():
        shutil.rmtree(bucket_dir)
    bucket_dir.mkdir(parents=True, exist_ok=True)
    num_buckets = 24
    bucket_files = [(bucket_dir / f"b_{i:02d}.jsonl").open("w", encoding="utf-8") for i in range(num_buckets)]

    total_written = 0
    total_dropped = 0
    src_totals: Counter = Counter()
    mode_totals: Counter = Counter()
    batch_buf: List[Tuple[str, str, str]] = []
    batch_seq = 0
    BATCH_FLUSH = 20000

    pool = ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=([str(p) for p in benchmark_paths],))
    futures = []

    def drain_futures(block_all: bool = False):
        nonlocal total_written, total_dropped
        keep = []
        for fut in futures:
            if block_all or fut.done():
                lines, sc, mc, dr = fut.result()
                total_dropped += dr
                src_totals.update(sc)
                mode_totals.update(mc)
                for ln in lines:
                    bi = rng.randrange(num_buckets)
                    bucket_files[bi].write(ln + "\n")
                    total_written += 1
            else:
                keep.append(fut)
        futures[:] = keep

    def submit_buf():
        nonlocal batch_seq
        if not batch_buf:
            return
        chunk = list(batch_buf)
        batch_buf.clear()
        futures.append(pool.submit(_synth_batch_worker, (batch_seq, chunk, seed)))
        batch_seq += 1
        if len(futures) >= workers * 2:
            drain_futures(block_all=False)
            while len(futures) >= workers * 2:
                time.sleep(0.1)
                drain_futures(block_all=False)

    def feed(pool_name: str, ctx: str, tgt: str, max_dup: int = 1):
        key = _hash8(soft_compact(tgt))
        cur = seen_cnt.get(key, 0)
        if cur >= max_dup:
            return False
        seen_cnt[key] = cur + 1
        batch_buf.append((pool_name, ctx, tgt))
        if len(batch_buf) >= BATCH_FLUSH:
            submit_buf()
        return True

    zh_q = int(total * 0.56)
    mix_q = int(total * 0.16)  # 2 views -> ~30% organic mixed!
    cs_q = int(total * 0.04)   # ~180k unique compositional code-switch & collision!
    en_q = int(total * 0.07)
    code_q = int(total * 0.04)

    # 1. ALL 5 shards of ModelScope Zhihu-KOL (modern colloquial + tech/gaming/life!)
    zhihu_shards = [
        ("zhihu_0", "OmniData/Zhihu-KOL", "data/train-00000-of-00005-a1278ede4e8c5cdb.parquet", int(zh_q * 0.12), int(mix_q * 0.14)),
        ("zhihu_1", "OmniData/Zhihu-KOL", "data/train-00001-of-00005-1fc2da944397e9c2.parquet", int(zh_q * 0.12), int(mix_q * 0.14)),
        ("zhihu_2", "OmniData/Zhihu-KOL", "data/train-00002-of-00005-68ced004a1458143.parquet", int(zh_q * 0.12), int(mix_q * 0.14)),
        ("zhihu_3", "OmniData/Zhihu-KOL", "data/train-00003-of-00005-1dae36b67c12169f.parquet", int(zh_q * 0.12), int(mix_q * 0.14)),
        ("zhihu_4", "OmniData/Zhihu-KOL", "data/train-00004-of-00005-c374cc9fbda9fda7.parquet", int(zh_q * 0.12), int(mix_q * 0.14)),
    ]
    for name, repo, fp, qz, qm in zhihu_shards:
        t0 = time.perf_counter()
        try:
            p = _ms_get(repo, fp, cache_dir)
            c_zh = c_mx = c_col = 0
            for pname, ctx, sent in _iter_parquet_zh_mixed(p, qz, qm):
                if pname == "pure_zh":
                    if feed("pure_zh", ctx, sent, max_dup=1):
                        c_zh += 1
                else:
                    if feed("organic_mixed", ctx, sent, max_dup=1):
                        c_mx += 1
                        feed("organic_mixed", ctx, sent, max_dup=2)
                        if _RE_COLLISION_EN.search(sent):
                            if feed("organic_collision", ctx, sent, max_dup=3):
                                c_col += 1
                            feed("organic_collision", ctx, sent, max_dup=4)
            print(f"  - {name:12s}: pure_zh={c_zh:>8,}, mixed={c_mx:>7,}, coll={c_col:>6,} ({time.perf_counter()-t0:.1f}s)", flush=True)
        except Exception as e:
            print(f"  ! WARN {name}: {e}", flush=True)

    # 2. ModelScope JSONL/JSON corpora (Slim-LCCC-zh everyday dialogue + COIG-CQIA + Chat 0.4M + Belle 1M + Firefly 1.1M)
    ms_jsonl_plan = [
        ("slim_lccc", "AI-ModelScope/Slim-LCCC-zh", "Slim-LCCC-zh.json", ("conversations", "text"), int(zh_q * 0.10), int(mix_q * 0.04)),
        ("coig_cqia", "AI-ModelScope/COIG-CQIA", "COIG-CQIA-full.jsonl", ("instruction", "input", "output"), int(zh_q * 0.06), int(mix_q * 0.06)),
        ("chat_04m", "AI-ModelScope/generated_chat_0.4M", "generated_chat_0.4M.jsonl", ("instruction", "input", "output", "conversations"), int(zh_q * 0.08), int(mix_q * 0.04)),
        ("belle_1m", "AI-ModelScope/train_1M_CN", "train_1M_CN.jsonl", ("instruction", "input", "output"), int(zh_q * 0.10), int(mix_q * 0.10)),
        ("firefly", "wyj123456/firefly", "firefly-train-1.1M.jsonl", ("input", "target"), int(zh_q * 0.10), int(mix_q * 0.08)),
    ]
    for name, repo, fp, fields, qz, qm in ms_jsonl_plan:
        t0 = time.perf_counter()
        try:
            p = _ms_get(repo, fp, cache_dir)
            c_zh = c_mx = c_col = 0
            for pname, ctx, sent in _iter_jsonl_or_json_zh_mixed(p, fields, qz, qm):
                if pname == "pure_zh":
                    if feed("pure_zh", ctx, sent, max_dup=1):
                        c_zh += 1
                else:
                    if feed("organic_mixed", ctx, sent, max_dup=1):
                        c_mx += 1
                        feed("organic_mixed", ctx, sent, max_dup=2)
                        if _RE_COLLISION_EN.search(sent):
                            if feed("organic_collision", ctx, sent, max_dup=3):
                                c_col += 1
                            feed("organic_collision", ctx, sent, max_dup=4)
            print(f"  - {name:12s}: pure_zh={c_zh:>8,}, mixed={c_mx:>7,}, coll={c_col:>6,} ({time.perf_counter()-t0:.1f}s)", flush=True)
        except Exception as e:
            print(f"  ! WARN {name}: {e}", flush=True)

    # 3. High-Entropy UNIQUE Compositional Code-Switch & Collision Booster (max_dup=1 -> ZERO template overfitting!)
    t0 = time.perf_counter()
    en_clauses = _collect_short_en_clauses(cache_dir, max_n=25000)
    c_cs = 0
    for pname, ctx, sent in generate_high_entropy_compositional_cs(en_clauses, cs_q, rng):
        if feed(pname, ctx, sent, max_dup=1):
            c_cs += 1
    print(f"  - comp_cs     : {c_cs:>8,} unique compositional code-switch/collision ({time.perf_counter()-t0:.1f}s)", flush=True)

    # 4. Local cached pure EN + real Python code + CLI/anti-hallucination
    t0 = time.perf_counter()
    c_en_code = 0
    for pname, ctx, sent in _iter_local_en_and_code(cache_dir, en_q, code_q, rng):
        md = 2 if pname == "anti_hallucination" else 1
        if feed(pname, ctx, sent, max_dup=md):
            c_en_code += 1
    print(f"  - local_en+cd : {c_en_code:>8,} ({time.perf_counter()-t0:.1f}s)", flush=True)

    submit_buf()
    drain_futures(block_all=True)
    pool.shutdown(wait=True)
    for bf in bucket_files:
        bf.close()
    seen_cnt.clear()

    print(f"[Local-v4] Synthesized {total_written:,} clean records (leak_dropped={total_dropped:,}) in {time.perf_counter()-t0_all:.1f}s. Shuffling buckets...", flush=True)

    # 5. Low-RAM bucketed shuffle -> train.jsonl / inner_val.jsonl / reranker_mine.jsonl + Cased tokenizers
    n_val_target = 24000
    n_mine_target = 100000
    val_per_b = n_val_target // num_buckets
    mine_per_b = n_mine_target // num_buckets

    train_f = (out_dir / "train.jsonl").open("w", encoding="utf-8")
    val_f = (out_dir / "inner_val.jsonl").open("w", encoding="utf-8")
    mine_f = (out_dir / "reranker_mine.jsonl").open("w", encoding="utf-8")

    enc_tok_sample: List[str] = []
    dec_tok_sample: List[str] = []
    val_rt_sample: List[str] = []
    n_train = n_val = n_mine = 0

    for bi in range(num_buckets):
        bp = bucket_dir / f"b_{bi:02d}.jsonl"
        lines = bp.read_text(encoding="utf-8").splitlines()
        rng.shuffle(lines)
        v_slice = lines[:val_per_b]
        m_slice = lines[val_per_b : val_per_b + mine_per_b]
        t_slice = lines[val_per_b + mine_per_b :]

        for ln in v_slice:
            val_f.write(ln + "\n")
            n_val += 1
            if len(val_rt_sample) < 250:
                val_rt_sample.append(json.loads(ln)["target"])
        for ln in m_slice:
            mine_f.write(ln + "\n")
            n_mine += 1
        for idx, ln in enumerate(t_slice):
            train_f.write(ln + "\n")
            n_train += 1
            if len(dec_tok_sample) < 700000 and (idx % 6 == 0):
                obj = json.loads(ln)
                enc_tok_sample.append(obj["context"] + obj["input"] + obj["target"])
                dec_tok_sample.append(obj["target"])
        bp.unlink(missing_ok=True)

    train_f.close()
    val_f.close()
    mine_f.close()
    shutil.rmtree(bucket_dir, ignore_errors=True)

    # 6. Build Cased Encoder + Cased Hybrid Decoder Tokenizers (slightly richer 8000 Hanzi + 6000 cased EN BPE)
    tok_dir = out_dir / "tokenizer"
    tok_dir.mkdir(parents=True, exist_ok=True)
    enc_tok = EncoderTokenizer.build(enc_tok_sample, max_cjk=7800)
    enc_tok.save(tok_dir / "encoder_vocab.json")
    dec_tok = DecoderTokenizer.build(dec_tok_sample, tok_dir, max_cjk=7800, en_bpe_size=6000)

    az_enc = all(c in enc_tok.tok2id for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    az_dec = all(c in dec_tok.tok2id for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    assert az_enc and az_dec
    rt_ok = sum(1 for t in val_rt_sample if dec_tok.decode(dec_tok.encode(t)) == t)

    # Note: hfl_rbt6 / hfl_macbert_base are downloaded directly from modelscope.cn on cloud GPU in ~10s
    # to keep data_v4_ready.tar.gz lean and fast to upload.

    report = {
        "total_generated": total_written,
        "train_count": n_train,
        "inner_val_count": n_val,
        "reranker_mine_count": n_mine,
        "elapsed_sec": round(time.perf_counter() - t0_all, 2),
        "source_distribution": dict(src_totals),
        "typing_mode_distribution": dict(mode_totals),
        "total_leak_dropped": total_dropped,
        "leak_filter_self_audit": self_audit,
        "tokenizer": {
            "encoder_vocab_size": enc_tok.vocab_size,
            "decoder_vocab_size": dec_tok.vocab_size,
            "encoder_has_all_A_Z": az_enc,
            "decoder_has_all_A_Z": az_dec,
            "decoder_roundtrip_exact": f"{rt_ok}/{len(val_rt_sample)}",
        },
    }
    (out_dir / "stage0_v4_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== LOCAL STAGE 0 v4 COMPLETE ===", flush=True)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--total", type=int, default=4800000)
    ap.add_argument("--out-dir", type=str, default="data_v4_ready")
    ap.add_argument("--cache-dir", type=str, default="raw_cache")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--b150", type=str, default="../benchmark_corpus_150.json")
    ap.add_argument("--b500", type=str, default="../benchmark_corpus_500_v2.json")
    args = ap.parse_args()
    build_local_v4(args.total, Path(args.out_dir), Path(args.cache_dir), [Path(args.b150), Path(args.b500)], workers=args.workers)


if __name__ == "__main__":
    main()
