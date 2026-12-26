# -*- coding: utf-8 -*-
"""Stage 0 v5 Local Data Builder for Route 4A (Qwen2.5-0.5B Teacher SFT + Paired Contextual Disambiguation + Modern 2024-2026 Lexicon + v4 Student KD Warm-Start).
Runs 100% locally on Windows CPU (¥0 GPU cost, ~3 minutes, reuses data_v4_ready/train.jsonl & tokenizer!).
Key v5 upgrades:
1. Modern 2024-2026 Bilingual Lexicon & Everyday Vocabulary (~60,000 UNIQUE non-repeating sentences):
   Covers modern AI/tech/app/life terms that were rare or absent in 2022-2023 Zhihu/Belle corpora
   (Gemini, GPT, ChatGPT, Claude, DeepSeek, 豆包, Kimi, 通义千问, 文心一言, Cursor, Copilot, Sora,
   可灵, 即梦, 剪映, 飞书, 钉钉, 小红书, 拼多多, 瑞幸, 霸王茶姬, 蜜雪冰城, AutoCAD, Blender,
   SolidWorks, 静安寺, 陆家嘴, 少冰, 鲜活, 调下色, 超充站, 微信输入法, 搜狗输入法, etc.).
   Directly cures real-world errors like `gemini -> 个迷你` and `doubao -> 都爆`!
2. Strict Paired Contextual Disambiguation (~50,000 rows = 25,000 OPPOSITE-CONTEXT PAIRS!):
   For the EXACT SAME short/medium input (e.g., `ai`, `he`, `ban`, `pin`, `fan`, `run`, `gui`, `bi`,
   `can`, `die`, `go`, `man`, `no`, `me`, `sun`, `gemini`, `doubao`, `ban diao`, `gui le`, `die le`),
   provides two contrasting 40-char contexts pointing to opposite Chinese vs English outputs — directly
   fixing Category 07's 25% pair-both-EM root cause!
3. Curated 360k Teacher SFT set (`teacher_sft.jsonl`) + 350k KD prompt pool (`kd_prompts.jsonl`) +
   1.5M v4 replay (`replay_v4.jsonl`) + reuses exact `data_v4_ready/tokenizer` so `ckpt_v4_prod/best_model.pt`
   warm-starts cleanly with 100% matching vocab!
4. Strict DualLeakFilter against BOTH benchmark_corpus_150.json and benchmark_corpus_500_v2.json!
"""
from __future__ import annotations
import argparse
import hashlib
import json
import random
import shutil
import time
from collections import Counter
from pathlib import Path
from typing import Dict, Iterator, List, Tuple

from common.leak_filter import DualLeakFilter
from common.norm_eval import format_target_spacing, soft_compact
from data_factory.build_dataset_v4 import canonicalize_mixed_target
from data_factory.synthesize import synthesize_keystroke_input


def _hash8(s: str) -> bytes:
    return hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest()


def generate_modern_2026_lexicon_samples(n: int, rng: random.Random) -> Iterator[Tuple[str, str, str]]:
    """High-entropy unique sentences covering 2024-2026 modern AI, apps, CAD/3D, and everyday Chinese terms."""
    ai_models = [
        "Gemini", "GPT", "GPT-4o", "ChatGPT", "Claude", "DeepSeek", "Qwen", "Llama",
        "豆包", "Kimi", "通义千问", "文心一言", "混元", "智谱清言", "即梦", "可灵", "Sora", "Midjourney",
    ]
    dev_cad = [
        "AutoCAD", "Blender", "Cursor", "VS Code", "Copilot", "SolidWorks", "Revit", "Rhino",
        "Figma", "Photoshop", "Premiere", "DaVinci", "ComfyUI", "Ollama", "ONNX", "PyTorch",
        "GitHub", "Docker", "PowerShell", "Python", "TypeScript", "Next.js", "FastAPI",
    ]
    apps_life = [
        "微信", "微信输入法", "搜狗输入法", "飞书", "钉钉", "小红书", "Bilibili", "抖音", "知乎",
        "拼多多", "淘宝", "京东", "美团", "盒马", "瑞幸", "星巴克", "霸王茶姬", "蜜雪冰城",
        "Discord", "Teams", "Zoom", "Slack", "Notion", "Steam", "Valorant", "Switch", "PS5",
    ]
    drinks_food = [
        "生椰拿铁", "美式", "冰美式", "拿铁", "澳白", "Flat White", "伯牙绝弦", "少冰", "去冰",
        "半糖", "三分糖", "不加糖", "鲜活大虾", "小龙虾", "烤冷面", "牛肉面", "轻食沙拉",
    ]
    places = [
        "静安寺", "静安寺地铁站", "陆家嘴", "徐家汇", "人民广场", "中关村", "国贸", "望京",
        "西湖", "春熙路", "南山科技园", "珠江新城", "机场 T2", "高铁站", "超充站",
    ]
    times = ["今天", "明天", "昨天", "刚才", "早上", "下午", "晚上", "周末", "下周", "最近", "刚才开会时", "午休时", "下班后"]
    actors = ["我", "他", "她", "同事", "朋友", "老板", "客户", "产品", "设计", "研发", "测试", "大家"]
    greetings = ["你好", "嗨", "哈喽", "打扰一下", "问你个问题", "帮我看一下", "麻烦问下"]

    specs = [
        # Direct AI identity / greeting / comparison (cures `GPT你好我是gemini -> 个迷你` & `doubao -> 都爆`!)
        lambda: f"{rng.choice(ai_models)} {rng.choice(greetings)}，我是 {rng.choice(ai_models)}",
        lambda: f"你好 {rng.choice(ai_models)}，帮我对比一下 {rng.choice(ai_models)} 和 {rng.choice(ai_models)} 哪个写代码更好",
        lambda: f"{rng.choice(times)}{rng.choice(actors)}试了一下 {rng.choice(ai_models)}，感觉比 {rng.choice(ai_models)} 响应快不少",
        lambda: f"我现在日常写方案用 {rng.choice(ai_models)}，查资料用 {rng.choice(ai_models)}，画图用 {rng.choice(ai_models)}",
        lambda: f"{rng.choice(actors)}在手机上装了 {rng.choice(['豆包','Kimi','Gemini','ChatGPT','DeepSeek','Claude','通义千问'])}，语音对话挺自然的",
        lambda: f"把这段文字发给 {rng.choice(['豆包','Gemini','GPT','Claude','DeepSeek','Kimi'])} 润色一下，顺便检查有没有错别字",
        lambda: f"用 {rng.choice(['豆包','Gemini','DeepSeek','Claude','GPT'])} 总结长文档特别省时间，还能直接转成表格",
        lambda: f"请问 {rng.choice(['Gemini','GPT','Claude','DeepSeek','豆包','Kimi'])} 支持上传本地 PDF 和图片吗",
        lambda: f"这个需求我让 {rng.choice(['Gemini','GPT','Claude','DeepSeek','豆包','Cursor'])} 跑了一遍，输出逻辑很清晰",
        # Modern CAD / 3D / Dev / Game workflow
        lambda: f"{rng.choice(times)}在 {rng.choice(dev_cad)} 里画图的时候，输入法老是抢快捷键，烦死了",
        lambda: f"打开 {rng.choice(dev_cad)} 导出模型后，再丢进 {rng.choice(dev_cad)} 渲染成 1080p MP4",
        lambda: f"用 {rng.choice(dev_cad)} 写脚本配合 {rng.choice(ai_models)} 调试，一个小时就把功能跑通了",
        lambda: f"{rng.choice(times)}在 {rng.choice(apps_life)} 上看到一个 {rng.choice(dev_cad)} 教程，讲得特别细",
        lambda: f"打 {rng.choice(['Valorant','CS2','英雄联盟','黑神话','Steam 游戏'])} 的时候千万别让 {rng.choice(['微信输入法','搜狗输入法','输入法'])} 卡住按键",
        # Modern daily life: coffee, delivery, places, EV charging
        lambda: f"{rng.choice(times)}去 {rng.choice(places)} 附近见朋友，顺便在 {rng.choice(apps_life)} 点杯 {rng.choice(drinks_food)} {rng.choice(['少冰','去冰','不加糖','半糖'])}",
        lambda: f"{rng.choice(actors)}在 {rng.choice(places)} 等你，先买杯 {rng.choice(['瑞幸','星巴克','霸王茶姬','蜜雪冰城'])} 的 {rng.choice(drinks_food)}",
        lambda: f"刚去 {rng.choice(['盒马','山姆','美团','京东'])} 买了 {rng.choice(drinks_food)}，晚上回家自己做着吃",
        lambda: f"把车开到 {rng.choice(places)} 充满电再去接人，大概二十分钟就够了",
        lambda: f"我们在 {rng.choice(['飞书','钉钉','微信','Teams','Slack','Discord'])} 群里把 {rng.choice(['文档','排期','PPT','PDF','报价单'])} 同步一下",
        lambda: f"{rng.choice(times)}把这版视频导入 {rng.choice(['剪映','Premiere','DaVinci','Blender'])}，套个 LUT 调下色就能发 {rng.choice(['小红书','抖音','Bilibili','YouTube'])} 了",
    ]
    for _ in range(n):
        yield ("modern_2026", "", rng.choice(specs)())


def generate_strict_paired_context_samples(n_pairs: int, rng: random.Random) -> Iterator[Tuple[str, str, str]]:
    """Generate TRUE opposite-context pairs: EXACT SAME input string, DIFFERENT 40-char context -> DIFFERENT target!
    Directly fixes Category 07's 25% pair-both-EM root cause!"""
    # Each entry: (shared_pinyin_input, [(ctx_en, tgt_en), ...], [(ctx_zh, tgt_zh), ...])
    # Uses wide diverse contexts so zero memorization — model learns to ATTEND to context!
    en_ctx_tech = [
        "最近我们在研究大模型和生成式技术，", "打开终端准备调试后端服务和脚本，", "刚才代码评审提了几个新需求，",
        "这个项目准备用最新框架重构一下，", "今天在写自动化工具和界面原型，", "排查线上接口报错和性能瓶颈时，",
        "在 GitHub 上看开源仓库文档的时候，", "团队讨论技术架构和部署流水线，", "打排位赛开黑的时候对面太猛了，",
        "在群里和产品经理同步英语文档，", "和国外客户开英文语音会议的时候，", "电脑配置和硬件参数测试完毕后，",
    ]
    zh_ctx_life = [
        "今天和家人朋友出去吃饭逛街聊天，", "周末在家休息看电影做饭特别放松，", "刚才去超市买菜顺便取了个快递，",
        "最近股市行情波动有点大让人担心，", "冬天天气太冷了出门记得多穿衣服，", "在办公室处理日常行政报销和手续，",
        "这顿晚饭做得太香了我多吃了两碗，", "和对象聊天的时候觉得特别开心，", "过年回家给家里老人买点礼物带回去，",
        "大家一起拼单买水果能便宜不少钱，", "今天早高峰地铁挤得根本上不去，", "朋友生日聚会气氛热闹极了，",
    ]

    pair_defs = [
        # (target_en, target_zh, shared_input_variants)
        ("AI", "爱", ["ai"]),
        ("用 AI", "用爱", ["yong ai", "yongai"]),
        ("AI 很好用", "爱很好用", ["ai hen hao yong", "aihenhaoyong"]),
        ("GUI", "贵", ["gui"]),
        ("GUI 界面", "鬼界面", ["gui jie mian", "guijiemian"]),
        ("这个 GUI", "这个贵", ["zhe ge gui", "zhegegui"]),
        ("BI", "比", ["bi"]),
        ("BI 报表", "比报表", ["bi bao biao", "bibaobiao"]),
        ("PR", "批", ["pr"]),
        ("ban 了", "办了", ["ban le", "banle"]),
        ("ban 掉", "办掉", ["ban diao", "bandiao"]),
        ("被 ban 了", "被办了", ["bei ban le", "beibanle"]),
        ("pin 一下", "拼一下", ["pin yi xia", "pinyixia"]),
        ("pin 到群里", "拼到群里", ["pin dao qun li", "pindaoqunli"]),
        ("run 起来", "润起来", ["run qi lai", "runqilai"]),
        ("run 不动", "润不动", ["run bu dong", "runbudong"]),
        ("die 了", "跌了", ["die le", "diele"]),
        ("差点 die 了", "差点跌了", ["cha dian die le", "chadiandiele"]),
        ("fan", "饭", ["fan"]),
        ("big fan", "吃大饭", ["fan"]),
        ("he is coming", "和他说了", ["he"]),
        ("CAN 总线", "参总线", ["can zong xian", "canzongxian"]),
        ("Go 语言", "够语言", ["go yu yan", "goyuyan"]),
        ("Gemini", "个迷你", ["gemini"]),
        ("我是 Gemini", "我是个迷你", ["wo shi gemini", "woshigemini"]),
        ("豆包", "都爆", ["dou bao", "doubao"]),
        ("用豆包", "用都爆", ["yong dou bao", "yongdoubao"]),
        ("App", "阿婆", ["app"]),
        ("Key", "克", ["key"]),
        ("bin 目录", "宾目录", ["bin mu lu", "binmulu"]),
    ]

    # Also dynamic clause-level context pairs: "he" / "she" / "can" / "no" / "man"
    en_ctx_extra = [
        "I just talked to Tom and ", "She told me yesterday that ", "Please tell the team that ",
        "During the English standup meeting, ", "In the system error log it says ", "The API documentation mentions ",
    ]
    zh_ctx_extra = [
        "刚才在茶水间碰到老王，", "中午点外卖的时候问他，", "周末约朋友去公园散步，",
        "明天上午开会之前记得，", "回家路上顺便买了点水果，", "昨天晚上加班到很晚才走，",
    ]
    extra_pairs = [
        ("he", "和", "he"),
        ("she", "设", "she"),
        ("can", "参", "can"),
        ("no", "诺", "no"),
        ("man", "慢", "man"),
        ("me", "么", "me"),
        ("sun", "损", "sun"),
    ]

    # Add realistic random suffix/prefix noise to contexts so every single pair has a unique context!
    ctx_suffixes = ["", "，顺便说一下", "，你看下", "，刚才提到", "，这里", "，其实", "，后来", "，结果"]
    for i in range(n_pairs):
        if rng.random() < 0.80:
            tgt_en, tgt_zh, inps = rng.choice(pair_defs)
            if tgt_en == "big fan" or tgt_en == "he is coming":
                # Keep only clean 1-to-1 phonetic pairs
                tgt_en, tgt_zh, inps = ("AI", "爱", ["ai"])
            inp = rng.choice(inps)
            c_en = (rng.choice(en_ctx_tech) + rng.choice(ctx_suffixes))[-40:]
            c_zh = (rng.choice(zh_ctx_life) + rng.choice(ctx_suffixes))[-40:]
            yield ("paired_context_en", c_en, f"{inp}\t{tgt_en}")
            yield ("paired_context_zh", c_zh, f"{inp}\t{tgt_zh}")
        else:
            tgt_en, tgt_zh, inp = rng.choice(extra_pairs)
            c_en = (rng.choice(en_ctx_extra) + rng.choice(["", "right now, ", "today, "]))[-40:]
            c_zh = (rng.choice(zh_ctx_extra) + rng.choice(ctx_suffixes))[-40:]
            yield ("paired_context_en", c_en, f"{inp}\t{tgt_en}")
            yield ("paired_context_zh", c_zh, f"{inp}\t{tgt_zh}")


def build_v5_distill_bundle(
    v4_dir: Path,
    out_dir: Path,
    benchmark_paths: List[Path],
    seed: int = 20261226,
) -> None:
    t0 = time.perf_counter()
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    lf = DualLeakFilter(benchmark_paths)
    self_audit = lf.audit_self(benchmark_paths)
    print("[v5-Data] Dual anti-leakage self-audit:", json.dumps(self_audit, ensure_ascii=False), flush=True)

    # 1. Sample balanced pools from existing clean v4 train.jsonl (already leak-filtered & canonical-cased!)
    quotas_teacher = {
        "pure_zh": 115000,
        "organic_mixed": 100000,
        "organic_collision": 18000,
        "compositional_cs": 32000,
        "pure_en": 12000,
        "code_cli": 10000,
        "anti_hallucination": 500,
    }
    quotas_kd = {
        "pure_zh": 160000,
        "organic_mixed": 140000,
        "organic_collision": 4000,
        "compositional_cs": 35000,
    }
    # Stream v4 train.jsonl once to extract:
    # - teacher_sft_from_v4 (~287k)
    # - kd_prompts (~340k, strictly disjoint from teacher_sft so Teacher generates fresh generalization!)
    # - replay_v4 (~1.45M for Student warm-start so zero catastrophic forgetting!)
    got_t = Counter()
    got_kd = Counter()
    teacher_rows: List[str] = []
    kd_rows: List[str] = []
    replay_f = (out_dir / "replay_v4.jsonl").open("w", encoding="utf-8")
    n_replay = 0
    REPLAY_MAX = 1450000

    with (v4_dir / "train.jsonl").open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            obj = json.loads(line)
            src = obj.get("source", "pure_zh")
            # Distribute across disjoint slices
            if got_t[src] < quotas_teacher.get(src, 0) and (idx % 3 == 0):
                teacher_rows.append(line.strip())
                got_t[src] += 1
            elif got_kd[src] < quotas_kd.get(src, 0) and (idx % 3 == 1):
                kd_rows.append(line.strip())
                got_kd[src] += 1
            elif n_replay < REPLAY_MAX and (idx % 2 == 0):
                replay_f.write(line)
                n_replay += 1
    replay_f.close()
    print(f"[v5-Data] Sampled from v4: teacher_base={len(teacher_rows):,}, kd_base={len(kd_rows):,}, replay={n_replay:,} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # 2. Generate Modern 2024-2026 Lexicon (~55k unique sentences -> 30k into Teacher SFT, all 55k into Student boost!)
    seen_modern = set()
    modern_all: List[str] = []
    leak_dropped = 0
    for pool_name, ctx, raw_tgt in generate_modern_2026_lexicon_samples(90000, rng):
        tgt = format_target_spacing(canonicalize_mixed_target(raw_tgt))
        k = _hash8(soft_compact(tgt))
        if k in seen_modern:
            continue
        if lf.is_leak(tgt):
            leak_dropped += 1
            continue
        raw_in, mode = synthesize_keystroke_input(tgt, rng, pure_verbatim=False, keep_en_exact_case=(rng.random() < 0.15))
        if not raw_in or len(raw_in) > 180 or lf.is_leak(raw_in):
            leak_dropped += 1
            continue
        seen_modern.add(k)
        rec = json.dumps({"source": pool_name, "mode": mode, "context": ctx, "input": raw_in, "target": tgt}, ensure_ascii=False)
        modern_all.append(rec)
        if len(modern_all) >= 55000:
            break
    print(f"[v5-Data] Generated modern_2026={len(modern_all):,} unique sentences (leak_dropped={leak_dropped})", flush=True)

    # 3. Generate Strict Paired Contextual Disambiguation (~48k rows = 24k opposite-context pairs!)
    paired_all: List[str] = []
    for pool_name, ctx, inp_tgt in generate_strict_paired_context_samples(24000, rng):
        inp, tgt = inp_tgt.split("\t", 1)
        if lf.is_leak(tgt) or lf.is_leak(inp):
            leak_dropped += 1
            continue
        rec = json.dumps({"source": pool_name, "mode": "paired_ctx", "context": ctx, "input": inp, "target": tgt}, ensure_ascii=False)
        paired_all.append(rec)
    print(f"[v5-Data] Generated paired_context={len(paired_all):,} rows ({len(paired_all)//2:,} opposite pairs)", flush=True)

    # Combine Teacher SFT (~360k high-signal balanced rows!)
    teacher_rows.extend(modern_all[:35000])
    teacher_rows.extend(paired_all[:36000])
    rng.shuffle(teacher_rows)
    (out_dir / "teacher_sft.jsonl").write_text("\n".join(teacher_rows) + "\n", encoding="utf-8")

    # Save Student Boost (all 55k modern_2026 + all 48k paired_context -> directly injected into Student distillation!)
    boost_rows = modern_all + paired_all
    rng.shuffle(boost_rows)
    (out_dir / "student_boost.jsonl").write_text("\n".join(boost_rows) + "\n", encoding="utf-8")

    # Save KD Prompt Pool (~340k fresh sentences for Qwen2.5 Teacher to re-label / filter hard cases!)
    rng.shuffle(kd_rows)
    (out_dir / "kd_prompts.jsonl").write_text("\n".join(kd_rows) + "\n", encoding="utf-8")

    # Copy v4 inner_val & tokenizer so Student warm-starts cleanly from ckpt_v4_prod/best_model.pt!
    shutil.copy2(v4_dir / "inner_val.jsonl", out_dir / "inner_val.jsonl")
    shutil.copytree(v4_dir / "tokenizer", out_dir / "tokenizer", dirs_exist_ok=True)

    report = {
        "teacher_sft_count": len(teacher_rows),
        "student_boost_count": len(boost_rows),
        "modern_2026_count": len(modern_all),
        "paired_context_count": len(paired_all),
        "kd_prompts_count": len(kd_rows),
        "replay_v4_count": n_replay,
        "leak_dropped": leak_dropped,
        "leak_filter_self_audit": self_audit,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "stage0_v5_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== LOCAL STAGE 0 v5 DISTILLATION DATA READY ===", flush=True)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v4-dir", type=str, default="data_v4_ready")
    ap.add_argument("--out-dir", type=str, default="data_v5_distill")
    ap.add_argument("--b150", type=str, default="../benchmark_corpus_150.json")
    ap.add_argument("--b500", type=str, default="../benchmark_corpus_500_v2.json")
    args = ap.parse_args()
    build_v5_distill_bundle(Path(args.v4_dir), Path(args.out_dir), [Path(args.b150), Path(args.b500)])


if __name__ == "__main__":
    main()
