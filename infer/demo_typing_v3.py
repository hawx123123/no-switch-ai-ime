# -*- coding: utf-8 -*-
"""Zero-install Interactive Typing Bench for v4_neural (Dark Rounded Floating-Card UI!).
Matches the user's preferred sleek dark-mode floating candidate card:
  Row 1: Pinyin / raw composition line (left) + page / candidate count (right)
  Row 2: Mint-teal hero pill  [ 1  我把动画加  [AI] ]  (or cool slate [EN] when L0 passthrough!)
  Row 3: Horizontal secondary & prefix-word fallback candidates  [ 2 我把  3 我爸  4 我吧 ... ]
Includes live 1-click toggles for:
  - 模式 A（微信空格上屏 · 双击空格自动补 `，`）
  - 模式 B（词间空格 · Tab / 双击空格整句上屏）
  - 保守专名大小写规范后处理（开/关）
Zero system IME modification, 0 MB VRAM, ~70 MB INT8 pure CPU!
"""
from __future__ import annotations
import argparse
import os
import re
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import jieba
from common.case_postproc import normalize_mixed_proper_nouns
from common.en_complete import EnglishWordPredictor
from common.norm_eval import has_cjk
from common.user_dict import UserLexicon
from infer.engine_v3 import EngineV3

jieba.setLogLevel(20)

# Color Palette (inspired by user's dark floating candidate card)
BG_APP = "#14171A"
BG_EDITOR = "#1A1E22"
BG_CARD = "#202428"
BORDER_CARD = "#333940"
PILL_AI = "#6FD0BE"       # Mint-teal hero pill for AI full-sentence candidate #1
PILL_AI_TEXT = "#11181C"
PILL_EN = "#3B4A5A"       # Slate-blue pill for L0 English/CAD passthrough
PILL_EN_TEXT = "#E8F0F8"
TXT_MAIN = "#E6EDF3"
TXT_MUTED = "#8B949E"
TXT_DIM = "#6E7681"


def _build_secondary_candidates(
    cands: List[str],
    route: str,
    full_en_sug: List[str] | None = None,
    word_en_sug: List[str] | None = None,
) -> List[str]:
    """Row 3 candidates (slots 2..7): English whole-word completion + ALL beam #2..#6 homophones + prefix fallbacks."""
    out: List[str] = []
    seen = set()
    if cands:
        seen.add(cands[0])
    # 1. Prioritize whole-sentence English completions (e.g. `今天去 Starbucks` when user typed `jintian qu Starb`)
    for s in (full_en_sug or []):
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    # 2. Standalone English word predictions (e.g. `Starbucks`, `Americano`, `TypeScript`)
    for w in (word_en_sug or [])[:3]:
        if w and w not in seen:
            seen.add(w)
            out.append(w)
    # 3. ALL neural beam #2..#6 candidates (gives rich WeChat/Sogou 6-7 homophones like 不偏/不骗/补片/布片/补篇/不片!)
    for c in cands[1:7]:
        if c and c not in seen:
            seen.add(c)
            out.append(c)
    # 4. Prefix Chinese words/chars from #1 if slots remain
    if len(out) < 6 and cands and route != "L0_EN_LOCK" and has_cjk(cands[0]):
        top1 = cands[0]
        words = [w for w in jieba.lcut(top1) if w.strip()]
        if len(words) >= 2:
            for piece in (words[0], "".join(words[:2]), top1[0]):
                if piece and piece != top1 and piece not in seen and len(piece) <= 12:
                    seen.add(piece)
                    out.append(piece)
        elif len(top1) >= 2 and top1[0] not in seen:
            out.append(top1[0])
    return out[:6]  # slots 2..7


class DarkFloatingIMEBench:
    def __init__(self, root: tk.Tk, onnx_dir: Path, beam_size: int):
        self.root = root
        self.onnx_dir = onnx_dir
        self.beam_size = beam_size
        self.engine: EngineV3 | None = None
        self.user_dict = UserLexicon(ROOT / "user_dict.json")
        self.en_pred = EnglishWordPredictor(top_n=20000)

        self.req_seq = 0
        self.last_space_commit_ts = 0.0
        self.last_space_buf_ts = 0.0
        self.cur_cands: List[str] = []
        self.cur_row3: List[str] = []
        self.cur_route = "L0_EN_LOCK"

        self.mode_var = tk.StringVar(value="B")       # B=词间空格+Tab/双击上屏(推荐), A=微信空格上屏
        self.postproc_var = tk.BooleanVar(value=True)

        self.root.title("AI 无切换中英混输 · v6 极速扩容版（8+2L×512d · 纯CPU · 0显存）")
        self.root.geometry("880x620")
        self.root.configure(bg=BG_APP)

        self._build_ui()
        self._load_engine_async()

    def _build_ui(self):
        # Top control bar
        top = tk.Frame(self.root, bg="#181C20", padx=14, pady=9, highlightbackground="#282E34", highlightthickness=1)
        top.pack(fill="x")

        tk.Label(top, text="AI 混输 v6", fg=PILL_AI, bg="#181C20", font=("Microsoft YaHei UI", 11, "bold")).pack(side="left")

        mode_f = tk.Frame(top, bg="#181C20")
        mode_f.pack(side="left", padx=18)
        tk.Radiobutton(
            mode_f, text="模式A: 微信空格上屏 (双击补，)", variable=self.mode_var, value="A",
            fg=TXT_MAIN, bg="#181C20", selectcolor="#252B31", activebackground="#181C20", activeforeground=PILL_AI,
            font=("Microsoft YaHei UI", 9),
        ).pack(side="left", padx=4)
        tk.Radiobutton(
            mode_f, text="模式B: 词间空格 (Tab/双击上屏)", variable=self.mode_var, value="B",
            fg=TXT_MAIN, bg="#181C20", selectcolor="#252B31", activebackground="#181C20", activeforeground=PILL_AI,
            font=("Microsoft YaHei UI", 9),
        ).pack(side="left", padx=4)

        tk.Checkbutton(
            top, text="专名规范后处理", variable=self.postproc_var,
            fg=TXT_MAIN, bg="#181C20", selectcolor="#252B31", activebackground="#181C20", activeforeground=PILL_AI,
            font=("Microsoft YaHei UI", 9), command=lambda: self._schedule_infer(beam=1),
        ).pack(side="left", padx=8)

        self.status_lbl = tk.Label(top, text="⏳ 正在加载 v4 INT8 引擎...", fg="#F0C674", bg="#181C20", font=("Consolas", 9))
        self.status_lbl.pack(side="right")

        # Main document / chat output area
        doc_wrap = tk.Frame(self.root, bg=BG_APP, padx=18, pady=12)
        doc_wrap.pack(fill="both", expand=True)

        tk.Label(doc_wrap, text="已上屏文本区（下方模拟微信/Word/聊天框，自动提取最后 40 字作为上下文）：", fg=TXT_MUTED, bg=BG_APP, font=("Microsoft YaHei UI", 9)).pack(anchor="w")
        self.doc_text = tk.Text(
            doc_wrap, height=10, bg=BG_EDITOR, fg=TXT_MAIN, insertbackground=PILL_AI,
            font=("Microsoft YaHei UI", 13), relief="flat", padx=14, pady=12, wrap="word",
            highlightbackground=BORDER_CARD, highlightthickness=1,
        )
        self.doc_text.pack(fill="both", expand=True, pady=(5, 12))

        # Raw input entry (styled seamlessly above the floating candidate card)
        inp_row = tk.Frame(doc_wrap, bg=BG_APP)
        inp_row.pack(fill="x", pady=(0, 8))
        tk.Label(inp_row, text="英文键盘直打区：", fg=TXT_MUTED, bg=BG_APP, font=("Microsoft YaHei UI", 9)).pack(side="left")
        tk.Label(inp_row, text="Tab=精排上屏 | Enter=英文原样直出 | 1-7=选候选 | Esc=清空", fg=TXT_DIM, bg=BG_APP, font=("Microsoft YaHei UI", 9)).pack(side="right")

        self.entry = tk.Entry(
            doc_wrap, bg="#1D2227", fg=TXT_MAIN, insertbackground="#FFFFFF",
            font=("Consolas", 14), relief="flat", highlightbackground=PILL_AI, highlightthickness=1,
        )
        self.entry.pack(fill="x", ipady=8)
        self.entry.focus_set()

        # === Floating Candidate Card (matches user's reference screenshot!) ===
        self.card = tk.Frame(doc_wrap, bg=BG_CARD, padx=16, pady=12, highlightbackground=BORDER_CARD, highlightthickness=1)
        self.card.pack(fill="x", pady=(10, 6))

        # Row 1: Composition pinyin + page count
        r1 = tk.Frame(self.card, bg=BG_CARD)
        r1.pack(fill="x", pady=(0, 8))
        self.lbl_pinyin = tk.Label(r1, text="直接敲英文或拼音，例如: wo ba dong hua jia / mingtian 10am kai Zoom huiyi", fg=TXT_MUTED, bg=BG_CARD, font=("Consolas", 11))
        self.lbl_pinyin.pack(side="left")
        self.lbl_page = tk.Label(r1, text="0 / 0", fg=TXT_DIM, bg=BG_CARD, font=("Consolas", 10))
        self.lbl_page.pack(side="right")

        # Row 2: Mint-teal hero pill  [ 1  <top1>  [AI] ]
        r2 = tk.Frame(self.card, bg=BG_CARD)
        r2.pack(fill="x", pady=(0, 10))
        self.hero_pill = tk.Frame(r2, bg=PILL_AI, padx=12, pady=6)
        self.hero_pill.pack(side="left")
        self.lbl_hero_num = tk.Label(self.hero_pill, text="1", fg=PILL_AI_TEXT, bg=PILL_AI, font=("Consolas", 11, "bold"))
        self.lbl_hero_num.pack(side="left", padx=(0, 8))
        self.lbl_hero_txt = tk.Label(self.hero_pill, text="等待输入...", fg=PILL_AI_TEXT, bg=PILL_AI, font=("Microsoft YaHei UI", 13, "bold"))
        self.lbl_hero_txt.pack(side="left", padx=(0, 10))
        self.lbl_badge = tk.Label(
            self.hero_pill, text="AI", fg=PILL_AI_TEXT, bg=PILL_AI,
            font=("Consolas", 9, "bold"), padx=5, pady=1,
            highlightbackground="#1B3A35", highlightthickness=1,
        )
        self.lbl_badge.pack(side="left")

        self.lbl_hint = tk.Label(r2, text="", fg=TXT_DIM, bg=BG_CARD, font=("Microsoft YaHei UI", 9))
        self.lbl_hint.pack(side="right")

        # Row 3: Horizontal secondary & prefix candidates 2..7
        self.r3 = tk.Frame(self.card, bg=BG_CARD)
        self.r3.pack(fill="x")
        self.row3_labels: List[tk.Label] = []

        # Quick test buttons at bottom
        qbar = tk.Frame(doc_wrap, bg=BG_APP)
        qbar.pack(fill="x", pady=(6, 0))
        tk.Label(qbar, text="一键试打样例：", fg=TXT_DIM, bg=BG_APP, font=("Microsoft YaHei UI", 9)).pack(side="left")
        samples = [
            ("短词多候选", "bupian"),
            ("英文补全", "jintian xiawu qu Starb"),
            ("双语品牌", "jintian qu xingbake he bei bing meishi"),
            ("新词 Gemini", "GPT nihao wo shi gemini"),
            ("无空格混输", "zhouliuxiawu3pmzaijingansiditiezhanExit3jian,xianqumaibeiFlatWhiteshaobing"),
        ]
        for title, txt in samples:
            tk.Button(
                qbar, text=title, bg="#22272D", fg=TXT_MAIN, activebackground="#2E363E", activeforeground=PILL_AI,
                relief="flat", padx=8, pady=3, font=("Microsoft YaHei UI", 8),
                command=lambda t=txt: self._fill_sample(t),
            ).pack(side="left", padx=4)

        # Key bindings
        self.entry.bind("<KeyRelease>", self._on_key_release)
        self.entry.bind("<Tab>", self._on_tab)
        self.entry.bind("<space>", self._on_space)
        self.entry.bind("<Return>", self._on_enter)
        self.entry.bind("<Escape>", self._on_esc)
        for d in "1234567":
            self.entry.bind(f"<Key-{d}>", lambda e, idx=int(d): self._on_digit(e, idx))

    def _load_engine_async(self):
        def _work():
            t0 = time.perf_counter()
            eng = EngineV3(self.onnx_dir, num_threads=4, beam_size=self.beam_size)
            ms = (time.perf_counter() - t0) * 1000
            self.engine = eng
            self.root.after(0, lambda: self.status_lbl.config(
                text=f"✅ {self.onnx_dir.name} INT8 就绪 ({ms:.0f}ms | 0MB显存)", fg=PILL_AI
            ))
        threading.Thread(target=_work, daemon=True).start()

    def _fill_sample(self, txt: str):
        self.entry.delete(0, tk.END)
        self.entry.insert(0, txt)
        self._schedule_infer(beam=self.beam_size)
        self.entry.focus_set()

    def _get_context(self) -> str:
        return self.doc_text.get("1.0", "end-1c")[-40:]

    def _commit_text(self, text: str, clear_entry: bool = True):
        if text:
            self.doc_text.insert(tk.END, text)
            self.doc_text.see(tk.END)
        if clear_entry:
            self.entry.delete(0, tk.END)
            self.cur_cands = []
            self.cur_row3 = []
            self._render_empty()

    def _render_empty(self):
        self.lbl_pinyin.config(text="等待输入...")
        self.lbl_page.config(text="0 / 0")
        self.lbl_hero_txt.config(text="等待输入...")
        self.lbl_hint.config(text="")
        for w in self.r3.winfo_children():
            w.destroy()

    def _on_esc(self, event):
        self.entry.delete(0, tk.END)
        self._render_empty()
        return "break"

    def _on_enter(self, event):
        raw = self.entry.get()
        if raw:
            self._commit_text(raw)
        else:
            self.doc_text.insert(tk.END, "\n")
        return "break"

    def _on_tab(self, event):
        raw = self.entry.get().strip()
        if not raw or self.engine is None:
            return "break"
        res = self._run_sync(raw, beam=self.beam_size)
        self._commit_text(res["pred"])
        return "break"

    def _on_space(self, event):
        now = time.perf_counter()
        raw = self.entry.get()
        mode = self.mode_var.get()

        # Mode A: WeChat/Sogou Space-to-Commit (double-space after commit inserts Chinese comma `，`)
        if mode == "A":
            if not raw.strip():
                if (now - self.last_space_commit_ts) < 0.65:
                    cur_doc = self.doc_text.get("1.0", "end-1c")
                    if cur_doc and cur_doc[-1] not in ("，", "。", "！", "？", ",", "."):
                        self.doc_text.insert(tk.END, "，")
                    self.last_space_commit_ts = 0.0
                    return "break"
                return None  # normal space when empty
            # If current #1 has CJK (not L0 English!), Space commits #1 immediately!
            if self.cur_cands and self.cur_route != "L0_EN_LOCK" and has_cjk(self.cur_cands[0]):
                res = self._run_sync(raw.strip(), beam=self.beam_size)
                self._commit_text(res["pred"])
                self.last_space_commit_ts = now
                return "break"
            return None  # Pure English word -> keep literal space so user can type "Flat White"!

        # Mode B: Word-spaced typing (single Space stays in buffer; double-Space commits full sentence!)
        if raw.endswith(" ") and (now - self.last_space_buf_ts) < 0.45 and raw.strip():
            res = self._run_sync(raw.strip(), beam=self.beam_size)
            self._commit_text(res["pred"])
            self.last_space_buf_ts = 0.0
            return "break"
        self.last_space_buf_ts = now
        return None

    def _on_digit(self, event, idx: int):
        raw = self.entry.get()
        if not raw or not self.cur_cands:
            return None
        # Allow digit selection when in Chinese/mixed mode OR when English word predictions are shown in Row 3 (unless typing a number like 9pm/1080p)
        if raw and raw[-1].isdigit():
            return None
        if self.cur_route == "L0_EN_LOCK" and not self.cur_row3:
            return None
        if idx == 1:
            self._commit_text(self.cur_cands[0])
            return "break"
        r3_idx = idx - 2
        if 0 <= r3_idx < len(self.cur_row3):
            chosen = self.cur_row3[r3_idx]
            self._commit_text(chosen)
            return "break"
        return None

    def _on_key_release(self, event):
        if event.keysym in ("Tab", "Return", "Escape", "Shift_L", "Shift_R", "Control_L", "Control_R"):
            return
        raw = self.entry.get().strip()
        if not raw:
            self._render_empty()
            return
        # Adaptive beam on ultra-fast v6 (8+2L): short/medium phrases run full beam=6 in 15-40ms for 6-7 WeChat-style candidates!
        live_beam = 6 if len(raw) <= 24 else 3
        self._schedule_infer(beam=live_beam)

    def _apply_local_polish(self, txt: str, raw: str) -> str:
        t = normalize_mixed_proper_nouns(txt, raw) if self.postproc_var.get() else txt
        return self.user_dict.apply(t, raw)

    def _run_sync(self, raw: str, beam: int):
        res = self.engine.predict(raw, context=self._get_context(), beam_size=beam, use_cache=True)
        if res.get("route") != "L0_EN_LOCK":
            res = dict(res)
            res["pred"] = self._apply_local_polish(str(res["pred"]), raw)
            res["candidates"] = [self._apply_local_polish(str(c), raw) for c in res.get("candidates", [])]
        return res

    def _schedule_infer(self, beam: int = 1):
        if self.engine is None:
            return
        raw = self.entry.get().strip()
        if not raw:
            return
        self.req_seq += 1
        my_seq = self.req_seq
        ctx = self._get_context()
        use_pp = self.postproc_var.get()

        def _work():
            res = self.engine.predict(raw, context=ctx, beam_size=beam, use_cache=True)
            if res.get("route") != "L0_EN_LOCK":
                res = dict(res)
                if use_pp:
                    res["pred"] = self.user_dict.apply(normalize_mixed_proper_nouns(str(res["pred"]), raw), raw)
                    res["candidates"] = [self.user_dict.apply(normalize_mixed_proper_nouns(str(c), raw), raw) for c in res.get("candidates", [])]
                else:
                    res["pred"] = self.user_dict.apply(str(res["pred"]), raw)
                    res["candidates"] = [self.user_dict.apply(str(c), raw) for c in res.get("candidates", [])]
            if my_seq == self.req_seq:
                self.root.after(0, lambda: self._render_result(raw, res))

        threading.Thread(target=_work, daemon=True).start()

    def _render_result(self, raw: str, res: dict):
        cands = list(res.get("candidates", [raw]))
        route = str(res.get("route", "L2_SLM_MIX"))
        ms = float(res.get("latency_ms", 0.0))
        self.cur_cands = cands
        self.cur_route = route
        full_en_sug, word_en_sug = self.en_pred.suggest_for_input(raw, cands[0] if cands else "")
        self.cur_row3 = _build_secondary_candidates(cands, route, full_en_sug, word_en_sug)

        self.lbl_pinyin.config(text=raw)
        total_shown = 1 + len(self.cur_row3)
        self.lbl_page.config(text=f"1 / {total_shown}   ·   {ms:.0f} ms")

        is_en = (route == "L0_EN_LOCK") or (not has_cjk(cands[0]))
        pill_bg = PILL_EN if is_en else PILL_AI
        pill_fg = PILL_EN_TEXT if is_en else PILL_AI_TEXT
        badge_txt = "EN" if is_en else "AI"

        self.hero_pill.config(bg=pill_bg)
        self.lbl_hero_num.config(bg=pill_bg, fg=pill_fg)
        self.lbl_hero_txt.config(text=cands[0], bg=pill_bg, fg=pill_fg)
        self.lbl_badge.config(text=badge_txt, bg=pill_bg, fg=pill_fg, highlightbackground=pill_fg)

        mode = self.mode_var.get()
        if is_en:
            self.lbl_hint.config(text="L0 英文直通 · Space 保持空格")
        elif mode == "A":
            self.lbl_hint.config(text="Space / Tab 上屏 · 双击空格补，")
        else:
            self.lbl_hint.config(text="Tab / 双击空格上屏 · Space 词间空格")

        for w in self.r3.winfo_children():
            w.destroy()
        for i, txt in enumerate(self.cur_row3, start=2):
            item = tk.Frame(self.r3, bg=BG_CARD)
            item.pack(side="left", padx=(0, 14))
            tk.Label(item, text=str(i), fg=TXT_DIM, bg=BG_CARD, font=("Consolas", 10)).pack(side="left", padx=(0, 4))
            lbl = tk.Label(item, text=txt, fg=TXT_MAIN, bg=BG_CARD, font=("Microsoft YaHei UI", 12), cursor="hand2")
            lbl.pack(side="left")
            lbl.bind("<Button-1>", lambda e, t=txt: self._commit_text(t))


def main():
    if (ROOT / "onnx_v6_prod" / "model_a_encoder_int8.onnx").exists():
        default_dir = ROOT / "onnx_v6_prod"
    elif (ROOT / "onnx_v5_prod" / "model_a_encoder_int8.onnx").exists():
        default_dir = ROOT / "onnx_v5_prod"
    elif (ROOT / "onnx_v4_prod" / "model_a_encoder_int8.onnx").exists():
        default_dir = ROOT / "onnx_v4_prod"
    else:
        default_dir = ROOT / "onnx_v3_prod"
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx-dir", type=str, default=str(default_dir))
    ap.add_argument("--beam", type=int, default=4)
    args = ap.parse_args()
    root = tk.Tk()
    DarkFloatingIMEBench(root, Path(args.onnx_dir), args.beam)
    root.mainloop()


if __name__ == "__main__":
    main()
