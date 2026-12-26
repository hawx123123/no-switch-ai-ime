# -*- coding: utf-8 -*-
"""Zero-cost Local User Lexicon / Hot-Word Override (< 0.1ms, editable JSON).
Lets the user immediately add brand-new personal/modern terms (e.g. 豆包, Gemini, 扳指钟离, RoadStudio)
without ever waiting for a cloud retrain. Applied ONLY when the raw input explicitly contains the
matching pinyin/brand trigger (never triggers blindly!).
"""
from __future__ import annotations
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

DEFAULT_USER_DICT = {
    "description": "个人词库热更新表：当输入包含 trigger_pinyin 时，将常见误转词 wrong_forms 修正为 target（仅作用于中文/混输路由，绝不碰 L0 纯英文/代码）。",
    "rules": [
        {"trigger": "gemini", "wrong": ["个迷你", "哥迷你", "格迷你", "给迷你"], "target": "Gemini"},
        {"trigger": "doubao", "wrong": ["都爆", "都报", "逗包", "兜包"], "target": "豆包"},
        {"trigger": "deepseek", "wrong": ["低普西克", "地普西克"], "target": "DeepSeek"},
        {"trigger": "kimi", "wrong": ["基米", "奇米"], "target": "Kimi"},
        {"trigger": "claude", "wrong": ["克劳德"], "target": "Claude"},
    ],
}


class UserLexicon:
    def __init__(self, json_path: Path):
        self.json_path = json_path
        self._mtime = 0.0
        self.rules: List[Tuple[str, List[str], str]] = []
        if not self.json_path.exists():
            self.json_path.write_text(json.dumps(DEFAULT_USER_DICT, ensure_ascii=False, indent=2), encoding="utf-8")
        self._reload_if_changed()

    def _reload_if_changed(self) -> None:
        try:
            mt = self.json_path.stat().st_mtime
            if mt != self._mtime:
                data = json.loads(self.json_path.read_text(encoding="utf-8"))
                self.rules = [
                    (str(r["trigger"]).lower(), [str(w) for w in r.get("wrong", [])], str(r["target"]))
                    for r in data.get("rules", [])
                    if r.get("trigger") and r.get("target")
                ]
                self._mtime = mt
        except Exception:
            pass

    def apply(self, text: str, raw_input: str) -> str:
        if not text or not raw_input:
            return text
        self._reload_if_changed()
        raw_compact = re.sub(r"[\s']+", "", raw_input).lower()
        out = text
        for trig, wrongs, tgt in self.rules:
            if trig in raw_compact:
                for w in wrongs:
                    if w in out:
                        out = out.replace(w, tgt)
        return out
