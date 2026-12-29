# -*- coding: utf-8 -*-
"""Persistent Settings Store for No-Switch AI IME (`settings.json`)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

DEFAULT_SETTINGS: Dict[str, Any] = {
    "enabled": True,
    "preedit_mode": True,              # Desktop apps: hold letters in card (0 backspaces!)
    "commit_mode": "space_and_tab",    # "space_and_tab" | "tab_and_dblspace" | "tab_only" | "dblspace_only"
    "page_keys": "minus_equal",        # "minus_equal" (- / =+) | "comma_period" (, / .) | "bracket" ([ / ]) | "none"
    "digit_pick": True,                # Top-row 1..7 picks candidate on current page
    "fallback_hotkey": "alt_q",        # "alt_q" | "alt_w" | "f9" | "none"
    "auto_yield_cn_ime": True,         # Auto-sleep when Sogou/WeChat/MS Pinyin is in Chinese mode
    "game_chat_gate": "enter_only",    # "enter_only" | "enter_y_t" | "always"
    "extra_cad_game_exes": "",         # Comma-separated custom game/CAD EXEs (e.g. "mygame.exe, solidworks.exe")
    "enable_v_mode": True,             # WeChat/Google `v` mode (strictly `^v[0-9]...`: calc/RMB/date; ZERO CAD/EN conflict!)
    "enable_date_shortcuts": True,     # Dynamic `rq` / `sj` / `xq` date/time shortcuts (bypassed in CAD/Game)
    "enable_emoji": True,              # Trailing Emoji hints (never steals Candidate #1-#2, bypassed in CAD/Game)
    "enable_word_pick": True,          # `[` / `]` 以词定字 when candidate popup is open (bypassed if page_keys=='bracket')
    "double_pinyin": "none",           # "none" (全拼) | "xiaohe" | "zrm" | "ms" | "sogou"
    "fuzzy_zh_z": False,               # Southern fuzzy pinyin (ALL default OFF -> zero impact on standard Mandarin!)
    "fuzzy_ch_c": False,
    "fuzzy_sh_s": False,
    "fuzzy_n_l": False,
    "fuzzy_f_h": False,
    "fuzzy_an_ang": False,
    "fuzzy_en_eng": False,
    "fuzzy_in_ing": False,
}


class SettingsStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.data: Dict[str, Any] = dict(DEFAULT_SETTINGS)
        self.load()

    def load(self) -> Dict[str, Any]:
        self.data = dict(DEFAULT_SETTINGS)
        if self.path.exists():
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    for k, v in raw.items():
                        if k in DEFAULT_SETTINGS:
                            self.data[k] = v
            except Exception:
                pass
        return self.data

    def save(self) -> None:
        try:
            self.path.write_text(json.dumps(self.data, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass

    def reset(self) -> Dict[str, Any]:
        self.data = dict(DEFAULT_SETTINGS)
        self.save()
        return self.data

    def get(self, key: str, default: Any = None) -> Any:
        return self.data.get(key, DEFAULT_SETTINGS.get(key, default))

    def set_many(self, updates: Dict[str, Any]) -> None:
        for k, v in updates.items():
            if k in DEFAULT_SETTINGS:
                self.data[k] = v
        self.save()

    def parse_extra_exes(self) -> set[str]:
        raw = str(self.data.get("extra_cad_game_exes", "") or "")
        out = set()
        for part in raw.replace("，", ",").replace(";", ",").split(","):
            s = part.strip().lower()
            if s:
                if not s.endswith(".exe"):
                    s += ".exe"
                out.add(s)
        return out
