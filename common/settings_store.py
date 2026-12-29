# -*- coding: utf-8 -*-
"""Persistent Settings Store for FluxIME (`settings.json`) — Google Pinyin Restraint Defaults.
Features atomic temp+replace saves, enum validation, `%APPDATA%\\FluxIME` read-only fallback,
and clean split of `extra_cad_exes` vs `extra_game_exes` (backwards-compatible with legacy keys)."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Set

DEFAULT_SETTINGS: Dict[str, Any] = {
    "enabled": True,
    "preedit_mode": True,              # Desktop apps: hold letters in card (0 backspaces!)
    "commit_mode": "space_and_tab",    # "space_and_tab" | "tab_and_dblspace"
    "page_keys": "minus_equal",        # "minus_equal" (- / =+) | "bracket" ([ / ]) | "none"
    "digit_pick": True,                # Top-row 1..5 picks candidate on current page
    "fallback_hotkey": "none",         # Google Pinyin restraint: off by default ("none" | "alt_q" | "alt_w" | "f9")
    "auto_yield_cn_ime": True,         # Auto-sleep when Sogou/WeChat/MS Pinyin is in Chinese mode
    "game_chat_gate": "enter_only",    # "enter_only" | "enter_y_t" | "always"
    "extra_cad_exes": "",              # Comma-separated custom CAD/DCC EXEs (0ms direct passthrough)
    "extra_game_exes": "",             # Comma-separated custom Game EXEs (Enter chat gate)
    "extra_cad_game_exes": "",         # Legacy fallback (routed safely to CAD if non-empty)
    "enable_v_mode": True,             # Strict `v` mode (`v128*64`, `v1234`, `vrq`, `vsj`, `vxq` — ZERO CAD/EN conflict!)
    "enable_date_shortcuts": False,    # Off by default so `sj`/`rq`/`xq` never hijack `手机`/`人群`/`需求`! (Use `vsj`/`vrq`/`vxq`!)
    "enable_emoji": False,             # Google Pinyin restraint: off by default so Page 1 stays 100% pure text!
    "enable_word_pick": True,          # `[` / `]` 以词定字 when candidate popup is open (bypassed if page_keys=='bracket')
    "smart_zh_punct": True,            # Google Pinyin smart Chinese punctuation (`, . ? ! ; :` after CJK -> `，。？！；：`)
    "double_pinyin": "none",           # Kept for backwards-compat ("none" default)
    "fuzzy_zh_z": False,
    "fuzzy_ch_c": False,
    "fuzzy_sh_s": False,
    "fuzzy_n_l": False,
    "fuzzy_f_h": False,
    "fuzzy_an_ang": False,
    "fuzzy_en_eng": False,
    "fuzzy_in_ing": False,
}

_VALID_ENUMS: Dict[str, Set[str]] = {
    "commit_mode": {"space_and_tab", "tab_and_dblspace", "tab_only", "dblspace_only"},
    "page_keys": {"minus_equal", "comma_period", "bracket", "none"},
    "fallback_hotkey": {"none", "alt_q", "alt_w", "f9"},
    "game_chat_gate": {"enter_only", "enter_y_t", "always"},
    "double_pinyin": {"none", "xiaohe", "zrm", "ms", "sogou"},
}


def _resolve_writable_settings_path(path: Path) -> Path:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        probe = path.parent / f".fluxime_stest_{os.getpid()}"
        probe.write_text("1", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return path
    except Exception:
        appdata = os.environ.get("APPDATA") or str(Path.home())
        fb_dir = Path(appdata) / "FluxIME"
        fb_dir.mkdir(parents=True, exist_ok=True)
        return fb_dir / path.name


class SettingsStore:
    def __init__(self, path: str | Path):
        self.path = _resolve_writable_settings_path(Path(path))
        self.data: Dict[str, Any] = dict(DEFAULT_SETTINGS)
        self.load()

    def _validate(self, k: str, v: Any) -> Any:
        if k in _VALID_ENUMS:
            return v if str(v) in _VALID_ENUMS[k] else DEFAULT_SETTINGS[k]
        if isinstance(DEFAULT_SETTINGS[k], bool):
            return bool(v)
        return v

    def load(self) -> Dict[str, Any]:
        self.data = dict(DEFAULT_SETTINGS)
        if self.path.exists():
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    for k, v in raw.items():
                        if k in DEFAULT_SETTINGS:
                            self.data[k] = self._validate(k, v)
            except Exception:
                pass
        return self.data

    def save(self) -> None:
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        try:
            tmp.write_text(json.dumps(self.data, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(str(tmp), str(self.path))
        except Exception:
            try:
                tmp.unlink(missing_ok=True)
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
                self.data[k] = self._validate(k, v)
        self.save()

    @staticmethod
    def _parse_exe_str(raw: str) -> Set[str]:
        out: Set[str] = set()
        for part in str(raw or "").replace("，", ",").replace(";", ",").split(","):
            s = part.strip().lower()
            if s:
                if not s.endswith(".exe"):
                    s += ".exe"
                out.add(s)
        return out

    def parse_extra_cad_exes(self) -> Set[str]:
        # Route legacy `extra_cad_game_exes` safely to CAD (direct 0ms passthrough, never trapping CAD under Enter-gate!)
        return self._parse_exe_str(self.data.get("extra_cad_exes", "")) | self._parse_exe_str(
            self.data.get("extra_cad_game_exes", "")
        )

    def parse_extra_game_exes(self) -> Set[str]:
        return self._parse_exe_str(self.data.get("extra_game_exes", ""))

    def parse_extra_exes(self) -> Set[str]:
        """Backwards-compatible union helper."""
        return self.parse_extra_cad_exes() | self.parse_extra_game_exes()
