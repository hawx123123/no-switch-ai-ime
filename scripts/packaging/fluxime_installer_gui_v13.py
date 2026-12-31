# -*- coding: utf-8 -*-
"""流韵输入法 · FluxIME v13.0 统一单脑旗舰版一键安装与静默自启配置器（纯 CPU C++ GGUF · 0 显存 · 无黑框 · 单实例互斥）"""
from __future__ import annotations

import subprocess
import sys
import threading
import time
import urllib.request
import winreg
import tkinter as tk
from tkinter import messagebox
from pathlib import Path

APP_DIR = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parents[1]
FLUX_EXE = APP_DIR / "FluxIME.exe"
TSF_SETUP = APP_DIR / "TSF原生壳安装器" / "FluxIME_Setup_v1.0.0.exe"
RUN_REG_PATH = r"Software\Microsoft\Windows\CurrentVersion\Run"
RUN_REG_NAME = "FluxIME_Backend"
CREATE_NO_WINDOW = 0x08000000


def _check_bridge_health() -> bool:
    try:
        with urllib.request.urlopen("http://127.0.0.1:18765/health", timeout=0.6) as r:
            return r.status == 200
    except Exception:
        return False


def _kill_existing_fluxime():
    for img in ("FluxIME.exe", "FluxIME_绿色体验版.exe"):
        try:
            subprocess.run(
                ["taskkill", "/F", "/IM", img],
                creationflags=CREATE_NO_WINDOW,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except Exception:
            pass


def _set_autostart(enable: bool, cmd: str = ""):
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_REG_PATH, 0, winreg.KEY_SET_VALUE) as key:
            if enable and cmd:
                winreg.SetValueEx(key, RUN_REG_NAME, 0, winreg.REG_SZ, cmd)
            else:
                try:
                    winreg.DeleteValue(key, RUN_REG_NAME)
                except FileNotFoundError:
                    pass
    except Exception:
        pass


class InstallerApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("流韵输入法 · FluxIME v13.0 统一单脑旗舰版")
        self.root.geometry("560x430")
        self.root.resizable(False, False)
        self.root.configure(bg="#F8F9FA")
        try:
            ico = APP_DIR / "assets" / "fluxime_cn.ico"
            if ico.exists():
                self.root.iconbitmap(str(ico))
        except Exception:
            pass

        tk.Label(
            root, text="流韵输入法 · FluxIME v13.0 统一单脑", bg="#F8F9FA", fg="#1A73E8", font=("Microsoft YaHei UI", 17, "bold")
        ).pack(pady=(22, 4))
        tk.Label(
            root,
            text="105.2M 中英统一单脑 GGUF (C++ llama.cpp AVX2) · 零 ONNX · 内存直降近半 · 0 显存",
            bg="#F8F9FA",
            fg="#5F6368",
            font=("Microsoft YaHei UI", 9),
        ).pack(pady=(0, 16))

        self.status_var = tk.StringVar(value="检测后台引擎状态中...")
        self.lbl_st = tk.Label(
            root, textvariable=self.status_var, bg="#FFFFFF", fg="#1A73E8", font=("Microsoft YaHei UI", 9), padx=12, pady=8,
            highlightbackground="#D2DAE2", highlightthickness=1,
        )
        self.lbl_st.pack(fill="x", padx=28, pady=(0, 16))

        btn_cfg = dict(font=("Microsoft YaHei UI", 10, "bold"), bd=0, cursor="hand2", pady=11)

        tk.Button(
            root,
            text="一键安装原生 TSF 输入法 + 开启静默开机自启（推荐）",
            bg="#1A73E8",
            fg="#FFFFFF",
            activebackground="#1557B0",
            activeforeground="#FFFFFF",
            command=self.install_tsf_and_start,
            **btn_cfg,
        ).pack(fill="x", padx=28, pady=6)

        tk.Button(
            root,
            text="免安装：以独立便携托盘模式启动（经典白皮肤）",
            bg="#E8F0FE",
            fg="#1967D2",
            activebackground="#D2E3FC",
            activeforeground="#174EA6",
            command=self.launch_portable_tray,
            **btn_cfg,
        ).pack(fill="x", padx=28, pady=6)

        tk.Button(
            root,
            text="仅重启/拉起静默 AI 后台服务（无托盘图标、不双开）",
            bg="#F1F3F4",
            fg="#202124",
            activebackground="#E8EAED",
            activeforeground="#202124",
            command=self.restart_silent_backend,
            **btn_cfg,
        ).pack(fill="x", padx=28, pady=6)

        tk.Button(
            root,
            text="停止后台服务并取消开机自启",
            bg="#FCE8E6",
            fg="#C5221F",
            activebackground="#FAD2CF",
            activeforeground="#A50E0E",
            command=self.stop_and_clean,
            **btn_cfg,
        ).pack(fill="x", padx=28, pady=(12, 6))

        tk.Label(
            root,
            text="提示：安装原生 TSF 后按 Win+Space 切换到「流韵输入法」即可直接打字，全程无黑框。",
            bg="#F8F9FA",
            fg="#5F6368",
            font=("Microsoft YaHei UI", 8),
        ).pack(side="bottom", pady=14)

        self._refresh_status()

    def _refresh_status(self):
        alive = _check_bridge_health()
        if alive:
            self.status_var.set("● AI 后台引擎运行中（127.0.0.1:18765 就绪，无重复实例）")
            self.lbl_st.configure(fg="#137333")
        else:
            self.status_var.set("○ AI 后台引擎尚未启动（点击上方按钮一键配置并静默拉起）")
            self.lbl_st.configure(fg="#B06000")

    def _launch_silent_backend_async(self, done_msg: str):
        def _run():
            _kill_existing_fluxime()
            time.sleep(0.3)
            if not FLUX_EXE.exists():
                self.root.after(0, lambda: messagebox.showerror("缺少主程序", f"未找到 {FLUX_EXE}"))
                return
            cmd = f'"{FLUX_EXE}" --bridge-only'
            _set_autostart(True, cmd)
            subprocess.Popen([str(FLUX_EXE), "--bridge-only"], cwd=str(APP_DIR), creationflags=CREATE_NO_WINDOW)
            for _ in range(30):
                time.sleep(0.5)
                if _check_bridge_health():
                    break
            self.root.after(0, self._refresh_status)
            self.root.after(0, lambda: messagebox.showinfo("配置完成", done_msg))

        self.status_var.set("正在加载 v13.0 统一单脑 GGUF 模型并静默启动后台服务（约 1–2 秒）...")
        self.lbl_st.configure(fg="#1A73E8")
        threading.Thread(target=_run, daemon=True).start()

    def install_tsf_and_start(self):
        def _run():
            if TSF_SETUP.exists():
                self.root.after(0, lambda: self.status_var.set("正在运行 Windows 原生 TSF 壳安装程序，请在弹窗中完成安装..."))
                try:
                    subprocess.run([str(TSF_SETUP)], cwd=str(TSF_SETUP.parent), check=False)
                except Exception as e:
                    self.root.after(0, lambda: messagebox.showwarning("TSF 安装提示", f"调用 TSF 安装器失败：{e}"))
            self.root.after(
                0,
                lambda: self._launch_silent_backend_async(
                    "流韵输入法 v13.0 统一单脑旗舰版已完成安装与开机静默自启配置！\n\n"
                    "现在按 Win + Space 切换到「流韵输入法」即可直接打字，\n"
                    "后台已以纯静默无托盘模式运行，以后开机自动就绪。"
                ),
            )

        threading.Thread(target=_run, daemon=True).start()

    def restart_silent_backend(self):
        self._launch_silent_backend_async("流韵 v13.0 统一单脑静默 AI 后台服务已重启就绪（已启用开机自启，无重复图标）。")

    def launch_portable_tray(self):
        _kill_existing_fluxime()
        time.sleep(0.25)
        if not FLUX_EXE.exists():
            messagebox.showerror("缺少主程序", f"未找到 {FLUX_EXE}")
            return
        subprocess.Popen([str(FLUX_EXE)], cwd=str(APP_DIR), creationflags=CREATE_NO_WINDOW)
        self.status_var.set("已启动独立便携托盘模式（请保持 Windows 语言栏在 ENG 英文状态）")
        self.lbl_st.configure(fg="#137333")

    def stop_and_clean(self):
        _kill_existing_fluxime()
        _set_autostart(False)
        self._refresh_status()
        messagebox.showinfo("已停止", "已停止流韵后台服务并移除开机自启（如需卸载 TSF 壳请在 Windows 设置 → 应用 中卸载）。")


def main():
    root = tk.Tk()
    InstallerApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
