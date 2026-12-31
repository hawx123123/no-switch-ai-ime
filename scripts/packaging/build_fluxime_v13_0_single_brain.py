# -*- coding: utf-8 -*-
"""Build 流韵输入法 · FluxIME v13.0 统一单脑正式发布包（绿色免安装体验版 + 含 TSF 原生壳一键安装旗舰版）
彻底告别 3-ONNX 三擎拼接（546 MB 内存 / 410 MB 安装包），升级为原生 C++ llama.cpp 统一双语单脑：
  1. `gguf_v13_single_brain/uer102m_bi_q8_0.gguf` (108.1 MB Q8_0, 105.2M 参, 25,216 中英统一词表, 460M 高纯双语语料续训)
  2. `gguf_v13_single_brain/llama_bin/` (原生 C++ llama.dll AVX2+VNNI, 零 ONNX Runtime, 0 MB 显存, ~285 MB 总内存)
  3. 完整保留：统一 6 标量 Noisy-Channel WFST、反引号 `` ` `` 免 Shift 钉选、双空格混输、Guaranteed Bilingual Slot #2、
     1-Shot Span 级自学习、逐窗口 24 字上下文记忆、Smart IDE 无感中文提示、v 模式计算/日期与 Rime Lite + 词频库！
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE_DIR = ROOT.parent
BP_DIR = ROOT / "build_portable"
TSF_DELIVERY = BASE_DIR / "FluxIME_TSF原生壳_v1.0_交付_2026-12-28"

PORTABLE_DIR = BP_DIR / "流韵输入法_FluxIME_v13.1_统一单脑_绿色免安装体验版"
PORTABLE_ZIP = BASE_DIR / "流韵输入法_FluxIME_v13.1_统一单脑_绿色免安装体验版_2026-12-31.zip"

FLAGSHIP_DIR = BP_DIR / "流韵输入法_FluxIME_v13.1_统一单脑_一键安装旗舰版_含TSF原生壳"
FLAGSHIP_ZIP = BASE_DIR / "流韵输入法_FluxIME_v13.1_统一单脑_一键安装旗舰版_含TSF原生壳_2026-12-31.zip"

REL_DIR = BASE_DIR / "release_assets_v0.13.1"


def zip_dir(src: Path, dst_zip: Path, compress_level: int = 4):
    t0 = time.perf_counter()
    with zipfile.ZipFile(dst_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=compress_level) as zf:
        for p in sorted(src.rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(src.parent).as_posix())
    print(f"[ZIP] {dst_zip.name} = {dst_zip.stat().st_size/1024/1024:.2f} MB in {time.perf_counter()-t0:.1f}s", flush=True)


def assemble_bundle(dst: Path, gguf_src: Path, vocab_src: Path, include_tsf: bool):
    if dst.exists():
        shutil.rmtree(dst)
    dist_src = BP_DIR / "dist" / "FluxIME_v13"
    shutil.copytree(dist_src, dst)
    old_exe = dst / "FluxIME_v13.exe"
    new_exe = dst / ("FluxIME.exe" if include_tsf else "FluxIME_绿色体验版.exe")
    if old_exe.exists():
        old_exe.rename(new_exe)

    # 1. Assets: 3-state tray icons + SQLite jianpin + SQLite word_freq_zh
    dst_assets = dst / "assets"
    dst_assets.mkdir(parents=True, exist_ok=True)
    for af in (ROOT / "assets").iterdir():
        if af.is_file() and not af.name.endswith(".json.gz"):
            shutil.copy2(af, dst_assets / af.name)

    # 2. Pluggable `dicts/` personal & domain lexicon folder
    if (ROOT / "dicts").exists():
        shutil.copytree(ROOT / "dicts", dst / "dicts", dirs_exist_ok=True)

    # 3. Single-Brain v13.0 Model: ONE 108 MB UER-102M-Bi Q8_0 GGUF + vocab + purged py_table + native llama.dll!
    m_dst = dst / "gguf_v13_single_brain"
    m_dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(gguf_src, m_dst / "uer102m_bi_q8_0.gguf")
    shutil.copy2(vocab_src, m_dst / "vocab.txt")
    shutil.copy2(ROOT / "onnx_v12_unified" / "v12_unified_vocab_12288.json", m_dst / "py_table.json")

    llama_dst = m_dst / "llama_bin"
    llama_dst.mkdir(parents=True, exist_ok=True)
    llama_src = ROOT / "raw_cache" / "llama_cpp_win_avx2"
    for dll_p in llama_src.glob("*.dll"):
        nm = dll_p.name.lower()
        if nm in ("llama.dll", "ggml.dll", "ggml-base.dll", "libomp.dll") or nm.startswith("ggml-cpu-"):
            shutil.copy2(dll_p, llama_dst / dll_p.name)

    # 4. Pruned 19 MB Rime Lite dictionary ONLY (for 1-2 syl 105-char recall)
    rime_dst = dst / "rime_pack"
    ws_dst = rime_dst / "wanxiang_ws"
    (ws_dst / "build").mkdir(parents=True, exist_ok=True)
    (ws_dst / "logs").mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "raw_cache" / "rime_lmdg" / "librime_bin" / "dist" / "lib" / "rime.dll", rime_dst / "rime.dll")

    lite_src = ROOT / "raw_cache" / "rime_lmdg" / "wanxiang_lite_ws"
    shutil.copy2(lite_src / "default.yaml", ws_dst / "default.yaml")
    shutil.copy2(lite_src / "wx_clean.schema.yaml", ws_dst / "wx_clean.schema.yaml")
    for bfn in ("default.yaml", "wx_clean.schema.yaml", "wanxiang.table.bin", "wanxiang.reverse.bin", "wx_clean.prism.bin"):
        bf = lite_src / "build" / bfn
        if bf.exists():
            shutil.copy2(bf, ws_dst / "build" / bfn)

    if (ROOT / "user_dict.json").exists():
        shutil.copy2(ROOT / "user_dict.json", dst / "user_dict.json")

    if include_tsf:
        shutil.copy2(BP_DIR / "dist" / "FluxIME_一键安装配置.exe", dst / "FluxIME_一键安装配置.exe")
        tsf_out = dst / "TSF原生壳安装器"
        tsf_out.mkdir(parents=True, exist_ok=True)
        for src_f in (
            TSF_DELIVERY / "FluxIME_Setup_v1.0.0.exe",
            TSF_DELIVERY / "双架构DLL" / "FluxIME_PipeTest.exe",
        ):
            if src_f.exists():
                shutil.copy2(src_f, tsf_out / src_f.name)

    readme = (
        """流韵输入法 · FluxIME v13.0 统一单脑旗舰版（原生 C++ llama.cpp · 0 显存 · 零 ONNX · 经典白皮肤）
========================================================================================================

一、版本选择与快速上手
  1. 【绿色免安装体验版】（解压即用，零注册表、零系统侵入）：
     - 解压到任意文件夹，双击 `FluxIME_绿色体验版.exe` 即可直接挂在 Windows 英文输入法（ENG）上使用；
     - 不想用了右键右下角托盘图标 →「彻底退出」，系统瞬间恢复原样，无需重启！
  2. 【含 TSF 原生壳一键安装旗舰版】（Windows 系统级输入法体验）：
     - 解压后双击 `FluxIME_一键安装配置.exe`，点击「一键安装原生 TSF 输入法 + 开启静默开机自启」；
     - 也可随时点击「免安装：以独立便携托盘模式启动」体验完整便携模式。

二、v13.0 统一单脑革命性升级（彻底退役 3-ONNX 拼接架构）
  1. 一个 108 MB `UER-102M-Bi` 双语单脑取代 335 MB 三模型拼接：
     - 105.2M 参中英统一词表（25,216 tokens：单字汉字 + 4,088 大小写英文/品牌/技术词 + A–Z），经 460M 高纯双语语料续训；
     - 原生 C++ `llama.cpp` AVX2+VNNI 推理 + 增量按键 KV 复用，**彻底移除 ONNX Runtime**：
       * 体积直降 **>55%**（~410 MB → ~180 MB）
       * 内存直降近半（546 MB → ~285 MB，0 MB 显存）
       * 一步直出 105M 语义精度，彻底消除二阶段候选跳变闪烁！
  2. 彻底根治中英混输与免 Shift 核心痛点：
     - 统一 6 标量 Noisy-Channel WFST 词图：单字母地铁口（A–Z 全字母）、品牌/技术词粘连（`woxianghestarb`→`我想喝Starbucks`、`xiufubug`→`修复bug`、`woyongcursorxiepythondaima`→`我用Cursor写Python代码`）、英文 1-edit 纠错（`recive`→`receive`）全部原生联合打分；
     - **反引号 `` ` `` 免 Shift 行内钉选**：在任意拼音中用 `` ` `` 包裹英文即可 100% 强制保留，例如 ``wohenaikan`ai`duanju`` → `我很爱看AI短剧`；
     - **双空格混输识别**：`wohenaikan  ai  duanju` → `我很爱看AI短剧`；
     - **保底双语 2 号位（Guaranteed Bilingual Slot #2）**：面对 `爱短剧 / AI短剧`、`饿口 / E口` 等天然撞音区，始终把另一语种最优解留在第 2 候选位，按 `2` 即可选出；
     - **1-Shot 片段级自学习**：选一次 `我很爱看AI短剧`，自动提炼 `ai短剧` 片段写回词图，下次随手直敲即首位！
     - **逐窗口 24 字滚窗上下文 + Smart IDE 无感中文提示**：不同窗口独立记住上下文；VS Code/Cursor/终端中写代码零拦截，敲中文长拼音自动浮现、按 `Tab` 一键上屏。
"""
    )
    (dst / "使用说明.txt").write_text(readme, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", default=str(ROOT / "gguf_v14_uer_bi_full" / "uer102m_bi_q8_0.gguf"))
    ap.add_argument("--vocab", default=str(ROOT / "ckpt_v14_uer_bi_full" / "vocab.txt"))
    ap.add_argument("--portable-only", action="store_true")
    args = ap.parse_args()

    gguf_src = Path(args.gguf)
    vocab_src = Path(args.vocab)
    assert gguf_src.exists(), f"Missing GGUF: {gguf_src}"
    assert vocab_src.exists(), f"Missing vocab: {vocab_src}"

    t_all = time.perf_counter()
    pyinstaller = ROOT / ".venv" / "Scripts" / "pyinstaller.exe"

    print("[1/6] Running PyInstaller for FluxIME v13.1 Single-Brain Core (ZERO onnxruntime!)...", flush=True)
    subprocess.run([str(pyinstaller), "--noconfirm", "FluxIME_v13.spec"], cwd=str(BP_DIR), check=True)

    if not args.portable_only:
        print("[2/6] Building v13.1 GUI Installer EXE (FluxIME_一键安装配置.exe)...", flush=True)
        ico_p = ROOT / "assets" / "fluxime_cn.ico"
        cmd_inst = [str(pyinstaller), "--noconfirm", "--onefile", "--windowed", "--name", "FluxIME_一键安装配置"]
        if ico_p.exists():
            cmd_inst += ["--icon", str(ico_p)]
        cmd_inst.append("fluxime_installer_gui_v13.py")
        subprocess.run(cmd_inst, cwd=str(BP_DIR), check=True)
    else:
        print("[2/6] Skipping GUI Installer (--portable-only)...", flush=True)

    print("[3/6] Assembling Single-Brain bundle(s)...", flush=True)
    assemble_bundle(PORTABLE_DIR, gguf_src, vocab_src, include_tsf=False)
    if not args.portable_only:
        assemble_bundle(FLAGSHIP_DIR, gguf_src, vocab_src, include_tsf=True)

    targets = [("PORTABLE", PORTABLE_DIR, "FluxIME_绿色体验版.exe")]
    if not args.portable_only:
        targets.append(("FLAGSHIP", FLAGSHIP_DIR, "FluxIME.exe"))

    print("[4/6] Running standalone EXE --self-test on built v13.1 EXE(s)...", flush=True)
    for label, bdir, exe_name in targets:
        exe_p = bdir / exe_name
        err_f = bdir / "_selftest_err.txt"
        err_f.unlink(missing_ok=True)
        r_st = subprocess.run([str(exe_p), "--self-test"], cwd=str(bdir), timeout=120)
        if r_st.returncode != 0:
            err_txt = err_f.read_text(encoding="utf-8") if err_f.exists() else f"rc={r_st.returncode}"
            raise RuntimeError(f"SELFTEST {label} FAILED:\n{err_txt}")
        st_json = bdir / "_selftest_ok.json"
        print(f"  [SELFTEST {label}] {st_json.read_text(encoding='utf-8')}", flush=True)
        st_json.unlink(missing_ok=True)

    print("[5/6] Zipping v13.1 Single-Brain release(s)...", flush=True)
    zip_dir(PORTABLE_DIR, PORTABLE_ZIP, compress_level=4)
    REL_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(PORTABLE_ZIP, REL_DIR / "FluxIME_v0.13.1_Windows_SingleBrain_Portable.zip")
    if not args.portable_only:
        zip_dir(FLAGSHIP_DIR, FLAGSHIP_ZIP, compress_level=4)
        shutil.copy2(FLAGSHIP_ZIP, REL_DIR / "FluxIME_v0.13.1_Windows_SingleBrain_Flagship_TSF.zip")

    print(f"[6/6] ALL DONE in {time.perf_counter()-t_all:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
