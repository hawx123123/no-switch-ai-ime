# FluxIME `v0.13.1` 集成与二次开发指南（IPC / Python / C++ `llama.cpp`）

本文档介绍如何将 FluxIME `v0.13.1` 的 **单脑免切换中英混输引擎** 接入你自己的输入法前端（Windows TSF、Rime/Weasel、Linux Fcitx5、macOS IMKit 或自研桌面工具）。

---

## 方式 A：通过本地 IPC 服务接入（推荐，跨语言、零依赖）

启动静默本地后台服务（无托盘图标、无窗口、单实例互斥）：

```bash
python -m infer.tray_converter_v6 --bridge-only
# 或直接运行绿色版 EXE：
FluxIME_绿色体验版.exe --bridge-only
```

服务启动后同时开放两个纯本机回环通道（`< 0.5 ms` IPC RTT，100% 离线）：

### 1. HTTP JSON API (`http://127.0.0.1:18765`)
- `GET /health` → `{"ok": true, "model": "v13.1-SingleBrain-UER102M-Bi", ...}`
- `POST /predict`
  ```json
  {"input": "woyaoquditieekou", "context": "", "beam": 5}
  ```
  返回：
  ```json
  {"ok": true, "route": "L2_V13_BILINGUAL_DAG", "candidates": ["我要去地铁E口", "我要去地铁鹅口", "..."], "latency_ms": 118.4}
  ```
- `POST /commit`（触发 1-Shot 片段自学习与词频记忆）
  ```json
  {"input": "wohenaikanaiduanju", "chosen": "我很爱看AI短剧"}
  ```

### 2. Win32 Named Pipe (`\\.\pipe\noswitch_ai_ime`)
专为 C++ / Lua（如 Rime `librime-lua`）设计的极简单行 UTF-8 TSV 协议，无需任何第三方网络库：
- 探活：`PING\n` → `PONG\tv13.1-SingleBrain-UER102M-Bi\n`
- 预测：`P\t<raw_input>\t<context>\t<rime_draft>\t<beam>\n` → `<route>\t<cand1>\t<cand2>...\n`
- 上屏：`C\t<raw_input>\t<chosen>\n` → `OK\n`

---

## 方式 B：直接调用 Python `EngineV3`（零 ONNX Runtime）

```python
from common.en_complete import EnglishWordPredictor
from infer.engine_v3 import EngineV3

ep = EnglishWordPredictor(top_n=20000)
eng = EngineV3("gguf_v13_single_brain", num_threads=4, beam_size=5, en_pred=ep)

print(eng.predict("woyaoquditieekou")["pred"])              # -> 我要去地铁E口
print(eng.predict("woxianghestarb")["pred"])                # -> 我想喝Starbucks
print(eng.predict("wohenaikan  ai  duanju")["pred"])        # -> 我很爱看AI短剧
print(eng.predict("wohenaikan`ai`duanju")["pred"])          # -> 我很爱看AI短剧
print(eng.predict("iPhone16Prohaoyongma")["pred"])          # -> iPhone 16 Pro好用吗
print(eng.predict("recive")["pred"])                        # -> receive
print(eng.predict("git push origin main")["route"])         # -> L0_EN_LOCK

eng.close()
```

---

## 方式 C：在 C++ / Rust 中直接加载 `uer102m_bi_q8_0.gguf`

Release 包 `FluxIME_v0.13.1_Model_UER102M_Bi_Q8_0_GGUF.zip` 内的 `uer102m_bi_q8_0.gguf`（`108.1 MB`）是标准 `llama.cpp` GPT-2 架构 GGUF 文件：
- 词表固定 `25,216` 行（`[CLS]=101`, `[SEP]=102`, `[UNK]=100`, `[PAD]=0`）；
- `0..21,127` 为原子单字汉字与 BERT-Chinese WordPiece，`21,128..25,215` 为 `4,088` 个大小写英文/品牌/A–Z 词元；
- 约束解码、持久增量 KV 缓存与 6 标量 Noisy-Channel WFST 建图完整参考源码 [`infer/uer_bi_gguf_decoder.py`](../infer/uer_bi_gguf_decoder.py)。

---

## 复现训练与 GGUF 导出

参考 `train/train_uer102m_bi.py` 与 `train/export_uer_bi_to_gguf.py`：
1. 基于 `uer/gpt2-chinese-cluecorpussmall` 扩充 `4,088` 双语词元并执行 2 阶段续训（Stage 1 冻骨架热身新词嵌入，Stage 2 全参余弦退火）；
2. 使用 `train/export_uer_bi_to_gguf.py` 将 FP16 PyTorch 权重转置 Conv1D 导出为标准 `F16` GGUF，再调用 `llama-quantize` 量化为 `Q8_0`（推荐）或 `Q5_K_M`。
