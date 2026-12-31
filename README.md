# 流韵输入法 · FluxIME (`v0.13.1` Single-Brain / `no-switch-ai-ime`)

> **Zero `Shift` toggling. Zero GPU VRAM (`0 MB`). Zero ONNX Runtime.**  
> **ONE `108 MB` unified bilingual `UER-102M-Bi Q8_0` GGUF running directly on native C++ `llama.cpp` (AVX2 + VNNI) for pure-CPU Windows Chinese-English mixed input.**

**流韵输入法（FluxIME）** 是一套专为 **「免 `Shift` 切换 · 纯 CPU（`0 MB` 显存）· 原生中英混输」** 设计的开源输入法推理引擎与统一单脑双语模型。

从 `v0.13.0` / `v0.13.1` 起，我们**彻底退役了早期 335 MB 三模型 ONNX 拼接架构（`v9` + `v11/v12` + `UER ONNX`）与所有历史补丁**，全面进化为 **单个 `108.1 MB` 原生 C++ GGUF 统一单脑**：体积直降 **67.7%**、内存直降近半（`546 MB → 287–331 MB`）、彻底消除二阶段候选跳变闪烁，同时在全量盲测上全面反超旧版三引擎。

---

## 核心特性（为什么做免切换单脑？）

| 高频痛点场景 | 传统拼音输入法 / 纯中文模型 | **FluxIME v0.13.1 统一单脑（全程不按 `Shift`）** |
| :--- | :--- | :--- |
| **粘连单字母混输** | `woyaoquditieekou` → `我要去地铁恶口`<br>`wozaibzhanxuedongxi` → `我在本站学东西` | **`我要去地铁E口`**（A–Z 全字母地铁口 Top-2 `100%`）<br>**`我在B站学东西`**、**`去T2航站楼接机`**、**`这是C盘`** |
| **中英品牌/技术粘连** | `daochuexcelbiaoge` → 乱码<br>`iPhone16Prohaoyongma` → 锁死或切碎 | **`导出Excel表格`**、**`我用Cursor写Python代码`**<br>**`iPhone 16 Pro好用吗`**、**`我的MacBook Pro充电速度变慢了`** |
| **英文前缀预测 & 1-Edit 纠错** | 切英文才能补全，拼错词变成怪汉字（`recive→热词V阿`） | **`woxianghestarb` → `我想喝Starbucks`**、**`woyongpyth` → `我用Python`**<br>独立 `<1ms` 补全 `pyth→Python`、纠错 **`recive→receive`** |
| **天然撞音区精准控权** | `wohenaikanaiduanju` 永远卡在「爱短剧」 | **双空格** `wohenaikan  ai  duanju` → **`我很爱看AI短剧`**<br>**免 Shift 反引号** ``wohenaikan`ai`duanju`` → **`我很爱看AI短剧`**<br>直敲自动**保底第 2 位** + **1-Shot 片段自学习**（选一次永久首位） |
| **标点 / 缩写 / 数字单位** | `aws→阿瓦山`、`(yi jing)→(yi敬)`、`20km→20 km` | **`AWS`/`HDD`/`DDL`/`WFH`/`K8s`/`gRPC`** 防乱凑<br>**`P95` / `7B` / `20km` / `55min` / `v2.3.1`** 零多余空格 |
| **代码 / CLI / CAD / 游戏防误弹** | 写命令、CAD 单键 `e/l/tr` 或打游戏被误弹拦截 | **`L0` 护栏 + `SpanShield` + 分场景引擎**：CLI/路径/URL/CAD 单键 100% 直通；VS Code/Cursor 写代码零拦截，敲长中文自动浮现按 `Tab` 上屏 |

---

## 系统架构（v0.13.1 统一单脑 · 零 ONNX）

```mermaid
flowchart LR
    IN["原始按键流"] --> L0["L0 零误转护栏 (<0.1ms)<br/>纯英文 / CLI / URL / 路径 / CAD 单键直通"]
    L0 -->|独立英文前缀 / 1-Edit 纠错| ENP["L0_EN_PREFIX & TYPO (<0.5ms)<br/>pyth→Python / recive→receive"]
    L0 -->|4-7字成语/古诗简拼| JP["SQLite 简拼索引 (<0.05ms)"]
    L0 -->|含代码/注释外壳| SS["SpanShield 外壳剥离<br/>保留 // TODO: / Markdown"]
    SS --> SB["UER-102M-Bi 统一单脑 (108.1MB Q8_0 GGUF)<br/>原生 C++ llama.cpp AVX2 + 增量按键持久 KV 缓存<br/>25,216 词表 (单字汉字 + 4,088 大小写英文/品牌/A-Z)<br/>统一 6 标量 WFST 词图 + Guaranteed Bilingual Slot #2"]
    SB --> WF["2-4字高频词频层 + 1-Shot 片段自学习 + 逐窗口 24 字上下文"]
```

- **原生 Win32 绿色桌面前端**（`infer/tray_converter_v6.py`）：经典谷歌拼音纯白皮肤、`SendInput(KEYEVENTF_UNICODE)` 原子上屏（**绝不污染剪贴板**）、`WS_EX_NOACTIVATE` 零抢焦点、单行 5 候选、智能中文标点、`v` 模式计算/日期（`v128*64`、`vrq`、`vsj`）。
- **本地跨语言推理服务**（`infer/ime_bridge_server.py`）：同时提供 **Win32 Named Pipe（`\\.\pipe\noswitch_ai_ime`）** 与 **HTTP JSON API（`http://127.0.0.1:18765`）**。

---

## 实测成绩（Windows Intel i5-12450H 纯 CPU · `0 MB` 显存）

### 1. 分层 OmniBench-500 盲测（对比旧三引擎与 630M 大模型）

| 架构方案（纯 CPU `0 MB` VRAM） | 模型体积 | 进程常驻内存 | Track A 纯中文 (167) | Track B 难句重排 (167) | Track C 综合 (116) | **Track D 混输/CLI (50)** | **500 条总分** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen2.5-0.5B Q4_K_M`（630M, `llama.cpp`） | `~400 MB` | `530–720 MB` | `74.85%` | `82.04%` | `50.86%` | `62.00%` | `70.40%` |
| `FluxIME v12.3`（3-ONNX 三擎旧架构） | `334.5 MB` | `546 MB` | `74.25%` | `83.83%` | `55.17%` | `70.00%` | `72.60%` |
| **`FluxIME v13.1`（单脑 `UER-102M-Bi Q8_0`）** | **`108.1 MB`** | **`287–331 MB`** | **`79.04%`** | **`82.04%`** | **`55.17%`** | **`76.00%`** | **`74.20%` (#1)** |

### 2. 大规模盲测与真实打字压力审计（累计 2,000+ 例）

| 评测集 | 样本规模 | **v13.1 实测结果** | 说明 |
| :--- | :---: | :---: | :--- |
| 高频真打对抗集（首阶段直出） | `200` | **`98.5%` (`197/200`)** | 零二阶段跳变闪烁；3–4 字词/长句/预测/护栏全 `100%` |
| 盲测第一批（未见日常词 + `Bench-500-v2`） | `1,135` | **`79.82%` (`906/1,135`)** | 较 v13.0 修补 4 类底层 Bug 后总分 `+2.90%`、`Bench-500-v2 +6.60%` |
| 盲测第二批（完全独立换批未见集） | `900` | **`84.33%` (`759/900`)** | 300 例全新随机高频词 `100%`；100 例专项压力题 `91.0%` |
| 专项防线（A–Z 地铁口 / 中文防误劫 / 英文拼错） | `238` | `25/26` (Top-2 `100%`) · `92/92` · `40/42` | 冻结 EXE `--self-test` 全过且 `onnxruntime_imported=false` |

---

## 下载与快速上手

前往 [**GitHub Releases (`v0.13.1`)**](https://github.com/hawx123123/no-switch-ai-ime/releases/latest) 按需下载：

| Release 文件 | 大小 | 适用人群 |
| :--- | :---: | :--- |
| **`FluxIME_v0.13.1_Windows_SingleBrain_Portable.zip`** | **`229.73 MB`** | **Windows 绿色免安装体验版（推荐先试）**：解压双击 `FluxIME_绿色体验版.exe` 即用（挂在系统 ENG 英文输入法上），零注册表、退出即无痕 |
| **`FluxIME_v0.13.1_Model_UER102M_Bi_Q8_0_GGUF.zip`** | **`104.02 MB`** | **纯模型权重包**：含 `uer102m_bi_q8_0.gguf`（`108.1 MB`）、`vocab.txt`、`py_table.json`、`config.json`，供源码运行或 C++/`llama.cpp` 生态直接集成 |

### 从源码运行（Python 3.10+，无需安装 ONNX Runtime）

```bash
git clone https://github.com/hawx123123/no-switch-ai-ime.git
cd no-switch-ai-ime
pip install -r requirements.txt

# 1. 解压 FluxIME_v0.13.1_Model_UER102M_Bi_Q8_0_GGUF.zip 到仓库根目录（生成 ./gguf_v13_single_brain/）
# 2. 将 Windows x64 llama.cpp DLL（llama.dll / ggml.dll / ggml-base.dll / ggml-cpu-*.dll / libomp.dll）放入 ./gguf_v13_single_brain/llama_bin/
# 3. 启动纯白极简桌面前端：
python -m infer.tray_converter_v6

# 或仅启动本地无界面推理服务（Named Pipe + HTTP 127.0.0.1:18765）：
python -m infer.tray_converter_v6 --bridge-only
```

---

## 必读文档：我们踩过的所有坑 & 后续路线图

如果你想借鉴本项目自研 AI 输入法，或想知道为什么我们放弃了 Seq2Seq / 0.5B 大模型 / 3-ONNX 三擎拼接 / Nova 插件路线，请直接读这两篇文档（全部基于真实烧卡与 2,000+ 例盲测记录）：

- 🔥 [**《实战踩坑总复盘与未来技术路线图（v1 → v13.1）》 (`docs/LESSONS_LEARNED_AND_ROADMAP.md`)**](./docs/LESSONS_LEARNED_AND_ROADMAP.md)
- 🔌 [**《二次开发与本地 IPC / `llama.cpp` 集成指南》 (`docs/INTEGRATION_GUIDE.md`)**](./docs/INTEGRATION_GUIDE.md)
- 📄 [**《Model Card：UER-102M-Bi》 (`MODEL_CARD.md`)**](./MODEL_CARD.md)

---

## 仓库目录结构

```text
.
├── common/                     # 核心护栏与词表：L0护栏、SpanShield、英文前缀/1-edit纠错、2-4字高频词频、1-Shot自学习、托盘
├── infer/                      # 统一单脑引擎：uer_bi_gguf_decoder (llama.cpp WFST+增量KV)、EngineV3、IPC桥、绿色桌面端
├── train/                      # UER-102M-Bi 双阶段续训脚本与 GGUF (F16→Q8_0/Q5_K_M) 导出脚本
├── scripts/                    # 开源词频 SQLite 构建脚本 & PyInstaller 零-ONNX 打包脚本
├── benchmarks/                 # 开源中英混输/零切换/代码防误转评测集 (150 + 500 v2)
├── docs/                       # 踩坑总复盘、未来路线图与集成指南
├── MODEL_CARD.md               # v0.13.1 单脑模型卡
└── LICENSE                     # Apache License 2.0
```

---

## License & Third-Party Attributions
- **FluxIME Code, `UER-102M-Bi` Weights & Training Pipeline**: **Apache License 2.0** ([`LICENSE`](./LICENSE)).
- **Base Pretrained Checkpoint**: `uer/gpt2-chinese-cluecorpussmall` — **Apache License 2.0** ([UER-py](https://github.com/dbiir/UER-py)).
- **Runtime Inference Backend (in Portable binary)**: `llama.cpp` — **MIT License** ([ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)).
- **Optional Open Dictionary Scripts**: `rime-wanxiang` (**CC-BY-4.0**) & `THUOCL`.
