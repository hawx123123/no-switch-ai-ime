# 流韵输入法 · FluxIME (`v0.12.2` / `no-switch-ai-ime`)

> **Zero `Shift` toggling. Zero GPU VRAM (`0 MB`). Pure-CPU Native Chinese-English Mixed Input Engine & Bilingual Models (`ONNX` + standard `GGUF Q8_0`).**
>
> **流韵输入法（FluxIME）** 是一套专为 **「免 `Shift` 切换 · 纯 CPU（`0 MB` 显存）· 原生中英混输」** 设计的开源推理引擎与紧凑双语模型权重。

---

## 为什么做 FluxIME？（免切换与中英混输的独立定位）

开源社区已经有不少优秀的**纯中文**语言模型和纯中文输入法引擎——如果你只需要「按 `Shift` 切中文、再按 `Shift` 切英文」的纯中文整句输入，直接选用更大的开源纯中文模型完全没问题。

**FluxIME 刻意不卷纯中文参数规模，而是专注解决市场上至今缺乏成熟开源方案的痛点：在完全不按 `Shift` 的前提下，让中文、英文、单字母混输、英文单词前缀预测、代码命令行与 CAD/游戏快捷键在纯 CPU 上无缝共存。**

| 痛点场景 | 传统拼音输入法 / 纯中文模型 | **FluxIME 双语引擎（免切换原生处理）** |
| :--- | :--- | :--- |
| **中英粘连单字母** | `woyaoquditieekou` → `我要去地铁恶口`<br>`wozaibzhanxuedongxi` → `我在本站学东西` | **`我要去地铁E口`**（A/B/C/D/E 口全覆盖）<br>**`我在B站学东西`**、**`我在A座`**、**`这是C盘`**、**`我去拍个X光`** |
| **中英高频碰撞词** | `wo hen ai yong ai xie daima` → `我很爱用爱写代码` | **`我很爱用AI写代码`**、**`我用AI写了一个PPT`**（同一神经束联合打分） |
| **粘连专业/品牌混输** | `qingshuruvipmima` → `情书如...`<br>`xiufubug` → `修复不过` | **`请输入VIP密码`**、**`写个Python代码`**、**`修复bug`** |
| **中英/独立英文单词预测** | 切英文才能补全，或在中文态把前缀切碎 | **`woxianghestarb` → `我想喝Starbucks`**、**`woyongpyth` → `我用Python`**<br>独立 `< 1 ms` 补全：`pyth` → `Python`、`starb` → `Starbucks`、`hel` → `hello/help` |
| **代码 / CLI / CAD 保护** | 打 `git commit -m fix`、`// TODO:` 或 CAD 单键 `e/l/m/c` 被误转汉字 | **`L0` 零误转护栏 + `SpanShield`**：命令行/路径/URL/CAD 单键 100% 原样放行，注释内中文仍正常转换（`// TODO: 修复这个bug`） |
| **纯中文长句精修** | 与混输逻辑强耦合，换模型即破坏混输 | **可插拔 Stage-2 纯中文重排槽位**：严格隔离含 ASCII 的混输候选，**你可以自由替换成任何更强的开源纯中文 LM**（详见 [架构与融合指南](./docs/ARCHITECTURE_AND_FUSION_GUIDE.md)） |

---

## 系统架构（可插拔双语三引擎）

```mermaid
flowchart LR
    IN["原始按键流"] --> L0["L0 零误转护栏 (<0.1ms)<br/>纯英文 / CLI / URL / CAD 单键直通"]
    L0 -->|独立英文前缀| ENP["L0_EN_PREFIX (<0.5ms)<br/>pyth→Python / starb→Starbucks"]
    L0 -->|含代码/注释外壳| SS["SpanShield 外壳剥离<br/>保留 // TODO: / Markdown / 引号"]
    SS --> V12["v12.0 双语统一双通道 DAG (87.2MB)<br/>12,288 词表 · 汉字+英文BPE+单字母A-Z+后缀预测"]
    V12 -->|含任何英文字母/数字| OUT["中英混输直出 (跳过纯中文重排)"]
    V12 -->|纯中文 3+ 字候选| S2["可插拔 Stage-2 纯中文重排槽位<br/>默认 Apache-2.0 UER-102M (可换任意开源纯中文LM)"]
    V12 -->|双空格噪声 / 复杂CLI兜底| V9["v9.0-Qwen4L Seq2Seq (117.2MB)"]
    S2 --> WF["2-4字高频词频层 (CC-BY-4.0 万象+THUOCL)<br/>消除神经生造词霸屏"]
    OUT --> WF
    V9 --> WF
```

- **默认自带经典谷歌拼音纯白极简桌面前端**（`infer/tray_converter_v6.py`）：Win32 原生 `SendInput(KEYEVENTF_UNICODE)` 上屏（**绝不破坏剪贴板**）、零抢焦点（`WS_EX_NOACTIVATE`）、单行 5 候选、智能中文标点、`Enter` 原样英文、`CapsLock` 直通、严格 `v` 模式（`v128*64`、`vrq`/`vsj`）。
- **标准本地推理服务接口**（`infer/ime_bridge_server.py`）：同时提供 **Win32 Named Pipe（`\\.\pipe\noswitch_ai_ime`）** 与 **HTTP JSON API（`http://127.0.0.1:18765`）**，可直接对接任意 Rime / TSF / Fcitx5 / 自研前端。

---

## 实测参考指标（Windows Intel i5-12450H 纯 CPU · `0 MB` 显存）

> 500 条分层多赛道盲测（167 纯中文长句 + 167 语境硬同音重排 + 116 综合纠错混输 + 50 混输/CLI/边界）：

| 模型配置（纯 CPU `0 MB` VRAM） | 常驻内存 | 实时逐键 P50 | 纯中文整句 (167) | 语境重排 (167) | 综合/纠错 (116) | **中英混输/CLI (50)** | **500 条综合** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen2.5-0.5B Q4_K_M`（630M, `llama.cpp`） | `530–720 MB` | `~900 ms` *(整句)* | `74.85%` | `82.04%` | `50.86%` | `62.00%` | `70.40%` |
| `FluxIME v12.1`（纯中文 `v11` + `UER-102M` + `v9`） | `495.6 MB` | `19.9 ms` | `74.25%` | `82.04%` | `54.31%` | `58.00%` | `70.60%` |
| **`FluxIME v12.2`（双语 `v12.0` + `UER-102M` + `v9`）** | **`545.9 MB`** | **`44.1 ms`** | **`75.45%`** | **`83.23%`** | **`54.31%`** | **`68.00%`** | **`72.40%` (#1)** |

---

## 模型下载与快速运行（仅模型权重，无任何套壳安装器）

从 [**GitHub Releases (`v0.12.2`)**](https://github.com/hawx123123/no-switch-ai-ime/releases/latest) 按需下载干净模型包：

| Release 文件 | 大小 | 用途说明 |
| :--- | :---: | :--- |
| **`FluxIME_v0.12.2_Models_Bilingual_ONNX.zip`** | ~`170 MB` | **核心免切换混输模型（必选）**：含 `onnx_v12_unified/`（`87.2 MB` 双语统一底座）与 `onnx_v9_full_4L/`（`117.2 MB` 噪声/CLI 兜底） |
| **`FluxIME_v0.12.2_Model_UER102M_PureZH_ONNX.zip`** | ~`100 MB` | **可选纯中文 Stage-2 重排模型**（Apache-2.0 `uer/gpt2-chinese-cluecorpussmall` INT8）；如你打算接入其他更强的开源纯中文模型，可不下载 |
| **`FluxIME_v12_Unified_Q8_0.gguf`** | `62.06 MB` | **通用 `llama.cpp` GGUF 权重**（`Unigram` 分词 + 标准 Llama RoPE 布局），供 C++ / 其他开源输入法生态直接加载 |

### 从源码直接启动（Python 3.10+）

```bash
git clone https://github.com/hawx123123/no-switch-ai-ime.git
cd no-switch-ai-ime
pip install -r requirements.txt

# 1. 解压模型包到仓库根目录（形成 ./onnx_v12_unified/、./onnx_v9_full_4L/，可选 ./onnx_uer_gpt2/）
# 2. 启动经典纯白悬浮体验前端（挂在 Windows ENG 英文布局上，零侵入、退出即无痕）：
python -m infer.tray_converter_v6

# 3. 或仅启动本地无界面推理服务（Named Pipe + HTTP 127.0.0.1:18765，供你自己的输入法前端调用）：
python -m infer.tray_converter_v6 --bridge-only
```

---

## 进阶文档：融合其他纯中文模型 & 自研混输输入法避坑指南

如果你计划 **把更强的开源纯中文模型融合进本引擎**，或者 **参考本仓库自己从头做一个免切换中英混输输入法**，请直接阅读：

- 📖 [**《架构融合与自研免切换混输输入法实战指南》 (`docs/ARCHITECTURE_AND_FUSION_GUIDE.md`)**](./docs/ARCHITECTURE_AND_FUSION_GUIDE.md)
  - 如何把任意开源纯中文模型（`llama.cpp` / ONNX / GPT-2 / Qwen）无缝接入 Stage-2 重排槽位，且绝不破坏中英混输；
  - 如何通过 Named Pipe / HTTP / Python API / `GGUF Q8_0` 将 FluxIME 双语能力集成到 Rime、TSF、Fcitx5 或自研壳；
  - 我们踩过的 6 个真实大坑与避坑建议（词表设计、预算分配、单字母边界、词频层、剪贴板/焦点工程坑）。
- 📄 [**Model Card (`MODEL_CARD.md`)**](./MODEL_CARD.md)：模型结构、词表规格、量化精度与无泄漏训练协议。

---

## 仓库目录结构（精简版）

```text
.
├── common/                     # 核心组件：L0护栏、SpanShield、英文前缀补全、2-4字高频词排序、个人词库、托盘
├── infer/                      # 推理引擎：v12双通道DAG解码器、EngineV3路由、可插拔Stage-2重排、本地IPC桥、桌面前端
├── train/                      # 核心模型定义、训练与 ONNX 导出脚本（v12统一双语 & v9非对称Seq2Seq）
├── data_factory/               # 中英混输合成与语料构建核心模块
├── scripts/                    # 开源词频 SQLite 索引构建脚本（万象 CC-BY-4.0 + THUOCL）
├── benchmarks/                 # 开源中英混输/边界/代码防误转评测集
├── docs/                       # 架构融合说明与自研避坑实战指南
├── MODEL_CARD.md               # 模型卡
└── LICENSE                     # Apache License 2.0
```

---

## License & Third-Party Attributions
- **FluxIME Code, Bilingual Models (`v12.0` / `v9.0`) & Training Pipeline**: **Apache License 2.0** ([`LICENSE`](./LICENSE)).
- **Optional Stage-2 Pure-Chinese Reranker Base**: `uer/gpt2-chinese-cluecorpussmall` — **Apache License 2.0** ([UER-py](https://github.com/dbiir/UER-py)).
- **Optional Dictionary Integration Scripts** (dictionary binaries not stored in Git history):
  - `rime-wanxiang` base dictionary — **CC-BY-4.0** ([amzxyz/RIME-LMDG](https://github.com/amzxyz/RIME-LMDG))
  - `THUOCL` domain lexicon — Tsinghua Open Chinese Lexicon
