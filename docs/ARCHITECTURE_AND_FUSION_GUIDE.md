# 架构融合说明 & 自研免切换中英混输输入法实战指南

> 本文档面向两类开发者：
> 1. **想做「模型融合」的开发者**：已有更强的开源纯中文模型/输入法，想嫁接 FluxIME 的「免 `Shift` 切换 + 中英混输」能力；
> 2. **想自己从头做一款免切换混输输入法的开发者**：希望直接吸收我们在训练、解码、工程上踩过的坑，少走弯路、少花冤枉钱。

---

## 一、如何将「更强的开源纯中文模型」融合进 FluxIME？

纯中文整句精修与「免切换中英混输」天然适合**解耦融合**。FluxIME 的 `infer/engine_v3.py` 已经把纯中文 Stage-2 重排抽象成了独立可插拔槽位。

### 1.1 融合接口规范（仅需实现 2 个方法）

参考 [`infer/uer_gpt2_reranker.py`](../infer/uer_gpt2_reranker.py)，你可以把任意本地纯中文模型（例如更大的 `llama.cpp` GGUF 中文模型、自微调的 GPT-2/Qwen、或现有开源纯中文输入法模型）包装为一个 Reranker 类，并传入 `EngineV3(..., uer_reranker=YourPureZhReranker())`：

```python
class CustomPureZhReranker:
    def score_candidates(self, context: str, candidates: list[str]) -> dict[str, float]:
        """返回每个纯中文候选句在给定上文 context 下的对数概率得分。"""
        ...

    def fuse_v11_candidates(
        self,
        context: str,
        scored_cands: list[tuple[str, float]],
        top_k: int = 5,
        margin_skip: float = 6.0,
        cancel_fn=None,
    ) -> list[tuple[str, float]] | None:
        """
        将前端双语引擎给出的 Top-K 候选与你的纯中文 LM 得分加权融合：
        - 建议在 Top-1 与 Top-2 分差 > margin_skip 时直接跳过重排（省 50%+ 算力）；
        - 必须检查 cancel_fn()，用户继续敲键时立即协作抢占返回 None，绝不阻塞键盘。
        """
        ...
```

### 1.2 融合必须遵守的「中英硬隔离铁律」

我们在实战中踩过的最大坑之一，是把中英混输候选误送进纯中文重排模型（纯中文词表会把 `Starbucks`、`E`、`VIP`、`bug` 映射成 `[UNK]`，导致好不容易解出来的混输结果被洗回乱码）。

**必须严格遵守（已内置在 `infer/engine_v3.py`）：**
- 只要前端 Top-2 候选中**包含任何 ASCII 字母或数字**（`re.search(r"[A-Za-z0-9]", cand)`），**立刻跳过 Stage-2 纯中文重排**，直接保留双语引擎结果；
- 只有**纯汉字且长度 ≥ 3** 的候选束才进入 Stage-2 异步精修（桌面端在用户停顿 `130 ms` 后后台异步刷新，首帧零卡顿）。

---

## 二、如何将 FluxIME 的免切换混输能力接入你自己的输入法？

如果你已经有一个现成的输入法前端（Windows TSF、Rime/Weasel、Linux Fcitx5、macOS IMKit 或自研壳），有 **3 种即插即用的接入方式**：

### 方式 A：通过本地 IPC 桥接（推荐，跨语言、零依赖）

启动 FluxIME 静默后台服务：
```bash
python -m infer.tray_converter_v6 --bridge-only
```
服务启动后同时暴露两个本地通道（均 `< 0.5 ms` 本地回环，离线安全）：
1. **HTTP JSON API（`http://127.0.0.1:18765`）**：
   - `GET /health` → 返回引擎就绪状态与模型标识
   - `POST /predict` → 请求 `{"input": "woyaoquditieekou", "context": "", "beam": 5}` → 返回 `{"route": "L2_V12_BILINGUAL_DAG", "candidates": ["我要去地铁E口", ...]}`
   - `POST /commit` → 请求 `{"input": "gouhao", "chosen": "够好"}` → 记录用户高频自学习
2. **Win32 Named Pipe（`\\.\pipe\noswitch_ai_ime`）**：
   - 极简单行 TSV 协议，专为 C++ / Lua（如 Rime `librime-lua`）打造，无需第三方网络库：
     - 预测请求：`P\t<raw_input>\t<context>\t<draft>\t<beam>\n`
     - 预测返回：`<route>\t<cand1>\t<cand2>...\n`
     - 上屏反馈：`C\t<raw_input>\t<chosen>\n` → `OK\n`

### 方式 B：直接调用 Python 推理引擎

```python
from common.en_complete import EnglishWordPredictor
from infer.engine_v3 import EngineV3

ep = EnglishWordPredictor(top_n=20000)
eng = EngineV3("onnx_v9_full_4L", num_threads=4, beam_size=5, en_pred=ep)

print(eng.predict("woyaoquditieekou")["pred"])          # -> 我要去地铁E口
print(eng.predict("wo hen ai yong ai xie daima")["pred"])  # -> 我很爱用AI写代码
print(eng.predict("woxianghestarb")["candidates"][:3])  # -> ['我想和Starbucks', '我想喝Starbucks', ...]
print(eng.predict("pyth")["candidates"][:2])            # -> ['pyth', 'Python']
print(eng.predict("git commit -m fix")["route"])        # -> L0_EN_LOCK
```

### 方式 C：在 C++ / `llama.cpp` 生态直接加载标准 GGUF 权重

Release 中提供的 **`FluxIME_v12_Unified_Q8_0.gguf`**（`62.06 MB`）采用标准 `llama.cpp` `llama` 架构（已做 NeoX → Llama RoPE 通道重排、`Unigram` 分词表与 ONNX 对齐，`Pearson r = 0.99936`）。如果你用 C++ / Rust 开发原生输入法，可以直接用 `llama.cpp` 加载它，并对照 `infer/v12_unified_decoder.py` 复现双通道 DAG 约束束搜索。

---

## 三、如果你想自己从头做一款免切换混输输入法：6 条实战建议与避坑指南

以下全部来自我们真实烧卡训练与数千条盲测中总结出的经验，按踩坑代价从高到低排列：

### 1. 绝不要用「纯中文模型 + 正则切片」硬拼中英混输
- **踩过的坑**：我们在 `v12.1` 曾把纯中文 8,192 词表模型放在最前端，再用正则去切 `xiufubug`、`woyaoquditiedkou`。结果正则把 `ditiedkou` 错切成 `di + tied + kou`（`应该去的 tied 口`），把 `qingshuruvipmima` 的前半段孤立解成 `情书如`，而 `woyaoquditieekou`、`wo hen ai yong ai xie daima` 这种与拼音冲突的混输更是完全无解。
- **正确做法**：前端必须是**统一中英词表（单字汉字 + 英文高频 BPE 子词）+ 统一双通道神经 DAG**（见 `infer/v12_unified_decoder.py`），让中文音节、英文词、单字母 `A–Z` 边界、后缀英文预测在**同一个神经束里按联合概率竞争**。

### 2. 不要花大钱从头训练纯中文语言模型，把算力花在「中英对齐」上
- **踩过的坑**：纯中文语言建模极度吃语料和算力，从随机初始化训一个 60M–100M 中文模型既花钱，也很难单靠小模型打赢现成开源大语料预训练底座。
- **正确做法**：
  - 纯中文语义重排直接复用现成 **Apache-2.0 开源中文预训练底座**（如 `uer/gpt2-chinese-cluecorpussmall` 或更强的开源中文模型），**零训练费**就能拿到极高的长句同音消歧能力；
  - 如需继续训练，直接做**增量 LoRA / 轻微调**补齐 2021–2026 新词即可，不需要用十几亿语料重头训；
  - 把主要研发精力放在「**中英统一词表 + 双通道 DAG 解码器 + 英文前缀预测 + L0 防误转护栏**」上，这才是真正拉开差距的地方。

### 3. 单字母混输（`E口`、`B站`、`C盘`、`X光`）必须满足「双侧全音节边界不变量」
- **踩过的坑**：如果无条件在拼音串里注入单字母 `A–Z` 边，会把纯中文长句（如 `zoubaoxian...` 里的 `z + ou`）和单字拼写错（`jintain` 尾部的 `n`）全部污染，且分支爆炸导致延迟飙升 5 倍。
- **正确做法**（见 `v12_unified_decoder.py` Step 4）：
  - 仅在 `can_left[i] and can_right[i+1]`（左右两侧都能被完整音节覆盖、绝不连续出现两个孤立字母）且**不是整串最后一个字符**的位置注入单字母；
  - 对辅音字母（`b/c/d/x/u...`），仅当整串本身**无法**完整切分为纯中文拼音且**不是** 1-edit 中文拼错时才激活；对元音单字音节（`a/e/o`），用略保守先验（`-1.5`）让 LM 自主裁决 `我饿了` vs `地铁E口`。

### 4. 神经模型不擅长 1–4 音节高频排序，必须叠加「开源高频词频层」
- **踩过的坑**：即便 PPL 很低的神经模型，在无上下文敲 2–3 字词时仍经常把生造词排进前排（如 `gouhao → 购豪/狗好`、`houxuan → 后选`、`diannao → 碘脑`、`youxianji → 有限集`）。
- **正确做法**（见 `common/zh_word_ranker.py` & `scripts/build_zh_word_freq_db.py`）：
  - 用现成合规开源词库（如 CC-BY-4.0 万象词库 + THUOCL）构建 `WITHOUT ROWID` 只读 SQLite 索引（按**精确空格音节**查词，彻底杜绝 Rime 前缀泄露如 `xihuan → 西湖`）；
  - **2 音节词**：高频词典词排第 1 梯队，仅保留神经模型 **Top-1** 活词（如 `zuka → 租卡`），禁止第 2–5 个神经生造词霸屏；
  - **注意不要用 `wordfreq("zh")`** 来排中文双字词（它依赖 `jieba` 拆单字算分，会把生造词 `狗好` 算得比 `够好` 还高）。

### 5. `L0` 零误转护栏 + `SpanShield` 是开发者的生命线
- 写代码、敲终端命令、用 AutoCAD / Blender / 游戏时，**一次误转比十次少纠错更让人崩溃**。
- 必须在调用任何神经网络之前，用 `< 0.1 ms` 的确定性规则锁定纯英文短语、CLI 命令、路径、URL、版本号、驼峰标识符，并区分 **CAD 进程（单键直通）** 与 **游戏进程（仅聊天框激活）**。
- 对带代码外壳的句子（如 `// TODO: xiu fu zhe ge bug`、Markdown 列表/反引号），先用 `SpanShield` 剥离外壳，仅把纯自然语言部分交给模型再无损回填。

### 6. Windows 桌面工程的 4 个必避硬坑
1. **绝不要用 `Ctrl+V` 剪贴板做日常上屏**：会覆盖用户刚截的图或复制的文件！日常上屏一律用 Win32 原生 **`SendInput(KEYEVENTF_UNICODE)`**（`~1 ms` 原子上屏，完全不碰剪贴板）。
2. **候选框首次显示前就必须设好 `WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW | SWP_FRAMECHANGED`**：否则在全屏游戏、浏览器地址栏或 IDE 里弹出候选框会瞬间抢焦点甚至把全屏游戏弹回桌面。
3. **推理必须单槽覆盖 + 协作取消（`cancel_fn`）+ 增量 KV-Cache**：用户快速连敲时，旧按键的推理必须立刻中止并丢弃；增量 KV-Cache 存 `fp16` 并加长度封顶，防止长会话内存爬坡。
4. **ONNX Runtime 纯 CPU 降内存秘籍**：使用 `ORT_ENABLE_BASIC` + `enable_cpu_mem_arena = False` + `enable_mem_pattern = False` 并采用 Per-Channel `QInt8` + `FP16` 权重打包，可避免 ORT 把 FP16 权重反展开回 FP32，实测直接省 `80–150 MB` 内存且零降速。
