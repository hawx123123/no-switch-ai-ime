# FluxIME C++20 TSF 原生壳 v1.1 精准升级清单（前缀逐字续选 + 零闪跳定位）

本清单用于对已交付的 `FluxIME_TSF_源码包_v1.0.0.zip` 做 3 处外科手术式增强，使其与 v11.0 后端完全对齐：

## 1. 前缀逐字续选 + 自造词记忆（核心需求：`zuka → 选「租」→ 租 | ka → 选「卡」→ 上屏「租卡」`）
- **现状问题**：`fluxime-tsf/src/key_handler.cpp` 第 `169–182` 行中，按数字键 `1–7` 选候选后直接清空 `m_preedit` 并隐藏候选窗；当用户想组合词库外生词（如 `zuka → 租卡`、`liuyun → 流韵`）时，选完首字「租」后剩余拼音 `ka` 会直接丢失退出。
- **改动位置**：`src/text_service.h` / `src/key_handler.cpp` / `src/text_service.cpp` / `src/candidate_ui.cpp`
  1. 在 `CFluxIME` 增加成员变量：
     - `std::wstring m_lockedPrefix;`（已锁定的前缀汉字，如 `L"知"`）
     - `std::wstring m_lockedPinyin;`（已消耗的原始拼音，如 `L"zhi"`）
  2. 当用户在候选列表选中 `chosen` 时：
     - 若 `chosen` 为纯汉字（长度 `k`）且 `m_preedit` 为纯小写拼音、且通过普通话合法音节切分后音节数 `S > k`：
       - 消耗前 `k` 个音节追加到 `m_lockedPinyin`，把 `chosen` 追加到 `m_lockedPrefix`；
       - `m_preedit` 保留剩余的 `S - k` 个音节（如 `L"yi"`）；
       - **不结束 Composition、不隐藏候选窗**，立即刷新内联预编辑为 `m_lockedPrefix + m_preedit`（如 `知yi`），并向后端请求剩余拼音 `m_preedit` 的完整多页候选（现已提升至最多 `105` 个 / 15 页）！
     - 当剩余拼音全部选完（或用户按 `Space`/`Enter` 确认最后一段）时：
       - 合并上屏 `fullText = m_lockedPrefix + chosen`；
       - 调用 `m_pipe->ReportCommit(m_lockedPinyin + m_preedit, fullText)`，让 v11 后端自动写入 `user_freq.json`，下次输入 `zuka` 直接置顶「租卡」！
     - 若按 `Backspace`：优先回退 `m_preedit` 字符；`m_preedit` 为空时弹出 `m_lockedPrefix` 最后一段恢复编辑；`Esc` 一次性清空。

## 2. 候选数上限放开至 105（15 页）
- `src/pipe_client.cpp` 中 `DoPipeOnce` 已支持流式循环读取直至 `\n`，仅需确认解析 `SplitTsvLine` 不做人为截断（后端 v11 管道与 HTTP 均已返回最多 105 候选 / 15 页单字）。

## 3. 候选窗定位防偶发闪跳角落
- `src/candidate_ui.cpp` `ShowAndPosition`：
  - 若某次 `ITfContextView::GetTextExt` 偶发返回空矩形 `(0,0,0,0)` 或位于窗口标题栏顶部（`rc.top < winRc.top + 24`），保留当前 Composition 会话的上一次合法光标坐标，避免闪跳至屏幕角落。
  - 若安装包 `Inno Setup` 脚本一并更新，建议在 `[Run]` 段静默拉起 `FluxIME.exe --bridge-only` 并写入 `HKCU\...\Run`，彻底省去用户手动操作。
