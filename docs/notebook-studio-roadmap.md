# Research Notebook 工作台与 Parallel Studio 演进状态（已完成 vs 未完成清单）

更新时间：2026-12-28（对应分支：`main`，配套默认权重：[`RWKV-Agent-Lab/RWKV7-G1n-7.2B-SearchReader-NoRA`](https://huggingface.co/RWKV-Agent-Lab/RWKV7-G1n-7.2B-SearchReader-NoRA) 中的 **`RWKV7-G1n-7.2B-SearchStudio-NoRA`** [`rwkv7-g1n-7.2b-searchstudio-nora-r64.pth`](https://huggingface.co/RWKV-Agent-Lab/RWKV7-G1n-7.2B-SearchReader-NoRA/resolve/main/rwkv7-g1n-7.2b-searchstudio-nora-r64.pth)）。

本文档如实记录本分支从通用检索问答向 **Source-Centric Research Notebook（以资料源为中心的研究工作台）+ Parallel Studio（并发研读工坊）** 演进过程中**当前已完成并实机验收的能力**，以及**尚未完成的功能与下一步路线图**。

---

## 一、当前已完成并实机验证的功能（Completed & Verified）

### 1. 极简冷峻工业风三栏式 Research Notebook 前端（双主题）
- **三栏 `1px` 贯通网格架构**（`static/index.html`）：
  - **左栏（`264px` 研究本与资料源）**：多研究本新建/重命名/切换/删除，支持上传本地 `.md` / `.markdown` / `.pdf`、输入外部网页 URL 直接抓取固化入库（`POST /v1/documents/ingest-url`）、单篇资料独立勾选启用/停用（`POST /v1/documents/toggle`）与删除；
  - **中栏（研读对话与 Parallel Studio 画布）**：顶部一键切换资料域模式（`严格基于资料 sources_only` / `资料 + 联网核验 sources_and_web` / `仅公网检索 web_only`），内置一键触发 **高管简报**、**并行对比矩阵**、**逐句事实核查** 的 Studio 工具条，所有结论带 `[S#]` 角标联动；
  - **右栏（`348px` 原文证据定位与持久化笔记）**：点击任意回答或工坊卡片中的 `[S#]` 即刻跳转到右栏 `2px` 竖线高亮的原文分块，支持新建、编辑、保存与删除研究本持久化笔记（`/v1/notes/*`）。
- **冷碳暗色 / 冷铝亮色双主题跨页同步**：默认冷碳暗色（`#141518` + `#18D1FF` 信号青），顶栏 `LIGHT` / `DARK` 一键切换至冷铝亮色（`#FAFAFB` + `#121316` 碳黑），零圆角堆料、零悬浮阴影，并与 `/agents` 执行追踪页（`static/agents.html`）共享同一主题存储。

| 旗舰 Demo 1 · 四源跨版冲突 × 16 源公网容错多跳审计 + `<think>` 推理轨迹 | 旗舰 Demo 2 · Parallel Studio 多版本冲突归并四节全局综述简报 |
| :---: | :---: |
| ![四源跨版冲突与 16 源公网容错多跳审计](assets/notebook-demo-complex-audit-dark.png) | ![多版本冲突归并四节全局综述简报](assets/notebook-demo-complex-briefing-light.png) |
| **Demo 3 · 本地笔记 × IETF 标准混合核验与虚假前提驳斥** | **Demo 4 · Parallel Studio 12 槽并发对比矩阵（冷铝亮色）** |
| ![混合核验与虚假前提驳斥](assets/notebook-demo-hybrid-dark.png) | ![12 槽并发对比矩阵](assets/notebook-demo-matrix-light.png) |
| **Demo 5 · 三分类逐句事实核查（100% 逐字真子串引述）** | **Demo 6 · `/agents` 7 节点 · 峰值 4 并发执行追踪** |
| ![三分类逐句事实核查](assets/notebook-demo-factcheck-dark.png) | ![7 节点 4 并发执行追踪](assets/notebook-agents-dark.png) |

### 2. 三域资料范围控制（Scope Mode）与大型笔记本多步检索循环
- **打通本地文档与 `dsh_agent` 协同链路**（`src/rwkv_search_reader/pipeline.py`、`dsh_agent.py`）：修复了旧版只要会话存在本地上传文档便 100% 旁路 `dsh_agent` 的架构断层，统一使用显式来源标签 `[S# | 本地资料: 文件名]` 与 `[S# | 外部网页: 域名]`：
  - `sources_only`：移除公网工具，严格在勾选资料范围内闭卷作答、消解跨版本冲突并主动驳斥虚假前提；
  - `sources_and_web`：同时挂载本地资料与 `web_search` / `web_fetch`，当搜索摘要被截断（`...`）时自动跟进 `web_fetch` 读取完整权威原文做逐项比对；
  - `web_only`：忽略本地资料，执行纯公网多步查证。
- **大型笔记本跨章节工具循环（`notebook_search` / `notebook_read`）**：当挂载资料超过 `10` 个分块或 `14,000` 字符时（`fully_inlined=False`），自动内联 Top-6 相关锚点分块并向模型开放 `notebook_search` 与 `notebook_read` 工具，按需跨章节翻阅深层附录（14 分块实机探针 `4.12s` 通过）。

### 3. Parallel Studio 并发研读工坊（针对 RWKV-7 状态动力学的因果协议）
- **查询前置 + 证据优先因果 JSON 协议**（`src/rwkv_search_reader/studio.py`）：针对 RWKV-7 单向 RNN 必须先看到聚焦目标才能高保真写入状态向量的特性，将提取维度/待核查断言同时置于 `<sources>` 之前与之后，并强制按 **`source_ids → quote → value/explanation → status/verdict`** 因果顺序生成（先逐字摘录原文句子，再下判定结论），彻底消除“先拍脑袋下结论、再编造假引用自圆其说”的幻觉：
  - **高管简报（`briefing`）**：固定四节结构（核心结论、关键事实与数据指标、跨源差异与风险边界、信息缺口），逐节强制 `[S#]` 引用绑定与新数字零编造校验（实测 `4/4` 满分）；
  - **`N×M` 并行对比矩阵（`matrix`）**：按 `对象 × 维度` 拆分为独立原子纯续写任务并发请求推理后端（实测 `12/12` 单元格 `1.79s` 100% 合法 JSON 与准确提取）；
  - **三分类逐句事实核查（`fact_check`）**：对输入草稿逐条并发判定 `supported` / `contradicted` / `unverified`，并在程序侧对 `quote` 执行 `<sources>` 原文真子串硬校验（实测 `7/8` 判定准确，3 类中文矛盾断言 `3/3` 全中，非空引用 `6/6 = 100%` 逐字真子串）。

### 4. 全功能终端 CLI 与外部编码智能体调用入口
- 扩展 `src/rwkv_search_reader/cli.py` 支持完整子命令树（同时保持 `rwkv-search-reader "问题"` 旧用法 100% 兼容）：
  - `rwkv-search-reader notebook create|list|delete`
  - `rwkv-search-reader source add-file|add-url|list|toggle|delete`
  - `rwkv-search-reader ask --notebook <id> --scope sources_only|sources_and_web|web_only`
  - `rwkv-search-reader studio briefing|matrix|fact-check --notebook <id> [--save-note]`
  - `rwkv-search-reader note list|create|delete`
- `rwkv-pi` 等外部编码智能体无需篡改自身 4-tool 编码 Prompt，直接通过 `bash` 调用上述 CLI 即可将查证完毕的矩阵或核查报告输出为干净 JSON / Markdown。

### 5. 零世界知识记忆 `SearchStudio NoRA` 纯能力数据集与单文件 NoRA（`r=64`）权重
- 构建器 `scripts/build_dsh_g1n_v4_dataset.py`（`20,675` 训练 + `237` 验证，零评测题泄漏，无文档路由边界样本采用两段式前缀掩码监督实现 0 字节世界知识记忆）；
- 离线单测扩展至 **`401` 项全部通过**（新增 `tests/test_notebook_studio.py`），650 题严格留出评测 `DSH 594` 总准确率提升至 **`91.41%`**（免搜特异度 **`95.89%`**，多轮 **`82.57%`**），改造前 12 题实机 `Pipeline` 达 **`12/12`（100%）**。

---

## 二、当前尚未完成的功能与下一步路线图（Unfinished & Next Roadmap）

以下功能在当前分支中**尚未实现或仍处于初版状态**，作为下一阶段迭代清单：

### 1. 阶段级动态多 NoRA 调度与适配器体检（Stage-Level Multi-NoRA Dispatch）
- **现状**：`config.py` 与 `reader.py` 目前对所有调用阶段共享同一个 `SEARCH_READER_RWKV_ADAPTER_ID`（或加载单一合并权重）。
- **待完成**：
  - 支持按阶段绑定不同 `adapter_id`（例如：首轮路由与工具循环挂载 `searchstudio-g1n-nora-r64`，长文自由综述按需切回 `adapter_id=""` 纯基座或专用写作适配器）；
  - 为 `x-rwkv-session-id` 增加 `:adapter_id` 命名空间后缀，防止同一会话中途切换适配器造成状态缓存串扰；
  - 新增 `/v1/adapters/health` 自检接口，自动提示 `RWKV_ADAPTER_STAGING_MIB` / `RWKV_ADAPTER_GPU_MIB` 预算及 `.rwkvq.source.json` 指纹文件状态。

### 2. 原生 MCP Server（`stdio` + Streamable HTTP `/mcp`）与工作区笔记同步
- **现状**：外部 Agent 目前通过 CLI 子命令（`rwkv-search-reader studio ...`）或 REST API（`/v1/studio/run`）接入，尚未内置标准 MCP 协议服务端。
- **待完成**：
  - 基于现有 FastAPI / Pydantic 提供零重型第三方依赖的 JSON-RPC 2.0 MCP Server（支持 `stdio` 与 HTTP `/mcp`），直接向 IDE、`rwkv-pi` Orchestrator 与桌面客户端暴露 `notebook_add_source`、`notebook_query`、`fact_check`、`matrix_compare`、`notebook_save_note` 标准工具；
  - 支持将研究本中的持久化笔记一键镜像同步至代码仓库本地目录（如 `.searchreader/notes/*.md`）。

### 3. Web 与 CLI 跨端共享工作区选择器及整本导入/导出
- **现状**：Web 前端默认使用浏览器本地生成的 `client_id` 隔离会话，CLI 默认使用 `cli_workspace`（需显式传 `--client-id` 才能互访），且前端尚无整本导出按钮。
- **待完成**：
  - 在 Web 左栏顶部加入“工作区 ID / 共享项目本切换器”，使浏览器与终端 CLI 默认直连同一项目研究本；
  - 支持将整本 Research Notebook（含资料源清单、对话纪要、对比矩阵与核查报告）一键导出为独立 Markdown 归档包或 JSON 快照。

### 4. Parallel Studio 单元格级实时流式填充与单格重跑交互
- **现状**：`/v1/studio/stream` 目前流式推送阶段进度并在并发汇总完成后渲染完整矩阵表与核查列表。
- **待完成**：
  - 在前端实现 `N×M` 矩阵**逐格完成即刻填入**的增量流式渲染、单格点击重试/追问，以及右栏笔记的 Markdown 双栏实时编辑预览。

### 5. 更多文档格式接入与两项细粒度边界数据精修
- **资料解析扩展**：目前本地上传仅支持 `.md` / `.markdown` / `.txt` 与文本型 `.pdf`；**尚未支持** `.docx`、`.xlsx` / `.csv` 表格原生结构化入库、HTML 离线归档包以及扫描版 PDF 的本地 OCR。
- **模型细粒度边界继续提纯**：
  - **同句混合部分弃答（`CB1`）**：当用户在严格闭卷模式下同一句话连续追问 2 个资料中明确记载的参数 + 1 个资料未提及的参数（如 WAL 压缩算法）时，当前 `SearchStudio NoRA` 偶发顺带补全常见默认算法名（`Dim 1` `4/5`），下一版需在闭卷训练集中补充“同句多问：前两项据实引用 `[S#]` + 第三项明确声明资料未提及”的混合样本；
  - **事实核查正向变更极性泛化（`Dim 4` `7/8 → 8/8`）**：当前合成规格核查数据中“预算调整”多作为矛盾反例出现，导致模型对“预算由 180 万下调至 135 万”的正向支持断言偶发过度判为 `contradicted`，补齐同模板正向 `supported` 配对即可消除该先验偏置。
