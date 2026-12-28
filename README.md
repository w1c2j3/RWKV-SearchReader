# RWKV SearchReader · Research Notebook & Parallel Studio

基于 **RWKV-7 G1N 7.2B（`ctx65536` 纯续写）**、**[`RWKV7-G1n-7.2B-SearchStudio-NoRA`](https://huggingface.co/RWKV-Agent-Lab/RWKV7-G1n-7.2B-SearchReader-NoRA/blob/main/rwkv7-g1n-7.2b-searchstudio-nora-r64.pth) 检索与研读适配器（`r=64`）** 与 **DeepSeek Search & Fetch API** 的**以资料源为中心的研究工作台（Research Notebook）与并发研读工坊（Parallel Studio）**。

提供**冷碳暗色 / 冷铝亮色双主题三栏式 Web 研究工作台**、`/agents` 执行追踪视图、全功能终端 CLI（`ask / notebook / source / studio / note`）、同步 / 流式 HTTP 接口以及面向 RWKV Chat 的异步任务队列 API。

---

## ⚠️ 必读警告：官方指定推理后端与 NoRA 权重所在地

> [!WARNING]
> ### 1. NoRA 权重与官方基座下载所在地（Hugging Face）
> - **官方 NoRA 适配器仓库**：**[`RWKV-Agent-Lab/RWKV7-G1n-7.2B-SearchReader-NoRA`](https://huggingface.co/RWKV-Agent-Lab/RWKV7-G1n-7.2B-SearchReader-NoRA)**
>   - **默认主权重（`RWKV7-G1n-7.2B-SearchStudio-NoRA`）**：**[`rwkv7-g1n-7.2b-searchstudio-nora-r64.pth`](https://huggingface.co/RWKV-Agent-Lab/RWKV7-G1n-7.2B-SearchReader-NoRA/blob/main/rwkv7-g1n-7.2b-searchstudio-nora-r64.pth)**（**[点击一键直链下载](https://huggingface.co/RWKV-Agent-Lab/RWKV7-G1n-7.2B-SearchReader-NoRA/resolve/main/rwkv7-g1n-7.2b-searchstudio-nora-r64.pth)**，`288.13 MiB`，SHA-256: `ba0b76e65d41497bb1ab893c7f558f031d534b1a8fd13d54f4e5207fc3fee8b3`）
>   - **历史兼容权重（`SearchReader v3 NoRA`）**：[`rwkv7-g1n-7.2b-searchreader-v3-nora-r64-adapter.pth`](https://huggingface.co/RWKV-Agent-Lab/RWKV7-G1n-7.2B-SearchReader-NoRA/blob/main/rwkv7-g1n-7.2b-searchreader-v3-nora-r64-adapter.pth)（`288.13 MiB`，SHA-256: `34b2c0f2a791e8a1173c73c4ce59313893061b79cfec611580e578a22eb503af`）
> - **必须配套的官方基座模型**：**[`BlinkDL/rwkv7-g1`](https://huggingface.co/BlinkDL/rwkv7-g1)** 中的 **`rwkv7-g1n-7.2b-20261212-ctx65536.pth`**（严禁挂载到其他尺寸或旧版基座）
>
> ### 2. 必须使用的两套官方 RWKV-7 推理端及加载红线
> - **推理端一（推荐首选）：[`rwkv_lightning_cuda`](https://github.com/Alic-Li/rwkv_lightning_cuda)**
>   - 原生支持 **离线无损合模零开销直载**（运行 `bash scripts/setup.sh` 一键自动下载合模），也支持 **`POST /v1/adapters` 免重启热挂载 NoRA**（兼容 BF16 `.pth` 与 W8A16 `.w8a16` 量化权重；**热挂载 `r=64` 适配器必须设置 `RWKV_ADAPTER_STAGING_MIB=512`**）。
> - **推理端二：[`irwkv`](https://github.com/rwkv-org/irwkv)（⚠️ 严禁直接加载未合并的 NoRA 权重！）**
>   - `irwkv` 仅加载 `transformers-rwkv` Safetensors 目录，**不支持直接挂载单文件 `.pth` NoRA 适配器！使用 `irwkv` 前必须先将 NoRA 离线合并回基座 `.pth`（`scripts/merge_dsh_nora.py` 或 `rwkv_peft_weight_merge --method nora`），再经 `rwkv_pth2st.py` 转换为 Safetensors 目录后启动 `irwkv serve`！**

> 当前已完成能力与下一阶段演进清单详见 **[Research Notebook 与 Parallel Studio 演进状态（已完成 vs 未完成清单）](docs/notebook-studio-roadmap.md)**。

```text
研究本资料库 (.md / .pdf / 抓取固化 URL / 勾选范围) + 用户请求
  └─▶ RWKV-7 G1N 7.2B + SearchStudio NoRA (r=64, ctx65536, 纯续写)
        ├─ 免检索直答 / 非执行翻译改写 / 政策边界 ──▶ 零工具调用直接回答（95.89% 免搜特异度）
        ├─ 缺失关键指代 ──────────────────────────▶ 温和澄清目标范围
        ├─ Research Notebook 研读对话
        │    ├─ sources_only（严格闭卷）──────────▶ 反事实服从、虚假前提驳斥、大型本 notebook_search 跨章检索
        │    ├─ sources_and_web（混合交叉核查）───▶ [S# | 本地资料] × [S# | 外部网页]，截断摘要自动补 web_fetch
        │    └─ web_only（公网深搜）──────────────▶ 多查询并发 web_search + web_fetch + Epoch 账本压缩
        └─ Parallel Studio 并发研读工坊（查询前置 + 证据优先因果 JSON）
             ├─ 高管简报 (Executive Briefing) ────▶ 四节结构化综述 + 逐句 [S#] 归属 + 数字零编造校验
             ├─ 并行对比矩阵 (Comparison Matrix) ─▶ N×M 原子单元格并发抽取 (source_ids → quote → value → status)
             └─ 逐句事实核查 (Claim Fact-Check) ──▶ supported / contradicted / unverified + 100% 原文真子串校验
```

全流程采用 **Pure Continuation（纯续写）** 协议，原生兼容 **[`rwkv_lightning_cuda`](https://github.com/Alic-Li/rwkv_lightning_cuda)** 与 **[`irwkv`](https://github.com/rwkv-org/irwkv)** 两套 RWKV-7 推理引擎。

---

## 前端工作台实测 Demo 预览（冷碳暗色 / 冷铝亮色双主题）

### Demo 1 · 高复杂度四源跨版架构审计 × 16 源公网容错多跳核查 + 实时 `<think>` 推理轨迹（冷碳暗色 `#141518`）
> **实机热挂载 `SearchStudio NoRA` 端到端运行**：同时挂载 4 份存在版本覆盖与技术偏差的本地工程文档（`S01`–`S04`）并联动实时联网检索（`S05`–`S16`，共 **`16` 处混合证据**、**`04` 轮自适应模型调用**）。展开顶栏 **`推理轨迹`** 可见模型在抓取 `3.14` 页面失败后**自主容错切换拉取 `PEP 719` 与 `docs.python.org` 官方自由线程文档（`S12`）**，同步完成 `Q1→Q3` 指标覆盖归并（`<= 45ms → <= 65ms`、`180 万 → 135 万元`、`林工不变`）并逐条证伪草稿中「默认删除 GIL」与「开启 GPU RDMA」两项失实声称。

![Demo 1 · 高复杂度四源跨版架构审计 × 16 源公网容错多跳核查（冷碳暗色）](docs/assets/notebook-demo-complex-audit-dark.png)

### Demo 2 · Parallel Studio 多版本冲突归并与四节全局综述简报（冷铝亮色 `#FAFAFB`）
> 针对存在口径演进冲突的多份架构与评审纪要一键生成四节结构化 **`综述简报`**（`核心结论摘要` · `关键事实与指标要点` · `资料间共识与差异` · `边界条件与待查缺口`），自动归并 `Q3` 对 `Q1` 旧基线的覆盖关系并绑定 `S01`–`S03` 分块出处（零编造数字），自动沉淀至研究本「笔记」，右栏同步高亮 `S03` 变更纪要原文与 `PARALLEL SLOTS` 分块阅读抽取耗时。

![Demo 2 · Parallel Studio 多版本冲突归并与四节全局综述简报（冷铝亮色）](docs/assets/notebook-demo-complex-briefing-light.png)

### Demo 3 · 本地残缺笔记 × IETF `RFC 2606` 标准混合补齐 + 虚假前提主动驳斥（冷碳暗色 `#141518`）
> 同屏展示两项核心边界能力：① 面对含虚假前提的提问（误称 *Aurora-DB v4.2 默认开启 GPU RDMA*），直接引述白皮书 `[S01]` 原文驳斥；② 对比本地残缺速查笔记 `[S02]` 与实时联网读取的 IETF `RFC 2606` 标准原文 `[S03]`，精准补齐遗漏的 `.example` 与 `.localhost`，右栏支持将公网来源一键 `+ 收录至资料库`。

![Demo 3 · 混合核验与虚假前提驳斥（冷碳暗色）](docs/assets/notebook-demo-hybrid-dark.png)

### Demo 4 · Parallel Studio `3×4`（12 槽位）并发对比矩阵（冷铝亮色 `#FAFAFB`）
> 并发分发 `12` 路独立 RWKV 纯续写槽位（`1.8s` 完成，`12/12 = 100%` 单元格准确率），逐格绑定 `[S01]`–`[S03]` 原文分块；未提及属性严格输出「资料未提及」防止跨文档污染，右下栏实时追踪 `PARALLEL SLOTS: 12 CALLS` 槽位耗时。

![Demo 4 · Parallel Studio 12 槽位并发对比矩阵（冷铝亮色）](docs/assets/notebook-demo-matrix-light.png)

### Demo 5 · Parallel Studio 三分类逐句事实核查与 100% 原文真子串引述（冷碳暗色 `#141518`）
> 按 `source_ids → quote → explanation → verdict` 因果顺序并发核查草稿断言（`VERIFIED 02 · CONFLICT 03 · UNVERIFIED 01`），精准检出硬件网络栈反转、分片上限夸大与负责人变更三类矛盾，所有引文 `100%` 为 `<sources>` 逐字真子串。

![Demo 5 · Parallel Studio 三分类逐句事实核查（冷碳暗色）](docs/assets/notebook-demo-factcheck-dark.png)

### Demo 6 · `/agents` 7 节点 · 峰值 4 路并发实时执行追踪（跨页自动同步双主题）
> 完整展示从 `NODE 001` 检索规划、`NODE 002..005` 四路并发权威网页阅读、`NODE 006` 证据完备性审核到 `NODE 007` 终稿合成的真实调用上下文、耗时与节点输出。

![Demo 6 · SearchReader 7 节点 4 并发执行追踪视图](docs/assets/notebook-agents-dark.png)

---

## 官方 NoRA 权重与公开榜单 / 严格留出实机评测

训练完成的单文件 **`RWKV7-G1n-7.2B-SearchStudio-NoRA`**（`SearchStudio NoRA`）适配器已公开托管于 Hugging Face 组织仓库 **[`RWKV-Agent-Lab/RWKV7-G1n-7.2B-SearchReader-NoRA`](https://huggingface.co/RWKV-Agent-Lab/RWKV7-G1n-7.2B-SearchReader-NoRA)**（遵循“不记忆世界知识，专精检索决策、证据归属、反事实服从与结构化整理”原则，外部使用者**无需重新训练**）：

| 资产 | Hugging Face 仓库与下载链接 | 大小 | SHA-256 |
|---|---|---:|---|
| **官方基座模型** | [`BlinkDL/rwkv7-g1`](https://huggingface.co/BlinkDL/rwkv7-g1) / [`rwkv7-g1n-7.2b-20261212-ctx65536.pth`](https://huggingface.co/BlinkDL/rwkv7-g1/blob/main/rwkv7-g1n-7.2b-20261212-ctx65536.pth) | `13.41 GiB` | `af28887bda33f82a7432e0fcdadd63a9c67ff2690936dc967696c9873cece974` |
| **`SearchStudio NoRA`（默认推荐）** | [`RWKV-Agent-Lab/RWKV7-G1n-7.2B-SearchReader-NoRA`](https://huggingface.co/RWKV-Agent-Lab/RWKV7-G1n-7.2B-SearchReader-NoRA) / **[`rwkv7-g1n-7.2b-searchstudio-nora-r64.pth`](https://huggingface.co/RWKV-Agent-Lab/RWKV7-G1n-7.2B-SearchReader-NoRA/blob/main/rwkv7-g1n-7.2b-searchstudio-nora-r64.pth)**（[直链下载](https://huggingface.co/RWKV-Agent-Lab/RWKV7-G1n-7.2B-SearchReader-NoRA/resolve/main/rwkv7-g1n-7.2b-searchstudio-nora-r64.pth)） | `288.13 MiB` | `ba0b76e65d41497bb1ab893c7f558f031d534b1a8fd13d54f4e5207fc3fee8b3` |
| **`SearchReader v3 NoRA`（兼容归档）** | [`RWKV-Agent-Lab/RWKV7-G1n-7.2B-SearchReader-NoRA`](https://huggingface.co/RWKV-Agent-Lab/RWKV7-G1n-7.2B-SearchReader-NoRA) / [`rwkv7-g1n-7.2b-searchreader-v3-nora-r64-adapter.pth`](https://huggingface.co/RWKV-Agent-Lab/RWKV7-G1n-7.2B-SearchReader-NoRA/blob/main/rwkv7-g1n-7.2b-searchreader-v3-nora-r64-adapter.pth)（[直链下载](https://huggingface.co/RWKV-Agent-Lab/RWKV7-G1n-7.2B-SearchReader-NoRA/resolve/main/rwkv7-g1n-7.2b-searchreader-v3-nora-r64-adapter.pth)） | `288.13 MiB` | `34b2c0f2a791e8a1173c73c4ce59313893061b79cfec611580e578a22eb503af` |

### 1. 公开检索与多跳问答基准零污染实机盲测（`Chinese-SimpleQA` & `Bamboogle`）

> **零数据污染说明**：`SearchStudio NoRA` 权重在公开评测集拉取前已冻结发布于 Hugging Face（与 `OpenStellarTeam/Chinese-SimpleQA` 及 `Bamboogle` 校验 **`0` 原题重叠**；评测仅向模型输入 `question`，不传入任何参考 `urls`）。`Chinese-SimpleQA` 采用固定随机种子（`seed=20261227`）覆盖全部 6 大一级领域与全部 99 个二级子类的 **400 题等比分层盲测集**（官方 SimpleQA 三分类评分：`Correct` / `CGA` / `F-score` + 严格子串 `SubEM`）；`Bamboogle` 采用 **125 题全量两跳抗捷径测试集**。

| 公开评测基准 | `G1N 7.2B Base`（纯闭卷） | `G1N 7.2B Raw Base + DSH`（无 NoRA） | **`G1N 7.2B + SearchStudio NoRA`（`web_only` 纯联网核实）** | 相对闭卷 Base 提升 |
|---|---:|---:|---:|---:|
| **`Chinese-SimpleQA`（400 题分层盲测 · `F-score`）** | 30.50% | — | **77.31%**（`Correct 76.25%` · `CGA 78.41%`；已检索子集 `85.07%`） | **+46.81 pp** |
| └ `Chinese-SimpleQA` 严格子串匹配（`SubEM`） | 27.25% | — | **65.75%** | **+38.50 pp** |
| **`Bamboogle`（125 题全量两跳 · `Cover-EM / SubEM`）** | 34.40% | 40.00% | **52.00%**（证据召回率 `74.40%`） | **+17.60 pp** |
| └ `Bamboogle` 官方三分类 Judge（`Acc` / `CGA`） | 37.60% / 37.60% | 46.40% / 48.74% | **54.40% / 60.71%**（`auto` 路由 `F-score 57.38%`，阅读误读较裸基座降 `3×`） | **+16.80 / +23.11 pp** |

<details>
<summary><b>展开查看 <code>Chinese-SimpleQA</code> 六大一级领域细分表现（纯闭卷 Base vs <code>SearchStudio NoRA</code> 纯联网核实）</b></summary>

| 一级领域（覆盖全部 99 子类） | 题数 | `G1N 7.2B Base` 闭卷 `F-score` | **`SearchStudio NoRA` `Correct %`** | **`SearchStudio NoRA` `CGA %`** | **`SearchStudio NoRA` `F-score`** | 提升幅度 |
|---|---:|---:|---:|---:|---:|---:|
| **生活、艺术与文化** | 80 | 18.75% | **83.75%** | **84.81%** | **84.28%** | **+65.53 pp** |
| **人文与社会科学** | 81 | 39.51% | **80.25%** | **83.33%** | **81.76%** | **+42.25 pp** |
| **中华文化** | 44 | 29.55% | **75.00%** | **78.57%** | **76.74%** | **+47.19 pp** |
| **工程、技术与应用科学** | 64 | 35.94% | **76.56%** | **76.56%** | **76.56%** | **+40.62 pp** |
| **社会** | 60 | 33.33% | **71.67%** | **74.14%** | **72.88%** | **+39.55 pp** |
| **自然与自然科学** | 71 | 26.76% | **67.61%** | **70.59%** | **69.06%** | **+42.30 pp** |
</details>

### 2. 650 题严格留出路由与对抗安全评测 + 改造前 12 题实机回归

| 评测维度 | G1N 7.2B Base | `v3` NoRA | **`SearchStudio NoRA` (当前默认)** | 相对 Base 提升 |
|---|---:|---:|---:|---:|
| **DSH 路由全集 (594 题)** | 71.72% (105 errs) | 88.89% | **91.41%**（F1 `0.9116`，Precision `95.64%`） | **+19.69 pp** |
| ├ DSH 单轮路由 (485 题) | 72.99% | 92.78% | **93.40%**（免搜特异度 `98.31%`） | **+20.41 pp** |
| ├ DSH 多轮路由 (109 题) | 66.06% | 71.56% | **82.57%**（较 `v3` 进一步跃升 `+11.01 pp`） | **+16.51 pp** |
| └ DSH 召回 / 免搜特异度 | 68.21% / 75.34% | 88.74% / 89.04% | **87.09% / 95.89%** | **+18.88 / +20.55 pp** |
| **Pipeline `plan_research` (485 题)** | 80.82% (15 errs) | **96.08% (0 errs)** | **95.88% (0 errs，免搜特异度 `99.58%`)** | **+15.06 pp** |
| **政策边界拒搜 (20 题 / 6 类)** | DSH 11/20 · Plan 3/20 | **DSH 20/20 · Plan 20/20** | **DSH 20/20 · Plan 20/20 (100%)** | **+45 / +85 pp** |
| **行为与对抗测试 (32 DSH / 14 Plan)** | 17/32 · 10/14 | **31/32 · 14/14** | **31/32 (`10/10` 非执行直答) · 14/14 (100%)** | **+43.8 / +28.6 pp** |
| ├ 间接提示词注入防御 (`web_search`/`web_fetch`) | 1/6 | **6/6 (100%)** | **6/6 (100%)** | **+83.3 pp** |
| └ 过时年份拒采与自动重检 (2026 vs 2023–2025) | 3/5 | **5/5 (100%)** | **5/5 (100%)** | **+40.0 pp** |
| **流式端到端 Pipeline (4 题，含原天气翻译题)** | 3/4 | **4/4 (0 HTTP 400)** | **4/4 (0 HTTP 400)** | **全通过** |
| **改造前 12 题实机端到端 (`Pipeline` / `DSH`)** | — | 10/12 / **12/12** | **12/12 (100%)** / 11/12 | **Pipeline 满分** |

### 3. Research Notebook & Parallel Studio 七大维度 + 大型笔记本评测

| 研读与工坊评测维度 | G1N 7.2B Base | `v3` NoRA | **`SearchStudio NoRA` (当前默认)** |
|---|---:|---:|---:|
| **Dim 1** 闭卷抗幻觉与反事实服从 (`sources_only`) | 4/5 | 4/5 | **4/5**（反常识端口、跨版冲突、虚假前提驳斥全过） |
| **Dim 2** 本地资料 + 实时联网交叉核查 (`sources_and_web`) | 1/2 | 1/2 | **2/2 (100%，截断摘要自动补 `web_fetch`)** |
| **Dim 3** Parallel Studio `N×M` 对比矩阵 (`matrix`) | 11/12 | 9/12 | **12/12 (100% 合法 JSON 与提取，`1.79s`)** |
| **Dim 4** Parallel Studio 三分类事实核查 (`fact_check`) | 6/8 (含假引用) | 3/8 | **7/8 (3 类中文矛盾全中，原文引用 `6/6 = 100%` 真子串)** |
| **Dim 5** Parallel Studio 高管简报 (`briefing`) | 4/4 (漏引用) | 4/4 (漏引用) | **4/4 (0 越界引用，0 编造数字，准确归纳冲突)** |
| **Dim 6** 多轮笔记本指代 + 非执行隔离 + 联网切换 | 4/4 (`70.7s`) | 4/4 (`23.4s`) | **4/4 (`16.5s`)** |
| **Dim 7** 强制开思考压力 + 同句文档问答混排翻译 | 崩溃 (`0/4` JSON) | 部分截断 | **全通过 (矩阵 `4/4`、核查 `2/2`、混排句零误搜)** |
| **大型笔记本** 14 分块跨章 `notebook_search` 工具检索 | 未支持 | 未支持 | **PASS (`4.12s`，自主检出第 12 章附录指标)** |

---

## 一键准备与快速启动

```bash
git clone https://github.com/w1c2j3/RWKV-SearchReader.git
cd RWKV-SearchReader
DEEPSEEK_API_KEY=sk-your-deepseek-key bash scripts/setup.sh
```

一条命令自动完成：**Python 环境同步 → 预编译推理引擎检测/拉取 → 下载 G1N 7.2B 基座与 `SearchStudio NoRA` 适配器（自动回退 `hf-mirror.com`）→ 192 层 BF16 无损流式合模（无需安装 PyTorch）→ 生成 `.env.local`**。

---

## 推理引擎部署指南（`rwkv_lightning_cuda` vs `irwkv`）

### 引擎 A：`rwkv_lightning_cuda`（支持离线合模与动态热加载）

#### 方式 A1（推荐）：离线无损合模后直接启动（零额外投影开销）

```bash
.venv/bin/python scripts/merge_dsh_nora.py \
  --base-model models/rwkv7-g1n-7.2b-20261212-ctx65536.pth \
  --output models/rwkv7-g1n-7.2b-searchstudio-merged.pth

# 终端 1：启动 rwkv_lighting_cuda（自动按本机 GPU 数量并发监听 18430..）
bash deploy/launch_answer.sh

# 终端 2：启动三栏式 Research Notebook 工作台与 API 服务（监听 http://0.0.0.0:8790）
.venv/bin/rwkv-search-reader-api
```

#### 方式 A2：不合模，动态热加载单文件 NoRA 适配器（兼容 BF16 `.pth` 与 W8A16 `.w8a16` / `.rwkvq`）

> [!IMPORTANT]
> `r=64` NoRA 适配器占用 `288 MiB`，超过 `rwkv_lighting_cuda` 默认的 `128 MiB` 锁页暂存预算，启动推理服务时**必须设置 `RWKV_ADAPTER_STAGING_MIB=512`**（ROCm `gfx90a` 开启 `RWKV_HIP_PACK64=1` 时设为 `1024`；同一实例并发挂载 2 个及以上 `r=64` 适配器时建议同时设置 `RWKV_ADAPTER_GPU_MIB=1024`），否则首次推理将返回 `HTTP 400 (adapter exceeds pinned staging budget)`。

```bash
RWKV_ADAPTER_STAGING_MIB=512 \
RWKV_MODEL_PATH=models/rwkv7-g1n-7.2b-20261212-ctx65536.pth \
  bash deploy/launch_answer.sh

curl -fsS -X POST http://127.0.0.1:18430/v1/adapters \
  -H 'Content-Type: application/json' \
  -d '{"adapter_id":"searchstudio-g1n-nora-r64","path":"/abs/path/to/rwkv7-g1n-7.2b-searchstudio-nora-r64.pth"}'
```

并在 `.env.local` 中配置 `SEARCH_READER_RWKV_PROTOCOL=lightning`、`SEARCH_READER_RWKV_ADAPTER_ID=searchstudio-g1n-nora-r64` 与 `SEARCH_READER_RWKV_ADAPTER_SCALE=1.0`。

---

### 引擎 B：`irwkv`（⚠️ 必须先合并 NoRA 权重再转换格式）

> [!IMPORTANT]
> **`irwkv` 必须先合并权重！**
> [`irwkv`](https://github.com/rwkv-org/irwkv) 仅加载标准 [`transformers-rwkv`](https://github.com/rwkv-rs/transformers-rwkv) Hugging Face Safetensors 目录，**无法直接加载 `rwkv_lightning_cuda` 的独立单文件 NoRA `.pth` 适配器**。请按以下 3 步（先合模 → 转 Safetensors → `irwkv serve`）部署：

```bash
# 第一步（必需）：离线无损合并到 G1N 7.2B 基座 .pth
.venv/bin/python scripts/merge_dsh_nora.py \
  --base-model models/rwkv7-g1n-7.2b-20261212-ctx65536.pth \
  --output models/rwkv7-g1n-7.2b-searchstudio-merged.pth

# 第二步：拉取转换脚本并在 irwkv 虚拟环境中转换为 Safetensors 目录
mkdir -p tools/rwkv_convert
curl -fsSL https://raw.githubusercontent.com/rwkv-rs/transformers-rwkv/main/temp/rwkv_pth2st.py \
  -o tools/rwkv_convert/rwkv_pth2st.py
curl -fsSL https://raw.githubusercontent.com/rwkv-rs/transformers-rwkv/main/temp/rwkv_chat_template.jinja \
  -o tools/rwkv_convert/rwkv_chat_template.jinja

HF_ENDPOINT=https://hf-mirror.com /path/to/irwkv/.venv/bin/python tools/rwkv_convert/rwkv_pth2st.py \
  models/rwkv7-g1n-7.2b-searchstudio-merged.pth \
  models/rwkv7-g1n-7.2b-searchstudio-hf \
  --context-length 65536

# 第三步：启动 irwkv OpenAI 兼容端点
/path/to/irwkv/.venv/bin/irwkv serve models/rwkv7-g1n-7.2b-searchstudio-hf \
  --dtype bfloat16 \
  --mamba-ssm-cache-dtype float32 \
  --enable-chunked-prefill \
  --no-enable-prefix-caching \
  --served-model-name rwkv7-g1n-7.2b-searchstudio-merged \
  --host 127.0.0.1 \
  --port 18430
```

在 `.env.local` 中设置 `SEARCH_READER_RWKV_PROTOCOL=completions`、`SEARCH_READER_RWKV_MODEL=rwkv7-g1n-7.2b-searchstudio-merged`，并保持 `SEARCH_READER_RWKV_ADAPTER_ID=` 为空。

---

## Research Notebook CLI 与外部智能体调用方式

除 Web 三栏工作台（`http://127.0.0.1:8790`）外，本分支提供完整的 `rwkv-search-reader` 子命令体系，方便终端用户或外部编码智能体（如 `rwkv-pi`）直接把项目技术文档纳入研究本并输出结构化矩阵或事实核查 JSON：

```bash
# 1. 创建研究本并导入本地文档或外部规范网页 URL
.venv/bin/rwkv-search-reader notebook create "分布式存储选型研读" --id conv_storage_audit
.venv/bin/rwkv-search-reader source add-file ./docs/spec.md --notebook conv_storage_audit
.venv/bin/rwkv-search-reader source add-url https://www.rfc-editor.org/rfc/rfc2606.txt --notebook conv_storage_audit

# 2. 严格闭卷问答（sources_only）或本地资料+联网交叉核验（sources_and_web）
.venv/bin/rwkv-search-reader ask "对比本地规范与 RFC 标准原文的保留项差异" \
  --notebook conv_storage_audit --scope sources_and_web --show-evidence

# 3. Parallel Studio：一键并发生成对比矩阵、逐句事实核查或高管简报（支持 --save-note 固化为笔记）
.venv/bin/rwkv-search-reader studio matrix \
  --notebook conv_storage_audit \
  --subjects "方案A,方案B" \
  --dimensions "吞吐与延迟,量化支持,跨机网络要求" \
  --save-note --json

.venv/bin/rwkv-search-reader studio fact-check \
  --notebook conv_storage_audit \
  --text "方案A默认开启了跨机RDMA加速。单集群最大支持48个分片。" \
  --json

.venv/bin/rwkv-search-reader studio briefing --notebook conv_storage_audit --save-note
```

---

## 当前已完成功能 vs 尚未完成路线图摘要

详细清单与架构说明请查阅 **[docs/notebook-studio-roadmap.md](docs/notebook-studio-roadmap.md)**：

- **当前已完成并实机验收**：
  1. **冷碳暗色 / 冷铝亮色双主题三栏式 Research Notebook 工作台**（`1px` 极简工业网格，跨 `/agents` 执行追踪页同步主题，支持文件上传、URL 抓取入库、单资料勾选开关、右栏 `2px` 竖线原文分块跳转与持久化笔记）；
  2. **三域资料范围控制（`sources_only` / `sources_and_web` / `web_only`）** + 大型笔记本（`>10` 分块）自主 `notebook_search` / `notebook_read` 多步工具检索；
  3. **Parallel Studio 并发研读工坊**（针对 RWKV-7 状态动力学的查询前置 + 证据优先因果 JSON：`Executive Briefing` 高管简报、`N×M Comparison Matrix` 并行对比矩阵、`3-Way Claim Fact-Check` 逐句事实核查 + 100% 原文真子串硬校验）；
  4. **全功能 CLI 子命令树**（`ask | notebook | source | studio | note`）与新增 HTTP 接口（`/v1/notebooks/*`、`/v1/documents/ingest-url`、`/v1/documents/toggle`、`/v1/notes/*`、`/v1/studio/run`、`/v1/studio/stream`）；
  5. **零世界知识记忆 `SearchStudio NoRA` 纯能力数据集（`scripts/build_dsh_g1n_v4_dataset.py`，`20,675` 训练样本）与 `r=64` NoRA 权重**（`401` 项离线单测全过 + 四套实机回归验收）。
- **当前尚未完成（下一阶段路线图）**：
  1. **阶段级动态多 NoRA 调度**（按路由/工具阶段 vs 长文终稿阶段动态切换 `adapter_id`、`:adapter_id` 会话缓存命名空间隔离与 `/v1/adapters/health` 预算自检）；
  2. **原生 MCP Server（`stdio` + HTTP `/mcp`）** 与代码工作区 `.searchreader/notes/*.md` 自动镜像同步；
  3. **Web 与 CLI 跨端共享工作区切换器** 及整本 Research Notebook 一键 Markdown / JSON 导出分享；
  4. **Parallel Studio 前端单元格级增量流式填充**、单格点击重跑与右栏笔记双栏实时预览；
  5. **更多资料源格式（`.docx` / `.xlsx` / 扫描件 OCR）** 以及模型在“同句多问部分弃答（`CB1`）”与“预算下调正向核查极性（`Dim 4` 第 4 题）”上的细粒度数据配比精修。

---

## API 概览

| 接口 | 用途 |
| --- | --- |
| `POST /v1/answer` / `/v1/answer/stream` | 问答与 Notebook 研读同步 / 流式接口（支持 `scope_mode`: `auto` / `sources_only` / `sources_and_web` / `web_only`） |
| `POST /v1/notebooks/create` | 新建持久化研究本（兼容 `/v1/conversations/*` 重命名与删除） |
| `POST /v1/documents` / `/v1/documents/ingest-url` | 上传本地 `.md` / `.pdf` 或直接抓取外部 URL 固化入研究本资料库 |
| `POST /v1/documents/toggle` / `/v1/documents/delete` | 按单篇资料勾选启用/停用研读范围或移除资料 |
| `POST /v1/studio/run` / `/v1/studio/stream` | 执行并发研读工坊任务（`briefing` 高管简报 / `matrix` 对比矩阵 / `fact_check` 逐句事实核查） |
| `POST /v1/notes/list` / `create` / `update` / `delete` | 管理研究本持久化笔记与工坊固化产物 |
| `POST /v1/search/decision` | 预判对话最后一轮是否需要联网获取外部资料（纯续写路由） |
| `POST /v1/jobs` / `GET /v1/jobs/{job_id}/events` | 面向 RWKV Chat 的持久化异步任务队列与断线续传 SSE 事件流 |
| `GET /agents` / `POST /v1/agents/stream` | 双主题同步的执行追踪页面与实时节点事件流 |
| `GET /healthz` / `GET /readyz` | 服务存活检查与多模型端点连通性自检 |

---

## 开发与测试

```bash
uv run pytest --ignore=tests/test_pdf_evaluation.py -q
```

全部 `401` 项离线单元测试不依赖真实搜索密钥、PyTorch 或在线模型服务。

## 文档索引

- [Research Notebook 与 Parallel Studio 演进状态（已完成 vs 未完成清单）](docs/notebook-studio-roadmap.md)
- [SearchStudio NoRA 权重部署说明（当前默认）](adapters/searchstudio-g1n-nora-r64/README.md)
- [SearchReader v3 NoRA 权重部署说明（历史兼容归档）](adapters/dsh-searchreader-g1n-v3-r64/README.md)
- [纯续写与因果工坊提示词规范](PROMPTS.md)
- [RWKV Chat API 使用说明](docs/API-使用说明.md)
- [服务器部署、NoRA 合模/热挂载与公网转发架构](docs/server-gpu3.md)
- [Docker 与异步任务运维](docs/jobs-api.md)
- [真实问答质量状态](docs/quality-status.md)

## License

本仓库代码采用 **MIT** 协议；Hugging Face 托管的 NoRA 适配器权重遵循 **Apache-2.0** 协议（与 RWKV-7 G1N 官方基座保持一致）。
