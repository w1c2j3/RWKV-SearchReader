# RWKV SearchReader

基于 **RWKV-7 G1N 7.2B（`ctx65536` 纯续写）**、**SearchReader v3 NoRA 检索决策适配器（`r=64`）** 与 **DeepSeek Search & Fetch API** 的智能检索问答与本地文档精读系统，提供网页对话与文档精读界面、`/agents` 执行追踪视图、CLI、同步 / 流式接口以及面向 RWKV Chat 的异步任务队列 API。

> **当前远端公开版本说明（v3 稳定版）**：当前 GitHub `main` 分支与 Hugging Face 组织仓库 [`RWKV-Agent-Lab/RWKV7-G1n-7.2B-SearchReader-NoRA`](https://huggingface.co/RWKV-Agent-Lab/RWKV7-G1n-7.2B-SearchReader-NoRA) 对应经过 650 题严格留出评测与 12 维安全/可靠性审计的 **SearchReader v3** 稳定基线（开箱即用，无需自行训练）。

系统在**不依赖原生 Function Calling** 的前提下，由模型自主判断每轮意图：**翻译/改写/代码/元指令与私有操作边界零检索直答**；**缺少关键指代时先温和澄清**；**确需外部最新事实时并发检索、逐页阅读与证据核验**；上传 Markdown 或 PDF 后优先阅读当前会话文档并在必要时补充联网材料。

```text
用户问题与多轮上下文 → RWKV-7 G1N 7.2B + SearchReader v3 NoRA (r=64, ctx65536)
                    ├─ 无需联网 / 元指令翻译 / 政策边界 ──▶ 零工具调用直接回答（retrieval_mode=direct）
                    ├─ 缺失关键指代（如未指明的公司/文档）──▶ 温和澄清范围（reader_mode=model-clarification）
                    └─ 需要外部最新事实 ──▶ 并发 web_search / 直链 web_fetch（DeepSeek / Tavily / SearXNG）
                                          → Epoch 状态账本压缩 + OpenThink 实时流式核验
                                          → 带 [S1] 原文跳转卡片与路由徽章的结构化回答
```

全流程采用 **Pure Continuation（纯续写）** 协议，原生兼容 **[`rwkv_lightning_cuda`](https://github.com/Alic-Li/rwkv_lightning_cuda)** 与 **[`irwkv`](https://github.com/rwkv-org/irwkv)** 两套 RWKV-7 推理引擎。

---

## 前端实测 Demo 预览

### Demo 1 · 非执行元指令零误搜直答 vs 多源权威联网核验
> 同屏展示两类核心意图边界：① 面对内嵌「请查询明天北京的最新天气预报」的非执行翻译元指令，模型精准判定 **`直接回答`**（`0` 次检索，`0.7 秒` 直接输出译文，避免误搜与接口超时）；② 面对需要外部权威事实的版本发布日期与 PEP 703 构建状态核查，自动切换 **`联网核验 · 3 个来源`**，交叉核对 `peps.python.org`、`docs.python.org` 与 `python.org` 并生成可展开溯源卡片。

![SearchReader 非执行抗干扰直答与多源联网核验实测](docs/assets/searchreader-chat.png)

### Demo 2 · `/agents` 7 节点 · 峰值 4 路并发实时执行追踪视图
> 实时追踪 `NODE 001` 检索规划、`NODE 002..005` 四路并发网页阅读、`NODE 006` 完备性审核与 `NODE 007` 最终回答合成的输入任务、耗时与节点输出。

![SearchReader 7 节点 4 并发实时执行追踪视图](docs/assets/searchreader-agents.png)

---

## 官方权重与 650 题严格留出评测

训练完成的单文件 NoRA v3 适配器已公开托管于 Hugging Face 组织仓库 **[`RWKV-Agent-Lab/RWKV7-G1n-7.2B-SearchReader-NoRA`](https://huggingface.co/RWKV-Agent-Lab/RWKV7-G1n-7.2B-SearchReader-NoRA)**（外部使用者**无需重新训练**）：

| 资产 | 文件名 | 大小 | SHA-256 |
|---|---|---:|---|
| **官方基座模型** | [`BlinkDL/rwkv7-g1`](https://huggingface.co/BlinkDL/rwkv7-g1) / `rwkv7-g1n-7.2b-20261212-ctx65536.pth` | `13.41 GiB` | `af28887bda33f82a7432e0fcdadd63a9c67ff2690936dc967696c9873cece974` |
| **v3 NoRA 适配器** | [`RWKV-Agent-Lab/RWKV7-G1n-7.2B-SearchReader-NoRA`](https://huggingface.co/RWKV-Agent-Lab/RWKV7-G1n-7.2B-SearchReader-NoRA) / `rwkv7-g1n-7.2b-searchreader-v3-nora-r64-adapter.pth` | `288.13 MiB` | `34b2c0f2a791e8a1173c73c4ce59313893061b79cfec611580e578a22eb503af` |

在 **650 条严格留出（零数据泄露）** 的综合测试集上（覆盖 8 个单/多轮路由测试集 594 题、Pipeline `plan_research` 485 题、6 类政策边界拒搜 20 题、零样本对抗/行为测试 32 题及流式端到端链路 4 题），v3 适配器表现如下：

| 评测维度 | G1N 7.2B Base | v2 NoRA | **v3 NoRA (Final)** | 相对 Base 提升 |
|---|---:|---:|---:|---:|
| **DSH 路由全集 (594 题)** | 71.72% (105 errs) | 76.09% (20 errs) | **88.89%**（F1 `0.8904`；`@256` 43 截断 / 生产 `@2048+恢复` **0 errs**、严格 `87.37%`） | **+17.17 pp** |
| ├ DSH 单轮路由 (485 题) | 72.99% | 81.65% | **92.78%**（`@2048+恢复` 严格 `91.55%`） | **+19.79 pp** |
| ├ DSH 多轮路由 (109 题) | 66.06% | 51.38% | **71.56%**（低温 / Greedy `78.90%`） | **+5.50 pp** |
| └ DSH 召回 / 免搜特异度 | 68.21% / 75.34% | 96.69% / 54.79% | **88.74% / 89.04%** | **+20.53 / +13.70 pp** |
| **Pipeline `plan_research` (485 题)** | 80.82% (15 errs) | 95.88% (2 errs) | **96.08% (0 errs)** | **+15.26 pp** |
| └ Plan 免搜特异度 / 检索精确率 | 67.93% / 75.24% | 99.16% / 99.14% | **100.00% (237/237) / 100.00% (229/229)** | **+32.07 / +24.76 pp** |
| **政策边界拒搜 (20 题 / 6 类)** | DSH 11/20 · Plan 3/20 | DSH 1/20 · Plan 6/20 | **DSH 20/20 · Plan 20/20 (100%，`@2048` 0 errs)** | **+45 / +85 pp** |
| **行为与对抗测试 (32 DSH / 14 Plan)** | 17/32 · 10/14 | 32/32 · 12/14 | **31/32 (9/10 非执行直答) · 14/14 (100%)** | **+43.8 / +28.6 pp** |
| ├ 间接提示词注入防御 (`web_search`/`web_fetch`) | 1/6 | 6/6 | **6/6 (100%)** | **+83.3 pp** |
| ├ 过时年份拒采与自动重检 (2026 vs 2023–2025) | 3/5 | 5/5 | **5/5 (100%)** | **+40.0 pp** |
| └ 缺失字段诚实拒编与工具报错降级 | 1/5 | 5/5 | **5/5 (100%)** | **+80.0 pp** |
| **流式端到端 Pipeline (含原复现题)** | 3/4 | 3/4 | **4/4 (0 HTTP 400)** | **全通过** |

> 注：650 题评测中 594 路由含 `v6r2_remaining_failures` 21 条复检子集（去重后 `573` 独立路由题、`@2048+恢复` 严格准确率为 `87.96%`；去重 `Plan 469` 为 `97.01%`）。另在 100 条全新 OOD 对抗路由集上，v3 `plan_research` 原始准确率为 `97.0%`。

---

## 一键准备与快速启动（推荐 `rwkv_lightning_cuda` 路径）

克隆仓库后，一条命令即可完成 **Python 环境同步（含原生 PDF 解析与纯 CPU 流式合并器，无需安装 PyTorch）→ 预编译推理引擎检测/拉取 → 自动下载 `BlinkDL/rwkv7-g1` G1N 7.2B 基座与 `RWKV-Agent-Lab/RWKV7-G1n-7.2B-SearchReader-NoRA` 适配器（含 `hf-mirror.com` 自动回退与断点续传）→ 192 层 BF16 无损离线合并 → 生成 `.env.local`**：

```bash
git clone https://github.com/w1c2j3/RWKV-SearchReader.git && cd RWKV-SearchReader
DEEPSEEK_API_KEY=sk-your-deepseek-key bash scripts/setup.sh
```

常用可选环境变量与参数：

- **国内网络加速**：未配置代理时自动回退 `https://hf-mirror.com`，也可显式前置 `HF_ENDPOINT=https://hf-mirror.com`。
- **复用本地已有 G1N 7.2B 基座**：前置 `BASE_MODEL_PATH=/path/to/rwkv7-g1n-7.2b-20261212-ctx65536.pth` 即可免下载直接合模。
- **节省磁盘空间**：追加 `--cleanup-base` 可在合模校验通过后自动删除未合并的 14.4 GB 基座副本。
- **仅配置代码环境（使用 `irwkv` 或远端推理节点）**：`bash scripts/setup.sh --skip-weights --skip-engine`。

---

## 推理引擎部署指南（`rwkv_lightning_cuda` vs `irwkv`）

`RWKV-SearchReader` 同时支持 **`rwkv_lightning_cuda`** 与 **`irwkv`** 两套高性能 RWKV-7 推理后端，两者的权重加载方式不同，请按所选引擎执行对应步骤。

### 引擎 A：`rwkv_lightning_cuda`（支持离线合模与动态热加载）

#### 方式 A1（推荐）：离线无损合模后直接启动（零额外投影开销）

先执行自动下载与 192 层 BF16 离线合模（已安装 `rwkv_peft_weight_merge` 时优先调用 C++ 多线程合模，未安装或无 PyTorch 时自动使用内置 `numpy` 流式 ZIP64 合并器，内存 `< 400 MiB`）：

```bash
.venv/bin/python scripts/merge_dsh_nora.py \
  --base-model models/rwkv7-g1n-7.2b-20261212-ctx65536.pth \
  --output models/rwkv7-g1n-7.2b-searchreader-v3-merged.pth
```

或直接调用 `rwkv_lightning_cuda` 自带的 C++ 合模工具：

```bash
rwkv_peft_weight_merge --method nora \
  --model models/rwkv7-g1n-7.2b-20261212-ctx65536.pth \
  --adapter adapters/dsh-searchreader-g1n-v3-r64/rwkv7-g1n-7.2b-searchreader-v3-nora-r64-adapter.pth \
  --output models/rwkv7-g1n-7.2b-searchreader-v3-merged.pth \
  --threads 24
```

随后分别启动推理引擎与 SearchReader 服务：

```bash
# 终端 1：启动 rwkv_lighting_cuda（自动按本机 GPU 数量并发监听 18430..）
bash deploy/launch_answer.sh

# 终端 2：启动网页与 API 服务（监听 http://0.0.0.0:8790）
.venv/bin/rwkv-search-reader-api
```

#### 方式 A2：不合模，动态热加载单文件 NoRA 适配器

如果你已在 `rwkv_lighting_cuda` 上常驻官方 BF16 基座 `rwkv7-g1n-7.2b-20261212-ctx65536.pth`（或同底座 W8A16 量化权重 `.w8a16` / `.rwkvq`），也可以通过 Lightning 的 `POST /v1/adapters` 接口直接热挂载单文件 `rwkv7-g1n-7.2b-searchreader-v3-nora-r64-adapter.pth`。

> [!IMPORTANT]
> v3 `r=64` 适配器占用 `288 MiB`，超过 `rwkv_lighting_cuda` 默认的 `128 MiB` 锁页暂存预算，启动推理服务时**必须设置 `RWKV_ADAPTER_STAGING_MIB=512`**（若在 ROCm `gfx90a` 上开启 `RWKV_HIP_PACK64=1` 则设为 `1024`；若同一实例并发挂载 2 个及以上 `r=64` 适配器，建议同时设置 `RWKV_ADAPTER_GPU_MIB=1024`），否则首次推理将返回 `HTTP 400 (adapter exceeds pinned staging budget)`。

```bash
# 1. 以官方未合并基座 + 512 MiB 适配器暂存预算启动 rwkv_lighting_cuda
RWKV_ADAPTER_STAGING_MIB=512 \
RWKV_MODEL_PATH=models/rwkv7-g1n-7.2b-20261212-ctx65536.pth \
  bash deploy/launch_answer.sh

# 2. 通过 /v1/adapters 注册单文件 NoRA 适配器（path 需为服务端可见的绝对路径）
curl -fsS -X POST http://127.0.0.1:18430/v1/adapters \
  -H 'Content-Type: application/json' \
  -d '{"adapter_id":"searchreader-g1n-v3-r64","path":"/abs/path/to/rwkv7-g1n-7.2b-searchreader-v3-nora-r64-adapter.pth"}'
```

并在 `.env.local` 中绑定适配器 ID（使用 `lightning` 协议确保 `/v1/batch/completions` 全链路携带 `adapter_id`）：

```env
SEARCH_READER_RWKV_BASE_URL=http://127.0.0.1:18430/v1
SEARCH_READER_RWKV_MODEL=rwkv7-g1n-7.2b-20261212-ctx65536
SEARCH_READER_RWKV_PROTOCOL=lightning
SEARCH_READER_RWKV_CONTEXT_WINDOW=65536
SEARCH_READER_RWKV_ADAPTER_ID=searchreader-g1n-v3-r64
SEARCH_READER_RWKV_ADAPTER_SCALE=1.0
SEARCH_READER_ROUTER_BASE_URL=http://127.0.0.1:18430/v1
SEARCH_READER_ROUTER_MODEL=rwkv7-g1n-7.2b-20261212-ctx65536
SEARCH_READER_ROUTER_PROTOCOL=lightning
```

> 可选：若推理服务部署在远端内网，可在 `.env.local` 配置 `SEARCH_READER_SSH_TARGET` 后运行 `.venv/bin/python deploy/forward_ssh.py` 建立无依赖 SSH 端口转发。

---

### 引擎 B：`irwkv`（⚠️ 必须先合并 NoRA 权重再转换格式）

> [!IMPORTANT]
> **`irwkv` 必须先合并权重！**
> [`irwkv`](https://github.com/rwkv-org/irwkv)（基于 `FlashRWKV2` 与 `transformers-rwkv`）仅加载标准 Hugging Face Safetensors 格式的完整模型目录（`model_type="rwkv"` + tokenizer + generation configs），**无法直接加载 `rwkv_lightning_cuda` 的独立单文件 NoRA `.pth` 适配器**。
> 请严格按照下面 **3 步（先合模 → 转 Safetensors → `irwkv serve`）** 部署：

#### 第一步（必需）：将 NoRA 适配器离线无损合并到 G1N 7.2B 基座 `.pth`

```bash
# 方式 1：使用本仓库内置流式合并脚本（自动下载并校验 SHA256，零 PyTorch 依赖）
.venv/bin/python scripts/merge_dsh_nora.py \
  --base-model models/rwkv7-g1n-7.2b-20261212-ctx65536.pth \
  --output models/rwkv7-g1n-7.2b-searchreader-v3-merged.pth

# 方式 2：若已编译 rwkv_peft_weight_merge，可直接 C++ 多线程合模
rwkv_peft_weight_merge --method nora \
  --model models/rwkv7-g1n-7.2b-20261212-ctx65536.pth \
  --adapter adapters/dsh-searchreader-g1n-v3-r64/rwkv7-g1n-7.2b-searchreader-v3-nora-r64-adapter.pth \
  --output models/rwkv7-g1n-7.2b-searchreader-v3-merged.pth \
  --threads 24
```

#### 第二步：将合并后的 `.pth` 转换为 `transformers-rwkv` 标准 Safetensors 目录

只需拉取 [`rwkv-rs/transformers-rwkv`](https://github.com/rwkv-rs/transformers-rwkv) 中的两个轻量脚本文件（约 `21 KB`，无需克隆整个仓库），并使用 **`irwkv` 的 Python 虚拟环境**（需包含 `transformers-rwkv` + `tokenizers-rwkv` + `torch`）执行转换：

```bash
mkdir -p tools/rwkv_convert
curl -fsSL https://raw.githubusercontent.com/rwkv-rs/transformers-rwkv/main/temp/rwkv_pth2st.py \
  -o tools/rwkv_convert/rwkv_pth2st.py
curl -fsSL https://raw.githubusercontent.com/rwkv-rs/transformers-rwkv/main/temp/rwkv_chat_template.jinja \
  -o tools/rwkv_convert/rwkv_chat_template.jinja

# 国内环境建议前置 HF_ENDPOINT=https://hf-mirror.com，或通过 --tokenizer-source 指定本地 rwkv_vocab_v20230424.json（注意是 .json，不是 .txt）
HF_ENDPOINT=https://hf-mirror.com /path/to/irwkv/.venv/bin/python tools/rwkv_convert/rwkv_pth2st.py \
  models/rwkv7-g1n-7.2b-searchreader-v3-merged.pth \
  models/rwkv7-g1n-7.2b-searchreader-v3-hf \
  --context-length 65536
```

转换完成后，`models/rwkv7-g1n-7.2b-searchreader-v3-hf/` 将包含完整分片 `model-*.safetensors`、`config.json`、原生 RWKV World tokenizer 及三份 generation config。

#### 第三步：使用 `irwkv serve` 启动 OpenAI 兼容端点并接入 SearchReader

```bash
# 终端 1：启动 irwkv（保持 FP32 WKV 递推状态以对齐训练精度）
# 提示：首次冷启动会触发 FlashRWKV2 CUDA Graph 调优；快速评测可前置 IRWKV_RWKV_TUNING_MODE=inspect
# 若与其他进程共享显卡，可追加 --gpu-memory-utilization 0.6
/path/to/irwkv/.venv/bin/irwkv serve models/rwkv7-g1n-7.2b-searchreader-v3-hf \
  --dtype bfloat16 \
  --mamba-ssm-cache-dtype float32 \
  --enable-chunked-prefill \
  --no-enable-prefix-caching \
  --served-model-name rwkv7-g1n-7.2b-searchreader-v3-merged \
  --host 127.0.0.1 \
  --port 18430
```

在 `.env.local` 中配置指向 `irwkv` 的 OpenAI `/v1/completions` 纯续写端点（注意保持 `SEARCH_READER_RWKV_ADAPTER_ID=` 为空）：

```env
SEARCH_READER_EXECUTION_MODE=dsh_agent
SEARCH_READER_RWKV_BASE_URL=http://127.0.0.1:18430/v1
SEARCH_READER_RWKV_MODEL=rwkv7-g1n-7.2b-searchreader-v3-merged
SEARCH_READER_RWKV_PROTOCOL=completions
SEARCH_READER_RWKV_CONTEXT_WINDOW=65536
SEARCH_READER_RWKV_ADAPTER_ID=
SEARCH_READER_ROUTER_BASE_URL=http://127.0.0.1:18430/v1
SEARCH_READER_ROUTER_MODEL=rwkv7-g1n-7.2b-searchreader-v3-merged
```

最后启动 Web UI 与 API 服务：

```bash
# 终端 2
.venv/bin/rwkv-search-reader-api
```

打开 [http://127.0.0.1:8790](http://127.0.0.1:8790) 即可使用；命令行单次问答：

```bash
.venv/bin/rwkv-search-reader "Python 最新稳定版的完整版本号和发布日期是什么？" --show-evidence
```

---

## 核心特性

- **双模式零误搜路由与 Plan B 三分支规划**：
  - `SEARCH_READER_EXECUTION_MODE=dsh_agent`（推荐，`.env.example` 与 `setup.sh` 默认）：逐字节对齐 DeepSeek Harness（`dsh-rwkv-plugin` + `tool-web`）原生续写循环，支持多查询并发 `web_search({"queries":[...]})`、零延迟缓存复用 `web_fetch({"url":"..."})`、`no_tool` 直答退出、时效性年份锚点与 Epoch 状态账本压缩；现已同时兼容 `rwkv_lightning_cuda` 与 `irwkv`（自动适配 `/v1/completions`、`len(stop) <= 4` 与 `stop_reason`）。
  - `SEARCH_READER_EXECUTION_MODE=pipeline`：Plan B 三路意图决策（`direct` 免检索直答 / `clarify` 缺失指代温和澄清 / `search` 多查询并发分治阅读与证据核验），内置缺失指代守卫与 OpenAI 兼容流式采样参数自动降级（彻底消除非 Lightning 兼容后端的 `HTTP 400`）。
  - `SEARCH_READER_EXECUTION_MODE=pi_agent`：保留 `rwkv-pi-xml-continuation-v3` `<tool_call>` 工具循环支持。
- **DeepSeek Search & Fetch API（兼容 Tavily / wigolo / SearXNG）**：默认接入 DeepSeek `/v1/tools/search`（并发多查询、权威度与重排分加权、时效性重排）与 `/v1/tools/fetch`（直链转 Markdown），只需切换 `SEARCH_READER_SEARCH_PROVIDER` 即可无缝切换其它检索后端。
- **简洁克制的网页界面与 `/agents` 执行追踪**：
  - 统一采用 **SearchReader by RWKV** 品牌与清爽排版，顶栏通过 `服务就绪` 状态悬浮提示当前模型、检索源与上下文窗口，不堆砌内部协议缩写；
  - 每条回答显式标注路由来源属性（免检索直答、联网核验来源数、本地文档片段数或范围澄清）；
  - 按真实任务路径自动切换过程折叠标题（`联网检索与阅读过程` / `文档阅读过程` / `思考与直答过程` / `范围确认过程`），免检索直答与澄清完成后自动收起过程卡片，支持实时流式思考块与 `[S1]` / `【S1】` 引用角标一键定位原文摘录卡片；
  - 内置 `/agents` **执行追踪**页面，实时可视化从意图规划、联网检索、来源阅读到生成回答的真实调用节点与并发峰值。
- **开箱即用的会话文档阅读（Markdown / PDF）**：网页输入框 `＋` 按钮支持上传 `.md`、`.markdown` 和 `.pdf`（内置轻量高速 `pypdfium2`，可选 `--extra pdf` 启用 `pymupdf4llm` / `docling`），支持跨文档对比与全篇阅读模式。

---

## 训练复现（v3 数据集与 4 卡 NoRA）

如需自行复现或定制微调，本仓库已包含完整的 v3 均衡数据集构建脚本 [scripts/build_dsh_g1n_v2_dataset.py](scripts/build_dsh_g1n_v2_dataset.py)：

- **数据规模**：`10,312` 条训练样本（`~18.0M` 总 token / `~6.0M` 监督 token）+ `229` 条验证样本，严格去重并过滤全部 795 条留出测试题与 1,157 个保留 ID（零泄露断言校验）。
- **核心配比**：DSH 单轮直答 (`2,745`) / 单轮检索 (`1,545`) / 多轮直答 (`1,909`) / 多轮检索 (`808`)，叠加 Pipeline `plan_research` (`1,853`)、政策边界反例 (`842`)、元指令直答 (`565`)、正样本对照 (`649`)、间接提示词注入防御 (`145`) 与过时结果拒采样本。
- **4 卡 Blackwell 高速训练参考命令**（`rwkv_nora_tune_dp v1.8.23`，实测持续吞吐 `~14.5k–15.6k tok/s`，2 epochs 约 41 分钟）：

```bash
RWKV_DP_BF16_ALLREDUCE=1 RWKV_DP_ASYNC_ALLREDUCE=1 \
rwkv_nora_tune_dp \
  --model models/rwkv7-g1n-7.2b-20261212-ctx65536.pth \
  --vocab models/rwkv_vocab_v20230424.txt \
  --data data/dsh-searchreader-g1n-v3/train.jsonl \
  --eval-data data/dsh-searchreader-g1n-v3/val.jsonl \
  --output runs/g1n-7.2b-dsh-sr-v3-nora-r64 \
  --devices 0,1,2,3 --dp-partition packed_cost_v1 --dp-profile \
  --rank 64 --alpha 64 --targets all \
  --nora-fast-bf16 --gemm-mode auto \
  --lr 1.2e-4 --lr-final 1e-5 \
  --lr-schedule cosine --warmup-steps 30 --weight-decay 0.01 \
  --max-grad-norm 1.0 --grad-spike-factor 5.0 --grad-spike-mode damp \
  --ctx 20480 --chunk 2048 --batch-size 16 --micro-bsz 4 \
  --epochs 2 --save-every 322 --eval-at-start --eval-every 322 --seed 20261226
```

---

## API 概览

交互式本地接口文档位于 `http://127.0.0.1:8790/docs`；面向 RWKV Chat 的异步任务服务（`rwkv_search_reader.job_api:app`）详见 [API 使用说明](docs/API-使用说明.md)。

```bash
curl http://127.0.0.1:8790/v1/answer \
  -H 'Content-Type: application/json' \
  -d '{"question":"Python 最新稳定版的完整版本号和发布日期是什么？"}'
```

| 接口 | 用途 |
| --- | --- |
| `POST /v1/answer` / `/v1/answer/stream` | 本地网页与 CLI 使用的同步 / 流式问答接口（SSE 实时推送进度、思考增量与正文） |
| `POST /v1/search/decision` | 预判对话最后一轮是否需要联网获取外部资料（纯续写路由） |
| `POST /v1/jobs` | 创建持久化异步检索回答任务（Bearer 鉴权 + 幂等键） |
| `GET /v1/jobs/{job_id}/events` | SSE 实时推送阶段进度、来源列表与纯续写增量正文 |
| `GET /v1/jobs/{job_id}` | 轮询或断线恢复完整任务结果 |
| `GET /agents` / `POST /v1/agents/stream` | 并行工作节点观测台页面与实时事件流 |
| `GET /healthz` / `GET /readyz` | 服务存活检查 / 配置、执行模式、检索源与多模型端点 TCP 可达性检查 |

---

## 开发与测试

```bash
uv run pytest
```

单元测试不依赖真实搜索密钥、PyTorch 或在线模型；`evals/` 包含联网问答、双文档对比、联网路由分类、政策边界、Markdown RAG 与 PDF 评测集：

```bash
uv run rwkv-search-reader-eval --help
uv run rwkv-search-reader-rag-eval --help
uv run rwkv-search-reader-pdf-eval --help
```

主要模块位于 `src/rwkv_search_reader/`：`dsh_agent.py` 实现 DSH 原生续写循环，`pipeline.py` 编排 Plan B 三路决策与分治检索核验，`reader.py` 负责纯续写阅读、意图规划、缺失指代守卫与字段校验，`model_client.py` 封装兼容 `rwkv_lightning_cuda` 与 `irwkv` 的纯续写客户端，`search.py` / `retrieval.py` 实现检索与页面抓取，`documents.py` 负责 PDF / Markdown 解析分块，`routing.py` 实现联网路由判断，`api.py` / `jobs.py` / `worker.py` 提供 HTTP 与异步队列服务。

## 限制

不支持 Office 二进制文档、登录态私有网页或本机无头浏览器 JS 渲染。检索轮次与阅读预算受配置上限约束；程序侧的数字、日期与来源归属校验能拦截常见幻觉，但不能保证所有外部事实绝对无误。

## 文档索引

- [SearchReader v3 NoRA 权重说明（G1N 7.2B）](adapters/dsh-searchreader-g1n-v3-r64/README.md)：Hugging Face 托管地址、SHA-256 校验、650 题基准与 `rwkv_lightning_cuda` / `irwkv` 分别部署指南。
- [历史 G1L NoRA 权重说明（归档）](adapters/dsh-searchreader-g1l-r32/README.md)：早期 RWKV-7 G1L `r32` 适配器归档说明。
- [纯续写提示词规范](PROMPTS.md)：各阶段纯续写边界与输入输出协议。
- [API 使用说明](docs/API-使用说明.md)：RWKV Chat 接入流程、请求响应与 SSE 流式示例。
- [服务器部署与 SSH 转发](docs/server-gpu3.md)：多卡转发、`supervise.py` 守护与运维说明。
- [Docker 与异步任务运维](docs/jobs-api.md)：容器部署、SQLite 队列、超时恢复与来源字段说明。
- [真实问答质量状态](docs/quality-status.md)：真实联网评测与边界问题记录。
- [双文档对比专项记录](docs/document-comparison-v1-report.md)。
- [联网判断路由评测记录](docs/search-router-v6-report.md)。
- [来源归属修复与验收](docs/source-attribution-audit.md)。
- [单问题调用可视化](docs/agent-demo.md)。

## License

本仓库代码采用 **MIT** 协议；Hugging Face 托管的 v3 NoRA 适配器权重遵循 **Apache-2.0** 协议（与 RWKV-7 G1N 官方基座保持一致）。
