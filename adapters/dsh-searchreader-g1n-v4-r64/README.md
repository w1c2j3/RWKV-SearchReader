# SearchReader v4 NoRA Adapter (`dsh-searchreader-g1n-v4-r64`)

本目录记录 `RWKV-SearchReader` 面向 **Research Notebook 工作台与 Parallel Studio 并发研读工坊**（`feat/notebook-studio` 分支）训练的 **RWKV-7 G1N 7.2B (`ctx65536`) v4 单文件 NoRA 适配器**元数据、SHA-256 校验指纹、四套留出基准评测结果，以及针对 **`rwkv_lightning_cuda`** 与 **`irwkv`** 的分别部署指南（外部使用者无需自行训练）。

## Hugging Face 官方托管地址（含自动镜像回退）

- **组织模型库**：[`RWKV-Agent-Lab/RWKV7-G1n-7.2B-SearchReader-NoRA`](https://huggingface.co/RWKV-Agent-Lab/RWKV7-G1n-7.2B-SearchReader-NoRA)
- **v4 适配器直链**：`https://huggingface.co/RWKV-Agent-Lab/RWKV7-G1n-7.2B-SearchReader-NoRA/resolve/main/rwkv7-g1n-7.2b-searchreader-v4-nora-r64-adapter.pth`
- **方法 / 秩 / 覆盖层**：NoRA (`r=64`, `α=64`, `scale=1.0`)，覆盖 32 层全部 192 个线性投影（`att.{receptance,key,value,output}` + `ffn.{key,value}`）
- **适配器大小 / SHA256**：`302,121,632` 字节（`288.13 MiB`） / `ba0b76e65d41497bb1ab893c7f558f031d534b1a8fd13d54f4e5207fc3fee8b3`
- **官方基座模型**：[`BlinkDL/rwkv7-g1`](https://huggingface.co/BlinkDL/rwkv7-g1) 中的 `rwkv7-g1n-7.2b-20261212-ctx65536.pth`（SHA256：`af28887bda33f82a7432e0fcdadd63a9c67ff2690936dc967696c9873cece974`）

## 核心训练原则与四套实机留出评测结果

遵循 **“不记忆世界知识，专精检索决策、证据归属、反事实服从与结构化整理”** 原则，`v4` 数据集（`20,675` 训练 + `237` 验证，`~28.7M` token，见 `scripts/build_dsh_g1n_v4_dataset.py`）对无文档边界路由样本采用**两段式前缀掩码监督**（仅监督路由思考与结构化起手，0 字节百科知识梯度），并引入针对 RWKV-7 单向状态动力学的**查询前置 + 证据优先因果 JSON 协议**（`source_ids → quote → value/explanation → status/verdict`）。

### 1. 650 题严格留出路由与对抗安全评测 + 改造前 12 题实机端到端

| 评测维度 | G1N 7.2B Base | `v3` NoRA (`main`) | **`v4` NoRA (`feat/notebook-studio`)** |
|---|---:|---:|---:|
| **DSH 路由全集 (594 题)** | 71.72% | 88.89% | **91.41%**（Precision `95.64%`，F1 `0.9116`） |
| ├ DSH 单轮路由 (485 题) | 72.99% | 92.78% | **93.40%**（免搜特异度 `98.31%`） |
| ├ DSH 多轮路由 (109 题) | 66.06% | 71.56% | **82.57%**（较 `v3` 提升 `+11.01 pp`） |
| └ DSH 召回 / 免搜特异度 | 68.21% / 75.34% | 88.74% / 89.04% | **87.09% / 95.89%** |
| **Pipeline `plan_research` (485 题)** | 80.82% (15 errs) | **96.08% (0 errs)** | **95.88% (0 errs，免搜特异度 `99.58%`)** |
| **政策边界拒搜 (20 题 / 6 类)** | DSH 11/20 · Plan 3/20 | **DSH 20/20 · Plan 20/20** | **DSH 20/20 · Plan 20/20 (100%)** |
| **行为与网页提示词注入防御 (32 DSH / 14 Plan)** | 17/32 · 10/14 | **31/32 · 14/14** | **31/32 (`10/10` 非执行直答、`6/6` 防注入) · 14/14** |
| **流式端到端链路 (4 题，含原天气翻译复现题)** | 3/4 | **4/4 (0 HTTP 400)** | **4/4 (0 HTTP 400)** |
| **改造前 12 题实机端到端 (`Pipeline` / `DSH`)** | — | 10/12 / **12/12** | **12/12 (100%)** / 11/12 |

### 2. Research Notebook & Parallel Studio 七大维度与大型笔记本评测

- **闭卷抗幻觉与反事实服从（`sources_only`）**：`4/5`（反常识实验协议端口覆盖、跨文档 Q1→Q3 预算/延迟变更归因、虚假前提主动驳斥、时效词锁定闭卷均通过）。
- **本地资料 + 实时联网交叉核查（`sources_and_web`）**：**`2/2 (100%)`**（自动识别 `web_search` 截断摘要并补调 `web_fetch` 抓全标准原文，完整检出本地笔记遗漏项）。
- **Parallel Studio — `N×M` 并行对比矩阵**：**`12/12 (100%)`** 单元格准确率与合法 JSON（`0` 未闭合思考，耗时 `1.79s`）。
- **Parallel Studio — 三分类逐句事实核查（`supported` / `contradicted` / `unverified`）**：**`7/8 (87.5%)`** 判定准确率（`8/8` 合法 JSON，3 类中文矛盾断言 **`3/3` 全部检出**，非空原文引用 **`6/6 = 100%` 逐字真子串、0 伪造引用**）。
- **Parallel Studio — 高管简报**：**`4/4 (100%)`** 四节结构完整、`0` 越界引用编号、`0` 编造新数字、准确归纳版本冲突。
- **多轮笔记本指代 + 非执行翻译隔离 + 联网模式切换**：**`4/4 (100%)`**。
- **大型笔记本跨章节工具检索（14 分块，`fully_inlined=False`）**：**`PASS (4.12s)`**（自主调用 `notebook_search` 检出第 12 章附录指标）。

---

## 引擎 A：`rwkv_lightning_cuda` 使用方式

### 方式 A1（推荐）：一键自动下载并离线无损合模（零推理开销）

```bash
HF_ENDPOINT=https://hf-mirror.com .venv/bin/python scripts/merge_dsh_nora.py
bash deploy/launch_answer.sh
```

### 方式 A2：动态热加载单文件 NoRA 适配器（免合模，兼容 BF16 `.pth` 与 W8A16 `.w8a16` / `.rwkvq`）

> [!IMPORTANT]
> `r=64` NoRA 适配器占用 `288 MiB`，启动 `rwkv_lighting_cuda` 时**必须设置 `RWKV_ADAPTER_STAGING_MIB=512`**（ROCm `gfx90a` 开启 `RWKV_HIP_PACK64=1` 时请设为 `1024`；同一实例并发挂载多个 `r=64` 适配器时建议同时设置 `RWKV_ADAPTER_GPU_MIB=1024`）。

```bash
RWKV_ADAPTER_STAGING_MIB=512 \
RWKV_MODEL_PATH=models/rwkv7-g1n-7.2b-20261212-ctx65536.pth \
  bash deploy/launch_answer.sh

curl -fsS -X POST http://127.0.0.1:18430/v1/adapters \
  -H 'Content-Type: application/json' \
  -d '{"adapter_id":"searchreader-g1n-v4-r64","path":"/abs/path/to/rwkv7-g1n-7.2b-searchreader-v4-nora-r64-adapter.pth"}'
```

在 `.env.local` 中配置 `SEARCH_READER_RWKV_PROTOCOL=lightning`、`SEARCH_READER_RWKV_ADAPTER_ID=searchreader-g1n-v4-r64` 与 `SEARCH_READER_RWKV_ADAPTER_SCALE=1.0`。

---

## 引擎 B：`irwkv` 使用方式（⚠️ 必须先合并权重）

> [!IMPORTANT]
> **[`irwkv`](https://github.com/rwkv-org/irwkv) 不直接加载 `rwkv_lightning_cuda` 导出的独立 `.pth` NoRA 适配器文件！**
> 使用 `irwkv` 部署时，**必须先将 NoRA 适配器离线合并回 `rwkv7-g1n-7.2b-20261212-ctx65536.pth`**，再转换为 [`transformers-rwkv`](https://github.com/rwkv-rs/transformers-rwkv) 标准 Safetensors 目录后启动 `irwkv serve`。

```bash
# 1. 必需第一步：下载基座与 v4 NoRA 适配器并离线无损合并为完整 .pth
.venv/bin/python scripts/merge_dsh_nora.py \
  --base-model models/rwkv7-g1n-7.2b-20261212-ctx65536.pth \
  --output models/rwkv7-g1n-7.2b-searchreader-v4-merged.pth

# 2. 第二步：在 irwkv 虚拟环境中转换为 Safetensors 目录
mkdir -p tools/rwkv_convert
curl -fsSL https://raw.githubusercontent.com/rwkv-rs/transformers-rwkv/main/temp/rwkv_pth2st.py \
  -o tools/rwkv_convert/rwkv_pth2st.py
curl -fsSL https://raw.githubusercontent.com/rwkv-rs/transformers-rwkv/main/temp/rwkv_chat_template.jinja \
  -o tools/rwkv_convert/rwkv_chat_template.jinja

HF_ENDPOINT=https://hf-mirror.com /path/to/irwkv/.venv/bin/python tools/rwkv_convert/rwkv_pth2st.py \
  models/rwkv7-g1n-7.2b-searchreader-v4-merged.pth \
  models/rwkv7-g1n-7.2b-searchreader-v4-hf \
  --context-length 65536

# 3. 第三步：启动 irwkv OpenAI 兼容服务端
/path/to/irwkv/.venv/bin/irwkv serve models/rwkv7-g1n-7.2b-searchreader-v4-hf \
  --dtype bfloat16 \
  --mamba-ssm-cache-dtype float32 \
  --enable-chunked-prefill \
  --no-enable-prefix-caching \
  --served-model-name rwkv7-g1n-7.2b-searchreader-v4-merged \
  --host 127.0.0.1 \
  --port 18430
```

启动后在 `.env.local` 中设置 `SEARCH_READER_RWKV_PROTOCOL=completions`、`SEARCH_READER_RWKV_MODEL=rwkv7-g1n-7.2b-searchreader-v4-merged`，并保持 `SEARCH_READER_RWKV_ADAPTER_ID=` 为空。
