# SearchReader v3 Ortho-LoRA / NoRA Adapter (`dsh-searchreader-g1n-v3-r64`)

本目录保存 `RWKV-SearchReader` 针对 **RWKV-7 G1N 7.2B (`ctx65536`)** 训练的 **v3 Ortho-LoRA / NoRA 单文件适配器**元数据、校验指纹、650 题留出评测结果，以及面向 **`rwkv_lightning_cuda`** 与 **`irwkv`** 两套推理引擎的分别部署指南（外部使用者无需自行训练）。

## Hugging Face 官方托管地址（含自动镜像回退）

- **组织模型库**：[`RWKV-Agent-Lab/RWKV7-G1n-7.2B-SearchReader-NoRA`](https://huggingface.co/RWKV-Agent-Lab/RWKV7-G1n-7.2B-SearchReader-NoRA)
- **适配器直链**：`https://huggingface.co/RWKV-Agent-Lab/RWKV7-G1n-7.2B-SearchReader-NoRA/resolve/main/rwkv7-g1n-7.2b-searchreader-v3-ortho-r64-adapter.pth`
- **方法 / 秩 / 覆盖层**：Ortho-LoRA (`r=64`, `α=64`, `scale=1.0`, `lr_a_mult=2.5`, `adam_eps=1e-10`)，100% 兼容标准 NoRA 推理与合模协议，覆盖 32 层全部 192 个线性投影（`att.{receptance,key,value,output}` + `ffn.{key,value}`）
- **适配器大小 / SHA256**：`302,121,632` 字节（`288.13 MiB`） / `34b2c0f2a791e8a1173c73c4ce59313893061b79cfec611580e578a22eb503af`
- **官方基座模型**：[`BlinkDL/rwkv7-g1`](https://huggingface.co/BlinkDL/rwkv7-g1) 中的 `rwkv7-g1n-7.2b-20261212-ctx65536.pth`（SHA256：`af28887bda33f82a7432e0fcdadd63a9c67ff2690936dc967696c9873cece974`）

## 严格留出 650 题评测摘要（零数据泄露）

| 评测维度 | G1N 7.2B Base | v2 Ortho-LoRA | **v3 Ortho-LoRA (`adapter-final.pth`)** |
|---|---:|---:|---:|
| **DSH 路由全集 (594 题)** | 71.72% (105 errs) | 76.09% (20 errs) | **88.89%**（`+17.17 pp`；`@256` 43 截断 / 生产 `@2048+恢复` **0 errs**、严格 `87.37%`） |
| ├ DSH 单轮路由 (485 题) | 72.99% | 81.65% | **92.78%** |
| ├ DSH 多轮路由 (109 题) | 66.06% | 51.38% | **71.56%**（Greedy `78.90%`） |
| └ DSH 召回 / 免搜特异度 | 68.21% / 75.34% | 96.69% / 54.79% | **88.74% / 89.04%**（F1 `0.8904`） |
| **Pipeline `plan_research` (485 题)** | 80.82% (15 errs) | 95.88% (2 errs) | **96.08% (0 errs，免搜特异度 `237/237` / 检索精确率 `229/229`)** |
| **政策边界拒搜 (20 题 / 6 类)** | DSH 11/20 · Plan 3/20 | DSH 1/20 · Plan 6/20 | **DSH 20/20 (100%) · Plan 20/20 (100%)** |
| **行为与对抗测试 (32 DSH / 14 Plan)** | 17/32 · 10/14 | 32/32 · 12/14 | **31/32 (9/10 非执行直答) · 14/14 (100%)** |
| **流式端到端链路 (含原复现题)** | 3/4 | 3/4 | **4/4 (0 HTTP 400)** |

## 引擎 A：`rwkv_lightning_cuda` 使用方式

### 方式 A1（推荐）：一键下载并离线无损合模（零推理开销）

```bash
HF_ENDPOINT=https://hf-mirror.com .venv/bin/python scripts/merge_dsh_nora.py
bash deploy/launch_answer.sh
```

> 若本机已安装 `rwkv_peft_weight_merge`，会自动调用 C++ 多线程合并；未安装或无 PyTorch 时自动启用内置纯 `numpy` 行分块流式 ZIP64 合并器（内存 `< 400 MiB`，与 C++ 合模在 64.4 亿权重上逐位一致）。

### 方式 A2：动态热加载单文件 NoRA 适配器（免合模，兼容 BF16 `.pth` 与 W8A16 `.w8a16` / `.rwkvq`）

> [!IMPORTANT]
> v3 `r=64` 适配器占用 `288 MiB`，启动 `rwkv_lighting_cuda` 时**必须设置 `RWKV_ADAPTER_STAGING_MIB=512`**（默认值 `128 MiB` 会导致首次推理返回 `HTTP 400: adapter exceeds pinned staging budget`；若在 ROCm `gfx90a` 上开启 `RWKV_HIP_PACK64=1` 请设为 `1024`，若同一实例并发热挂载多个 `r=64` 适配器请同时设置 `RWKV_ADAPTER_GPU_MIB=1024`）。

```bash
RWKV_ADAPTER_STAGING_MIB=512 \
RWKV_MODEL_PATH=models/rwkv7-g1n-7.2b-20261212-ctx65536.pth \
  bash deploy/launch_answer.sh

curl -fsS -X POST http://127.0.0.1:18430/v1/adapters \
  -H 'Content-Type: application/json' \
  -d '{"adapter_id":"searchreader-g1n-v3-r64","path":"/abs/path/to/rwkv7-g1n-7.2b-searchreader-v3-ortho-r64-adapter.pth"}'
```

然后在 `.env.local` 中设置：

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

## 引擎 B：`irwkv` 使用方式（⚠️ 必须先合并权重）

> [!IMPORTANT]
> **[`irwkv`](https://github.com/rwkv-org/irwkv) 不直接加载 `rwkv_lightning_cuda` 导出的独立 `.pth` NoRA 适配器文件！**
> 使用 `irwkv` 部署时，**必须先将 NoRA 适配器离线合并回 `rwkv7-g1n-7.2b-20261212-ctx65536.pth`**，再转换为 [`transformers-rwkv`](https://github.com/rwkv-rs/transformers-rwkv) 标准 Safetensors 目录后启动 `irwkv serve`。

```bash
# 1. 必需第一步：下载基座与 NoRA 适配器并离线无损合并为完整 .pth
.venv/bin/python scripts/merge_dsh_nora.py \
  --base-model models/rwkv7-g1n-7.2b-20261212-ctx65536.pth \
  --output models/rwkv7-g1n-7.2b-searchreader-v3-merged.pth
# （或使用 C++ 合并工具：rwkv_peft_weight_merge --method nora --model ... --adapter ... --output ... --threads 24）

# 2. 第二步：拉取 2 个轻量转换脚本，在 irwkv 虚拟环境中转换为 Safetensors 目录
mkdir -p tools/rwkv_convert
curl -fsSL https://raw.githubusercontent.com/rwkv-rs/transformers-rwkv/main/temp/rwkv_pth2st.py \
  -o tools/rwkv_convert/rwkv_pth2st.py
curl -fsSL https://raw.githubusercontent.com/rwkv-rs/transformers-rwkv/main/temp/rwkv_chat_template.jinja \
  -o tools/rwkv_convert/rwkv_chat_template.jinja

HF_ENDPOINT=https://hf-mirror.com /path/to/irwkv/.venv/bin/python tools/rwkv_convert/rwkv_pth2st.py \
  models/rwkv7-g1n-7.2b-searchreader-v3-merged.pth \
  models/rwkv7-g1n-7.2b-searchreader-v3-hf \
  --context-length 65536

# 3. 第三步：启动 irwkv OpenAI 兼容服务端（快速评测可前置 IRWKV_RWKV_TUNING_MODE=inspect）
/path/to/irwkv/.venv/bin/irwkv serve models/rwkv7-g1n-7.2b-searchreader-v3-hf \
  --dtype bfloat16 \
  --mamba-ssm-cache-dtype float32 \
  --enable-chunked-prefill \
  --no-enable-prefix-caching \
  --served-model-name rwkv7-g1n-7.2b-searchreader-v3-merged \
  --host 127.0.0.1 \
  --port 18430
```

启动后在 `.env.local` 中配置（保持 `SEARCH_READER_RWKV_ADAPTER_ID=` 为空）：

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
