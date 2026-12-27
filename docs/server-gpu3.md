# 服务器部署、NoRA 合模/热挂载与公网转发架构

更新时间：2026-12-26。

当前默认生产架构采用 **RWKV-7 G1N 7.2B（`rwkv7-g1n-7.2b-20261212-ctx65536`）+ SearchReader v3 Ortho-LoRA / NoRA 适配器（[`RWKV-Agent-Lab/RWKV7-G1n-7.2B-SearchReader-NoRA`](https://huggingface.co/RWKV-Agent-Lab/RWKV7-G1n-7.2B-SearchReader-NoRA)，`r=64`）纯续写服务** 配合 **DeepSeek Search & Fetch API**。

系统同时支持 **[`rwkv_lightning_cuda`](https://github.com/Alic-Li/rwkv_lightning_cuda)** 与 **[`irwkv`](https://github.com/rwkv-org/irwkv)** 两套推理后端；既支持在推理机本机运行 SearchReader，也支持通过内置 SSH 端口转发守护进程连接远端推理节点，或通过 Cloudflare Tunnel / Nginx 反向代理提供 HTTPS 流式访问。

## 进程与端口拓扑

| 进程 | 监听/转发地址 | 用途 |
| --- | --- | --- |
| `forward_ssh.py`（可选） | 本机 `127.0.0.1:18430..18433` → 远端 `172.17.0.1:18430..18433` | 标准库 PTY SSH 端口转发，带文件锁与断线自动重连 |
| G1N 7.2B GPU 0..3（`rwkv_lighting_cuda` 或 `irwkv`） | `18430`、`18431`、`18432`、`18433` | 加载离线合并权重 `rwkv7-g1n-7.2b-searchreader-v3-merged.pth`（或 W8A16 量化 `.w8a16` / `.rwkvq`，或动态热挂载 NoRA 适配器） |
| `rwkv-search-reader-api`（`uvicorn`） | `0.0.0.0:8790`（或异步队列版 `job_api` `0.0.0.0:8791`） | 网页界面、`/agents` 执行追踪、实时 `delta` 流式问答、联网路由判断与异步任务 |
| `cloudflared`（可选公网联调） | `https://*.trycloudflare.com` → `http://127.0.0.1:8790` | Cloudflare 免证书 HTTPS 公网隧道转发（原生支持 SSE 流式输出） |
| `worker`（异步队列可选） | 无监听端口 | 领取并执行 SQLite 任务队列（多卡推荐 `SEARCH_READER_JOB_CONCURRENCY=4`） |

## 推理后端部署模式对比

### 1. `rwkv_lightning_cuda` 离线无损合并直接加载（推荐生产模式）

训练完成的 v3 Ortho-LoRA / NoRA 适配器可通过仓库内置的零 PyTorch 流式合并器 `scripts/merge_dsh_nora.py`（内存 `< 400 MiB`，自动下载并校验基座与适配器 SHA-256，与 C++ 逐位一致）或 `rwkv_peft_weight_merge` 合入官方基座 `.pth`，随后由 `--model-path` 直接加载，无需运行时 `adapter_id`：

```bash
# 方式 1：内置零 PyTorch 流式合并（支持 HF_ENDPOINT=https://hf-mirror.com 自动回退）
.venv/bin/python scripts/merge_dsh_nora.py \
  --base-model models/rwkv7-g1n-7.2b-20261212-ctx65536.pth \
  --output models/rwkv7-g1n-7.2b-searchreader-v3-merged.pth

# 方式 2：C++ 多线程合并
rwkv_peft_weight_merge \
  --method nora \
  --model models/rwkv7-g1n-7.2b-20261212-ctx65536.pth \
  --adapter adapters/dsh-searchreader-g1n-v3-r64/rwkv7-g1n-7.2b-searchreader-v3-ortho-r64-adapter.pth \
  --output models/rwkv7-g1n-7.2b-searchreader-v3-merged.pth \
  --threads 24
```

直接加载离线合并权重的工程优势：
- **零运行时旁路投影开销**：消除每步 192 个 `rank=64` 旁路矩阵投影与 PCIe H2D 暂存开销，单流解码吞吐接近底座满速，亦可进一步量化为 W8A16（`.w8a16` / `.rwkvq`）在 24 GB 显卡上开启高并发连续批处理（RWKV-7 为恒定状态大小 RNN，每路并发状态开销恒定，不随上下文增长膨胀）。
- **会话亲和 Prefix Cache**：`dsh_agent` 自动将同一会话请求固定在同一推理实例并携带 `x-rwkv-session-id`，结合 Append-Only Epoch 状态账本压缩，高命中率复用增量状态缓存。
- **磁盘空间友好**：当根分区余量紧张时，支持追加 `bash scripts/setup.sh --cleanup-base` 在合模校验通过后删除未合并基座副本，或将合并输出写至大容量挂载盘 / `/dev/shm/`。

### 2. `rwkv_lightning_cuda` 动态 NoRA 热挂载（适合基座常驻或多适配器切换）

若服务端已常驻未合并的官方 G1N 7.2B 基座（同时兼容 **BF16 `.pth`** 与 **W8A16 `.w8a16` / `.rwkvq`**），可通过 `POST /v1/adapters` 免重启热加载单文件 NoRA `.pth`：

- **必设暂存预算**：v3 `r=64` 适配器体积为 `288 MiB`，超过 `rwkv_lighting_cuda` 默认的 `128 MiB` 锁页暂存池，启动推理服务时**必须导出 `RWKV_ADAPTER_STAGING_MIB=512`**（ROCm `gfx90a` 开启 `RWKV_HIP_PACK64=1` 时设为 `1024`；同一实例同时并发使用多个 `r=64` 适配器时建议同时设置 `RWKV_ADAPTER_GPU_MIB=1024`）。
- 注册适配器后，在 `.env.server` / `.env.local` 中设置 `SEARCH_READER_RWKV_PROTOCOL=lightning`、`SEARCH_READER_RWKV_ADAPTER_ID=searchreader-g1n-v3-r64` 与 `SEARCH_READER_RWKV_ADAPTER_SCALE=1.0`。

### 3. `irwkv` 部署模式（⚠️ 必须先合并权重再转 Safetensors）

`irwkv` 仅加载标准 `transformers-rwkv` Hugging Face Safetensors 目录，**不支持直接挂载独立单文件 NoRA `.pth` 适配器**。生产或本地使用 `irwkv` 时，必须先按上文第 1 节合并生成 `rwkv7-g1n-7.2b-searchreader-v3-merged.pth`，再调用 `rwkv_pth2st.py --context-length 65536` 转换为 Safetensors 目录后运行 `irwkv serve`（完整三步命令见 [SearchReader v3 权重部署说明](../adapters/dsh-searchreader-g1n-v3-r64/README.md)），并在环境配置中保持 `SEARCH_READER_RWKV_PROTOCOL=completions` 与 `SEARCH_READER_RWKV_ADAPTER_ID=` 为空。

## 配置文件与启动维护

生产环境变量保存在 `.env.server`（本地开发保存在 `.env.local`），权限必须设为 `0600`，严禁提交至 Git。模板参见 `deploy/env.server.example` 与 `.env.example`。

`deploy/supervise.py` 负责后台守护（若配置了 `SEARCH_READER_SSH_TARGET`，会自动一并拉起并监控 `deploy/forward_ssh.py`）：

```bash
cp -n deploy/env.server.example .env.server
chmod 600 .env.server
# 编辑 .env.server 填入 SEARCH_READER_API_KEYS、DEEPSEEK_API_KEY、模型端点与密钥
nohup .venv/bin/python deploy/supervise.py >>data/supervisor.log 2>&1 </dev/null &
```

仅在本机开发或评测时，可单独启动 SSH 转发守护：

```bash
nohup .venv/bin/python deploy/forward_ssh.py >>logs/ssh-forward.log 2>&1 </dev/null &
```

文件锁（`data/supervisor.lock` 与 `logs/ssh-forward.lock`）防止重复拉起。更新代码前应确认 `jobs.sqlite3` 无 `queued`/`active` 任务再重启 `supervise.py`。

## 公网转发与反向代理

- **Cloudflare 免费公网隧道（快速联调体验）**：安装 `cloudflared` 后直接转发本地 `8790` 端口即可获得免证书配置的公网 `https://*.trycloudflare.com` 地址（原生透传 SSE 事件流）：
  ```bash
  cloudflared tunnel --no-autoupdate --url http://127.0.0.1:8790
  ```
- **FRP / Nginx 固定域名部署**：若通过 FRP 暴露异步任务接口，配置映射公网端口至本机 `127.0.0.1:8791`；Nginx 反向代理示例见 `deploy/nginx.conf`。SSE 路径 `/v1/answer/stream`、`/v1/agents/stream` 与 `/v1/jobs/{id}/events` 必须关闭代理缓冲、缓存与压缩（`proxy_buffering off; proxy_cache off; gzip off;`）。生产公网环境应前置 HTTPS/TLS 终结，避免明文传输 Bearer API Key。

## 当前 v3 生产基线验收摘要（2026-12-26）

- **650 题严格留出评测（零数据泄露）**：DSH 路由全集 **88.89%**（单轮 **92.78%**，召回 **88.74%** / 免搜特异度 **89.04%**）；Pipeline `plan_research` **96.08%**（`0` 解析错误，免搜特异度 **237/237 = 100%**）；6 类政策边界拒搜 **DSH 20/20 · Plan 20/20（100%）**；间接提示词注入防御 **6/6**、过时年份拒采 **5/5**、流式端到端链路 **4/4（0 HTTP 400）**。详见 [真实问答质量状态](quality-status.md)。
