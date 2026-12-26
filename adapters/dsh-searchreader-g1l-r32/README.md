# DSH-Native NoRA Adapter (`dsh-searchreader-g1l-r32`) [已归档 / Archived]

> [!WARNING]
> **已归档（Legacy G1L 权重）**：本目录对应的 RWKV-7 G1L `r32` 适配器已被 **RWKV-7 G1N 7.2B (`ctx65536`) SearchReader v3 Ortho-LoRA (`r=64`)** 全面替代。
> 仓库默认的 `scripts/setup.sh`、`scripts/merge_dsh_nora.py` 和 `deploy/launch_answer.sh` 现已默认面向 **G1N v3**。
> 新部署请直接使用 **[`adapters/dsh-searchreader-g1n-v3-r64/README.md`](../dsh-searchreader-g1n-v3-r64/README.md)**（HF：[`RWKV-Agent-Lab/RWKV7-G1n-7.2B-SearchReader-NoRA`](https://huggingface.co/RWKV-Agent-Lab/RWKV7-G1n-7.2B-SearchReader-NoRA)）。

本目录保留早期针对 **RWKV-7 G1L 7.2B (`ctx34304`)** 微调的 NoRA 适配器历史元数据与手工合模参考。

## 历史托管地址

- **NoRA 适配器模型库**：[`chase-jay/rwkv7-g1l-dsh-searchreader-nora`](https://huggingface.co/chase-jay/rwkv7-g1l-dsh-searchreader-nora)
- **直链下载**：`https://huggingface.co/chase-jay/rwkv7-g1l-dsh-searchreader-nora/resolve/main/dsh-searchreader-g1l-r32-adapter.pth`
- **备用 GitHub Releases**：`https://github.com/w1c2j3/RWKV-SearchReader/releases/download/v0.2.0-dsh-nora/dsh-searchreader-g1l-r32-adapter.pth`
- **适配器大小 / SHA256**：`151,126,688` 字节（`144.12 MiB`） / `212e08c4abd2ddea24f6281b2e1ad9af3e4dc04cdfd5045e285e8be943312934`
- **对应基座模型**：[`BlinkDL/rwkv7-g1`](https://huggingface.co/BlinkDL/rwkv7-g1) 中的 `rwkv7-g1l-7.2b-20261031-ctx34304.pth`（SHA256：`ce81c2d568bc9fc8c9f7b8ddb47da070d88bf179827b311f221e1e6c5148af91`）

## 手工复现 G1L 历史权重合并

如需专门合并旧版 G1L `r32` 权重，请显式指定基座、适配器与输出路径（不要使用默认参数）：

```bash
rwkv_peft_weight_merge --method nora \
  --model models/rwkv7-g1l-7.2b-20261031-ctx34304.pth \
  --adapter adapters/dsh-searchreader-g1l-r32/dsh-searchreader-g1l-r32-adapter.pth \
  --output models/rwkv7-g1l-7.2b-dsh-r32-merged.pth \
  --threads 16

RWKV_MODEL_PATH=models/rwkv7-g1l-7.2b-dsh-r32-merged.pth bash deploy/launch_answer.sh
```
