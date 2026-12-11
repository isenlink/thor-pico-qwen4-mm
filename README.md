# thor-pico-qwen4-mm — pico-qwen4 生产部署线（NVIDIA DRIVE Thor, 纯 CUDA C++）

> ⚠️ **本仓已归档（2026-12-11），只读。** Qwen4-35B-A3B 生产部署线已完结——最终交付 =
> [Release `v0.6.0-cu135u1-thor`](https://github.com/isenlink/thor-pico-qwen4-mm/releases/tag/v0.6.0-cu135u1-thor)
> （预构建引擎二进制 + Web UI + 部署脚本，sha256 `10f638da…`，引擎件与生产现役逐字节一致）。
> 现役生产部署与后续演进见 **[isenlink/thor-edge-llm-cu13-trt](https://github.com/isenlink/thor-edge-llm-cu13-trt)**。
> 本仓内容（部署档案、历史线记录、License）保持原样可供查阅与下载。

---

> **一句话**：NVIDIA DRIVE Thor（sm_110a）上 **Qwen4-35B-A3B-NVFP4 + FP8 DFlash2 + 原生视觉**的**生产级部署仓**。
> 现役形态 = 上游 [`tu95/pico-thor-qwen4`](https://github.com/tu95/pico-thor-qwen4) **v0.6.0 单原生 C++20 二进制**
> （HTTP/SSE + 内置 Web UI，零 Python，引擎内置 27L BF16 ViT，**不依赖 TensorRT**）+ CU13.5U1 全栈底座，4×262K 上下文。
> 历史形态（v0.2.1 三进程 + 自研 TRT vision-worker 多模态扩展）保留在下方历史线一节。

---

## ★ 从这里开始

| 你想要 | 去哪 |
|---|---|
| **下载预构建引擎 + Web UI + 部署脚本** | **[Release `v0.6.0-cu135u1-thor`](https://github.com/isenlink/thor-pico-qwen4-mm/releases/tag/v0.6.0-cu135u1-thor)**（`pico-v060-cu135u1-engine-web-scripts.tar.gz`，43.5 MB，内含 `build/pico-qwen4` sha256 `fb412df9…` 与生产现役件逐字节一致 + 上游官方对照件） |
| 看现役部署怎么装的（组件/环境变量/踩坑） | [`DEPLOY-RECORD-PICO-V060-CU135U1-20261210.md`](DEPLOY-RECORD-PICO-V060-CU135U1-20261210.md)（含 `PICO_HC4_L2_PIN=0` 与 620.52 compat 的 L2 冲突根因） |
| 看现役实测速度 | [现役实测数据](#现役实测数据2026-12-10-上线验收) |
| 查哪些东西不随仓发布、去哪取 | [`NOT-REDISTRIBUTED.md`](NOT-REDISTRIBUTED.md) |
| 了解历史线（v0.2.1 三进程多模态扩展，自研 vision-worker） | [历史线](#历史线v021-三进程-2026-12-07) |
| 上游源码与渊源 | [致谢与上游](#致谢与上游) |

---

## 现役形态（v0.6.0 + CU13.5U1，2026-12-10 上线验收）

| 维度 | 现役配置 |
|---|---|
| 引擎 | `pico-qwen4 v0.6.0` 单原生 C++20 二进制（HTTP/SSE + 内置 Web 测速/基准 UI，零 Python；sha256 `fb412df9…`） |
| 视觉 | 引擎内置 27L BF16 ViT（`ldd` 零 nvinfer / TensorRT） |
| 投机 | FP8 DFlash2 |
| CUDA 底座 | CU13.5U1 自包含 bundle：cudart 13.5.76 / cuBLAS(Lt) 13.11.0.59 / compat 620.52 |
| 并发 | 4 slots × 262,144 ctx，`:8080` |
| 必设参数 | **`PICO_HC4_L2_PIN=0`**（默认 `5` 的 18 MiB Persisting L2 Cache 与 620.52 compat 冲突，会把 Prefill 腰斩至 ~3,450–3,840 tok/s） |

### 现役实测数据（2026-12-10 上线验收，Thor · sm_110a · 50 GiB 大页 · GPU 锁频 1.53 GHz）

**升级对照（v0.5.0 基线 → v0.6.0 + CU13.5U1 + `PICO_HC4_L2_PIN=0`）**：

| 档位 | v0.5.0 基线 | **v0.6.0 + CU13.5U1（现役）** | 变化 |
|---|---|---|---|
| 纯引擎 Decode 单路 | 87.1 tok/s | **87.2 tok/s** | 持平 |
| 4 并发聚合 Decode | 230.9 agg tok/s | **230.9 agg tok/s** | 持平 |
| 20K Prefill（T=20480） | — | **9,307 tok/s** | — |
| HTTP `code_1x`（no-thinking） | 158.2 tok/s | **161.9 tok/s** | +2.3% |
| HTTP `struct_1x` | 208.8 tok/s | **215.9 tok/s** | +3.4% |
| HTTP `code_4x` 4 并发聚合 | 217.4 tok/s | **245.2 tok/s** | +12.8% |
| HTTP `prefill_24k`（23,584 tok） | 7,563 tok/s | **8,693.9 tok/s**（捞针中） | **+15.0%** |
| HTTP `prefill_96k`（94,148 tok） | 7,193 tok/s | **8,664.3 tok/s**（捞针中） | **+20.5%** |
| 纯引擎长文 Prefill 24K / 128K / 256K | 8,218 / 7,969 / 7,685 tok/s | **9,307 / 8,935 / 8,521 tok/s** | +13.3% / +12.1% / +10.9% |

**离线正确性自检**（`env -i` 零环境变量）：`--test-kernels` **63/63 PASS**、`--test-prefix-cache` **7/7 PASS**（bit-exact）、`--test-parity` **11/11 PASS**（100% bit-exact）、`--test-batch4` **4/4 PASS**。

> 口径说明：对照基线为 v0.5.0（12-09 GA 栈）；误用默认参数（`PICO_HC4_L2_PIN=5`）Prefill 会腰斩——生产必设 `0`。
> 完整算子级 profile 分解（embed/PLE/HC4/GDN30/QSA10/MoE40 逐算子耗时）见部署档案第五节。

### 快速开始（现役线）

```bash
# 1) 下载 Release 资产并解压
curl -L -o pico-v060.tar.gz \
  https://github.com/isenlink/thor-pico-qwen4-mm/releases/download/v0.6.0-cu135u1-thor/pico-v060-cu135u1-engine-web-scripts.tar.gz
sha256sum pico-v060.tar.gz   # 应为 10f638dac2b332935f72525e1cff52bcd4addc04fa3a271d6c029c6d098c2bfd
tar xzf pico-v060.tar.gz -C /path/to/deploy && cd /path/to/deploy/pico-v060-cu135u1
sha256sum -c RELEASE-SHA256SUMS.txt

# 2) CUDA 13 运行库（自包含；或走上游 setup 脚本按 sha256 自取）
bash scripts/setup_cuda13_thor.sh        # 支持 --offline-dir 离线安装

# 3) 权重就位（HF 开源，Apache-2.0）：
#    主模型  https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4
#    草稿器  https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2
#    在 .service / serve 脚本里设 PICO_MODEL_DIR / PICO_DFLASH2_DIR

# 4) 启动（务必带 PICO_HC4_L2_PIN=0）并验收
PICO_HC4_L2_PIN=0 ./serve-qwen4.sh
curl -s localhost:8080/health   # {"status":"ok","model":"qwen4-35b"}
```

---

## 历史线（v0.2.1 三进程，2026-12-07）

> 以下为 v0.2.1 + 自研多模态扩展形态的原始记录，保留作历史对照；现役形态以上节为准。

基于开源上游 [`tu95/pico-thor-qwen4`](https://github.com/tu95/pico-thor-qwen4)（v0.2.1, commit `d652f99`, MIT License）的**多模态扩展版本**：在上游纯 CUDA C++/PTX 文本引擎之上，合入 M-RoPE 三维位置编码、图像嵌入注入与多模态二进制 IPC 协议，并搭配**自研独立视觉编码守护进程 `qwen4-vision-worker`**（封装 TensorRT `Qwen3VLViTRunner`，非上游组件），实现 Thor（`sm_110a`）上的 **Qwen4-35B-A3B-NVFP4 + FP8 DFlash2 + 视觉理解 + 4×262K 上下文**完整能力。部署与验收档案：[`DEPLOY-RECORD-PICO-MM-V021-20261207.md`](DEPLOY-RECORD-PICO-MM-V021-20261207.md)。

### 历史线实测速度（Thor · 4 slots × 262,144 ctx · FP8 DFlash2）

| 测试场景 | 输出长度 | 实测解码速度 | 备注 |
| --- | ---: | ---: | --- |
| 中文散文（`zh_prose`） | 512 tok | **82.1 tok/s** | TTFT 0.174 s |
| 代码生成（`think=True`） | 320 tok | **120.0 tok/s** | TTFT 0.103 s |
| 代码生成（`think=False`） | 320 tok | **168.6 tok/s** | TTFT 0.072 s |
| 结构化 JSON（`think=False`） | 320 tok | **193.8 tok/s** | TTFT 0.097 s |
| 4 路并发代码（`4×256 tok`） | 1024 tok | **228.9 tok/s 聚合**（单路 60.9–64.0） | wall 4.47 s |
| 长输入预填充（`prompt=3930`） | — | **4,834 tok/s** | >2048 chunked prefill 稳定 |
| 权重冷加载（20.5 GiB safetensors） | — | **16.66 s** | 零转换直读 |

### 历史线多模态实测（8 项全过，`dmesg` 无 Xid）

覆盖：合成几何图、真实高密度图表（2560×1480 缩放）、真实多面板场景图、非正方形横图 OCR + SSE 流式、单轮多图混输（竖图+方图，M-RoPE `grid_thw` H≠W）、Anthropic 流式识图、2 路并发多模态。最快单项 wall 0.24 s（13 token OCR），并发双路无死锁。全表见部署档案第五节。

### 历史线架构（三进程协作）

```
                 ┌──────────────────────┐
   HTTP :8080 ──►│ server.py (asyncio)  │ OpenAI /v1/chat/completions · /v1/responses
                 │  VisionWorkerClient  │ Anthropic /v1/messages · /v1/models · /health
                 └───┬──────────────┬───┘
        Unix Socket  │              │  Unix Socket
      /tmp/qwen4-vision.sock    /tmp/pico-qwen4.sock
                 │              │
     ┌───────────▼───┐   ┌──────▼───────────┐
     │ qwen4-vision- │   │ pico-qwen4       │
     │ worker (自研) │   │ v0.2.1+MM 补丁   │
     │ TRT Qwen3VL   │   │ 40层 NVFP4 直读  │
     │ ViTRunner     │   │ DFlash2 FP8 投机 │
     │ 72 MiB 显存   │   │ 4×262K KV 12.5G  │
     └───────────────┘   └──────────────────┘
```

- **`qwen4-vision-worker`**（自研）：图像解码/预处理/ViT 推理，FP16→BF16 特征 + `grid_thw` 经 Unix Socket 返回；仅占 72 MiB GPU 显存，与文本引擎解耦。
- **`pico-qwen4`**：上游 v0.2.1 + 多模态补丁（`patches/pico-v021-mm-source.patch`，11 个文件全量 diff）：`inject_image_embeds_bf16` kernel、M-RoPE `t/h/w` 3D 位置编码贯通 dense/qsa/dflash2/moe 核、`MMREQ` 二进制协议、prefill 首块 2048→512（规避 `M=2048` 处 cuBLASLt heuristic `code=15`）、CUDA 13.5 链接修复。
- **`server.py`**：多模态扩展 HTTP 门面（视觉特殊 token 映射、`expand_mm_tokens_and_mrope`、OpenAI `image_url` 与 Anthropic `image` 双格式、SSE 流式）。

---

## 目录结构

```
├── bin/                      # 预编译 AArch64 二进制（pico-qwen4 + qwen4-vision-worker，历史线 v0.2.1）
├── src/                      # 完整源码：上游 pico-src/ + 自研 vision worker + server.py
├── patches/                  # patch_v021.py（引擎）+ patch_v021_srv.py（服务端）+ 完整 git diff
├── scripts/                  # start-pico.sh 启动 + accept_v021.py 验收 + 测试/压测脚本
├── thor-pico-v021-mm-release-20261207.tar.gz   # 完整归档（release-archive/ + SHA256SUMS）
├── DEPLOY-RECORD-PICO-V060-CU135U1-20261210.md # ★ 当前最新部署线（v0.6.0 单二进制 + CU13.5U1，含 Release 指引）
├── DEPLOY-RECORD-PICO-MM-V021-20261207.md      # 历史线部署与验收档案（v0.2.1 三进程）
├── PICO-MULTIMODAL-COMPARISON-20261208.md      # 上游渊源链与社区 PR 逐项对比
├── NOT-REDISTRIBUTED.md      # 外部自备件清单 + 溯源链
└── SHA256SUMS.txt            # 全件校验
```

权重/引擎/运行库的获取渠道与就位路径：见 [`NOT-REDISTRIBUTED.md`](NOT-REDISTRIBUTED.md) 与部署档案第四节。

---

## License

- 上游 `pico-thor-qwen4`：MIT License（`src/LICENSE` 保留副本）。
- 本仓二次开发部分（多模态扩展、`qwen4-vision-worker`、`server.py` 扩展）：同以 MIT 向下游授权；版权归属行沿用上游 MIT 文本，二次开发作者署名见 git 提交历史。

## 致谢与上游

- [`tu95/pico-thor-qwen4`](https://github.com/tu95/pico-thor-qwen4) — Thor 上的纯 CUDA C++/PTX 推理引擎（本仓基线，现役 v0.6.0）。其上游渊源：[`blaesus/dsgx10`](https://github.com/blaesus/dsgx10) → [`Picom-code/pico-dgx-ds4`](https://github.com/Picom-code/pico-dgx-ds4)（纯 CUDA 零框架范式源头）→ `tu95/pico-thor-qwen4`（Thor `sm_110a` 定制）；与社区原生 ViT 方案 PR [`tu95/pico-thor-qwen4#2`](https://github.com/tu95/pico-thor-qwen4/pull/2) 的逐项对比见 [`PICO-MULTIMODAL-COMPARISON-20261208.md`](PICO-MULTIMODAL-COMPARISON-20261208.md)。
- [`NVIDIA TensorRT-Edge-LLM`](https://github.com/NVIDIA/TensorRT-Edge-LLM) — 历史线 `qwen4-vision-worker` 所封装的 `Qwen3VLViTRunner` 视觉运行时。
- 模型：`Qwen4-35B-A3B-NVFP4` + `FP8 DFlash2` 草稿器（RadixArk 发布，Apache-2.0）。
- 预构建引擎与 Web UI 发布：本仓 [Release `v0.6.0-cu135u1-thor`](https://github.com/isenlink/thor-pico-qwen4-mm/releases/tag/v0.6.0-cu135u1-thor)。
