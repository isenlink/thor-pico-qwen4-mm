# thor-pico-qwen4-mm — Qwen4-35B-A3B 多模态推理引擎（NVIDIA DRIVE Thor, 纯 CUDA C++）

> **上游项目**：本仓基于开源上游 [**tu95/pico-thor-qwen4**](https://github.com/tu95/pico-thor-qwen4)（v0.2.1, commit `d652f99`, MIT）——纯 CUDA C++/PTX 推理引擎原作请移步上游；本仓在其之上做**多模态扩展**并搭配自研视觉守护进程。

基于开源上游 [`tu95/pico-thor-qwen4`](https://github.com/tu95/pico-thor-qwen4)（v0.2.1, commit `d652f99`, MIT License）的**多模态扩展版本**：在上游纯 CUDA C++/PTX 文本引擎之上，合入 M-RoPE 三维位置编码、图像嵌入注入与多模态二进制 IPC 协议，并搭配**自研独立视觉编码守护进程 `qwen4-vision-worker`**（封装 TensorRT `Qwen3VLViTRunner`，非上游组件），实现 Thor（`sm_110a`）上的 **Qwen4-35B-A3B-NVFP4 + FP8 DFlash2 + 视觉理解 + 4×262K 上下文**完整能力。

> ⚠️ **边界声明**：`pico-qwen4` 引擎的多模态/M-RoPE/MMREQ 扩展、`qwen4-vision-worker`、`server.py` 多模态服务端扩展均为本项目二次开发，与上游 `tu95/pico-thor-qwen4` 原生功能（纯文本）的边界见 [`NOT-REDISTRIBUTED.md`](NOT-REDISTRIBUTED.md) 溯源链一节。

**测试机：Thor（sm_110a）——2026-12-07 测试完成**（部署档案：[`DEPLOY-RECORD-PICO-MM-V021-20261207.md`](DEPLOY-RECORD-PICO-MM-V021-20261207.md)）。

> **★ 当前最新部署线（2026-12-10）：`pico-qwen4 v0.6.0` + CU13.5U1 全栈** ——
> 单原生 C++20 二进制（HTTP/SSE + 内置 Web UI，零 Python）+ 引擎内置 27L BF16 ViT
> （**不再依赖 TensorRT**）+ FP8 DFlash2 + 4×262K，生产验收全绿。
> 组件/加载方式/踩坑（含 `PICO_HC4_L2_PIN=0` 与 620.52 compat 的 L2 冲突根因）见
> [`DEPLOY-RECORD-PICO-V060-CU135U1-20261210.md`](DEPLOY-RECORD-PICO-V060-CU135U1-20261210.md)。
> 下文 v0.2.1 三进程（TRT vision-worker）形态保留为历史线。

## 实测速度（Thor · 4 slots × 262,144 ctx · FP8 DFlash2）

| 测试场景 | 输出长度 | 实测解码速度 | 备注 |
| --- | ---: | ---: | --- |
| 中文散文（`zh_prose`） | 512 tok | **82.1 tok/s** | TTFT 0.174 s |
| 代码生成（`think=True`） | 320 tok | **120.0 tok/s** | TTFT 0.103 s |
| 代码生成（`think=False`） | 320 tok | **168.6 tok/s** | TTFT 0.072 s |
| 结构化 JSON（`think=False`） | 320 tok | **193.8 tok/s** | TTFT 0.097 s |
| 4 路并发代码（`4×256 tok`） | 1024 tok | **228.9 tok/s 聚合**（单路 60.9–64.0） | wall 4.47 s |
| 长输入预填充（`prompt=3930`） | — | **4,834 tok/s** | >2048 chunked prefill 稳定 |
| 权重冷加载（20.5 GiB safetensors） | — | **16.66 s** | 零转换直读 |

## 多模态实测（8 项全过，`dmesg` 无 Xid）

覆盖：合成几何图、真实高密度图表（2560×1480 缩放）、真实多面板场景图、非正方形横图 OCR + SSE 流式、单轮多图混输（竖图+方图，M-RoPE `grid_thw` H≠W）、Anthropic 流式识图、2 路并发多模态。最快单项 wall 0.24 s（13 token OCR），并发双路无死锁。全表见部署档案第五节。

## 架构（三进程协作）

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

## 目录结构

```
├── bin/                      # 预编译 AArch64 二进制（pico-qwen4 + qwen4-vision-worker）
├── src/                      # 完整源码：上游 pico-src/ + 自研 vision worker + server.py
│   ├── pico-src/             #   上游引擎源码（已含多模态补丁后的形态，基线 d652f99）
│   ├── qwen4_vision_worker.cpp  #   自研视觉守护进程
│   ├── server.py             #   多模态 HTTP 服务端
│   ├── Makefile / Makefile.cross / build_vision.sh
│   ├── README.md / README.en.md / DEPLOY_AGENT.md / LICENSE(MIT)
│   └── requirements.txt
├── patches/                  # patch_v021.py（引擎）+ patch_v021_srv.py（服务端）+ 完整 git diff
├── scripts/                  # start-pico.sh 启动 + accept_v021.py 验收 + 测试/压测脚本
├── thor-pico-v021-mm-release-20261207.tar.gz   # 完整归档（release-archive/ + SHA256SUMS）
├── DEPLOY-RECORD-PICO-MM-V021-20261207.md      # 部署与验收档案（v0.2.1 三进程历史线）
├── DEPLOY-RECORD-PICO-V060-CU135U1-20261210.md # ★ 当前最新部署线（v0.6.0 单二进制 + CU13.5U1）
├── NOT-REDISTRIBUTED.md      # 外部自备件清单 + 溯源链
└── SHA256SUMS.txt            # 全件校验
```

## 快速开始

```bash
# 1) 取权重与草稿器（HF 开源，Apache-2.0）：
#    主模型  https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4
#    草稿器  https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2
#    就位后：
tar xzf thor-pico-v021-mm-release-20261207.tar.gz
cd release-archive && sha256sum -c SHA256SUMS.txt

# 2) 大页准备（52 GiB 池）与三进程启动
sudo sysctl -w vm.nr_hugepages=26624
bash scripts/start-pico.sh        # vision-worker → pico-qwen4 → server.py

# 3) 验收
curl -s localhost:8080/health | python3 -m json.tool
python3 scripts/accept_v021.py    # 纯文本 + 多模态全量验收
```

权重/引擎/运行库的获取渠道与就位路径：见 [`NOT-REDISTRIBUTED.md`](NOT-REDISTRIBUTED.md) 与部署档案第四节。

## License

- 上游 `pico-thor-qwen4`：MIT License（`src/LICENSE` 保留副本）。
- 本仓二次开发部分（多模态扩展、`qwen4-vision-worker`、`server.py` 扩展）：同以 MIT 向下游授权；版权归属行沿用上游 MIT 文本，二次开发作者署名见 git 提交历史。

## 致谢与上游

- [`tu95/pico-thor-qwen4`](https://github.com/tu95/pico-thor-qwen4) — Thor 上的纯 CUDA C++/PTX 推理引擎（本仓基线）。其上游渊源：[`blaesus/dsgx10`](https://github.com/blaesus/dsgx10) → [`Picom-code/pico-dgx-ds4`](https://github.com/Picom-code/pico-dgx-ds4)（纯 CUDA 零框架范式源头）→ `tu95/pico-thor-qwen4`（Thor `sm_110a` 定制）；与社区原生 ViT 方案 PR [`tu95/pico-thor-qwen4#2`](https://github.com/tu95/pico-thor-qwen4/pull/2) 的逐项对比见 [`PICO-MULTIMODAL-COMPARISON-20261208.md`](PICO-MULTIMODAL-COMPARISON-20261208.md)。
- [`NVIDIA TensorRT-Edge-LLM`](https://github.com/NVIDIA/TensorRT-Edge-LLM) — `qwen4-vision-worker` 所封装的 `Qwen3VLViTRunner` 视觉运行时。
- 模型：`Qwen4-35B-A3B-NVFP4` + `FP8 DFlash2` 草稿器（RadixArk 发布）。
