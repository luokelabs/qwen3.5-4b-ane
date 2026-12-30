# Qwen3.5-4B 跑在苹果神经网络引擎（ANE）上

把 **Qwen3.5-4B**（Gated DeltaNet + 门控注意力，关闭思考模式）通过 Core AI 跑在 Mac 和 iPhone 的 **ANE** 上，并用模型自带的
**MTP 头出一棵候选树**，主模型一次调用验证整棵树。权重是 4 位 GPTQ，前 16 层 INT8，聊天质量和 GPU 上的 MLX 4 位持平。开 MTP 草稿后，
**Mac（73 tok/s）和 iPhone 17 Pro Max（34 tok/s）解码都比不开快约 1.85 倍**，每 token 耗电少 40–50%。

> 洛壳实验室的研究发布，尚未用于产品，不承诺支持和更新。

[English](README.md) · 模型权重：[Hugging Face](https://huggingface.co/luokelabs/Qwen3.5-4B-CoreAI-ANE) ·
完整结果：[docs/results_zh.md](docs/results_zh.md) · 工程笔记：[docs/engineering_notes.md](docs/engineering_notes.md)

| Mac mini M6 32 GB，12 条聊天 × 128 token | ANE（本仓库）+ MTP | GPU MLX 4 位 + MTP（最好一档） | GPU MLX 4 位 |
|---|---|---|---|
| 聊天逐 token 一致率（对 bf16） | **90.7%** | 90.3% | 90.3% |
| 解码 | **73.4 tok/s** | 60.4 tok/s | 51.6 tok/s |
| 约 1700 token 长提示后解码 | **71.4 tok/s** | 57.7 tok/s | 50.2 tok/s |
| 每 token 耗电（扣空载） | **243 mJ** | 452 mJ | 395 mJ |
| 内存（整机增加） | 4.1 GB | – | 3.8 GB |
| 前缀缓存：1800 token 前缀后首个 token | **50 ms**（不缓存 1.46 s） | – | 48 ms |

| iPhone 17 Pro Max（A19 Pro），12 条聊天 | ANE + MTP 3-2-1 树形 | ANE 不开草稿 | GPU MLX Swift 4 位 |
|---|---|---|---|
| 解码 | **34.0 tok/s** | 18.2 tok/s | 13.9 tok/s |
| 约 1700 token 长提示后解码 | **35.1 tok/s** | 18.9 tok/s | – |
| 预填（1900 token 提示） | 691 tok/s | 691 tok/s | 266 tok/s |
| 每 token 净耗电（拔线） | **216 mJ** | 420 mJ | 583–614 mJ |
| App 内存峰值 | 3.1–3.4 GB | 3.3 GB | 4.8 GB |

都是贪心解码。开草稿后输出仍是主模型自己的贪心结果：12 条里 9–10 条逐字相同，其余在 fp16 下前两名候选打平处分叉。

## 快速开始

需要装 macOS 27 的 Apple 芯片 Mac（在 Mac mini M6 上测试；M3 Pro 跑不上 ANE）、Xcode 27 命令行工具、Python 3.13，以及 15 GB 以上的空闲磁盘。

```bash
git clone https://github.com/luokelabs/qwen3.5-4b-ane && cd qwen3.5-4b-ane
scripts/setup.sh                 # 虚拟环境、指定版本的 ANEMLL Forge（含我们的补丁）、Swift 桥
scripts/download.sh              # ANE 模型（约 4.3 GB）下到 ./models
.venv/bin/python chat.py "用三句话介绍一下苹果的神经网络引擎"
.venv/bin/python chat.py "用三句话介绍一下苹果的神经网络引擎" --draft none     # 不开草稿，对比速度
```

第一次加载要为 ANE 编译（几分钟，每个 macOS 版本一次），之后几秒。加载报 `nilError` 一般是磁盘空间不足、系统清了编译缓存：
清出空间后运行 `.venv/bin/python fix_cache.py models/Qwen3.5-4B-CoreAI-ANE/tree_i8x16`。

## 原理

- **树形入口：** ANE 每次调用有固定开销（M6 上 1 到 12 行都要 24–28 ms），所以一次调用放一棵最多 12 行的候选树。祖先矩阵代替
  delta rule 和注意力里的因果三角，每条分支得到的结果和单独按顺序算完全一样。
- **调用后再提交：** 调用不改状态，只返回每行对 DeltaNet 状态的增量；主机把猜对的那条路径加进状态。猜错不用回滚，猜对的也不用重算。
  GPU 上 DeltaNet 状态不能回退，验证草稿要恢复状态再算一遍，所以 MTP 对 GPU 帮助很小。
- **MTP 草稿放在 ANE 上：** MTP 层单独编成 INT8 程序，自带一个只算最常用 65536 个词的输出层（覆盖约 94% 的聊天 token），每层草稿只要一次
  ANE 调用（M6 上 5–10 ms）。放 CPU 上太慢（整体只有 43.5 tok/s）。
- **量化：** GPTQ，每个矩阵一张 16 项查找表加每行缩放；校准数据混入 bf16 自己的聊天回答（只用维基校准，聊天一致率低 9 个点）；前 16 层改
  INT8，一致率从 86% 提到 91%。更细的 4 位格式（分组缩放）在 ANE 上会掉到 CPU。
- **注意力头顺序：** 4B 的 q 头组大小正好等于 KV 头数（4），Forge 的导出把两根等长的轴交换了（KL 0.96）。补丁在
  `patches/anemll-forge/`，`setup.sh` 会自动打上。

## 限制

- 只在一台 Mac mini M6（macOS 27.0.1）和一台 iPhone 17 Pro Max（iOS 27.2）上测过。换芯片或系统先跑 `check.py`。
- KV 历史 2048 行（提示 + 回答）。只支持贪心解码。
- 草稿词表只有 65536 个词，罕见词不会出现在草稿里（主模型照样能生成）。
- `scripts/build.sh` 列出了发布权重的构建步骤，但没有从空文件夹完整跑过一遍。

## 许可

代码 Apache-2.0。模型权重派生自 [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B)（Apache-2.0，阿里云）。Core AI 构建器、GPTQ
和 Swift 桥来自 [ANEMLL Forge](https://github.com/Anemll/anemll-forge)（MIT），由 `scripts/setup.sh` 下载。见 [NOTICE](NOTICE)。
