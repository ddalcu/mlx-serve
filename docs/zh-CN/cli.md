[English](../cli.md) · [简体中文](cli.md)

# CLI 与服务器参数

## Ollama 风格的命令

```bash
mlx-serve run gemma4        # 下载 Gemma 4 E4B（4-bit）、对外提供服务，并直接在终端里聊天
mlx-serve pull qwen3.6:27b  # 只下载（断点续传，直接来自 Hugging Face）
mlx-serve list              # 磁盘上有什么
mlx-serve serve             # 对外提供所有已拉取模型的服务 —— 模型按名称按需加载
mlx-serve launch claude     # 配置并启动一个针对本地服务器的编码 Agent CLI
```

`launch` 支持 claude、pi、omp、opencode、codex、hermes 与 aider。它会读取运行中服务器的模型列表与真实上下文窗口，把 Agent 配置写进专用的 `~/.mlx-serve/<agent>/` 文件夹（绝不碰你真实的 Agent 配置），然后启动该 Agent。如果服务器没在运行，它会先启动 MLX-Serve 应用。`--model <id>` 选择模型，`--print` 只显示启动脚本而不真正运行，`--` 之后的任何内容都会传给 Agent（`mlx-serve launch codex -- resume`）。`launch opencode` 会检测已安装 OpenCode 的版本（即使 `--print` 也会运行 `opencode --version` 来路由）并自动选择 v1 或 v2 集成；`launch opencode2` 作为强制 v2 的后兼容别名保留。每种 Agent 的完整细节见 [integrations.md](integrations.md)。

短名称、`org/repo` 形式的 HuggingFace id 以及 `name:tag` 都可用。模型会落进一个共享的 `~/.mlx-serve/models` 存储目录，MLX-Serve 应用用的也是它。

## 直接驱动服务器

脚本、launchd 或无图形界面的 Mac 需要的方式：

```bash
# 单个模型，在进程的整个生命周期内固定
mlx-serve --model ~/.mlx-serve/models/mlx-community/gemma-4-e4b-it-4bit --serve --port 11234

# 整个文件夹，每个模型按名称按需加载
# （`mlx-serve serve` 和应用所做的正是这件事）
mlx-serve --serve --model-dir ~/.mlx-serve/models

# GGUF 使用完全相同的参数；服务器会识别它并路由到内置的 llama.cpp
mlx-serve --model ~/models/Qwen3.5-4B-Q4_K_M.gguf --serve
```

`mlx-serve --help` 列出全部参数。默认值是 `--host 127.0.0.1 --port 11234`：服务器只接受本机连接；要让其它设备和容器连接，请加 `--host 0.0.0.0`。

## 一次性运行，无需服务器

```bash
mlx-serve --model /path/to/model --prompt "What is 2+2?"
```

## CLI 选项

容量参数（`N{KB,MB,GB}`）按 1024 进制计：不带单位的 `N` 为 GB，`NB` 为字节。

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--model PATH` | 必填 | 模型目录或 `.gguf` 文件的路径 |
| `--serve` | 关闭 | 启动 HTTP 服务器 |
| `--host ADDR` | `127.0.0.1` | 绑定地址：IPv4 地址或 `localhost`。默认只接受本机连接；`0.0.0.0` 监听所有网络接口（在不受信任的网络上请同时设置 `--api-key`） |
| `--port N` | `11234` | HTTP 服务器端口 |
| `--prompt TEXT` | `"Hello"` | 交互模式的提示词 |
| `--max-tokens N` | `100` | 最多生成多少 Token |
| `--temp F` | `0.0` | 采样温度（0 = 贪心） |
| `--thinking-temp F` | 无 | 服务模式下思考块内的采样温度（`--temp` / `temperature` 应用于正式回答；`[0, 2]`） |
| `--ctx-size N` | 自动 | 上下文窗口大小（自动 = 依据 GPU 内存计算） |
| `--embedding-max-length N` | 自动 | `/v1/embeddings` 每个输入的 Token 上限（自动 = 模型声明的窗口；超限输入返回 400，绝不静默截断） |
| `--timeout N` | `300` | 停滞超时 —— *没有新 Token* 的秒数（持续有产出的请求永不超时） |
| `--reasoning-budget N` | `-1` | 思考 Token 预算（`-1` = 不限，`0` = 不思考） |
| `--no-vision` | 关闭 | 即使模型支持也禁用视觉编码器 |
| `--pld` / `--no-pld` | 开启 | Prompt Lookup Decoding（与模型无关的投机解码） |
| `--pld-draft-len N` | `5` | PLD 每一步的最大草稿 Token 数 |
| `--pld-key-len N` | `3` | PLD 的 N-gram 匹配键长度 |
| `--drafter DIR` | 无 | 投机解码的草稿模型检查点：Gemma 4 assistant 或 DFlash 配套草稿模型。自带 `drafter/` 子目录的模型（Muse-Glimmer 构建）会自动加载自己的 |
| `--no-drafter` | 关闭 | 永不加载草稿模型，包括检查点内自带的那个 |
| `--draft-block-size N` | 自动 | 草稿模型每轮的草稿数（自动取这台 Mac 的验证路径可用的值） |
| `--no-mtp` / `--mtp` | 加载了 MTP 头时开启 | 禁用原生 MTP 头；`--mtp` 为兼容旧命令保留，无作用（稠密与 MoE 均默认开启） |
| `--mtp-min-depth N` | `1` | 每轮 MTP 最少草拟的 Token 数（1..8） |
| `--mtp-max-depth N` | auto | 每轮 MTP 最多草拟的 Token 数（1..8）；上下限相同则固定深度；`--mtp-depth` 是旧写法。草拟头数量和剩余 Token 数仍可缩短一轮。 |
| `--mtp-history-window N` | 完整；QSA 模型（Qwen4）超过 128K 时为 `8192` | 超过 16K Token 的提示词只为最后 N 个 Token 构建 MTP 头历史；`0` 强制完整历史（开窗会在原版 Qwen 头上损失接受率） |
| `--dspark` | 关闭 | DeepSeek V4 自有的块并行草稿阶段（在模型之上额外约 11 GB） |
| `--prefill-chunk N` | `8192` | 每个预填充分块最多前向的 Token 数（还会按模型进一步自动设上限）；调低可削减预填充峰值内存 |
| `--no-decode-attn-quant` | 开启 | 禁用仅解码阶段对稠密 bf16 注意力权重的重新量化（即 “Fast decode for bf16-attention models” 开关） |
| `--kv-quant {off,4,8}` | 关闭 | KV cache 量化方案（MLX 路径） |
| `--kv-attn-mode {auto,dense,fused}` | 自动 | 量化 KV 的解码读取路径：`fused` 原地读取打包后的 cache，`auto` 从 8K 提示词 Token 起启用（仅在 `--kv-quant 4/8` 时有效；单请求的 `kv_attn_mode` 可覆盖） |
| `--llama-kv-quant {off,q8,q4}` | 关闭 | GGUF 的 KV cache 量化（llama.cpp 路径） |
| `--llama-cache-entries N` | `4` | llama.cpp 的多会话 LRU（预热多文档 Agent） |
| `--tokenize-cache-entries N` | `4` | chat template + 分词缓存大小 |
| `--max-concurrent N` | `1` | 连续批处理解码的并行度；在 Splash 上，显式指定时为同时运行的请求数（1 到 64），其余排队 |
| `--prefix-cache-entries N` | 自动 | 共享前缀 KV cache 的条目上限 |
| `--prefix-cache-mem N{KB,MB,GB}` | `2 GB` | 共享前缀 KV cache 的内存上限 |
| `--prefix-cache-disk N{MB,GB}` | 关闭 | SSD 层级：前缀能跨重启存活（11K Token 的重启 TTFT 从 5.9 s 降到 0.7 s） |
| `--no-splash` | Splash 开启 | 让 MLX 模型留在 MLX 上、GGUF 留在 llama.cpp 上。默认情况下，在 M3 及更新机型且 macOS 26.4+ 上，受支持且磁盘上有 DFlash2 草稿模型的模型运行在 [Splash](api.md#splash-与-mlx) 上 |
| `--metrics` | 关闭 | Prometheus `/metrics` + `/` 上的实时仪表盘面板 |
| `--api-key KEY` | 无 | 要求非 localhost 请求携带令牌（localhost 保持开放）；它不会开放端口，开放端口用 `--host` |
| `--api-key-file PATH` | 无 | 从文件读取密钥（适合 root/系统守护进程，密钥不出现在 argv 或环境变量中）：文件必须是服务器用户拥有的普通文件，权限 0600，去除首尾空白后非空且不超过 4095 字节；文件不合格则启动失败。`--api-key`、`--api-key-env`、`--api-key-file` 只能给一个 |
| `--allow-origins <origin,...\|*>` | 本机页面 | 除本机页面和服务器用 IP 地址或本地名称提供的页面外，还有哪些网页可以从浏览器调用服务器；`null` 允许 `file://` 页面 |
| `--lan-share <all\|id,...>` | 关闭 | 通过 Bonjour 把列出的模型（或全部）共享到局域网 —— 只暴露推理，模型管理仍留在主机本地。除非 `--host` 另有指定，会绑定 `0.0.0.0` |
| `--lan-discover` | 关闭 | 发现其它 Mac 共享的模型：它们在 `/v1/models` 中以 `model@peer` 出现，请求会代理到那台 Mac |
| `--lan-name NAME` | 主机名 | 其它 Mac 看到的 Bonjour 名称 |
| `--model-dir PATH` | 无 | 发现并对外提供某个文件夹里的所有模型（LRU 常驻集）。可重复使用 —— 多个文件夹合并，先出现者优先 |
| `--max-resident-mem N{MB,GB}` | 自动 | 已加载模型的内存总上限；它决定一个模型能否加载（auto = MLX wired limit 的 80%，`0` 表示禁用） |
| `--max-resident-models N` | `3` | 同时保持加载的模型数量（按 LRU 淘汰） |
| `--idle-evict-secs N` | 关闭 | 闲置超过这么多秒后卸载无人使用的模型 |
| `--no-warmup-eager` | 关闭 | 跳过启动时的立即预热，以及某个构建首次加载模型时的内核预热（之后的首批请求会编译 Metal 内核） |
| `--warmup-full` | 关闭 | 在模型就绪之前编译其 Metal 内核：某个构建首次加载模型时，先自行处理一组不同长度的提示（数秒到一分钟，仅该次加载）。**基准测试时强烈建议开启。** 不开启时模型立即就绪，服务器空闲时运行一次简短预热，首批长提示仍需编译 |
| `--skip-mem-preflight` | 关闭 | 加载时跳过空闲内存预检（上面的上限先检查，并且仍然适用） |
| `--no-tool-autocorrect` | 关闭 | 关闭对模型输出的工具参数所做的 schema 驱动修复 |
| `--log-level` | `info` | 日志级别（error、warn、info、debug） |
| `--log-file PATH` | `~/.mlx-serve/logs/` | 服务器日志的落盘位置 |
