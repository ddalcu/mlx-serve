[English](../integrations.md) · [简体中文](integrations.md)

# 集成

mlx-serve 支持这些标准 API（OpenAI、Anthropic、Ollama、OpenAI Responses），所以大多数编码 Agent 和编辑器只要一个 base URL 加一个模型 id 就能接上。本页先讲零配置的启动器，再按工具逐个讲手动配置。

## 连接信息

| 项目 | 值 |
|---|---|
| OpenAI 兼容 | `http://127.0.0.1:11234/v1`（chat/completions、embeddings、images、audio） |
| OpenAI Responses | `http://127.0.0.1:11234/v1/responses`（Codex 用的就是这个） |
| Anthropic 兼容 | `http://127.0.0.1:11234`（设置 `ANTHROPIC_BASE_URL`；对外提供 `/v1/messages`） |
| Ollama 兼容 | `http://127.0.0.1:11234/api/*` |
| API key | 任意占位值（例如 `mlx-serve`）。回环连接即使设置了 `--api-key` 也豁免；非本机客户端需要真实 key |
| 模型 id | `GET /v1/models`。每一行都会在 `meta.context_length` 里公布自己的上下文窗口，并作为顶层 `context_length` / `max_model_len` 公布，供基于发现的客户端使用 |

如果你改过主机或端口，请相应替换（默认端口是 11234）。

任何手动配置里都有一件事要做对：上下文窗口。服务器在加载模型时确定真实的窗口大小（受内存约束，通常远低于模型上限），并在 `/v1/models` 里公布。在 Agent 配置里硬编码一个更大的数字会导致溢出；硬编码一个更小的数字则浪费窗口。下面的启动器会从服务器读取该值，所以你永远不用手填。

## 零配置：启动器

有两种方式可以跳过下面所有内容：

- **MLX-Serve 应用**：菜单栏面板里的 **Code** 按钮会检测你 Mac 上安装的 CLI，并以对接运行中服务器的预设配置启动它们（App Store 版本改为显示可复制的命令，因为它不允许启动其它应用）。“工具”菜单始终显示 Claude Code 和 Codex。未安装的工具名称后会显示“安装…”，点击即可查看安装步骤。
- **`mlx-serve launch <agent>`**：在终端里做同一件事，Ollama 风格：

```bash
mlx-serve launch claude              # 可选：claude、pi、omp、opencode、codex、hermes、aider、fx、grok
mlx-serve launch codex --model Qwen3.5-27B-MLX-4bit
mlx-serve launch codex -- resume     # -- 之后的参数全部传给 agent
```

如果没有服务器在运行，`launch` 会启动 MLX-Serve 应用并等待；没装该应用时它会提示你先运行 `mlx-serve serve`。可用参数：`--model`、`--url`、`--port`、`--print`（只写出配置并打印启动脚本，而不真正运行）、`--no-start`。

两个启动器都会把配置写进专用的 `~/.mlx-serve/<agent>/` 目录，绝不碰你真正的 Agent 配置（`~/.claude`、`~/.pi`、`~/.omp`、`~/.codex`、`~/.hermes` 还是你的）。Codex 例外：它直接使用你真正的 Codex home，让 MCP 服务器、插件和登录照常工作；启动器为它只写一个文件 `~/.mlx-serve/codex/model-instructions.md`，绝不写进你的 Codex home —— 见 [Codex](#codex)。

## 编码 Agent（手动配置）

把 `MODEL_ID` 换成 `GET /v1/models` 里的某个 id，把 `CTX` 换成该行的 `meta.context_length`。

### Claude Code

只用环境变量，不需要配置文件。mlx-serve 原生提供 Anthropic Messages API。

```bash
export ANTHROPIC_BASE_URL='http://127.0.0.1:11234'
export ANTHROPIC_API_KEY=
export ANTHROPIC_AUTH_TOKEN=mlx-serve
export ANTHROPIC_DEFAULT_OPUS_MODEL=MODEL_ID
export ANTHROPIC_DEFAULT_SONNET_MODEL=MODEL_ID
export ANTHROPIC_DEFAULT_HAIKU_MODEL=MODEL_ID
claude --model MODEL_ID
```

### pi

pi 需要一个 `models.json` 来指定提供商；`PI_CODING_AGENT_DIR` 可以改变配置目录的位置，这样你真正的 `~/.pi/agent` 就不会被动到。

```bash
mkdir -p ~/.mlx-serve/pi
cat > ~/.mlx-serve/pi/models.json <<'EOF'
{
  "providers": {
    "mlx": {
      "baseUrl": "http://127.0.0.1:11234/v1",
      "api": "openai-completions",
      "apiKey": "mlx-serve",
      "compat": {
        "supportsDeveloperRole": false,
        "supportsReasoningEffort": true,
        "maxTokensField": "max_tokens"
      },
      "models": [
        {"id": "MODEL_ID", "name": "MODEL_ID (mlx-serve)", "input": ["text"],
         "contextWindow": CTX, "maxTokens": 8192, "reasoning": true,
         "thinkingLevelMap": {"off": "none", "xhigh": "xhigh", "max": "max"}}
      ]
    }
  }
}
EOF
export PI_CODING_AGENT_DIR="$HOME/.mlx-serve/pi"
pi --provider mlx --model MODEL_ID
```

### oh-my-pi（omp）

思路与 pi 相同，只是文件换成 `models.yml`（YAML）。注意：omp 读取配置目录时用的仍然是 `PI_CODING_AGENT_DIR` 这个拼写。

```bash
mkdir -p ~/.mlx-serve/omp
cat > ~/.mlx-serve/omp/models.yml <<'EOF'
providers:
  mlx:
    baseUrl: http://127.0.0.1:11234/v1
    api: openai-completions
    apiKey: mlx-serve
    compat:
      supportsDeveloperRole: false
      supportsReasoningEffort: true
      maxTokensField: max_tokens
      thinkingFormat: openai
      reasoningDisableMode: none-effort
    models:
      - id: "MODEL_ID"
        contextWindow: CTX
        maxTokens: 8192
        reasoning: true
        thinking:
          mode: effort
          efforts: [minimal, low, medium, high, xhigh]
        input: [text]
EOF
export PI_CODING_AGENT_DIR="$HOME/.mlx-serve/omp"
omp --model mlx/MODEL_ID
```

omp 也支持实时发现，而不必用静态列表：把 `models:` 块换成 `discovery: { type: openai-models-list }`，它就会在启动时读取 `/v1/models`，并从每一行取该模型的真实上下文（mlx-serve 正是为此才在顶层公布它）。静态列表能把媒体模型挡在选择器之外，启动器因此采用它。

### OpenCode

`mlx-serve launch opencode` 会替你配置好（OpenCode 2 或更新版本）。不需要文件：`OPENCODE_CONFIG_CONTENT` 会合并到你自己的配置之上，所以插件和设置照样生效；模型也在其中 pin，因为 OpenCode 没有根级 `--model` 参数。

```bash
export OPENCODE_CONFIG_CONTENT='{"$schema": "https://opencode.ai/config.json", "model": "mlx/MODEL_ID", "provider": {"mlx": {"npm": "@ai-sdk/openai-compatible", "name": "MLX Serve (local)", "options": {"baseURL": "http://127.0.0.1:11234/v1"}, "models": {"MODEL_ID": {"name": "MODEL_ID (mlx-serve)", "limit": {"context": CTX, "output": 8192}}}}}}'
opencode --standalone
```

### Codex

当前的 Codex 只支持 OpenAI Responses 协议，mlx-serve 在 `/v1/responses` 提供它。mlx-serve 不往你的 Codex home（`${CODEX_HOME:-$HOME/.codex}`）写任何东西：它的设置以 `-c key=value` 覆盖参数传入，由 codex 合并到你自己的 `config.toml` 之上，所以你的 MCP 服务器、插件、登录和项目信任照常工作。无需配置 key：没有设置 `env_key` 时，codex 会跳过登录界面。codex 启动不携带 mlx-serve skill，因为 codex 没有额外 skill 目录的设置项。启动器还会写入 `~/.mlx-serve/codex/model-instructions.md` —— 本仓库自撰的简短 base instructions，向本地模型教授当前 codex 的工具契约（codex 内置的回退提示词提到当前二进制已不再声明的工具，并且模型只叙述下一步时回合就会结束）—— 并以 `-c model_instructions_file=…` 传入；`MLX_SERVE_CODEX_MODEL_INSTRUCTIONS=off`（或 `0`）、或该文件不存在时，codex 保持自己的回退提示词。

当 Codex 将 `apply_patch` 声明为自定义工具时，Responses API 会把补丁原文返回给 Codex 执行。如果只有 `exec_command`，启动器会提示模型通过标准输入把补丁传给命令行工具。

PATH 里没有 `codex`，但你有 ChatGPT 桌面应用？它把 CLI 打包在 `/Applications/ChatGPT.app/Contents/Resources/codex-cli/bin/codex`（旧版在 `Contents/Resources/codex`；启动器会自动找到它们，`mlx-serve launch chatgpt` 与 `mlx-serve launch codex-cli` 同样可用）。

Codex 每一轮都会打印 `Model metadata for <id> not found. Defaulting to fallback metadata`。那是它内部维护的 OpenAI 模型 id 目录，任何自定义提供商的模型都会触发；这只是表面现象。真正要紧的部分 —— 上下文窗口 —— 来自下面那条 `-c model_context_window=…` 覆盖参数，它会覆盖那个回退值。

```bash
codex \
  -c 'model="MODEL_ID"' \
  -c 'model_provider="mlx"' \
  -c model_context_window=CTX \
  -c 'model_providers.mlx.name="MLX Serve (local)"' \
  -c 'model_providers.mlx.base_url="http://127.0.0.1:11234/v1"' \
  -c 'model_providers.mlx.wire_api="responses"'
```

除以上各行之外，`mlx-serve launch codex` 还会传入 `-c model_instructions_file="$HOME/.mlx-serve/codex/model-instructions.md"`，指向它写下的文件；该路径不存在时 codex 会拒绝启动，所以手动运行 codex 而没有这个文件时请省略这一行。

### Hermes

Hermes 从 `HERMES_HOME` 读取整棵配置树。`.env` 很关键：设置 `OPENAI_BASE_URL` 才是告诉 hermes 它已经配置好的信号，否则每个会话都会打开设置向导。

```bash
mkdir -p ~/.mlx-serve/hermes
cat > ~/.mlx-serve/hermes/config.yaml <<'EOF'
model:
  default: "MODEL_ID"
  provider: custom
  base_url: "http://127.0.0.1:11234/v1"
  api_key: "mlx-serve"
  api_mode: chat_completions
custom_providers:
  - name: mlx-serve
    base_url: "http://127.0.0.1:11234/v1"
    api_key: "mlx-serve"
    model: "MODEL_ID"
    api_mode: chat_completions
    models:
      "MODEL_ID":
        context_length: CTX
EOF
cat > ~/.mlx-serve/hermes/.env <<'EOF'
OPENAI_BASE_URL=http://127.0.0.1:11234/v1
OPENAI_API_KEY=mlx-serve
EOF
export HERMES_HOME="$HOME/.mlx-serve/hermes"
hermes
```

### Aider

环境变量加一个 litellm 元数据文件，好让 aider 知道真实的上下文窗口（没有它，未知的 `openai/` 模型只能拿到 litellm 的默认值）。

```bash
mkdir -p ~/.mlx-serve/aider
cat > ~/.mlx-serve/aider/model-metadata.json <<'EOF'
{
  "openai/MODEL_ID": {
    "max_input_tokens": CTX,
    "max_output_tokens": 8192,
    "max_tokens": 8192,
    "input_cost_per_token": 0,
    "output_cost_per_token": 0,
    "litellm_provider": "openai",
    "mode": "chat"
  }
}
EOF
export OPENAI_API_BASE='http://127.0.0.1:11234/v1'
export OPENAI_API_KEY=mlx-serve
aider --model openai/MODEL_ID --model-metadata-file ~/.mlx-serve/aider/model-metadata.json
```

## 编辑器与应用

### Zed

在 Settings > 打开 `settings.json`，加入该提供商。`max_tokens` 就是上下文窗口；Zed 索要 key 时，把占位 key 填在提供商设置界面里（Zed 拒绝在 settings.json 里写 key）。

```json
{
  "language_models": {
    "openai_compatible": {
      "mlx-serve": {
        "api_url": "http://127.0.0.1:11234/v1",
        "available_models": [
          {
            "name": "MODEL_ID",
            "display_name": "MODEL_ID (mlx-serve)",
            "max_tokens": CTX,
            "max_output_tokens": 8192
          }
        ]
      }
    }
  }
}
```

### OpenClaw

把该提供商加到 `~/.openclaw/openclaw.json`，然后选择模型：

```json5
{
  models: {
    providers: {
      mlx: {
        baseUrl: "http://127.0.0.1:11234/v1",
        apiKey: "mlx-serve",
        api: "openai-completions",
        models: [
          {
            id: "MODEL_ID",
            name: "MODEL_ID (mlx-serve)",
            reasoning: true,
            input: ["text"],
            cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
            contextWindow: CTX,
            maxTokens: 8192,
          },
        ],
      },
    },
  },
}
```

然后运行 `openclaw agent --model mlx/MODEL_ID`，或在 Agent 默认设置里把它设为 `model.primary`。

### 其它任何 OpenAI 兼容的工具

Continue、Cline、Goose 以及大多数其它工具都有 “OpenAI-compatible” 提供商选项。指向 `http://127.0.0.1:11234/v1`，API key 随便填，再从 `/v1/models` 里挑一个模型 id。如果该工具需要填上下文窗口，用该模型的 `meta.context_length`。

## 沙盒中的 Agent

MLX-Serve 应用也能在 Linux 虚拟机（Agent 沙盒）里运行 pi 和 hermes，并替你注入配置。见 [docs/app.md](app.md)。
