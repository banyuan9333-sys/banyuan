# 表达教练 · Koubo Trainer

实时语音表达训练工具。对着麦克风说话，AI 实时转写并分析你的口语表达——口头语、模糊词、情绪、语速，一键生成详细质量报告。

## ✨ 功能

- 🎙 **流式语音识别** — 基于 Paraformer，边说边出字
- 🔴 **口头语检测** — 自动标记"然后""就是说""那个"等口头语和模糊词
- 🟢 **好句标记** — 智能教练实时发现精彩表达
- 😊 **情绪分析** — 积极/消极词汇自动识别
- 📊 **质量报告** — 停止后自动生成多维度详细报告
- 🤖 **AI 教练** — 录音中实时提示，支持 12 个大模型服务商
- 🎨 **多主题** — 暗夜暖、赛博朋克、深海蓝、墨金、樱花粉、暖白、极简沉浸

## 🚀 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 下载模型

下载 Paraformer 流式模型到 `models/paraformer-streaming/`，以及标点模型到 `models/punct/`。

推荐使用 sherpa-onnx 的预训练模型。

### 3. （可选）配置 API Key

```bash
cp .env.example .env
# 编辑 .env 填入你的 API Key
```

### 4. 启动后端

```bash
python server_paraformer.py
```

### 5. 启动前端

```bash
python -m http.server 8765
```

浏览器打开 `http://localhost:8765`，点击 ⚙ 设置选择服务商并填入 API Key。

## 🤖 支持的大模型

| 服务商 | 默认模型 | 需要 Key |
|--------|---------|---------|
| DeepSeek（推荐） | deepseek-v4-pro | ✅ |
| Kimi（月之暗面） | kimi-k2-0905-preview | ✅ |
| 智谱 GLM | glm-4-plus | ✅ |
| 通义千问 | qwen-plus | ✅ |
| 豆包 | doubao-pro-32k | ✅ |
| 百度文心 | ernie-4.5-turbo-128k | ✅ |
| Anthropic Claude | claude-sonnet-4-20250514 | ✅ |
| Google Gemini | gemini-2.5-flash | ✅ |
| 硅基流动 | DeepSeek-V4-Pro | ✅ |
| 阿里百炼 | qwen-plus | ✅ |
| OpenAI 兼容 | gpt-4o | ✅ |
| Ollama（本地） | qwen3 | ❌ 无需 |

智能教练提示基于前端实时数据生成，零 token 消耗。LLM 仅用于语音纠错和质量报告生成。

## 🛠 技术栈

| 层 | 技术 |
|---|---|
| 语音识别 | Paraformer (sherpa-onnx) 流式 |
| 标点恢复 | ONNX 标点模型 |
| LLM 纠错 | 多服务商支持（OpenAI 兼容接口） |
| 前端 | 纯 HTML/CSS/JS，零框架 |
| 通信 | WebSocket (端口 8766) |

## 📁 项目结构

```
├── index.html             # 前端（HTML + CSS + JS 合一）
├── server_paraformer.py   # 后端 WebSocket 服务
├── requirements.txt       # Python 依赖
├── .env.example           # 环境变量模板
├── .gitignore
├── data/                  # 前端词库数据
│   ├── frontend-lexicon.json
│   └── emotion-lexicon.json
└── models/                # ONNX 模型文件（需自行下载）
    ├── paraformer-streaming/
    └── punct/
```

## 📄 License

MIT
