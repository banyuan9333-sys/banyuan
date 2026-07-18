# 表达教练 · Koubo Trainer

实时语音表达训练工具。对着麦克风说话，AI 实时转写并分析你的口语表达——口头语、模糊词、情绪、语速，一键生成详细质量报告。

## ✨ 功能

- 🎙 **流式语音识别** — 基于 Paraformer，边说边出字
- 🔴 **口头语检测** — 自动标记"然后""就是说""那个"等口头语和模糊词
- 🟢 **好句标记** — 教练 AI 实时发现精彩表达
- 😊 **情绪分析** — 积极/消极词汇自动识别
- 📊 **质量报告** — 停止后自动生成 8 大板块详细报告（语速、流畅度、词汇多样性等）
- 🤖 **AI 教练** — 录音中实时提示，可接入 DeepSeek / 智谱 / Ollama 等
- 🎨 **多主题** — 暗夜暖、赛博朋克、深海蓝、墨金、樱花粉、暖白、极简沉浸

## 🚀 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 下载模型

下载 Paraformer 流式模型到 `models/paraformer-streaming/`，以及标点模型到 `models/punct/`。

推荐使用 sherpa-onnx 的预训练模型。

### 3. 启动后端

```bash
python server_paraformer.py
```

### 4. 启动前端

```bash
python -m http.server 8765
```

浏览器打开 `http://localhost:8765`。

### 5. 配置 LLM（可选）

点击右上角 ⚙ 设置，填入 API Key 即可启用 AI 教练和 LLM 纠错。也支持 Ollama 本地运行，零 token 消耗。

## 🛠 技术栈

| 层 | 技术 |
|---|---|
| 语音识别 | Paraformer (sherpa-onnx) 流式 |
| 标点恢复 | ONNX 标点模型 |
| LLM 纠错 | DeepSeek / 智谱 / Ollama / OpenAI 兼容 |
| 前端 | 纯 HTML/CSS/JS，零框架 |
| 通信 | WebSocket (端口 8766) |

## 📁 项目结构

```
├── index.html            # 前端（HTML + CSS + JS 合一）
├── server_paraformer.py  # 后端 WebSocket 服务
├── requirements.txt
└── models/               # ONNX 模型文件（需自行下载）
```

## 📄 License

MIT
