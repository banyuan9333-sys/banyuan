"""
口播练习 · Paraformer 流式识别后端
中文专优 + 逐字流式 + 标点恢复 + DeepSeek LLM
"""
import asyncio
import websockets
import sherpa_onnx
import numpy as np
import time
import json
import os
import base64
import aiohttp

# ── 配置 ──────────────────────────────
# API Key 从环境变量读取，不要硬编码！
# 运行前: export LLM_API_KEY="sk-your-key"
LLM_API_KEY = os.environ.get("LLM_API_KEY", "")
DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY", LLM_API_KEY)
DEEPSEEK_URL = "https://api.deepseek.com/v1/chat/completions"
MODEL_DIR = os.path.join(os.path.dirname(__file__), "models", "paraformer-streaming")
PUNCT_DIR = os.path.join(os.path.dirname(__file__), "models", "punct")

# ── 加载环境变量文件 ──────────────────
_ENV_PATH = os.path.join(os.path.dirname(__file__), ".env")
if os.path.exists(_ENV_PATH):
    with open(_ENV_PATH) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith('#') and '=' in line:
                k, v = line.split('=', 1)
                os.environ.setdefault(k.strip(), v.strip())
    # 重新读取 key（.env 可能有覆盖）
    LLM_API_KEY = os.environ.get("LLM_API_KEY", "")
    DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY", LLM_API_KEY)

# ── 加载 Paraformer ────────────────────
print(f"🔧 Loading Paraformer streaming model...")
t0 = time.time()
recognizer = sherpa_onnx.OnlineRecognizer.from_paraformer(
    tokens=os.path.join(MODEL_DIR, "tokens.txt"),
    encoder=os.path.join(MODEL_DIR, "encoder.int8.onnx"),
    decoder=os.path.join(MODEL_DIR, "decoder.int8.onnx"),
    num_threads=2,
    enable_endpoint_detection=True,
    rule1_min_trailing_silence=1.5,
    rule2_min_trailing_silence=0.8,
    rule3_min_utterance_length=5.0,
)
print(f"✅ Loaded in {(time.time()-t0)*1000:.0f}ms")

# ── 标点恢复模型 ───────────────────────
punct_model = None
PUNCT_MODEL_PATH = os.path.join(PUNCT_DIR, "model.onnx")
if os.path.exists(PUNCT_MODEL_PATH):
    try:
        print(f"🔧 Loading punctuation model...")
        t0 = time.time()
        punct_config = sherpa_onnx.OfflinePunctuationConfig(
            model=sherpa_onnx.OfflinePunctuationModelConfig(
                ct_transformer=PUNCT_MODEL_PATH,
                num_threads=2,
            )
        )
        punct_model = sherpa_onnx.OfflinePunctuation(punct_config)
        print(f"✅ Punctuation loaded in {(time.time()-t0)*1000:.0f}ms")
    except Exception as e:
        print(f"⚠️  Punctuation model failed: {e}")
else:
    print(f"⚠️  Punctuation model not found at {PUNCT_MODEL_PATH}")

TARGET_SR = 16000

# ── LLM 调用（支持多服务商）───────────
async def call_llm(messages, max_tokens=2000, temperature=0.7, config=None):
    """统一的 LLM 调用，支持 OpenAI 兼容接口"""
    cfg = config or {}
    api_key = cfg.get("api_key") or DEEPSEEK_API_KEY
    base_url = cfg.get("base_url") or DEEPSEEK_URL
    model = cfg.get("model") or "deepseek-chat"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}"
    }
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature
    }
    try:
        async with aiohttp.ClientSession() as session:
            async with session.post(base_url, headers=headers, json=body, timeout=aiohttp.ClientTimeout(total=60)) as resp:
                data = await resp.json()
                if "choices" in data:
                    return data["choices"][0]["message"]["content"]
                else:
                    return f"[API Error: {data}]"
    except Exception as e:
        return f"[LLM Error: {str(e)}]"


COACH_SYSTEM_PROMPT = """你是中文口语表达的实时教练。每次只输出1条简短提示，不超过12个字，不加标点。

触发规则（按优先级）：
1. 同一观点重复 → "这个说过了"
2. 大段铺垫没给结论 → "结论是什么？"
3. 自问自答好结构 → "✓ 好结构"
4. 连续抽象缺例 → "举个例子？"
5. 前后矛盾 → "跟前面矛盾了"
6. 金句出现 → "⭐ 金句"
7. 有画面感 → "✓ 有画面"
8. 太抽象 → "给个具体数字"
9. 偏离主题 → "跑题了"
10. 立场模糊 → "你的看法是？"
11. 用词笼统（如"很好""不错""还行"）→ "换个具体的词"
12. 连续三个以上笼统评价 → "具体说说好在哪"

只输出提示本身，不解释。都没触发输出空行。"""


REPORT_SYSTEM_PROMPT = """你是专业中文表达教练。请严格按以下结构输出报告（markdown格式）：

---

## 内容检查

逐句分析结构、逻辑、修辞、画面感。严格按以下格式写每条分析：

原文：原话
建议：更好的说法

原文和建议各占一行，方便系统识别和标记。

## 五维指标详细分析

| 维度 | 评分(1-10) | 说明 |
|------|-----------|------|
| 流畅度 | X | 具体点评 |
| 节奏 | X | 具体点评 |
| 表达 | X | 具体点评 |
| 结构 | X | 具体点评 |
| 能量 | X | 具体点评 |

## 🎙 风格画像

用 2-3 句话总结说话者的口播风格（如：激情型/理性型/亲和型/故事型等），并说明判断依据。

## 🧠 行为模式分析

- 开口习惯：怎么开始一段话
- 转折模式：遇到卡顿怎么处理
- 收尾方式：怎么结束一段话
- 高频口头禅模式

## 🎯 练习建议

只给 2 条最关键的改进方向 + 具体可操作的练习方法。每条建议中引用原文和给出替代说法。

---

语气要求：直接、真诚、有建设性。"""


async def generate_coach_tip(text, config=None):
    """生成实时教练提示"""
    if len(text) < 30:
        return ""
    cfg = config or {}
    prompt = cfg.get("coach_prompt") or COACH_SYSTEM_PROMPT
    msg = await call_llm([
        {"role": "system", "content": prompt},
        {"role": "user", "content": f"最新一段：\n\"{text[-500:]}\""}
    ], max_tokens=20, temperature=0.5, config=config)
    return msg.strip()


async def generate_report(full_text, stats, config=None):
    """生成完整报告"""
    cfg = config or {}
    prompt = cfg.get("report_prompt") or REPORT_SYSTEM_PROMPT
    user_msg = f"""以下是说话者的完整口语内容：

---
{full_text}
---

统计数据：
- 时长：{stats.get('duration', '未知')}秒
- 总字数：{stats.get('char_count', 0)}
- 语速：{stats.get('speed', 0)}字/分钟
- 口头语密度：{stats.get('filler_density', 0)}/百字
- 模糊词密度：{stats.get('vague_density', 0)}/百字
- 积极词：{stats.get('pos_count', 0)}次
- 消极词：{stats.get('neg_count', 0)}次
"""
    return await call_llm([
        {"role": "system", "content": prompt},
        {"role": "user", "content": user_msg}
    ], max_tokens=4096, temperature=0.7, config=config)

# ── ASR 纠错 ─────────────────────────
async def correct_asr(text, config=None):
    """用 LLM 修正语音识别同音字错误"""
    if len(text) < 10:
        return text
    msg = await call_llm([
        {"role": "system", "content": "你是中文语音识别纠错助手。以下是语音识别结果，可能含有同音字错误。请修正识别错误，保持原意和语气不变。只输出修正后的文本，不要加任何解释。"},
        {"role": "user", "content": text}
    ], max_tokens=len(text)*2, temperature=0.1, config=config)
    clean = msg.strip().strip('"\'""''')
    return clean if len(clean) > len(text)*0.5 else text


# ── ASR Session ────────────────────────
def pcm_to_float32(pcm_bytes):
    return np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0


class Session:
    def __init__(self):
        self.stream = None
        self.latest_text = ""
        self._last_break_len = 0      # 上次换行时的文本长度
        self._last_was_endpoint = False

    def ensure_stream(self):
        if self.stream is None:
            self.stream = recognizer.create_stream()

    def process_chunk(self, audio):
        self.ensure_stream()
        self.stream.accept_waveform(TARGET_SR, audio)
        while recognizer.is_ready(self.stream):
            recognizer.decode_stream(self.stream)
        text = recognizer.get_result(self.stream)
        if text:
            text = text.strip()
            self.latest_text = text

        is_ep = recognizer.is_endpoint(self.stream)
        line_break = False

        # 停顿换行：端点检测触发 & 文本有增长 & 上次不是端点（防重复）
        if is_ep and not self._last_was_endpoint and len(self.latest_text) > self._last_break_len + 2:
            line_break = True
            self._last_break_len = len(self.latest_text)

        self._last_was_endpoint = is_ep

        return {
            "text": self.latest_text,
            "full_text": self.latest_text,
            "is_endpoint": is_ep,
            "line_break": line_break,
        }

    def reset(self):
        if self.stream:
            recognizer.reset(self.stream)
        self.stream = None
        self.latest_text = ""
        self._last_break_len = 0
        self._last_was_endpoint = False


# ── WebSocket Handler ──────────────────
async def handler(websocket):
    session = Session()
    print(f"🔗 Client connected")
    try:
        async for message in websocket:
            data = json.loads(message)
            action = data.get("action", "audio")
            if action == "audio":
                pcm = base64.b64decode(data["data"])
                result = session.process_chunk(pcm_to_float32(pcm))
                await websocket.send(json.dumps(result))
            elif action == "flush":
                if "data" in data:
                    pcm = base64.b64decode(data["data"])
                    result = session.process_chunk(pcm_to_float32(pcm))
                else:
                    result = {"text": session.latest_text, "full_text": session.latest_text}
                result["final"] = True
                await websocket.send(json.dumps(result))
            elif action == "reset":
                session.reset()
                await websocket.send(json.dumps({"text": "", "full_text": "", "reset": True}))
            elif action == "punctuate":
                text = data.get("text", "")
                if punct_model and text.strip():
                    try:
                        result = punct_model.add_punctuation(text)
                        punct_text = result.text if hasattr(result, 'text') else str(result)
                        await websocket.send(json.dumps({"action": "punctuate", "text": punct_text}))
                    except Exception as e:
                        print(f"Punctuation error: {e}")
                        await websocket.send(json.dumps({"action": "punctuate", "text": text}))
                else:
                    await websocket.send(json.dumps({"action": "punctuate", "text": text}))
            elif action == "correct":
                text = data.get("text", "")
                config = data.get("config")
                if text.strip():
                    print(f"🔧 Correcting ASR errors...")
                    corrected = await correct_asr(text, config)
                    await websocket.send(json.dumps({"action": "correct", "text": corrected}))
                else:
                    await websocket.send(json.dumps({"action": "correct", "text": text}))
            elif action == "recognize_full":
                # SenseVoice 重识别 + 标点 + LLM纠错
                pcm = base64.b64decode(data["data"])
                config = data.get("config")
                samples = pcm_to_float32(pcm)
                print(f"🎯 Offline Paraformer re-recognition ({len(samples)} samples)...")
                text, src = await run_full_pipeline(samples, config)
                await websocket.send(json.dumps({
                    "action": "recognize_full",
                    "text": text,
                    "source": src
                }))
            elif action == "coach":
                text = data.get("text", "")
                config = data.get("config")
                if text.strip():
                    tip = await generate_coach_tip(text, config)
                    await websocket.send(json.dumps({"action": "coach", "tip": tip}))
                else:
                    await websocket.send(json.dumps({"action": "coach", "tip": ""}))
            elif action == "report":
                full_text = data.get("text", "")
                stats = data.get("stats", {})
                config = data.get("config")
                if full_text.strip():
                    print(f"📊 Generating LLM report...")
                    report = await generate_report(full_text, stats, config)
                    await websocket.send(json.dumps({"action": "report", "report": report}))
                else:
                    await websocket.send(json.dumps({"action": "report", "report": ""}))
    except websockets.exceptions.ConnectionClosed:
        pass
    finally:
        print(f"🔌 Client disconnected")


async def main():
    print(f"\n🚀 Paraformer ASR + Multi-LLM on ws://localhost:8766")
    async with websockets.serve(handler, "localhost", 8766):
        await asyncio.Future()


if __name__ == "__main__":
    asyncio.run(main())
