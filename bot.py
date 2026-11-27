import os
import ast
import operator
import json
import logging
import asyncio
import base64
import re
import subprocess
import tempfile
from io import BytesIO
from pathlib import Path

import imageio_ffmpeg
from PIL import Image
from dotenv import load_dotenv
from groq import Groq
from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup
from telegram.constants import ChatAction
from telegram.ext import (
    Application,
    CommandHandler,
    MessageHandler,
    CallbackQueryHandler,
    ContextTypes,
    filters,
)

# =========================================================
# CONFIGURATION
# =========================================================

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(dotenv_path=BASE_DIR / ".env")

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
log = logging.getLogger("feno_ai")

TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip().lstrip("=")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip().lstrip("=")

MODEL = os.getenv(
    "GROQ_MODEL",
    "openai/gpt-oss-120b",
).strip()

VISION_MODEL = os.getenv(
    "GROQ_VISION_MODEL",
    "qwen/qwen3.8-27b",
).strip()

REQUIRED_CHANNEL_USERNAME = os.getenv(
    "REQUIRED_CHANNEL_USERNAME",
    "itdevolpers",
).strip().lstrip("@")

REQUIRED_CHANNEL_URL = os.getenv(
    "REQUIRED_CHANNEL_URL",
    f"https://t.me/{REQUIRED_CHANNEL_USERNAME}",
).strip()

# Можно задать числовой ID канала (например -1001234567890) в .env, если нужно
_raw_channel_id = os.getenv("REQUIRED_CHANNEL_ID", "").strip()
if _raw_channel_id:
    REQUIRED_CHANNEL_CHAT_ID = int(_raw_channel_id)
elif REQUIRED_CHANNEL_USERNAME:
    REQUIRED_CHANNEL_CHAT_ID = f"@{REQUIRED_CHANNEL_USERNAME}"
else:
    REQUIRED_CHANNEL_CHAT_ID = None

MAX_UPLOAD_BYTES = 18 * 1024 * 1024

ALLOWED_IDS = {
    int(value.strip())
    for value in os.getenv("ALLOWED_USER_IDS", "").split(",")
    if value.strip().isdigit()
}

WORKSPACE = BASE_DIR / "workspace"
WORKSPACE.mkdir(parents=True, exist_ok=True)

client = Groq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None

SYSTEM = """
You are FenoAI, a helpful Telegram AI agent.

Respond in the user's language.
Be clear, practical, friendly and honest.

You can:
- Answer questions and chat
- Analyze images and answer questions about them
- Analyze videos (from extracted frames) and answer questions about them
- Use calculator and workspace file tools

You may create or edit files only inside the workspace folder.

Never claim a tool action succeeded unless you received its result.
Do not request, reveal, or store passwords, API keys, or tokens.
Do not execute shell commands or arbitrary code.
"""

# =========================================================
# AI TOOLS
# =========================================================

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Safely calculate a mathematical expression.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string"}
                },
                "required": ["expression"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_workspace_files",
            "description": "List files in the workspace.",
            "parameters": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_workspace_file",
            "description": "Read a text file from workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"}
                },
                "required": ["path"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_workspace_file",
            "description": "Create or overwrite a text file in workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
                "additionalProperties": False,
            },
        },
    },
]

# =========================================================
# CALCULATOR
# =========================================================

OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

UNARY = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def eval_math(node):
    if isinstance(node, ast.Expression):
        return eval_math(node.body)

    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value

    if isinstance(node, ast.BinOp) and type(node.op) in OPS:
        left = eval_math(node.left)
        right = eval_math(node.right)

        if isinstance(node.op, ast.Pow) and abs(right) > 8:
            raise ValueError("Exponent too large.")

        result = OPS[type(node.op)](left, right)

        if isinstance(result, (int, float)) and abs(result) > 10**100:
            raise ValueError("Result too large.")

        return result

    if isinstance(node, ast.UnaryOp) and type(node.op) in UNARY:
        return UNARY[type(node.op)](eval_math(node.operand))

    raise ValueError("Only basic arithmetic is allowed.")


def calculator(expression):
    if len(expression) > 200:
        return "Expression too long."

    try:
        return str(eval_math(ast.parse(expression, mode="eval")))
    except Exception as exc:
        return f"Calculation error: {exc}"


# =========================================================
# WORKSPACE FILES
# =========================================================

def safe_path(relative):
    root = WORKSPACE.resolve()
    path = (root / relative).resolve()

    if path != root and root not in path.parents:
        raise ValueError("Path is outside workspace.")

    return path


def list_files():
    files = [
        str(path.relative_to(WORKSPACE))
        for path in WORKSPACE.rglob("*")
        if path.is_file() and path.name != ".gitkeep"
    ]

    return "\n".join(files) if files else "(workspace is empty)"


def read_file(relative_path):
    path = safe_path(relative_path)

    if not path.exists() or not path.is_file():
        return "File not found."

    if path.stat().st_size > 300_000:
        return "File is too large to read."

    return path.read_text(encoding="utf-8", errors="replace")


def write_file(relative_path, content):
    path = safe_path(relative_path)

    if len(content.encode("utf-8")) > 500_000:
        return "File content too large."

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")

    return f"Saved {relative_path} ({len(content)} characters)."


def execute_tool(name, args):
    try:
        if name == "calculator":
            return calculator(args["expression"])

        if name == "list_workspace_files":
            return list_files()

        if name == "read_workspace_file":
            return read_file(args["path"])

        if name == "write_workspace_file":
            return write_file(args["path"], args["content"])

        return "Tool not recognized."

    except Exception as exc:
        return f"Tool error: {exc}"


# =========================================================
# CHAT HISTORY AND GROQ AGENT
# =========================================================

history = {}


def _trim_history(conversation, max_messages=24):
    """Trim conversation safely so tool messages are never orphaned from their assistant tool_calls."""
    if len(conversation) <= max_messages + 1:
        return
    system_msg = conversation[0]
    tail = conversation[-max_messages:]
    while tail and tail[0].get("role") == "tool":
        tail.pop(0)
    conversation[:] = [system_msg] + tail


def agent_reply(chat_id, user_text):
    if client is None:
        return "Groq API не настроен. Проверь GROQ_API_KEY."

    conversation = history.setdefault(
        chat_id,
        [{"role": "system", "content": SYSTEM}],
    )

    conversation.append({
        "role": "user",
        "content": user_text,
    })

    _trim_history(conversation)

    for _ in range(5):
        response = client.chat.completions.create(
            model=MODEL,
            messages=conversation,
            tools=TOOLS,
            tool_choice="auto",
        )

        message = response.choices[0].message

        msg_dict = {"role": "assistant"}
        if message.content is not None:
            msg_dict["content"] = message.content
        if message.tool_calls:
            msg_dict["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in message.tool_calls
            ]

        conversation.append(msg_dict)

        if not message.tool_calls:
            answer = message.content or "Не удалось сформировать ответ."
            _trim_history(conversation)
            return answer

        for call in message.tool_calls:
            try:
                args = json.loads(call.function.arguments or "{}")
                result = execute_tool(call.function.name, args)
            except Exception as exc:
                result = f"Tool call failed: {exc}"

            conversation.append({
                "role": "tool",
                "tool_call_id": call.id,
                "content": str(result),
            })

    response = client.chat.completions.create(
        model=MODEL,
        messages=conversation,
    )

    answer = (
        response.choices[0].message.content
        or "Не удалось сформировать ответ."
    )

    conversation.append({
        "role": "assistant",
        "content": answer,
    })

    _trim_history(conversation)

    return answer


# =========================================================
# IMAGE & VIDEO ANALYSIS
# =========================================================

def image_to_jpeg(data):
    with Image.open(BytesIO(data)) as image:
        image = image.convert("RGB")
        image.thumbnail((1600, 1600))

        output = BytesIO()
        image.save(
            output,
            format="JPEG",
            quality=85,
            optimize=True,
        )

        return output.getvalue()


def analyze_images(chat_id, prompt, images):
    if client is None:
        return "Groq API не настроен. Проверь GROQ_API_KEY."

    content = [{
        "type": "text",
        "text": prompt or "Подробно опиши изображение и ответь на вопросы, если они есть.",
    }]

    for raw in images[:4]:
        jpeg = image_to_jpeg(raw)
        encoded = base64.b64encode(jpeg).decode("ascii")

        content.append({
            "type": "image_url",
            "image_url": {
                "url": f"data:image/jpeg;base64,{encoded}"
            },
        })

    response = client.chat.completions.create(
        model=VISION_MODEL,
        messages=[
            {
                "role": "system",
                "content": SYSTEM + (
                    "\nYou can inspect images and video frames accurately. "
                    "Answer the user's questions clearly and say when something is unclear."
                ),
            },
            {
                "role": "user",
                "content": content,
            },
        ],
        max_completion_tokens=1400,
    )

    answer = (
        response.choices[0].message.content
        or "Не удалось проанализировать медиа."
    )

    conversation = history.setdefault(
        chat_id,
        [{"role": "system", "content": SYSTEM}],
    )

    conversation.append({
        "role": "user",
        "content": "[Пользователь отправил медиа] " + (prompt or ""),
    })

    conversation.append({
        "role": "assistant",
        "content": answer,
    })

    _trim_history(conversation)

    return answer


def extract_video_frames(video_bytes):
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

    with tempfile.TemporaryDirectory(prefix="fenoai_video_") as temp:
        source = Path(temp) / "input_video"
        source.write_bytes(video_bytes)

        probe = subprocess.run(
            [ffmpeg, "-hide_banner", "-i", str(source)],
            capture_output=True,
            text=True,
            timeout=30,
        )

        info = probe.stderr or ""

        match = re.search(
            r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)",
            info,
        )

        if match:
            hours, minutes, seconds = match.groups()
            duration = (
                int(hours) * 3600
                + int(minutes) * 60
                + float(seconds)
            )
        else:
            duration = 10.0

        timestamps = sorted(set([
            0.0,
            max(0.0, duration * 0.25),
            max(0.0, duration * 0.5),
            max(0.0, duration * 0.75),
            max(0.0, duration - 0.5),
        ]))

        frames = []

        for index, stamp in enumerate(timestamps):
            target = Path(temp) / f"frame_{index}.jpg"

            subprocess.run(
                [
                    ffmpeg,
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-ss",
                    str(stamp),
                    "-i",
                    str(source),
                    "-frames:v",
                    "1",
                    "-vf",
                    "scale=1280:-2",
                    "-q:v",
                    "4",
                    str(target),
                ],
                capture_output=True,
                timeout=45,
                check=True,
            )

            if target.exists() and target.stat().st_size:
                frames.append(target.read_bytes())

        if not frames:
            raise ValueError("Не удалось извлечь кадры из видео.")

        return frames


# =========================================================
# ACCESS & CHANNEL SUBSCRIPTION CHECK
# =========================================================

def authorized(update):
    if not ALLOWED_IDS:
        return True

    return bool(
        update.effective_user
        and update.effective_user.id in ALLOWED_IDS
    )


def subscription_keyboard():
    return InlineKeyboardMarkup([
        [InlineKeyboardButton("📢 Подписаться на канал", url=REQUIRED_CHANNEL_URL)],
        [InlineKeyboardButton("✅ Я подписался — проверить", callback_data="check_sub")],
    ])


async def is_subscribed_to_channel(bot, user_id):
    if not REQUIRED_CHANNEL_CHAT_ID:
        return True

    try:
        member = await bot.get_chat_member(
            chat_id=REQUIRED_CHANNEL_CHAT_ID,
            user_id=user_id,
        )
        return member.status in ("member", "administrator", "creator", "owner")
    except Exception as exc:
        log.warning("Failed to check subscription for user %s: %s", user_id, exc)
        return False


async def ensure_access(update: Update, context: ContextTypes.DEFAULT_TYPE) -> bool:
    if not authorized(update):
        if update.message:
            await update.message.reply_text("Доступ не разрешён.")
        elif update.callback_query:
            await update.callback_query.answer("Доступ не разрешён.", show_alert=True)
        return False

    user = update.effective_user
    if not user:
        return False

    subscribed = await is_subscribed_to_channel(context.bot, user.id)
    if subscribed:
        return True

    text = (
        "🔒 Чтобы пользоваться ботом, подпишись на канал:\n"
        f"{REQUIRED_CHANNEL_URL}\n\n"
        "После подписки нажми «✅ Я подписался — проверить»."
    )

    if update.callback_query:
        await update.callback_query.answer("Подписка ещё не найдена.", show_alert=True)
        try:
            await update.callback_query.message.edit_text(
                text,
                reply_markup=subscription_keyboard(),
            )
        except Exception:
            await update.callback_query.message.reply_text(
                text,
                reply_markup=subscription_keyboard(),
            )
    elif update.message:
        await update.message.reply_text(
            text,
            reply_markup=subscription_keyboard(),
        )

    return False


# =========================================================
# TELEGRAM COMMANDS & CALLBACKS
# =========================================================

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not await ensure_access(update, context):
        return

    await update.message.reply_text(
        "🤖 Привет! Я FenoAI — подписка проверена, доступ открыт.\n\n"
        "Что я умею:\n"
        "• Отвечать на вопросы и общаться\n"
        "• Смотреть фотографии и картинки и отвечать по ним\n"
        "• Смотреть видео и отвечать на вопросы по содержимому\n"
        "• Считать и работать с файлами в workspace\n\n"
        "Команды: /reset, /help"
    )


async def help_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not await ensure_access(update, context):
        return

    await update.message.reply_text(
        "🤖 FenoAI — помощь\n\n"
        "• Отправь фото или картинку (можно с вопросом в подписи) — я посмотрю и отвечу.\n"
        "• Отправь видео (можно с вопросом в подписи) — я разберу ключевые кадры и отвечу.\n"
        "• Напиши любой вопрос в чат.\n\n"
        "Команды:\n"
        "/reset — очистить историю диалога\n"
        "/help — справка"
    )


async def reset(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not await ensure_access(update, context):
        return

    history.pop(update.effective_chat.id, None)

    await update.message.reply_text(
        "🧹 История этого чата очищена."
    )


async def on_check_subscription(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    if not query:
        return

    if not authorized(update):
        await query.answer("Доступ не разрешён.", show_alert=True)
        return

    user = update.effective_user
    subscribed = await is_subscribed_to_channel(context.bot, user.id)

    if subscribed:
        await query.answer("Подписка подтверждена! Доступ открыт.")
        try:
            await query.message.edit_text(
                "✅ Подписка на канал подтверждена!\n\n"
                "Отправь мне текст, картинку или видео — я готов отвечать."
            )
        except Exception:
            await query.message.reply_text(
                "✅ Подписка на канал подтверждена!\n\n"
                "Отправь мне текст, картинку или видео — я готов отвечать."
            )
    else:
        await query.answer(
            "Вы ещё не подписались на канал. Подпишитесь и нажмите кнопку снова.",
            show_alert=True,
        )


# =========================================================
# PHOTO & IMAGE DOCUMENT HANDLERS
# =========================================================

async def on_photo(update, context):
    if not await ensure_access(update, context):
        return

    photo = update.message.photo[-1]

    if photo.file_size and photo.file_size > MAX_UPLOAD_BYTES:
        await update.message.reply_text(
            "Изображение слишком большое. Максимум 18 МБ."
        )
        return

    await update.message.chat.send_action(ChatAction.TYPING)

    status = await update.message.reply_text(
        "👀 Смотрю изображение и готовлю ответ..."
    )

    try:
        tg_file = await context.bot.get_file(photo.file_id)

        buffer = BytesIO()
        await tg_file.download_to_memory(out=buffer)

        data = buffer.getvalue()

        if len(data) > MAX_UPLOAD_BYTES:
            raise ValueError("Изображение превышает лимит 18 МБ.")

        prompt = (
            update.message.caption.strip()
            if update.message.caption
            else "Опиши, что изображено на картинке, и ответь на возможные вопросы."
        )

        answer = await asyncio.to_thread(
            analyze_images,
            update.effective_chat.id,
            prompt,
            [data],
        )

        await status.delete()
        for start_index in range(0, len(answer), 4000):
            await update.message.reply_text(answer[start_index:start_index + 4000])

    except Exception as exc:
        log.exception("Photo analysis failed")
        await status.edit_text(
            f"Не удалось обработать изображение: {exc}"
        )


async def on_document_image(update, context):
    if not await ensure_access(update, context):
        return

    document = update.message.document

    if document.file_size and document.file_size > MAX_UPLOAD_BYTES:
        await update.message.reply_text(
            "Изображение слишком большое. Максимум 18 МБ."
        )
        return

    await update.message.chat.send_action(ChatAction.TYPING)

    status = await update.message.reply_text(
        "👀 Смотрю изображение и готовлю ответ..."
    )

    try:
        tg_file = await context.bot.get_file(document.file_id)

        buffer = BytesIO()
        await tg_file.download_to_memory(out=buffer)

        data = buffer.getvalue()

        if len(data) > MAX_UPLOAD_BYTES:
            raise ValueError("Изображение превышает лимит 18 МБ.")

        prompt = (
            update.message.caption.strip()
            if update.message.caption
            else "Опиши, что изображено на картинке, и ответь на возможные вопросы."
        )

        answer = await asyncio.to_thread(
            analyze_images,
            update.effective_chat.id,
            prompt,
            [data],
        )

        await status.delete()
        for start_index in range(0, len(answer), 4000):
            await update.message.reply_text(answer[start_index:start_index + 4000])

    except Exception as exc:
        log.exception("Document image analysis failed")
        await status.edit_text(
            f"Не удалось обработать изображение: {exc}"
        )


# =========================================================
# VIDEO HANDLER
# =========================================================

async def on_video(update, context):
    if not await ensure_access(update, context):
        return

    message = update.message
    media = message.video or message.document

    if not media:
        return

    if media.file_size and media.file_size > MAX_UPLOAD_BYTES:
        await message.reply_text(
            "Видео слишком большое. Максимум 18 МБ."
        )
        return

    await message.chat.send_action(ChatAction.TYPING)

    status = await message.reply_text(
        "🎬 Смотрю видео: извлекаю ключевые кадры и готовлю ответ..."
    )

    try:
        tg_file = await context.bot.get_file(media.file_id)

        buffer = BytesIO()
        await tg_file.download_to_memory(out=buffer)

        video_data = buffer.getvalue()

        if len(video_data) > MAX_UPLOAD_BYTES:
            raise ValueError("Видео превышает лимит 18 МБ.")

        frames = await asyncio.to_thread(
            extract_video_frames,
            video_data,
        )

        question = (
            message.caption.strip()
            if message.caption
            else (
                "Опиши, что происходит в этом видео, по порядку. "
                "Ответь на вопросы, если они заданы, и укажи важные детали."
            )
        )

        answer = await asyncio.to_thread(
            analyze_images,
            update.effective_chat.id,
            (
                "Это ключевые кадры одного видео, показанные по порядку. "
                + question
                + " Не выдумывай события, которых нет на кадрах."
            ),
            frames,
        )

        await status.delete()

        full_text = "🎬 Ответ по видео:\n\n" + answer
        for start_index in range(0, len(full_text), 4000):
            await message.reply_text(
                full_text[start_index:start_index + 4000]
            )

    except Exception as exc:
        log.exception("Video analysis failed")

        await status.edit_text(
            f"Не удалось обработать видео: {exc}"
        )


# =========================================================
# TEXT MESSAGE HANDLER
# =========================================================

async def on_message(update, context):
    if not await ensure_access(update, context):
        return

    user_text = update.message.text or ""

    if not user_text.strip():
        return

    if client is None:
        await update.message.reply_text(
            "Groq API не настроен. Добавь GROQ_API_KEY."
        )
        return

    await update.message.chat.send_action(ChatAction.TYPING)

    try:
        answer = await asyncio.to_thread(
            agent_reply,
            update.effective_chat.id,
            user_text,
        )

        for start_index in range(0, len(answer), 4000):
            await update.message.reply_text(
                answer[start_index:start_index + 4000]
            )

    except Exception as exc:
        log.exception("Agent error")

        await update.message.reply_text(
            "Ошибка ИИ-агента. Проверь ключ Groq, "
            "название модели и доступные лимиты.\n"
            f"Подробности: {str(exc)[:700]}"
        )


# =========================================================
# MAIN
# =========================================================

def main():
    if not TOKEN:
        raise SystemExit(
            "TELEGRAM_BOT_TOKEN is missing."
        )

    if not GROQ_API_KEY:
        log.warning(
            "GROQ_API_KEY is missing. AI replies will not work."
        )

    if not ALLOWED_IDS:
        log.warning(
            "ALLOWED_USER_IDS is empty. The bot is accessible to everyone."
        )

    app = Application.builder().token(TOKEN).build()

    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("help", help_cmd))
    app.add_handler(CommandHandler("reset", reset))
    app.add_handler(CallbackQueryHandler(on_check_subscription, pattern="^check_sub$"))

    app.add_handler(MessageHandler(filters.PHOTO, on_photo))
    app.add_handler(MessageHandler(filters.Document.IMAGE, on_document_image))
    app.add_handler(MessageHandler(filters.VIDEO, on_video))
    app.add_handler(MessageHandler(filters.Document.VIDEO, on_video))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_message))

    print("FenoAI is running. Stop with Ctrl+C.")

    app.run_polling()


if __name__ == "__main__":
    main()