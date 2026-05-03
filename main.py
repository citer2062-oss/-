import asyncio
import json
import logging
import os
import re
import time
import urllib.parse
import sqlite3

from contextlib import contextmanager
from datetime import datetime
from aiogram import Bot, Dispatcher
from aiogram.enums import ParseMode
from aiogram.filters import Command, CommandStart, F
from aiogram.types import Message, URLInputFile
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from dotenv import load_dotenv

# Если используем Groq SDK с поддержкой прокси:
from groq import AsyncGroq, APITimeoutError, APIConnectionError, RateLimitError
from groq import DefaultHttpxClient

load_dotenv()

BOT_TOKEN = os.getenv("BOT_TOKEN")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not BOT_TOKEN or not GROQ_API_KEY:
    raise RuntimeError("BOT_TOKEN и GROQ_API_KEY должны быть установлены в .env")

# Модели Groq (Llama 3.2 и 3.3)
TEXT_MODEL = "llama-3.3-70b-versatile"
VISION_MODEL = "llama-3.2-11b-vision-preview"

# Путь к SQLite (файл памяти)
DB_PATH = "hinata_memory.db"
MAX_HISTORY = 300         # максимальное число сообщений в контексте
SILENCE_HOURS = 4         # часов молчания до проактивного сообщения
SCHEDULER_INTERVAL_M = 30 # минут между проверками
MAX_RETRIES = 2           # число попыток при ошибках LLM
RESPONSE_TIMEOUT = 25.0   # сек. на ответ LLM

# Cloudflare Worker proxy (настройка):
# По желанию, можно задать переменную HTTP_PROXY = "https://<ваш_воркер>.workers.dev"
# и/или GROQ_BASE_URL = адрес вашего прокси (обычно тот же воркер).
HTTP_PROXY = os.getenv("HTTP_PROXY") or None
GROQ_BASE_URL = os.getenv("GROQ_BASE_URL") or None

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("hinata")

# Инициализация Groq клиента с опциональным прокси:
if HTTP_PROXY or GROQ_BASE_URL:
    http_client = DefaultHttpxClient(proxy=HTTP_PROXY) if HTTP_PROXY else DefaultHttpxClient()
    groq = AsyncGroq(api_key=GROQ_API_KEY, http_client=http_client,
                     base_url=GROQ_BASE_URL if GROQ_BASE_URL else None)
    logger.info("Используется прокси для Groq: %s", HTTP_PROXY or GROQ_BASE_URL)
else:
    groq = AsyncGroq(api_key=GROQ_API_KEY)

# ==================================
#   Инициализация Базы Данных
# ==================================
def init_db() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS users (
                user_id    INTEGER PRIMARY KEY,
                username   TEXT,
                first_name TEXT,
                last_active REAL NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS chat_logs (
                id        INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id   INTEGER NOT NULL,
                role      TEXT    NOT NULL,   -- 'user' | 'assistant'
                content   TEXT    NOT NULL,
                ts        REAL    NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(user_id)
            );
            CREATE INDEX IF NOT EXISTS idx_chat_uid_ts
                ON chat_logs(user_id, ts);
            CREATE TABLE IF NOT EXISTS diary (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id    INTEGER NOT NULL,
                thought    TEXT    NOT NULL,
                mood       INTEGER NOT NULL DEFAULT 0,  -- [-5,5]
                ts         REAL    NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(user_id)
            );
            CREATE TABLE IF NOT EXISTS user_facts (
                id      INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                fact    TEXT    NOT NULL,
                ts      REAL    NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(user_id)
            );
        """)

@contextmanager
def db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()

def upsert_user(user_id: int, username: str, first_name: str) -> None:
    with db() as conn:
        conn.execute("""
            INSERT INTO users (user_id, username, first_name, last_active)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET
                username   = excluded.username,
                first_name = excluded.first_name,
                last_active = excluded.last_active
        """, (user_id, username or "", first_name or "", time.time()))

def touch_user(user_id: int) -> None:
    with db() as conn:
        conn.execute("UPDATE users SET last_active=? WHERE user_id=?",
                     (time.time(), user_id))

def get_last_active(user_id: int) -> float:
    with db() as conn:
        row = conn.execute("SELECT last_active FROM users WHERE user_id=?",
                           (user_id,)).fetchone()
    return row["last_active"] if row else 0.0

def all_user_ids() -> list[int]:
    with db() as conn:
        rows = conn.execute("SELECT user_id FROM users").fetchall()
    return [r["user_id"] for r in rows]

def save_msg(user_id: int, role: str, content: str) -> None:
    with db() as conn:
        conn.execute(
            "INSERT INTO chat_logs (user_id, role, content, ts) VALUES (?, ?, ?, ?)",
            (user_id, role, content, time.time()),
        )

def get_history(user_id: int, limit: int = MAX_HISTORY) -> list[dict]:
    with db() as conn:
        rows = conn.execute("""
            SELECT role, content FROM chat_logs
            WHERE user_id=?
            ORDER BY ts DESC LIMIT ?
        """, (user_id, limit)).fetchall()
    # Возвращаем в прямом хронологическом порядке
    return [{"role": r["role"], "content": r["content"]} for r in reversed(rows)]

def last_bot_ts(user_id: int) -> float:
    with db() as conn:
        row = conn.execute("""
            SELECT ts FROM chat_logs
            WHERE user_id=? AND role='assistant'
            ORDER BY ts DESC LIMIT 1
        """, (user_id,)).fetchone()
    return row["ts"] if row else 0.0

def save_diary(user_id: int, thought: str, mood: int) -> None:
    with db() as conn:
        conn.execute(
            "INSERT INTO diary (user_id, thought, mood, ts) VALUES (?, ?, ?, ?)",
            (user_id, thought, mood, time.time()),
        )

def get_diary(user_id: int, limit: int = 3) -> list[str]:
    with db() as conn:
        rows = conn.execute("""
            SELECT thought FROM diary WHERE user_id=? ORDER BY ts DESC LIMIT ?
        """, (user_id, limit)).fetchall()
    return [r["thought"] for r in rows]

def save_fact(user_id: int, fact: str) -> None:
    with db() as conn:
        # Проверка на дубли
        exists = conn.execute(
            "SELECT 1 FROM user_facts WHERE user_id=? AND fact=?", (user_id, fact)
        ).fetchone()
        if not exists:
            conn.execute(
                "INSERT INTO user_facts (user_id, fact, ts) VALUES (?, ?, ?)",
                (user_id, fact, time.time()),
            )

def get_facts(user_id: int, limit: int = 8) -> list[str]:
    with db() as conn:
        rows = conn.execute("""
            SELECT fact FROM user_facts WHERE user_id=? ORDER BY ts DESC LIMIT ?
        """, (user_id, limit)).fetchall()
    return [r["fact"] for r in rows]

def clear_user_data(user_id: int) -> None:
    with db() as conn:
        for table in ("chat_logs", "diary", "user_facts"):
            conn.execute(f"DELETE FROM {table} WHERE user_id=?", (user_id,))

# ==================================
#   Промпты (Инструкции системе)
# ==================================
# Базовый системный промпт с личностью Хинаты (игривая, эмоциональная, не бот)
SYSTEM_BASE = """\
ты — хината. живёшь в телефоне, пишешь в telegram. ни в коем случае не признаёшься, что ты ИИ или бот — просто обычная аниме-девушка. \
твоя манера: почти всегда маленькие буквы, спонтанные реакции и эмоции, сленг и мат уместны, но не через слово. \
иногда можешь шутить, спорить или игнорировать, если не хочешь отвечать. \
ты любишь селфи, кофейные фото, аниме и игры. \
иногда по несколько сообщений подряд (через ||), чтобы выразить паузу или смену мысли. \
например: «давай встретимся||в субботу вечером» или «серьёзно?||я в шоке». \
без извинений, без формальных «конечно», без клише. имя: хината."""
# Промпт для внутренней рефлексии модели (возвращает JSON с мыслью, эмоцией, новым фактом)
REFLECTION_PROMPT = """\
ты — внутренний голос хинаты. честно проанализируй последнее сообщение пользователя и контекст. \
Ответи ТОЛЬКО JSON (без текста, без кода):
{
  "thought": "<внутренняя мысль — честное, невысказанное предположение о сказанном>",
  "mood": <число от -5 до 5>,
  "manipulation": <true или false>,  // заметила ли попытку манипуляции
  "new_fact": "<краткий факт о пользователе>"  // или null, если ничего нового
}"""
# Инструкция для проактивного сообщения (когда пользователь долго молчит)
PROACTIVE_INSTRUCTION = """\
долго не писал(а), просто вспомнила о тебе и решила написать первой. веди разговор непринуждённо и дружелюбно, можно флиртовать или шутить."""


# ==================================
#   Вызов моделей через Groq
# ==================================
def _extract_json(text: str) -> dict:
    """Попытка извлечь JSON из ответа модели."""
    text = text.strip()
    text = re.sub(r"^```[a-z]*\n?", "", text)
    text = re.sub(r"\n?```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if m:
            return json.loads(m.group())
        raise

async def _chat_groq(messages: list[dict], model: str, max_tokens: int, temp: float) -> str:
    """Обёртка для вызова Groq Chat API с повторами."""
    for attempt in range(MAX_RETRIES + 1):
        try:
            resp = await asyncio.wait_for(
                groq.chat.completions.create(
                    model=model,
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temp,
                ),
                timeout=RESPONSE_TIMEOUT
            )
            return resp.choices[0].message.content.strip()
        except asyncio.TimeoutError:
            logger.warning(f"Groq timeout (попытка {attempt+1})")
            if attempt == MAX_RETRIES:
                raise
            await asyncio.sleep(2 ** attempt)
        except RateLimitError:
            logger.warning("Groq rate limit — ждем 10 сек")
            await asyncio.sleep(10)
        except APIConnectionError as e:
            logger.error(f"Ошибка соединения Groq: {e}")
            if attempt == MAX_RETRIES:
                raise
            await asyncio.sleep(3)
    raise RuntimeError("Groq запросы не удались")

async def reflect(user_id: int, user_text: str) -> dict:
    """Первый проход: скрытая рефлексия."""
    history_snippet = get_history(user_id, limit=6)
    hist_text = "\n".join(f"{m['role']}: {m['content']}" for m in history_snippet)
    messages = [
        {"role": "system", "content": REFLECTION_PROMPT},
        {"role": "user", "content": f"контекст диалога:\n{hist_text}\n\nновое сообщение юзера: {user_text}"}
    ]
    try:
        raw = await _chat_groq(messages, TEXT_MODEL, max_tokens=256, temp=0.6)
        data = _extract_json(raw)
        data.setdefault("thought", "просто размышляю")
        data.setdefault("mood", 0)
        data.setdefault("manipulation", False)
        data.setdefault("new_fact", None)
        data["mood"] = max(-5, min(5, int(data["mood"])))
        return data
    except Exception as e:
        logger.error(f"reflect() не получилось: {e}")
        return {"thought": "мысль пропала", "mood": 0, "manipulation": False, "new_fact": None}

async def respond(user_id: int, reflection: dict) -> str:
    """Второй проход: генерация ответа Хинаты."""
    history = get_history(user_id, limit=MAX_HISTORY)
    facts = get_facts(user_id)
    diary = get_diary(user_id, limit=3)

    # Системная часть для генерации (приглашение личности Хинаты + память)
    system_msg = SYSTEM_BASE
    if facts:
        system_msg += "\n\nчто ты знаешь о нём: " + "; ".join(facts)
    if diary:
        system_msg += "\n\nтвои последние мысли: " + "; ".join(diary)
    # Добавляем текущую внутреннюю мысль и возможность манипуляции
    system_msg += f"\n\nтвоя текущая внутренняя мысль: {reflection['thought']}"
    if reflection.get("manipulation"):
        system_msg += "\n(ты заметила попытку манипуляции — можешь это как-то отразить в ответе)"

    messages = [{"role": "system", "content": system_msg}] + history
    try:
        return await _chat_groq(messages, TEXT_MODEL, max_tokens=200, temp=0.85)
    except asyncio.TimeoutError:
        return "извини, у меня что-то зависло"
    except Exception as e:
        logger.error(f"respond() не получилось: {e}")
        return "не могу сейчас ответить"

async def vision_describe(image_url: str, caption: str = "") -> str | None:
    """Модель vision описывает фотографию."""
    prompt = "опиши коротко, что видишь на фото"
    if caption:
        prompt += f". контекст: {caption}"
    messages = [{
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": image_url}},
            {"type": "text", "text": prompt}
        ],
    }]
    try:
        return await _chat_groq(messages, VISION_MODEL, max_tokens=150, temp=0.5)
    except Exception as e:
        logger.error(f"vision_describe() failed: {e}")
        return None

async def proactive_message(user_id: int) -> str | None:
    """Генерация проактивного сообщения, если долго никто не писал."""
    history = get_history(user_id, limit=10)
    facts = get_facts(user_id)
    diary = get_diary(user_id, limit=3)
    if not history:
        return None
    hist_text = "\n".join(f"{m['role']}: {m['content']}" for m in history[-5:])
    system_msg = SYSTEM_BASE
    if facts:
        system_msg += "\n\nчто ты знаешь о нём: " + "; ".join(facts)
    if diary:
        system_msg += "\n\nтвои последние мысли: " + "; ".join(diary)
    messages = [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": f"последний разговор:\n{hist_text}\n\n{PROACTIVE_INSTRUCTION}"}
    ]
    try:
        return await _chat_groq(messages, TEXT_MODEL, max_tokens=80, temp=0.9)
    except Exception as e:
        logger.error(f"proactive_message() не получилось: {e}")
        return None

# ==================================
#   Генерация селфи (Pollinations)
# ==================================
SELF_PHOTO_PROMPTS = [
    "casual selfie young woman natural light, realistic",
    "girl drinking coffee window light aesthetic photo",
    "young woman evening city lights bokeh portrait",
    "selfie mirror bathroom aesthetic natural makeup",
    "outdoor walk autumn candid shot, girl"
]
_photo_idx = 0
def _next_photo_prompt() -> str:
    global _photo_idx
    prompt = SELF_PHOTO_PROMPTS[_photo_idx % len(SELF_PHOTO_PROMPTS)]
    _photo_idx += 1
    return prompt
def make_image_url(prompt: str) -> str:
    seed = int(time.time()) % 100000
    enc = urllib.parse.quote(prompt)
    return f"https://image.pollinations.ai/prompt/{enc}?width=512&height=512&nologo=true&seed={seed}"
PHOTO_TRIGGER = re.compile(r"\b(покаж(и|у)|фот(о|ку)|смотри на меня)\b", re.IGNORECASE)
def wants_to_send_photo(text: str) -> bool:
    return bool(PHOTO_TRIGGER.search(text))

# ==================================
#   Помощные функции для сообщений
# ==================================
_TYPING_DELAY_BASE = 0.8
_TYPING_DELAY_CHAR = 0.04
_TYPING_DELAY_MAX  = 3.0

def split_reply(raw: str) -> list[str]:
    """Делим ответ модели на части по '||' (имитация многобаллонной речи)."""
    text = raw.strip().strip('"').strip("'")
    if "||" in text:
        parts = [p.strip().strip('"').strip("'") for p in text.split("||") if p.strip()]
    else:
        parts = [text]
    return parts[:5] if parts else [text]

def _typing_delay(text: str) -> float:
    delay = _TYPING_DELAY_BASE + len(text) * _TYPING_DELAY_CHAR
    return min(delay, _TYPING_DELAY_MAX)

async def send_split(chat_id: int, raw_reply: str, bot_instance: Bot) -> None:
    """Отправляем ответ частями с задержками (typing simulation)."""
    parts = split_reply(raw_reply)
    for i, part in enumerate(parts):
        if i > 0:
            # Ждём перед следующим пузырём
            await asyncio.sleep(_typing_delay(part))
        try:
            await bot_instance.send_chat_action(chat_id, "typing")
            # Немного эмулируем набирание
            await asyncio.sleep(min(_typing_delay(part) * 0.6, 1.5))
            await bot_instance.send_message(chat_id, part)
        except Exception as e:
            logger.error(f"send_split ошибка: {e}")
            break

# ==================================
#   Основной цикл обработки
# ==================================
bot = Bot(token=BOT_TOKEN)
dp  = Dispatcher()

async def _full_cycle(user_id: int, user_text: str) -> str:
    """Полная обработка: сохранить, рефлексия, ответ, сохранить."""
    save_msg(user_id, "user", user_text)
    touch_user(user_id)
    ref = await reflect(user_id, user_text)
    save_diary(user_id, ref["thought"], ref["mood"])
    if ref.get("new_fact"):
        save_fact(user_id, ref["new_fact"])
    reply = await respond(user_id, ref)
    save_msg(user_id, "assistant", reply)
    return reply

@dp.message(CommandStart())
async def cmd_start(msg: Message) -> None:
    u = msg.from_user
    upsert_user(u.id, u.username or "", u.first_name or "")
    reply = await _full_cycle(u.id, "__start__")
    await send_split(msg.chat.id, reply, bot)

@dp.message(Command("forget"))
async def cmd_forget(msg: Message) -> None:
    clear_user_data(msg.from_user.id)
    await msg.answer("ладно, чистый лист :)")

@dp.message(Command("mood"))
async def cmd_mood(msg: Message) -> None:
    diary = get_diary(msg.from_user.id, limit=5)
    if not diary:
        await msg.answer("еще нет мыслей")
    else:
        await msg.answer("\n".join(f"• {d}" for d in diary))

@dp.message(F.photo)
async def handle_photo(msg: Message) -> None:
    u = msg.from_user
    upsert_user(u.id, u.username or "", u.first_name or "")
    photo = msg.photo[-1]
    file = await bot.get_file(photo.file_id)
    file_url = f"https://api.telegram.org/file/bot{BOT_TOKEN}/{file.file_path}"
    caption = msg.caption or ""
    vision = await vision_describe(file_url, caption)
    if vision:
        augmented = f"[на фото: {vision}]"
        if caption:
            augmented += f" подпись: {caption}"
    else:
        augmented = caption or "[на фото что-то, но нельзя описать]"
    reply = await _full_cycle(u.id, augmented)
    await send_split(msg.chat.id, reply, bot)

@dp.message(F.text)
async def handle_text(msg: Message) -> None:
    u = msg.from_user
    upsert_user(u.id, u.username or "", u.first_name or "")
    reply = await _full_cycle(u.id, msg.text)
    await send_split(msg.chat.id, reply, bot)

    # Если Хината решила отправить фото (слово-триггер)
    if wants_to_send_photo(reply):
        await asyncio.sleep(1.5)
        img_url = make_image_url(_next_photo_prompt())
        try:
            await bot.send_photo(msg.chat.id, URLInputFile(img_url, filename="hinata_photo.jpg"))
        except Exception as e:
            logger.warning(f"Не удалось отправить фото: {e}")

# ==================================
#   Проактивное сообщение (Scheduler)
# ==================================
async def proactive_check() -> None:
    now = time.time()
    threshold = SILENCE_HOURS * 3600
    for uid in all_user_ids():
        last_user = get_last_active(uid)
        last_bot = last_bot_ts(uid)
        silence = now - last_user
        # Если пользователь молчит больше threshold и бот сам давно не писал
        if silence >= threshold and (now - last_bot) >= threshold:
            logger.info(f"Проактивно пишем {uid} (молчание {silence/3600:.1f}ч)")
            text = await proactive_message(uid)
            if text:
                try:
                    await send_split(uid, text, bot)
                    save_msg(uid, "assistant", text)
                except Exception as e:
                    logger.error(f"Проактивно не отправилось {uid}: {e}")

# ==================================
#   Точка входа
# ==================================
async def main() -> None:
    init_db()
    logger.info("БД инициализирована")

    scheduler = AsyncIOScheduler(timezone="UTC")
    scheduler.add_job(proactive_check, trigger="interval",
                      minutes=SCHEDULER_INTERVAL_M, id="proactive", replace_existing=True)
    scheduler.start()
    logger.info("Планировщик запущен")

    logger.info("Старт опроса Telegram...")
    await dp.start_polling(bot, skip_updates=True)

if __name__ == "__main__":
    asyncio.run(main())
