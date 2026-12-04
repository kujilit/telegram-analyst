import os
from datetime import datetime, timezone
from typing import Optional

import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from telethon import TelegramClient
from telethon.sessions import StringSession

try:
    from .fetch_messages import collect_channel_messages
    from .sentiment_plot import analyze_sentiment
except ImportError:
    from fetch_messages import collect_channel_messages
    from sentiment_plot import analyze_sentiment


load_dotenv()

API_ID = os.getenv("API_ID")
API_HASH = os.getenv("API_HASH")
SESSION_STRING = os.getenv("SESSION_STRING", "")

if not API_ID or not API_HASH:
    raise RuntimeError("API_ID и API_HASH должны быть заданы в переменных окружения")

app = FastAPI(
    title="Telegram Analyst API",
    description="Сбор и анализ публикаций Telegram-каналов",
    version="1.1.0",
)

origins = [
    origin.strip()
    for origin in os.getenv("FRONTEND_ORIGINS", "*").split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins if origins != ["*"] else ["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/analyze")
async def analyze_channel(
    channel: str = Query(..., min_length=1, description="Username или ссылка на публичный канал"),
    date_from: Optional[datetime] = Query(None, description="Начало периода (UTC)"),
    date_to: Optional[datetime] = Query(None, description="Конец периода (UTC)"),
    limit: int = Query(10000, ge=1, le=10000, description="Максимум сообщений"),
):
    """Собирает публикации канала и возвращает аналитику в формате JSON."""
    if not date_from:
        date_from = datetime(datetime.now(timezone.utc).year, 1, 1, tzinfo=timezone.utc)
    if not date_to:
        date_to = datetime.now(timezone.utc)

    channel = channel.strip()
    if channel.startswith("https://t.me/"):
        channel = channel.removeprefix("https://t.me/").strip("/")
    elif channel.startswith("http://t.me/"):
        channel = channel.removeprefix("http://t.me/").strip("/")
    channel = channel.lstrip("@")

    session = StringSession(SESSION_STRING) if SESSION_STRING else "session"
    client = TelegramClient(session, int(API_ID), API_HASH)

    try:
        async with client:
            messages = await collect_channel_messages(
                client=client,
                channel=channel,
                date_from=date_from,
                date_to=date_to,
            )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Не удалось получить канал из Telegram: {exc}") from exc

    if messages.empty:
        return {"channel": channel, "count": 0, "data": []}

    messages = messages.head(limit)
    try:
        analyzed = analyze_sentiment(messages)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Ошибка анализа тональности: {exc}") from exc

    records = analyzed.astype(object).where(pd.notna(analyzed), None).to_dict(orient="records")
    return {"channel": channel, "count": len(records), "data": records}
