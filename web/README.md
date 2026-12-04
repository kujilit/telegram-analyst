# Telegram Wrapped — веб-интерфейс

Статический интерфейс GitHub Pages для анализа публичных Telegram-каналов.

## Как это работает

1. Пользователь вводит `@username` или ссылку `https://t.me/channel`.
2. Выбирает год.
3. Браузер отправляет запрос в FastAPI backend.
4. Backend получает сообщения через Telethon, рассчитывает тональность и возвращает JSON.
5. Интерфейс строит графики и сводку.

GitHub Pages размещает только frontend. Python/Telethon и модель тональности должны работать на отдельном сервере.

## Настройка frontend

В `config.js` укажите публичный URL backend:

```js
window.TELEGRAM_ANALYST_API_URL = "https://your-api-domain.example";
```

Backend должен быть доступен по HTTPS и разрешать CORS для домена GitHub Pages, например:

`https://kujilit.github.io`

## Запуск backend

Установите зависимости и задайте переменные окружения:

- `API_ID` — Telegram API ID из my.telegram.org
- `API_HASH` — Telegram API Hash
- `SESSION_STRING` — Telethon StringSession авторизованного аккаунта
- `FRONTEND_ORIGINS` — разрешённые origins через запятую, например `https://kujilit.github.io`

Запуск:

```bash
pip install -r requirements.txt
uvicorn scripts.main:app --host 0.0.0.0 --port 8000
```

Проверка:

```bash
curl https://your-api-domain.example/health
```

Для создания `SESSION_STRING` один раз авторизуйте Telethon-клиент локально и сохраните строку в секреты хостинга. Не публикуйте API_HASH или SESSION_STRING в GitHub и не передавайте их в браузер.

## API

`POST /analyze?channel=durov&date_from=2025-01-01T00:00:00Z&date_to=2025-12-31T23:59:59Z&limit=10000`

Ответ содержит `channel`, `count` и массив `data`.

## Ограничения

- Канал должен быть публичным и доступным Telegram-аккаунту, чья Telethon-сессия используется backend.
- Сбор и анализ больших каналов может занять несколько минут; сейчас запрос синхронный и имеет лимит 10 000 сообщений.
- Модель Transformers загружается на backend и требует достаточно памяти/диска.
- Не используйте бесплатный хостинг с ограничениями памяти, не проверив, что он способен загрузить PyTorch и модель.
- Не вводите секреты Telegram API на сайте: они хранятся только в переменных окружения backend.
