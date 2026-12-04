# Telegram Wrapped — frontend и JavaScript API

Приложение получает публикации публичных Telegram-каналов через Cloudflare Worker. Python для веб-сценария не требуется.

## 1. Развернуть API на Cloudflare Workers

1. Откройте Cloudflare Dashboard → **Workers & Pages**.
2. Создайте Worker, например `telegram-analytics`.
3. Скопируйте содержимое `web/worker.js` в редактор Worker.
4. Нажмите **Deploy** и скопируйте адрес вида `https://telegram-analytics.<account>.workers.dev`.

Worker запрашивает публичную веб-страницу `https://t.me/s/<channel>`, собирает сообщения и возвращает JSON. Вход в Telegram и API-ключи не требуются.

## 2. Подключить frontend

В `web/config.js` вставьте URL Worker:

```js
window.TELEGRAM_ANALYST_API_URL = "https://telegram-analytics.<account>.workers.dev";
```

После коммита GitHub Pages начнёт обращаться к Worker.

## API

- `GET /health` — проверка доступности.
- `GET /analyze?channel=durov&date_from=2025-01-01T00:00:00Z&date_to=2025-12-31T23:59:59Z` — сбор публикаций.

По умолчанию Worker просматривает до 30 страниц Telegram, максимум 40. Это ограничивает время выполнения и объём запросов. При необходимости значение можно передать параметром `pages` (1–40).

## Ограничения публичного источника

- Поддерживаются публичные каналы, доступные через `t.me/s/`.
- История ограничена количеством страниц, которые Worker успевает получить.
- Telegram не показывает в публичной веб-версии все показатели: пересылки могут быть недоступны, счётчики реакций зависят от разметки страницы.
- Тональность рассчитывается простой русско-английской словарной эвристикой, а не ML-моделью. Это ориентир, не полноценная лингвистическая оценка.
- Worker не обходит приватность каналов и не получает доступ к закрытым сообщениям.

## Локальная проверка

Откройте Worker URL в браузере с `/health`. Затем проверьте запрос:

```
https://<worker>.workers.dev/analyze?channel=durov&date_from=2025-01-01T00:00:00Z&date_to=2025-12-31T23:59:59Z
```

Для веб-аналитики Python, Telethon и Telegram API credentials больше не нужны.
