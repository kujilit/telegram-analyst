# Telegram Analyst

Веб-приложение для сбора и аналитики публикаций публичных Telegram-каналов.

## Веб-приложение

- `web/` — интерфейс Telegram Wrapped.
- `web/worker.js` — JavaScript API для Cloudflare Workers. Получает публичную историю через веб-страницы Telegram.
- `web/config.js` — адрес опубликованного Worker.
- `web/README.md` — инструкция по развёртыванию и описание ограничений.

Для запуска веб-версии Python не нужен. Требуется опубликовать Worker и указать его URL в `web/config.js`. Frontend можно разместить на GitHub Pages.

## Старые исследовательские скрипты

Каталог `scripts/` и `notebooks/` сохранён для локальных экспериментов с CSV, pandas и анализом тональности. Эти Python-скрипты не используются веб-приложением.

Подробная инструкция: [web/README.md](web/README.md).
