const corsHeaders = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
  "Access-Control-Allow-Headers": "Content-Type",
  "Content-Type": "application/json; charset=utf-8",
};

const POSITIVE = new Set(["хорошо","отлично","классно","люблю","спасибо","рад","рада","супер","круто","успех","победа","счастье","прекрасно","великолепно","нравится","good","great","love","thanks","happy","awesome"]);
const NEGATIVE = new Set(["плохо","ужасно","ненавижу","грустно","проблема","ошибка","провал","боль","страшно","кошмар","разочарован","разочарована","злой","злая","hate","bad","terrible","sad","problem","fail"]);

function json(data, status=200) {
  return new Response(JSON.stringify(data), { status, headers: corsHeaders });
}
function decodeHtml(value="") {
  return value
    .replace(/<br\s*\/?>/gi, "\n")
    .replace(/<[^>]*>/g, " ")
    .replace(/&nbsp;/g, " ")
    .replace(/&amp;/g, "&")
    .replace(/&quot;/g, '"')
    .replace(/&#39;|&apos;/g, "'")
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">")
    .replace(/&#(\d+);/g, (_, n) => String.fromCodePoint(Number(n)))
    .replace(/&#x([\da-f]+);/gi, (_, n) => String.fromCodePoint(parseInt(n, 16)))
    .replace(/\s+/g, " ")
    .trim();
}
function textByClass(html, className) {
  const re = new RegExp('<(div|span|a)[^>]*class="[^"]*\\b' + className + '\\b[^"]*"[^>]*>', "i");
  const match = re.exec(html);
  if (!match) return "";
  const rest = html.slice(match.index + match[0].length);
  const close = rest.indexOf("</" + match[1].toLowerCase() + ">");
  return decodeHtml(close >= 0 ? rest.slice(0, close) : rest);
}
function numeric(value="") {
  const cleaned = value.replace(/,/g, ".").replace(/[^\d.kKmM]/g, "").toLowerCase();
  const match = cleaned.match(/([\d.]+)([km])?/);
  if (!match) return 0;
  const scale = match[2] === "k" ? 1000 : match[2] === "m" ? 1000000 : 1;
  return Math.round(Number(match[1]) * scale) || 0;
}
function sentiment(text) {
  const words = (text.toLowerCase().match(/[а-яёa-z]+/g) || []);
  let score = 0;
  for (const word of words) {
    if (POSITIVE.has(word)) score += 1;
    if (NEGATIVE.has(word)) score -= 1;
  }
  const normalized = Math.max(-1, Math.min(1, score / Math.max(2, Math.sqrt(words.length))));
  return {
    sentiment: normalized > 0.12 ? "POSITIVE" : normalized < -0.12 ? "NEGATIVE" : "NEUTRAL",
    confidence: Math.min(0.99, 0.5 + Math.abs(normalized) * 0.45),
    final_sentiment_score: normalized,
    model_score: normalized,
  };
}
function parseMessages(html) {
  const starts = [...html.matchAll(/<div class="tgme_widget_message_wrap[^"]*"[^>]*>/g)].map(m => m.index);
  const rows = [];
  for (let i=0; i<starts.length; i++) {
    const block = html.slice(starts[i], starts[i+1] ?? html.length);
    const post = block.match(/data-post="[^"]*\/(\d+)"/)?.[1];
    const date = block.match(/<time[^>]*datetime="([^"]+)"/)?.[1];
    if (!post || !date) continue;
    const message = textByClass(block, "tgme_widget_message_text");
    const views = textByClass(block, "tgme_widget_message_views");
    const replyText = textByClass(block, "tgme_widget_message_replies");
    const reactionBlock = block.match(/<div class="[^"]*tgme_widget_message_reactions[^"]*"[^>]*>([\s\S]*?)<\/div>/i)?.[1] || "";
    const reactionCounts = [...reactionBlock.matchAll(/(?:<span[^>]*class="[^"]*count[^"]*"[^>]*>)\s*([\d.,kKmM]+)/g)].map(m => numeric(m[1]));
    const sentimentData = sentiment(message);
    const parsedDate = new Date(date);
    rows.push({
      id: Number(post),
      date: parsedDate.toISOString(),
      text: message,
      views: numeric(views),
      forwards: 0,
      replies: numeric(replyText),
      reactions: reactionCounts.reduce((a,b)=>a+b,0),
      has_media: /tgme_widget_message_photo|tgme_widget_message_video|tgme_widget_message_document/.test(block),
      word_count: (message.match(/[\p{L}\p{N}]+/gu) || []).length,
      hour: parsedDate.getUTCHours(),
      weekday: parsedDate.getUTCDay(),
      ...sentimentData,
    });
  }
  return rows;
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (request.method === "OPTIONS") return new Response(null, { headers: corsHeaders });
    if (url.pathname === "/health") return json({ status: "ok", runtime: "cloudflare-workers-js" });
    if (url.pathname !== "/analyze") return json({ error: "Not found" }, 404);
    if (request.method !== "GET" && request.method !== "POST") return json({ error: "Method not allowed" }, 405);

    const channelRaw = url.searchParams.get("channel") || "";
    const channel = channelRaw.trim().replace(/^@/, "").replace(/^https?:\/\/(www\.)?t\.me\//i, "").replace(/^s\//, "").split(/[/?#]/)[0];
    if (!/^[a-zA-Z0-9_]{4,}$/.test(channel)) return json({ error: "Введите username публичного канала" }, 400);

    const year = Number(url.searchParams.get("year")) || new Date().getUTCFullYear();
    const dateFrom = new Date(url.searchParams.get("date_from") || Date.UTC(year,0,1));
    const dateTo = new Date(url.searchParams.get("date_to") || Date.UTC(year,11,31,23,59,59));
    if (!Number.isFinite(dateFrom.getTime()) || !Number.isFinite(dateTo.getTime()) || dateFrom > dateTo) {
      return json({ error: "Некорректный период анализа" }, 400);
    }

    const maxPages = Math.min(40, Math.max(1, Number(url.searchParams.get("pages")) || 30));
    const collected = new Map();
    let before = null;
    let reachedStart = false;

    try {
      for (let page=0; page<maxPages && !reachedStart; page++) {
        const telegramUrl = new URL("https://t.me/s/" + channel);
        if (before) telegramUrl.searchParams.set("before", before);
        const response = await fetch(telegramUrl, {
          headers: { "User-Agent": "Mozilla/5.0 (compatible; TelegramChannelAnalytics/1.0)" },
          cf: { cacheTtl: 60, cacheEverything: true },
        });
        if (!response.ok) return json({ error: "Telegram вернул HTTP " + response.status + ". Проверьте username и публичность канала." }, 502);
        const html = await response.text();
        const batch = parseMessages(html);
        if (!batch.length) break;
        let oldest = Infinity;
        for (const row of batch) {
          const time = new Date(row.date).getTime();
          oldest = Math.min(oldest, row.id);
          if (time < dateFrom.getTime()) { reachedStart = true; continue; }
          if (time <= dateTo.getTime()) collected.set(row.id, row);
        }
        if (!oldest || oldest === Infinity || oldest === before) break;
        before = oldest;
        if (new Date(batch[batch.length-1].date).getTime() < dateFrom.getTime()) reachedStart = true;
      }
    } catch (error) {
      return json({ error: "Не удалось получить публичную страницу Telegram: " + error.message }, 502);
    }

    const data = [...collected.values()].sort((a,b)=>new Date(a.date)-new Date(b.date));
    return json({
      channel,
      count: data.length,
      pages_scanned: Math.min(maxPages, Math.ceil(data.length / 20) || 1),
      truncated: !reachedStart && data.length >= maxPages * 15,
      data,
      notice: "Данные собраны из публичной веб-версии Telegram. Часть метрик (например, пересылки) может быть недоступна.",
    });
  },
};
