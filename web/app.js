/* Telegram Wrapped — local analytics dashboard */
(() => {
  const $ = (id) => document.getElementById(id);
  const number = n => new Intl.NumberFormat('ru-RU').format(Math.round(Number(n)||0));
  const short = n => new Intl.NumberFormat('ru-RU',{notation:'compact',maximumFractionDigits:1}).format(Number(n)||0);
  const months = ['Январь','Февраль','Март','Апрель','Май','Июнь','Июль','Август','Сентябрь','Октябрь','Ноябрь','Декабрь'];
  const monthShort = ['Янв','Фев','Мар','Апр','Май','Июн','Июл','Авг','Сен','Окт','Ноя','Дек'];
  const dayNames = ['воскресенье','понедельник','вторник','среда','четверг','пятница','суббота'];
  const sentimentNames = {POSITIVE:'Позитив',NEUTRAL:'Нейтрально',NEGATIVE:'Негатив'};
  let allRows=[], charts={}, currentSort='views', page=0, selectedYear=2025, dataReady=false;
  const pageSize=8;
  const showToast=msg=>{const t=$('toast');t.textContent=msg;t.classList.add('show');setTimeout(()=>t.classList.remove('show'),2800)};
  $('themeToggle').onclick=()=>document.body.classList.toggle('dark');
  function normalize(x){
    const value=x.date??x.datetime??x.timestamp??x.created_at??x.message_date??'';
    const date=value instanceof Date?value:new Date(value);
    const raw=String(x.sentiment??x.label??'').toUpperCase();
    const sentiment=({POSITIVE:'POSITIVE',NEGATIVE:'NEGATIVE',NEUTRAL:'NEUTRAL',LABEL_2:'POSITIVE',LABEL_1:'NEUTRAL',LABEL_0:'NEGATIVE'})[raw]||'';
    const text=String(x.text??x.message??x.clean_text??'');
    return {id:x.id??x.message_id??'',date:Number.isNaN(date.getTime())?null:date,text,views:+(x.views??x.view_count??0)||0,forwards:+(x.forwards??x.forward_count??0)||0,replies:+(x.replies??x.reply_count??0)||0,reactions:+(typeof x.reactions==='number'?x.reactions:(x.reaction_count??0))||0,has_media:x.has_media===true||x.media===true,word_count:+(x.word_count??text.trim().split(/\s+/).filter(Boolean).length)||0,sentiment,confidence:+(x.confidence??0)||0,score:x.final_sentiment_score!=null?+x.final_sentiment_score:(x.model_score!=null?+x.model_score:null)};
  }
  function parseCSV(text){
    const rows=[];let row=[],cell='',quoted=false;
    for(let i=0;i<text.length;i++){const c=text[i];if(c==='"'&&quoted&&text[i+1]==='"'){cell+='"';i++}else if(c==='"')quoted=!quoted;else if((c===','||c===';')&&!quoted){row.push(cell);cell=''}else if((c==='\n'||c==='\r')&&!quoted){row.push(cell);if(row.some(v=>v!==''))rows.push(row);row=[];cell='';if(c==='\r'&&text[i+1]==='\n')i++}else cell+=c}
    row.push(cell);if(row.some(v=>v!==''))rows.push(row);if(!rows.length)return [];
    const headers=rows.shift().map(x=>x.trim().replace(/^\uFEFF/,''));
    return rows.map(r=>Object.fromEntries(headers.map((h,i)=>[h,r[i]??''])));
  }
  async function analyzeChannel(channel, year) {
    const apiBase = String(window.TELEGRAM_ANALYST_API_URL || '').replace(/\\/$/, '');
    if (!apiBase || apiBase.includes('YOUR-BACKEND-URL')) {
      showToast('Сначала настройте адрес backend API в web/config.js');
      $('channelHint').textContent='Frontend опубликован на GitHub Pages. Для получения данных нужен запущенный FastAPI backend.';
      return;
    }
    const normalizedChannel = channel.trim().replace(/^https?:\\/\\/(www\\.)?t\\.me\\//i, '').replace(/^@/, '').replace(/\\/$/, '');
    if (!/^[a-zA-Z0-9_]{4,}$/.test(normalizedChannel)) {
      showToast('Введите @username или публичную ссылку t.me');
      return;
    }
    const from = new Date(Date.UTC(year, 0, 1, 0, 0, 0)).toISOString();
    const to = new Date(Date.UTC(year, 11, 31, 23, 59, 59)).toISOString();
    const button=$('analyzeButton');button.disabled=true;button.classList.add('loading');
    button.innerHTML='Анализируем…';
    $('channelHint').textContent='Получаем публикации канала и рассчитываем показатели. Это может занять несколько минут.';
    try {
      const params=new URLSearchParams({channel:normalizedChannel,date_from:from,date_to:to,limit:'10000'});
      const response=await fetch(apiBase+'/analyze?'+params.toString(),{method:'POST',headers:{'Accept':'application/json'}});
      const payload=await response.json().catch(()=>({}));
      if(!response.ok) throw new Error(payload.detail || 'Ошибка API: HTTP '+response.status);
      const data=payload.data ?? payload.messages ?? [];
      if(!Array.isArray(data) || !data.length) throw new Error('За выбранный год публикаций не найдено');
      allRows=data.map(normalize).filter(x=>x.date);
      if(!allRows.length) throw new Error('API вернул данные без корректных дат');
      dataReady=true;selectedYear=year;
      $('yearSelect').innerHTML='<option value="'+year+'">'+year+'</option>';
      $('yearSelect').value=year;
      $('channelLabel').textContent='@'+normalizedChannel;
      $('channelAvatar').textContent=normalizedChannel[0].toUpperCase();
      $('shareBtn').disabled=false;$('downloadReport').disabled=false;
      render();
      $('channelHint').textContent='Готово: загружено '+number(allRows.length)+' публикаций.';
      document.querySelector('#activity').scrollIntoView({behavior:'smooth',block:'start'});
    } catch(error) {
      $('channelHint').textContent='Не удалось получить аналитику. '+error.message;
      showToast(error.message);
    } finally {
      button.disabled=false;button.classList.remove('loading');button.innerHTML='Получить аналитику <span>↗</span>';
    }
  }
  $('channelForm').addEventListener('submit',event=>{
    event.preventDefault();
    const channel=$('channelInput').value;
    const year=Number($('channelYear').value);
    analyzeChannel(channel,year);
  });
  $('yearSelect').addEventListener('change',e=>{selectedYear=+e.target.value;render()});
  const sum=(arr,key)=>arr.reduce((s,x)=>s+(Number(x[key])||0),0);
  const median=values=>{if(!values.length)return 0;const a=[...values].sort((x,y)=>x-y),m=Math.floor(a.length/2);return a.length%2?a[m]:(a[m-1]+a[m])/2};
  function render(){
    const rows=allRows.filter(r=>r.date.getFullYear()===selectedYear),n=rows.length;if(!n){showToast('Нет сообщений за выбранный год');return}
    const views=sum(rows,'views'),reactions=sum(rows,'reactions'),replies=sum(rows,'replies'),forwards=sum(rows,'forwards'),words=sum(rows,'word_count');
    const positive=rows.filter(x=>x.sentiment==='POSITIVE').length,neutral=rows.filter(x=>x.sentiment==='NEUTRAL').length,negative=rows.filter(x=>x.sentiment==='NEGATIVE').length,classified=positive+neutral+negative;
    const dates=rows.map(x=>x.date),first=new Date(Math.min(...dates)),last=new Date(Math.max(...dates));
    $('crumbYear').textContent=selectedYear;$('periodLabel').textContent=`${months[first.getMonth()].toLowerCase()} — ${months[last.getMonth()].toLowerCase()} ${selectedYear}`;
    $('totalMessages').textContent=short(n);$('totalViews').textContent=short(views);$('totalReactions').textContent=short(reactions);$('totalWords').textContent=short(words);
    $('viewsNote').textContent='~ '+short(views/n)+' на пост';$('reactionRate').textContent=(reactions/n).toFixed(1).replace('.',',')+' на пост';$('avgWords').textContent='~ '+Math.round(words/n)+' на сообщение';
    const monthly=Array(12).fill(0),hourly=Array(24).fill(0),weekday=Array(7).fill(0),monthlyMood=Array(12).fill(0),monthlyMoodN=Array(12).fill(0);
    rows.forEach(r=>{const m=r.date.getMonth();monthly[m]++;hourly[r.date.getHours()]++;weekday[r.date.getDay()]++;if(r.score!==null&&Number.isFinite(r.score)){monthlyMood[m]+=r.score;monthlyMoodN[m]++}});
    const peak=monthly.indexOf(Math.max(...monthly));$('peakMonth').textContent=months[peak];
    const peakHour=hourly.indexOf(Math.max(...hourly));$('hourInsight').textContent=`Чаще всего вы публиковали сообщения в ${String(peakHour).padStart(2,'0')}:00. Всего в этот час — ${number(hourly[peakHour])} сообщений.`;
    const peakDay=weekday.indexOf(Math.max(...weekday));$('weekdayInsight').textContent=`Самый активный день — ${dayNames[peakDay]}. На него пришлось ${number(weekday[peakDay])} сообщений.`;
    $('interactionsTotal').textContent=short(reactions+replies+forwards);$('legendReactions').textContent=number(reactions);$('legendReplies').textContent=number(replies);$('legendForwards').textContent=number(forwards);
    const totalI=reactions+replies+forwards||1;$('reactionBar').style.width=reactions/totalI*100+'%';$('replyBar').style.width=replies/totalI*100+'%';$('forwardBar').style.width=forwards/totalI*100+'%';
    $('avgViews').textContent=short(views/n);$('medianViews').textContent=number(median(rows.map(r=>r.views)));$('maxViews').textContent=number(Math.max(...rows.map(r=>r.views)));$('mediaCount').textContent=number(rows.filter(r=>r.has_media).length);
    $('positiveCount').textContent=number(positive);$('neutralCount').textContent=number(neutral);$('negativeCount').textContent=number(negative);$('sentimentPercent').textContent=classified?Math.round(positive/classified*100)+'%':'—';
    $('sentimentFoot').textContent=classified?`Модель определила тональность для ${number(classified)} сообщений. ${positive>=negative?'Позитивные формулировки встречались чаще негативных.':'Негативные формулировки встречались чаще позитивных.'}`:'В файле нет результатов классификации тональности.';
    const scores=rows.filter(r=>r.score!==null&&Number.isFinite(r.score)).map(r=>r.score),mood=scores.length?scores.reduce((a,b)=>a+b,0)/scores.length:null;
    $('moodScore').textContent=mood===null?'—':(mood>0?'+':'')+mood.toFixed(2);
    $('tableCount').textContent=number(n)+' СООБЩЕНИЙ';page=0;updateTable(rows);
    makeCharts(monthly,hourly,weekday,positive,neutral,negative,monthlyMood.map((v,i)=>monthlyMoodN[i]?v/monthlyMoodN[i]:null));
  }
  function baseOptions(){return{responsive:true,maintainAspectRatio:false,plugins:{legend:{display:false},tooltip:{backgroundColor:'#202027',padding:10,bodyFont:{family:'Manrope',size:10},displayColors:false}},scales:{x:{grid:{display:false},ticks:{color:'#aaa9a4',font:{family:'DM Mono',size:8},maxRotation:0}},y:{beginAtZero:true,grid:{color:'rgba(150,150,150,.13)',drawBorder:false},ticks:{color:'#aaa9a4',font:{family:'DM Mono',size:8},maxTicksLimit:5}}}}}
  function chart(id,config){if(charts[id])charts[id].destroy();const canvas=$(id);if(canvas&&window.Chart)charts[id]=new Chart(canvas,config)}
  function makeCharts(monthly,hourly,weekday,p,n,neg,moods){
    const grad=ctx=>{const g=ctx.createLinearGradient(0,0,0,230);g.addColorStop(0,'#8e72f0');g.addColorStop(1,'#c7bafa');return g};
    const maxMonth=Math.max(...monthly),monthColors=monthly.map(v=>v===maxMonth?'#8064ec':'#b8a8f4');
    chart('monthlyChart',{type:'bar',data:{labels:monthShort,datasets:[{data:monthly,backgroundColor:monthColors,borderRadius:5,borderSkipped:false,maxBarThickness:30}]},options:baseOptions()});
    chart('hourChart',{type:'bar',data:{labels:Array.from({length:24},(_,i)=>i),datasets:[{data:hourly,backgroundColor:'#a28cf1',borderRadius:3,maxBarThickness:9}]},options:{...baseOptions(),scales:{...baseOptions().scales,x:{...baseOptions().scales.x,ticks:{...baseOptions().scales.x.ticks,callback:(v,i)=>i%3===0?i+'ч':''}}}}});
    chart('weekdayChart',{type:'bar',data:{labels:['Вс','Пн','Вт','Ср','Чт','Пт','Сб'],datasets:[{data:weekday,backgroundColor:'#9b88ee',borderRadius:4,maxBarThickness:24}]},options:baseOptions()});
    chart('sentimentChart',{type:'doughnut',data:{labels:['Позитив','Нейтрально','Негатив'],datasets:[{data:[p,n,neg],backgroundColor:['#75c5a1','#c9c8ce','#e89587'],borderWidth:0,hoverOffset:4}]},options:{responsive:true,maintainAspectRatio:false,cutout:'78%',plugins:{legend:{display:false}}}});
    chart('moodChart',{type:'line',data:{labels:monthShort,datasets:[{data:moods,borderColor:'#8064ec',backgroundColor:'rgba(128,100,236,.10)',fill:true,tension:.35,spanGaps:true,pointRadius:3,pointBackgroundColor:'#8064ec'}]},options:{...baseOptions(),scales:{x:baseOptions().scales.x,y:{min:-1,max:1,grid:{color:'rgba(150,150,150,.13)'},ticks:{stepSize:.5,color:'#aaa9a4',font:{size:8}}}}}});
  }
  const escapeHtml=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  function updateTable(rows){
    const list=[...rows].sort((a,b)=>currentSort==='date'?b.date-a.date:(b[currentSort]||0)-(a[currentSort]||0));
    const totalPages=Math.max(1,Math.ceil(list.length/pageSize));page=Math.min(page,totalPages-1);const chunk=list.slice(page*pageSize,(page+1)*pageSize);
    $('messagesTable').innerHTML=chunk.map(r=>`<tr><td title="${escapeHtml(r.text)}">${escapeHtml(r.text||'Медиа / без текста').slice(0,115)||'Медиа / без текста'}</td><td>${r.date.toLocaleDateString('ru-RU')}</td><td>${number(r.views)}</td><td>${number(r.reactions)}</td><td>${r.sentiment?'<span class="sentiment-pill '+r.sentiment+'">'+sentimentNames[r.sentiment]+'</span>':'—'}</td></tr>`).join('')||'<tr><td colspan="5" class="empty-cell">Нет сообщений</td></tr>';
    $('tablePageInfo').textContent=`Страница ${page+1} из ${totalPages}`;$('prevPage').disabled=page===0;$('nextPage').disabled=page>=totalPages-1;
  }
  $('prevPage').onclick=()=>{page--;updateTable(allRows.filter(r=>r.date.getFullYear()===selectedYear))};
  $('nextPage').onclick=()=>{page++;updateTable(allRows.filter(r=>r.date.getFullYear()===selectedYear))};
  document.querySelectorAll('.filter-tab').forEach(b=>b.onclick=()=>{document.querySelectorAll('.filter-tab').forEach(x=>x.classList.remove('active'));b.classList.add('active');currentSort=b.dataset.sort;page=0;updateTable(allRows.filter(r=>r.date.getFullYear()===selectedYear))});
  function download(blob,name){const a=document.createElement('a'),url=URL.createObjectURL(blob);a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)}
  $('exportCsv').onclick=()=>{const rows=allRows.filter(r=>r.date.getFullYear()===selectedYear),keys=['id','date','text','views','forwards','replies','reactions','sentiment','confidence','score'],csv=[keys.join(';'),...rows.map(r=>keys.map(k=>'"'+String(k==='date'?r.date.toISOString():r[k]??'').replace(/"/g,'""')+'"').join(';'))].join('\n');download(new Blob(['\uFEFF'+csv],{type:'text/csv;charset=utf-8'}),`telegram-${selectedYear}.csv`)};
  $('downloadReport').onclick=()=>{if(!dataReady){showToast('Сначала загрузите файл с данными');return}const rows=allRows.filter(r=>r.date.getFullYear()===selectedYear),summary={year:selectedYear,messages:rows.length,views:sum(rows,'views'),reactions:sum(rows,'reactions'),forwards:sum(rows,'forwards'),replies:sum(rows,'replies'),words:sum(rows,'word_count'),sentiment:{positive:rows.filter(r=>r.sentiment==='POSITIVE').length,neutral:rows.filter(r=>r.sentiment==='NEUTRAL').length,negative:rows.filter(r=>r.sentiment==='NEGATIVE').length}};download(new Blob([JSON.stringify(summary,null,2)],{type:'application/json'}),`telegram-wrapped-${selectedYear}.json`)};
  $('shareBtn').onclick=async()=>{const text=`Мой Telegram Wrapped ${selectedYear}: ${$('totalMessages').textContent} сообщений, ${$('totalViews').textContent} просмотров и ${$('totalReactions').textContent} реакций. Мой год в сообщениях.`;if(navigator.share){try{await navigator.share({title:'Мой Telegram Wrapped',text,url:location.href})}catch(e){}}else if(navigator.clipboard){await navigator.clipboard.writeText(text);showToast('Итоги скопированы в буфер обмена')}else showToast('Поделиться можно через меню браузера')};
  function demo(){
    const year=selectedYear,arr=[];const start=new Date(year,0,1);
    for(let i=0;i<420;i++){const d=new Date(start);d.setDate(1+Math.floor(Math.random()*365));d.setHours(Math.floor(Math.random()*24),Math.floor(Math.random()*60));const p=Math.random();arr.push(normalize({id:i+1,date:d.toISOString(),text:['Сегодня отличный день. Делюсь новостями и мыслями.','Небольшое наблюдение: иногда простые вещи важнее всего.','Что думаете об этом? Очень интересно узнать ваше мнение.','Наконец-то получилось! Спасибо всем за поддержку.','Планы на неделю и немного полезных ссылок.'][Math.floor(Math.random()*5)],views:Math.floor(150+Math.random()*8000),forwards:Math.floor(Math.random()*25),replies:Math.floor(Math.random()*18),reactions:Math.floor(Math.random()*140),has_media:Math.random()>.7,word_count:5+Math.floor(Math.random()*45),sentiment:p>.68?'POSITIVE':p>.24?'NEUTRAL':'NEGATIVE',final_sentiment_score:p>.68?.5+Math.random()*.5:p>.24?Math.random()*.15-.075:-.5-Math.random()*.5}))}
    allRows=arr;dataReady=true;selectedYear=year;$('yearSelect').innerHTML=`<option value="${year}">${year}</option>`;$('channelLabel').textContent='@your_telegram_channel';$('channelAvatar').textContent='@';$('welcomeModal').classList.add('hidden');render();showToast('Демо-данные загружены');
  }
  $('loadDemo').onclick=demo;
  $('yearSelect').innerHTML='<option value="2025">2025</option>';
  document.querySelectorAll('.nav-link').forEach(a=>a.addEventListener('click',()=>{document.querySelectorAll('.nav-link').forEach(x=>x.classList.remove('active'));a.classList.add('active')}));
  $('welcomeModal').classList.remove('hidden');
})();