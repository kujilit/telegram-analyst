/* Telegram Wrapped — local analytics dashboard */
(() => {
  const $ = (id) => document.getElementById(id);
  const number = (n) => new Intl.NumberFormat('ru-RU').format(Math.round(Number(n)||0));
  const short = (n) => Intl.NumberFormat('ru-RU',{notation:'compact',maximumFractionDigits:1}).format(Number(n)||0);
  const months = ['Январь','Февраль','Март','Апрель','Май','Июнь','Июль','Август','Сентябрь','Октябрь','Ноябрь','Декабрь'];
  const monthShort = ['Янв','Фев','Мар','Апр','Май','Июн','Июл','Авг','Сен','Окт','Ноя','Дек'];
  const days = ['Вс','Пн','Вт','Ср','Чт','Пт','Сб'];
  const labels = {POSITIVE:'Позитив',NEUTRAL:'Нейтрально',NEGATIVE:'Негатив'};
  let rawRows = [], allRows = [], charts = {}, currentSort = 'views', page = 0, selectedYear = 2025, dataReady = false;
  const pageSize = 8;
  const chartColors = {purple:'#8064ec',blue:'#8da9ed',green:'#80c8a9',orange:'#f4a36f',gray:'#c9c8ce',red:'#e89587'};
  const showToast = (msg) => {const t=$('toast');t.textContent=msg;t.classList.add('show');setTimeout(()=>t.classList.remove('show'),2800)};
  const openFile = () => $('fileInput').click();
  $('sideUpload').onclick = openFile; $('topUpload').onclick = openFile; $('browseFile').onclick = openFile;
  $('closeModal').onclick = () => $('welcomeModal').classList.add('hidden');
  $('themeToggle').onclick = () => document.body.classList.toggle('dark');
  $('fileInput').addEventListener('change', async e => {const f=e.target.files[0];if(f) await importFile(f);e.target.value='';});
  const dz=$('dropzone');
  ['dragenter','dragover'].forEach(ev=>dz.addEventListener(ev,e=>{e.preventDefault();dz.classList.add('dragover')}));
  ['dragleave','drop'].forEach(ev=>dz.addEventListener(ev,e=>{e.preventDefault();dz.classList.remove('dragover')}));
  dz.addEventListener('drop',e=>{const f=e.dataTransfer.files[0];if(f)importFile(f)});
  const normalize = (x) => {
    const d = x.date ?? x.datetime ?? x.timestamp ?? x.created_at ?? x.message_date ?? '';
    const date = d instanceof Date ? d : new Date(d);
    const sentiment = String(x.sentiment ?? x.label ?? '').toUpperCase();
    const s = ({POSITIVE:'POSITIVE',NEGATIVE:'NEGATIVE',NEUTRAL:'NEUTRAL',LABEL_2:'POSITIVE',LABEL_1:'NEUTRAL',LABEL_0:'NEGATIVE'})[sentiment] || '';
    return {id:x.id ?? x.message_id ?? '',date:Number.isNaN(date.getTime())?null:date,text:String(x.text ?? x.message ?? x.clean_text ?? ''),views:+(x.views ?? x.view_count ?? 0)||0,forwards:+(x.forwards ?? x.forward_count ?? 0)||0,replies:+(x.replies ?? x.reply_count ?? 0)||0,reactions:+(x.reactions ?? x.reaction_count ?? 0)||0,has_media:Boolean(x.has_media ?? x.media ?? false),word_count:+(x.word_count ?? String(x.text??'').trim().split(/\s+/).filter(Boolean).length)||0,sentiment:s,confidence:+(x.confidence??0)||0,score:x.final_sentiment_score!=null?+x.final_sentiment_score:(x.model_score!=null?+x.model_score:null)};
  };
  function parseCSV(text){
    const lines=[];let row=[],cell='',quoted=false;
    for(let i=0;i<text.length;i++){const c=text[i];if(c==='"'&&quoted&&text[i+1]==='"'){cell+='"';i++}else if(c==='"'){quoted=!quoted}else if(c===','&&!quoted||c===';'&&!quoted){row.push(cell);cell=''}else if((c==='\n'||c==='\r')&&!quoted){row.push(cell);if(row.some(v=>v!==''))lines.push(row);row=[];cell='';if(c==='\r'&&text[i+1]==='\n')i++}else cell+=c}
    row.push(cell);if(row.some(v=>v!==''))lines.push(row);
    if(!lines.length)return [];
    const headers=lines.shift().map(x=>x.trim().replace(/^\uFEFF/,''));
    return lines.map(r=>Object.fromEntries(headers.map((h,i)=>[h,r[i]??''])));
  }
  async function importFile(file){
    if(file.size>50*1024*1024){showToast('Файл превышает лимит 50 МБ');return}
    try{const content=await file.text();let data;if(file.name.toLowerCase().endsWith('.csv'))data=parseCSV(content);else{const parsed=JSON.parse(content);data=Array.isArray(parsed)?parsed:(parsed.data??parsed.messages??parsed.results??parsed.items??[]);if(!Array.isArray(data))throw new Error('В JSON не найден массив сообщений')}
      if(!data.length)throw new Error('В файле нет сообщений');
      rawRows=data.map(normalize).filter(x=>x.date);
      if(!rawRows.length)throw new Error('Не найдена корректная колонка даты (date)');
      allRows=rawRows;dataReady=true;
      const years=[...new Set(allRows.map(r=>r.date.getFullYear()))].sort((a,b)=>b-a);
      $('yearSelect').innerHTML=years.map(y=>`<option value="${y}">${y}</option>`).join('');
      selectedYear=years[0];$('yearSelect').value=selectedYear;
      $('welcomeModal').classList.add('hidden');$('channelLabel').textContent=file.name;$('channelAvatar').textContent=file.name[0].toUpperCase();
      render();showToast(`Загружено сообщений: ${number(rawRows.length)}`);
    }catch(err){showToast('Ошибка импорта: '+err.message)}
  }
  $('yearSelect').addEventListener('change',e=>{selectedYear=+e.target.value;render()});
  const sum=(arr,key)=>arr.reduce((s,x)=>s+(Number(x[key])||0),0);
  const median=(values)=>{if(!values.length)return 0;const a=[...values].sort((x,y)=>x-y),m=Math.floor(a.length/2);return a.length%2?a[m]:(a[m-1]+a[m])/2};
  function render(){
    const rows=allRows.filter(r=>r.date.getFullYear()===selectedYear);const n=rows.length;if(!n){showToast('Нет сообщений за выбранный год');return}
    const views=sum(rows,'views'),reactions=sum(rows,'reactions'),replies=sum(rows,'replies'),forwards=sum(rows,'forwards'),words=sum(rows,'word_count');
    const avgViews=views/n,positive=rows.filter(x=>x.sentiment==='POSITIVE').length,neutral=rows.filter(x=>x.sentiment==='NEUTRAL').length,negative=rows.filter(x=>x.sentiment==='NEGATIVE').length,classified=positive+neutral+negative;
    const dates=rows.map(x=>x.date),first=new Date(Math.min(...dates)),last=new Date(Math.max(...dates));
    $('crumbYear').textContent=selectedYear;$('periodLabel').textContent=`${months[first.getMonth()].toLowerCase()} — ${months[last.getMonth()].toLowerCase()} ${selectedYear}`;
    $('totalMessages').textContent=short(n);$('totalViews').textContent=short(views);$('totalReactions').textContent=short(reactions);$('totalWords').textContent=short(words);
    $('viewsNote').textContent='~ '+short(avgViews)+' на пост';$('reactionRate').textContent=(reactions/n).toFixed(1).replace('.',',')+' на пост';$('avgWords').textContent='~ '+Math.round(words/n)+' на сообщение';
    const monthly=Array(12).fill(0),hourly=Array(24).fill(0),weekday=Array(7).fill(0),monthlyMood=Array(12).fill(0),monthlyMoodN=Array(12).fill(0);
    rows.forEach(r=>{monthly[r.date.getMonth()]++;hourly[r.date.getHours()]++;weekday[r.date.getDay()]++;if(r.score!==null){monthlyMood[r.date.getMonth()]+=r.score;monthlyMoodN[r.date.getMonth()]++}});
    const peak=monthly.indexOf(Math.max(...monthly));$('peakMonth').textContent=months[peak];
    const peakHour=hourly.indexOf(Math.max(...hourly));$('hourInsight').textContent=`Чаще всего вы публиковали сообщения в ${String(peakHour).padStart(2,'0')}:00. Всего в этот час — ${number(hourly[peakHour])} сообщений.`;
    const peakDay=weekday.indexOf(Math.max(...weekday));$('weekdayInsight').textContent=`Самый активный день — ${['воскресенье','понедельник','вторник','среда','четверг','пятница','суббота'][peakDay]}. На него пришлось ${number(weekday[peakDay])} сообщений.`;
    $('interactionsTotal').textContent=short(reactions+replies+forwards);$('legendReactions').textContent=number(reactions);$('legendReplies').textContent=number(replies);$('legendForwards').textContent=number(forwards);
    const totalI=reactions+replies+forwards||1;$('reactionBar').style.width=(reactions/totalI*100)+'%';$('replyBar').style.width=(replies/totalI*100)+'%';$('forwardBar').style.width=(forwards/totalI*100)+'%';
    $('avgViews').textContent=short(avgViews);$('medianViews').textContent=number(median(rows.map(r=>r.views)));$('maxViews').textContent=number(Math.max(...rows.map(r=>r.views)));$('mediaCount').textContent=number(rows.filter(r=>r.has_media).length);
    $('positiveCount').textContent=number(positive);$('neutralCount').textContent=number(neutral);$('negativeCount').textContent=number(negative);$('sentimentPercent').textContent=classified?Math.round(positive/classified*100)+'%':'—';
    $('sentimentFoot').textContent=classified?(`Модель определила тональность для ${number(classified)} сообщений. ${positive>=negative?'Позитивные формулировки встречались чаще негативных.':'Негативные формулировки встречались чаще позитивных.'}`):'В файле нет результатов классификации тональности.';
    const scores=rows.filter(r=>r.score!==null).map(r=>r.score),mood=scores.length?scores.reduce((a,b)=>a+b,0)/scores.length:null;$('moodScore').textContent=mood===null?'—':(mood>0?'+':'')+mood.toFixed(2);
    $('tableCount').textContent=number(n)+' СООБЩЕНИЙ';page=0;updateTable(rows);
    makeCharts(monthly,hourly,weekday,positive,neutral,negative,monthlyMood.map((v,i)=>monthlyMoodN[i]?v/monthlyMoodN[i]:null));
  }
  function chart(id,config){if(charts[id])charts[id].destroy();const ctx=$(id);if(!ctx||!window.Chart)return;charts[id]=new Chart(ctx,config)}
  function baseOptions(){return{responsive:true,maintainAspectRatio:false,plugins:{legend:{display:false},tooltip:{backgroundColor:'#202027',padding:10,titleFont:{family:'Manrope'},bodyFont:{family:'Manrope',size:10},displayColors:false}},scales:{x:{grid:{display:false},ticks:{color:'#aaa9a4',font:{family:'DM Mono',size:8},maxRotation:0}},y:{beginAtZero:true,grid:{color:'rgba(150,150,150,.13)',drawBorder:false},ticks:{color:'#aaa9a4',font:{family:'DM Mono',size:8},maxTicksLimit:5}}}}}
  function makeCharts(monthly,hourly,weekday,p,n,neg,moods){
    const barGrad=(ctx)=>{const g=ctx.createLinearGradient(0,0,0,230);g.addColorStop(0,'#8e72f0');g.addColorStop(1,'#c7bafa');return g};
    chart('monthlyChart',{type:'bar',data:{labels:monthShort,datasets:[{data:monthly,backgroundColor:c=>c.dataIndex===Math.max(...monthly.map((v,i)=>({v,i})),x=>x.v).i?'#8064ec':barGrad(c.chart.ctx),borderRadius:5,borderSkipped:false,maxBarThickness:30}]},options:{...baseOptions(),scales:{...baseOptions().scales,y:{...baseOptions().scales.y,ticks:{...baseOptions().scales.y.ticks,precision:0}}}}});
    chart('hourChart',{type:'bar',data:{labels:Array.from({length:24},(_,i)=>i),datasets:[{data:hourly,backgroundColor:'#a28cf1',borderRadius:3,maxBarThickness:9}]},options:{...baseOptions(),scales:{...baseOptions().scales,x:{...baseOptions().scales.x,ticks:{...baseOptions().scales.x.ticks,callback:(v,i)=>i%3===0?i+'ч':''}}}}});
    chart('weekdayChart',{type:'bar',data:{labels:['Вс','Пн','Вт','Ср','Чт','Пт','Сб'],datasets:[{data:weekday,backgroundColor:'#9b88ee',borderRadius:4,maxBarThickness:24}]},options:{...baseOptions(),scales:{...baseOptions().scales,y:{...baseOptions().scales.y,ticks:{...baseOptions().scales.y.ticks,precision:0}}}}});
    chart('sentimentChart',{type:'doughnut',data:{labels:['Позитив','Нейтрально','Негатив'],datasets:[{data:[p,n,neg],backgroundColor:['#75c5a1','#c9c8ce','#e89587'],borderWidth:0,hoverOffset:4}]},options:{responsive:true,maintainAspectRatio:false,cutout:'78%',plugins:{legend:{display:false},tooltip:{enabled:true}}}});
    chart('moodChart',{type:'line',data:{labels:monthShort,datasets:[{data:moods,borderColor:'#8064ec',backgroundColor:'rgba(128,100,236,.10)',fill:true,tension:.35,spanGaps:true,pointRadius:3,pointBackgroundColor:'#8064ec'}]},options:{...baseOptions(),scales:{x:baseOptions().scales.x,y:{min:-1,max:1,grid:{color:'rgba(150,150,150,.13)'},ticks:{stepSize:.5,color:'#aaa9a4',font:{size:8}}}}}});
  }
  function updateTable(rows){
    let list=[...rows];list.sort((a,b)=>currentSort==='date'?b.date-a.date:(b[currentSort]||0)-(a[currentSort]||0));
    const totalPages=Math.max(1,Math.ceil(list.length/pageSize));page=Math.min(page,totalPages-1);const chunk=list.slice(page*pageSize,(page+1)*pageSize);
    $('messagesTable').innerHTML=chunk.map(r=>`<tr><td title="${escapeHtml(r.text)}">${escapeHtml(r.text||'Медиа / без текста').slice(0,115)||'Медиа / без текста'}</td><td>${r.date.toLocaleDateString('ru-RU')}</td><td>${number(r.views)}</td><td>${number(r.reactions)}</td><td>${r.sentiment?'<span class="sentiment-pill '+r.sentiment+'">'+labels[r.sentiment]+'</span>':'—'}</td></tr>`).join('')||'<tr><td colspan="5" class="empty-cell">Нет сообщений</td></tr>';
    $('tablePageInfo').textContent=`Страница ${page+1} из ${totalPages}`;$('prevPage').disabled=page===0;$('nextPage').disabled=page>=totalPages-1;
  }
  const escapeHtml=(s)=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  $('prevPage').onclick=()=>{page--;updateTable(allRows.filter(r=>r.date.getFullYear()===selectedYear))};$('nextPage').onclick=()=>{page++;updateTable(allRows.filter(r=>r.date.getFullYear()===selectedYear))};
  document.querySelectorAll('.filter-tab').forEach(b=>b.onclick=()=>{document.querySelectorAll('.filter-tab').forEach(x=>x.classList.remove('active'));b.classList.add('active');currentSort=b.dataset.sort;page=0;updateTable(allRows.filter(r=>r.date.getFullYear()===selectedYear))});
  $('exportCsv').onclick=()=>{const rows=allRows.filter(r=>r.date.getFullYear()===selectedYear);const head=['id','date','text','views','forwards','replies','reactions','sentiment','confidence','score'];const csv=[head.join(';'),...rows.map(r=>head.map(k=>'"'+String(k==='date'?r.date.toISOString():r[k]??'').replace(/"/g,'""')+'"').join(';'))].join('\n');download(new Blob(['\uFEFF'+csv],{type:'text/csv;charset=utf-8'}),`telegram-${selectedYear}.csv`)};
  function download(blob,name){const a=document.createElement('a'),url=URL.createObjectURL(blob);a.href=url;a.download=name;a.click();URL.revokeObjectURL(url)}
  $('downloadReport').onclick=()=>{if(!dataReady){showToast('Сначала загрузите файл с данными');return}const rows=allRows.filter(r=>r.date.getFullYear()===selectedYear);const summary={year:selectedYear,messages:rows.length,views:sum(rows,'views'),reactions:sum(rows,'reactions'),forwards:sum(rows,'forwards'),replies:sum(rows,'replies'),words:sum(rows,'word_count'),sentiment:{positive:rows.filter(r=>r.sentiment==='POSITIVE').length,neutral:rows.filter(r=>r.sentiment==='NEUTRAL').length,negative:rows.filter(r=>r.sentiment==='NEGATIVE').length}};download(new Blob([JSON.stringify(summary,null,2)],{type:'application/json'}),`telegram-wrapped-${selectedYear}.json`)};
  $('shareBtn').onclick=async()=>{const txt=`Мой Telegram Wrapped ${selectedYear}: ${$('totalMessages').textContent} сообщений, ${$('totalViews').textContent} просмотров и ${$('totalReactions').textContent} реакций. Мой год в сообщениях.`;if(navigator.share){try{await navigator.share({title:'Мой Telegram Wrapped',text:txt,url:location.href})}catch(e){}}else if(navigator.clipboard){await navigator.clipboard.writeText(txt);showToast('Итоги скопированы в буфер обмена')}else showToast('Поделиться можно через меню браузера')};
  function demo(){
    const arr=[];const start=new Date(selectedYear,0,1);for(let i=0;i<420;i++){const d=new Date(start);d.setDate(1+Math.floor(Math.random()*365));d.setHours(Math.floor(Math.random()*24),Math.floor(Math.random()*60));const pos=Math.random();arr.push(normalize({id:i+1,date:d.toISOString(),text:['Сегодня отличный день. Делюсь новостями и мыслями.','Небольшое наблюдение: иногда простые вещи важнее всего.','Что думаете об этом? Очень интересно узнать ваше мнение.','Наконец-то получилось! Спасибо всем за поддержку.','Планы на неделю и немного полезных ссылок.'][Math.floor(Math.random()*5)],views:Math.floor(150+Math.random()*8000),forwards:Math.floor(Math.random()*25),replies:Math.floor(Math.random()*18),reactions:Math.floor(Math.random()*140),has_media:Math.random()>.7,word_count:5+Math.floor(Math.random()*45),sentiment:pos>.68?'POSITIVE':pos>.24?'NEUTRAL':'NEGATIVE',final_sentiment_score:pos>.68?.5+Math.random()*.5:pos>.24?Math.random()*.15-.075:-.5-Math.random()*.5}))}allRows=arr;rawRows=arr;dataReady=true;selectedYear=start.getFullYear();$('yearSelect').innerHTML=`<option value="${selectedYear}">${selectedYear}</option>`;$('channelLabel').textContent='@your_telegram_channel';$('channelAvatar').textContent='@';$('welcomeModal').classList.add('hidden');render();showToast('Демо-данные загружены')};
  $('loadDemo').onclick=demo;
  $('yearSelect').innerHTML='<option value="2025">2025</option>';document.querySelectorAll('.nav-link').forEach(a=>a.addEventListener('click',()=>{document.querySelectorAll('.nav-link').forEach(x=>x.classList.remove('active'));a.classList.add('active')}));
  // Start with a useful empty state and the import prompt.
  $('welcomeModal').classList.remove('hidden');
})();