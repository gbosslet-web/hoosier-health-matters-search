const $ = id => document.getElementById(id);
function el(tag, text, cls) {
  const node = document.createElement(tag);
  if (text) node.textContent = text;
  if (cls) node.className = cls;
  return node;
}
const audio = document.querySelector('audio');
let archive = [], threads = [], expanded = false, busy = false;
const date = ep => ep.published ? new Date(ep.published+'T12:00:00').toLocaleDateString('en-US',{month:'short',day:'numeric',year:'numeric'}) : '';
const code = ep => [ep.season && 'S'+ep.season, ep.episode_number && 'E'+ep.episode_number].filter(Boolean).join(' ');
const info = ep => [code(ep), date(ep)].filter(Boolean).join(' · ');
const safe = url => /^https?:\/\//i.test(url||'');
function link(ep, text) {
  const a = el('a',text);
  if (safe(ep.episode_url)) {
    a.href=ep.episode_url;
    a.target='_blank';
    a.rel='noopener noreferrer';
  }
  return a;
}
function copy(ep) {
  const b=el('button','Copy citation');
  b.onclick=async()=>{
    const citation=['Hoosier Health Matters',info(ep),ep.title,ep.episode_url].filter(Boolean).join(' — ');
    try {
      await navigator.clipboard.writeText(citation);
      b.textContent='Copied ✓';
      setTimeout(()=>b.textContent='Copy citation',2000);
    } catch { window.prompt('Copy this citation',citation); }
  };
  return b;
}
function episode(ep) {
  const row=el('article'), body=el('div'), play=el('button','▶','play');
  play.setAttribute('aria-label','Play '+ep.title);
  play.disabled=!safe(ep.audio_url);
  play.onclick=async()=>{
    $('player').hidden=false;
    $('playing').textContent='Playing '+(code(ep)||date(ep));
    audio.src=ep.audio_url;
    try { await audio.play(); } catch { $('playing').textContent='Open episode to listen'; }
  };
  const title=link(ep,ep.title);
  title.className='title';
  body.append(el('div',[info(ep),ep.duration_seconds && Math.round(ep.duration_seconds/60)+' min',ep.transcript?'Transcript':'Show notes'].filter(Boolean).join(' · '),'meta'),title);
  row.append(play,body,copy(ep));
  return row;
}
$('close').onclick=()=>{audio.pause();$('player').hidden=true;};
function renderList() {
  const term=$('filter').value.toLowerCase(), season=$('season').value;
  const rows=expanded ? archive.filter(e=>(!season||String(e.season)===season) && (e.title+' '+code(e)+' '+e.published).toLowerCase().includes(term)) : archive.slice(0,3);
  $('filters').hidden=!expanded;
  $('all').textContent=expanded?'Show recent':'View all '+(archive.length||'')+' →';
  $('heading').textContent=expanded?'All episodes':'Recent episodes';
  $('list').replaceChildren(...rows.map(episode));
  if(!rows.length) $('list').textContent=archive.length?'No episodes match these filters.':'Loading the archive…';
}
$('all').onclick=()=>{expanded=!expanded;renderList();};
$('browse').onclick=()=>{expanded=true;renderList();};
$('filter').oninput=$('season').onchange=renderList;
async function refresh(){
  try {
    const response=await fetch('/api/archive');
    const data=await response.json();
    archive=data.episodes;
    const season=$('season').value;
    $('season').replaceChildren(new Option('All seasons',''),...[...new Set(archive.map(e=>e.season).filter(Boolean))].map(s=>new Option('Season '+s,s)));
    $('season').value=season;
    $('submit').disabled=busy||!archive.length;
    $('coverage').textContent=archive.length?archive.filter(e=>e.transcript).length+' of '+archive.length+' episodes have transcripts · Show notes cover the rest':(data.failed?'Archive unavailable. Retrying…':'Preparing the archive…');
    $('sync').textContent=data.synced?'Last synced '+new Date(data.synced).toLocaleString()+(data.failed?' · Refresh delayed':''):'';
    renderList();
  } catch { $('sync').textContent='Unable to refresh. Retrying…'; }
  setTimeout(refresh,archive.length?60000:8000);
}
function answer(q,data){
  const card=el('div',null,'answer');
  const dates=data.sources.length>0 && data.sources.every(s=>s.source==='summary');
  const summary=dates ? (data.sources.length===1?'One appearance listed in the show notes.':data.sources.length+' appearances listed in the show notes.') : data.answer;
  card.append(el('div','Your question','label'),el('h3',q),el('p',summary));
  data.sources.forEach((ep,i)=>{
    const label=ep.source==='summary'?'Show notes':'Transcript';
    const item=el('details');
    item.append(el('summary','['+(i+1)+'] '+label+' · '+info(ep)),el('p',ep.chunk_text));
    const group=el('div',null,'source');
    group.append(item,link(ep,ep.title+' ↗'),copy(ep));
    card.append(group);
    if(i===0 && data.answer.includes('closest transcript passage')) item.open=true;
  });
  if(data.episodes.length && !dates){
    const matches=el('details');
    matches.open=!data.sources.length;
    matches.append(el('summary','Matched episodes ('+data.episodes.length+')'),...data.episodes.map(episode));
    card.append(matches);
  }
  $('conversation').append(card);
  $('results').hidden=false;
  document.body.classList.add('active');
  $('results').append($('search'),$('status'));
  $('question').placeholder='Ask a follow-up…';
  if(threads.length===1) window.scrollTo(0,0);
  else card.scrollIntoView({block:'start'});
}
$('search').onsubmit=async e=>{
  e.preventDefault();
  const q=$('question').value.trim();
  if(!q||$('submit').disabled)return;
  busy=true;
  $('submit').disabled=true;
  $('status').textContent='Searching the archive…';
  $('clear').disabled=true;
  try {
    const res=await fetch('/api/ask',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question:q,previous:threads.slice(-2).join(' ')})});
    const data=await res.json();
    if(!res.ok){$('status').textContent=data.error;return;}
    threads.push(q);
    $('status').textContent='';
    $('question').value='';
    answer(q,data);
  } catch { $('status').textContent='Search failed. Please try again.'; }
  finally { busy=false; $('submit').disabled=false;$('clear').disabled=false; }
};
$('clear').onclick=()=>{
  threads=[];
  document.body.classList.remove('active');
  $('suggestions').before($('search'));
  $('suggestions').after($('status'));
  $('conversation').replaceChildren();
  $('results').hidden=true;
  $('question').value=$('status').textContent='';
  $('question').placeholder='What would you like to know?';
  window.scrollTo(0,0);
  $('question').focus();
};
for(const b of $('suggestions').children)b.onclick=()=>{$('question').value=b.textContent;$('search').requestSubmit();};
for(const h of [4,7,12,5,10,19,26,13,6,17,35,24,12,20,30,14,7,12,20,13,5,9,4]){
  const bar=el('i');bar.style.height=h+'px';$('wave').append(bar);
}
$('suggestions').after($('coverage'));
$('submit').disabled=true;
renderList();
refresh();
