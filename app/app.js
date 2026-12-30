const $ = s=>document.querySelector(s)
const main=$('main'), dialog=$('dialog')
const esc = s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;')
const pages={path:'Learning path',python:'Python labs',flask:'Playground',folder:'Projects',library:'Resources',bookmark:'Bookmarks',notes:'My notes',chart:'My progress'}
const key='onestop.learning.v1'+(identity.user?'.'+identity.user.id:'')
const state={done:[],saved:[],notes:{},drafts:{},days:[],...JSON.parse(localStorage.getItem(key)||'{}')}
const save=()=>localStorage.setItem(key,JSON.stringify(state))
const pad=i=>String(i+1).padStart(2,'0')
const pct=()=>Math.round(100*state.done.length/lessons.length)
const next=()=>lessons.findIndex((_,i)=>!state.done.includes(i))
const dateKey=d=>d.toDateString()
function streak(){
 let n=0,d=new Date()
 if(!state.days.includes(dateKey(d))) d.setDate(d.getDate()-1)
 while(state.days.includes(dateKey(d))){ n++;d.setDate(d.getDate()-1) }
 return n
}
let opened=new Set([lessons[next()]?.group||modules[0]]), current, page, cancelRun
function nav(){
 const links=names=>names.map(k=>`<a href="#${k}" class="${page===k?'active':''}">${icon(k)}${pages[k]}</a>`).join('')
 $('aside').innerHTML=`<a class="logo" href="#path"><svg width="34" height="36" viewBox="0 0 34 36" fill="none"><path d="M17 2 33 11 17 20 1 11Z" fill="#7955fa"/><path d="m1 16 16 9 16-9v6l-16 9-16-9Z" fill="#5334d7"/></svg>OneStop <span>AI</span></a>
 <nav><small>Learn</small>${links(['path','python','flask','folder','library'])}<small>Personal</small>${links(['bookmark','notes','chart','account'])}${identity.user?.admin?links(['admin']):''}</nav>
 <div class="bottom"><a class="progress" href="#chart"><b>Course progress</b><strong>${pct()}%</strong><progress max="100" value="${pct()}"></progress>${state.done.length} of ${lessons.length} lessons completed</a>
 <a href="#account" class="profile"><i>${icon('cap',22)}</i><div><b>${identity.user?.admin?'Admin':'Student'}</b><span>${esc(identity.user?.email||'Local profile')}</span></div>${icon('right',16)}</a></div>`
 $('header').innerHTML=`<button aria-label="Toggle sidebar" onclick="toggleMenu()">${icon('panel')}</button><span class="divider"></span><b>${pages[page]}</b>
 <button class="search" onclick="search()">${icon('search',17)}<span>Search lessons...</span><kbd>Ctrl K</kbd></button>
 <a href="#chart" class="streak" title="Consecutive days with completed lessons">${icon('flame')} ${streak()} day${streak()===1?'':'s'}</a>`
}
function toggleMenu(){document.body.classList.toggle(innerWidth<=850?'menu':'collapsed')}
$('#shade').onclick=toggleMenu
function tile(x){return `<i class="${x.color}">${icon(x.icon,24)}</i>`}
function mark(i){
 const saved=state.saved.includes(i)
 return `<button class="mark ${saved?'saved':''}" aria-label="${saved?'Remove bookmark':'Bookmark'} ${lessons[i].title}" aria-pressed="${saved}" onclick="bookmark(${i},this)">${icon('bookmark',18)}</button>`
}
function bookmark(i,button){
 state.saved=state.saved.includes(i)?state.saved.filter(x=>x!==i):[...state.saved,i]
 save()
 if(page==='bookmark') render()
 else button.outerHTML=mark(i)
}
function row(l){
 const i=lessons.indexOf(l), done=state.done.includes(i)
 return `<div class="row ${done?'done':next()===i?'next':''}"><a href="#lesson/${i}"><span class="status">${done?icon('check',14):next()===i?icon('play',11):''}</span><b>${l.title}</b><span class="lab">${icon('flask',13)} Lab</span><span class="duration">${icon('clock',15)}${l.minutes} min</span></a>${mark(i)}</div>`
}
function curriculum(){
 $('#list').innerHTML=modules.map((m,i)=>`<details ${opened.has(m)?'open':''}>
 <summary>${tile(m)}<div><small>Module ${pad(i)}</small><h3>${m.title}</h3></div><span class="meta">${m.lessons.length} lessons &nbsp;·&nbsp; ${m.lessons.reduce((n,l)=>n+l.minutes,0)} min</span>${icon('down')}</summary>
 <div class="rows">${m.lessons.map(row).join('')}</div></details>`).join('')
 document.querySelectorAll('details').forEach((d,i)=>d.ontoggle=()=>{
 d.open?opened.add(modules[i]):opened.delete(modules[i])
 $('#expand').innerHTML=icon('expand',17)+(opened.size===modules.length?'Collapse all':'Expand all')
 })
}
function home(){
 const i=next()
 main.innerHTML=`<section class="hero"><canvas aria-hidden="true" width="1120" height="600"></canvas>
 <div><small>${icon('cap',18)} Guided learning path</small><h1>AI Engineering</h1>
 <p>From first principles to production-ready AI systems.</p>
 <div class="stats">${icon('layers',17)} ${modules.length} modules <em></em>${icon('book',17)} ${lessons.length} lessons <em></em>${icon('flask',17)} ${lessons.length} hands-on labs</div>
 <a class="primary" href="${i<0?'#folder':'#lesson/'+i}">${i<0?'Build a project':state.done.length?'Continue learning':'Start learning'} ${icon('arrow',18)}</a></div></section>
 <a class="pyentry" href="#python">${icon('code')}<b>Python labs</b><span>Run real models, retrieval and agents locally</span><strong>${(state.pythonChecks||[]).length}/8</strong>${icon('right',16)}</a>
 <div class="heading"><h2>Curriculum</h2><button id="expand">${icon('expand',17)}${opened.size===modules.length?'Collapse all':'Expand all'}</button></div><div id="list"></div>`
 draw()
 $('#expand').onclick=()=>{opened=new Set(opened.size===modules.length?[]:modules);curriculum()}
 curriculum()
}
function heading(title,description){
 return `<h1>${title}</h1><p>${description}</p>`
}
function cards(items,link){
 return '<div class="grid">'+items.map((x,i)=>`<a class="card" ${link(i,x)}>${tile(x)}<h3>${x.title}</h3><p>${x.concept||x.paper}</p><strong>${x.paper?'Read paper ↗':'Open project →'}</strong></a>`).join('')+'</div>'
}
function personal(){
 if(page==='chart'){
 main.innerHTML=heading('My progress',pct()+'% complete · '+state.done.length+' of '+lessons.length+' lessons · '+streak()+' day streak')+
 modules.map(m=>{const n=m.lessons.filter(l=>state.done.includes(lessons.indexOf(l))).length
 return `<div class="card"><b>${m.title} · ${n}/${m.lessons.length}</b><progress max="${m.lessons.length}" value="${n}"></progress></div>`}).join('')+
 `<div class="card"><a href="#python">Python labs · ${state.pythonChecks.length}/8 completed →</a><progress max="8" value="${state.pythonChecks.length}"></progress></div>`+
 '<p>Complete a new lesson or Python lab each day to build a streak. Progress, code and notes stay in this browser.</p><button class="secondary" onclick="backup()">Download learning data</button>'
 return
 }
 const notes=page==='notes'
 const items=lessons.filter((l,i)=>notes?state.notes[i]?.trim():state.saved.includes(i))
 main.innerHTML=heading(pages[page],notes?'Your reflections from each lesson.':'Lessons saved for later.')+
 (items.length?items.map(l=>`<div class="card">${row(l)}${notes?'<p class="note">'+esc(state.notes[lessons.indexOf(l)])+'</p>':''}</div>`).join(''):`<div class="card"><h3>${notes?'Write your first note inside a lesson.':'Use the bookmark icon beside a lesson to save it.'}</h3><a href="#path">Browse curriculum →</a></div>`)
}
function backup(){
 const a=document.createElement('a')
 a.href=URL.createObjectURL(new Blob([JSON.stringify(state,null,2)],{type:'application/json'}))
 a.download='onestop-learning.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)
}
function search(){
 dialog.innerHTML=`<div class="line">${icon('search')}<input placeholder="Search lessons and projects" aria-label="Search lessons and projects"><button aria-label="Close" onclick="dialog.close()">${icon('close')}</button></div><div id="results"></div>`
 const input=$('dialog input')
 input.oninput=()=>{
 const catalog=[...lessons,...projects,...(pythonData?.lessons||[])]
 $('#results').innerHTML=catalog.map((l,i)=>{
   const section=l.file?'Python labs':l.group?.title||'Projects'
   const route=l.file?'python/'+(i-lessons.length-projects.length+1):l.group?'lesson/'+i:'project/'+(i-lessons.length)
   if(![l.title,section,l.concept,l.example].join(' ').toLowerCase().includes(input.value.trim().toLowerCase()))return ''
   return `<a href="#${route}" onclick="dialog.close()">${l.title}<span>${section}</span></a>`
 }).join('')||'<p>No matches. Try “model” or “code”.</p>'
 }
 input.onkeydown=e=>{if(e.key==='Enter') $('#results a')?.click()}
 input.oninput();dialog.showModal();input.focus()
 if(!pythonData && location.protocol!=='file:')fetch('/api/python').then(r=>r.json()).then(data=>{
   pythonData=data
   if(input.isConnected)input.oninput()
 }).catch(()=>{})
}
document.addEventListener('keydown',e=>{
 if((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==='k'){e.preventDefault();search()}
 if(e.key==='Escape') document.body.classList.remove('menu')
})
