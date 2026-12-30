// The opaque-origin frame creates a disposable worker. Only text crosses back.
function frameRunner(){
  onmessage=e=>{
    if(e.source!==parent) return
    const code=e.data
    const worker=new Worker(URL.createObjectURL(new Blob([code],{type:'text/javascript'})))
    worker.onmessage=e=>parent.postMessage(e.data,'*')
    worker.onerror=e=>{e.preventDefault();parent.postMessage({error:e.message||'Check the syntax of your code.'},'*')}
  }
}
function capture(){
 const lines=[]
 console.log=(...args)=>{
   if(lines.length<100) lines.push(args.map(x=>typeof x==='object'?JSON.stringify(x):String(x)).join(' ').slice(0,1200))
 }
 self.finish=()=>postMessage({output:lines.join('\n')||'Finished. Use console.log to print a value.'})
}
function runLab(){
 cancelRun?.()
 const frame=document.createElement('iframe')
 frame.hidden=true
 frame.sandbox='allow-scripts'
 frame.srcdoc=`<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; worker-src blob:"><script>(${frameRunner})()<\/script>`
 const code=$('#editor').value
 const out=$('#output')
 out.textContent='Running…'
 $('#run').disabled=true
 function stop(){
   clearTimeout(timeout)
   window.removeEventListener('message',receive)
   frame.remove()
   $('#run').disabled=false
   cancelRun=null
 }
 function receive(e){
   if(e.source!==frame.contentWindow)return
   const {error,output}=e.data||{}
   out.textContent=error?'Error · '+error:String(output)
   if(!error && $('#check')?.disabled){
     $('#check').disabled=false
     $('#feedback').textContent='Choose an answer to finish this lesson.'
   }
   stop()
 }
 const timeout=setTimeout(()=>{out.textContent='Stopped after 3 seconds. Check your loops.';stop()},3000)
 cancelRun=stop
 window.addEventListener('message',receive)
 frame.onload=()=>frame.contentWindow.postMessage('('+capture+')();\ntry {\n'+code+'\n;finish()\n} catch(e){postMessage({error:String(e)})}','*')
 document.body.append(frame)
}
function lab(x,id){
 const editorCode=state.drafts[id]??x.code
 return `<section class="card"><h3 class="line">${icon('flask')} Hands-on lab</h3><p>${esc(x.task)}</p>
 <div class="editor"><div class="line">JavaScript <button onclick="restoreCode()">${icon('reset',16)} Reset</button></div>
 <textarea id="editor" rows="${Math.max(9,x.code.split('\n').length+1)}" aria-label="JavaScript editor" spellcheck="false">${esc(editorCode)}</textarea></div>
 <button class="primary" id="run" onclick="runLab()">${icon('play',16)}Run code</button>
 <h4>Output</h4><pre id="output" aria-live="polite">Run the example to see its output.</pre></section>`
}
function restoreCode(){
 $('#editor').value=current.code
 $('#editor').oninput()
 $('#output').textContent='Starter code restored.'
}
function workspace(type,i){
 const project=type==='project',play=type==='flask'
 current=(project?projects:lessons)[i]
 const x=current, id=(project?'p':'l')+i
 const done=state.done.includes(i)
 main.innerHTML=`<article><a href="#${page}">← ${pages[page]}</a>
 ${play?'<select aria-label="Choose example" onchange="location.hash=\'flask/\'+this.value">'+lessons.map((l,j)=>'<option value="'+j+'" '+(i===j?'selected':'')+'>'+l.title+'</option>').join('')+'</select>':''}
 <div class="line"><h1>${x.title}</h1>${project?'':mark(i)}</div>
 ${!play&&!project?'<small>Lesson '+pad(i)+' of '+lessons.length+' · '+x.minutes+' min</small>':''}
 <p>${esc(x.concept)}</p>${!project&&!play?'<h3>Worked example</h3><p>'+esc(x.example)+'</p>':''}
 ${lab(x,id)}
 ${!project && !play && (i===5||i===6)?'<p><a href="#flask">Train a model and sample text in the playground →</a></p>':''}
 ${project?'<a href="#folder">Explore other projects →</a>':play?'<a href="#lesson/'+i+'">Open full lesson →</a>':`
 <section class="card"><h3>Knowledge check</h3><p>${x.question}</p>
 <fieldset id="check" ${done?'':'disabled'}>${(i%3?[x.wrong,x.correct]:[x.correct,x.wrong]).map(a=>`<button class="answer" onclick="answer(${i},${a===x.correct},this)">${a}</button>`).join('')}</fieldset>
 <p id="feedback" aria-live="polite">${done?'Completed. '+x.reason:'Run the example to unlock the question.'}</p>
 <div id="continue">${done?advance(i):''}</div></section>
 <h3>My notes</h3><textarea id="note" aria-label="My notes" rows="4" placeholder="What changed when you edited the code? Saved automatically.">${esc(state.notes[i]||'')}</textarea>
 <p>Further reading · <a target="_blank" rel="noopener" href="${x.group.url}">${x.group.paper} ↗</a></p>`}
 </article>`
 $('#editor').oninput=()=>{state.drafts[id]=$('#editor').value;save()}
 if($('#note')) $('#note').oninput=()=>{state.notes[i]=$('#note').value;save()}
}
function advance(i){
 const j=lessons.findIndex((_,n)=>n>i&&!state.done.includes(n))
 const target=j<0?next():j
 return `<a class="primary" href="${target<0?'#folder':'#lesson/'+target}">${target<0?'Start a project':'Next lesson'} ${icon('arrow')}</a>`
}
function answer(i,ok,btn){
 document.querySelectorAll('.answer').forEach(b=>b.className='answer')
 btn.classList.add(ok?'good':'bad')
 $('#feedback').textContent=(ok?'Correct. ':'Try again. ')+lessons[i].reason
 if(!ok)return
 if(!state.done.includes(i)){
   state.done.push(i)
   const day=dateKey(new Date())
   if(!state.days.includes(day))state.days.push(day)
   save();nav()
   if(next()>=0)opened.add(lessons[next()].group)
 }
 $('#continue').innerHTML=advance(i)
}
function render(){
 cancelRun?.()
 document.body.classList.remove('menu')
 const [type,num]=location.hash.slice(1).split('/')
 const i=Number(num||0)
 page=type==='lesson'?'path':type==='project'?'folder':Object.hasOwn(pages,type)?type:'path'
 nav()
 document.title=pages[page]+' · OneStop AI'
 if(page==='account')account()
 else if(page==='admin')admin()
 else if(type==='python') pythonPage(i)
 else if(type==='flask' && !num) playground()
 else if(['lesson','flask','project'].includes(type)&&Number.isInteger(i)&&(type==='project'?projects:lessons)[i]) workspace(type,i)
 else if(page==='folder')main.innerHTML=heading('Projects','Start with the three practice projects, then train and evaluate a support classifier in the capstone.')+cards(projects,i=>'href="#project/'+i+'"')
 else if(page==='library') main.innerHTML=heading('Resources','Explore the original research behind each module. Papers open online.')+cards(modules,(_,x)=>'href="'+x.url+'" target="_blank" rel="noopener"')
 else if(page==='path'||page==='flask')home()
 else personal()
 window.scrollTo(0,0)
}
window.onhashchange=render
render()
