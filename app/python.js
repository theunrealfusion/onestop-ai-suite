paths.python=paths.code
state.pythonChecks??=[]
let pythonData
const setupHelp=`<section class="card"><h3>Start the Python runtime</h3>
<p>From the project folder, use Python 3.12 in an activated virtual environment. The model download is about 119 MB. Open the app through the local server.</p>
<pre>python -m pip install -r requirements.txt
python tutorials/download_models.py
node serve.mjs</pre>
<a href="http://127.0.0.1:4173/#python">Open local Python labs →</a></section>`
async function pythonPage(number){
 const route=location.hash
 main.innerHTML='<p>Loading Python labs…</p>'
 try{
   pythonData=await (await fetch('/api/python')).json()
 }catch{
   if(location.hash===route)main.innerHTML=setupHelp
   return
 }
 if(location.hash!==route)return
 const {lessons:labs,ready,shared}=pythonData
 const lesson=labs[number-1]
 if(!lesson){
   const first=labs.findIndex((_,i)=>!state.pythonChecks.includes(i+1))
   main.innerHTML=heading('Python labs','Run two pretrained models on your CPU. Change prompts and evidence, inspect the Python source and follow each decision.')
   +(!ready?setupHelp:'')+`<div class="card"><h3>${state.pythonChecks.length} of 8 labs completed</h3>
   <progress max="8" value="${state.pythonChecks.length}"></progress>
   <p>FLAN-T5 Small generates short answers. MiniLM embeds English passages for retrieval. Small models make mistakes. Compare each result with the source text.</p>
   <a href="#python/${first<0?1:first+1}">${first<0?'Review':'Continue with'} ${labs[first<0?0:first].title} →</a></div>
   <section class="card pylist">${labs.map((x,i)=>`<a href="#python/${i+1}"><i>${state.pythonChecks.includes(i+1)?icon('check'):pad(i)}</i><b>${x.title}</b>${icon('right')}</a>`).join('')}</section>
   <p>Model cards · <a href="https://huggingface.co/google/flan-t5-small" target="_blank" rel="noopener">FLAN-T5 Small ↗</a> · <a href="https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2" target="_blank" rel="noopener">MiniLM ↗</a></p>`
   return
 }
 const {title,question,value,min,max,label,concept,task,file,source}=lesson
 const files={[file]:source,...shared}
 const docs=['The access code is MANGO.','The capital of France is Paris.','Shipping takes three days.','The support desk opens at nine.']
 main.innerHTML=`<article class="python"><a href="#python">← All Python labs</a>
 <small>Python lab ${pad(number-1)} of 08</small><h1>${title}</h1>
 <p>${concept}</p>
 ${!ready?setupHelp:''}
 <form class="card">
 <h3>Try it yourself</h3><p>${task}</p>
 <label>${number===1?'Instruction':'Question'}<input name="question" maxlength="300" required value="${esc(question)}"></label>
 ${number===1?'':`<label>Knowledge base · one passage per line<textarea rows="5" name="documents" required>${docs.join('\n')}</textarea></label>`}
 ${number===7?'<label>Expected answer from passage 1<input required maxlength="150" name="expected" value="MANGO"></label>':''}
 ${label?`<label>${label} (${min}–${max})<input type="number" required name="value" min="${min}" max="${max}" value="${value}"></label>`:''}
 <div class="line"><button class="primary" ${ready?'':'disabled'}>${icon('play',16)} Run Python</button><button type="reset">${icon('reset',16)} Reset</button></div>
 </form><div id="pyout" aria-live="polite"></div>
 <details><summary>${icon('code')} Inspect Python source ${icon('down')}</summary>
 <div class="files"><select aria-label="Source file">${Object.keys(files).map(f=>'<option>'+f+'</option>').join('')}</select><pre>${esc(source)}</pre>
 <p>Edit the Python file locally or open <b>tutorials/${file.replace('.py','.ipynb')}</b> with the project kernel. Run the script from the repository root.</p>
 <pre>python tutorials/${file}</pre></div></details>
 <div class="line">${number>1?`<a href="#python/${number-1}">← Previous</a>`:'<span></span>'}
 <a href="${number===8?'#folder':'#python/'+(number+1)}">${number===8?'Practice projects':'Next lab'} →</a></div></article>`
 $('.files select').onchange=e=>$('.files pre').textContent=files[e.target.value]
 const form=$('form'),out=$('#pyout')
 function clear(){out.innerHTML=''}
 form.onreset=clear
 form.oninput=clear
 form.onsubmit=async e=>{
   e.preventDefault()
   const data=Object.fromEntries(new FormData(form))
   if(data.documents)data.documents=data.documents.split('\n').map(s=>s.trim()).filter(Boolean)
   data.value=Number(data.value||0)
   const controls=[...form.elements]
   controls.forEach(c=>c.disabled=true)
   out.innerHTML='<p>Loading local models and running Python…</p>'
   try{
     const response=await fetch('/api/python/run',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({number,...data})})
     const result=await response.json()
     if(!response.ok)throw Error(result.error)
     out.innerHTML=showPythonResult(result)+checkpoint(number)
   }catch(error){out.innerHTML='<p class="card bad">'+esc(error.message)+'</p>'}
   finally{
     controls.forEach(c=>c.disabled=false)
     if(out.isConnected)out.scrollIntoView({block:'nearest'})
   }
 }
}
function showPythonResult(r){
 return `<section class="card"><small>Python output · ${r.elapsed_ms} ms</small>
 <h2>${esc(r.answer||'No text generated')}</h2>
 ${r.baseline===undefined?'':'<p>Without retrieval · '+esc(r.baseline)+'</p>'}
 ${r.sources?`<p>Context IDs · ${r.sources.join(', ')||'none'}<br>Literal answer matches · ${r.matches.join(', ')||'none'}</p>`:''}
 <h3>Execution trace</h3><ol>${r.trace.map(step=>'<li>'+esc(step)+'</li>').join('')}</ol>
 ${r.hits?.length?`<h3>Ranked evidence</h3>${r.hits.map(hit=>`<div class="hit"><strong>#${hit.source} · Score ${hit.score}</strong>
 <div>${esc(hit.text)}</div><span>Cosine ${hit.cosine} · Term coverage ${hit.coverage}</span></div>`).join('')}`:''}
 <details><summary>Raw result ${icon('down')}</summary><pre>${esc(JSON.stringify(r,null,2))}</pre></details>
 </section>`
}
