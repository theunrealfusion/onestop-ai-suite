function modelPicker(models=[]){
 return `<label>Generation model<select name="selection"><option value="">Local · FLAN-T5 Small</option>
 ${models.map((m,i)=>`<option value="${i}">${esc(m.provider)} · ${esc(m.model)}</option>`).join('')}</select></label>
 ${models.length?`<div class="notice" hidden><label><input type="checkbox" name="compare" checked> Compare with local output</label>
 <p>Cloud runs send prompts and retrieved passages to the selected provider. Up to three calls may be billed. Retrieval and calculator operations stay local.</p></div>`:
 '<p>No cloud models enabled for this account. Ask your administrator or open <a href="#account">Account</a>.</p>'}`
}
function wireModels(form,models,out,number){
 const fields=form.elements
 function clear(){
   out.innerHTML=''
   const notice=form.querySelector('.notice')
   if(notice)notice.hidden=fields.selection.value===''
 }
 form.onreset=()=>queueMicrotask(clear)
 form.oninput=clear
 form.onsubmit=async e=>{
   e.preventDefault()
   const {selection,compare,...data}=Object.fromEntries(new FormData(form))
   if(data.documents)data.documents=data.documents.split('\n').map(s=>s.trim()).filter(Boolean)
   data.value=Number(data.value||0)
   const chosen=selection===''?null:models[Number(selection)]
   const runs=chosen?(compare?[null,chosen]:[chosen]):[null]
   const controls=[...fields]
   controls.forEach(c=>c.disabled=true)
   out.innerHTML='<p>Running '+(runs.length===2?'both models':'the selected model')+'…</p>'
   const results=await Promise.all(runs.map(async model=>{
     const title=model?model.provider+' · '+model.model:'Local · FLAN-T5 Small'
     try{
       const result=await service('/api/python/run',{number:number||1,...data,provider:model?.provider})
       return {title,result}
     }catch(error){return {title,error:error.message}}
   }))
   controls.forEach(c=>c.disabled=false)
   out.innerHTML='<div class="comparisons">'+results.map(({title,result,error})=>
     '<div><h3>'+esc(title)+'</h3>'+(result?showPythonResult(result):'<p class="card bad">'+esc(error)+'</p>')+'</div>'
   ).join('')+'</div>'+(number&&results.some(x=>x.result)?checkpoint(number):'')
   if(out.isConnected)out.scrollIntoView({block:'start'})
 }
}
async function promptLab(container){
 if(location.protocol==='file:')return
 try{
   const {models,ready}=await service('/api/python')
   if(!ready){container.innerHTML=setupHelp;return}
   container.innerHTML=`<form class="card"><h3>Compare model outputs</h3>
   <label>Prompt<textarea name="question" rows="2" maxlength="300" required>Translate English to German: The house is wonderful.</textarea></label>
   ${modelPicker(models)}<label>Output token limit (1–48)<input type="number" name="value" value="48" min="1" max="48" required></label>
   <button class="primary">Run prompt ${icon('play',16)}</button></form><div aria-live="polite"></div>`
   wireModels(container.querySelector('form'),models,container.lastElementChild,0)
 }catch{container.textContent='Model comparison requires the local Python server.'}
}
