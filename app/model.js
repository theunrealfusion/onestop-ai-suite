// One row of logits per input word. Each row uses its own empirical target
// distribution, so a full training step costs O(vocabulary size squared).
function softmax(logits, temperature=1){
  const max=Math.max(...logits)
  const weights=logits.map(x=>Math.exp((x-max)/temperature))
  const sum=weights.reduce((a,b)=>a+b)
  return weights.map(x=>x/sum)
}
function train(text, epochs=60){
  const tokens=text.trim().toLowerCase().split(/\s+/)
  const words=[...new Set(tokens)]
  if(words.length<2 || words.length>100) throw Error('Use between 2 and 100 distinct words.')
  const ids=tokens.map(t=>words.indexOf(t))
  const matrix=()=>words.map(()=>words.map(()=>0))
  const counts=matrix(), logits=matrix()
  for(let i=1;i<ids.length;i++)counts[ids[i-1]][ids[i]]++
  const totals=counts.map(row=>row.reduce((a,b)=>a+b))
  const loss=[]
  for(let step=0;step<=epochs;step++){
    let total=0
    logits.forEach((row,i)=>{
      if(!totals[i])return
      const predicted=softmax(row)
      predicted.forEach((p,j)=>{
        total-=counts[i][j]*Math.log(p)
        // Gradient of row-mean cross entropy is prediction minus target.
        if(step<epochs) row[j]-=p-counts[i][j]/totals[i]
      })
    })
    loss.push(total/(tokens.length-1))
  }
  return {words,logits,loss,totals}
}
function playground(){
 main.innerHTML=`<article>${heading('Language model playground','Compare a prompt across models or train a word-level bigram model below.')}<div class="python" id="promptLab"></div>
 <section class="card"><h3>1. Training data</h3>
 <label>Use spaces between tokens. Try repeating “we test” three more times.
 <textarea rows="3" id="corpus" maxlength="4000">we build tools we test code we build models we test tools we build code we</textarea></label>
 <button class="primary" id="train">${icon('play',16)} Train model</button><div id="metrics" aria-live="polite"></div></section>
 <section class="card" id="predict" hidden><h3>2. Inspect predictions</h3>
 <label>Starting word<select id="seed"></select></label>
 <label class="line">Temperature <input type="range" min="0.1" max="2" step="0.1" value="1" id="temp"><output></output></label>
 <div id="bars"></div><p>Lower temperatures favor the most likely words. Higher temperatures spread probability across more choices.</p>
 <button class="primary" id="generate">Generate text ${icon('arrow')}</button>
 <p id="sample" aria-live="polite"></p></section>
 <section class="card"><h3>Inside the model</h3><p>Each word has a row of scores for possible successors. We start at zero, convert scores to probabilities with softmax, then subtract the gap between predicted and observed frequencies. Repeat for 60 steps. The loss averages −log(probability of the observed next word) across training pairs.</p>
 <p>Training loss tells you how well the model fits this text. To test generalization, evaluate on a separate passage. This model sees only one previous word, so it can lose the thread of a sentence.</p>
 <a href="#lesson/5">Study the counting baseline →</a></section>
 <a class="primary" href="#flask/0">Open JavaScript examples ${icon('code')}</a></article>`
 promptLab($('#promptLab'))
 const predict=$('#predict'),metrics=$('#metrics'),seed=$('#seed'),temp=$('#temp')
 $('#corpus').oninput=()=>{predict.hidden=true;metrics.textContent='Train again to use the edited text.'}
 $('#train').onclick=()=>{
   let model
   try{model=train($('#corpus').value)}
   catch(e){metrics.textContent=e.message;predict.hidden=true;return}
   const {loss,words,logits,totals}=model
   metrics.innerHTML=`<h4>Training loss · ${loss[0].toFixed(3)} → ${loss.at(-1).toFixed(3)} nats</h4>
   <svg viewBox="0 0 600 90" width="100%" role="img" aria-label="Training loss per step"><path d="M0 85H600" stroke="#ddd"/>
   <polyline points="${loss.map((v,i)=>i*10+','+(85-v/loss[0]*80)).join(' ')}" stroke="#7450ed" stroke-width="3" fill="none"/></svg>
   ${words.length} unique words · ${words.length**2} parameters · 60 steps`
   predict.hidden=false
   seed.innerHTML=words.map((w,i)=>totals[i]?`<option value="${i}">${esc(w)}</option>`:'').join('')
   const probs=i=>softmax(logits[i],Number(temp.value))
   function update(){
     $('output').textContent=Number(temp.value).toFixed(1)
     $('#sample').textContent=''
     $('#bars').innerHTML=probs(seed.value).map((p,i)=>({p,i})).sort((a,b)=>b.p-a.p).slice(0,5)
       .map(({p,i})=>`<div>${esc(words[i])} · ${(100*p).toFixed(1)}%<progress value="${p}" max="1"></progress></div>`).join('')
   }
   seed.onchange=temp.oninput=update
   update()
   $('#generate').onclick=()=>{
     let id=Number(seed.value)
     const result=[words[id]]
     for(let step=0;step<20 && totals[id];step++){
       let r=Math.random()
       id=probs(id).findIndex(p=>(r-=p)<=0)
       if(id<0)break
       result.push(words[id])
     }
     $('#sample').textContent=result.join(' ')
   }
 }
}
