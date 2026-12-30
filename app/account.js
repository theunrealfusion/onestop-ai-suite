paths.account=paths.cap
paths.admin=paths.layers
pages.account='Account'
if(identity.user?.admin)pages.admin='Admin settings'

function account(){
 const {user,google,local}=identity
 main.innerHTML=heading('Account',user?esc(user.email):'Local student profile')+
 `<section class="card"><h3>${google?'Google account':'Local access'}</h3>
 ${google?`<p>Account ID · ${esc(user.id)}<br>Role · ${user.admin?'Administrator':'Student'}</p>`:
 '<p>Google sign-in is not configured. Follow the Google login instructions in README.md to enable it.</p>'}
 ${user?.admin?'<a href="#admin">Manage cloud providers →</a>':''}
 ${user?'<button class="secondary" id="logout">Sign out</button>':
 local?'<form class="cloud"><label>One-time admin code<input name="code" type="password" autocomplete="off" required></label><button class="primary">Sign in as local admin</button></form>':
 '<p>To manage local settings, restart the server with <code>node serve.mjs --local-admin</code> and use the one-time code printed in your terminal.</p>'}
 <p role="alert"></p></section>`
 if(user)$('#logout').onclick=async()=>{
   await service('/auth/logout',{})
   location.replace('/');location.reload()
 }
 else if(local)$('form').onsubmit=async e=>{
   e.preventDefault()
   try{
     await service('/auth/local',{code:e.target.elements.code.value.trim()})
     location.hash='admin'
     location.reload()
   }catch(error){$('[role=alert]').textContent=error.message}
 }
}
async function admin(){
 main.innerHTML=heading('Admin settings','Manage your cloud credentials. The local labs continue to run offline.')
 const container=document.createElement('section')
 container.className='card cloud'
 main.append(container)
 try{
   let records=await service('/api/admin')
   function show(index=0,message=''){
     const item=records[index]
     container.innerHTML=`<h3>Cloud provider</h3>
     <p>Keys are encrypted on this computer and never returned to the browser. Saving a key does not send a request to the provider.</p>
     <form autocomplete="off"><label>Provider<select name="provider">${records.map((x,i)=>`<option value="${i}" ${i===index?'selected':''}>${esc(x.provider)}${x.configured?' · Saved':''}</option>`).join('')}</select></label>
     <label>Default model<input name="model" maxlength="128" value="${esc(item.model)}" placeholder="Enter the provider’s model ID" required></label>
     <label>${item.configured?'Replace API key':'API key'}<input name="apiKey" type="password" autocomplete="new-password" maxlength="4096" placeholder="${item.configured?'Leave empty to keep the saved key':'Paste a secret key'}" ${item.configured?'':'required'}></label>
     <label><input type="checkbox" name="enabled" ${item.enabled?'checked':''}> Enable for my playground and labs</label>
     ${identity.google?`<br><label><input type="checkbox" name="shared" ${item.shared?'checked':''}> Allow listed students to use this key at my expense</label><p>Sharing uses the first administrator’s vault and CLOUD_STUDENT_IDS.</p>`:''}
     ${item.configured?'<button type="button" class="secondary test">Test connection</button><small>Uses saved settings · one potentially billable request</small>':''}
     <p>${item.updated?'Last saved '+new Date(item.updated).toLocaleString():'No credentials stored for this provider.'}</p>
     <div class="line"><button class="primary">Save settings</button>${item.configured?'<button type="button" class="remove">Remove provider</button>':''}</div>
     <p role="status">${esc(message)}</p></form>`
     const form=container.querySelector('form'),fields=form.elements
     fields.provider.onchange=()=>show(Number(fields.provider.value))
     async function update(change){
       for(const el of fields)el.disabled=true
       try{
         records=await service('/api/admin',{provider:item.provider,...change})
         show(index,change.remove?'Provider removed.':'Settings saved.')
       }catch(error){
         for(const el of fields)el.disabled=false
         form.querySelector('[role=status]').textContent=error.message
       }
     }
     form.onsubmit=e=>{
       e.preventDefault()
       update({apiKey:fields.apiKey.value.trim(),model:fields.model.value,enabled:fields.enabled.checked,shared:!!fields.shared?.checked})
     }
     if(item.configured)form.querySelector('.test').onclick=async e=>{
       const button=e.currentTarget,status=form.querySelector('[role=status]')
       button.disabled=true
       status.textContent='Testing saved model…'
       try{
         await service('/api/admin/test',{provider:item.provider})
         status.textContent='Connected · '+item.model+' returned text.'
       }catch(error){status.textContent=error.message}
       finally{button.disabled=false}
     }
     if(item.configured)form.querySelector('.remove').onclick=()=>{
       if(confirm('Remove the saved key and settings for '+item.provider+'?'))update({remove:true})
     }
   }
   show()
 }catch(error){container.textContent=error.message}
}
