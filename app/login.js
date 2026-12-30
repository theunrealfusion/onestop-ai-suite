let identity={google:false,user:null}
async function service(path,data){
 const response=await fetch(path,data===undefined?{}:{
   method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)
 })
 const result=await response.json()
 if(response.status===401)location.reload()
 if(!response.ok)throw Error(result.error)
 return result
}
async function startCourse(){
 if(location.protocol!=='file:')identity=await service('/auth/session')
 if(identity.google&&!identity.user){
   document.body.className='signedout'
   document.querySelector('main').innerHTML=`<section class="card"><small>OneStop AI</small>
   <h1>Welcome back</h1><p>Sign in to continue your AI engineering course.</p>
   ${location.search.includes('login=failed')?'<p role="alert">Sign-in failed or was cancelled. Please try again.</p>':''}
   <a class="secondary" href="/auth/google">Sign in with Google →</a></section>`
   return
 }
 if(identity.user){
   const refresh=async()=>{
     const now=await service('/auth/session')
     if(now.user?.id!==identity.user.id)location.reload()
   }
   window.addEventListener('focus',refresh)
   setInterval(refresh,60000)
 }
 for(const file of ['course','systems','projects','art','app','model','python','checkpoints','account','compare','lab']){
   await new Promise((resolve,reject)=>{
     const script=document.createElement('script')
     script.onload=resolve
     script.onerror=reject
     script.src=file+'.js'
     document.body.append(script)
   })
 }
}
startCourse().catch(()=>{document.querySelector('main').textContent='Unable to load the course. Reload or restart the local server.'})
