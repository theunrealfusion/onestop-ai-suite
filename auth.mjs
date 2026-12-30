import {randomBytes,createHash,createCipheriv,createDecipheriv} from 'node:crypto'
import {existsSync,mkdirSync,readFileSync,writeFileSync,renameSync} from 'node:fs'
import {homedir} from 'node:os'
import {join} from 'node:path'

const token=()=>randomBytes(32).toString('base64url')
import {providers,generate} from './cloud.mjs'

function vault(directory,owner,change,internal=false){
  mkdirSync(directory,{recursive:true,mode:0o700})
  const file=join(directory,createHash('sha256').update(owner).digest('hex')+'.vault')
  const keyFile=join(directory,'master.key')
  if(!existsSync(keyFile)){
    if(existsSync(file))throw Error('Missing key')
    writeFileSync(keyFile,randomBytes(32),{flag:'wx',mode:0o600})
  }
  const key=readFileSync(keyFile)
  let settings={}
  if(existsSync(file)){
    const bytes=readFileSync(file)
    const decipher=createDecipheriv('aes-256-gcm',key,bytes.subarray(0,12))
    decipher.setAAD(Buffer.from(owner))
    decipher.setAuthTag(bytes.subarray(12,28))
    settings=JSON.parse(Buffer.concat([decipher.update(bytes.subarray(28)),decipher.final()]))
  }
  if(change){
    const {provider,model,apiKey,enabled,remove}=change
    if(!providers.includes(provider))return null
    if(remove===true)delete settings[provider]
    else{
      if(typeof model!=='string'||!model.trim()||model.length>128||typeof enabled!=='boolean'||
         typeof apiKey!=='string'||apiKey.length>4096||/\s/.test(apiKey))return null
      const secret=apiKey||settings[provider]?.secret
      if(!secret)return null
      settings[provider]={secret,model:model.trim(),enabled,shared:change.shared===true,updated:new Date().toISOString()}
    }
    const iv=randomBytes(12)
    const cipher=createCipheriv('aes-256-gcm',key,iv)
    cipher.setAAD(Buffer.from(owner))
    const data=Buffer.concat([cipher.update(JSON.stringify(settings)),cipher.final()])
    const temp=file+'.'+token()
    writeFileSync(temp,Buffer.concat([iv,cipher.getAuthTag(),data]),{mode:0o600,flag:'wx'})
    renameSync(temp,file)
  }
  if(internal)return settings
  return providers.map(provider=>{
    const item=settings[provider]
    return {provider,configured:Boolean(item),model:item?.model||'',enabled:item?.enabled||false,shared:!!item?.shared,updated:item?.updated}
  })
}

export function authHandler({port,env=process.env,request=fetch,directory=join(homedir(),'.onestop-ai'),ownerCode}){
  const id=env.GOOGLE_CLIENT_ID, secret=env.GOOGLE_CLIENT_SECRET
  const google=Boolean(id&&secret)
  if(Boolean(id)!==Boolean(secret))throw Error('Set both Google OAuth credentials.')
  const admins=(env.ADMIN_GOOGLE_IDS||'').split(',').map(x=>x.trim()).filter(Boolean)
  const students=(env.CLOUD_STUDENT_IDS||'').split(',').map(x=>x.trim()).filter(Boolean)
  const sessions=new Map(),pending=new Map()
  let calls=[]
  const localExpiry=Date.now()+600000
  const origin='http://127.0.0.1:'+port
  const redirect_uri=origin+'/auth/callback'
  return async function handle(req,res,path){
    const fail=(status,error)=>json(status,{error})
    function json(status,data){
      res.writeHead(status,{'Content-Type':'application/json'})
      res.end(JSON.stringify(data))
    }
    function redirect(location){
      res.writeHead(303,{Location:location})
      res.end()
    }
    const cookie=name=>req.headers.cookie?.split(/;\s*/).find(v=>v.startsWith(name+'='))?.slice(name.length+1)
    const set=(name,value,age)=>name+'='+value+'; HttpOnly; Path=/; SameSite=Lax; Max-Age='+age
    const sid=cookie('onestop')
    function login(profile){
      sessions.delete(sid)
      const key=token()
      sessions.set(key,{...profile,expires:Date.now()+28800000})
      res.setHeader('Set-Cookie',[set('onestop',key,28800),set('oauth','',0)])
    }
    res.setHeader('Cache-Control','no-store')
    res.setHeader('Referrer-Policy','no-referrer')
    res.setHeader('X-Frame-Options','DENY')
    if(!['127.0.0.1:'+port,'localhost:'+port].includes(req.headers.host))return fail(403,'Invalid host')
    if(google && req.headers.host!==new URL(origin).host)return redirect(origin+'/')
    for(const map of [sessions,pending])for(const [k,v] of map)if(v.expires<Date.now())map.delete(k)
    const user=sessions.get(sid)
    const local=!google && !!ownerCode && Date.now()<localExpiry
    try{
      if(path==='/auth/session')return json(200,{google,local,user:user||null})
      if(path==='/auth/google' && google && req.method==='GET'){
        const state=token(), verifier=token(),browser=token()
        pending.set(state,{verifier,browser,expires:Date.now()+600000})
        res.setHeader('Set-Cookie',set('oauth',browser,600))
        return redirect('https://accounts.google.com/o/oauth2/v2/auth?'+new URLSearchParams({
          client_id:id,redirect_uri,response_type:'code',scope:'openid email profile',state,
          prompt:'select_account',code_challenge_method:'S256',
          code_challenge:createHash('sha256').update(verifier).digest('base64url')
        }))
      }
      if(path==='/auth/callback' && google){
        const params=new URL(req.url,origin).searchParams
        const state=params.get('state'),flow=pending.get(state)
        if(!flow||cookie('oauth')!==flow.browser||!params.get('code'))return redirect('/?login=failed')
        pending.delete(state)
        const result=await request('https://oauth2.googleapis.com/token',{method:'POST',signal:AbortSignal.timeout(12000),
          body:new URLSearchParams({code:params.get('code'),client_id:id,client_secret:secret,redirect_uri,
            grant_type:'authorization_code',code_verifier:flow.verifier})})
        if(!result.ok)throw Error()
        const {access_token}=await result.json()
        if(!access_token)throw Error()
        const info=await request('https://openidconnect.googleapis.com/v1/userinfo',{
          headers:{Authorization:'Bearer '+access_token},signal:AbortSignal.timeout(12000)})
        if(!info.ok)throw Error()
        const profile=await info.json()
        if(profile.email_verified!==true||!profile.email||!profile.sub)throw Error()
        login({id:profile.sub,email:profile.email,admin:admins.includes(profile.sub)})
        return redirect('/')
      }
      if(user&&(path.startsWith('/api/python')||path==='/api/admin/test')){
        const owner=user.admin?user.id:students.includes(user.id)?admins[0]:null
        const config=owner?vault(directory,owner,null,true):{}
        const available=providers.filter(p=>config[p]?.enabled&&(user.admin||config[p].shared))
        req.models=available.map(provider=>({provider,model:config[provider].model}))
        req.cloud=async(provider,prompt,limit,signal,test=false)=>{
          if(!providers.includes(provider)||!config[provider]||!(test?user.admin:available.includes(provider)))
            throw Error('Provider unavailable.')
          calls=calls.filter(t=>Date.now()-t<60000)
          if(calls.length>=30)throw Error('Local cloud request limit reached. Try again in a minute.')
          calls.push(Date.now())
          return generate(request,provider,config[provider],prompt,limit,signal)
        }
      }
      if(path.startsWith('/auth/')||path==='/api/admin'||path==='/api/admin/test'){
        const post=req.method==='POST'
        if(post && (req.headers.origin!=='http://'+req.headers.host || req.headers['content-type']!=='application/json'))
          return fail(403,'Use the local app.')
        if(path==='/auth/logout'&&post){
          sessions.delete(sid)
          res.setHeader('Set-Cookie',set('onestop','',0))
          return json(200,{ok:true})
        }
        if(path.startsWith('/api/admin')&&!user?.admin)return fail(403,'Administrator access required.')
        let data
        if(post){
          let body=''
          req.setEncoding('utf8')
          for await(const chunk of req){
            body+=chunk
            if(body.length>8192)return fail(413,'Request too large.')
          }
          try{data=JSON.parse(body)}catch{return fail(400,'Invalid request.')}
          if(!data||typeof data!=='object')return fail(400,'Invalid request.')
        }
        if(path==='/auth/local'&&post&&local&&data.code===ownerCode){
          ownerCode=null
          login({id:'local-owner',email:'Local administrator',admin:true})
          return json(200,{ok:true})
        }
        if(path==='/api/admin/test'&&post){
          try{
            await req.cloud(data.provider,'Reply with the single word OK.',32,new AbortController().signal,true)
            return json(200,{ok:true})
          }catch(e){return fail(502,e.message)}
        }
        if(path==='/api/admin'&&(post||req.method==='GET')){
          const list=vault(directory,user.id,data)
          return list?json(200,list):fail(400,'Enter a model and a valid key without spaces.')
        }
        return fail(403,'Sign-in unavailable or code expired.')
      }
      if(google&&!user&&(path.startsWith('/api/')||path.endsWith('.js')&&!['login.js'].includes(path.slice(1))))
        return fail(401,'Sign in with Google.')
      return true
    }catch{
      if(path==='/auth/callback')return redirect('/?login=failed')
      return fail(500,'Could not access the settings store.')
    }
  }
}
