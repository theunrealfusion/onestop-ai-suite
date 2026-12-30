import test from 'node:test'
import assert from 'node:assert/strict'
import {createServer} from 'node:http'
import {mkdtempSync,readFileSync,readdirSync,rmSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {join} from 'node:path'
import {authHandler} from './auth.mjs'

test('Google login, authorization, encrypted settings and logout',async t=>{
 const directory=mkdtempSync(join(tmpdir(),'onestop-test-'))
 const server=createServer(async(req,res)=>{
   if(await handle(req,res,req.url.split('?')[0]))res.end(JSON.stringify(req.models||[]))
 })
 await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve))
 t.after(()=>{server.close();rmSync(directory,{recursive:true,force:true})})
 const port=server.address().port,origin='http://127.0.0.1:'+port
 let sub='student',cookie=''
 const env={GOOGLE_CLIENT_ID:'client',GOOGLE_CLIENT_SECRET:'secret',ADMIN_GOOGLE_IDS:'owner',CLOUD_STUDENT_IDS:'student'}
 const request=async (url,options)=>{
   if(url.endsWith('/token')){
     assert.ok(options.body.get('code_verifier'))
     return Response.json({access_token:'test'})
   }
   assert.equal(options.headers.Authorization,'Bearer test')
   return Response.json({sub,email:'test@example.com',email_verified:true})
 }
 let handle=authHandler({port,env,request,directory})
 const call=(path,body,source=origin)=>fetch(origin+path,{redirect:'manual',headers:{cookie,origin:source,
   'Content-Type':'application/json'},method:body?'POST':'GET',body:JSON.stringify(body)})
 async function login(){
   const start=await call('/auth/google')
   const url=new URL(start.headers.get('location'))
   assert.equal(url.hostname,'accounts.google.com')
   const path='/auth/callback?code=mock&state='+url.searchParams.get('state')
   assert.match((await call(path)).headers.get('location'),/failed/)
   cookie=start.headers.get('set-cookie').split(';')[0]
   const response=await call(path)
   assert.equal(response.headers.get('location'),'/')
   cookie=response.headers.get('set-cookie').split(';')[0]
   assert.match((await call(path)).headers.get('location'),/failed/)
 }
 assert.equal((await call('/api/python')).status,401)
 assert.equal((await call('/auth/local',{code:'bad'})).status,403)
 await login()
 assert.equal((await call('/api/admin')).status,403)
 sub='owner'
 await login()
 const data={provider:'Gemini',model:'default',apiKey:'secret-example-123',enabled:true}
 assert.equal((await call('/api/admin',data,'http://example.com')).status,403)
 for(const apiKey of [data.apiKey,'replacement-key','']){
   const result=await call('/api/admin',{...data,apiKey})
   assert.equal(result.status,200)
   const rows=await result.json()
   assert.ok(rows.find(x=>x.provider===data.provider).configured)
   assert.doesNotMatch(JSON.stringify(rows),/secret-example|replacement-key/)
   const file=readdirSync(directory).find(x=>x.endsWith('.vault'))
   assert.doesNotMatch(readFileSync(join(directory,file),'utf8'),/secret-example|replacement-key/)
 }
 const ownerCookie=cookie
 cookie=''
 sub='student'
 await login()
 const studentCookie=cookie
 // The test server exposes only the authorized model list, never credentials.
 assert.deepEqual(await (await call('/api/python')).json(),[])
 cookie=ownerCookie
 await call('/api/admin',{...data,shared:true})
 cookie=studentCookie
 assert.deepEqual(await (await call('/api/python')).json(),[{provider:'Gemini',model:'default'}])
 assert.equal((await call('/api/admin/test',{provider:'Gemini'})).status,403)
 cookie=''
 sub='other'
 await login()
 assert.deepEqual(await (await call('/api/python')).json(),[])
 cookie=ownerCookie
 assert.equal((await call('/api/admin',{provider:'Gemini',remove:true})).status,200)
 assert.equal((await call('/api/admin',{...data,apiKey:''})).status,400)
 await call('/auth/logout',{})
 assert.equal((await call('/api/admin')).status,403)
 handle=authHandler({port,env:{},directory,ownerCode:'one-time'})
 assert.equal((await call('/auth/local',{code:'one-time'})).status,200)
 assert.equal((await call('/auth/local',{code:'one-time'})).status,403)
})
