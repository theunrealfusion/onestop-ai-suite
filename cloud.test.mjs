import {test} from 'node:test'
import assert from 'node:assert/strict'
import {generate,providers} from './cloud.mjs'
import {authHandler} from './auth.mjs'
import {pythonAPI} from './python-api.mjs'
import {createServer} from 'node:http'
import {mkdtempSync,rmSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {join} from 'node:path'

for(const provider of providers)test(provider,async()=>{
 const fake=async(url,opts)=>{
   const body=JSON.parse(opts.body)
   assert.ok(JSON.stringify(body).includes('hello'))
   assert.ok(Object.values(opts.headers).some(v=>v.includes('test-key')))
   assert.equal(opts.redirect,'error')
   const content=[{text:'reply'}]
   return Response.json(provider==='Gemini'?{candidates:[{content:{parts:content}}]}:
     provider==='Anthropic'?{content}:provider==='Cohere'?{message:{content}}:{choices:[{message:{content:'reply'}}]})
 }
 const args=[provider,{model:'example',secret:'test-key'},'hello',32,new AbortController().signal]
 assert.equal(await generate(fake,...args),'reply')
 await assert.rejects(generate(async()=>new Response('test-key',{status:401}),...args),/401\. Check the saved key\.$/)
})

test('Saved model through all eight Python labs with simulated cloud HTTP',async t=>{
 const directory=mkdtempSync(join(tmpdir(),'cloud-labs-'))
 let auth,port,requests=0
 const server=createServer(async(req,res)=>{
   if(await auth(req,res,req.url))await pythonAPI(req,res,req.url,port)
 })
 await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve))
 t.after(()=>{server.close();rmSync(directory,{recursive:true,force:true})})
 port=server.address().port
 const origin='http://127.0.0.1:'+port
 let cookie=''
 auth=authHandler({port,directory,ownerCode:'example',env:{},request:async(url,options)=>{
   requests++
   assert.equal(options.headers.Authorization,'Bearer fake-key')
   assert.equal(JSON.parse(options.body).model,'fake-model')
   return Response.json({choices:[{message:{content:'MANGO'}}]})
 }})
 const call=(path,data)=>fetch(origin+path,{headers:{origin,cookie,'Content-Type':'application/json'},
   method:data?'POST':'GET',body:JSON.stringify(data)})
 const provider='OpenAI'
 assert.equal((await call('/api/python/run',{number:1,provider})).status,403)
 cookie=(await call('/auth/local',{code:'example'})).headers.get('set-cookie').split(';')[0]
 const saved={provider,model:'fake-model',apiKey:'fake-key',enabled:true}
 assert.ok((await call('/api/admin',saved)).ok)
 assert.ok((await call('/api/admin/test',{provider})).ok)
 assert.equal(requests,1)
 for(let number=1;number<=8;number++){
   const response=await call('/api/python/run',{number,provider})
   const r=await response.json()
   assert.ok(response.ok,JSON.stringify(r))
   assert.ok(r.cloudCalls>0 && r.cloudCalls<=3,'lab '+number)
   assert.ok(JSON.stringify(r).includes('MANGO'))
   assert.ok(!JSON.stringify(r).includes('fake-key'))
 }
 await call('/api/admin',{...saved,enabled:false})
 assert.equal((await call('/api/python/run',{number:1,provider})).status,403)
})
