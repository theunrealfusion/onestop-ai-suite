// Start a separate server to exercise the same HTTP boundary as the app.
import {spawn} from 'node:child_process'
import {once} from 'node:events'
import {fileURLToPath} from 'node:url'
import test from 'node:test'
import assert from 'node:assert/strict'
const port=Number(process.env.TEST_PORT||4197)
const server=spawn(process.execPath,['serve.mjs'],{
  env:{...process.env,PORT:String(port)},cwd:fileURLToPath(new URL('.',import.meta.url)),
  windowsHide:true,stdio:['ignore','pipe','inherit']
})
const url='http://127.0.0.1:'+port+'/api/python'
function run(payload,origin){
  return fetch(url+'/run',{method:'POST',headers:{'Content-Type':'application/json',
     ...(origin?{Origin:origin}:{})},body:JSON.stringify(payload)})
}
try{
  await Promise.race([once(server.stdout,'data'),once(server,'exit').then(()=>{throw Error('Server stopped')})])
  const guide=await (await fetch(url)).json()
  assert.equal(guide.lessons.length,8)
  assert.ok(guide.ready)
  for(const [i,lesson] of guide.lessons.entries()){
    await test(lesson.title,async()=>{
      const response=await run({number:i+1,question:lesson.question,value:lesson.value})
      const result=await response.json()
      assert.equal(response.status,200,JSON.stringify(result))
      assert.ok(result.trace.length)
      assert.ok(result.answer.trim())
      if(i===7)assert.equal(result.metrics.cache_hits,1)
    })
  }
  await test('Reject invalid and cross-origin requests',async()=>{
    assert.equal((await run({number:0})).status,400)
    assert.equal((await run({number:2,value:-1})).status,422)
    assert.equal((await run({number:1},'https://example.org')).status,403)
    assert.equal((await fetch(url+'/../../.env')).status,404)
  })
}finally{server.kill()}
