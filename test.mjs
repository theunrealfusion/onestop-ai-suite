import {readFileSync} from 'node:fs'
import {runInNewContext} from 'node:vm'
import assert from 'node:assert/strict'
import test from 'node:test'

const source=['course','systems','projects','model'].map(f=>readFileSync(new URL('./app/'+f+'.js',import.meta.url),'utf8')).join('\n')
const {lessons,projects,train,softmax}=runInNewContext(source+'\n;({lessons,projects,train,softmax})')
const expected=[
 /Best slope: 2/, /3.0000/, /1 1 => 0/, /Validation 0/,
 /learning relearning/, /build 0.666/, /0.705/, /Context 13.91/,
 /cosine 1/, /reset link/, /"score":2/, /Recall 0.5/,
 /"role":"system"/, /accepted/, /42/, /30 days/,
 /50 FAIL/, /Mismatches \[0\]/, /Precision 0.666/, /Hold/,
 /Insufficient evidence/, /Compare claims/, /Patch 1 failures 0/, /Coverage 0.5 automatic errors 0/
]
for(const [i,x] of [...lessons,...projects].entries()){
 test(x.title,()=>{
   const lines=[]
   const log=(...args)=>lines.push(args.map(a=>typeof a==='object'?JSON.stringify(a):String(a)).join(' '))
   runInNewContext(x.code,{console:{log}},{timeout:1000})
   assert.match(lines.join('\n'),expected[i])
   if(x.group){
     assert.ok(x.question && x.reason && x.task)
     assert.notEqual(x.correct,x.wrong)
   }
 })
}
test('Training learns a conditional distribution and decreases loss',()=>{
 const {logits,loss}=train('a b a c a b a')
 assert.ok(loss.at(-1)<loss[0])
 const p=softmax(logits[0])
 assert.ok(Math.abs(p[1]-2/3)<0.03)
 assert.ok(Math.abs(p.reduce((a,b)=>a+b)-1)<1e-9)
 assert.ok(softmax(logits[0],0.2)[1]>p[1])
 assert.throws(()=>train(''))
 assert.throws(()=>train(Array.from({length:101},(_,i)=>i).join(' ')))
})
