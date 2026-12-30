import {spawn} from 'node:child_process'
import {existsSync, readFileSync} from 'node:fs'
import {fileURLToPath} from 'node:url'

const root=fileURLToPath(new URL('.',import.meta.url))
const local=process.platform==='win32'?'.venv/Scripts/python.exe':'.venv/bin/python'
const executable=process.env.ONESTOP_PYTHON ||
  (existsSync(root+local)?root+local:process.platform==='win32'?'python':'python3')
const read=name=>readFileSync(root+'tutorials/'+name,'utf8')
const lessons=JSON.parse(read('guide.json')).map(item=>({...item,source:read(item.file)}))
const models=['spiece.model','encoder_model_quantized.onnx','decoder_model_quantized.onnx',
              'model_quantized.onnx','tokenizer.json']
const ready=()=>models.every(file=>existsSync(root+'models/'+file))
let active=0

export async function pythonAPI(req,res,path,port){
  function reply(status,data){
    res.writeHead(status,{'Content-Type':'application/json','Cache-Control':'no-store'})
    res.end(JSON.stringify(data))
  }
  const host=req.headers.host
  if(!['127.0.0.1:'+port,'localhost:'+port].includes(host) ||
    (req.headers.origin && req.headers.origin!=='http://'+host)){
    return reply(403,{error:'Use the local course origin.'})
  }
  if(path==='/api/python' && req.method==='GET'){
    return reply(200,{lessons,ready:ready(),shared:{
      'retrieval.py':read('retrieval.py'),'inference.py':read('inference.py'),
      'database.py':read('08_production/database.py'),'rag_service.py':read('08_production/rag_service.py')
    }})
  }
  if(path!=='/api/python/run' || req.method!=='POST' ||
     req.headers['content-type']!=='application/json')return reply(400,{error:'Expected a JSON lab request.'})
  if(!ready())return reply(503,{error:'Run python tutorials/download_models.py first.'})
  const chunks=[]
  let size=0
  try{
    for await(const chunk of req){
      size+=chunk.length
      if(size>32768)return reply(413,{error:'Shorten the input to 32 KB or less.'})
      chunks.push(chunk)
    }
  }catch{return}
  let data
  try{data=JSON.parse(Buffer.concat(chunks).toString())}
  catch{return reply(400,{error:'Invalid JSON.'})}
  if(!Number.isInteger(data?.number)||data.number<1||data.number>lessons.length){
    return reply(400,{error:'Select a listed lab.'})
  }
  if(active>=2)return reply(429,{error:'Two labs are running. Try again shortly.'})
  active++
  // Only a fixed script can execute. Student input is data on stdin, never a command.
  const child=spawn(executable,['-X','utf8','tutorials/runner.py'],{
    cwd:root,windowsHide:true,stdio:['pipe','pipe','pipe']
  })
  const timer=setTimeout(()=>child.kill(),45000)
  res.on('close',()=>{if(!res.writableEnded)child.kill()})
  let output='',diagnostic=''
  child.stdout.on('data',buf=>output+=buf)
  child.stderr.on('data',buf=>diagnostic+=buf)
  child.stdin.on('error',()=>{})
  child.on('error',err=>diagnostic=err.message)
  child.on('close',(code,signal)=>{
    clearTimeout(timer)
    active--
    if(res.destroyed)return
    if(signal)return reply(504,{error:'Lab timed out. Use fewer or shorter passages.'})
    if(code===0){
      try{
        const result=JSON.parse(output)
        return reply(result.error?422:200,result)
      }catch{}
    }
    console.error(diagnostic)
    reply(500,{error:'Python could not finish. Check the server terminal and Python setup in README.md.'})
  })
  child.stdin.end(JSON.stringify(data))
}
