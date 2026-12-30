import {createServer} from 'node:http'
import {readFile} from 'node:fs/promises'
import {pythonAPI} from './python-api.mjs'

const types={html:'text/html',css:'text/css',js:'text/javascript'}
const port=Number(process.env.PORT || 4173)
createServer(async(req,res)=>{
  const path=req.url.split('?')[0]
  if(path.startsWith('/api/'))return pythonAPI(req,res,path,port)
  const name=path==='/'?'index.html':path.slice(1)
  const match=/^[a-z]+\.(html|css|js)$/.exec(name)
  if(match){
    try{
      const data=await readFile(new URL('./app/'+name,import.meta.url))
      res.writeHead(200,{'Content-Type':types[match[1]]+'; charset=utf-8','Cache-Control':'no-store'})
      res.end(data)
      return
    }catch{}
  }
  res.writeHead(404).end()
}).listen(port,'127.0.0.1',()=>console.log('Open http://127.0.0.1:'+port))
