import {createServer} from 'node:http'
import {readFile} from 'node:fs/promises'
import {pythonAPI} from './python-api.mjs'
import {authHandler} from './auth.mjs'
import {randomBytes} from 'node:crypto'
import {existsSync} from 'node:fs'
import {fileURLToPath} from 'node:url'
const config=fileURLToPath(new URL('.env.auth',import.meta.url))
if(existsSync(config))process.loadEnvFile(config)

const types={html:'text/html',css:'text/css',js:'text/javascript'}
const port=Number(process.env.PORT || 4173)
const ownerCode=!process.env.GOOGLE_CLIENT_ID && process.argv.includes('--local-admin') ? randomBytes(24).toString('base64url'):undefined
const auth=authHandler({port,ownerCode})
if(ownerCode)console.log('Single-use local admin code (10 minutes)',ownerCode)
createServer(async(req,res)=>{
  const path=req.url.split('?')[0]
  if(!await auth(req,res,path))return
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
