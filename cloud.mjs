const endpoints={
 OpenAI:'https://api.openai.com/v1/chat/completions',
 Anthropic:'https://api.anthropic.com/v1/messages',
 Gemini:'https://generativelanguage.googleapis.com/v1beta/models/',
 Groq:'https://api.groq.com/openai/v1/chat/completions',
 Mistral:'https://api.mistral.ai/v1/chat/completions',
 Cohere:'https://api.cohere.com/v2/chat',
 OpenRouter:'https://openrouter.ai/api/v1/chat/completions',
 'Hugging Face':'https://router.huggingface.co/v1/chat/completions'
}
export const providers=Object.keys(endpoints)
export async function generate(request,provider,{secret,model},prompt,limit,signal){
 if(!providers.includes(provider))throw Error('Unsupported provider.')
 let url=endpoints[provider]
 const headers={'Content-Type':'application/json'}
 const messages=[{role:'user',content:prompt}]
 let payload={model,messages,max_tokens:limit}
 if(provider==='Gemini'){
   headers['x-goog-api-key']=secret
   url+=encodeURIComponent(model.replace(/^models\//,''))+':generateContent'
   payload={contents:[{parts:[{text:prompt}]}],generationConfig:{maxOutputTokens:limit}}
 }else if(provider==='Anthropic'){
   headers['x-api-key']=secret
   headers['anthropic-version']='2023-06-01'
 }else{
   headers.Authorization='Bearer '+secret
   if(provider==='OpenAI')payload={model,messages,max_completion_tokens:limit}
 }
 let response
 try{
   response=await request(url,{method:'POST',headers,body:JSON.stringify(payload),redirect:'error',
     signal:AbortSignal.any([AbortSignal.timeout(25000),signal])})
 }catch{throw Error('Provider unavailable or timed out. Check connectivity.')}
 if(!response.ok){
   const errors={401:'Check the saved key.',403:'Access denied.',429:'Quota or rate limit reached.',400:'Check model ID and token budget.',404:'Model unavailable.'}
   throw Error('Provider HTTP '+response.status+'. '+(errors[response.status]||'Request failed.'))
 }
 const data=await response.json().catch(()=>null)
 const parts=provider==='Gemini'?data?.candidates?.[0]?.content?.parts:
   provider==='Anthropic'?data?.content:provider==='Cohere'?data?.message?.content:null
 const text=Array.isArray(parts)?parts.filter(p=>p&&!p.thought).map(p=>p.text).join(''):data?.choices?.[0]?.message?.content
 if(typeof text!=='string'||!text.trim())throw Error('No text returned. Check the model or increase the token budget.')
 return text.replaceAll(secret,'[redacted]').trim().slice(0,8000)
}
