unit('Embeddings & retrieval','database','teal','Retrieval-augmented generation for knowledge-intensive NLP tasks','2005.11401')
lesson('Compare embedding vectors',10,
'An embedding represents an item with numbers. Learned text embeddings can place related passages close together. Cosine similarity measures directional alignment by dividing a dot product by both vector lengths.',
'Imagine two hand-built axes measuring relevance to code and cooking. A long vector can have a large dot product simply because of its length. Normalization removes that advantage.',
'Multiply both coordinates of the second vector by ten. Compare the raw dot product with cosine.',function(){
  const q = [1,0]
  for (const v of [[1,1],[2,8],[3,0]]) {
    const dot = q[0]*v[0]+q[1]*v[1]
    const cosine = dot / (Math.hypot(...q)*Math.hypot(...v))
    console.log(v,"dot",dot,"cosine",cosine)
  }
},'What happens to cosine under positive rescaling?', 'It stays fixed','It increases with length','The scale cancels between numerator and denominator. A zero vector needs separate handling.')
lesson('Chunk a document',8,
'Retrieval systems often index passages smaller than whole documents. Short chunks can isolate facts but lose context. Large chunks can include distracting details.',
'A sliding window repeats some words so a fact crossing a boundary may remain intact. Store the document ID and start offset with each chunk to trace the result.',
'Find a window containing “reset link expires”. Compare overlap 0 and 2.',function(){
  const words = "your account reset link expires after ten minutes".split(" ")
  const size = 4, overlap = 0
  if (overlap < 0 || overlap >= size) throw Error("Invalid overlap")
  for (let i=0; i<words.length; i+=size-overlap) {
    console.log(i, words.slice(i,i+size).join(" "))
    if (i+size>=words.length) break
  }
},'What is one cost of overlap?', 'More repeated content in the index','Loss of every boundary fact','Overlap can improve coverage but increases storage and may return near duplicates.')
lesson('Rank passages for RAG',12,
'Retrieval-augmented generation supplies selected evidence to a generator. Debug retrieval separately first. A transparent baseline counts distinct shared terms between query and passage.',
'Exact matching is useful for product codes but can miss synonyms. Compare retrieved passages against known relevant IDs before replacing this baseline with dense retrieval.',
'Search for “password recovery” and then “reset link”. Inspect ties and zero scores.',function(){
  const docs = ["reset link expires", "shipping takes days", "reset email"]
  const query = "reset link"
  const terms = [...new Set(query.split(" "))]
  const hits = docs.map((text,id)=>({
    id,text,score:terms.filter(t=>text.split(" ").includes(t)).length
  }))
  console.log(hits.sort((a,b)=>b.score-a.score))
},'A correct source never reaches the prompt. What should you inspect first?', 'Retrieval and filtering','Sampling temperature','A generator cannot cite missing evidence reliably. Log selected IDs and scores for diagnosis.')
lesson('Measure retrieval quality',10,
'Recall at k measures the fraction of all relevant passages present in the first k results. Precision at k measures the fraction of those k results that are relevant.',
'If two passages are relevant and only one appears among the top three, recall is one half and precision is one third. Compute metrics per query and inspect difficult slices.',
'Try k from 1 to 5. Find the smallest budget with full recall.',function(){
  const relevant = [2,5], ranked = [2,1,4,5,3]
  const k = 3
  const hits = ranked.slice(0,k).filter(id=>relevant.includes(id))
  console.log("Recall", hits.length/relevant.length)
  console.log("Precision", hits.length/k)
},'Can adding one irrelevant result reduce recall for a fixed ranking?', 'No, the existing hits remain','Yes, every metric drops','Precision can drop while recall stays fixed. More context also increases input cost.')

unit('Prompts, tools & agents','bot','orange','ReAct and language model tool use','2210.03629')
lesson('Design a prompt contract',8,
'Treat a prompt as an interface. Define the task, provide relevant evidence, specify an output shape and state what to do when evidence is missing.',
'Build a support classification request from separate instructions and data. A worked example clarifies an ambiguous boundary. The lab constructs messages locally without calling a model.',
'Add a billing example. Try an ambiguous ticket and decide which label the contract allows.',function(){
  const ticket = "I cannot sign in"
  const messages = [
    {role:"system",content:"Classify as access, billing or unknown. Return one label. If ambiguous use unknown."},
    {role:"user",content:"Forgot my password"},
    {role:"assistant",content:"access"},
    {role:"user",content:ticket}
  ]
  console.log(messages)
},'How should an application handle an unexpected label?', 'Validate and route to a fallback','Assume the model followed instructions','Explicit instructions help communicate intent. Application logic must still handle invalid outputs.')
lesson('Validate structured outputs',10,
'Parsing JSON proves that text follows a syntax. A contract also checks fields, types, permitted values and business constraints before use.',
'A ticket router accepts a supported label and a numeric score in [0,1]. A score supplied by a model is a claim. Measure calibration on labeled data before treating it as a probability.',
'Add a valid billing case and a score of 2. Verify that malformed input does not stop the batch.',function(){
  const samples = ['{"label":"access","score":0.8}', 'null','bad','{"label":"billing","score":"1"}']
  for (const raw of samples) {
    try {
      const x = JSON.parse(raw)
      const ok = ["access","billing"].includes(x?.label)
        && Number.isFinite(x.score) && x.score>=0 && x.score<=1
      console.log(raw,ok ? "accepted" : "review")
    } catch { console.log("Malformed JSON") }
  }
},'Should the string "1" pass this contract?', 'No, it has the wrong type','Yes, it looks numeric','Implicit conversion hides upstream problems. Make any normalization explicit and test it.')
lesson('Route a tool call',12,
'A tool-using model can propose a function and arguments. The application decides whether the operation is available and permitted, executes it and returns an observation.',
'This mock dispatcher exposes one read-only catalog lookup. Treat the call as untrusted input. Real deployments also check access rights for the current user and record outcomes.',
'Change the tool to “delete” and then try a missing product. Compare denied and missing results.',function(){
  const catalog = new Map([["A1",42]])
  const call = {tool:"price", id:"A1"}
  if (call.tool !== "price" || typeof call.id !== "string") {
    console.log("Denied")
  } else {
    console.log(catalog.get(call.id) ?? "No such product")
  }
},'Who enforces permission to use a tool?', 'The host application','The generated tool name','A model proposal carries no authority. Check permissions before any side effect.')
lesson('Build a bounded agent loop',15,
'An agent observes state, chooses an action, receives a result and repeats. A simple deterministic policy makes the control flow visible before introducing a model.',
'Follow references through a local handbook. Track visited pages to detect cycles and enforce an independent step budget. In a larger workflow each specialist should return evidence and a clear stop status.',
'Lower the budget to 2. Then restore it and point help back to home to create a cycle.',function(){
  const pages = {home:"help",help:"returns",returns:"30 days"}
  let page = "home", status = "Budget exhausted"
  const seen = new Set()
  for (let step=0; step<4; step++) {
    if (seen.has(page)) { status="Cycle"; break }
    seen.add(page)
    console.log("Read",page)
    const value = pages[page]
    if (!Object.hasOwn(pages,value)) { status=value; break }
    page=value
  }
  console.log(status)
},'Why keep a budget if cycles are detected?', 'A long chain can contain unique states','Cycle detection limits all chains','Budgets cap work even when every action is distinct. Production loops also need time and cost limits.')

unit('AI-assisted development & evaluation','code','pink','Evaluating large language models trained on code','2107.03374')
lesson('Turn a spec into tests',10,
'Before asking a coding assistant for a patch, turn the desired behavior into examples. Include a normal case, a boundary and an invalid input. Ask for a minimal change and run independent tests.',
'The spec says “free delivery starts at 50”. A plausible implementation uses a strict inequality. Tests around the threshold reveal the discrepancy.',
'Fix the comparison and add a decimal amount just below 50. Keep invalid inputs ineligible.',function(){
  const free = amount => Number.isFinite(amount) && amount > 50
  for (const [x,want] of [[49,false],[50,true],[51,true],[null,false]]) {
    console.log(x, free(x)===want ? "pass" : "FAIL")
  }
},'Which case exposes the original defect?', '50','51','Both implementations agree away from the boundary. Keep the failing example as a regression test.')
lesson('Review a generated patch',12,
'Ask for assumptions and review a diff against invariants. A refactor should preserve behavior unless the spec explicitly changes. Compare candidate and reference on tricky inputs.',
'A default page size of 20 applies only when the value is missing. Zero means return metadata alone. A truthiness check silently overwrites zero.',
'Use the nullish coalescing operator ?? in the candidate. Check for differences again.',function(){
  const reference = n => n == null ? 20 : n
  const candidate = n => n || 20
  const cases = [0,1,20,undefined,null]
  console.log("Mismatches", cases.filter(n=>reference(n)!==candidate(n)))
},'Why include zero?', 'It is valid but falsy','It is missing','Use explicit domain rules. Matching the old code does not catch bugs shared by both versions.')
lesson('Evaluate a classifier',15,
'Measure a model against independently labeled cases. Precision asks how often a positive prediction is right. Recall asks how many real positives are found.',
'For a review queue, false positives consume attention while false negatives miss issues. Choose a threshold on validation data using those costs. Evaluate once on a frozen test set.',
'Compare 0.5 and 0.8. Which threshold catches all positives? Add a negative with score 0.95.',function(){
  const rows = [[0.9,1],[0.7,0],[0.6,1],[0.1,0]]
  const threshold = 0.5
  const flagged = rows.filter(([p])=>p>=threshold)
  const tp = flagged.filter(([,y])=>y).length
  console.log("Precision",flagged.length ? tp/flagged.length : "undefined")
  console.log("Recall",tp/rows.filter(([,y])=>y).length)
},'What is the original recall at 0.8?', 'One half','One','The model finds one of two positives. Its perfect precision at this threshold hides the miss.')
lesson('Ship with a release gate',12,
'Version prompts, model settings and evaluation data together. Compare a candidate with the deployed baseline on quality, cost and tail latency. A mean can hide slow requests.',
'The nearest-rank 95th percentile selects the value at rank ceil(0.95 × count) after sorting. With only ten samples this is the maximum. Production estimates need much larger representative samples.',
'Replace the slow request with 320. Then lower quality. Check that either regression blocks release.',function(){
  const times = [120,100,170,140,180,110,220,200,150,900]
  const quality = 0.92, baseline = 0.91
  times.sort((a,b)=>a-b)
  const p95 = times[Math.ceil(0.95*times.length)-1]
  console.log("p95 ms",p95)
  console.log(quality>=baseline && p95<=500 ? "Stage rollout" : "Hold")
},'What follows a passing offline evaluation?', 'A monitored rollout with rollback criteria','Immediate unrestricted deployment','Offline cases cannot cover every input. Watch live failure rates and keep a known good version available.')
const lessons = modules.flatMap(m=>m.lessons)
