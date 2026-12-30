const projects = [
  {title:'Document Q&A',icon:'database',color:'teal', concept:'Build an extractive answer engine. Score local passages against a question and return the original evidence with its source ID. This baseline uses exact words and can miss paraphrases.',
  task:'Replace the handbook with your own facts. Test one answerable and one unrelated query. Add a minimum score and check that partial matches trigger review.',
  run:function(){
  const docs = [
    "Returns are accepted for 30 days",
    "Shipping takes two days",
    "Support opens at nine"
  ]
  const terms = s => s.toLowerCase().match(/[a-z0-9]+/g) || []
  function answer(question) {
    const query = new Set(terms(question).filter(t=>t.length>3))
    const results = docs.map((text,i)=>({
      source:i+1, text,
      score:[...query].filter(t=>terms(text).includes(t)).length
    })).sort((a,b)=>b.score-a.score)
    return results[0]?.score ? results[0] : "Insufficient evidence"
  }
  console.log(answer("How long for returns?"))
  console.log(answer("Which currencies?"))
  }},
  {title:'Research bot',icon:'book',color:'blue',concept:'Assemble an evidence report from local notes. A deterministic planner breaks the topic into questions and collects matching sources. Keep conflicting claims visible for human review.',
  task:'Add a third question and a dated note. Group duplicate claims, retain all source IDs and flag disagreements. Try a topic with no evidence.',
  run:function(){
  const notes = [
    ["guide","Trial lasts 14 days"],
    ["archive","Trial lasts 7 days"],
    ["pricing","Storage includes 5 GB"]
  ]
  for (const topic of ["trial","storage","refunds"]) {
    console.log("Topic:", topic)
    const hits = notes.filter(([,text])=>text.toLowerCase().includes(topic))
    for (const [id,text] of hits) console.log("["+id+"]", text)
    if (!hits.length) console.log("Research needed")
    if (new Set(hits.map(([,t])=>t)).size>1) console.log("Compare claims")
  }
  }},
  {title:'Code assistant',icon:'code',color:'pink',concept:'Build a test harness for candidate patches. Produce a debugging prompt from the first counterexample and compare fixes against the same spec. The candidates here stand in for suggestions from a coding assistant.',
  task:'Support negative numbers and reject non-finite inputs. Add cases before fixing the candidates. Verify the winning patch against a new case.',
  run:function(){
  const spec = "Clamp a finite number to [0,100]"
  const tests = [[-1,0],[0,0],[50,50],[101,100]]
  const patches = [
    x => Math.min(100,x),
    x => Math.min(100,Math.max(0,x))
  ]
  for (const [id,fn] of patches.entries()) {
    const failures = tests.filter(([x,y])=>fn(x)!==y)
    console.log("Patch",id,"failures", failures.length)
    if (failures.length) {
      const [x,y] = failures[0]
      console.log(spec,"Input",x,"expected",y,"got",fn(x),
        "Explain the bug and suggest a minimal fix.")
    }
  }
  }},
  {title:'Capstone · Support triage',icon:'brain',color:'purple',
  concept:'Train a binary classifier from labeled tickets, retrieve a reply and send uncertain cases to a human. This small logistic regression model learns one weight per word. For each example, add the prediction error times the learning rate to each active weight. The sigmoid maps the sum of weights to a score between zero and one.',
  task:'Run the baseline and inspect “invoice login”. Add a conflicting ticket to the review tests. Compare two thresholds on validation cases, freeze the policy, then evaluate on fresh tickets. Report automatic coverage alongside errors. The scores are uncalibrated.',
  run:function(){
  // 0 = access, 1 = billing. Binary features indicate word presence.
  const train = [
    ["login password",0], ["reset password",0], ["login help",0],
    ["invoice payment",1], ["invoice help",1], ["refund payment",1]
  ]
  const words = text => [...new Set(text.toLowerCase().match(/[a-z]+/g))]
  const weights = new Map()
  function predict(text) {
    const sum = words(text).reduce((s,w)=>s+(weights.get(w)||0),0)
    return 1/(1+Math.exp(-sum))
  }
  for (let epoch=0; epoch<50; epoch++) {
    for (const [text,y] of train) {
      const update = 0.2 * (y-predict(text))
      for (const w of words(text)) weights.set(w,(weights.get(w)||0)+update)
    }
  }
  const replies = ["Open account recovery","Open billing history"]
  const threshold = 0.8
  const validation = [
    ["login issue",0],["new invoice",1],
    ["invoice login",null],["where is shipping",null]
  ]
  let handled=0, errors=0
  for (const [text,expected] of validation) {
    const score = predict(text)
    const label = score>=threshold ? 1 : score<=1-threshold ? 0 : null
    if (label!==null) {
      handled++
      if (label!==expected) errors++
    }
    console.log(text,score.toFixed(3),replies[label] ?? "Human review")
  }
  console.log("Coverage",handled/validation.length,"automatic errors",errors)
  }}
]
for (const p of projects) p.code=p.run.toString().split('\n').slice(1,-1).map(s=>s.slice(2)).join('\n')
if (typeof module !== 'undefined') module.exports = projects
