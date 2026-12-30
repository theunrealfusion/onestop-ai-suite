const modules = []
function unit(title,icon,color,paper,id){
  modules.push({title,icon,color,paper,url:'https://arxiv.org/abs/'+id,lessons:[]})
}
function lesson(title,minutes,concept,example,task,run,question,correct,wrong,reason){
  const group = modules.at(-1)
  const code = run.toString().split('\n').slice(1,-1).map(s=>s.slice(2)).join('\n')
  group.lessons.push({title,minutes,concept,example,task,code,question,correct,wrong,reason,group})
}
unit('AI foundations','brain','purple','Scaling laws for neural language models','2001.08361')
lesson('How machines learn',8,
'A model is a rule with adjustable numbers called parameters. Training uses examples to choose those numbers. During inference we apply the learned rule to a new input.',
'Imagine estimating batch time from file count. Two files take six seconds. Our model predicts w × file count. For w = 2 the prediction is four. Squaring the difference gives a loss of four. Try several slopes and check the winner on a separate batch.',
'Run the baseline. Add 3 to the candidate slopes and predict the new loss. Then change the test time to 14. Does zero training loss guarantee a perfect prediction?',function(){
  const slopes = [1, 2, 4]
  const loss = w => (w * 2 - 6) ** 2
  for (const w of slopes) console.log("Slope", w, "loss", loss(w))
  const best = slopes.sort((a,b) => loss(a)-loss(b))[0]
  const testTime = 12
  console.log("Best slope:", best)
  console.log("4 files:", best * 4, "actual:", testTime)
},'Why keep the four-file batch separate?', 'To check performance on unseen data','To make the training loss smaller','Selecting the slope on that batch would turn it into tuning data. One test case is useful for debugging but weak evidence of generalization.')
lesson('Gradient descent from scratch',12,
'Searching every weight is impractical. A derivative measures how a small weight change affects loss. Moving against the derivative takes us downhill for a sufficiently small step.',
'For input 2 and target 6, loss is (2w − 6)². The chain rule gives a gradient of 4(2w − 6). At zero the gradient is −24. With learning rate 0.1 our first update adds 2.4.',
'Compare rates 0.1, 0.25 and 0.3. Watch the distance from w = 3.',function(){
  let w = 0
  const rate = 0.1
  for (let step = 1; step <= 8; step++) {
    w -= rate * 4 * (2*w - 6)
    console.log(step, "weight", w.toFixed(4), "loss", (2*w-6)**2)
  }
},'What happens at a rate of 0.25 starting from zero?', 'The weight alternates between 6 and 0','The weight settles at 3','The update becomes w ← 6 − w. Overshooting can prevent learning even with correct gradients.')
lesson('Build a tiny neural network',15,
'A neuron computes a weighted sum plus a bias, then applies an activation. ReLU keeps positive values and clips negative values to zero. A hidden layer can combine these bends.',
'Exclusive OR returns one when exactly one input is on. Let s count active inputs. ReLU(s) − 2 × ReLU(s − 1) rises to one then falls to zero. Here we handpick weights to inspect the forward pass.',
'Replace ReLU with x => x. Compare all four predictions and restore the bend.',function(){
  const relu = x => Math.max(0,x)
  for (const a of [0,1]) for (const b of [0,1]) {
    const h1 = relu(a+b)
    const h2 = relu(a+b-1)
    console.log(a,b,"=>", h1 - 2*h2)
  }
},'What lets these layers express a bend?', 'The nonlinear activation','Stacking linear sums alone','Composing affine layers still gives an affine function. Backpropagation computes gradients through the layers so training can adjust the weights.')
lesson('Overfitting and generalization',10,
'An expressive model can memorize examples. Compare models on a validation split. Reserve a final test split for an independent estimate once decisions are fixed.',
'A lookup table predicts known keys exactly and returns zero elsewhere. A line misses one noisy observation but follows the trend. Mean absolute error averages the magnitudes of misses.',
'Replace validation rows with training rows. How could duplicates hide a poor model?',function(){
  const train = [[1,2],[2,5],[3,6]]
  const validation = [[4,8],[5,10]]
  const memory = new Map(train)
  for (const model of [x => memory.get(x) ?? 0, x => 2*x]) {
    const error = rows => rows.reduce((s,[x,y]) =>
      s + Math.abs(model(x)-y),0) / rows.length
    console.log("Train",error(train),"Validation",error(validation))
  }
},'Which wins on the original validation set?', 'The line','The lookup table','The line captures the trend. Split related records by user or time when random splitting could leak information.')

unit('Language models & transformers','layers','blue','Attention is all you need','1706.03762')
lesson('From text to tokens',8,
'Language models consume integer IDs. A subword vocabulary can reuse frequent pieces while representing unusual words with more pieces. Counts depend on the tokenizer and whitespace.',
'This greedy tokenizer takes the longest matching prefix or falls back to a character. Byte-pair encoding instead learns merge rules from frequent neighboring pairs.',
'Add "learning" to the vocabulary. Compare counts and check that joining the pieces recovers the input.',function(){
  const vocab = ["learn","ing","re"," "]
  let text = "learning relearning"
  const tokens = []
  while (text.length) {
    const piece = vocab.filter(p=>p && text.startsWith(p))
      .sort((a,b)=>b.length-a.length)[0] || text[0]
    tokens.push(piece)
    text = text.slice(piece.length)
  }
  console.log(tokens, tokens.length, tokens.join(""))
},'Does a word always consume one token?', 'It depends on vocabulary and segmentation','Yes, whitespace defines every token','Even the same word with a leading space can have a different encoding.')
lesson('Train a next-token model',12,
'Autoregressive generation predicts one token at a time, appends it and repeats. A bigram model uses only the preceding token. Train one by counting adjacent pairs and normalizing each row.',
'In “we build we test we build”, build follows we twice out of three times. A transformer can condition on a longer prefix and share learned features across contexts.',
'Append “we test” to the corpus. Check the distribution, then try an unseen prefix.',function(){
  const words = "we build we test we build".split(" ")
  const prefix = "we"
  const next = words.filter((_,i)=>words[i-1] === prefix)
  if (!next.length) console.log("Unseen prefix")
  for (const token of new Set(next)) {
    console.log(token, next.filter(t=>t===token).length / next.length)
  }
},'What information does a bigram discard?', 'Context before the preceding token','The frequency of adjacent pairs','Two sentences ending in the same token receive the same distribution in this model.')
lesson('Temperature and sampling',10,
'Logits are raw scores. Softmax exponentiates and normalizes them into probabilities. Dividing logits by a positive temperature changes how strongly the highest scores dominate.',
'Subtract the maximum before exponentiating to avoid overflow. The common factor cancels. Display probabilities to compare settings without random sampling noise.',
'Try temperatures 0.2 and 3. Check the sum and the rank of the top choice.',function(){
  const temperature = 1
  const scores = [4,3,1]
  if (temperature <= 0) throw Error("Use a positive temperature")
  const weights = scores.map(x=>Math.exp((x-Math.max(...scores))/temperature))
  const total = weights.reduce((a,b)=>a+b)
  console.log(weights.map(x=>x/total))
},'What does a higher temperature do here?', 'Spreads probability more evenly','Guarantees factual output','The score gaps shrink after scaling. Sampling controls diversity and cannot establish truth.')
lesson('Self-attention step by step',15,
'Each position produces a query, key and value. Compare one query with visible keys by dot product, divide by the square root of key width, and apply softmax. The weights mix values into a context vector.',
'Here a two-dimensional query attends to two keys with scalar values. In a causal decoder, future positions are masked before normalization to prevent looking ahead during training.',
'Swap the query to [0,2]. Predict which value dominates. Then try a zero query.',function(){
  const q = [2,0], keys = [[1,0],[0,1]], values = [10,30]
  const scores = keys.map(([x,y])=>(q[0]*x+q[1]*y)/Math.sqrt(2))
  const exp = scores.map(s=>Math.exp(s-Math.max(...scores)))
  const weights = exp.map(x=>x/exp.reduce((a,b)=>a+b))
  console.log("Weights", weights)
  console.log("Context",weights.reduce((s,w,i)=>s+w*values[i],0))
},'What context does a zero query produce here?', '20','0','Equal scores give equal weights. The result is the mean of the values.')
