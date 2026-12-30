const checks=[
 ['Which setting can cut a correct translation short?', 'The output token limit', 'The document ranking weight', 'Generation stops at the token budget even when the sentence is unfinished.'],
 ['A false fact appears in both the document and the answer. What did the literal match establish?', 'The answer repeats the evidence', 'The fact is true', 'Verify the source independently. Retrieval can propagate errors.'],
 ['With semantic weight set to zero, what decides the ranking?', 'Query term coverage', 'Vector similarity', 'The cosine term is multiplied by zero. Synonyms without shared words can be missed.'],
 ['What should enforce the allowed calculator operations?', 'The host application', 'The score from the embedding model', 'A similarity score proposes a tool. Only validated arguments reach its implementation.'],
 ['Why can this agent reject a correct paraphrase?', 'It requires a literal match', 'It always reads all documents', 'The span check sacrifices recall. Test paraphrases separately when evaluating the policy.'],
 ['Why can researchers agree on a wrong answer?', 'They share model weights and may repeat a bias', 'Independent prompts guarantee truth', 'Inspect the original passages and use independent evidence when possible.'],
 ['Can recall be perfect while exact match is low?', 'Yes, a generator can misuse a relevant passage', 'No, both metrics evaluate retrieval', 'Recall measures the retrieved sources. Exact match measures the normalized output against a reference.'],
 ['Why include document contents in the cache key?', 'To avoid serving an answer from an earlier index', 'To force all repeated questions to run inference', 'Changing the evidence must invalidate results. Otherwise a fast response could be stale.']
]
function checkpoint(number){
 const [question,correct,wrong]=checks[number-1]
 const options=number%2?[wrong,correct]:[correct,wrong]
 return `<section class="card"><h3>Knowledge check</h3><p>${question}</p>
 ${options.map(text=>`<button class="answer" onclick="gradePython(this,${number},${text===correct})">${text}</button>`).join('')}
 <p id="verdict" aria-live="polite">Answer to complete this lab.</p></section>`
}
function gradePython(button,number,correct){
 button.parentElement.querySelectorAll('button').forEach(b=>b.className='answer')
 button.classList.add(correct?'good':'bad')
 $('#verdict').textContent=(correct?'Correct. ':'Try again. ')+checks[number-1][3]
 if(correct && !state.pythonChecks.includes(number)){
   state.pythonChecks.push(number)
   const today=dateKey(new Date())
   if(!state.days.includes(today))state.days.push(today)
   save()
   nav()
 }
}
