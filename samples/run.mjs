import projects from '../app/projects.js'
const id=Number(process.argv[2])
if(!Number.isInteger(id)||!projects[id-1]){
  console.log('Choose a project with node samples/run.mjs NUMBER')
  projects.forEach((p,i)=>console.log(i+1,p.title))
  if(process.argv[2])process.exitCode=1
}else{
  const project=projects[id-1]
  console.log(project.title+'\n')
  project.run()
  console.log('\nTry it yourself\n'+project.task)
}
