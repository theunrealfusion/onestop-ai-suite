const paths = {
 path:'M6 8a3 3 0 1 0 0-6 3 3 0 0 0 0 6Zm12 14a3 3 0 1 0 0-6 3 3 0 0 0 0 6ZM6 8v8a4 4 0 1 0 8 0V8a3 3 0 0 1 6 0v4',
 book:'M12 6Q8 3 2 5v14q6-2 10 1 4-3 10-1V5Q16 3 12 6v14',
 code:'m7 7-5 5 5 5m10-10 5 5-5 5M14 4l-4 16',
 flask:'M9 3h6m-5 0v7l-6 9q-1 2 2 2h12q3 0 2-2l-6-9V3M7 15h10',
 folder:'M2 7V5a1 1 0 0 1 1-1h6l3 3h8q2 0 2 2v9q0 2-2 2H4q-2 0-2-2ZM2 10h20',
 bookmark:'M6 21V5q0-2 2-2h8q2 0 2 2v16l-6-4Z',
 search:'M17 10a7 7 0 1 1-14 0 7 7 0 0 1 14 0Zm-2 5 6 6',
 flame:'M12 22c-9 0-11-9-5-15 0 4 2 4 2 4s4-4 2-9c5 2 10 8 9 13q-1 7-8 7Z',
 panel:'M3 5q0-2 2-2h14q2 0 2 2v14q0 2-2 2H5q-2 0-2-2ZM9 3v18',
 arrow:'M4 12h16m-7-7 7 7-7 7',right:'m9 6 6 6-6 6',down:'m6 9 6 6 6-6',
 clock:'M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0ZM12 6v6l4 2',
 layers:'M12 2 1 8l11 6 11-6Zm-10 11 10 5 10-5M2 17l10 5 10-5',
 database:'M3 6a9 4 0 1 0 18 0 9 4 0 1 0-18 0Zm0 0v12a9 4 0 0 0 18 0V6M3 12a9 4 0 0 0 18 0',
 brain:'M12 5C11 1 6 2 6 6 2 6 2 11 4 12c-4 3 0 7 2 6 0 5 6 4 6 1V5c1-4 6-3 6 1 4 0 4 5 2 6 4 3 0 7-2 6 0 5-6 4-6 1M6 6q0 3 2 3M6 18q0-3 2-3m10-9q0 3-2 3m2 9q0-3-2-3M12 11l-3 1m3-1 3 1',
 bot:'M12 3v4M9 3h3M4 10q0-3 3-3h10q3 0 3 3v7q0 3-3 3H7q-3 0-3-3ZM9 12v3m6-3v3M2 13h2m16 0h2',
 check:'m4 12 5 5L20 6',close:'M5 5l14 14M19 5 5 19',play:'M6 4v16l14-8Z',
 expand:'m8 8 4-4 4 4m-8 8 4 4 4-4',chart:'M4 20v-5m5 5V9m5 11V5m5 15V2',
 cap:'m2 9 10-5 10 5-10 5ZM6 11v6q6 5 12 0v-6M22 9v7',
 library:'M4 4v16M9 4v16M14 6l5 14M4 8h5',
 reset:'M3 4v6h6m-6 0a9 9 0 1 1 1 7',
 notes:'M4 3h16v14l-5 5H4ZM15 22v-5h5M8 8h8m-8 4h5'
}
function icon(name,size=19){
 return '<svg aria-hidden="true" width="'+size+'" height="'+size+'" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="'+paths[name]+'"/></svg>'
}
// A twisted strand of particles, projected from a torus with a rippled radius.
function draw(){
 const canvas=document.querySelector('canvas')
 const c=canvas.getContext('2d')
 c.scale(2,2)
 let seed=10
 const rand=()=> (seed=seed*16807%2147483647)/2147483647
 for(let i=0;i<650;i++){
   const x=rand()*560,y=rand()*300
   c.fillStyle='rgba(190,184,255,'+rand()*.68+')'
   c.fillRect(x,y,rand()*2,rand()*2)
 }
 c.translate(338,148)
 c.rotate(-.42)
 for(let i=0;i<4;i++){
   c.beginPath()
   c.ellipse(0,0,198+i*40,83+i*18,i*.08,0,7)
   c.strokeStyle='rgba(159,147,255,.2)'
   c.stroke()
 }
 const {sin,cos,PI}=Math
 c.globalCompositeOperation='lighter'
 for(let i=0;i<360;i++){
   let u=i*2*PI/360
   for(let j=0;j<92;j++){
     let v=j*2*PI/92+u*1.5
     let r=43+11*cos(3*v-2*u)+9*sin(3*u)
     let R=96+r*cos(v)+16*sin(u*3)
     let x=R*cos(u)*1.23, y=R*sin(u)*.77+r*sin(v)*.64+18*cos(3*u)
     let light=.5+.5*sin(v-u*.5)
     let t=(1+cos(u+.5))/2
     c.fillStyle='rgba('+Math.round(68+115*t)+','+Math.round(70+65*(1-t))+',255,'+(.24+.56*light)+')'
     c.beginPath();c.arc(x,y,.48+.68*light,0,7);c.fill()
   }
 }
}
