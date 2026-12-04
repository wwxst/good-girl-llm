function experiment(){
const seeds=Array.from({length:20},(_,i)=>680+i), S=16,A=4,T=32, rows=[];
const rng=s=>()=>((s=(Math.imul(s,1664525)+1013904223)>>>0)/4294967296);
const mean=a=>a.reduce((s,x)=>s+x,0)/a.length;
for(const seed of seeds)for(const noise of [0,.2])for(const scenario of ["return","novel","stable"]){
 const r=rng(seed), maps=Array.from({length:3},()=>Array.from({length:S},()=>Math.floor(r()*A)));
 // Learn archive from scalar feedback, not oracle labels. Two independent source tasks, known boundaries only during acquisition.
 const counts=maps.slice(0,2).map(m=>Array.from({length:S},(_,s)=>Array.from({length:A},(_,a)=>{let k=0;for(let j=0;j<8;j++)k+=Number((a===m[s])!==(r()<noise));return k;})));
 const archive=counts.map(c=>c.map(v=>v.indexOf(Math.max(...v))));
 const target=maps[scenario==="return"?0:scenario==="novel"?2:1];
 const uniforms=Array.from({length:T},()=>r()), flips=Array.from({length:T},()=>r()<noise);
 for(const method of ["random","disagreement","information","uniform_scan"]){
  let p=[.25,.25,.5], seen=Array(S*A).fill(0), steps=[], local=Array.from({length:S},()=>Array(A).fill(0));
  // Unknown hypothesis uses independent uniform action identity per state, updated by observations.
  let unknown=Array.from({length:S},()=>Array(A).fill(.25));
  const err=Math.max(.01,noise), H=x=>x>0&&x<1?-x*Math.log2(x)-(1-x)*Math.log2(1-x):0;
  for(let t=0;t<T;t++){
   let scores=[];
   for(let s=0;s<S;s++)for(let a=0;a<A;a++){
    const q=[0,1].map(k=>archive[k][s]===a?1-err:err).concat(err+(1-2*err)*unknown[s][a]);
    const pred=q.reduce((v,x,k)=>v+x*p[k],0);
    scores.push(method==="information"?H(pred)-q.reduce((v,x,k)=>v+p[k]*H(x),0):method==="disagreement"?Number(archive[0][s]!==archive[1][s]&&(archive[0][s]===a||archive[1][s]===a))-.01*seen[s*A+a]:method==="uniform_scan"?-seen[s*A+a]:0);
   }
   const best=Math.max(...scores), choices=scores.map((v,i)=>Math.abs(v-best)<1e-10?i:-1).filter(i=>i>=0), idx=choices[Math.floor(uniforms[t]*choices.length)],s=Math.floor(idx/A),a=idx%A;
   seen[idx]++;const y=Number((target[s]===a)!==flips[t]);
   const q=[0,1].map(k=>archive[k][s]===a?1-err:err).concat(err+(1-2*err)*unknown[s][a]);
   p=p.map((v,k)=>v*(y?q[k]:1-q[k]));let z=p.reduce((x,y)=>x+y,0);p=p.map(v=>v/z);
   unknown[s]=unknown[s].map((v,k)=>v*(y?(k===a?1-err:err):(k===a?err:1-err)));z=unknown[s].reduce((x,y)=>x+y,0);unknown[s]=unknown[s].map(v=>v/z);
   const pick=p.indexOf(Math.max(...p)), truth=scenario==="return"?0:scenario==="stable"?1:2;
   const accuracy=mean(target.map((v,s)=>Number(v===(pick===2?unknown[s].indexOf(Math.max(...unknown[s])):archive[pick][s]))));
   steps.push({t:t+1,s,a,y,p:p.slice(),correct:pick===truth,accuracy});
  }
  rows.push({seed,noise,scenario,method,archiveAccuracy:archive.map((m,k)=>mean(m.map((v,s)=>Number(v===maps[k][s])))),steps});
 }
}
const summary={};for(const noise of [0,.2])for(const scenario of ["return","novel","stable"])for(const method of ["random","disagreement","information","uniform_scan"]){const a=rows.filter(r=>r.noise===noise&&r.scenario===scenario&&r.method===method);summary[[noise,scenario,method].join("/")]=[4,8,16,32].map(t=>({t,identity:mean(a.map(r=>Number(r.steps[t-1].correct))),accuracy:mean(a.map(r=>r.steps[t-1].accuracy))}));}
return {config:{seeds,S,A,T,sourceTrialsPerPair:8,prior:[.25,.25,.5]},summary,rows};
}
console.log(JSON.stringify(experiment()));
