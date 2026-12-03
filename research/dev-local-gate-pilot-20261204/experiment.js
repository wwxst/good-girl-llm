function run(){
const rows=[]; const seeds=Array.from({length:20},(_,i)=>450+i);
const rng=s=>()=>((s=(Math.imul(s,1664525)+1013904223)>>>0)/4294967296);
const argmax=a=>a.indexOf(Math.max(...a));
for(const seed of seeds)for(const scenario of ["stable","local","random"]) {
const r=rng(seed), A=Array.from({length:16},(_,i)=>((i>>3)*2+((i%4)>>1)+Math.floor(r()*4)*0)%4);
const B=A.map((a,i)=>scenario==="random"?Math.floor(r()*4):scenario==="local"&&i<4?(a+1)%4:a);
const seq=Array.from({length:384},(_,t)=>{let x=Math.floor(r()*16),a=Math.floor(r()*4),y=(t<192||t>=288?A:B)[x]===a;return [x,a,Number(r()<.2?!y:y)]});
for(const model of ["table","decay","pooled","local_gate","local_archive"]){
let counts=Array.from({length:16},()=>Array.from({length:4},()=>[0,0])), pool=Array.from({length:4},()=>Array.from({length:4},()=>[0,0]));
let archive=Array.from({length:16},()=>Array.from({length:4},()=>[0,0])), gate=Array(16).fill(0);
const group=x=>((x>>3)*2+((x%4)>>1));
const prob=c=>(c[0]+1)/(c[1]+2);
function predict(x){return Array.from({length:4},(_,a)=>{
let l=prob(counts[x][a]),p=prob(pool[group(x)][a]);
if(model==="table"||model==="decay")return l;
if(model==="pooled")return p;
let w=Math.min(1,Math.max(0,gate[x]/3));return (1-w)*p+w*l;
});}
for(let t=0;t<384;t++){
let [x,a,y]=seq[t],p=prob(pool[group(x)][a]),l=prob(counts[x][a]);
if(model==="local_gate"||model==="local_archive"){
gate[x]=Math.max(0,Math.min(6,gate[x]+(y?Math.log(l/p):Math.log((1-l)/(1-p)))));
}
if(model==="decay"||model.startsWith("local"))for(const c of counts[x]){c[0]*=.85;c[1]*=.85;}
if(model==="local_archive"){
// fixed slow memory, mixed into local evidence only when predictive on current feedback
let q=prob(archive[x][a]);if((y?q:1-q)>(y?l:1-l)+.15){for(let j=0;j<4;j++){counts[x][j][0]+=.15*archive[x][j][0];counts[x][j][1]+=.15*archive[x][j][1];}}
for(const c of archive[x]){c[0]*=.995;c[1]*=.995;}archive[x][a][0]+=y;archive[x][a][1]++;
}
counts[x][a][0]+=y;counts[x][a][1]++;
// shared evidence update is downweighted for detected exceptions
let w=model.startsWith("local")?1-Math.min(1,gate[x]/3):1;
pool[group(x)][a][0]+=w*y;pool[group(x)][a][1]+=w;
if([191,287,383].includes(t)){
let target=t===287?B:A, pred=target.map((_,i)=>argmax(predict(i)));
rows.push({seed,scenario,model,t:t+1,changed:pred.slice(0,4).filter((v,i)=>v===target[i]).length/4,other:pred.slice(4).filter((v,i)=>v===target[i+4]).length/12});
}
}
}
}
const summary={};for(const z of rows){let k=[z.scenario,z.model,z.t].join("/");let a=summary[k]??={n:0,changed:0,other:0};a.n++;a.changed+=z.changed/20;a.other+=z.other/20;}
return {rows,summary};
}
console.log(JSON.stringify(run(),null,2));
