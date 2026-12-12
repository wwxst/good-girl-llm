// Node.js: node experiment.js > raw.json
function experiment(){
function rng(s){return ()=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return s/4294967296}}
const methods=['entropy','greedy','depth2','depth3','adaptive'], rows=[];
for(const noise of [0,0.15]) for(let seed=8100;seed<8120;seed++){
 const r=rng(seed), stats=Object.fromEntries(methods.map(m=>[m,{wins:0,evals:0,ms:0}]));
 for(let t=0;t<40;t++){
  const n=8, p=Array.from({length:n},()=>0.1+r()**2);let sum=p.reduce((a,b)=>a+b);for(let i=0;i<n;i++)p[i]/=sum;
  let u=r(),truth=0;while(truth<n-1&&u>p[truth])u-=p[truth++];
  const qs=[1,2,4,8,16,32,64,128];while(qs.length<12){let q=1+Math.floor(r()*254);if(!qs.includes(q))qs.push(q)}
  const flips=Array.from({length:3},()=>r()<noise);
  for(const m of methods){
   const start=Date.now();let b=p.slice(),count=0;
   function split(w,q){count++;let a=[],c=[];for(let i=0;i<n;i++){let f=(q>>i&1)?1-noise:noise;a.push(w[i]*f);c.push(w[i]*(1-f))}return [a,c]}
   function value(w,d){if(!d)return Math.max(...w);let best=0;for(const q of qs){const [a,c]=split(w,q);best=Math.max(best,value(a,d-1)+value(c,d-1))}return best}
   for(let step=0;step<3;step++){
    let d=m==='depth3'?3-step:m==='depth2'?Math.min(2,3-step):m==='adaptive'&&Math.max(...b)<0.7?Math.min(2,3-step):1;
    let best=-Infinity,chosen=0;
    for(const q of qs){let [a,c]=split(b,q),v;if(m==='entropy'){let z=a.reduce((x,y)=>x+y);v=z>0&&z<1?-z*Math.log(z)-(1-z)*Math.log(1-z):0}else v=value(a,d-1)+value(c,d-1);if(v>best+1e-12){best=v;chosen=q}}
    let [a,c]=split(b,chosen);b=Boolean(chosen>>truth&1)!==flips[step]?a:c;let z=b.reduce((x,y)=>x+y);b=b.map(x=>x/z);
   }
   stats[m].wins+=Number(b.indexOf(Math.max(...b))===truth);stats[m].evals+=count;stats[m].ms+=Date.now()-start;
  }
 }
 rows.push({noise,seed,tasks:40,stats});
}
return rows;
}
console.log(JSON.stringify(experiment(),null,2));
