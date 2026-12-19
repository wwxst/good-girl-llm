// Node.js or plain JS. Fixed protocol: 20 seeds, 256 observations, predict before update.
// Hidden parity of 1-2 bits (stationary), or switches to 3 bits at t=128.
// Compare exact-context KT, sparse parity Bayesian mixture, full parity mixture.
// Success: sparse beats KT by >=0.1 bits in stationary AND uses <= half full mixture candidate updates.
// Negative control: drift; no tuning on test. All start empty, same observations.
function run(){
const rows=[];
for(let seed=1;seed<=20;seed++)for(const drift of [false,true]){
let s=seed; const rnd=()=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return s/4294967296};
const parity=x=>{let p=0;while(x){p^=1;x&=x-1}return p};
const masks=Array.from({length:256},(_,i)=>i);
const sparse=masks.filter(m=>{let n=0;while(m){n++;m&=m-1}return n<=2});
const truth=sparse[1+Math.floor(rnd()*(sparse.length-1))];
const alt=7;const counts=Array.from({length:256},()=>[0,0]);
const models=[sparse,masks].map(ms=>({ms,w:ms.map(()=>1/ms.length),loss:0,ops:0}));
let kt=0;const start=Date.now();
for(let t=0;t<256;t++){
const x=Math.floor(rnd()*256), y=parity(x&(drift&&t>=128?alt:truth))^(rnd()<0.1?1:0);
const c=counts[x];kt-=Math.log2((c[y]+0.5)/(c[0]+c[1]+1));c[y]++;
for(const m of models){
let p=0;for(let j=0;j<m.ms.length;j++){const likelihood=parity(x&m.ms[j])===y?0.9:0.1;m.w[j]*=likelihood;p+=m.w[j];m.ops++}
m.loss-=Math.log2(p);for(let j=0;j<m.ms.length;j++)m.w[j]/=p;
}
}
rows.push({seed,drift,truth,kt:kt/256,sparse:models[0].loss/256,full:models[1].loss/256,sparseUpdates:models[0].ops,fullUpdates:models[1].ops,ms:Date.now()-start});
}
return rows;
}

console.log(JSON.stringify(run(),null,2));
