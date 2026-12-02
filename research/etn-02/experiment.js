// Node.js, no dependencies. ETN-02 search algorithm comparison.
function experiment(){
 const N=64,B=10000,D=6, ids=Array.from({length:N},(_,i)=>i),seeds=[11,22,33,44,55];
 const rng=s=>()=>((s=(Math.imul(s,1664525)+1013904223)>>>0)/4294967296);
 function shuffle(a,r){for(let i=a.length-1;i>0;i--){let j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]];}return a;}
 const key=a=>String.fromCharCode(...a);
 const op=(name,map)=>{let inv=[];map.forEach((y,x)=>inv[y]=x);if(new Set(map).size!==N)throw Error("not permutation");return {name,map,inv};};
 const base=[["add7",x=>(x+7)&63],["xor13",x=>x^13],["rot1",x=>((x<<1)|(x>>5))&63],["mul5",x=>(x*5)&63],["swap",x=>(x&45)|((x&2)<<3)|((x&16)>>3)],["xor42",x=>x^42]].map(([n,f])=>op(n,ids.map(f)));
 const apply=(xs,ops)=>ops.reduce((a,o)=>a.map(x=>o.map[x]),xs);
 function bfs(xs,ys,ops,budget){
  let q=[{v:xs,p:[]}],seen=new Set([key(xs)]),n=0,goal=key(ys);
  if(key(xs)===goal)return {p:[],n};
  for(let i=0;i<q.length;i++){let {v,p}=q[i];if(p.length===D)continue;
   for(const o of ops){if(n>=budget)return {p:null,n};n++;let w=v.map(x=>o.map[x]),k=key(w);if(seen.has(k))continue;let path=p.concat(o);if(k===goal)return {p:path,n};seen.add(k);q.push({v:w,p:path});}
  }return {p:null,n};
 }
 function bidir(xs,ys,ops,budget){
  const front=[new Map([[key(xs),{v:xs,p:[]}]]),new Map([[key(ys),{v:ys,p:[]}]])];
  let layers=[[...front[0].values()],[...front[1].values()]],depth=[0,0],n=0;
  if(key(xs)===key(ys))return {p:[],n};
  while(depth[0]+depth[1]<D&&layers[0].length&&layers[1].length){
   const d=layers[0].length<=layers[1].length?0:1,next=[];
   for(const {v,p} of layers[d])for(const o of ops){
    if(n>=budget)return {p:null,n};n++;
    const w=v.map(x=>(d?o.inv:o.map)[x]),k=key(w);
    if(front[d].has(k))continue;
    const path=d?[o,...p]:[...p,o],other=front[1-d].get(k);
    if(other)return {p:d?[...other.p,...path]:[...path,...other.p],n};
    const node={v:w,p:path};front[d].set(k,node);next.push(node);
   }layers[d]=next;depth[d]++;
  }return {p:null,n};
 }
 function portfolio(xs,ys,lib){
  const a=bfs(xs,ys,base.concat(lib),1000);
  if(a.p)return a;
  const b=bidir(xs,ys,base,B-a.n);return {p:b.p,n:a.n+b.n};
 }
 const rows=[];
 for(const seed of seeds){
  const r=rng(seed),used=new Set([key(ids),...base.map(o=>key(o.map))]);
  function novel(len){for(let t=0;t<100000;t++){const p=Array.from({length:len},()=>base[Math.floor(r()*base.length)]),m=apply(ids,p),k=key(m);if(!used.has(k)){used.add(k);return {p,m};}}throw Error("exhausted");}
  const acquired=[],lib=[];
  for(let i=0;i<5;i++){const t=novel(3),xs=shuffle(ids.slice(),r).slice(0,16),ys=xs.map(x=>t.m[x]),a=bfs(xs,ys,base,B);if(!a.p)throw Error("acquisition failed");lib.push(op("skill"+i,apply(ids,a.p)));acquired.push(t);}
  const tasks=[];
  const pairs=shuffle(acquired.flatMap((_,i)=>acquired.map((_,j)=>[i,j]).filter(([a,b])=>a!==b)),r);
  for(const [i,j] of pairs){const p=acquired[i].p.concat(acquired[j].p),m=apply(ids,p),k=key(m);if(used.has(k))continue;used.add(k);tasks.push({m,phase:"composed"});if(tasks.length===8)break;}
  if(tasks.length!==8)throw Error("too few tasks");
  for(let i=0;i<8;i++)tasks.push({...novel(6),phase:"random"});
  for(const t of tasks)t.xs=shuffle(ids.slice(),r).slice(0,16);
  const large=lib.slice();for(let i=0;i<35;i++){let t=novel(4);large.push(op("distractor"+i,t.m));}
  for(let i=0;i<tasks.length;i++){
   const {m,phase,xs}=tasks[i],ys=xs.map(x=>m[x]),test=ids.filter(x=>!xs.includes(x));
   for(const [model,f] of [["bfs",()=>bfs(xs,ys,base,B)],["bidir",()=>bidir(xs,ys,base,B)],["skill5",()=>bfs(xs,ys,base.concat(lib),B)],["skill40",()=>bfs(xs,ys,base.concat(large),B)],["biSkill5",()=>bidir(xs,ys,base.concat(lib),B)],["biSkill40",()=>bidir(xs,ys,base.concat(large),B)],["portfolio5",()=>portfolio(xs,ys,lib)],["portfolio40",()=>portfolio(xs,ys,large)]]){
    const a=f();if(a.p&&key(apply(xs,a.p))!==key(ys))throw Error("invalid fit");
    const pred=a.p?apply(test,a.p):null,accuracy=pred?pred.filter((y,j)=>y===m[test[j]]).length/test.length:0;
    rows.push({seed,task:i,phase,model,exact:accuracy===1,accuracy,candidates:a.n,code:a.p?.map(o=>o.name)??null});
   }
  }
 }
 const summary={};for(const phase of ["composed","random"])for(const model of [...new Set(rows.map(x=>x.model))]){
  let a=rows.filter(x=>x.phase===phase&&x.model===model);
  summary[phase+"_"+model]={tasks:a.length,exact:a.filter(x=>x.exact).length,meanCandidates:a.reduce((s,x)=>s+x.candidates,0)/a.length,meanAccuracy:a.reduce((s,x)=>s+x.accuracy,0)/a.length};
 }return {config:{N,B,D,seeds,train:16,library:[5,40]},summary,rows};
}
console.log(JSON.stringify(experiment(),null,2));
