// ETN feasibility experiment. Node.js, no external packages.
function runExperiment(){
  const N=64, B=10000, D=6, TRAIN=16, SEEDS=[11,22,33,44,55];
  function rng(seed){let s=seed>>>0;return ()=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return s/4294967296;};}
  function shuffle(a,r){for(let i=a.length-1;i>0;i--){const j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]];}return a;}
  const id=Array.from({length:N},(_,i)=>i);
  const base=[
    ["add7",x=>(x+7)&63],["xor13",x=>x^13],
    ["rot1",x=>((x<<1)|(x>>5))&63],["mul5",x=>(x*5)&63],
    ["swap",x=>(x&45)|((x&2)<<3)|((x&16)>>3)],
    ["xor42",x=>x^42]
  ].map(([name,f])=>({name,map:id.map(f)}));
  const compose=(a,b)=>a.map(x=>b[x]);
  const key=a=>String.fromCharCode(...a);
  function program(seq){return seq.reduce((a,j)=>compose(a,base[j].map),id);}
  function search(target,train,library){
    const ops=base.concat(library), q=[{map:id,code:[],depth:0}], seen=new Set([key(id)]);
    let count=0,lookups=0;
    const matches=a=>train.every(x=>a[x]===target[x]);
    if(matches(id))return {map:id,code:[],count,lookups,fit:true};
    for(let i=0;i<q.length;i++){
      const p=q[i];if(p.depth>=D)continue;
      for(const op of ops){
        if(count>=B)return {map:null,code:[],count,lookups,fit:false};
        const a=compose(p.map,op.map),k=key(a);count++;lookups+=N;
        if(seen.has(k))continue;
        seen.add(k);
        const code=p.code.concat(op.name);
        if(matches(a))return {map:a,code,count,lookups,fit:true};
        q.push({map:a,code,depth:p.depth+1});
      }
    }
    return {map:null,code:[],count,lookups,fit:false};
  }
  function neural(target,train,r){
    const H=24, bits=id.map(x=>Array.from({length:6},(_,i)=>((x>>i)&1)*2-1));
    const w=Array.from({length:H},()=>Array.from({length:7},()=> (r()-.5)*.6));
    const v=Array.from({length:6},()=>Array.from({length:H+1},()=> (r()-.5)*.6));
    function forward(x){
      const h=w.map(row=>Math.tanh(row[6]+bits[x].reduce((s,b,i)=>s+b*row[i],0)));
      const y=v.map(row=>1/(1+Math.exp(-(row[H]+h.reduce((s,b,i)=>s+b*row[i],0)))));
      return [h,y];
    }
    for(let epoch=0;epoch<120;epoch++){
      for(const x of shuffle(train.slice(),r)){
        const [h,y]=forward(x);
        const e=y.map((p,i)=>p-((target[x]>>i)&1));
        const d=h.map((z,j)=>(1-z*z)*e.reduce((s,a,i)=>s+a*v[i][j],0));
        for(let i=0;i<6;i++){for(let j=0;j<H;j++)v[i][j]-=.06*e[i]*h[j];v[i][H]-=.06*e[i];}
        for(let j=0;j<H;j++){for(let i=0;i<6;i++)w[j][i]-=.06*d[j]*bits[x][i];w[j][6]-=.06*d[j];}
      }
    }
    return {map:id.map(x=>forward(x)[1].reduce((s,p,i)=>s+((p>=.5?1:0)<<i),0)),updates:120*train.length};
  }
  const rows=[];
  for(const seed of SEEDS){
    const r=rng(seed), seen=new Set([key(id),...base.map(o=>key(o.map))]), tasks=[], acquisition=[];
    function newRandom(len){
      for(let j=0;j<10000;j++){
        const seq=Array.from({length:len},()=>Math.floor(r()*base.length)),map=program(seq),k=key(map);
        if(!seen.has(k)){seen.add(k);return {map,seq};}
      }
      throw Error("task generation exhausted");
    }
    for(let j=0;j<5;j++){const t=newRandom(3);acquisition.push(t);tasks.push({...t,phase:"acquire"});}
    const pairs=shuffle(acquisition.flatMap((a,i)=>acquisition.map((b,j)=>[i,j]).filter(p=>p[0]!==p[1])),r);
    for(const [i,j] of pairs){
      const seq=acquisition[i].seq.concat(acquisition[j].seq),map=program(seq),k=key(map);
      if(seen.has(k))continue;seen.add(k);tasks.push({map,seq,phase:"composed"});
      if(tasks.filter(t=>t.phase==="composed").length===8)break;
    }
    if(tasks.filter(t=>t.phase==="composed").length!==8)throw Error("not enough unique compositions");
    for(let j=0;j<8;j++)tasks.push({...newRandom(6),phase:"random"});
    const library=[];
    for(let ti=0;ti<tasks.length;ti++){
      const t=tasks[ti],train=shuffle(id.slice(),r).slice(0,TRAIN),test=id.filter(x=>!train.includes(x));
      const flat=search(t.map,train,[]),etn=search(t.map,train,library),mlp=neural(t.map,train,rng(seed*1000+ti+1));
      for(const [model,out] of [["flat",flat],["etn",etn],["mlp",mlp]]){
        const accuracy=out.map?test.filter(x=>out.map[x]===t.map[x]).length/test.length:0;
        rows.push({seed,task:ti,phase:t.phase,model,accuracy,exact:accuracy===1,fit:out.map?train.every(x=>out.map[x]===t.map[x]):false,candidates:out.count??null,lookupOps:out.lookups??null,updates:out.updates??null,librarySize:model==="etn"?library.length:0,code:out.code??null});
      }
      // Only observed training fit authorizes saving. Never inspect test labels for learning.
      // Freeze library during both evaluation phases to isolate transfer.
      if(t.phase==="acquire"&&etn.fit&&etn.code.length>0&&!library.some(o=>key(o.map)===key(etn.map)))
        library.push({name:"skill"+ti,map:etn.map.slice()});
    }
  }
  const summary={};
  for(const phase of ["acquire","composed","random"])for(const model of ["flat","etn","mlp"]){
    const a=rows.filter(x=>x.phase===phase&&x.model===model);
    summary[phase+"_"+model]={tasks:a.length,exact:a.filter(x=>x.exact).length,accuracy:a.reduce((s,x)=>s+x.accuracy,0)/a.length,meanCandidates:model==="mlp"?null:a.reduce((s,x)=>s+x.candidates,0)/a.length,meanLookupOps:model==="mlp"?null:a.reduce((s,x)=>s+x.lookupOps,0)/a.length};
  }
  return {config:{N,B,D,TRAIN,SEEDS,hidden:24,epochs:120},summary,rows};
}
const result=runExperiment();
console.log(JSON.stringify(result,null,2));
