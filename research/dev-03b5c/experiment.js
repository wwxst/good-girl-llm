function b5c(seeds){
 // 任务边界仅在源任务之间及新任务开始时提供；新任务内部没有变点标签。
 const cfg={seeds,noise:[0,.2],rules:["shared","new_combination","regroup","random"],sourceTasks:6,sourceSteps:192,train:384,adapt:384,checkpoints:[24,96,384],assumedNoise:.15,localDecay:.94,globalDecay:.997,detectorThreshold:3,priorFloor:.1,models:["table","partition","transfer","transfer_wrong","local","global","detect","transfer_detect","mlp","mlp_transfer"]};
 const rng=seed=>{let s=seed>>>0;return ()=>{s=(s+0x6D2B79F5)>>>0;let t=Math.imul(s^(s>>>15),1|s);t^=t+Math.imul(t^(t>>>7),61|t);return ((t^(t>>>14))>>>0)/4294967296}};
 const four=[0,1,2,3],ids=Array.from({length:16},(_,i)=>i),shuffle=(a,r)=>{a=[...a];for(let i=a.length-1;i>0;i--){let j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]]}return a};
 const part=[];function gen(a){if(a.length===4){part.push(a);return}for(let j=0;j<=Math.max(-1,...a)+1;j++)gen([...a,j])}gen([]);
 const rect=[],rectMap=new Map(),groups=part.flatMap(c=>part.map(s=>{let n=1+Math.max(...s),k=(1+Math.max(...c))*n,assign=ids.map(i=>n*c[i>>2]+s[i&3]);let cells=Array.from({length:k},(_,j)=>ids.filter(i=>assign[i]===j)),r=cells.map(c=>{let key=c.join(",");if(!rectMap.has(key)){rectMap.set(key,rect.length);rect.push(c)}return rectMap.get(key)});return {c,s,k,assign,r}}));
 const uniform=groups.map(()=>1/groups.length),norm=l=>{let m=Math.max(...l),p=l.map(x=>Math.exp(x-m)),z=p.reduce((a,b)=>a+b,0);return {p:p.map(x=>x/z),e:m+Math.log(z)}};
 const likelihood=(k,a,y)=>Math.log((k===a)===Boolean(y)?1-cfg.assumedNoise:cfg.assumedNoise);
 function update(L,i,a,y){for(let k=0;k<4;k++)L[4*i+k]+=likelihood(k,a,y)}
 function predict(L,prior){
  const cache=rect.map(c=>norm(four.map(a=>c.reduce((z,i)=>z+L[4*i+a],0))));
  const e=groups.map(g=>g.r.reduce((z,j)=>z+cache[j].e-Math.log(4),0)),w=norm(e.map((v,i)=>v+Math.log(Math.max(1e-300,prior[i])))).p,p=ids.map(()=>[0,0,0,0]);
  for(let j=0;j<groups.length;j++)for(let i=0;i<16;i++)for(let a=0;a<4;a++)p[i][a]+=w[j]*cache[groups[j].r[groups[j].assign[i]]].p[a];
  return {p,w,e};
 }
 const table=L=>ids.map(i=>norm(four.map(a=>L[4*i+a])).p);
 const metric=(p,set,truth)=>{let g=0,pr=0;for(let i of set){let a=truth[i],m=Math.max(...p[i]),ties=p[i].filter(x=>Math.abs(x-m)<1e-10).length;g+=Math.abs(p[i][a]-m)<1e-10?1/ties:0;pr+=p[i][a]}return [g/set.length,pr/set.length]};
 function mlp(seed,copy){
  let r=rng(seed),D=16,W=copy?[...copy.W]:Array.from({length:D*8},()=>.5*(r()-.5)),hB=copy?[...copy.hB]:Array(D).fill(0),V=Array.from({length:D*4},()=>.3*(r()-.5)),b=Array(4).fill(0);
  const f=i=>{let h=hB.map((v,j)=>Math.tanh(v+W[j*8+(i>>2)]+W[j*8+4+(i&3)])),z=four.map(a=>h.reduce((v,x,j)=>v+x*V[a*D+j],b[a]));return {h,z}};
  return {learn(i,a,y){let {h,z}=f(i),err=y-1/(1+Math.exp(-z[a])),lr=.16;b[a]+=lr*err;for(let j=0;j<D;j++){let v=V[a*D+j],g=lr*err*v*(1-h[j]*h[j]);V[a*D+j]+=lr*err*h[j];W[j*8+(i>>2)]+=g;W[j*8+4+(i&3)]+=g;hB[j]+=g}},predict(){return ids.map(i=>norm(f(i).z).p)},hidden(){return {W:[...W],hB:[...hB]}}}
 }
 function genGroup(r){return {c:shuffle([0,0,1,2],r),s:shuffle([0,0,1,1],r)}}
 function makeTruth(g,r,kind){let v=Array.from({length:6},()=>Math.floor(r()*4));if(kind==="new_combination"){let a=shuffle(four,r),offset=shuffle([0,1,2,3],r);v=Array.from({length:6},(_,i)=>a[(offset[i>>1]+(i&1))%4])}return ids.map(i=>kind==="random"?Math.floor(r()*4):v[g.c[i>>2]*2+g.s[i&3]])}
 const seq=(r,set,n)=>Array.from({length:n},()=>[set[Math.floor(r()*set.length)],Math.floor(r()*4),r()]);
 function feed(truth,s,noise,learn){for(const [i,a,u] of s)learn(i,a,Number((a===truth[i])!==(u<noise)))}
 function pretrain(seed,g,noise){
  let r=rng(seed),log=groups.map(()=>-Math.log(groups.length)),hidden=null,sourceMetrics=[];
  for(let t=0;t<cfg.sourceTasks;t++){
   let truth=makeTruth(g,r,"shared"),L=new Float64Array(64),net=mlp(seed+t+9,hidden),s=seq(r,ids,cfg.sourceSteps);
   feed(truth,s,noise,(i,a,y)=>{update(L,i,a,y);net.learn(i,a,y)});
   let p=predict(L,norm(log).p);log=norm(log.map((x,j)=>x+p.e[j])).p.map(x=>Math.log(Math.max(1e-300,x)));hidden=net.hidden();sourceMetrics.push(metric(p.p,ids,truth));
  }
  return {prior:norm(log).p.map((p,j)=>(1-cfg.priorFloor)*p+cfg.priorFloor*uniform[j]),hidden,sourceMetrics}
 }
 function learner(mode,prior,wrong,hidden,seed){
  const L=new Float64Array(64),cusum=new Float64Array(16),net=mode.startsWith("mlp")?mlp(seed,mode==="mlp_transfer"?hidden:null):null;
  let resets=0;const p=mode.startsWith("transfer")?(mode==="transfer_wrong"?wrong:prior):uniform;
  return {learn(i,a,y){
    if(net){net.learn(i,a,y);return}
    if(mode==="global")for(let j=0;j<64;j++)L[j]*=cfg.globalDecay;
    if(mode==="local")for(let k=0;k<4;k++)L[4*i+k]*=cfg.localDecay;
    if(mode.endsWith("detect")){
      let q=norm(four.map(k=>L[4*i+k])).p[a],py=cfg.assumedNoise+(1-2*cfg.assumedNoise)*(y?q:1-q);
      cusum[i]=Math.max(0,cusum[i]+Math.log(.5/py));
      if(cusum[i]>cfg.detectorThreshold){for(let k=0;k<4;k++)L[4*i+k]=0;cusum[i]=0;resets++}
    }
    update(L,i,a,y);
   },predict(){return net?net.predict():mode==="table"?table(L):predict(L,p).p},resets:()=>resets};
 }
 const rows=[],sources=[];
 for(const seed of seeds){
  let r=rng(seed*1009),g=genGroup(r),wrongG=genGroup(r);while(JSON.stringify(g)===JSON.stringify(wrongG))wrongG=genGroup(r);
  for(const noise of cfg.noise){
   const source=pretrain(seed*103+101,g,noise),wrong=pretrain(seed*103+102,wrongG,noise);
   const top=source.prior.indexOf(Math.max(...source.prior));sources.push({seed,noise,g,wrongG,sourcePrior:source.prior,wrongPrior:wrong.prior,top:{c:groups[top].c,s:groups[top].s},sourceMetrics:source.sourceMetrics,wrongMetrics:wrong.sourceMetrics});
   for(const rule of cfg.rules){
    let rr=rng(seed*3001+cfg.rules.indexOf(rule)*201),targetG=rule==="regroup"?genGroup(rr):g;
    // regroup可能偶然与原结构相同，不能把它解释为保证不相容。
    let truth=makeTruth(targetG,rr,rule),hold=shuffle(four,rr).map((j,i)=>4*i+j),seen=ids.filter(i=>!hold.includes(i)),row=rr()<.5?targetG.c.indexOf(0):Math.floor(rr()*4);
    let C=ids.filter(i=>(i>>2)===row),Ct=C.filter(i=>!hold.includes(i)),Ch=C.filter(i=>hold.includes(i)),A=seen.filter(i=>(i>>2)!==row),B=hold.filter(i=>(i>>2)!==row),newTruth=truth.map((a,i)=>(i>>2)===row?(a+1)%4:a);
    let first=seq(rr,seen,cfg.train),second=seq(rr,Ct,cfg.adapt);
    for(const branch of ["stable","change"]){
     let truth2=branch==="change"?newTruth:truth;
     for(const mode of cfg.models){
      let net=learner(mode,source.prior,wrong.prior,source.hidden,seed*97+11),checks=[];
      for(let t=0;t<first.length;t++){let [i,a,u]=first[t];net.learn(i,a,Number((a===truth[i])!==(u<noise)));if(cfg.checkpoints.includes(t+1)){let p=net.predict();checks.push({phase:1,t:t+1,seen:metric(p,seen,truth),zero:metric(p,hold,truth),resets:net.resets()})}}
      for(let t=0;t<second.length;t++){let [i,a,u]=second[t];net.learn(i,a,Number((a===truth2[i])!==(u<noise)));if(cfg.checkpoints.includes(t+1)){let p=net.predict();checks.push({phase:2,t:t+1,A:metric(p,A,truth2),B:metric(p,B,truth2),C:metric(p,C,truth2),Ct:metric(p,Ct,truth2),Ch:metric(p,Ch,truth2),resets:net.resets()})}}
      if(checks.length!==6||checks.some(x=>Object.values(x).some(v=>Array.isArray(v)&&v.some(z=>!Number.isFinite(z)||z<0||z>1+1e-8))))throw Error("metric");
      rows.push({seed,noise,rule,branch,mode,truth,truth2,hold,row,targetG,checks});
     }
    }
   }
  }
 }
 return {config:cfg,sources,rows};
}
if(typeof module!=='undefined'&&require.main===module){console.log(JSON.stringify(b5c(process.argv.slice(2).map(Number))));}
