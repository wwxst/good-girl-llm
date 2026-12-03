function dev03b4(seeds){
 const cfg={seeds,noise:[0,.1,.2],rules:["bits","mod4"],models:["table","linear","mlp","rnn","gru","reservoir","local","growth"],steps:[1800,600,900],rates:{table:.22,linear:.16,mlp:.10,rnn:.07,gru:.07,reservoir:.16,local:.16,growth:.16},temp:.15,epsilon:.1};
 function rng(seed){let s=seed>>>0;return ()=>((s=(Math.imul(s,1664525)+1013904223)>>>0)/4294967296)}
 const zeros=n=>new Float64Array(n),sig=x=>1/(1+Math.exp(-Math.max(-30,Math.min(30,x))));
 const shuffle=(a,r)=>{for(let i=a.length-1;i>0;i--){let j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]]}return a};
 const dot=(a,b)=>{let s=0;for(let i=0;i<a.length;i++)s+=a[i]*b[i];return s};
 const rand=(n,r,scale)=>Float64Array.from({length:n},()=> (r()*2-1)*scale);
 const soft=q=>{let m=Math.max(...q),p=Array.from(q,x=>Math.exp((x-m)/cfg.temp)),s=p.reduce((a,b)=>a+b,0);return p.map(x=>x/s)};
 const greedy=(q,a)=>{let m=Math.max(...q);return Math.abs(q[a]-m)<1e-10?1/Array.from(q).filter(x=>Math.abs(x-m)<1e-10).length:0};
 const input=id=>{let x=zeros(8);x[id>>2]=x[4+(id&3)]=1;return x};
 const xs=Array.from({length:16},(_,i)=>input(i));
 const choice=(p,u)=>{for(let i=0;i<3;i++){u-=p[i];if(u<0)return i}return 3};
 function make(mode,seed){
  const r=rng(seed+90001),rew=rng(seed+120001),isRes=["reservoir","local","growth"].includes(mode);
  const H=mode==="table"?16:mode==="linear"?8:mode==="mlp"?16:mode==="rnn"?9:mode==="gru"?5:16;
  const W=rand(4*H,r,.08),b=zeros(4);
  let U=null,R=null,B=null,mask=null,trace=null,edges=null,t=0,rewires=0;
  if(mode==="table"){W.fill(0)}
  if(!["table","linear"].includes(mode)){
   U=rand((mode==="gru"?3:1)*H*8,r,.55);B=zeros((mode==="gru"?3:1)*H);
   if(mode!=="mlp")R=rand((mode==="gru"?3:1)*H*H,r,.35/Math.sqrt(H));
   if(isRes){mask=new Uint8Array(H*H);trace=zeros(H*H);edges=[];R.fill(0);for(let i=0;i<H;i++){let opts=shuffle(Array.from({length:H},(_,j)=>j).filter(j=>j!==i),r).slice(0,4);edges.push(opts);for(const j of opts){mask[i*H+j]=1;R[i*H+j]=(r()*2-1)*.45}}}
  }
  function forward(id){
   const x=xs[id];let h,cache=[];
   if(mode==="table"){h=zeros(H);h[id]=1}
   else if(mode==="linear")h=x;
   else {
    h=zeros(H);const steps=mode==="mlp"?1:3;
    for(let k=0;k<steps;k++){
     let prev=h;h=zeros(H);
     if(mode==="gru"){
      const z=zeros(H),g=zeros(H),n=zeros(H);
      for(let i=0;i<H;i++)for(let gate=0;gate<2;gate++){let v=B[gate*H+i];for(let j=0;j<8;j++)v+=U[(gate*H+i)*8+j]*x[j];for(let j=0;j<H;j++)v+=R[(gate*H+i)*H+j]*prev[j];(gate===0?z:g)[i]=sig(v)}
      for(let i=0;i<H;i++){let v=B[2*H+i];for(let j=0;j<8;j++)v+=U[(2*H+i)*8+j]*x[j];for(let j=0;j<H;j++)v+=R[(2*H+i)*H+j]*g[j]*prev[j];n[i]=Math.tanh(v);h[i]=(1-z[i])*prev[i]+z[i]*n[i]}
      cache.push({prev,h,z,g,n});
     }else{
      for(let i=0;i<H;i++){let v=B[i];for(let j=0;j<8;j++)v+=U[i*8+j]*x[j];if(R){if(isRes){for(const j of edges[i])v+=R[i*H+j]*prev[j]}else for(let j=0;j<H;j++)v+=R[i*H+j]*prev[j]}h[i]=Math.tanh(v)}
      cache.push({prev,h});
     }
    }
   }
   const q=zeros(4);for(let a=0;a<4;a++){let v=b[a];for(let j=0;j<H;j++)v+=W[a*H+j]*h[j];q[a]=sig(v)}
   return {x,h,q,cache};
  }
  function learn(id,a,reward,f){
   const {x,h,q,cache}=f,lr=cfg.rates[mode],d=reward-q[a],dh=zeros(H);
   for(let j=0;j<H;j++)dh[j]=W[a*H+j]*d;
   let selected=mode==="local"||mode==="growth"?new Set(Array.from({length:H},(_,j)=>j).sort((i,j)=>Math.abs(h[j])-Math.abs(h[i])).slice(0,6)):null;
   for(let j=0;j<H;j++)if(!selected||selected.has(j))W[a*H+j]+=lr*d*h[j];
   // 表格不共享全局偏置，其他网络均使用输出偏置（线性亦共享）。
   if(mode!=="table")b[a]+=lr*d;
   if(["mlp","rnn","gru"].includes(mode)){
    const du=zeros(U.length),dr=R?zeros(R.length):null,db=zeros(B.length);let grad=dh;
    function accum(row,v,prev,reset){db[row]+=v;for(let j=0;j<8;j++)du[row*8+j]+=v*x[j];if(dr)for(let j=0;j<H;j++)dr[row*H+j]+=v*prev[j]*(reset?reset[j]:1)}
    for(let k=cache.length-1;k>=0;k--){
     const c=cache[k],dp=zeros(H);
     if(mode==="gru"){
      let dz=zeros(H),dg=zeros(H),dn=zeros(H),tmp=zeros(H);
      for(let i=0;i<H;i++){dz[i]=grad[i]*(c.n[i]-c.prev[i])*c.z[i]*(1-c.z[i]);dn[i]=grad[i]*c.z[i]*(1-c.n[i]*c.n[i]);dp[i]=grad[i]*(1-c.z[i]);accum(2*H+i,dn[i],c.prev,c.g);for(let j=0;j<H;j++)tmp[j]+=R[(2*H+i)*H+j]*dn[i]}
      for(let i=0;i<H;i++){dg[i]=tmp[i]*c.prev[i]*c.g[i]*(1-c.g[i]);dp[i]+=tmp[i]*c.g[i];accum(i,dz[i],c.prev);accum(H+i,dg[i],c.prev);for(let j=0;j<H;j++)dp[j]+=R[i*H+j]*dz[i]+R[(H+i)*H+j]*dg[i]}
     }else{
      for(let i=0;i<H;i++){let v=grad[i]*(1-c.h[i]*c.h[i]);accum(i,v,c.prev);if(R)for(let j=0;j<H;j++)dp[j]+=R[i*H+j]*v}
     }
     grad=dp;
    }
    const apply=(p,g)=>{for(let i=0;i<p.length;i++)p[i]+=lr*Math.max(-1,Math.min(1,g[i]))};
    apply(U,du);apply(B,db);if(R)apply(R,dr);
   }
   if(mode==="growth"){
    const c=cache[cache.length-1];
    for(let i=0;i<H;i++){let sum=0;for(let j=0;j<H;j++)trace[i*H+j]=.98*trace[i*H+j]+.02*c.h[i]*c.prev[j];
     for(const j of edges[i]){let k=i*H+j;R[k]+=.006*(c.h[i]*c.prev[j]-c.h[i]*c.h[i]*R[k]);sum+=Math.abs(R[k])}
     if(sum>2)for(const j of edges[i])R[i*H+j]*=2/sum;
    }
    if(++t%100===0){for(const i of shuffle(Array.from({length:H},(_,j)=>j),rew).slice(0,4)){let old=edges[i].reduce((a,j)=>Math.abs(R[i*H+j])<Math.abs(R[i*H+a])?j:a),next=-1,best=-1;for(let j=0;j<H;j++)if(j!==i&&!mask[i*H+j]&&Math.abs(trace[i*H+j])>best){best=Math.abs(trace[i*H+j]);next=j}if(next>=0){R[i*H+old]=0;mask[i*H+old]=0;mask[i*H+next]=1;R[i*H+next]=Math.sign(trace[i*H+next]||1)*.1;edges[i][edges[i].indexOf(old)]=next;rewires++}}}
   }
  }
  return {forward,learn,params:mode==="table"?64:W.length+b.length+(U?.length||0)+(B?.length||0)+(isRes?H*4:R?.length||0),rewires:()=>rewires};
 }
 const rows=[];
 for(const seed of seeds)for(const rule of cfg.rules){
  const r=rng(seed*31+(rule==="bits"?1:2));let c=shuffle([0,1,2,3],r),s=shuffle([0,1,2,3],r),a=shuffle([0,1,2,3],r),hold=shuffle([0,1,2,3],r).map((j,i)=>4*i+j),ids=Array.from({length:16},(_,i)=>i),train=ids.filter(i=>!hold.includes(i)),changed=Math.floor(r()*4);
  const mapping=ids.map(i=>a[rule==="bits"?((c[i>>2]&2)|(s[i&3]&1)):((c[i>>2]+s[i&3])%4)]);
  const changedMap=ids.map(i=>(i>>2)!==changed?mapping[i]:a[rule==="bits"?(((c[i>>2]&2)^2)|(s[i&3]&1)):((c[i>>2]+s[i&3]+1)%4)]);
  const C=ids.filter(i=>(i>>2)===changed),Ct=C.filter(i=>!hold.includes(i)),Ch=C.filter(i=>hold.includes(i)),A=train.filter(i=>(i>>2)!==changed),B=hold.filter(i=>(i>>2)!==changed);
  const sets=[train,hold,Ct], episodes=sets.map((set,k)=>Array.from({length:cfg.steps[k]},()=>[set[Math.floor(r()*set.length)],r(),r()]));
  for(const noise of cfg.noise)for(const model of cfg.models){
   const net=make(model,seed);let updates=0;
   const evaluate=(set,map)=>{let g=0,p=0;for(const i of set){const q=net.forward(i).q;g+=greedy(q,map[i]);p+=soft(q)[map[i]]}return [g/set.length,p/set.length]};
   const check=()=>({seen:evaluate(train,mapping),zero:evaluate(hold,mapping),A:evaluate(A,mapping),B:evaluate(B,mapping),C:evaluate(C,changedMap),Ct:evaluate(Ct,changedMap),Ch:evaluate(Ch,changedMap)});
   let curves=[];
   for(let k=0;k<3;k++){let actual=0,checkpoints=[{t:0,...check()}];for(let t=0;t<episodes[k].length;t++){const [id,u,v]=episodes[k][t],f=net.forward(id),p=soft(f.q).map(x=>(1-cfg.epsilon)*x+cfg.epsilon/4),act=choice(p,u),correct=act===(k===2?changedMap:mapping)[id];actual+=correct;net.learn(id,act,Number(correct!==(v<noise)),f);updates++;if((t+1)%300===0||t+1===episodes[k].length)checkpoints.push({t:t+1,...check()})}curves.push({actual:actual/episodes[k].length,checkpoints})}
   const p1=curves[0].checkpoints.at(-1),p2=curves[1].checkpoints.at(-1),p3=curves[2].checkpoints.at(-1);
   const auc=curves[2].checkpoints.slice(1).reduce((sum,v,i)=>sum+(v.C[1]+curves[2].checkpoints[i].C[1])*(v.t-curves[2].checkpoints[i].t)/2,0)/cfg.steps[2];
   if(!Number.isFinite(auc))throw Error("nonfinite");
   rows.push({seed,rule,noise,model,params:net.params,updates,rewires:net.rewires(),mapping,changedMap,hold,changed,seen:p1.seen,zero:p1.zero,newB:p2.zero,A:p3.A,B:p3.B,C:p3.C,Ch:p3.Ch,balance:Math.min(p3.A[1],p3.B[1],p3.C[1]),auc,curves});
  }
 }
 return {config:cfg,rows};
}
if(typeof module!=='undefined'&&require.main===module){const seeds=process.argv.slice(2).map(Number);console.log(JSON.stringify(dev03b4(seeds.length?seeds:[220,221,222,223,224])));}
