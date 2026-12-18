function b5b(seeds){
 // 假设空间由通用的属性分组生成，不提供任何环境规则或正确动作。
 const cfg={seeds,rules:["bits","row","blocks","mod4","xor","random"],layouts:["matching4","random4"],noise:[0,.1,.2],steps:[24,96,384],assumedNoise:.15,rank:3,lr:.16,activeRefresh:8,models:["table","fixed","partition","linear","mlp","bilinear","table_active","partition_active"]};
 const rng=seed=>{let s=seed>>>0;return ()=>{s=(s+0x6D2B79F5)>>>0;let t=Math.imul(s^(s>>>15),1|s);t^=t+Math.imul(t^(t>>>7),61|t);return ((t^(t>>>14))>>>0)/4294967296}};
 const four=[0,1,2,3],ids=Array.from({length:16},(_,i)=>i);
 const shuffle=(a,r)=>{a=[...a];for(let i=a.length-1;i>0;i--){let j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]]}return a};
 const perm=a=>a.length?a.flatMap((x,i)=>perm(a.filter((_,j)=>j!==i)).map(p=>[x,...p])):[[]];
 const P=perm(four),latin=[],bits=[],part=[];
 function partitions(a){if(a.length===4){part.push(a);return}for(let j=0;j<=Math.max(-1,...a)+1;j++)partitions([...a,j])}
 partitions([]);
 function extend(rows){if(rows.length===4){latin.push(rows.flat());return}for(const p of P)if(rows.every(q=>p.every((x,j)=>x!==q[j])))extend([...rows,p])}
 extend([]);
 const balanced=part.filter(p=>Math.max(...p)===1&&p.filter(x=>x===0).length===2);
 for(const c of balanced)for(const s of balanced)for(const a of P)bits.push(ids.map(i=>a[2*c[i>>2]+s[i&3]]));
 const groups=part.flatMap(c=>part.map(s=>{let n=1+Math.max(...s),k=(1+Math.max(...c))*n,assign=ids.map(i=>n*c[i>>2]+s[i&3]),cells=Array.from({length:k},(_,j)=>ids.filter(i=>assign[i]===j));return {c,s,k,assign,cells}}));
 if(part.length!==15||groups.length!==225||bits.length!==216||latin.length!==576)throw Error("candidate count");
 const norm=l=>{let m=Math.max(...l),p=l.map(x=>Math.exp(x-m)),z=p.reduce((a,b)=>a+b,0);return {p:p.map(x=>x/z),e:m+Math.log(z)}};
 const evalp=(p,set,truth)=>{let g=0,pr=0,nll=0;for(const i of set){let a=truth[i],m=Math.max(...p[i]),ties=p[i].filter(x=>Math.abs(x-m)<1e-10).length;g+=Math.abs(p[i][a]-m)<1e-10?1/ties:0;pr+=p[i][a];nll-=Math.log(Math.max(1e-12,p[i][a]))}return {g:g/set.length,p:pr/set.length,nll:nll/set.length}};
 const ll=(L,i,a,y)=>{for(let k=0;k<4;k++)L[i*4+k]+=Math.log((k===a)===Boolean(y)?1-cfg.assumedNoise:cfg.assumedNoise)};
 function table(L){let r=ids.map(i=>norm(four.map(k=>L[i*4+k])));return {pred:r.map(x=>x.p),e:r.reduce((s,x)=>s+x.e-Math.log(4),0)}}
 function family(L,H){let w=norm(H.map(h=>h.reduce((z,a,i)=>z+L[4*i+a],0))),p=ids.map(()=>[0,0,0,0]);for(let j=0;j<H.length;j++)for(let i=0;i<16;i++)p[i][H[j][i]]+=w.p[j];return {pred:p,e:w.e-Math.log(H.length)}}
 function fixed(L){let f=[table(L),family(L,bits),family(L,latin)],w=norm(f.map(x=>x.e)).p;return ids.map(i=>four.map(a=>f.reduce((z,x,j)=>z+w[j]*x.pred[i][a],0)))}
 const rectangles=[];const rectMap=new Map();for(const g of groups){g.rect=g.cells.map(c=>{let k=c.join(',');if(!rectMap.has(k)){rectMap.set(k,rectangles.length);rectangles.push(c)}return rectMap.get(k)})}
 function partition(L){
  const cached=rectangles.map(c=>norm(four.map(a=>c.reduce((z,i)=>z+L[i*4+a],0))));let predictions=[],scores=[];
  for(const g of groups){let bs=g.rect.map(j=>cached[j]);scores.push(bs.reduce((z,x)=>z+x.e-Math.log(4),0));predictions.push(bs.map(x=>x.p))}
  let w=norm(scores).p,p=ids.map(()=>[0,0,0,0]);for(let j=0;j<groups.length;j++)for(let i=0;i<16;i++)for(let a=0;a<4;a++)p[i][a]+=w[j]*predictions[j][groups[j].assign[i]][a];
  let top=w.indexOf(Math.max(...w));return {pred:p,top:{row:groups[top].c,col:groups[top].s,blocks:groups[top].k,weight:w[top]},expectedBlocks:w.reduce((s,v,i)=>s+v*groups[i].k,0)};
 }
 function neural(mode,seed){
  let r=rng(seed),D=mode==="mlp"?12:3,rand=n=>Array.from({length:n},()=>.4*(r()-.5)),u=rand(mode==="linear"?32:mode==="mlp"?8*D:4*4*D),v=mode==="linear"?[]:rand(mode==="mlp"?4*D:4*4*D),b=Array(4).fill(0),hBias=Array(D).fill(0);
  function forward(i){let c=i>>2,s=i&3,h=mode==="mlp"?hBias.map((x,j)=>Math.tanh(x+u[j*8+c]+u[j*8+4+s])):null;
   let z=four.map(a=>{let x=b[a];if(mode==="linear")return x+u[a*8+c]+u[a*8+4+s];for(let j=0;j<D;j++)x+=mode==="mlp"?v[a*D+j]*h[j]:u[(a*4+c)*D+j]*v[(a*4+s)*D+j];return x});return {z,h}}
  return {learn(i,a,y){let c=i>>2,s=i&3,{z,h}=forward(i),e=y-1/(1+Math.exp(-z[a])),lr=cfg.lr;b[a]+=lr*e;if(mode==="linear"){u[a*8+c]+=lr*e;u[a*8+4+s]+=lr*e}else for(let j=0;j<D;j++){if(mode==="mlp"){let q=a*D+j,g=e*v[q]*(1-h[j]*h[j]);v[q]+=lr*e*h[j];u[j*8+c]+=lr*g;u[j*8+4+s]+=lr*g;hBias[j]+=lr*g}else{let p=(a*4+c)*D+j,q=(a*4+s)*D+j,old=u[p];u[p]+=lr*e*v[q];v[q]+=lr*e*old}}},predict(){return ids.map(i=>norm(forward(i).z).p)}};
 }
 function active(L,kind,seq,truth,noise){
  let pred=kind==="table"?table(L).pred:partition(L).pred,checks=[],counts=Array(4).fill(0),actions=[];
  for(let t=0;t<seq.length;t++){let [i,_,u,tie]=seq[t];if(t%cfg.activeRefresh===0)pred=kind==="table"?table(L).pred:partition(L).pred;
   // 对当前线索选择二值反馈最有区分力的行动，不选择留出线索。
   let vals=pred[i].map(p=>p*(1-p)),m=Math.max(...vals),eligible=four.filter(a=>m-vals[a]<1e-10),a=eligible[Math.floor(tie*eligible.length)];
   // 近乎确定时，仍优先验证最可信行动，避免把不确定性策略变成只选错误动作。
   if(Math.max(...pred[i])>.995)a=pred[i].indexOf(Math.max(...pred[i]));
   let y=Number((a===truth[i])!==(u<noise));ll(L,i,a,y);counts[a]++;actions.push(a);
   if(cfg.steps.includes(t+1)){let out=kind==="table"?table(L):partition(L);checks.push({t:t+1,pred:out.pred,top:out.top,expectedBlocks:out.expectedBlocks})}
  }
  return {checks,counts,actions};
 }
 const rows=[];
 for(const seed of seeds)for(const rule of cfg.rules)for(const layout of cfg.layouts){
  let r=rng(seed*1009+cfg.rules.indexOf(rule)*101+cfg.layouts.indexOf(layout)*17),c=shuffle(four,r),s=shuffle(four,r),a=shuffle(four,r);
  let bc=shuffle([0,0,1,2],r),bs=shuffle([0,0,1,1],r),bt=Array.from({length:6},()=>Math.floor(r()*4));
  let truth=ids.map(i=>rule==="bits"?a[(c[i>>2]&2)|(s[i&3]&1)]:rule==="row"?a[c[i>>2]]:rule==="blocks"?bt[bc[i>>2]*2+bs[i&3]]:rule==="mod4"?a[(c[i>>2]+s[i&3])%4]:rule==="xor"?a[c[i>>2]^s[i&3]]:Math.floor(r()*4));
  let hold=layout==="matching4"?shuffle(four,r).map((j,i)=>4*i+j):shuffle(ids,r).slice(0,4),seen=ids.filter(i=>!hold.includes(i));
  let seq=Array.from({length:384},()=>[seen[Math.floor(r()*seen.length)],Math.floor(r()*4),r(),r()]);
  if(seq.some(x=>hold.includes(x[0])))throw Error("leak");
  for(const noise of cfg.noise){
   let L=new Float64Array(64),nets=Object.fromEntries(["linear","mlp","bilinear"].map(m=>[m,neural(m,seed*97+11)])),checks=[];
   let ta=active(new Float64Array(64),"table",seq,truth,noise),pa=active(new Float64Array(64),"partition",seq,truth,noise);
   for(let t=0;t<seq.length;t++){let [i,a,u]=seq[t],y=Number((a===truth[i])!==(u<noise));ll(L,i,a,y);for(const n of Object.values(nets))n.learn(i,a,y);
    if(!cfg.steps.includes(t+1))continue;
    let k=checks.length,pt=partition(L),preds={table:table(L).pred,fixed:fixed(L),partition:pt.pred,...Object.fromEntries(Object.entries(nets).map(([m,n])=>[m,n.predict()])),table_active:ta.checks[k].pred,partition_active:pa.checks[k].pred};
    for(const p of Object.values(preds))if(p.some(q=>Math.abs(q.reduce((a,b)=>a+b,0)-1)>1e-8))throw Error("probability");
    checks.push({t:t+1,partition:pt.top,activePartition:pa.checks[k].top,expectedBlocks:pt.expectedBlocks,metrics:Object.fromEntries(Object.entries(preds).map(([m,p])=>[m,{seen:evalp(p,seen,truth),zero:evalp(p,hold,truth)}]))});
   }
   rows.push({seed,rule,layout,noise,truth,hold,seen,checks,activeCounts:{table:ta.counts,partition:pa.counts}});
  }
 }
 return {config:cfg,hypotheses:{partitions:225,bits:216,latin:576},rows};
}
if(typeof module!=='undefined'&&require.main===module){console.log(JSON.stringify(b5b(process.argv.slice(2).map(Number))));}
