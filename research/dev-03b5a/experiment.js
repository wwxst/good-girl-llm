function b5(seeds){
 // 预先给定结构家族，而非让系统凭空发明规律。训练只提供所选行动的二值反馈。
 const cfg={seeds,rules:["bits","mod4","xor","random","row"],layouts:["matching4","random4","matching8","row4"],noise:[0,.1,.2],steps:[12,48,192,768],assumedNoise:.15,models:["table","bits","latin","mixture","bilinear"],familyPrior:[1/3,1/3,1/3],bilinear:{rank:3,lr:.16}};
 const rng=seed=>{let s=seed>>>0;return ()=>{s=(s+0x6D2B79F5)>>>0;let t=Math.imul(s^(s>>>15),1|s);t^=t+Math.imul(t^(t>>>7),61|t);return ((t^(t>>>14))>>>0)/4294967296}};
 const ids=Array.from({length:16},(_,i)=>i),four=[0,1,2,3],shuffle=(a,r)=>{a=[...a];for(let i=a.length-1;i>0;i--){let j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]]}return a};
 const perm=a=>a.length? a.flatMap((x,i)=>perm(a.filter((_,j)=>j!==i)).map(p=>[x,...p])):[[]];
 const P=perm(four),latin=[],bits=[],part=[[0,0,1,1],[0,1,0,1],[0,1,1,0]];
 function extend(rows){if(rows.length===4){latin.push(rows.flat());return}for(const p of P)if(rows.every(q=>p.every((x,j)=>x!==q[j])))extend([...rows,p])}
 extend([]);
 for(const c of part)for(const s of part)for(const a of P)bits.push(ids.map(i=>a[2*c[i>>2]+s[i&3]]));
 if(latin.length!==576||bits.length!==216||new Set(bits.map(x=>x.join(""))).size!==216)throw Error("hypotheses");
 function norm(l){let m=Math.max(...l),p=l.map(x=>Math.exp(x-m)),z=p.reduce((a,b)=>a+b,0);return {p:p.map(x=>x/z),e:m+Math.log(z)}}
 function posterior(L,H){
  const scores=H.map(h=>h.reduce((s,a,i)=>s+L[4*i+a],0)),{p,e}=norm(scores),pred=Array.from({length:16},()=>[0,0,0,0]);
  for(let k=0;k<H.length;k++)for(let i=0;i<16;i++)pred[i][H[k][i]]+=p[k];
  return {pred,e:e-Math.log(H.length)};
 }
 function evaluate(pred,set,truth){
  let g=0,p=0,loss=0;
  for(const i of set){let q=pred[i],a=truth[i],m=Math.max(...q),ties=q.filter(x=>Math.abs(x-m)<1e-10).length;g+=Math.abs(q[a]-m)<1e-10?1/ties:0;p+=q[a];loss-=Math.log(Math.max(1e-12,q[a]))}
  return {g:g/set.length,p:p/set.length,nll:loss/set.length};
 }
 function oracle(H,seen,hold,truth){
  // 仅诊断：使用真实已见标签，不用于任何学习器；揭示先验下能否唯一推出。
  const h=H.filter(x=>seen.every(i=>x[i]===truth[i]));if(!h.length)return {consistent:0,unique:null,accuracy:null};
  const pred=ids.map(i=>four.map(a=>h.filter(x=>x[i]===a).length/h.length));
  return {consistent:h.length,unique:hold.filter(i=>Math.max(...pred[i])===1).length/hold.length,accuracy:evaluate(pred,hold,truth).g};
 }
 function neural(seed){
  const r=rng(seed),D=3,u=Array.from({length:4*4*D},()=>.4*(r()-.5)),v=Array.from({length:4*4*D},()=>.4*(r()-.5)),b=Array(4).fill(0);
  function logits(i){let a=i>>2,j=i&3;return four.map(k=>{let z=b[k];for(let d=0;d<D;d++)z+=u[(k*4+a)*D+d]*v[(k*4+j)*D+d];return z})}
  return {learn(i,k,y){let a=i>>2,j=i&3,z=logits(i)[k],err=y-1/(1+Math.exp(-z));for(let d=0;d<D;d++){let p=(k*4+a)*D+d,q=(k*4+j)*D+d,old=u[p];u[p]+=.16*err*v[q];v[q]+=.16*err*old}b[k]+=.16*err},predict(){return ids.map(i=>norm(logits(i)).p)}};
 }
 let rows=[];
 for(const seed of seeds)for(const rule of cfg.rules)for(const layout of cfg.layouts){
  const r=rng(seed*1009+cfg.rules.indexOf(rule)*101+cfg.layouts.indexOf(layout)*17);
  const c=shuffle(four,r),s=shuffle(four,r),a=shuffle(four,r);
  const truth=ids.map(i=>rule==="bits"?a[(c[i>>2]&2)|(s[i&3]&1)]:rule==="mod4"?a[(c[i>>2]+s[i&3])%4]:rule==="xor"?a[c[i>>2]^s[i&3]]:rule==="row"?a[c[i>>2]]:Math.floor(r()*4));
  const m=shuffle(four,r),hold=layout==="matching4"?m.map((j,i)=>4*i+j):layout==="random4"?shuffle(ids,r).slice(0,4):layout==="matching8"?m.flatMap((j,i)=>[4*i+j,4*i+(j+1)%4]):ids.filter(i=>(i>>2)===m[0]),seen=ids.filter(i=>!hold.includes(i));
  if(seen.length+hold.length!==16||new Set(hold).size!==hold.length)throw Error("split");
  const diag={bits:oracle(bits,seen,hold,truth),latin:oracle(latin,seen,hold,truth)};
  // 各模型共享同一随机探索轨迹；每个动作、每次噪声随机数均相同。非闭环策略比赛。
  const experiences=Array.from({length:768},()=>[seen[Math.floor(r()*seen.length)],Math.floor(r()*4),r()]);
  for(const noise of cfg.noise){
   const L=new Float64Array(64),net=neural(seed*97+11),checks=[];
   for(let t=0;t<experiences.length;t++){
    const [i,a,u]=experiences[t],y=Number((a===truth[i])!==(u<noise));net.learn(i,a,y);
    for(let k=0;k<4;k++)L[4*i+k]+=Math.log((k===a)===Boolean(y)?1-cfg.assumedNoise:cfg.assumedNoise);
    if(!cfg.steps.includes(t+1))continue;
    const locals=ids.map(j=>norm(four.map(k=>L[4*j+k]))),table=locals.map(q=>q.p),te=locals.reduce((z,q)=>z+q.e-Math.log(4),0);
    const b=posterior(L,bits),l=posterior(L,latin),w=norm([te,b.e,l.e]).p;
    const mix=ids.map(i=>four.map(k=>w[0]*table[i][k]+w[1]*b.pred[i][k]+w[2]*l.pred[i][k]));
    const predictions={table,bits:b.pred,latin:l.pred,mixture:mix,bilinear:net.predict()};
    const metrics=Object.fromEntries(Object.entries(predictions).map(([k,p])=>[k,{seen:evaluate(p,seen,truth),zero:evaluate(p,hold,truth)}]));
    for(const p of Object.values(predictions))if(p.some(q=>Math.abs(q.reduce((a,b)=>a+b,0)-1)>1e-8))throw Error("normalization");
    checks.push({t:t+1,familyWeights:w,metrics});
   }
   rows.push({seed,rule,layout,noise,truth,seen,hold,oracle:diag,checks});
  }
 }
 return {config:cfg,hypotheses:{bits:bits.length,latin:latin.length},rows};
}
if(typeof module!=='undefined'&&require.main===module){console.log(JSON.stringify(b5(process.argv.slice(2).map(Number))));}
