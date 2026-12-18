function audit(source){
 const patched=source.replace("return {forward,learn,params:","return {forward,learn,debug:{W,b,U,R,B,mask,trace,edges},params:").replace("const rows=[];","return {make,cfg}; const rows=[];");
 const {make,cfg}=new Function(patched+"\nreturn dev03b4([]);")();
 const results=[];
 for(const mode of ["mlp","rnn","gru"]){
  let net=make(mode,307),d=net.debug,id=5,a=2,y=1,eps=1e-5,lr=cfg.rates[mode];
  const objective=()=>Math.log(net.forward(id).q[a]);
  const numeric=[];
  for(const name of ["W","b","U","R","B"]){const arr=d[name];if(!arr)continue;
   for(let i=0;i<arr.length;i++){let old=arr[i];arr[i]=old+eps;let plus=objective();arr[i]=old-eps;let minus=objective();arr[i]=old;numeric.push({name,i,g:(plus-minus)/(2*eps),old})}
  }
  net.learn(id,a,y,net.forward(id));
  const diffs=numeric.map(o=>{let g=(d[o.name][o.i]-o.old)/lr;return {abs:Math.abs(g-o.g),rel:Math.abs(g-o.g)/Math.max(1e-6,Math.abs(g)+Math.abs(o.g))}});
  results.push({mode,parameters:diffs.length,maxAbs:Math.max(...diffs.map(x=>x.abs)),maxRelative:Math.max(...diffs.map(x=>x.rel)),pass:diffs.every(x=>x.abs<1e-7)});
 }
 const frozen=[];
 for(const mode of cfg.models){const n=make(mode,307);
  for(let i=0;i<120;i++)n.learn(i%16,i%4,i%3===0?1:0,n.forward(i%16));
  const state=()=>JSON.stringify({debug:n.debug,rewires:n.rewires()});const b=state();
  for(let i=0;i<16;i++)n.forward(i);
  frozen.push({mode,pass:b===state()});
 }
 if(results.some(x=>!x.pass)||frozen.some(x=>!x.pass))throw Error(JSON.stringify({results,frozen}));
 return {results,frozen,scope:"B4 finite differences for one reward=1 sample at initialization, no independent reward=0 sample; checks all parameters and forward mutation after 120 updates"};
}
if(typeof module!=='undefined'&&require.main===module){console.log(JSON.stringify(audit(require('fs').readFileSync(process.argv[2],'utf8')),null,2));}
