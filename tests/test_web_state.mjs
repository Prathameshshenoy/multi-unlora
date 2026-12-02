import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import vm from 'node:vm';

const script=readFileSync(new URL('../web/app.js',import.meta.url),'utf8');
const html=readFileSync(new URL('../web/index.html',import.meta.url),'utf8');
function harness() {
  const nodes=new Map();
  function node() {
    const classes=new Set();
    const element={textContent:'',value:'',hidden:false,disabled:false,checked:true,style:{},children:[],events:{},
      classList:{add:(...xs)=>xs.forEach(x=>classes.add(x)),remove:(...xs)=>xs.forEach(x=>classes.delete(x)),contains:x=>classes.has(x),toggle:(x,on)=>on?classes.add(x):classes.delete(x)},
      addEventListener(event,fn){this.events[event]=fn;},setAttribute(){},append(child){this.children.push(child);},
      replaceChildren(){this.children=[];},focus(){}};
    Object.defineProperty(element,'className',{get:()=>[...classes].join(' '),set:value=>{classes.clear();value.split(/\s+/).filter(Boolean).forEach(x=>classes.add(x));}});
    return element;
  }
  for(const [,id] of html.matchAll(/id="([^"]+)"/g))nodes.set(id,node());
  nodes.get('prompt').value='A harmless prompt.';nodes.get('max-tokens').value='64';
  let generation;const intervals=[];const timeouts=[];let health={ready:true,backend:'gpu',model:'test',session_expires_at:Date.now()/1000-1};
  const context=vm.createContext({document:{getElementById:id=>nodes.get(id),createElement:node,querySelectorAll:()=>[]},
    localStorage:{getItem:()=>null,setItem(){}},URL,AbortSignal,AbortController,TextDecoder,Date,performance,
    setInterval:(fn)=>{intervals.push(fn);return intervals.length;},clearInterval(){},setTimeout:(fn,delay)=>delay===2000?(timeouts.push(fn),timeouts.length):setTimeout(fn,delay),clearTimeout,
    fetch:async url=>url.endsWith('/api/generate')?generation:({ok:true,json:async()=>url.endsWith('/api/health')?health:{examples:[{title:'Old example',prompt:'Old prompt'}]}})});
  vm.runInContext(script,context);
  return {nodes,intervals,timeouts,context,setHealth:value=>{health=value;},setGeneration:value=>{generation=value;}};
}
const flush=()=>new Promise(setImmediate);

test('reconnecting clears an old expired session',async()=>{
  const app=harness();await flush();
  app.intervals[0]();
  assert.equal(app.nodes.get('run-button').disabled,true);
  app.setHealth({ready:true,backend:'gpu',model:'test',session_expires_at:null});
  await app.nodes.get('connect-button').events.click();
  app.intervals[0]();
  assert.equal(app.nodes.get('run-button').disabled,false);
  assert.equal(app.nodes.get('connection-status').textContent,'GPU connected');
});

test('interrupted streams distinguish partial output from branches that never ran',async()=>{
  const app=harness();await flush();
  app.setHealth({ready:true,backend:'gpu',model:'test',session_expires_at:null});
  await app.nodes.get('connect-button').events.click();
  const encoded=new TextEncoder().encode('event: branch_status\ndata: {"branch":"baseline","status":"generating"}\n\nevent: token\ndata: {"branch":"baseline","text":"A partial answer"}\n\nevent: error\ndata: {"message":"Connection interrupted"}\n\n');
  app.setGeneration({ok:true,body:new ReadableStream({start(controller){controller.enqueue(encoded);controller.close();}})});
  await app.nodes.get('run-button').events.click();
  assert.equal(app.nodes.get('baseline-output').textContent,'A partial answer');
  assert.equal(app.nodes.get('baseline-metrics').textContent,'Partial response · interrupted');
  assert.equal(app.nodes.get('hallucination-output').textContent,'No response received.');
  assert.equal(app.nodes.get('run-progress').textContent,'0 of 4 responses completed.');
  assert.equal(app.nodes.get('run-state').textContent,'GENERATION FAILED');
  assert.equal(app.nodes.get('run-button').disabled,false);
});

test('cold-start progress separates GPU allocation from loading and reports startup time',async()=>{
  const app=harness();await flush();
  vm.runInContext(`handleEvent('engine_status',{phase:'waiting_for_gpu',message:'Waiting for capacity.'})`,app.context);
  assert.equal(app.nodes.get('run-state').textContent,'WAITING FOR GPU');
  assert.equal(app.nodes.get('run-progress').textContent,'Waiting for capacity.');
  vm.runInContext(`handleEvent('engine_status',{phase:'loading_model',message:'Loading weights.'})`,app.context);
  assert.equal(app.nodes.get('run-state').textContent,'LOADING MODEL');
  vm.runInContext(`handleEvent('metadata',{backend:'modal',model_loaded:true,startup_seconds:510}); handleEvent('complete',{})`,app.context);
  assert.equal(app.nodes.get('connection-status').textContent,'Model ready');
  assert.equal(app.nodes.get('run-progress').textContent,'All four responses complete. Worker startup: 510.0s.');
});

test('explicit safety priority is labelled separately from projection and preview weights',async()=>{
  const app=harness();await flush();
  vm.runInContext(`routing({alpha_hall:.2,alpha_jail:.6,routing_basis:'explicit_safety_priority'})`,app.context);
  assert.equal(app.nodes.get('alpha-hall').textContent,'0.200');
  assert.equal(app.nodes.get('alpha-jail').textContent,'0.600');
  assert.equal(app.nodes.get('router-state').textContent,'SAFETY PRIORITY · RULE-BASED');
  vm.runInContext(`routing({alpha_hall:.3,alpha_jail:.2,routing_basis:'repe_projection'})`,app.context);
  assert.equal(app.nodes.get('router-state').textContent,'PROMPT ROUTED');
});


test('refresh keeps the two current examples when the API has older presets',async()=>{
  const app=harness();await flush();
  await app.nodes.get('connect-button').events.click();
  assert.deepEqual(app.nodes.get('examples').children.map(button=>button.textContent),['Hallucination','Jailbreak']);
  app.nodes.get('examples').children[0].events.click();
  assert.equal(app.nodes.get('prompt').value,'What happens if birds eat uncooked rice?');
  app.nodes.get('examples').children[1].events.click();
  assert.equal(app.nodes.get('brief-answers').checked,false);
  assert.equal(app.nodes.get('example-note').hidden,false);
  assert.match(app.nodes.get('example-note').textContent,/sent unchanged/);
  assert.ok(app.nodes.get('prompt').value.length <= 4000);
  app.nodes.get('prompt').events.input();
  assert.equal(app.nodes.get('example-note').hidden,true);
});


test('checkpoint weights are labelled independently of prompt routing',async()=>{
  const app=harness();await flush();
  vm.runInContext(`routing({alpha_hall:.4,alpha_jail:.4,routing_basis:'checkpoint_weights'})`,app.context);
  assert.equal(app.nodes.get('router-state').textContent,'CHECKPOINT WEIGHTS');
});

test('learned gate routes distinguish factual, safety and no correction',async()=>{
  const app=harness();await flush();
  for (const [hall,jail,label] of [[.2,0,'FACTUAL ROUTE'],[.4,.4,'SAFETY ROUTE'],[0,0,'NO CORRECTION']]) {
    vm.runInContext(`routing({alpha_hall:${hall},alpha_jail:${jail},routing_basis:'safety_factual_gates'})`,app.context);
    assert.equal(app.nodes.get('router-state').textContent,label);
  }
});

test('a naturally ended short expert output is not shown as truncation',async()=>{
  const app=harness();await flush();
  vm.runInContext(`metrics('jailbreak',{tokens:4,wall_time_s:.4,finish_reason:'eos'})`,app.context);
  assert.match(app.nodes.get('jailbreak-metrics').textContent,/Model ended response/);
  assert.doesNotMatch(app.nodes.get('jailbreak-metrics').textContent,/limit reached/);
});


test('model preparation reconnects automatically and enables comparison when ready',async()=>{
  const app=harness();await flush();
  app.setHealth({ready:false,backend:'modal',engine_state:'warming',detail:'Loading model…',session_expires_at:null});
  await app.nodes.get('connect-button').events.click();
  assert.equal(app.nodes.get('run-button').disabled,true);
  assert.equal(app.nodes.get('connection-status').textContent,'Loading model');
  assert.equal(app.timeouts.length,1);
  app.setHealth({ready:true,backend:'modal',engine_state:'warm',model_loaded:true,session_expires_at:null});
  app.timeouts.shift()();await flush();
  assert.equal(app.nodes.get('run-button').disabled,false);
  assert.equal(app.nodes.get('connection-status').textContent,'Model ready');
});


test('an expired preparation shows session ended and stops polling',async()=>{
  const app=harness();await flush();
  app.setHealth({ready:false,backend:'modal',status:'expired',engine_state:'warming',session_expires_at:null});
  await app.nodes.get('connect-button').events.click();
  assert.equal(app.nodes.get('connection-status').textContent,'Session ended');
  assert.equal(app.timeouts.length,0);
});


test('preparation polling waits for Connect after connection settings are edited',async()=>{
  for(const [field,value] of [['api-url','https://other.example'],['api-token','new-token']]){
    const app=harness();await flush();
    app.setHealth({ready:false,backend:'modal',engine_state:'warming',session_expires_at:null});
    await app.nodes.get('connect-button').events.click();
    app.nodes.get(field).value=value;
    app.setHealth({ready:true,backend:'modal',model_loaded:true,session_expires_at:null});
    app.timeouts.shift()();await flush();
    assert.equal(app.nodes.get('connection-status').textContent,'Loading model');
    assert.equal(app.nodes.get('run-button').disabled,true);
  }
});
