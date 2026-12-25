// Local file import. Keep the previous report intact if any input is invalid.
const folds=__FOLDS__;
function tokenize(value){
 const text=Array.from(value.normalize('NFKC'),ch=>folds[ch]??ch.toLowerCase()).join('');
 return text.match(/[\p{L}\p{N}]+/gu)||[];
}
function score(answer,refs){
 const words=tokenize(answer),counts=new Map();
 for(const w of words)counts.set(w,(counts.get(w)||0)+1);
 let match=0,f1=0;
 if(words.length)for(const ref of refs){
  const left=new Map(counts);
  let shared=0;
  for(const w of ref)if(left.get(w)>0){shared++;left.set(w,left.get(w)-1)}
  f1=Math.max(f1,2*shared/(words.length+ref.length));
  if(words.length===ref.length&&words.every((w,i)=>w===ref[i]))match=1;
 }
 return {answer,match,f1};
}
const nonblank=v=>typeof v==='string'&&v.trim().length>0;
async function parseFile(file){
 const text=new TextDecoder('utf-8',{fatal:true}).decode(await file.arrayBuffer());
 const records=new Map();
 let kind;
 for(const [index,line] of text.split(/\r?\n/).entries()){
  if(!line.trim())continue;
  function fail(msg){throw Error(file.name+' · line '+(index+1)+' · '+msg)}
  let r;
  try{r=JSON.parse(line)}catch{fail('Invalid JSON')}
  if(!nonblank(r?.id))fail('Missing string ID');
  if(records.has(r.id))fail('Duplicate ID '+r.id);
  const type=Object.hasOwn(r,'references')?'benchmark':'answers';
  if(kind&&kind!==type)fail('Mixed file types');
  kind=type;
  if(type==='benchmark'){
   const {id,question,references,evidence=[]}=r;
   if(!nonblank(question)||!Array.isArray(references)||!references.length||
     !references.every(nonblank)||!Array.isArray(evidence)||!evidence.every(nonblank))
    fail('Check question, references and evidence');
   records.set(id,{id,question,references,evidence});
  }else{
   if(typeof r.answer!=='string')fail('Expected a string answer');
   records.set(r.id,r.answer);
  }
 }
 if(!kind)throw Error(file.name+' is empty');
 return {name:file.name,kind,records};
}
async function loadFiles(files){
 if(!files.length||$('open').disabled)return;
 $('reset').disabled=true;$('open').disabled=true;
 $('notice').textContent='Reading local files…';
 try{
  const parsed=await Promise.all(Array.from(files,parseFile));
  const benchmarks=parsed.filter(f=>f.kind==='benchmark');
  if(benchmarks.length>1)throw Error('Select one benchmark at a time.');
  const replacing=benchmarks.length===1;
  const data=replacing?[...benchmarks[0].records.values()]:cases;
  const results=replacing?[]:[...runs];
  const references=data.map(c=>c.references.map(tokenize));
  for(const f of parsed.filter(f=>f.kind==='answers')){
   const name=f.name.replace(/\.jsonl$/i,'');
   if(!name||results.some(r=>r.name===name))throw Error('Use a unique run filename: '+f.name);
   const cells=data.map((c,i)=>{
    if(!f.records.has(c.id))throw Error(f.name+' is missing '+c.id);
    return score(f.records.get(c.id),references[i]);
   });
   if(f.records.size!==data.length)throw Error(f.name+' has unexpected IDs');
   const mean=k=>cells.reduce((sum,c)=>sum+c[k],0)/cells.length;
   results.push({name,cells,exact:mean('match'),f1:mean('f1')});
  }
  if(results.length<2)throw Error('Select the benchmark and at least two answer files together.');
  const previous=+base.value;
  dataset=replacing?benchmarks[0].name:dataset;
  cases=data;runs=results;
  initialize(replacing?0:previous,replacing?1:runs.length-1);
  $('notice').textContent='';
 }catch(err){$('notice').textContent=err.message}
 finally{$('reset').disabled=false;$('open').disabled=false;$('files').value=''}
}
$('open').onclick=()=>$('files').click();
$('files').onchange=e=>loadFiles(e.target.files);
window.ondragover=e=>{e.preventDefault();$('drop').classList.add('drag')};
window.ondragleave=()=>$('drop').classList.remove('drag');
window.ondrop=e=>{e.preventDefault();$('drop').classList.remove('drag');loadFiles(e.dataTransfer.files)};
function saveFile(text,name,mime){
 const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([text],{type:mime}));
 a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(a.href),2000);
}
$('save').onclick=()=>{
 const copy=document.documentElement.cloneNode(true);
 for(const id of ['ranking','base','next','cards','filters','delta','summary','page','notice','dataset','matrix'])
  copy.querySelector('#'+id).replaceChildren();
 copy.querySelector('#open').disabled=false;
 copy.querySelector('#payload').textContent=JSON.stringify({dataset,cases,runs,pair:[+base.value,+next.value]}).replace(/</g,'\\u003c');
 saveFile('<!doctype html>'+copy.outerHTML,'EvalForge-review.html','text/html');
};
function matrix(){
 const box=$('matrix');box.replaceChildren();
 if(cases.length>100){$('map').hidden=true;return}
 $('map').hidden=false;
 for(const r of runs){
  const line=add(box,'div','','strip');
  add(line,'small',r.name);
  r.cells.forEach((v,i)=>{
   const btn=add(line,'button',v.match?'✓':'×',v.match?'hit':'miss');
   btn.title=r.name+' · '+cases[i].id+' · '+v.answer;
   btn.setAttribute('aria-label',r.name+' '+cases[i].id+(v.match?' match':' miss'));
   btn.onclick=()=>{
    if(r!==runs[base.value])next.value=runs.indexOf(r);
    selectedId=cases[i].id;$('query').value=selectedId;compare();
    $('cards').scrollIntoView({block:'start'});
   };
  });
 }
}
