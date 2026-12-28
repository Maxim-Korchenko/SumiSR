'use strict';
const $ = id => document.getElementById(id);
const view = $('view'), before = $('original').firstElementChild, after = $('result').firstElementChild;
const statusLine = $('status'), tips = statusLine.textContent;
let src, sourceUrl, w=0, h=0, current, previous, busy=false, refreshing=false, ext='png', exact=false;
let zoom=1, dx=0, dy=0, cut=50, drag;
const clamp = (n,l,r) => Math.min(r,Math.max(l,n));
function message(s, error=false){
  statusLine.textContent=s;
  statusLine.classList.toggle('error',error);
}
async function request(url, options){
  const res=await fetch(url,options);
  if(!res.ok){
    const body=await res.json().catch(()=>({}));
    throw Error(typeof body.detail==='string'?body.detail:'Ошибка сервера. Проверьте размер и формат.');
  }
  return res;
}
async function loadModels(manual=false){
  if(busy||refreshing)return;
  const picker=$('model'), button=$('refreshModels'), info=$('modelNotice');
  const selected=picker.value;
  refreshing=button.disabled=picker.disabled=true;
  update();
  try{
    const data=await (await request('/api/models',{cache:'no-store'})).json();
    const groups=['Sumi Lite','Сохранённые шаги','Лучшая и последняя'].map(label=>{
      const el=document.createElement('optgroup');el.label=label;return el;
    });
    for(const [key,label] of Object.entries(data.models)){
      const i=key==='lite'||key.endsWith('.lite')?0:/\.[0-9]+$/.test(key)?1:2;
      groups[i].append(new Option(label,key));
    }
    picker.replaceChildren(...groups.filter(group=>group.childElementCount));
    if(Object.hasOwn(data.models,selected))picker.value=selected;
    const count=groups[1].childElementCount;
    info.hidden=!manual;
    info.classList.remove('error');
    info.textContent=count?'Список обновлён. Версий по шагам — '+count+'.':'Сохранённых шагов пока нет.';
    if(!picker.options.length)throw Error('Не найдены модели. Проверьте папки runs и weights.');
  }catch(e){
    info.textContent=e.message;info.hidden=false;info.classList.add('error');
  }finally{
    refreshing=button.disabled=false;
    picker.disabled=!picker.options.length;
    update();
  }
}
$('refreshModels').onclick=()=>loadModels(true);
function filters(){
  const on=$('enhance').checked;
  return {clean:on?+$('clean').value:0,sharp:on?+$('sharp').value:0};
}
function update(){
  for(const name of ['clean','sharp']){
    $(name).disabled=!$('enhance').checked;
    $(name+'Value').value=$(name).disabled?'Выкл.':$(name).value+'%';
  }
  const {clean,sharp}=filters();
  const f=+$('factor').value;
  $('times').value=f===1?'×1 · исходный размер':'×'+f;
  if(!exact && w){
    $('width').value=Math.round(w*f);
    $('height').value=Math.round(h*f);
  }
  const a=+$('width').value,b=+$('height').value;
  let error='';
  if(!Number.isInteger(a)||!Number.isInteger(b)||a<w||b<h)
    error='Минимум '+w+' × '+h+' px.';
  else if(a>w*4||b>h*4) error='Максимум ×4 по каждой стороне.';
  else if(a*b>40000000||Math.max(a,b)>30000) error='Максимум 40 Мп и 30 000 px по длинной стороне.';
  $('target').textContent=!w?'Загрузите изображение':error||w+' × '+h+' → '+a+' × '+b+' px';
  $('target').classList.toggle('error',!!w&&!!error);
  const changed=current&&(current.width!==a||current.height!==b||current.model!==$('model').value||
    current.clean!==clean||current.sharp!==sharp);
  $('run').textContent=changed?'Применить изменения':'Обработать';
  $('save').textContent=changed?'Скачать предыдущий результат':'Скачать результат';
  $('run').disabled=!w||!!error||!$('model').value||busy||refreshing;
  $('model').title=$('model').selectedOptions[0]?.text||'';
  return {width:a,height:b};
}
function mode(on){
  exact=on;
  $('sizes').hidden=!on; $('factors').hidden=on;
  $('scale').classList.toggle('on',!on); $('pixels').classList.toggle('on',on);
  update();
}
$('pixels').onclick=()=>mode(true);
$('scale').onclick=()=>mode(false);
$('factor').oninput=update;
$('model').onchange=$('enhance').onchange=$('clean').oninput=$('sharp').oninput=update;
$('defaults').onclick=()=>{
  $('enhance').checked=true;
  for(const name of ['clean','sharp']) $(name).value=$(name).defaultValue;
  update();
};
function sync(fromWidth){
  if($('lock').checked&&w){
    if(fromWidth) $('height').value=Math.round($('width').value*h/w);
    else $('width').value=Math.round($('height').value*w/h);
  }
  update();
}
$('width').oninput=()=>sync(true);
$('height').oninput=()=>sync(false);
$('lock').onchange=()=>sync(true);
$('help').onclick=()=>$('guide').showModal();
$('close').onclick=()=>$('guide').close();

function split(n){
  cut=clamp(n,0,100);
  view.style.setProperty('--cut',cut+'%');
  $('divider').setAttribute('aria-valuenow',Math.round(cut));
}
function draw(){
  if(!w)return;
  const W=view.clientWidth,H=view.clientHeight;
  const ratio=current?current.width/current.height:w/h;
  const width=Math.min(W,H*ratio)*zoom,height=width/ratio;
  const mx=Math.max(0,(width-W)/2),my=Math.max(0,(height-H)/2);
  dx=clamp(dx,-mx,mx); dy=clamp(dy,-my,my);
  for(const img of [before,after]){
    img.style.width=width+'px';img.style.height=height+'px';
    img.style.transform='translate('+((W-width)/2+dx)+'px,'+((H-height)/2+dy)+'px)';
  }
  $('reset').title='Вписать в окно · сейчас '+Math.round(width*(window.devicePixelRatio||1)*100/(current?current.width:w))+'%';
}
function reset(){zoom=1; dx=dy=0;split(50);draw()}
function magnify(mult,x=0,y=0){
  if(!w)return;
  const next=clamp(zoom*mult,Math.min(1,zoom),Math.max(32,zoom));
  dx=x-(x-dx)*next/zoom; dy=y-(y-dy)*next/zoom;
  zoom=next;draw();
}
view.addEventListener('wheel',e=>{
  if(!w)return;
  e.preventDefault();
  const r=view.getBoundingClientRect();
  magnify(Math.exp(-clamp(e.deltaY,-200,200)*.002),e.clientX-r.left-r.width/2,e.clientY-r.top-r.height/2);
},{passive:false});
view.onpointerdown=e=>{
  if(!w||e.button!==0||e.target.closest('button'))return;
  view.setPointerCapture(e.pointerId);
  drag={id:e.pointerId,x:e.clientX,y:e.clientY,dx,dy,split:e.target.closest('#divider')};
};
view.onpointermove=e=>{
  if(!drag||drag.id!==e.pointerId)return;
  if(drag.split)split((e.clientX-view.getBoundingClientRect().left)*100/view.clientWidth);
  else {dx=drag.dx+e.clientX-drag.x;dy=drag.dy+e.clientY-drag.y;draw()}
};
view.onlostpointercapture=()=>drag=null;
$('divider').onkeydown=e=>{
  if(['ArrowLeft','ArrowRight'].includes(e.key)) {e.preventDefault();split(cut+(e.key==='ArrowRight'?2:-2))}
};
view.ondblclick=$('reset').onclick=reset;
$('more').onclick=()=>magnify(1.4);
$('less').onclick=()=>magnify(1/1.4);
$('actual').onclick=()=>{
  if(!w)return;
  const fit=Math.min(view.clientWidth/(current?current.width:w),view.clientHeight/(current?current.height:h));
  const next=1/(fit*(window.devicePixelRatio||1));
  dx*=next/zoom;dy*=next/zoom;zoom=next;draw();
};
$('full').onclick=()=>view.requestFullscreen();
$('exit').onclick=()=>document.exitFullscreen();
new ResizeObserver(draw).observe(view);

function setLeft(){
  const mode=$('left').value;
  const base=current&&current.baseUrl!==current.url&&mode==='base';
  const other=previous&&mode==='previous';
  before.src=other?previous.url+'png':base?current.baseUrl+'png':sourceUrl;
  $('leftTag').textContent=other?previous.label:base?'Без фильтров':'Исходник';
  $('rightTag').textContent=other?current.label:base?'Чистые линии':current?.label||'Результат';
}
$('left').onchange=setLeft;
function showPair(on){
  for(const id of ['divider','tags','result'])$(id).hidden=!on;
  $('original').classList.toggle('split',on);
  $('save').disabled=!on;
  const enhanced=on&&current.baseUrl!==current.url;
  const left=$('left'), old=left.value;
  left.replaceChildren(new Option('Исходник','source'));
  if(enhanced)left.add(new Option('Без фильтров','base'));
  if(previous)left.add(new Option(previous.label,'previous'));
  left.value=previous?'previous':enhanced&&old==='base'?'base':'source';
  $('compare').hidden=left.options.length<2;
  $('pairTitle').hidden=!$('compare').hidden;
  setLeft();
}
async function choose(file){
  if(!file||busy)return;
  const url=URL.createObjectURL(file),img=new Image();
  img.src=url;
  try{
    await img.decode();
    if(img.naturalWidth*img.naturalHeight>12000000)throw Error('Максимальный размер исходника — 12 Мп.');
  }catch(e){URL.revokeObjectURL(url);message(e.name==='EncodingError'?'Не удалось прочитать изображение.':e.message,true);return}
  if(sourceUrl)URL.revokeObjectURL(sourceUrl);
  sourceUrl=url;$('left').value='source';
  src=file;w=img.naturalWidth;h=img.naturalHeight;
  current=null;previous=null;showPair(false);after.removeAttribute('src');
  $('blank').hidden=true;$('drop').textContent='';$('drop').style.backgroundImage='url('+url+')';
  $('source').textContent='Исходник · '+w+' × '+h+' px';
  $('width').value=Math.round(w*$('factor').value);$('height').value=Math.round(h*$('factor').value);
  message(tips);update();reset();
}
$('pick').onclick=$('drop').onclick=()=>$('file').click();
$('file').onchange=e=>{choose(e.target.files[0]);e.target.value=''};
document.ondragover=e=>e.preventDefault();
document.ondrop=e=>{e.preventDefault();choose(e.dataTransfer.files[0])};
document.onpaste=e=>choose(e.clipboardData.files[0]);

$('run').onclick=async()=>{
  const size=update(),model=$('model').value,form=new FormData();
  const {clean,sharp}=filters();
  form.set('file',src);form.set('model',model);
  form.set('width',size.width); form.set('height',size.height);
  form.set('clean',clean);form.set('sharp',sharp);
  busy=$('settings').disabled=$('save').disabled=true;
  $('wait').hidden=false;
  const start=Date.now();
  const tick=()=>$('timer').textContent='Обработка · '+Math.floor((Date.now()-start)/1000)+' с';
  tick();const clock=setInterval(tick,1000);
  try{
    const data=await (await request('/api/restore',{method:'POST',body:form})).json();
    const url='/api/image/'+data.id+'/';
    const img=new Image();img.src=url+'png';await img.decode();
    const sameSize=current&&current.width===size.width&&current.height===size.height;
    const baseUrl='/api/image/'+data.base_id+'/';
    const sameSettings=sameSize&&current.clean===clean&&current.sharp===sharp;
    previous=sameSettings&&current.model!==model?current:null;
    const label=$('model').selectedOptions[0].text.replace(/ \((CPU|CUDA)\)$/,'').replace(/^Sumi-6 · /,'');
    current={...size,url,model,clean,sharp,baseUrl,label};after.src=img.src;
    showPair(true);
    if(sameSize)draw();else reset();
    const settings=(clean||sharp)?' · Очистка '+clean+'% · Чёткость '+sharp+'%':' · Без фильтров';
    message(size.width+' × '+size.height+' px · '+$('model').selectedOptions[0].text+settings+' · '+data.seconds+' с');
  }catch(e){message(e.message,true)}
  finally{
    clearInterval(clock);$('wait').hidden=true;busy=$('settings').disabled=false;
    $('save').disabled=!current;update();
  }
};
const hints={png:$('hint').textContent,jpg:'JPEG · качество 95%. Прозрачные участки станут белыми.',webp:'WebP без потерь · сохраняет прозрачность.'};
for(const btn of $('formats').children)btn.onclick=()=>{
  ext=btn.dataset.ext;
  for(const b of $('formats').children)b.classList.toggle('on',b===btn);
  $('hint').textContent=hints[ext];
};
$('save').onclick=async()=>{
  const item=current,format=ext;
  $('save').disabled=true;$('save').textContent='Подготовка…';
  try{
    const blob=await (await request(item.url+format)).blob();
    const link=document.createElement('a');
    link.href=URL.createObjectURL(blob);
    const suffix=item.clean||item.sharp?'_c'+item.clean+'_s'+item.sharp:'';
    link.download=item.model+'_'+item.width+'x'+item.height+suffix+'.'+format;
    link.click();setTimeout(()=>URL.revokeObjectURL(link.href),30000);
  }catch(e){message(e.message,true)}
  finally{$('save').disabled=busy||!current;update()}
};
loadModels();
