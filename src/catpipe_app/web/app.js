'use strict';
const $ = id => document.getElementById(id);
const nav = document.querySelector('nav'), article = document.querySelector('article');
let styles={};
const radius = s => .89*(styles[s]?.[1]||.8);
const color = s => styles[s]?.[0]||'#728dac';
const label = name => name.endsWith('_mig') ? name.slice(0,-4)+' 扩散' : name.replace('_to_', ' → ').replaceAll('_',' + ');
const fixed = (n, digits=4) => Number.isFinite(n) ? n.toFixed(digits) : '—';
let projects, campaign, current=-1, records, selected, request=0, timer, phase=0;
let panX=0, panY=0;
let panels=[], yaw, pitch, zoom, center, span, focus;
function add(parent,tag,text) {
  const el=document.createElement(tag);
  el.textContent=text;
  parent.append(el);
  return el;
}
function cards(id, entries) {
  $(id).replaceChildren();
  for(const [name,value] of entries) {
    const box=add($(id),'div','');
    add(box,'small',name);
    add(box,'strong',value);
  }
}
async function get(route) {
  const response=await fetch('/'+route);
  if(!response.ok) throw Error('数据暂不可用，请确认结果文件完整后刷新。');
  return response.json();
}
async function refresh(target) {
  try {
    $('viewer').classList.remove('slab-preview');
    $('backEditor').hidden=true;
    const index=Number.isInteger(target)?target:$('projects').selectedIndex;
    styles=await get('elements');
    projects=await get('projects');
    $('projects').replaceChildren(...projects.map(p=>new Option(p.name)));
    if(!projects.length) {
      article.hidden=true;
      document.querySelector('h2').textContent='暂无结果';
      $('notice').textContent='请打开计算目录或 Verified ZIP，或在项目页新建任务。';
      return;
    }
    $('projects').selectedIndex=Math.max(0,index);
    openProject(current===-1 || Number.isInteger(target));
  } catch(err) { $('notice').textContent=err.message; }
}
function openProject(reset=true) {
  campaign=projects[$('projects').selectedIndex];
  const jobs=campaign.jobs;
  const ads=jobs[0]?.type==='adsorption';
  $('filter').hidden=ads;
  if(ads) $('filter').value='';
  $('query').placeholder=ads?'搜索吸附物':'搜索反应，如 CO 或 CH3';
  nav.parentElement.querySelector('h3').firstChild.textContent=ads?'吸附物 ':'反应列表 ';
  if(reset) {
    $('filter').value=$('query').value='';
    current=jobs.findIndex(j=>j.name==='CO_to_C_O');
  }
  const verified=jobs.filter(j=>['verified','strict_verified'].includes(j.state));
  cards('stats',ads ?
    [['吸附物种',jobs.length],['有有效构型',jobs.filter(j=>j.state==='ready').length],
     ['无有效构型',jobs.filter(j=>j.state==='empty').length],['计算失败',jobs.filter(j=>j.state==='error').length]] :
    campaign.archive ?
    [['归档反应',jobs.length],['通过 Verified',verified.length],['导出等级',campaign.level]] :
    [['已完成',jobs.filter(j=>j.complete||['blocked','filtered'].includes(j.state)).length+' / '+jobs.length],
     ['Verified 反应',verified.length],
     ['Verified 指纹组',jobs.reduce((n,j)=>n+(j.verified_groups||0),0)],
     ['已尝试配对',jobs.reduce((n,j)=>n+(j.attempts||0),0)]]);
  list(true);
}
function list(force=false) {
  nav.replaceChildren();
  if(!campaign) return;
  const q=$('query').value.toLowerCase(), filter=$('filter').value;
  campaign.jobs.forEach((j,i)=>{
    const state=j.state==='strict_verified'?'verified':['verified','good'].includes(j.state)?j.state:'other';
    if(filter && filter!==state) return;
    if(!(j.name+' '+label(j.name)).toLowerCase().includes(q)) return;
    const b=add(nav,'button',label(j.name));
    b.title=j.state;
    b.className=state;
    b.dataset.index=i;
    b.onclick=()=>load(i);
  });
  $('count').textContent=nav.childElementCount;
  const active=nav.querySelector('[data-index="'+current+'"]');
  if(!active || force) load(active?current:Number(nav.firstChild?.dataset.index));
  else active.classList.add('active');
}
function stop() {
  clearInterval(timer);
  timer=null;
  phase=0;
  $('play').textContent='播放虚频动画';
}
async function load(i) {
  const ticket=++request;
  stop();
  current=i;
  article.hidden=true;
  const job=campaign.jobs[i];
  document.querySelector('h2').textContent=job?label(job.name):'未找到反应';
  $('quality').textContent=job?.state || '';
  $('quality').className=job?.state || '';
  $('sub').textContent=$('notice').textContent='';
  if(!job) return;
  for(const b of nav.children) b.classList.toggle('active', Number(b.dataset.index)===i);
  nav.querySelector('.active')?.scrollIntoView({block:'nearest'});
  $('sub').textContent=campaign.archive?'最佳 TS 汇总 · '+campaign.level:
    [job.type,job.attempts!=null?job.attempts+' 对尝试':null,
     job.verified_groups!=null?job.verified_groups+' 组 Verified':null,
     job.seconds!=null?fixed(job.seconds,1)+' s':null,job.stop_reason||job.reason].filter(Boolean).join('   ·   ');
  $('notice').textContent='正在读取结构…';
  try {
    const result=await get('detail/'+$('projects').selectedIndex+'/'+i);
    if(ticket!==request) return;
    records=result;
    if(job.type==='adsorption'){
      $('sub').textContent='吸附构型 · '+campaign.name;
      $('notice').textContent=records.length?'':(job.state==='empty'?'未识别到有效吸附构型。':'该物种尚无可用结果。');
      if(!records.length)return;
      $('saddles').replaceChildren(new Option('最低能吸附构型 · '+job.name));
      return show();
    }
    $('notice').textContent=records.length?'':'暂未写出 Good 或 Verified 结构。';
    if(!records.length) return;
    $('saddles').replaceChildren(...records.map(r=>new Option(
      (r.quality==='strict_verified'?'Strict Verified':r.verified?'Verified':'Good')+'  ·  '+fixed(r.ts.energy)+' eV  ·  '+r.key)));
    $('saddles').selectedIndex=Math.max(0,records.findIndex(r=>r.verified));
    show();
  } catch(err) { if(ticket===request) $('notice').textContent=err.message; }
}
function show() {
  stop();
  article.hidden=false;
  selected=records[$('saddles').selectedIndex];
  if(selected.adsorption){
    const frame=selected.adsorption;
    $('play').hidden=true;
    $('origin').textContent='来自该物种的 best.arc，能量包含基底与吸附物。';
    cards('metrics',[['体系总能 / eV',fixed(frame.energy)],['原子数',frame.atoms.length]]);
    renderFrames(frame,()=>panel('IS',campaign.jobs[current].name+' 吸附构型',frame));
    return;
  }
  const {start,ts,end,verified,imaginary,fmax,movie}=selected;
  $('play').hidden=!movie?.length;
  $('atom').textContent='';
  $('origin').textContent=!start?'仅有归档 TS，未提供端点和动画。':
    (verified?'IS / FS 来自双下坡弛豫。':'IS / FS 为 NEB 输入端点，尚未通过双下坡验证。')+
    '三帧仅用于结构对照。XYZ 导出原胞静态坐标。';
  const values=[['TS 能量 / eV',fixed(ts.energy)],['虚频 / cm^-1',fixed(imaginary,1)]];
  if(start) values.push(['正向能垒 / eV',fixed(ts.energy-start.energy)],['逆向能垒 / eV',fixed(ts.energy-end.energy)]);
  if(fmax!=null) values.push(["最大力 / eV/Å",fixed(fmax)]);
  cards('metrics',values);
  renderFrames(ts,()=>{
    if(start) panel('IS','初态',start);
    panel('TS','过渡态',ts);
    if(end) panel('FS','终态',end);
  });
}
function renderFrames(frame,build) {
  $('view').replaceChildren();
  $('legend').replaceChildren();
  for(const s of new Set(frame.atoms.map(a=>a[0]))) {
    add($('legend'),'span',s).style.setProperty('--color',color(s));
  }
  panels=[];
  build();
  fit();
  reset();
}
const repeats=['na','nb','nc'];
function shift(cell, offset) {
  return [0,1,2].map(k=>offset.reduce((v,n,i)=>v+n*cell[i][k],0));
}
function copies(frame,atoms) {
  if(!frame.cell) return atoms.map(([s,...xyz],i)=>({s,xyz,i,offset:[0,0,0]}));
  const [a,b,c]=repeats.map(id=>Number($(id).value));
  const out=[];
  for(let x=0;x<a;x++) for(let y=0;y<b;y++) for(let z=0;z<c;z++) {
    const offset=[x,y,z].map((v,i)=>v-Math.floor(([a,b,c][i]-1)/2));
    const t=shift(frame.cell,offset);
    atoms.forEach(([s,...xyz],i)=>out.push({s,i,offset,xyz:xyz.map((v,j)=>v+t[j])}));
  }
  return out;
}
function fit() {
  $('atom').textContent='';
  const points=[];
  for(const p of panels) {
    p.static=copies(p.frame,p.frame.atoms);
    for(const a of p.static) points.push([a.s,...a.xyz]);
  }
  $('copies').textContent=panels[0].static.length+' 原子 / 帧';

  const lo=[Infinity,Infinity,Infinity],hi=lo.map(n=>-n);
  for(const a of points) for(let i=0;i<3;i++) {
    lo[i]=Math.min(lo[i],a[i+1]);hi[i]=Math.max(hi[i],a[i+1]);
  }
  center=lo.map((n,i)=>(n+hi[i])/2);
  span=points.reduce((m,a)=>Math.max(m,Math.hypot(...center.map((c,i)=>a[i+1]-c))+radius(a[0])),0)*2;
  panX=panY=0;
  zoom=1;
}
function repeat(n) {
  for(const id of repeats) {
    const el=$(id);
    el.value=n?(id==='nc'?1:n):Math.max(1,Math.min(6,Math.round(+el.value)||1));
  }
  fit();draw();
}
for(const id of repeats) $(id).onchange=()=>repeat();
for(const b of document.querySelectorAll('[data-repeat]')) b.onclick=()=>repeat(+b.dataset.repeat);
$('cell').onclick=()=>{$('cell').classList.toggle('active');draw();};
function reset() {
  focus=null;panX=panY=0;
  for(const p of panels) p.fig.hidden=false;
  yaw=-.25; pitch=1.13; zoom=1;
  draw();
}
function panel(key,name,frame) {
  const fig=add($('view'),'figure','');
  fig.className=key.toLowerCase();
  add(fig,'figcaption',key+'   ·   '+name);
  const canvas=add(fig,'canvas','');
  canvas.setAttribute('aria-label',name+'三维结构');
  add(fig,'footer',frame.fixed?'× 固定原子':fixed(frame.energy)+' eV');
  const p={key,frame,canvas,fig};
  panels.push(p);
  let drag;
  canvas.onpointerdown=e=>{
    canvas.setPointerCapture(e.pointerId);
    drag=[e.clientX,e.clientY,yaw,pitch,panX,panY,e.shiftKey];
  };
  canvas.onpointermove=e=>{
    if(!drag) return;
    if(drag[6]) {
      panX=drag[4]+e.clientX-drag[0];panY=drag[5]+e.clientY-drag[1];
      draw();return;
    }
    yaw=drag[2]+(e.clientX-drag[0])*.012;
    pitch=drag[3]-(e.clientY-drag[1])*.012;
    draw();
  };
  canvas.onpointercancel=()=>drag=null;
  canvas.onpointerup=e=>{
    if(drag && Math.hypot(e.clientX-drag[0],e.clientY-drag[1])<4) {
      const hit=p.projected.findLast(a=>Math.hypot(a.x-e.offsetX,a.y-e.offsetY)<a.r);
      $('atom').textContent=hit ? key+'  ·  '+hit.s+' #'+(hit.i+1)+'  晶胞 ['+hit.offset.join(', ')+']    ( '+hit.xyz.map(n=>fixed(n)).join(', ')+' ) Å':'';
    }
    drag=null;
  };
  canvas.ondblclick=()=>{
    focus=focus?null:p;
    for(const other of panels) other.fig.hidden=!!focus && other!==focus;
    draw();
  };
  canvas.onwheel=e=>{
    e.preventDefault();
    zoom=Math.min(6,Math.max(.4,zoom*Math.exp(-e.deltaY*.001)));
    draw();
  };
}
// Spatial bins include every displayed image, including adjacent cells.
function neighbors(ctx, atoms, scale) {
  const bins=new Map();
  const width=atoms.reduce((m,a)=>Math.max(m,radius(a.s)),0)*2.31/.89;
  for(const a of atoms) {
    const key=a.xyz.map(v=>Math.floor(v/width)).join();
    if(!bins.has(key)) bins.set(key,[]);
    bins.get(key).push(a);
  }
  ctx.lineWidth=Math.max(1,.15*scale);
  ctx.strokeStyle='#8394a3';
  for(const a of atoms) {
    const [x,y,z]=a.xyz.map(v=>Math.floor(v/width));
    for(let i=x-1;i<=x+1;i++) for(let j=y-1;j<=y+1;j++) for(let k=z-1;k<=z+1;k++)
    for(const b of bins.get([i,j,k].join())||[]) {
      if(a.order>=b.order || (a.s==='Fe' && b.s==='Fe')) continue;
      const cutoff=1.15*(radius(a.s)+radius(b.s))/.89;
      if(Math.hypot(...a.xyz.map((x,i)=>x-b.xyz[i]))<=cutoff) {
        ctx.beginPath();ctx.moveTo(a.x,a.y);ctx.lineTo(b.x,b.y);ctx.stroke();
      }
    }
  }
}
$('links').onclick=()=>{ $('links').classList.toggle('active'); draw(); };
function draw() {
  const cy=Math.cos(yaw),sy=Math.sin(yaw),cp=Math.cos(pitch),sp=Math.sin(pitch);
  for(const p of panels) {
    const {canvas,frame}=p;
    const w=canvas.clientWidth,h=canvas.clientHeight;
    if(!w || !h) continue;
    const dpr=window.devicePixelRatio||1, scale=Math.min(w,h)*zoom/span;
    canvas.width=w*dpr; canvas.height=h*dpr;
    const ctx=canvas.getContext('2d');
    ctx.scale(dpr,dpr);
    function projectPoint(xyz) {
      const [a,b,c]=xyz.map((v,k)=>v-center[k]), y=sy*a+cy*b;
      return {x:w/2+panX+scale*(cy*a-sy*b),y:h/2+panY-scale*(cp*y+sp*c),z:cp*c-sp*y};
    }
    const atoms=p.key==='TS' && timer?copies(frame,selected.movie[phase]):p.static;
    p.projected=atoms.map((a,order)=>({...a,...projectPoint(a.xyz),order,r:scale*radius(a.s)}))
      .sort((a,b)=>a.z-b.z);
    if($('links').classList.contains('active')) neighbors(ctx,p.projected,scale);
    for(const {x,y,r,s,i} of p.projected) {
      ctx.fillStyle=color(s);
      ctx.strokeStyle='#101010';ctx.lineWidth=1;
      ctx.beginPath();ctx.arc(x,y,r,0,2*Math.PI);ctx.fill();ctx.stroke();
      if(frame.fixed?.[i]) {
        const t=r*.55;
        ctx.beginPath();ctx.moveTo(x-t,y-t);ctx.lineTo(x+t,y+t);
        ctx.moveTo(x+t,y-t);ctx.lineTo(x-t,y+t);ctx.stroke();
      }
    }
    if(frame.cell && $('cell').classList.contains('active')) {
      ctx.save();ctx.setLineDash([5,4]);ctx.lineWidth=1.1;ctx.strokeStyle='#204362b0';
      for(let i=0;i<atoms.length;i+=frame.atoms.length) {
        for(let mask=0;mask<8;mask++) {
          const v=atoms[i].offset.map((n,k)=>n+((mask>>k)&1));
          const a=projectPoint(shift(frame.cell,v));
          for(let k=0;k<3;k++) if(!(mask&(1<<k))) {
            const b=projectPoint(shift(frame.cell,v.map((n,j)=>n+(j===k?1:0))));
            ctx.beginPath();ctx.moveTo(a.x,a.y);ctx.lineTo(b.x,b.y);ctx.stroke();
          }
        }
      }
      ctx.restore();
    }
  }
}
$('play').onclick=()=>{
  if(timer) stop();
  else {
    $('play').textContent='停止动画';
    timer=setInterval(()=>{phase=(phase+1)%selected.movie.length;draw();},65);
  }
  draw();
};
$('save').onclick=()=>{
  const text=panels.map(({key,frame})=>[frame.atoms.length,key+' energy_eV='+frame.energy,
    ...frame.atoms.map(row=>row.join(' '))].join('\n')).join('\n')+'\n';
  const link=document.createElement('a');
  link.href=URL.createObjectURL(new Blob([text],{type:'text/plain'}));
  link.download=campaign.jobs[current].name+'_'+selected.key+'.xyz';
  link.click();
  setTimeout(()=>URL.revokeObjectURL(link.href),1000);
};
$('top').onclick=()=>{yaw=pitch=0;draw();};
$('side').onclick=()=>{yaw=0;pitch=Math.PI/2;draw();};
$('reset').onclick=reset;
$('projects').onchange=()=>openProject();
$('saddles').onchange=show;
$('query').oninput=$('filter').onchange=()=>list();
$('refresh').onclick=refresh;
window.onresize=draw;
