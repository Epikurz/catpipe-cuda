'use strict';
const session=location.hash.slice(1)||sessionStorage.getItem('cc-session');
if(location.hash) {
  sessionStorage.setItem('cc-session',session);
  history.replaceState(null,'',location.pathname);
}
let meta, source, dirty=false, watch, monitor, activePage, statusTicket=0;
const forms={}, pages={}, tabs={};
const names={project:'项目准备',ads:'吸附物库',surfaces:'多表面',compute:'计算与进度',standalone:'计算工具箱',viewer:'结构浏览',profiles:'PES 与分析',archive:'归档与补算',tools:'网络工具',help:'使用指南'};
const titles={device:'计算设备',batch_size:'批量大小 / auto',dispersion:'DFT-D3 色散修正',structure:'表面文件',
  is_region:'吸附区域',fix_bottom_fraction:'底层固定比例',carbon_vacancy:'表面碳空位',fmax:'最大力 eV/Å',
  max_steps:'弛豫步数',batch_is:'跨物种合批 IS（并行反应数 > 1）',batch_fs:'跨解离反应合批 FS（并行反应数 > 1）',overlap_pairing:'CPU 配对与 GPU 弛豫并行（默认开，需关闭 FS 合批）',strategy:'搜索策略',min_pairs:'最少配对',max_pairs:'最多配对',verified_target:'Verified 目标',
  good_target:'Good 目标',parallel_reactions:'并行反应数（1–128）',slots:'并行槽位',window:'调度窗口',energy_filter:'反应能筛选',energy_cutoff:'阈值 eV',
  frequency_scope:'频率范围',downhill:'双下坡',mass_weighted_screen:'质量加权辅助'};
const quality=['verified','good','strict_verified'];
async function api(action,params={}) {
  const response=await fetch('/work',{method:'POST',headers:{'Content-Type':'application/json','X-CatPipe':session},
    body:JSON.stringify({...params,action})});
  if(response.status===403) throw Error('请使用终端中带访问密钥的完整地址打开工作台。');
  const result=await response.json();
  if(!response.ok) throw Error(result.error||'操作失败');
  return result;
}
function showPage(key) {
  activePage=key;
  for(const k in pages) {
    pages[k].hidden=k!==key;
    tabs[k].classList.toggle('active',k===key);
  }
  $('desk').hidden=key==='viewer';
  if(key==='viewer') draw();
  else {stop(); $('message').textContent='';}
}
function button(parent,text,fn,primary=false) {
  const b=add(parent,'button',text);
  if(primary) b.className='primary';
  b.onclick=async()=>{
    b.disabled=true;
    try {await fn();}
    catch(err) {message(err.message,true);}
    finally {b.disabled=false;}
  };
  return b;
}
function message(text,error=false) {
  $('message').textContent=text;
  $('message').className=error?'error':'';
  if(text) $('message').scrollIntoView({block:'nearest'});
}
function group(page,title,note='') {
  const box=add(pages[page],'div','');
  box.className='box';
  add(box,'h3',title);
  if(note) add(box,'small',note);
  const grid=add(box,'div','');
  grid.className='grid';
  return grid;
}
function actions(grid) {
  const div=add(grid.parentNode,'div','');
  div.className='actions';
  return div;
}
function field(grid,id,title,type='text',value='',hint='') {
  const wrap=add(grid,'div','');
  const label=add(wrap,'label',title);
  label.htmlFor='f-'+id;
  const choice=Array.isArray(type);
  const el=add(wrap,choice?'select':type==='lines'?'textarea':'input','');
  el.id=label.htmlFor;
  forms[id]=el;
  if(choice) {
    for(const item of type) el.add(Array.isArray(item)?new Option(item[1],item[0]):new Option(item||'沿用默认值',item));
  } else if(type==='check') {
    el.type='checkbox';el.checked=!!value;
  } else el.placeholder=hint;
  if(value!=='' && type!=='check') el.value=value;
  if(['file','dir','lines'].includes(type)) wrap.className='wide';
  if(type==='dir'||type==='file') {
    wrap.classList.add('path');
    button(wrap,'选择',()=>browse(el,type));
  }
  return el;
}
const value=id=>forms[id].type==='checkbox'?forms[id].checked:forms[id].value.trim();
const collect=ids=>Object.fromEntries(ids.map(id=>[id,value(id)]));
const dialog=add(document.body,'dialog','');
async function browse(el,type,where) {
  let data;
  try {data=await api('browse',{path:where??value(el)});}
  catch(err) {
    if(where) {alert(err.message);return;}
    data=await api('browse',{path:meta.cwd});
  }
  dialog.replaceChildren();
  add(dialog,'h3',data.folder);
  const row=add(dialog,'div','');
  row.className='actions';
  const choose=p=>{el.value=p;el.dispatchEvent(new Event('input',{bubbles:true}));dialog.close();};
  button(row,'上一级',()=>browse(el,type,data.parent));
  button(row,'工作目录',()=>browse(el,type,meta.cwd));
  button(row,'模型库',()=>browse(el,type,'~/models'));
  if(type==='dir') button(row,'选择此目录',()=>choose(data.folder),true);
  button(row,'取消',()=>dialog.close());
  const list=add(dialog,'div','');
  list.className='paths';
  for(const [name,dir] of data.entries) {
    if(!dir && type==='dir') continue;
    const p=(data.folder==='/'?'':data.folder)+'/'+name;
    button(list,(dir?'▸  ':'')+name,()=>dir?browse(el,type,p):choose(p));
  }
  if(!dialog.open) dialog.showModal();
}
async function openDraft(spec,force=false) {
  if(!force && dirty && !confirm('放弃当前未保存的修改？')) return;
  const d=await api('open',spec);
  clearInterval(watch);
  clearStatus();
  source={...spec,snapshot:d};
  if(d.config) sessionStorage.setItem('cc-config',d.config);
  else sessionStorage.removeItem('cc-config');
  for(const field in meta.fields) {
    const [section,key]=field.split('.');
    forms[field].value=d.data[section]?.[key]??'';
  }
  forms['calculator.dispersion'].options[0].text='沿用默认值（'+(d.inherited_d3?'开启':'关闭')+'）';
  for(const key of ['slab','model','config']) forms[key].value=d[key];
  resetCatalog();
  forms.jobModel.value=d.model;forms.jobDevice.value=d.data.calculator?.device||'cuda:0';forms.jobD3.checked=d.d3;forms.jobDamping.value=d.data.calculator?.d3_damping||'zero';
  forms.jobBackend.value=d.data.calculator?.backend||'auto';
  forms.jobD3Backend.value=d.data.calculator?.d3_backend||'auto';
  forms.lines.value=forms.extra.value=forms.out.value='';
  $('preview').textContent='';
  forms.profileRoot.value=d.output||'';
  clearProfiles();
  if(d.output) {
    forms.retryModel.value=d.model;
    forms.root.value=forms.roots.value=forms.inputs.value=forms.attach.value=forms.retryRoot.value=d.output;
    forms.db.value=d.output+'/catpipe.db';
    forms.plan.value=d.plan;
  }
  $('current').textContent=(d.config||'未保存 · '+spec.template)+'   /   '+d.reactions+' 条输入   /   已载入 DFT-D3 '+(d.d3?'开启':'关闭');
  dirty=false;
  loadCatalog(false).catch(err=>message('反应库加载失败，仍可手工增补。'+err.message,true));
  message(d.config?'已打开项目，修改后请另存。':'已加载模板，请选择表面与势函数，再核对下方参数。');
}
function saved() {
  if(!source?.config || source.pending || dirty) throw Error('请先打开已保存的 TOML，或将当前修改另存为项目。');
  return source.config;
}
async function publish(action,only=false) {
  if(!source || source.pending) throw Error('请先载入模板或打开已有 TOML。');
  const data=await api(action,{...source,...collect(['model','slab','lines','extra','out']),
    settings:collect(Object.keys(meta.fields)),selection:reactionSelection,only});
  if(action==='slab') {
    ++request;
    stop();
    showPage('viewer');
    $('viewer').classList.add('slab-preview');
    $('backEditor').hidden=false;
    document.querySelector('h2').textContent='输入表面 · 固定原子预览';
    $('quality').textContent=$('notice').textContent='';
    $('sub').textContent=value('slab')||'待选择表面';
    $('play').hidden=true;
    article.hidden=false;
    $('atom').textContent='';
    $('origin').textContent='叉号表示固定原子。旋转和超胞只改变显示，原子编号按输入文件顺序。';
    cards('metrics',[['原胞原子',data.atoms.length],['固定',data.atoms.length-data.active],['可动',data.active]]);
    $('view').replaceChildren();
    $('legend').replaceChildren();
    for(const s of new Set(data.atoms.map(a=>a[0]))) add($('legend'),'span',s).style.setProperty('--color',color(s));
    panels=[];panel('Slab','输入表面',data);fit();reset();
    window.scrollTo(0,0);
    return;
  }
  if(data.config) await openDraft({config:data.config},true);
  $('preview').textContent=data.text;
  $('preview').scrollIntoView({block:'nearest'});
  message(data.config?'已保存并切换至 '+data.config:'预览已生成，未写入项目。');
}
function editor() {
  let g=group('project','选择起点','载入模板或打开 TOML。切换页面会保留本次草稿。路径基于服务工作目录 '+meta.cwd);
  field(g,'config','已有 TOML','file');
  field(g,'template','反应模板',[['co','CO 解离'],['four','四反应'],['network-131','131 反应'],['blank','空白'],['json','自选 JSON']],meta.default_template);
  field(g,'preset','计算预设',Object.keys(meta.presets),'standard');
  field(g,'json','自选网络 JSON','file');
  let row=actions(g);
  button(row,'载入模板',()=>openDraft(collect(['template','preset','json'])),true);
  button(row,'打开 TOML',()=>{if(!value('config')) throw Error('请选择 TOML');return openDraft({config:value('config')});});
  g=group('project','表面与势函数','请选择自己的表面文件。模型可稍后提供。');
  field(g,'slab','表面 · POSCAR / ARC / 周期 XYZ','file');
  button(actions(g),'使用 bcc Fe(100) 2×2 示例',()=>{
    forms.slab.value=meta.example_surface;
    forms.slab.dispatchEvent(new Event('change',{bubbles:true}));
  });
  field(g,'model','可信模型 · .pth / .tmace（后者默认关闭 D3）','file');
  forms.model.addEventListener('input',()=>{
    forms['calculator.d3_backend'].value='auto';
    if(value('model').toLowerCase().endsWith('.tmace')){
      forms['calculator.backend'].value='auto';
      forms['calculator.dispersion'].value='none';
      message('TurboMACE 默认关闭 D3，可在计算设备中开启。CUDA 设备可直接运行 TS 搜索。');
    }
  });
  $('backEditor').onclick=()=>showPage('project');
  for(const [section,label] of Object.entries({surface:'表面',calculator:'计算设备',optimization:'结构优化',performance:'HPNN2 与 TurboMACE 分阶段批大小',search:'TS 配对与停止条件',verification:'频率与验证',sampling:'构型采样',fs_options:'末态去重',ts_options:'NEB 与 Dimer',output:'输出控制'})) {
    g=group('project',label,section==='search'?'仅填写一种目标。单反应覆盖值可在预览中核对。':'留空沿用 JSON 或程序默认设置。');
    for(const [fieldName,rule] of Object.entries(meta.fields)) {
      const [s,key]=fieldName.split('.');
      if(s!==section) continue;
      const type=key==='dispersion'?['',['d3','开启 DFT-D3'],['none','关闭 DFT-D3']]:Array.isArray(rule)?['',...rule]:rule==='bool'?['',['true','开启'],['false','关闭']]:'text';
      const el=field(g,fieldName,titles[key]||meta.labels[key],type,'',key);
      el.title=meta.topics.find(t=>t[1].split(' ').includes(key))?.[2]||key;
      if(['fixed_indices','fix_bottom_fraction'].includes(key)) el.oninput=()=>{
        if(el.value) forms['surface.'+(key==='fixed_indices'?'fix_bottom_fraction':'fixed_indices')].value='';
      };
      if(key.endsWith('_target')) el.oninput=()=>{
        if(el.value) forms['search.'+(key==='good_target'?'verified':'good')+'_target'].value='';
      };
      if(key==='downhill') el.onchange=()=>{
        if(el.value==='false') forms['verification.mass_weighted_screen'].value='false';
      };
    }
    if(section==='surface') button(actions(g),'预览表面与固定层',()=>publish('slab'));
  }
  catalogEditor();
  g=group('project','增补反应与保存','每行一条，自动去重。保存到新目录，不覆盖原项目。');
  field(g,'lines','增补反应','lines','','CO = C + O\nCO + CO = CO2 + C\ndiff CO\nads H');
  field(g,'extra','批量增补 JSON','file');
  field(g,'out','新项目目录','text','','例如 projects/co-study');
  row=actions(g);
  button(row,'预览全部',()=>publish('preview'));
  button(row,'预览增补',()=>publish('preview',true));
  button(row,'另存完整项目',()=>publish('save'),true);
  button(row,'仅保存新增',()=>publish('save',true));
  add(g.parentNode,'pre','').id='preview';
  const jump=add(pages.project,'div','');
  jump.className='jumps';
  pages.project.prepend(jump);
  for(const item of pages.project.querySelectorAll('h3')) {
    button(jump,item.textContent,()=>item.scrollIntoView({block:'start'}));
  }
  pages.project.oninput=e=>{
    if(e.target.id.startsWith('f-catalog')) return;
    if(['template','preset','json','config'].includes(e.target.id.slice(2)) && source) {
      source.pending=true;
      $('message').textContent='选择已改变，请点击「载入模板」或「打开 TOML」后继续。';
    }
    if(!['template','preset','json','config','out'].includes(e.target.id.slice(2))) dirty=true;
  };
}
async function poll() {
  clearTimeout(monitor);
  const r=await api('poll');
  if(!r.pid) return;
  $('job').textContent=r.action+'  ·  PID '+r.pid+'  ·  '+(r.code===null?'运行中':'退出码 '+r.code)+'  ·  '+r.log;
  $('console').textContent=r.text;
  const next=$('follow');
  next.replaceChildren();
  if(r.code===null && ['run','stage','resume','surface-run'].includes(r.action)) {
    button(next,'中断当前网络计算',async()=>{
      if(!confirm('中断本工作台的 PID '+r.pid+'？已完成的检查点保留，当前反应续算时将重做。')) return;
      await api('interrupt',{confirm:true,pid:r.pid});
      message('已发送中断请求，请等待进程退出。');
    });
  }
  if(r.code===0 && ['list','query'].includes(r.action)) {
    let rows;
    try {rows=JSON.parse(r.text);} catch {rows=null;}
    if(rows) {
      if(!rows.length) add(next,'p','没有符合条件的记录。');
      else {
        const table=add(next,'table','');
        const h=add(table,'tr','');
        const fields=r.action==='query'?
          {run:'任务',reaction:'反应',quality:'等级',ts_eV:'TS 总能 eV',imaginary_cm1:'虚频 cm⁻¹',key:'构型'}:
          {id:'任务',verified:'Verified',reactions:'反应数',source:'来源'};
        for(const title of Object.values(fields)) add(h,'th',title);
        for(const item of rows) {
          const row=add(table,'tr','');
          for(const key of Object.keys(fields)) {
            const v=item[key];
            add(row,'td',key==='ts_eV'?fixed(v,5):key==='imaginary_cm1'?fixed(v,1):v??'—');
          }
        }
      }
    }
  }
  if(r.code===0 && r.destination) {
    if(r.action==='export') button(next,'查看导出结构',()=>attach(r.destination));
    if(r.action==='retry' && r.text.includes('Prepared ')) button(next,'打开补算项目',async()=>{
      await openDraft({config:r.destination+'/catpipe.toml'});showPage('project');
    });
    if(r.action==='import') button(next,'使用新数据库',()=>{forms.db.value=r.destination;showPage('archive');});
    if(['oneclick','pes','reuse'].includes(r.action)) button(next,'查看分析与路径',async()=>{
      forms.analysis.value=r.destination;showPage('tools');await report();
    });
  }
  if(r.code===null) monitor=setTimeout(()=>poll().catch(e=>message(e.message,true)),1500);
}
async function run(action,params={},warning='') {
  if(warning && !confirm(warning)) return;
  const r=await api(action,{...params,revision:params.config?source.snapshot.revision:null,confirm:!!warning});
  message('已提交本地操作，进程 '+r.pid+'。输出显示在页尾。');
  await poll();
  if(['run','stage','resume'].includes(action)) {
    forms.root.value=source.snapshot.output;
    clearInterval(watch);clearStatus();
    watch=setInterval(()=>status().catch(e=>{$('status').textContent=e.message;}),5000);
  }
  $('job').scrollIntoView({block:'nearest'});
}
function clearStatus() {
  ++statusTicket;
  $('status').textContent=$('latest').textContent='';
  $('readings').replaceChildren();
}
async function status() {
  const ticket=++statusTicket;
  const root=value('root');
  const {info:r,text}=await api('status',{root});
  if(ticket!==statusTicket || value('root')!==root) return;
  const stats=[['已完成',r.completed+' / '+r.reactions],['Verified',r.states.verified||0],
    ['物种',r.species+' / '+r.species_total],['预计剩余',r.eta_s==null?'—':Math.ceil(r.eta_s/60)+' 分钟']];
  for(const d of r.host_gpu.devices||[]) stats.push(['GPU '+d.index+' · '+(d.utilization_pct??'—')+'%',
    (d.used_MiB??'—')+' / '+(d.total_MiB??'—')+' MiB']);
  cards('readings',stats);
  const c=r.current;
  $('latest').textContent=[r.ended?'本阶段已结束':'最近事件 '+(r.last_time||'—'),
    c?label(c.name)+' · '+c.phase+' · 配对 '+c.pairs+'/'+c.limit+' · '+c.target_kind+' '+c[c.target_kind+'_groups']+'/'+c.target:'',
    ...r.alerts].filter(Boolean).join('\n');
  $('latest').className=r.alerts.length?'alert':'';
  $('status').textContent=text;
  if(r.ended) clearInterval(watch);
  return r.ended;
}
function standalone() {
  const g=group('standalone','独立计算工具箱','直接调用 CatPipe 单项命令。模型、设备和 D3 从载入的项目初始化，可单独修改。固定层、收敛设置等其余参数使用单项命令默认值。');
  const select=field(g,'jobTool','计算类型',Object.entries(meta.toolbox).map(([key,t])=>[key,t.title+' · '+key]));
  field(g,'jobDevice','设备','text','cuda:0');
  field(g,'jobD3','启用 DFT-D3','check',true);
  field(g,'jobBackend','计算后端',['auto','hpnn','hpnn2','turbomace','eqv2'],'auto');
  field(g,'jobD3Backend','D3 实现',['auto','fast','reference'],'auto');
  field(g,'jobDamping','D3 阻尼',['zero','bj'],'zero');
  field(g,'jobModel','可信模型 · .pth / .tmace','file');
  const specific=add(g,'div','');
  specific.className='grid wide';
  const output=field(g,'jobOut','新输出路径');
  const opts=field(g,'jobOptions','附加 CLI 参数（可选）','lines');
  function render() {
    specific.replaceChildren();
    const tool=value('jobTool'), spec=meta.toolbox[tool];
    field(specific,'jobInput',spec.input,tool==='replay'?'dir':'file');
    for(const [key,label,type] of spec.extra) field(specific,'job-'+key,label,type);
    output.previousElementSibling.textContent='输出 · '+spec.output;
    output.value=opts.value='';
    opts.placeholder=spec.hint;
  }
  select.onchange=render;
  render();
  const row=actions(g);
  button(row,'查看命令帮助',()=>run('tool-help',{tool:value('jobTool')}));
  button(row,'使用项目当前设置',()=>{
    forms.jobModel.value=value('model');
    forms.jobDevice.value=value('calculator.device')||'cuda:0';
    forms.jobBackend.value=value('calculator.backend')||'auto';
    forms.jobD3Backend.value=value('calculator.d3_backend')||'auto';
    forms.jobDamping.value=value('calculator.d3_damping')||'zero';
    forms.jobD3.checked=value('calculator.dispersion')?value('calculator.dispersion')==='d3':source.snapshot.inherited_d3;
  });
  button(row,'运行独立计算',()=>{
    const tool=value('jobTool'), spec=meta.toolbox[tool];
    const r={tool,backend:value('jobBackend'),input:value('jobInput'),model:value('jobModel'),device:value('jobDevice'),
      out:value('jobOut'),options:value('jobOptions'),d3:value('jobD3'),d3_backend:value('jobD3Backend'),d3_damping:value('jobDamping')};
    for(const [key] of spec.extra) r[key]=value('job-'+key);
    return run('tool-run',r,['请确认模型可信并启动 '+spec.title,r.model,r.input,'输出 '+r.out,
      r.device+' · D3 '+(r.d3?r.d3_backend+' '+r.d3_damping:'关闭'),r.options].join('\n'));
  },true);
}
function compute() {
  let g=group('compute','运行已保存项目','仅对上方显示的已保存项目执行。分阶段运行会根据检查点选择启动或续算。');
  field(g,'stage','执行至',[['prepare','表面与物种'],['filter','反应能筛选'],['search','TS 搜索']]);
  let row=actions(g);
  for(const [key,name] of Object.entries({check:'检查输入',single:'GPU 单点',tune:'GPU 预计算',run:'启动计算',resume:'断点续算',stage:'分阶段运行'})) {
    button(row,name,()=>run(key,{config:saved(),stage:value('stage')},
      key==='check'?'':key==='tune'?'请确认使用可信的 HPNN2 或 TurboMACE 模型预计算，生成新的推荐 TOML 和报告。':'请确认模型可信且设备空闲。执行'+name+'？\n'+saved()+'\n'+value('model')+'\n输出 '+source.snapshot.output+'\n设备 '+(source.snapshot.data.calculator?.device||'cuda:0')+' · DFT-D3 '+(source.snapshot.d3?'开启':'关闭')),key==='run');
  }
  g=group('compute','环境诊断');
  field(g,'mode','范围',[['cpu','跳过 GPU 探测'],['gpu','完整 GPU 环境'],['tools','仅离线工具']]);
  button(actions(g),'诊断',()=>run('doctor',collect(['mode'])));
  g=group('compute','进度与显卡');
  field(g,'root','任务输出目录','dir').oninput=()=>{clearInterval(watch);clearStatus();};
  row=actions(g);
  button(row,'查看详细进度',status);
  button(row,'每 5 秒刷新',async()=>{
    clearInterval(watch);if(await status()) return;
    watch=setInterval(()=>status().catch(e=>message(e.message,true)),5000);
    message('正在监控，停止刷新不会中断计算。');
  });
  button(row,'停止刷新',()=>{clearInterval(watch);message('已停止刷新');});
  button(row,'打开结构',()=>attach(value('root')));
  add(g.parentNode,'div','').id='readings';
  add(g.parentNode,'p','').id='latest';
  add(g.parentNode,'pre','').id='status';
}
async function attach(path) {
  const r=await api('attach',{path});
  forms.profileRoot.value=r.profileRoot||'';clearProfiles();
  showPage('viewer');await refresh(r.index);
}
function archive() {
  let g=group('archive','打开结构与归档');
  field(g,'attach','结果目录或 Verified ZIP','file');
  const pick=actions(g);
  button(pick,'选择目录',()=>browse(forms.attach,'dir'));
  button(pick,'打开结构',()=>attach(value('attach')),true);
  g=group('archive','SQLite 结果管理','合并、重建前请确认源任务已停止写入。');
  field(g,'db','数据库文件','file');
  field(g,'level','TS 等级',quality);
  field(g,'reaction','反应名 · 留空全部');
  field(g,'run','任务编号 · 留空汇总');
  field(g,'roots','合并来源 · 每行一个 run 或分片目录','lines');
  field(g,'destination','新数据库路径或导出目录');
  const row=actions(g);
  for(const [key,name] of Object.entries({list:'任务覆盖',query:'最低能 TS',export:'导出结构',import:'合并至新库'})) {
    button(row,name,()=>run(key,{...collect(['db','roots','run','reaction']),out:value('destination'),quality:value('level')}));
  }
  button(row,'重建当前项目结果',()=>run('analyze',{config:saved()},'确认计算已停止，更新结果表和数据库？\n'+saved()));
  g=group('archive','未验证反应补算','生成独立补算项目。可在项目页打开补算 TOML，再选择断点续算。');
  field(g,'retryRoot','源 run 目录','dir');
  field(g,'retryModel','可信 PTH · 可选','file');
  field(g,'retryDb','累计数据库 · 排除已验证反应（可选）','file');
  field(g,'retryName','反应名 · 空格分隔');
  field(g,'retryState','任务状态 · 空格分隔');
  field(g,'retryReason','停止原因 stop_reason');
  field(g,'max-pairs','配对上限');
  field(g,'verified-target','Verified 目标');
  field(g,'full','全活动原子复核','check');
  field(g,'retryOut','新补算目录');
  const retry=actions(g);
  for(const key of ['candidates','retry']) button(retry,key==='retry'?'生成补算项目':'预览候选',()=>run(key,{
    ...collect(['max-pairs','verified-target','full']),root:value('retryRoot'),reaction:value('retryName'),
    db:value('retryDb'),state:value('retryState'),reason:value('retryReason'),
    model:value('retryModel'),out:value('retryOut')}));
}
async function report() {
  const {paths,summary}=await api('report',{folder:value('analysis')});
  const box=$('routes');
  box.replaceChildren();
  add(box,'h3',summary.quality+' · 有 TS 的反应 '+summary.selected_ts+' / '+summary.tasks);
  add(box,'small','能量相对于进料。网络分析与单个 TS 的双下坡端点可能采用不同参考态。');
  for(const q of paths) {
    add(box,'h4',q.feed.join(' + ')+' → '+q.products.join(' + '));
    if(q.truncated) add(box,'p','已达到状态上限，搜索结果不完整');
    if(!q.paths.length) add(box,'p','无路径 · '+(q.reason||'检查搜索范围和物种覆盖'));
    for(const [i,route] of q.paths.entries()) {
      const d=add(box,'details','');
      add(d,'summary','路径 '+(i+1)+' · 相对进料最高点 '+fixed(route.peak_eV,3)+' eV · '+route.final.join(' + '));
      energyProfile(d,route,`pes-${paths.indexOf(q)+1}-${i+1}`,summary.quality);
      const table=add(d,'table','');
      const head=add(table,'tr','');
      for(const title of ['反应步骤','起点 eV','TS eV','终点 eV','步能垒 eV']) add(head,'th',title);
      for(const step of route.steps) {
        const row=add(table,'tr','');
        add(row,'td',step.initial.join(' + ')+' → '+step.final.join(' + '));
        for(const k of ['start_eV','ts_eV','end_eV','barrier_eV']) add(row,'td',fixed(step[k],3));
      }
    }
  }
  box.scrollIntoView({block:'nearest'});
}
function tools() {
  let g=group('tools','多卡准备','拆分清单或生成独立项目与 run_all.sh。不会自动启动计算。');
  field(g,'plan','反应计划 JSON','file');
  field(g,'parts','最少分片数','text','4');
  field(g,'devices','GPU 序号','text','0,1');
  field(g,'shards','新分片目录');
  const row=actions(g);
  button(row,'拆分 JSON',()=>run('split',{...collect(['parts','plan']),out:value('shards')}));
  button(row,'拆分已保存项目',()=>run('parallel',{config:saved(),devices:value('devices'),out:value('shards')}));
  g=group('tools','OneClick 分析与指定产物 PES','可直接分析 run 或分片目录。复用已有分析时沿用原 TS 等级。');
  field(g,'inputs','输入目录 · 每行一个','lines');
  field(g,'quality','等级',quality);
  field(g,'ase','生成 ASE 数据库','check',true);
  field(g,'feed','进料','text','CO+4H');
  field(g,'products','目标产物','text','CH4');
  field(g,'depth','最大步数','text','8');
  field(g,'limit','状态上限','text','5000');
  field(g,'analysis','已有分析目录 · 复用时填写','dir');
  field(g,'report','新输出目录');
  const buttons=actions(g);
  button(buttons,'读取已有报告',report);
  add(g.parentNode,'div','').id='routes';
  for(const [key,name] of Object.entries({oneclick:'OneClick 分析',pes:'搜索 PES',reuse:'复用分析搜索 PES'}))
    button(buttons,name,()=>run(key,{...collect(['analysis','quality','ase','feed','products','depth','limit']),
      roots:value('inputs'),out:value('report')}),key==='oneclick');
}
function adsLibrary() {
  sketchEditor();
  const audit=group('ads','吸附物库核查','按元素和键连接核对同一物种的不同命名。');
  const findings=add(audit.parentNode,'pre','');
  button(actions(audit),'核查重复物种',async()=>{
    const r=await api('ads-audit');
    findings.textContent=r.directory+'\n'+r.total+' 个物种 · '+(r.duplicates.length?
      '重复键图\n'+r.duplicates.map(g=>g.join(' / ')).join('\n'):'无重复键图');
  });
  const g=group('ads','从结构导入吸附物','支持 VASP、ARC、extxyz。按 C、H、O、N 键图寻找完整连通片段，最低 z 原子作为坐标原点。');
  field(g,'adsFile','分子或带表面的结构','file');
  field(g,'adsFrame','帧号（从 1 开始）','text','1');
  field(g,'adsName','物种名称','text','','例如 CHO');
  field(g,'adsCounts','化学组成','text','','C 1 O 1 H 1');
  const pick=group('ads','核对片段与键图','编号对应输入结构。多组匹配按锚点高度从高到低列出，请确认选中的片段。');
  const select=field(pick,'adsCandidate','候选片段',[]);
  const mode=field(pick,'adsMode','写入方式',[]);
  const preview=add(pick.parentNode,'pre','');
  const log=add(pick.parentNode,'pre','');
  let result,request;
  const hide=()=>{pick.parentNode.hidden=true;result=null;};
  hide();
  g.oninput=hide;
  function render() {
    const hit=result.hits[select.selectedIndex];
    const other=hit.matches.filter(n=>n!==result.name);
    const target=other.length===1 && !result.exists?other[0]:null;
    mode.replaceChildren(...(target?[new Option('改为追加到 '+target,'alias')]:
      other.length?[new Option('命名冲突，请先核查','conflict')]:
      result.exists?[new Option('追加同物种构型','append'),new Option('替换主构型','replace')]:[new Option('添加新物种','new')]));
    const labels=hit.coords.map((a,i)=>a[3]+hit.indices[i]);
    const bonds=hit.bonds.map(([i,j])=>labels[i]+'–'+labels[j]);
    preview.textContent=[
      result.name+'  ·  '+(result.exists?'已存在':'新物种')+'  ·  选中 '+hit.coords.length+' / '+result.total+' 个原子',
      '同键图  '+(hit.matches.join(' / ')||'无')+(other.length?'    不可重复命名':''),
      '锚点 '+labels[0]+'    原始 z = '+fixed(hit.z,5)+' Å',
      '键  '+(bonds.join('   ')||'无'),'','原子                 x / Å       y / Å       z / Å',
      ...hit.coords.map((a,i)=>labels[i].padEnd(11)+a.slice(0,3).map(v=>fixed(v,6).padStart(13)).join('')),
      '','当前库 '+result.revision
    ].join('\n');
  }
  select.onchange=render;
  button(actions(g),'识别并预览',async()=>{
    hide();log.textContent='';
    request={file:value('adsFile'),frame:value('adsFrame'),name:value('adsName'),composition:value('adsCounts')};
    const data=await api('ads-preview',request);
    if(request.file!==value('adsFile')||request.frame!==value('adsFrame')||
       request.name!==value('adsName')||request.composition!==value('adsCounts')) return;
    result=data;
    select.replaceChildren(...data.hits.map((h,i)=>new Option((i+1)+' · '+h.indices.join(', ')+' · z '+fixed(h.z,3),i+1)));

    pick.parentNode.hidden=false;
    render();
  },true);
  button(actions(pick),'确认写入吸附物库',async()=>{
    if(!result) throw Error('请先重新预览。');
    if(mode.value==='conflict') throw Error('已有同键图物种，请核查库。');
    if(!confirm(mode.selectedOptions[0].text+' · '+result.name+' · 候选 '+select.value+
      '\n将同时更新用户库的 ads.json 和 ads_graph.json。已保留原库，旧任务续算需要原库版本。')) return;
    let op=mode.value, data=result, req=request;
    if(op==='alias') {
      req={...request,name:result.hits[select.selectedIndex].matches[0]};
      data=await api('ads-preview',req);
      if(JSON.stringify(data.hits)!==JSON.stringify(result.hits)||data.revision!==result.revision)
        throw Error('输入已变化，请重新预览');
      op='append';
    }
    const saved=await api('ads-save',{...req,mode:op,candidate:select.value,confirm:true,token:data.token});
    log.textContent='已保存 '+saved.key+'，反应清单请使用 '+saved.name+'。\n新版本 '+saved.directory+'\n原版本 '+saved.previous;
    result=null;
    log.scrollIntoView({block:'nearest'});
  },true);
}
function help() {
  const g=group('help','操作指南与参数说明','标题中的步骤对应工作台各页面。正文保留终端菜单编号以便对照。');
  const search=field(g,'keyword','查找参数或关键词','text','','例如 fixbelow');
  for(const [title,...rest] of [...meta.lessons,...meta.topics]) {
    const d=add(g.parentNode,'details','');
    add(d,'summary',title);
    add(d,'pre',rest.at(-1));
  }
  search.oninput=()=>{
    for(const d of g.parentNode.querySelectorAll('details')) {
      d.hidden=!d.textContent.toLowerCase().includes(search.value.toLowerCase());
      d.open=!!search.value && !d.hidden;
    }
  };
}
async function init() {
  pages.viewer=$('viewer');
  if(!session) {
    await refresh();
    add($('tabs'),'small','只读 · 用终端完整地址进入工作台');
    return;
  }
  add($('desk'),'p','').id='current';
  add($('desk'),'p','').id='message';
  try {meta=await api('meta');}
  catch(err) {
    sessionStorage.removeItem('cc-session');
    await refresh();
    add($('tabs'),'small',err.message);
    $('desk').hidden=true;
    return;
  }
  for(const [key,name] of Object.entries(names)) {
    if(key!=='viewer') pages[key]=add($('desk'),'div','');
    tabs[key]=button($('tabs'),name,()=>{showPage(key);if(key==='viewer') refresh();});
  }
  editor(); adsLibrary(); surfaceTab(); compute(); standalone(); archive(); tools(); profileTab(); help();
  const logs=add($('desk'),'div','');
  logs.className='box';
  add(logs,'h3','操作日志').id='job';
  add(logs,'div','').id='follow';
  add(logs,'pre','').id='console';
  await refresh();
  showPage(projects?.length?'viewer':'project');
  const config=sessionStorage.getItem('cc-config')||meta.config;
  try {await openDraft(config?{config}:{template:meta.default_template,preset:'standard'},true);}
  catch(err) {
    await openDraft({template:meta.default_template,preset:'standard'},true);
    showPage('project');message('无法恢复项目，请重新打开。'+err.message,true);
  }
  if(!source.config && meta.first && !projects[0]?.archive) {
    forms.profileRoot.value=forms.root.value=forms.retryRoot.value=forms.roots.value=forms.inputs.value=meta.first;
    forms.db.value=meta.first+'/catpipe.db';
  }
  await poll();
}
window.addEventListener('beforeunload',e=>{if(dirty){e.preventDefault();e.returnValue='';}});
init().catch(err=>{$('desk').hidden=false;message(err.message,true);});
