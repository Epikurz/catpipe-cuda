'use strict';
function surfaceTab() {
  const modes=[['percent','底部比例'],['relative','距底高度 Å'],['absolute','绝对 z Å'],['off','关闭自动固定']];
  const grid=group('surfaces','多表面任务','每个基底单独计算固定原子。清单替代项目的表面路径和固定规则，保留结构文件内的固定原子。');
  const cfg=field(grid,'scProject','公共项目 TOML','file');
  const folder=field(grid,'scFolder','批量导入目录','dir');
  const file=field(grid,'scFile','单个表面文件','file');
  const output=field(grid,'scOutput','分面结果目录','dir',meta.cwd+'/surface-runs');
  const only=field(grid,'scAds','仅吸附物种（留空使用项目反应表）','text','','CO H O');
  const mode=field(grid,'scMode','全局固定方式',modes,'percent');
  const amount=field(grid,'scValue','比例 0–1 或高度 Å','text','0.30');
  const row=actions(grid);
  const list=group('surfaces','固定原子预览','按 z 坐标从低到高计数。截断同层时可改用高度。勾选用于指定运行范围，清单保存全部行。');
  const scroll=add(list.parentNode,'div','');
  scroll.className='scScroll';
  const table=add(scroll,'table','');
  table.className='scTable';
  const summary=add(list.parentNode,'p','');
  const entries=[];
  let revision='', serial=0;
  const io=group('surfaces','清单与执行','修改后请另存新清单。续算可增补物种和反应，固定方式或输入变化时请使用新目录。');
  const manifest=field(io,'scManifest','清单 JSON','file',meta.cwd+'/surfaces.json');
  field(io,'scStage','运行阶段',[['prepare','表面与吸附'],['filter','反应筛选'],['search','完整计算'],['analyze','重新汇总']],'search');
  field(io,'scResume','续算或增补','check',false);
  const controls=actions(io);
  const results=add(io.parentNode,'div','');
  const invalidate=()=>{
    serial++;revision='';summary.textContent='请预览固定原子并保存清单。';
    results.replaceChildren();
    for(const e of entries) e.preview.replaceChildren();
  };
  grid.oninput=manifest.oninput=invalidate;
  mode.onchange=()=>{amount.disabled=mode.value==='off';};
  function clearRows(){
    entries.length=0;table.replaceChildren();
    const tr=add(table,'tr','');
    for(const h of ['运行','表面名称','固定方式','数值','固定 / 总数 · 可动','操作']) add(tr,'th',h);
  }
  clearRows();
  function insert(item){
    const tr=add(table,'tr','');
    const cell=()=>add(tr,'td','');
    const check=add(cell(),'input','');check.type='checkbox';check.checked=true;
    const name=add(cell(),'input','');name.title=item.file;
    name.value=item.name||item.file.split('/').pop().replace(/\.[^.]+$/,'');
    const rule=add(cell(),'select','');
    rule.add(new Option('跟随全局',''));
    for(const [k,label] of modes)rule.add(new Option(label,k));
    rule.value=item.fix_mode??(item.fixbelow!=null?mode.value:'');
    const num=add(cell(),'input','');num.value=item.fixbelow??'';
    num.className='scNum';
    const sync=()=>{num.disabled=!rule.value||rule.value==='off';};
    sync();
    rule.onchange=()=>{sync();if(!num.disabled&&!num.value) num.value=rule.value==='percent'?'0.30':'3';};
    const preview=cell();
    const e={file:item.file,check,name,rule,num,preview};
    entries.push(e);
    tr.oninput=ev=>{if(ev.target!==check)invalidate();};
    button(cell(),'移除',()=>{entries.splice(entries.indexOf(e),1);tr.remove();invalidate();});
  }
  function append(files){
    for(const f of files) if(f&&!entries.some(x=>x.file===f)) insert({file:f});
    invalidate();message('清单中共有 '+entries.length+' 个表面。');
  }
  button(row,'使用当前项目',()=>{cfg.value=saved();invalidate();});
  button(row,'扫描目录',async()=>append((await api('surface-scan',{folder:folder.value})).files));
  button(row,'添加单个表面',()=>append([file.value.trim()]));
  function data(){
    const rule=(m,v)=>{
      if(!m)return {};
      if(m==='off')return {fix_mode:m};
      if(!v.trim()||!Number.isFinite(Number(v)))throw Error('请填写固定比例或高度');
      return {fix_mode:m,fixbelow:Number(v)};
    };
    if(!cfg.value.trim()||!output.value.trim()||!entries.length)throw Error('请指定公共项目、结果目录和表面文件');
    const d={project:cfg.value.trim(),workpath:output.value.trim(),defaults:rule(mode.value,amount.value),
      surfaces:entries.map(e=>({file:e.file,name:e.name.value.trim(),...rule(e.rule.value,e.num.value)}))};
    if(only.value.trim())d.adsorption_only=only.value.trim().split(/[\s,，]+/).filter(Boolean);
    return d;
  }
  async function inspect(action){
    const open=action==='surface-open';
    const id=++serial;
    const answer=await api(action,{manifest:manifest.value,data:open?null:data()});
    if(id!==serial)return;
    const {data:d,report:r}=answer;
    if(open){
      clearRows();cfg.value=d.project;output.value=d.workpath;only.value=(d.adsorption_only||[]).join(' ');
      mode.value=d.defaults?.fix_mode||'percent';amount.value=d.defaults?.fixbelow??.30;mode.onchange();
      for(const item of d.surfaces)insert(item);
    }
    results.replaceChildren();
    manifest.value=answer.manifest;
    revision=action==='surface-preview' && revision!==r.revision ? '' : r.revision;
    for(const [i,item] of r.rows.entries()){
      const dest=entries[i].preview;dest.replaceChildren();
      const details=add(dest,'details','');
      const h=add(details,'summary',item.fixed+' / '+item.atoms+' ('+(item.fraction*100).toFixed(1)+'%) · '+item.active);
      if(item.split_layer){h.className='scWarning';h.textContent+=' · 截断同层';}
      add(details,'small',item.file+' · 自动选中 '+item.auto+' · 合并后编号 '+item.indices.join(', '));
    }
    summary.textContent=r.rows.length+' 个表面 · '+r.species.join(', ')+' · '+r.reactions+' 条反应 · '+r.device+
      ' · D3 '+(r.d3?'开':'关')+' · '+r.model;
    message(revision?'清单已就绪，可勾选表面执行。':'已预览，保存新清单后可执行。');
  }
  const pick=actions(list);
  button(pick,'全选',()=>entries.forEach(e=>e.check.checked=true));
  button(pick,'全不选',()=>entries.forEach(e=>e.check.checked=false));
  button(pick,'预览固定原子',()=>inspect('surface-preview'),true);
  button(controls,'打开清单',()=>inspect('surface-open'));
  button(controls,'保存新清单',()=>inspect('surface-save'));
  button(controls,'执行勾选表面',async()=>{
    if(!revision)throw Error('请先打开或保存清单。');
    const selected=entries.filter(e=>e.check.checked).map(e=>e.name.value);
    if(!selected.length)throw Error('请勾选表面。');
    if(!confirm('确认使用可信模型运行 '+selected.length+' 个表面？'))return;
    const r=await api('surface-run',{manifest:manifest.value,stage:value('scStage'),resume:value('scResume'),
      names:selected,revision,confirm:true});
    message('多表面任务已启动，进程 '+r.pid);await poll();
    $('job').scrollIntoView({block:'nearest'});
  },true);
  button(controls,'刷新分面状态',async()=>{
    const s=await api('surface-status',{manifest:manifest.value});
    results.replaceChildren();
    add(results,'p',s.output+' · adsorption.csv / reactions.csv');
    for(const [key,info] of Object.entries(s.states)){
      const line=add(results,'div','');line.className='actions';
      const labels={verified:'Verified',good:'Good',exhausted:'配对耗尽未命中',filtered:'已筛除',
        blocked:'受阻',failed:'失败',accepted:'待搜索'};
      const counts=Object.entries(info.states||{}).map(([k,n])=>(labels[k]||k)+' '+n);
      add(line,'span',[key,info.stage,info.state,...counts,info.error].filter(Boolean).join(' · '));
      const root=s.output+'/'+key;
      button(line,'进度',()=>{clearInterval(watch);forms.root.value=root;showPage('compute');return status();});
      if(['done','partial'].includes(info.state))button(line,'结构',()=>attach(root));
    }
  });
}
