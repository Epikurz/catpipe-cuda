'use strict';
let reactionSelection=null, resetCatalog, loadCatalog;
function catalogEditor() {
  const g=group('project','反应库','按当前吸附物键图生成候选。勾选结果随项目保存，取消勾选仅从草稿移除。下方手动增补另行合并。');
  field(g,'catalogIn','已有反应库 JSON','file');
  field(g,'catalogBoth','同时生成反向转移','check');
  field(g,'catalogOut','另存到新路径','text','','例如 projects/reaction-library.json');
  const row=actions(g);
  const panel=add(g.parentNode,'div','');
  const summary=add(panel,'p','');
  const types=add(panel,'div','');
  types.className='actions reaction-tabs';
  types.setAttribute('role','tablist');
  const filters=add(panel,'div','');
  filters.className='grid';
  const kind=field(filters,'catalogKind','转移元素',[['','全部转移'],['H','H 转移'],['O','O 转移']]);
  const focus=field(filters,'catalogFocus','涉及物种（精确匹配）','text','','CO CO2 表示同时涉及两者');
  const state=field(filters,'catalogState','选择状态',[['','全部状态'],['yes','已选'],['no','未选'],['extra','仅项目']]);
  const bar=add(panel,'div','');
  bar.className='actions';
  const count=add(panel,'p','');
  const list=add(panel,'div','');
  list.className='reaction-list';
  const nav=add(panel,'div','');
  nav.className='actions';
  const labels={dissociate:'解离',transfer:'转移',diffuse:'扩散'};
  let entries=[], plan, filtered=[], page=0, generation=0;
  const size=50;
  let active='dissociate';
  const typeButtons={};
  for(const [key,title] of Object.entries({dissociate:'解离 Dissociate',transfer:'转移 Transfer',diffuse:'扩散 Diffuse'})) {
    const tab=button(types,title,()=>{
      active=key;
      clearFilters();
    });
    tab.setAttribute('role','tab');
    tab.dataset.title=title;
    typeButtons[key]=tab;
  }
  function clearFilters() {
    kind.value=state.value=focus.value='';
    page=0;list.scrollTop=0;refreshList();
  }
  resetCatalog=()=>{
    generation++;
    reactionSelection=null;
    entries=[];plan=null;panel.hidden=true;
    list.replaceChildren();
  };
  resetCatalog();
  function selected() {
    const result={};
    for(const e of entries) if(e.selected) (result[e.kind]??=[]).push(e.row);
    return result;
  }
  function changed() {
    reactionSelection=selected();
    dirty=true;
    $('preview').textContent='';
    refreshList();
  }
  function refreshList() {
    const terms=focus.value.trim().split(/[\s,，]+/).filter(Boolean);
    kind.parentNode.hidden=active!=='transfer';
    for(const [key,tab] of Object.entries(typeButtons)) {
      const subset=entries.filter(e=>e.kind===key);
      tab.setAttribute('aria-selected',String(key===active));
      tab.textContent=tab.dataset.title+'  '+subset.filter(e=>e.selected).length+' / '+subset.length;
    }
    filtered=entries.filter(e=>e.kind===active&&(!kind.value||kind.value===e.row.X)
      &&terms.every(t=>e.species.includes(t))
      &&(!state.value||(state.value==='extra'?!e.member:e.selected===(state.value==='yes'))));
    const last=Math.max(0,Math.ceil(filtered.length/size)-1);
    page=Math.min(page,last);
    count.textContent='已选 '+entries.filter(e=>e.selected).length+' 条 · 筛选命中 '+filtered.length+' 条 · 第 '+(page+1)+' / '+(last+1)+' 页';
    prev.disabled=!page;next.disabled=page===last;
    list.replaceChildren();
    for(const e of filtered.slice(page*size,(page+1)*size)) {
      const label=add(list,'label','');
      const box=add(label,'input','');
      box.type='checkbox';box.checked=e.selected;
      box.onchange=()=>{e.selected=box.checked;changed();};
      add(label,'small',(e.row.X||'')+labels[e.kind]);
      add(label,'span',e.label+(e.member?'':' （仅项目）'));
    }
    if(!filtered.length) add(list,'p','没有匹配的反应，请调整筛选。');
  }
  for(const el of [kind,focus,state]) el.oninput=()=>{page=0;refreshList();};
  const prev=button(nav,'上一页',()=>{page--;refreshList();list.scrollTop=0;});
  const next=button(nav,'下一页',()=>{page++;refreshList();list.scrollTop=0;});
  function mark(items,checked) {
    if(items.length>100&&!confirm('将'+(checked?'选中':'移除')+items.length+' 条反应，继续？')) return;
    for(const e of items) e.selected=checked;
    changed();
  }
  button(bar,'全选筛选结果',()=>mark(filtered,true));
  button(bar,'移除筛选结果',()=>mark(filtered,false));
  button(bar,'清除筛选',clearFilters);
  button(nav,'全选三类',()=>mark(entries,true));
  button(nav,'清空三类',()=>mark(entries,false));
  const standard=button(nav,'恢复 131 勾选',()=>{
    if(!confirm('将三个选项卡的选择恢复为 131 模板，继续？')) return;
    for(const e of entries) e.selected=e.standard;
    clearFilters();changed();
  });
  async function load(file) {
    if(!source||source.pending) throw Error('请先载入模板或打开项目。');
    if(file&&!value('catalogIn')) throw Error('请选择已有的反应库 JSON。');
    const ticket=++generation;
    const selection=reactionSelection;
    const data=await api('catalog',{...source,selection,filename:file?value('catalogIn'):'',both:value('catalogBoth')});
    if(ticket!==generation||selection!==reactionSelection) return;
    entries=data.entries;plan=data.plan;
    entries.sort((a,b)=>Number(b.selected)-Number(a.selected));
    standard.disabled=entries.filter(e=>e.standard).length!==131;
    if(!entries.some(e=>e.kind===active)) active=entries[0].kind;
    kind.value=state.value=focus.value='';page=0;
    summary.textContent='库内 '+entries.filter(e=>e.member).length+' 条 · '+Object.entries(plan)
      .map(([k,rows])=>labels[k]+' '+rows.length).join(' · ')+(data.missing.length?'。未单独枚举的坐标条目 '+data.missing.join('、'):'');
    panel.hidden=false;
    refreshList();
  }
  async function save(output) {
    if(!value('catalogOut')) throw Error('请填写另存路径。');
    const r=await api('catalog-save',{...source,plan:output,destination:value('catalogOut')});
    message('已保存到 '+r.saved);
  }
  loadCatalog=load;
  button(row,'重新生成反应库',()=>load(false),true);
  button(row,'打开反应库',()=>load(true));
  button(nav,'保存整库',()=>save(plan));
  button(nav,'保存已选反应',()=>save(selected()));
}
