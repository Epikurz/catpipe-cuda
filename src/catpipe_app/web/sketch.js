'use strict';
// Structure coordinates stay in the source frame. Only the camera is rotated.
function sketchEditor() {
  const inputs=group('ads','表面绘制与 HPNN 弛豫','载入表面或已有吸附结构。留空时使用项目表面，也可自行指定文件。');
  field(inputs,'drawFile','表面或吸附结构','file');
  field(inputs,'drawFrame','帧号','text','1');
  const start=actions(inputs);
  const editor=add(inputs.parentNode,'div','');
  editor.hidden=true;
  const bar=add(editor,'div','');bar.className='actions';
  const workspace=add(editor,'div','');workspace.id='drawSpace';
  const canvas=add(workspace,'canvas','');
  canvas.id='drawCanvas';canvas.setAttribute('aria-label','原子编辑画布');
  const controls=add(workspace,'div','');controls.className='drawControls';
  field(controls,'drawMode','鼠标操作',[['select','选择 / 移动'],['add','点击放置'],['turn','旋转视角']]);
  field(controls,'drawElement','添加元素',['C','H','O','N']);
  for(const axis of 'xyz') field(controls,'draw'+axis,axis+' / Å');
  const tools=add(controls,'div','');tools.className='actions';
  add(editor,'small','点击原子选中，拖动在固定 z 平面移动。滚轮缩放，Shift 拖动平移。蓝圈标记目标分子，虚线表示基底接触。');
  const info=add(editor,'pre','');
  const opts=add(editor,'div','');opts.className='grid';
  field(opts,'drawModel','可信 HPNN 模型 · 留空沿用项目','file');
  field(opts,'drawDevice','设备','text','cuda:0');
  field(opts,'drawD3','添加 DFT-D3 色散修正','check',true);
  field(opts,'drawFix','底层固定比例','text','0.30');
  field(opts,'drawFmax','最大力 eV/Å','text','0.05');
  field(opts,'drawSteps','最大步数','text','300');
  const buttons=add(editor,'div','');buttons.className='actions';
  const result=add(editor,'pre','');result.id='drawResult';
  const saveArea=add(editor,'div','');saveArea.hidden=true;
  field(saveArea,'drawName','保存物种名称','text','','例如 CHO');
  const saveRow=add(saveArea,'div','');saveRow.className='actions';
  const outcome=add(saveArea,'pre','');
  let data,edges=[],seeds=[],groupIds=[],history=[],active=-1,projection=[],center,span;
  let yaw=0,pitch=0,zoom=1,dx=0,dy=0,scale,drag,serial=0,verified=null,busy=false;
  const ctx=canvas.getContext('2d');
  const coords=()=>[...'xyz'].map(axis=>{
    const v=value('draw'+axis);
    if(!v||!Number.isFinite(+v)) throw Error('请输入有效 x、y、z 坐标');
    return +v;
  });
  function setCoords(xyz) {
    [...'xyz'].forEach((axis,i)=>forms['draw'+axis].value=fixed(xyz[i],6));
  }
  function name(i){return data.atoms[i][0]+(i+1);}
  function remember(){
    history.push(structuredClone({data,seeds,active}));
    if(history.length>40) history.shift();
  }
  function invalidate() {
    verified=null;saveArea.hidden=true;result.textContent=outcome.textContent='';
  }
  function fit() {
    const axes=[1,2,3].map(i=>data.atoms.map(a=>a[i]));
    center=axes.map(a=>(Math.min(...a)+Math.max(...a))/2);
    span=2*Math.max(...data.atoms.map(([s,...p])=>Math.hypot(...p.map((v,i)=>v-center[i]))+radius(s)));
    yaw=pitch=dx=dy=0;zoom=1;
  }
  function screen(pos) {
    const [a,b,c]=pos.map((v,i)=>v-center[i]);
    const y=Math.sin(yaw)*a+Math.cos(yaw)*b;
    return {x:canvas.clientWidth/2+dx+scale*(Math.cos(yaw)*a-Math.sin(yaw)*b),
      y:canvas.clientHeight/2+dy-scale*(Math.cos(pitch)*y+Math.sin(pitch)*c),
      depth:Math.cos(pitch)*c-Math.sin(pitch)*y};
  }
  function plane(e,z) {
    if(Math.abs(Math.cos(pitch))<.1) throw Error('请切换至俯视后放置或拖动原子');
    const u=(e.offsetX-canvas.clientWidth/2-dx)/scale;
    const v=((canvas.clientHeight/2+dy-e.offsetY)/scale-Math.sin(pitch)*(z-center[2]))/Math.cos(pitch);
    return [center[0]+u*Math.cos(yaw)+v*Math.sin(yaw),center[1]-u*Math.sin(yaw)+v*Math.cos(yaw),z];
  }
  function paint(){
    const w=canvas.clientWidth,h=canvas.clientHeight;
    if(!data||!w||!h) return;
    const dpr=window.devicePixelRatio||1;
    canvas.width=w*dpr;canvas.height=h*dpr;ctx.scale(dpr,dpr);
    scale=Math.min(w,h)*zoom/span;
    projection=data.atoms.map(([s,...xyz],i)=>({i,s,...screen(xyz),r:radius(s)*scale})).sort((a,b)=>a.depth-b.depth);
    function line(start,end,dash,stroke,width){
      const a=screen(start),b=screen(end);
      ctx.setLineDash(dash);ctx.strokeStyle=stroke;ctx.lineWidth=width;
      ctx.beginPath();ctx.moveTo(a.x,a.y);ctx.lineTo(b.x,b.y);ctx.stroke();
    }
    const [a,b]=data.cell, ab=a.map((v,k)=>v+b[k]);
    for(const [p,q] of [[[0,0,0],a],[a,ab],[ab,b],[b,[0,0,0]]]) line(p,q,[4,3],'#647a90',1);
    for(const atom of projection) {
      const {x,y,r,i,s}=atom;
      ctx.setLineDash([]);ctx.fillStyle=color(s);ctx.strokeStyle='#27343e';ctx.lineWidth=1;
      ctx.beginPath();ctx.arc(x,y,r,0,2*Math.PI);ctx.fill();ctx.stroke();
      if(groupIds.includes(i)||active===i) {
        ctx.strokeStyle=active===i?'#9a21c8':'#0979d5';ctx.lineWidth=3;
        ctx.beginPath();ctx.arc(x,y,r+2,0,2*Math.PI);ctx.stroke();
      }
    }
    for(const edge of edges) {
      if(!edge.ads&&!groupIds.includes(edge.i)&&!groupIds.includes(edge.j)) continue;
      const p=data.atoms[edge.i].slice(1),q=data.atoms[edge.j].slice(1);
      const to=p.map((v,k)=>v+edge.vector[k]);
      const style=edge.ads?[[],'#13333e',3]:[[4,4],'#42637d',1.5];
      line(p,to,...style);
      if(Math.hypot(...to.map((v,k)=>v-q[k]))>.001)
        line(q,q.map((v,k)=>v-edge.vector[k]),...style);
    }
    ctx.setLineDash([]);ctx.font='bold 13px system-ui';ctx.textAlign='center';
    for(const {x,y,i} of projection) if(active===i||groupIds.includes(i)) {
      ctx.strokeStyle='white';ctx.lineWidth=3;ctx.strokeText(name(i),x,y+4);
      ctx.fillStyle='#142538';ctx.fillText(name(i),x,y+4);
    }
  }
  async function update(){
    invalidate();
    const id=++serial;
    edges=[];groupIds=seeds.slice();
    paint();
    info.textContent='正在计算周期近邻…';
    const report=await api('sketch-graph',{frame:data,selected:seeds});
    if(id!==serial) return;
    edges=report.edges;groupIds=report.group;
    const links=edges.filter(e=>e.ads&&groupIds.includes(e.i)).map(e=>name(e.i)+'–'+name(e.j)+' '+fixed(e.distance,3)+' Å');
    info.textContent='选中 '+(active>=0?name(active):'无')+'    目标 '+(groupIds.map(name).join(' ')||'请点击吸附物原子')+
      '\n分子内键  '+(links.join('    ')||'无')+'    ·    '+data.atoms.length+' 个原子';
    paint();
  }
  function insert(xyz){
    remember();
    active=data.atoms.push([value('drawElement'),...xyz])-1;
    seeds=[...groupIds,active];
    setCoords(xyz);
    return update();
  }
  function warning(e){result.textContent=e.message;}
  canvas.onpointerdown=e=>{
    if(busy) return;
    try {
      const mode=value('drawMode');
      if(!e.shiftKey&&mode==='add') {
        insert(plane(e,coords()[2])).catch(warning);return;
      }
      const hit=projection.findLast(p=>Math.hypot(p.x-e.offsetX,p.y-e.offsetY)<=p.r);
      const kind=e.shiftKey?'pan':mode==='turn'||!hit?'turn':'move';
      drag={x:e.offsetX,y:e.offsetY,dx,dy,pitch,yaw,kind,moved:false};
      canvas.setPointerCapture(e.pointerId);
      if(kind==='move') {
        active=hit.i;
        const xyz=data.atoms[active].slice(1);
        setCoords(xyz);
        drag.xyz=xyz;
        seeds=['C','H','O','N'].includes(hit.s)?[active]:[];
        update().catch(warning);
      }
    } catch(err){warning(err);}
  };
  canvas.onpointermove=e=>{
    if(!drag||busy) return;
    const x=e.offsetX-drag.x,y=e.offsetY-drag.y;
    if(!drag.moved&&Math.hypot(x,y)<4) return;
    if(drag.kind==='pan'){dx=drag.dx+x;dy=drag.dy+y;}
    if(drag.kind==='turn'){yaw=drag.yaw+x*.012;pitch=drag.pitch-y*.012;}
    if(drag.kind==='move'){
      try{
        const z=drag.xyz[2],p=plane(e,z),origin=plane({offsetX:drag.x,offsetY:drag.y},z);
        if(!drag.moved){remember();++serial;edges=[];}
        const xyz=drag.xyz.map((v,i)=>v+p[i]-origin[i]);
        data.atoms[active]=[data.atoms[active][0],...xyz];setCoords(xyz);
      }catch(err){warning(err);return;}
    }
    drag.moved=true;paint();
  };
  canvas.onpointerup=canvas.onpointercancel=()=>{
    if(drag?.kind==='move'&&drag.moved) update().catch(warning);
    drag=null;
  };
  canvas.onwheel=e=>{e.preventDefault();zoom=Math.min(8,Math.max(.3,zoom*Math.exp(-e.deltaY*.001)));paint();};
  new ResizeObserver(paint).observe(canvas);
  button(start,'载入编辑器',async()=>{
    const model=value('model'), file=value('drawFile')||value('slab');
    const f=await api('sketch-load',{file,frame:value('drawFrame')});
    data=f;active=-1;history=[];seeds=[];editor.hidden=false;
    forms.drawModel.value=model;
    forms.drawDevice.value=value('calculator.device')||'cuda:0';
    forms.drawFix.value=value('surface.fix_bottom_fraction')||'0.30';
    forms.drawD3.checked=value('calculator.dispersion')?value('calculator.dispersion')==='d3':(source?.snapshot.inherited_d3??true);
    forms.drawFmax.value=value('optimization.fmax')||'0.05';
    forms.drawSteps.value=value('optimization.max_steps')||'300';
    forms.drawMode.value='select';fit();
    setCoords([center[0],center[1],Math.max(...data.atoms.map(a=>a[3]))+1.6]);
    await update();editor.scrollIntoView({block:'start'});
  },true);
  button(bar,'俯视绘制',()=>{yaw=pitch=0;forms.drawMode.value='add';paint();});
  button(bar,'侧视检查',()=>{yaw=0;pitch=Math.PI/2;forms.drawMode.value='turn';paint();});
  button(bar,'适配画布',()=>{fit();paint();});
  button(bar,'撤销',async()=>{
    if(!history.length) return;
    ({data,active,seeds}=history.pop());if(active>=0)setCoords(data.atoms[active].slice(1));
    await update();
  });
  button(bar,'按编号选择',async()=>{
    const text=prompt('输入一个目标原子编号，自动选择连通片段。编号从 1 开始。');
    if(text===null) return;
    const i=Number(text)-1;
    if(!Number.isInteger(i)||!data.atoms[i]) throw Error('无效的原子编号');
    active=i;setCoords(data.atoms[i].slice(1));
    seeds=['C','H','O','N'].includes(data.atoms[i][0])?[i]:[];
    forms.drawMode.value='select';await update();
  });
  button(bar,'清除目标选择',async()=>{active=-1;seeds=[];await update();});
  button(tools,'按坐标添加',()=>insert(coords()));
  button(tools,'移动选中',async()=>{
    if(active<0) throw Error('请先选中原子');
    const xyz=coords();remember();data.atoms[active]=[data.atoms[active][0],...xyz];await update();
  });
  button(tools,'删除选中',async()=>{
    if(active<0||data.atoms.length===1) throw Error('请选中可删除的原子');
    remember();data.atoms.splice(active,1);
    data.fixed=data.fixed.filter(i=>i!==active).map(i=>i>active?i-1:i);
    seeds=groupIds.filter(i=>i!==active).map(i=>i>active?i-1:i);active=-1;await update();
  });
  button(buttons,'HPNN 优化并核对键图',async()=>{
    if(!groupIds.length) throw Error('请先选中目标吸附物');
    const model=value('drawModel')||value('model');
    if(!model) throw Error('请指定可信的 PTH 模型');
    if(!confirm('确认用可信模型弛豫当前结构？\n'+model+'\n'+value('drawDevice')+' · DFT-D3 '+(value('drawD3')?'开启':'关闭')+' · '+groupIds.map(name).join(' '))) return;
    const target=groupIds.slice();
    invalidate();busy=true;++serial;
    inputs.parentNode.inert=true;
    result.textContent='正在运行 HPNN 弛豫…';
    try {
      const res=await api('sketch-opt',{frame:data,selected:target,confirm:true,device:value('drawDevice'),
        model,backend:value('calculator.backend')==='hpnn2'?'hpnn2':'hpnn',d3:value('drawD3'),fraction:value('drawFix'),fmax:value('drawFmax'),steps:value('drawSteps')});
      remember();data=res.frame;seeds=target;
      if(active>=0)setCoords(data.atoms[active].slice(1));
      await update();
      const diff=links=>links.map(([a,b])=>name(a-1)+'–'+name(b-1)).join(' ')||'无';
      result.textContent='DFT-D3 '+(res.d3?'开启':'关闭')+' · '+(res.converged?'收敛':'未收敛')+' · '+res.steps+' 步 · '+fixed(res.energy,6)+' eV · Fmax '+fixed(res.fmax,5)+' eV/Å'+
        '\n断开 '+diff(res.lost)+'    新增 '+diff(res.gained)+'    '+(res.same?'目标键图一致':'目标片段或键图变化')+
        (res.accepted?'\n允许入库 · '+res.composition+' · 已有名称 '+(res.matches.join(' / ')||'无'):'\n不允许入库，可撤销后重新调整。');
      if(res.accepted) {
        verified=res;saveArea.hidden=false;
        forms.drawName.value=res.matches[0]||'';
        outcome.textContent=describeHit(res.hit);
      }
    } catch(e){warning(e);}
    finally{busy=false;inputs.parentNode.inert=false;}
  },true);
  function describeHit(hit){
    return hit.coords.map((a,i)=>name(hit.indices[i]-1)+'   '+a.slice(0,3).map(v=>fixed(v,5)).join('   ')).join('\n');
  }
  button(saveRow,'保存优化后的吸附物',async()=>{
    if(!verified) throw Error('请先完成优化');
    const ticket=verified.ticket;
    let key=value('drawName');
    if(!key) throw Error('请输入物种名');
    if(verified.matches.length>1) throw Error('库内有多个同键图名称，请先核查');
    if(verified.matches.length&&key!==verified.matches[0]) {
      if(!confirm('该键图已对应 '+verified.matches[0]+'，不能重复命名。改为追加到已有物种？')) return;
      key=verified.matches[0];
    }
    const req={name:key,ticket};
    const check=await api('ads-preview',req);
    const mode=check.exists?'append':'new';
    if(check.exists&&!check.hits[0].matches.includes(key)) throw Error('此名称已对应其他键图，请改名');
    if(verified?.ticket!==ticket||!confirm((check.exists?'追加构型至 ':'新增物种 ')+key+'？将更新用户库，旧任务续算需原版本。'))return;
    const saved=await api('ads-save',{...req,mode,confirm:true,candidate:1,token:check.token});
    verified=null;forms.drawName.value=key;outcome.textContent='已保存 '+saved.key+'\n'+saved.directory+'\n原库 '+saved.previous;
  },true);
}
