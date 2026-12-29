'use strict';

// Keep the browser, SVG file and raster export on the same energy scale.
function energyProfile(parent, route, filename, quality, range, title) {
  if (!route.steps.length) return;
  const formula = species => {
    const counts = new Map();
    for (const s of species) counts.set(s, (counts.get(s) || 0) + 1);
    return Array.from(counts, ([s,n]) => (n > 1 ? n : '') + s).join(' + ');
  };
  const first = route.steps[0];
  const points = [{label:formula(first.initial), energy:first.start_eV}];
  for (const [index,s] of route.steps.entries()) {
    if (![s.start_eV,s.ts_eV,s.end_eV,s.barrier_eV].every(Number.isFinite)) {
      add(parent,'p','能量不完整，无法绘制该路径。');
      return;
    }
    points.push({label:'TS '+(index+1), energy:s.ts_eV, barrier:s.barrier_eV},
                {label:formula(s.final), energy:s.end_eV});
  }
  const low = Math.min(0,...(range || []),...points.map(p=>p.energy));
  const high = Math.max(0,...(range || []),...points.map(p=>p.energy));
  const pitch = Math.max(110, ...points.map(p=>p.label.length*9+12));
  const width = Math.max(840, points.length*pitch+48), height = 444;
  const dx = (width-48)/points.length;
  const y = v => 298 - 198*(v-low)/Math.max(high-low,1e-6);
  const wrap = add(parent,'div','');
  wrap.className = 'pes-chart';
  const ns = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(ns,'svg');
  svg.setAttribute('viewBox', '0 0 '+width+' '+height);
  svg.setAttribute('width', width);
  svg.setAttribute('height', height);
  svg.setAttribute('role','img');
  svg.setAttribute('aria-label','相对进料的势能剖面图，单位 eV');
  wrap.appendChild(svg);
  const textColor='#163849', green='#00766d', red='#b64818';
  function paint(ctx) {
    function shape(tag,attrs,label) {
      const el=document.createElementNS(ns,tag);
      for(const [key,v] of Object.entries(attrs)) el.setAttribute(key,v);
      if(label!==undefined) el.textContent=label;
      svg.appendChild(el);
    }
    function text(x,y,label,color,anchor='middle',size=15) {
      const font='"Microsoft YaHei",sans-serif';
      if (!ctx) return shape('text',{x,y,fill:color,'font-family':font,
        'text-anchor':anchor,'font-size':size},label);
      ctx.fillStyle=color;
      ctx.textAlign=anchor==='middle'?'center':'left';
      ctx.font=size+'px '+font;
      ctx.fillText(label,x,y);
    }
    function line(x1,y1,x2,y2,stroke,w,dashed=false) {
      if (!ctx) return shape('line',{x1,y1,x2,y2,stroke,'stroke-width':w,
        'stroke-dasharray':dashed?'5 4':'none'});
      ctx.beginPath();
      ctx.strokeStyle=stroke;
      ctx.lineWidth=w;
      ctx.setLineDash(dashed?[5,4]:[]);
      ctx.moveTo(x1,y1);
      ctx.lineTo(x2,y2);
      ctx.stroke();
    }
    if (!ctx) shape('rect',{width,height,fill:'white'});
    else { ctx.fillStyle='white'; ctx.fillRect(0,0,width,height); }
    text(26,38,'相对进料能量 / eV   ·   '+quality+(title?'   ·   '+title:''),textColor,'start',19);
    line(24,y(0),width-24,y(0),'#bfd1d7',1,true);
    points.forEach((p,i)=>{
      const x=24+(i+.5)*dx, yy=y(p.energy), color=i%2?red:green;
      if(i) line(x-.76*dx,y(points[i-1].energy),x-.24*dx,yy,'#859ba7',2,true);
      line(x-.24*dx,yy,x+.24*dx,yy,color,5);
      text(x,yy-15,p.energy.toFixed(3),color);
      text(x,yy+26,p.label,textColor);
      if(i%2) text(x,373,'步能垒 '+p.barrier.toFixed(3)+' eV',red);
    });
    text(26,421,'虚线连接驻点。各步能垒按网络参考态计算，可能与双下坡局部能垒不同。',textColor,'start',14);
  }
  paint(null);
  const row = actions(wrap);
  function download(blob,ext) {
    if (!blob) throw Error('图像导出失败');
    const a=document.createElement('a');
    a.href=URL.createObjectURL(blob);
    a.download=filename+'.'+ext;
    a.click();
    setTimeout(()=>URL.revokeObjectURL(a.href),30000);
  }
  button(row,'导出 SVG',()=>download(new Blob([new XMLSerializer().serializeToString(svg)],
    {type:'image/svg+xml;charset=utf-8'}),'svg'));
  button(row,'导出 PNG',async()=>{
    const canvas=document.createElement('canvas');
    const scale=Math.min(2,8192/width);
    canvas.width=Math.ceil(width*scale);
    canvas.height=Math.ceil(height*scale);
    const ctx=canvas.getContext('2d');
    ctx.scale(scale,scale);
    paint(ctx);
    download(await new Promise(resolve=>canvas.toBlob(resolve)),'png');
  });
}

let clearProfiles;

function profileTab() {
  const grid=group('profiles','PES 与分析','直接读取已有计算结果。每行输入一组进料和目标，留空时仅统计反应。');
  const root=field(grid,'profileRoot','计算结果目录','dir');
  const queries=field(grid,'profileQueries','进料 = 目标产物','lines','','例如 CO+4H=CH4+O');
  const level=field(grid,'profileLevel','过渡态等级',quality);
  const depth=field(grid,'profileDepth','最多反应步数','text','5');
  const row=actions(grid);
  const box=add(pages.profiles,'div','');
  box.id='profileReport';
  let ticket=0;
  clearProfiles=()=>{
    ticket++;
    box.replaceChildren();
  };
  grid.addEventListener('input',clearProfiles);
  grid.addEventListener('change',clearProfiles);
  button(row,'填写 CO 反应示例',()=>{
    queries.value='CO+H=CH+O\nCO+4H=CH4+O\nCH+CH2+H=C2H4';
    clearProfiles();
  });
  button(row,'分析并绘图',async()=>{
    clearProfiles();
    const id=ticket;
    const data=await api('profiles',{root:root.value,quality:level.value,queries:queries.value,depth:depth.value});
    if(id!==ticket) return;
    const panel=add(box,'div','');
    panel.className='box';
    add(panel,'small',data.quality+'  ·  '+data.root+'  ·  已完成 '+data.stats.completed+' / '+data.stats.tasks);
    const bar=add(panel,'div','');
    bar.className='actions profile-tabs';
    const body=add(panel,'div','');
    const select=(label,fn)=>{
      const b=button(bar,label,()=>{
        for(const el of bar.children) el.classList.toggle('active',el===b);
        body.replaceChildren();
        fn(body);
      });
    };
    data.paths.forEach((q,i)=>select(q.query.replace('=',' → '),el=>drawRoutes(el,q,i,data.quality)));
    select('逐步能垒',el=>{
      add(el,'p','依据网络参考态计算，单位为 eV。缺失能量显示为 —。');
      profileTable(el,['反应','状态','TS 总能','正向能垒','逆向能垒','反应能'],
        data.reactions.map(r=>[r.left.join(' + ')+' → '+r.right.join(' + '),r.state,
          ...['ts_eV','forward_eV','reverse_eV','delta_eV'].map(k=>fixed(r[k],3))]));
      for(const issue of data.issues) add(el,'p',issue);
    });
    select('计算统计',el=>drawStats(el,data.stats));
    (data.paths.length?bar.firstChild:bar.lastChild).click();
    box.scrollIntoView({block:'start',behavior:'smooth'});
  },true);
}

function profileTable(parent,columns,rows) {
  const wrap=add(parent,'div','');
  wrap.className='profile-table';
  const table=add(wrap,'table','');
  const head=add(table,'tr','');
  for(const t of columns) add(head,'th',t);
  for(const cells of rows) {
    const tr=add(table,'tr','');
    for(const cell of cells) add(tr,'td',cell);
  }
}

function drawRoutes(parent,q,index,level) {
  if(q.truncated) add(parent,'p','已达到搜索上限，当前结果可能不完整。');
  if(!q.paths.length) {
    add(parent,'p',q.missing?'当前任务缺少物种 '+q.missing.join('、'):'未找到完整路径，请核对进料、搜索深度和过渡态等级。');
    return;
  }
  const range=q.paths.flatMap(r=>r.steps.flatMap(s=>[s.start_eV,s.ts_eV,s.end_eV])).filter(Number.isFinite);
  const tabs=add(parent,'div','');
  tabs.className='actions profile-tabs';
  const chart=add(parent,'div','');
  chart.className='profile-plot';
  for(const [i,route] of q.paths.entries()) {
    const b=button(tabs,'路径 '+(i+1)+'  ·  '+route.steps.length+' 步  ·  最高点 '+fixed(route.peak_eV,2)+' eV',()=>{
      for(const el of tabs.children) el.classList.toggle('active',el===b);
      chart.replaceChildren();
      if(!route.steps.length) {
        add(chart,'p','进料已包含目标产物，无需反应。');
        return;
      }
      energyProfile(chart,route,'pes-'+(index+1)+'-'+(i+1),level,range,q.query.length<46?q.query.replace('=',' → '):'');
      const details=add(chart,'details','');
      add(details,'summary','反应步骤与能量 (eV)');
      profileTable(details,['步骤','起点','过渡态','终点','步能垒'],route.steps.map(s=>[
        s.initial.join(' + ')+' → '+s.final.join(' + '),
        ...['start_eV','ts_eV','end_eV','barrier_eV'].map(k=>fixed(s[k],3))]));
    });
  }
  tabs.firstChild.click();
}

function drawStats(parent,s) {
  const stats=add(parent,'div','');
  stats.className='profile-stats';
  for(const [title,value] of [
    ['任务计时',Number.isFinite(s.seconds)?Math.floor(s.seconds/60)+' 分 '+Math.floor(s.seconds%60)+' 秒':'—'],
    ['Verified 反应',s.verified+' / '+s.tasks],['尝试配对',s.attempts],['Verified 指纹组',s.groups]
  ]) {
    const tile=add(stats,'div','');
    add(tile,'small',title);
    add(tile,'strong',value);
  }
  profileTable(parent,['结构类别','候选构型','弛豫收敛','去重后识别'],[s.single,s.coads].map((r,i)=>
    [i?'共吸附构型':'单吸附构型',r.candidates,r.converged,r.recognized]));
  add(parent,'h3',s.records+' 条 Verified 鞍点记录，按反应内指纹归为 '+s.groups+' 组');
  add(parent,'p','共吸附构型按解离末态和转移两端累计，在各任务内去重。弛豫收敛不代表已通过频率验证。');
  add(parent,'small','计时取自计算检查点，不含界面操作与绘图。统计采用所有已完成任务的 Verified 结果。');
}
