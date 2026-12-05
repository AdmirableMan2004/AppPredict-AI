(() => {
  const source = document.getElementById('analytics-data');
  if (!source) return;
  const data = JSON.parse(source.textContent);
  const colors = ['#2563eb', '#7c3aed', '#0d9488', '#f59e0b'];
  const charts = new Map();
  const fmt = (n, digits = 0) => n == null ? '—' : Number(n).toLocaleString('es-PE', {maximumFractionDigits: digits, minimumFractionDigits: digits});
  const labels = ['Baja', 'Media', 'Alta'];
  if (typeof Chart === 'undefined') document.getElementById('chart-unavailable').hidden = false;
  function chart(id, names, values, title, horizontal = false) {
    if (typeof Chart === 'undefined' || !document.getElementById(id)) return;
    const sets = Array.isArray(values[0]) ? values : [values];
    const titles = Array.isArray(title) ? title : [title];
    const datasets = sets.map((v, i) => ({label: titles[i], data: v,
      backgroundColor: sets.length > 1 ? colors[i] : '#2563eb', borderRadius: 4, maxBarThickness: 38}));
    if (charts.has(id)) {const instance = charts.get(id); instance.data = {labels: names, datasets}; instance.update(); return;}
    charts.set(id, new Chart(document.getElementById(id), {type:'bar', data:{labels:names,datasets},
      options:{responsive:true,maintainAspectRatio:false,indexAxis:horizontal?'y':'x',
        plugins:{legend:{display:sets.length>1,labels:{font:{family:'Inter'},color:'#64748b'}}},
        scales:{x:{grid:{display:horizontal},ticks:{color:'#64748b',font:{size:10}},beginAtZero:true},
                y:{grid:{color:'#f1f5f9'},ticks:{color:'#64748b',font:{size:10}},beginAtZero:true}}}}));
  }
  function rows(id, items) {
    const body = document.getElementById(id); body.replaceChildren();
    for (const item of items) {
      const row = document.createElement('tr');
      for (const value of item) {const cell = document.createElement('td'); cell.textContent = value; row.append(cell);}
      body.append(row);
    }
  }
  const filter = document.getElementById('category-filter');
  if (filter) {
    filter.disabled = false;
    const update = () => {
      const p = data.dataset.perfiles[Number(filter.value)];
      for (const [key,value] of Object.entries({apps:p.apps,ratings:p.ratings,mean:p.rating_medio,missing:p.sin_rating}))
        document.getElementById('stat-'+key).textContent = fmt(value,key==='mean'?2:0);
      chart('popularity-chart',labels,p.popularidad,'Aplicaciones');
      rows('popularity-table',labels.map((label,i)=>[label,fmt(p.popularidad[i])]));
      const bins=['[1, 2)','[2, 3)','[3, 4)','[4, 5]'];
      chart('rating-chart',bins,p.rating_histograma,'Aplicaciones con rating');
      rows('rating-table',bins.map((label,i)=>[label,fmt(p.rating_histograma[i])]));
      const names=['Gratuitas','De pago','Con publicidad','Con compras'];
      const counts=[p.gratuitas,p.pago,p.publicidad,p.compras];
      chart('business-chart',names,counts,'Aplicaciones');rows('business-table',names.map((label,i)=>[label,fmt(counts[i])]));
      document.getElementById('paid-price').textContent=p.precio_mediano_pago==null?'Sin apps de pago':'$ '+fmt(p.precio_mediano_pago,2)+' USD';
    };
    filter.addEventListener('change',update);update();
    const top=[...data.dataset.perfiles.slice(1)].sort((a,b)=>b.apps-a.apps).slice(0,12);
    chart('categories-chart',top.map(x=>x.categoria),top.map(x=>x.apps),'Aplicaciones',true);
  }
  const tabs=[...document.querySelectorAll('[data-evidence]')];
  function selectTab(button) {
    for (const tab of tabs) {const active=tab===button;tab.setAttribute('aria-selected',String(active));tab.tabIndex=active?0:-1;
      document.getElementById('evidence-'+tab.dataset.evidence).hidden=!active;}
    charts.forEach(instance=>instance.resize());
  }
  tabs.forEach((button,index)=>{
    button.tabIndex=index===0?0:-1;button.addEventListener('click',()=>selectTab(button));
    button.addEventListener('keydown',event=>{
      if (!['ArrowLeft','ArrowRight','Home','End'].includes(event.key)) return;
      event.preventDefault();let next=event.key==='Home'?0:event.key==='End'?tabs.length-1:(index+(event.key==='ArrowRight'?1:-1)+tabs.length)%tabs.length;
      selectTab(tabs[next]);tabs[next].focus();
    });
  });
  const matrixMode=document.getElementById('matrix-mode');
  if (matrixMode) {
    const render=()=>{
      const body=document.getElementById('matrix-body');body.replaceChildren();
      data.evaluacion.matriz.forEach((values,i)=>{
        const row=document.createElement('tr');const label=document.createElement('th');label.textContent=labels[i];row.append(label);
        const total=values.reduce((a,b)=>a+b,0);
        values.forEach(value=>{const td=document.createElement('td');const fraction=total?value/total:0;
          td.style.backgroundColor=`rgba(37,99,235,${.04+fraction*.55})`;
          td.textContent=matrixMode.value==='percent'?fmt(fraction*100,2)+'%':fmt(value);
          td.title=`${value} de ${total} aplicaciones reales de clase ${labels[i]}`;row.append(td);});body.append(row);
      });
    };
    matrixMode.addEventListener('change',render);render();
    const tramos=data.evaluacion.rating_tramos;
    chart('error-chart',tramos.map(x=>x.tramo),[tramos.map(x=>x.rating_real_medio),tramos.map(x=>x.rating_predicho_medio)],['Rating real medio','Rating estimado medio']);
    for (const task of ['regresion','clasificacion']) {
      const items=[...data.evaluacion.importancia[task]].sort((a,b)=>b.disminucion_score_media-a.disminucion_score_media);
      chart('importance-'+task,items.map(x=>x.variable),items.map(x=>x.disminucion_score_media),task==='regresion'?'Aumento de MAE (estrellas)':'Disminución de F1 Macro',true);
    }
  }
})();
