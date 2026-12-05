(() => {
  const form=document.getElementById('form-2026');
  if (!form) return;
  const update=select=>{
    const input=document.getElementById('price'+select.dataset.suffix);
    const free=select.value==='Free';input.readOnly=free;input.min=free?'0':'0.01';
    if (free) input.value='0.00';
  };
  document.querySelectorAll('.distribution-type').forEach(select=>{
    select.addEventListener('change',()=>update(select));update(select);
  });
  const copy=document.getElementById('copy-scenario');
  if (copy) copy.addEventListener('click',()=>{
    for (const name of ['app_name','category','content_rating','app_type','price','ad_supported','in_app_purchases']) {
      const a=document.getElementById(name+'_a');const b=document.getElementById(name+'_b');
      b.value=name==='app_name'?a.value.slice(0,96)+' (B)':a.value;
    }
    update(document.getElementById('app_type_b'));
  });
  form.addEventListener('submit',()=>{
    const submit=document.getElementById('predict-submit');submit.disabled=true;submit.textContent='Calculando estimaciones…';
  });
  window.addEventListener('pageshow',()=>{
    const submit=document.getElementById('predict-submit');submit.disabled=false;
    submit.textContent=copy?'Comparar estimaciones':'Estimar calificación y popularidad';
  });
})();
