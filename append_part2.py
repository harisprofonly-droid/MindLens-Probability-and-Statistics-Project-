import sys
sys.stdout.reconfigure(encoding='utf-8')

part2 = r"""

/* ====== Part 2 ====== */

loaders.visualizations = async () => {
  loaded.visualizations = true;
  const ov = await fetchJSON('/api/overview');
  const allCols = ov.column_names;
  ['vizCol1','vizCol2'].forEach(id => {
    const sel = document.getElementById(id);
    if (id === 'vizCol2') sel.innerHTML = '<option value="">— None —</option>';
    else sel.innerHTML = '';
    allCols.forEach(c => { const o = document.createElement('option'); o.value=c; o.textContent=c; sel.appendChild(o); });
  });
  const grpSel = document.getElementById('vizGroup');
  grpSel.innerHTML = '<option value="">— None —</option>';
  ['gender','platform_usage','social_interaction_level','depression_risk'].forEach(c => {
    const o = document.createElement('option'); o.value=c; o.textContent=c; grpSel.appendChild(o);
  });
  const corr = await fetchJSON('/api/correlation');
  const cLabels = corr.columns;
  const bubbleData = [];
  corr.matrix.forEach((row,i) => row.forEach((v,j) => bubbleData.push({x:j,y:i,r:Math.abs(v)*18,v})));
  newChart('chartCorrelation',{type:'bubble',data:{datasets:[{data:bubbleData,
    backgroundColor:bubbleData.map(d=>d.v>0?`rgba(16,185,129,${(0.3+Math.abs(d.v)*0.7).toFixed(2)})`:`rgba(239,68,68,${(0.3+Math.abs(d.v)*0.7).toFixed(2)})`)}]},
    options:{responsive:true,maintainAspectRatio:false,
      scales:{x:{type:'linear',min:-0.5,max:cLabels.length-0.5,ticks:{callback:v=>cLabels[Math.round(v)]||''}},
              y:{type:'linear',min:-0.5,max:cLabels.length-0.5,ticks:{callback:v=>cLabels[Math.round(v)]||''},reverse:true}},
      plugins:{legend:{display:false},tooltip:{callbacks:{label:ctx=>{const d=ctx.raw;return `${cLabels[d.x]} x ${cLabels[d.y]}: ${d.v.toFixed(3)}`;}}}}
    }});
  const scat = await fetchJSON('/api/scatter');
  const scatKeys = Object.keys(scat);
  let scatHtml = '';
  scatKeys.forEach((k,i) => {
    const c = COLORS[i%8];
    scatHtml += `<div class="card"><div class="card-title"><span class="dot" style="background:${c}"></span>${scat[k].x_label} vs ${scat[k].y_label}<span style="margin-left:auto;font-size:0.75rem;color:#64748b">r = ${scat[k].correlation.toFixed(3)}</span></div><div class="chart-wrapper" style="min-height:260px"><canvas id="scat${i}"></canvas></div></div>`;
  });
  document.getElementById('scatterArea').innerHTML = scatHtml;
  scatKeys.forEach((k,i) => {
    const d=scat[k], step=Math.max(1,Math.floor(d.x.length/300));
    const pts=d.x.filter((_,j)=>j%step===0).map((x,j)=>({x,y:d.y[j*step]}));
    newChart('scat'+i,{type:'scatter',data:{datasets:[{data:pts,backgroundColor:COLORS[i%8]+'66',pointRadius:2.5}]},
      options:{responsive:true,maintainAspectRatio:false,plugins:{legend:{display:false}},
        scales:{x:{title:{display:true,text:d.x_label}},y:{title:{display:true,text:d.y_label}}}}});
  });
};

window.generateViz = async () => {
  const chartType = document.getElementById('vizChartType').value;
  const col1 = document.getElementById('vizCol1').value;
  const col2 = document.getElementById('vizCol2').value;
  const grp = document.getElementById('vizGroup').value;
  let url = '/api/viz_data?col=' + col1;
  if (chartType === 'scatter' && col2) url += '&col2=' + col2;
  else if (grp) url += '&group=' + grp;
  const data = await fetchJSON(url);
  document.getElementById('vizResultCard').style.display = 'block';
  const label = col1.replace(/_/g,' ') + (data.type==='scatter' && col2 ? ' vs ' + col2.replace(/_/g,' ') : grp ? ' by ' + grp.replace(/_/g,' ') : '');
  document.getElementById('vizResultTitle').innerHTML = '<span class="dot" style="background:#6366f1"></span>' + label;
  document.getElementById('vizResultInfo').innerHTML = '';
  destroyChart('vizResultChart');
  const ctx = document.getElementById('vizResultChart');
  if (data.type === 'scatter') {
    const step=Math.max(1,Math.floor(data.x.length/400));
    const pts=data.x.filter((_,j)=>j%step===0).map((x,j)=>({x,y:data.y[j*step]}));
    new Chart(ctx,{type:'scatter',data:{datasets:[{data:pts,backgroundColor:'#6366f166',pointRadius:2.5}]},
      options:{responsive:true,plugins:{legend:{display:false}},scales:{x:{title:{display:true,text:col1}},y:{title:{display:true,text:col2}}}}});
    document.getElementById('vizResultInfo').innerHTML = 'Pearson r = <strong style="color:#6366f1">' + data.correlation.toFixed(4) + '</strong> &nbsp; p-value = <strong style="color:#10b981">' + (data.p_value<0.0001?'< 0.0001':data.p_value.toFixed(4)) + '</strong>';
  } else if (data.type==='categorical' || data.type==='grouped') {
    if (chartType==='pie') {
      new Chart(ctx,{type:'doughnut',data:{labels:data.labels,datasets:[{data:data.values,backgroundColor:COLORS,borderWidth:0}]},options:{responsive:true,plugins:{legend:{position:'bottom'}}}});
    } else {
      const t = chartType==='radar'?'radar':chartType==='line'?'line':'bar';
      new Chart(ctx,{type:t,data:{labels:data.labels,datasets:[{label:col1,data:data.values,backgroundColor:'#6366f180',borderColor:'#6366f1',borderWidth:2,fill:t==='radar'}]},
        options:{responsive:true,plugins:{legend:{display:false}},scales:t==='radar'?{}:{y:{beginAtZero:true}}}});
    }
  } else {
    const t=chartType==='line'?'line':'bar';
    new Chart(ctx,{type:t,data:{labels:data.hist_labels,datasets:[{label:col1,data:data.hist_counts,backgroundColor:'#6366f180',borderColor:'#6366f1',borderWidth:1,fill:false,tension:0.4}]},
      options:{responsive:true,plugins:{legend:{display:false}},scales:{x:{ticks:{maxRotation:45,font:{size:9}}},y:{beginAtZero:true}}}});
  }
};

loaders.distributions = async () => {
  loaded.distributions = true;
  const dist = await fetchJSON('/api/distributions');
  let html = '';
  Object.keys(dist).forEach((k,i) => {
    const d = dist[k];
    html += `<div class="var-card"><div class="var-card-header"><h3><span style="width:10px;height:10px;border-radius:50%;background:${COLORS[i%8]};display:inline-block;margin-right:8px"></span>${k.replace(/_/g,' ').toUpperCase()}</h3><span class="var-type">${d.type}</span></div>`;
    if (d.type==='normal') {
      const nc = d.is_normal ? '#10b981' : '#ef4444';
      html += `<div class="stat-grid">
        <div class="stat-box"><div class="stat-box-val" style="color:#6366f1">${d.mu.toFixed(3)}</div><div class="stat-box-lbl">Mean (mu)</div></div>
        <div class="stat-box"><div class="stat-box-val" style="color:#06b6d4">${d.sigma.toFixed(3)}</div><div class="stat-box-lbl">Std Dev (sigma)</div></div>
        <div class="stat-box"><div class="stat-box-val" style="color:#f59e0b">${d.shapiro_p.toFixed(4)}</div><div class="stat-box-lbl">Shapiro-Wilk p</div></div>
        <div class="stat-box"><div class="stat-box-val" style="color:${nc}">${d.is_normal?'Normal':'Non-Normal'}</div><div class="stat-box-lbl">Normality</div></div></div>`;
    } else if (d.type==='binomial') {
      html += `<div class="stat-grid">
        <div class="stat-box"><div class="stat-box-val" style="color:#6366f1">${d.n}</div><div class="stat-box-lbl">n Trials</div></div>
        <div class="stat-box"><div class="stat-box-val" style="color:#06b6d4">${d.p.toFixed(4)}</div><div class="stat-box-lbl">p Probability</div></div>
        <div class="stat-box"><div class="stat-box-val" style="color:#10b981">${(d.n*d.p).toFixed(2)}</div><div class="stat-box-lbl">Mean (np)</div></div></div>
        <p style="color:#94a3b8;font-size:0.82rem;margin:0.75rem 0">${d.description}</p>`;
    } else {
      html += `<div class="stat-grid">
        <div class="stat-box"><div class="stat-box-val" style="color:#6366f1">${d.lambda.toFixed(2)}</div><div class="stat-box-lbl">Lambda</div></div>
        <div class="stat-box"><div class="stat-box-val" style="color:#06b6d4">${d.lambda.toFixed(2)}</div><div class="stat-box-lbl">Mean = Variance</div></div></div>
        <p style="color:#94a3b8;font-size:0.82rem;margin:0.75rem 0">${d.description}</p>`;
    }
    html += `<div style="height:200px;position:relative;margin-top:1rem"><canvas id="dist${i}"></canvas></div></div>`;
  });
  document.getElementById('distArea').innerHTML = html;
  Object.keys(dist).forEach((k,i) => {
    const d=dist[k];
    if (d.type==='normal') {
      const vals=d.actual_values,nbins=25,mn=Math.min(...vals),mx=Math.max(...vals),bw=(mx-mn)/nbins;
      const bins=Array(nbins).fill(0);
      vals.forEach(v=>{let b=Math.min(Math.floor((v-mn)/bw),nbins-1);bins[b]++;});
      const binLabels=Array.from({length:nbins},(_,j)=>(mn+j*bw).toFixed(1));
      const totalArea=vals.length*bw, step=Math.max(1,Math.floor(d.x.length/nbins));
      const lineY=d.pdf.filter((_,j)=>j%step===0).map(p=>p*totalArea).slice(0,nbins);
      newChart('dist'+i,{type:'bar',data:{labels:binLabels,datasets:[
        {type:'bar',label:'Data',data:bins,backgroundColor:COLORS[i%8]+'60',borderColor:COLORS[i%8],borderWidth:1,order:2},
        {type:'line',label:'Normal Fit',data:lineY,borderColor:'#f59e0b',borderWidth:2,pointRadius:0,tension:0.4,order:1}
      ]},options:{responsive:true,maintainAspectRatio:false,scales:{y:{beginAtZero:true}},plugins:{legend:{position:'top'}}}});
    } else {
      newChart('dist'+i,{type:'bar',data:{labels:d.x.map(String),datasets:[{data:d.pmf,backgroundColor:COLORS[i%8]+'80',borderColor:COLORS[i%8],borderWidth:1}]},
        options:{responsive:true,maintainAspectRatio:false,scales:{y:{beginAtZero:true}},plugins:{legend:{display:false}}}});
    }
  });
};

loaders.confidence = async () => {
  loaded.confidence = true;
  const ci = await fetchJSON('/api/confidence_intervals');
  const levels = Object.keys(ci);
  function renderCI(lvl) {
    document.getElementById('ciTabs').innerHTML = levels.map(l =>
      `<button class="ci-tab ${l===lvl?'active':''}" onclick="window._ciSwitch('${l}')">${l} CI</button>`).join('');
    const data=ci[lvl], cols=Object.keys(data);
    document.getElementById('ciTable').innerHTML = makeTable(
      ['Variable','Mean','Std Error','Margin','Lower','Upper','n'],
      cols.map(c=>[c.replace(/_/g,' '),data[c].mean,data[c].se,data[c].margin_of_error,data[c].lower,data[c].upper,data[c].n]));
    newChart('chartCI',{type:'bar',data:{labels:cols.map(c=>c.replace(/_/g,' ')),datasets:[
      {label:'Lower',data:cols.map(c=>data[c].lower),backgroundColor:'#6366f150'},
      {label:'Mean',data:cols.map(c=>data[c].mean),backgroundColor:'#10b98180'},
      {label:'Upper',data:cols.map(c=>data[c].upper),backgroundColor:'#f59e0b50'}
    ]},options:{responsive:true,scales:{y:{beginAtZero:false},x:{ticks:{maxRotation:20,font:{size:9}}}},plugins:{legend:{position:'top'}}}});
  }
  window._ciSwitch = renderCI;
  renderCI(levels[1]||levels[0]);
};

loaders.hypothesis = async () => {
  loaded.hypothesis = true;
  const tests = await fetchJSON('/api/hypothesis_tests');
  document.getElementById('hypothesisArea').innerHTML = tests.map(t => {
    const sig = t.significant;
    return `<div class="test-card">
      <div class="test-name">${t.test}</div>
      <div class="test-desc">${t.description}</div>
      <div class="test-stats">
        <div class="stat"><span class="label">Statistic</span><span class="value c-indigo">${t.statistic.toFixed(4)}</span></div>
        <div class="stat"><span class="label">p-value</span><span class="value ${sig?'c-emerald':'c-amber'}">${t.p_value<0.0001?'< 0.0001':t.p_value.toFixed(4)}</span></div>
        <div class="stat"><span class="label">Alpha</span><span class="value">0.05</span></div>
        ${t.dof!==undefined?`<div class="stat"><span class="label">DoF</span><span class="value">${t.dof}</span></div>`:''}
      </div>
      <div class="test-conclusion ${sig?'significant':'not-significant'}">${sig?'✅':'⚠️'} ${t.conclusion}</div>
    </div>`;
  }).join('');
};
"""

with open('static/app.js', 'a', encoding='utf-8') as f:
    f.write(part2)
print('OK')
