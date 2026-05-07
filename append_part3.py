import sys
sys.stdout.reconfigure(encoding='utf-8')

part3 = r"""

/* ====== Part 3: Regression, Prediction, Data Table ====== */

loaders.regression = async () => {
  loaded.regression = true;
  const reg = await fetchJSON('/api/regression');
  let html = '';

  // Simple linear
  const sl = reg.simple_linear;
  html += `<div class="var-card">
    <div class="var-card-header"><h3>Simple Linear Regression</h3><span class="var-type">Linear</span></div>
    <div class="equation-box">${sl.equation}</div>
    <div class="stat-grid">
      <div class="stat-box"><div class="stat-box-val" style="color:#6366f1">${sl.r2.toFixed(4)}</div><div class="stat-box-lbl">R Squared</div></div>
      <div class="stat-box"><div class="stat-box-val" style="color:#06b6d4">${sl.slope.toFixed(4)}</div><div class="stat-box-lbl">Slope</div></div>
      <div class="stat-box"><div class="stat-box-val" style="color:#10b981">${sl.intercept.toFixed(4)}</div><div class="stat-box-lbl">Intercept</div></div>
    </div>
    <div style="height:260px;position:relative;margin-top:1rem"><canvas id="chartSimpleReg"></canvas></div>
  </div>`;

  // Multiple linear
  const ml = reg.linear;
  const coeffEntries = Object.entries(ml.coefficients);
  const maxAbs = Math.max(...coeffEntries.map(([,v])=>Math.abs(v)));
  const coeffRows = coeffEntries.map(([f,v])=>[f.replace(/_/g,' '), v, v>0?'Positive (+)':'Negative (-)']);
  html += `<div class="var-card">
    <div class="var-card-header"><h3>Multiple Linear Regression</h3><span class="var-type">Target: ${ml.target}</span></div>
    <div class="stat-grid">
      <div class="stat-box"><div class="stat-box-val" style="color:#6366f1">${ml.r2_train.toFixed(4)}</div><div class="stat-box-lbl">R2 Train</div></div>
      <div class="stat-box"><div class="stat-box-val" style="color:#8b5cf6">${ml.r2_test.toFixed(4)}</div><div class="stat-box-lbl">R2 Test</div></div>
      <div class="stat-box"><div class="stat-box-val" style="color:#f59e0b">${ml.rmse.toFixed(4)}</div><div class="stat-box-lbl">RMSE</div></div>
      <div class="stat-box"><div class="stat-box-val" style="color:#10b981">${ml.intercept.toFixed(4)}</div><div class="stat-box-lbl">Intercept</div></div>
    </div>
    <h4 style="margin:1rem 0 0.5rem;font-size:0.88rem;color:#94a3b8">Feature Coefficients</h4>
    <div class="table-container">${makeTable(['Feature','Coefficient','Direction'], coeffRows)}</div>
    <div style="height:260px;position:relative;margin-top:1rem"><canvas id="chartMultiReg"></canvas></div>
  </div>`;

  // Logistic
  const lg = reg.logistic;
  html += `<div class="var-card">
    <div class="var-card-header"><h3>Logistic Regression</h3><span class="var-type">Target: ${lg.target}</span></div>
    <div class="stat-grid">
      <div class="stat-box"><div class="stat-box-val" style="color:#10b981">${(lg.accuracy*100).toFixed(1)}%</div><div class="stat-box-lbl">Accuracy</div></div>
      <div class="stat-box"><div class="stat-box-val" style="color:#6366f1">${lg.classes.length}</div><div class="stat-box-lbl">Classes</div></div>
    </div>`;
  lg.classes.forEach(cls => {
    const cc = lg.coefficients[cls];
    html += `<h4 style="margin:1rem 0 0.5rem;font-size:0.88rem;color:#06b6d4">Class: ${cls}</h4>
    <div class="table-container">${makeTable(['Feature','Coefficient'],Object.entries(cc).map(([f,v])=>[f.replace(/_/g,' '),v]))}</div>`;
  });
  html += '</div>';

  document.getElementById('regressionArea').innerHTML = html;

  // Charts
  const step = Math.max(1, Math.floor(sl.x_values.length/300));
  const pts = sl.x_values.filter((_,j)=>j%step===0).map((x,j)=>({x, y:sl.y_actual[j*step]}));
  newChart('chartSimpleReg',{type:'scatter',data:{datasets:[
    {label:'Actual',data:pts,backgroundColor:'#6366f140',borderColor:'#6366f1',pointRadius:2},
    {label:'Regression Line',data:[{x:Math.min(...sl.x_values),y:sl.slope*Math.min(...sl.x_values)+sl.intercept},{x:Math.max(...sl.x_values),y:sl.slope*Math.max(...sl.x_values)+sl.intercept}],
      type:'line',borderColor:'#f59e0b',borderWidth:2,pointRadius:0}
  ]},options:{responsive:true,maintainAspectRatio:false,
    scales:{x:{title:{display:true,text:sl.feature}},y:{title:{display:true,text:sl.target}}}}});

  const idx = ml.actual.map((_,i)=>i);
  newChart('chartMultiReg',{type:'line',data:{labels:idx,datasets:[
    {label:'Actual',data:ml.actual,borderColor:'#6366f1',borderWidth:1.5,pointRadius:1.5,tension:0.1},
    {label:'Predicted',data:ml.predicted,borderColor:'#10b981',borderWidth:1.5,pointRadius:1.5,tension:0.1}
  ]},options:{responsive:true,maintainAspectRatio:false,
    scales:{x:{title:{display:true,text:'Sample Index'}},y:{title:{display:true,text:ml.target}}},
    plugins:{legend:{position:'top'}}}});
};

/* ---- Prediction ---- */
loaders.prediction = () => { loaded.prediction = true; };

window.runPrediction = async () => {
  const body = {
    daily_social_media_hours: parseFloat(document.getElementById('predSocialMedia').value),
    sleep_hours:              parseFloat(document.getElementById('predSleep').value),
    screen_time_before_sleep: parseFloat(document.getElementById('predScreen').value),
    physical_activity:        parseFloat(document.getElementById('predActivity').value),
  };
  document.getElementById('predPlaceholder').style.display = 'none';
  document.getElementById('predOutput').style.display = 'block';
  document.getElementById('predOutput').innerHTML = '<div style="text-align:center;padding:2rem;color:#64748b"><div class="spinner" style="margin:0 auto 1rem"></div>Predicting...</div>';

  const res = await fetch('/api/predict', { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body) });
  const data = await res.json();

  const riskClass = data.predicted_depression_risk;
  const riskColor = riskClass==='high'?'#ef4444':riskClass==='medium'?'#f59e0b':'#10b981';
  const probs = data.depression_probabilities;
  const probColors = { low:'#10b981', medium:'#f59e0b', high:'#ef4444' };

  const probBars = Object.entries(probs).map(([cls, pct]) => `
    <div class="prob-bar-row">
      <div class="prob-bar-label">${cls}</div>
      <div class="prob-bar-track"><div class="prob-bar-fill" style="width:${pct}%;background:${probColors[cls]||'#6366f1'}"></div></div>
      <div class="prob-bar-val" style="color:${probColors[cls]||'#6366f1'}">${pct}%</div>
    </div>`).join('');

  const stressColor = data.predicted_stress>=7?'#ef4444':data.predicted_stress>=4?'#f59e0b':'#10b981';
  const anxColor    = data.predicted_anxiety>=7?'#ef4444':data.predicted_anxiety>=4?'#f59e0b':'#10b981';

  document.getElementById('predOutput').innerHTML = `
    <div class="risk-gauge">
      <div class="risk-gauge-inner">
        <div class="risk-level" style="color:${riskColor}">${riskClass}</div>
        <div class="risk-sub">Depression Risk</div>
      </div>
    </div>
    <div class="prob-bars">
      <p style="font-size:0.78rem;color:#64748b;text-transform:uppercase;letter-spacing:0.5px;margin-bottom:0.75rem">Probability Breakdown</p>
      ${probBars}
    </div>
    <div class="pred-metrics">
      <div class="pred-metric-box">
        <div class="pm-val" style="color:${stressColor}">${data.predicted_stress}/10</div>
        <div class="pm-lbl">Predicted Stress</div>
      </div>
      <div class="pred-metric-box">
        <div class="pm-val" style="color:${anxColor}">${data.predicted_anxiety}/10</div>
        <div class="pm-lbl">Predicted Anxiety</div>
      </div>
    </div>
    <div style="margin-top:1rem;padding:12px;border-radius:8px;background:rgba(99,102,241,0.06);border:1px solid rgba(99,102,241,0.15);font-size:0.82rem;color:#94a3b8">
      <strong style="color:#f1f5f9">Inputs used:</strong> 
      Social Media ${body.daily_social_media_hours}h &nbsp;|&nbsp; Sleep ${body.sleep_hours}h &nbsp;|&nbsp; 
      Screen before sleep ${body.screen_time_before_sleep}h &nbsp;|&nbsp; Activity ${body.physical_activity}h
    </div>`;
};

/* ---- Data Table ---- */
loaders.data = async () => {
  loaded.data = true;
  const ov = await fetchJSON('/api/overview');
  const headers = ov.column_names;
  const rows = ov.sample_data.map(r => headers.map(h => r[h]));
  document.getElementById('rawDataTable').innerHTML = makeTable(headers, rows);
};

/* ---- Init ---- */
loaders.dashboard();
"""

with open('static/app.js', 'a', encoding='utf-8') as f:
    f.write(part3)
print('Part3 OK')
