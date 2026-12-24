const TYPE_COLORS = ['#2b6cb0', '#d97706', '#dc2626', '#6b7280', '#059669'];
const TYPE_LABELS = ['Residential (Formal)', 'Residential (Informal)', 'Commercial / Office', 'Industrial / Warehouse', 'Institutional / Public'];
const STATE = { summary: null, citySlug: 'mumbai', gridCache: {}, layer: 'util', selectedWard: null, pts: [] };
const fmt = (n, d = 0) => Number(n).toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d });

function lerp(a, b, t) {
  t = Math.max(0, Math.min(1, t));
  return `rgb(${Math.round(a[0]+(b[0]-a[0])*t)},${Math.round(a[1]+(b[1]-a[1])*t)},${Math.round(a[2]+(b[2]-a[2])*t)})`;
}
function cellColor(c) {
  const [lon, lat, sqft_k, tidx, people, real_fsi, perm_fsi, util] = c;
  if (STATE.layer === 'type_idx') return TYPE_COLORS[tidx] || '#64748b';
  if (STATE.layer === 'util') return util <= 1 ? lerp([43,108,176],[238,242,246],util) : lerp([238,242,246],[220,38,38],util-1);
  if (STATE.layer === 'real_fsi') {
    const t = Math.min(real_fsi / 5.0, 1);
    return t < 0.5 ? lerp([254,243,199],[217,119,6],t*2) : lerp([217,119,6],[127,29,29],(t-0.5)*2);
  }
  if (STATE.layer === 'perm_fsi') return lerp([219,234,254],[30,58,138],(perm_fsi-1)/4.0);
  if (STATE.layer === 'sqft_k') {
    const t = Math.min(Math.log10(Math.max(sqft_k,10))/Math.log10(5000),1);
    return t < 0.5 ? lerp([254,249,195],[234,88,12],t*2) : lerp([234,88,12],[88,28,135],(t-0.5)*2);
  }
  const t = Math.min(Math.log10(Math.max(people,10))/Math.log10(15000),1);
  return t < 0.5 ? lerp([209,250,229],[5,150,105],t*2) : lerp([5,150,105],[6,78,59],(t-0.5)*2);
}

function renderLegend() {
  const el = document.getElementById('map-legend');
  if (STATE.layer === 'type_idx') {
    el.innerHTML = TYPE_LABELS.map((l,i)=>`<span><i class="sw" style="background:${TYPE_COLORS[i]}"></i>${l}</span>`).join('');
  } else if (STATE.layer === 'util') {
    el.innerHTML = '<span><i class="sw" style="background:#2b6cb0"></i>Under-built (&lt;0.5×)</span><span><i class="sw" style="background:#eef2f6"></i>At Cap/Env (1.0×)</span><span><i class="sw" style="background:#dc2626"></i>Over Cap (≥2.0×)</span>';
  } else if (STATE.layer === 'real_fsi') {
    el.innerHTML = '<span><i class="sw" style="background:#fef3c7"></i>0–1</span><span><i class="sw" style="background:#d97706"></i>2.5</span><span><i class="sw" style="background:#7f1d1d"></i>5.0+ FSI</span>';
  } else if (STATE.layer === 'perm_fsi') {
    el.innerHTML = '<span><i class="sw" style="background:#dbeafe"></i>1.0</span><span><i class="sw" style="background:#1e3a8a"></i>5.0+</span>';
  } else if (STATE.layer === 'sqft_k') {
    el.innerHTML = '<span><i class="sw" style="background:#fef9c3"></i>&lt;50k sq ft</span><span><i class="sw" style="background:#ea580c"></i>500k</span><span><i class="sw" style="background:#581c87"></i>3M+ / cell</span>';
  } else {
    el.innerHTML = '<span><i class="sw" style="background:#d1fae5"></i>&lt;100 ppl</span><span><i class="sw" style="background:#059669"></i>1k</span><span><i class="sw" style="background:#064e3b"></i>10k+ / cell</span>';
  }
}

function renderMap() {
  const grid = STATE.gridCache[STATE.citySlug];
  if (!grid) return;
  const canvas = document.getElementById('fsi-map');
  const rect = canvas.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  const W = Math.max(300, Math.round(rect.width)), H = 540;
  canvas.width = W * dpr; canvas.height = H * dpr;
  const ctx = canvas.getContext('2d');
  ctx.scale(dpr, dpr);
  ctx.fillStyle = '#e8ecef'; ctx.fillRect(0, 0, W, H);
  const b = grid.bounds;
  const cosLat = Math.cos(((b.min_lat + b.max_lat)/2)*Math.PI/180);
  const sx = (b.max_lon - b.min_lon) * cosLat, sy = (b.max_lat - b.min_lat);
  const pad = 16, sc = Math.min((W - 2*pad)/sx, (H - 2*pad)/sy);
  const ox = (W - sx*sc)/2, oy = (H - sy*sc)/2;
  const cp = Math.max(2.4, 0.0023 * sc);
  STATE.pts = [];
  for (const c of grid.cells) {
    const px = ox + (c[0] - b.min_lon)*cosLat*sc;
    const py = oy + (b.max_lat - c[1])*sc;
    ctx.globalAlpha = (STATE.selectedWard && c[10] !== STATE.selectedWard) ? 0.14 : 0.94;
    ctx.fillStyle = cellColor(c);
    ctx.fillRect(px - cp/2, py - cp/2, cp + 0.4, cp + 0.4);
    STATE.pts.push([px, py, c]);
  }
  ctx.globalAlpha = 1;
  const city = STATE.summary.cities.find(x => x.slug === STATE.citySlug);
  document.getElementById('map-title').textContent = `${city.display_name} · ${fmt(grid.cells.length)} Active 250 m Cells`;
  renderLegend();
}

function renderCityDetails() {
  const c = STATE.summary.cities.find(x => x.slug === STATE.citySlug);
  document.getElementById('city-detail-title').textContent = `${c.display_name} — ${c.fsi_regime_short}`;
  document.getElementById('city-kpis').innerHTML = `
    <div class="kpi"><span>Modeled Built-Up Stock</span><b>${fmt(c.occupancy.total_billion_sqft,2)}B sq ft</b><small>${fmt(c.ms_audit.conflated_buildings)} bldgs · ${fmt(c.models.area_wt_mean_floors,1)} avg fl</small></div>
    <div class="kpi"><span>MS → Conflated / GHSL</span><b>${Math.round(c.ms_audit.ms_to_ghsl_ratio*100)}% → ${Math.round(c.ms_audit.conflated_to_ghsl_ratio*100)}%</b><small>${c.ms_audit.zero_ms_wards_count} blank MS wards · ${c.ms_audit.osm_recall_height_levels_pct.toFixed(1)}% h-recall</small></div>
    <div class="kpi"><span>Ward Pop. vs GHSL 2025</span><b>r = ${c.occupancy.ghsl_val_adj_r.toFixed(3)}</b><small>ρ = ${c.occupancy.ghsl_val_adj_rho.toFixed(3)} · GHSL ${fmt(c.occupancy.ghsl_pop_2025/1e6,2)}M</small></div>
    <div class="kpi"><span>250 m Net FSI &amp; Headroom</span><b>${fmt(c.fsi.grid_250m_net_fsi_median,2)} (ρ=${c.fsi.corr_grid_vs_cap_rho})</b><small>${fmt(c.fsi.untapped_headroom_billion_sqft,2)}B sq ft headroom · ${c.fsi.pct_grid_over_cap}% &gt;cap</small></div>
  `;

  // SVG tier chart
  const svg = document.getElementById('tier-svg');
  const tiers = ['<9m','9–12m','12–18m','18–27m','≥27m'];
  const map = Object.fromEntries(c.fsi.by_road_tier.map(r => [r.tier, r]));
  const W=500,H=225,mL=38,mR=14,mT=14,mB=34,pW=W-mL-mR,pH=H-mT-mB,maxY=c.is_uncapped?8.0:5.5;
  const yp = v => mT + pH*(1-Math.min(v,maxY)/maxY);
  const xp = i => mL + (i+0.5)*(pW/tiers.length);
  let out = '';
  for (let g=0; g<=maxY; g+= (maxY>6?2:1)) {
    out += `<line x1="${mL}" x2="${W-mR}" y1="${yp(g)}" y2="${yp(g)}" stroke="#e2e8f0"/><text x="${mL-6}" y="${yp(g)+4}" text-anchor="end" font-size="10.5" fill="#55646c">${g}</text>`;
  }
  const capP=[], bonP=[], medP=[];
  tiers.forEach((t,i)=>{
    const r = map[t]; const cx = xp(i);
    if (r && r.cap_fsi_mean!=null) capP.push(`${cx},${yp(r.cap_fsi_mean)}`);
    if (r && r.bonus_fsi_mean!=null) bonP.push(`${cx},${yp(r.bonus_fsi_mean)}`);
    if (r && r.parcel_fsi_median!=null) medP.push(`${cx},${yp(r.parcel_fsi_median)}`);
    out += `<text x="${cx}" y="${H-16}" text-anchor="middle" font-size="10.5" font-weight="600" fill="#162229">${t}</text>`;
    out += `<text x="${cx}" y="${H-4}" text-anchor="middle" font-size="9" fill="#55646c">${r&&r.pct_over_cap!=null?r.pct_over_cap.toFixed(0)+'% >':''}</text>`;
  });
  if (bonP.length) out += `<polyline fill="none" stroke="#991b1b" stroke-width="1.4" stroke-dasharray="4,3" points="${bonP.join(' ')}"/>`;
  if (capP.length) out += `<polyline fill="none" stroke="#b91c1c" stroke-width="2.2" stroke-dasharray="${c.is_uncapped?'6,3':'none'}" points="${capP.join(' ')}"/>`;
  if (medP.length) out += `<polyline fill="none" stroke="#0f5c5c" stroke-width="2.4" points="${medP.join(' ')}"/>`;
  medP.forEach(p=>{const [x,y]=p.split(','); out += `<circle cx="${x}" cy="${y}" r="3.8" fill="#0f5c5c"/>`;});
  svg.innerHTML = out;
  document.getElementById('tier-note').textContent = c.is_uncapped
    ? 'Teal = realized median parcel FSI; dashed red = indicative setback-height envelope (no hard numerical FSI limit under Telangana G.O.Ms.No.168).'
    : 'Teal = realized median parcel FSI; red = statutory base/Table cap; dotted = bonus/premium/TOD ceiling.';

  // Ward table
  const tb = document.querySelector('#ward-table tbody');
  tb.innerHTML = c.top_wards.map(w => `
    <tr class="wrow ${STATE.selectedWard===w.ward?'sel':''}" data-ward="${w.ward.replace(/"/g,'&quot;')}">
      <td>${w.ward}</td>
      <td>${Math.round(w.ms_cov*100)}%→${Math.round(w.conf_cov*100)}%</td>
      <td>${fmt(w.m_sqft,0)}</td>
      <td>${fmt(w.res_adj/1e3,0)}k</td>
      <td>${fmt(w.ghsl_pop/1e3,0)}k</td>
      <td>${fmt(w.med_fsi,2)}</td>
      <td>${fmt(w.cap_fsi,2)}</td>
      <td>${fmt(w.headroom_m_sqft,0)}M</td>
    </tr>`).join('');
  tb.querySelectorAll('tr.wrow').forEach(tr => tr.addEventListener('click', () => {
    const w = tr.dataset.ward;
    STATE.selectedWard = STATE.selectedWard === w ? null : w;
    document.getElementById('clear-ward').style.display = STATE.selectedWard ? 'inline-block' : 'none';
    renderCityDetails();
    renderMap();
  }));
  document.getElementById('ward-title').textContent = `${c.authority} — Top ${c.top_wards.length} Wards (Click to Highlight)`;
}

function renderSelectors() {
  const strip = document.getElementById('compare-strip');
  const pills = document.getElementById('city-pills');
  strip.innerHTML = STATE.summary.cities.map(c => `
    <div class="city-card ${c.slug===STATE.citySlug?'active':''}" data-city="${c.slug}">
      <div class="cc-top"><span class="cc-name">${c.display_name}</span><span class="badge ${c.is_uncapped?'b-uncap':'b-cap'}">${c.is_uncapped?'Uncapped':'Capped'}</span></div>
      <div class="cc-metric">${fmt(c.occupancy.total_billion_sqft,2)}B sq ft</div>
      <div class="cc-sub">${c.fsi_regime_short} · MS ${Math.round(c.ms_audit.ms_to_ghsl_ratio*100)}% (${c.ms_audit.zero_ms_wards_count} blank) · ρ=${c.fsi.corr_grid_vs_cap_rho}</div>
    </div>`).join('');
  pills.innerHTML = STATE.summary.cities.map(c =>
    `<button class="city-pill ${c.slug===STATE.citySlug?'active':''}" data-city="${c.slug}">${c.display_name}</button>`
  ).join('');
  document.querySelectorAll('[data-city]').forEach(el => el.addEventListener('click', () => selectCity(el.dataset.city)));
}

async function selectCity(slug) {
  STATE.citySlug = slug;
  STATE.selectedWard = null;
  document.getElementById('clear-ward').style.display = 'none';
  renderSelectors();
  renderCityDetails();
  if (!STATE.gridCache[slug]) {
    const res = await fetch(`data/grid_${slug}.json`);
    STATE.gridCache[slug] = await res.json();
  }
  renderMap();
}

function bindHover() {
  const canvas = document.getElementById('fsi-map');
  const tip = document.getElementById('map-tip');
  canvas.addEventListener('mousemove', e => {
    if (!STATE.pts.length) return;
    const rect = canvas.getBoundingClientRect(), mx = e.clientX - rect.left, my = e.clientY - rect.top;
    let best = null, bd2 = 144;
    for (const [px, py, c] of STATE.pts) { const d2=(px-mx)**2+(py-my)**2; if (d2<bd2){bd2=d2;best=c;} }
    if (!best) { tip.style.display='none'; return; }
    tip.innerHTML = `<div style="font-weight:700;margin-bottom:3px">${best[10]} · ${best[9]} bldgs</div>
      <div>Type: <b>${TYPE_LABELS[best[3]]}</b></div>
      <div>Avg Floors: <b>${best[8]}</b> · Floor Area: <b>${fmt(best[2]/1000,2)}M sq ft</b></div>
      <div>People Supported: <b>${fmt(best[4])}</b></div>
      <div>Realized FSI: <b>${best[5]}</b> vs <b>${best[6]}</b> (${fmt(best[7],2)}×)</div>
      <div>Headroom: <b>${fmt(best[12]/1000,2)}M sq ft</b></div>`;
    tip.style.display = 'block';
    tip.style.left = Math.min(rect.width - 230, Math.max(8, mx + 14)) + 'px';
    tip.style.top = Math.min(rect.height - 140, Math.max(8, my + 12)) + 'px';
  });
  canvas.addEventListener('mouseleave', () => tip.style.display='none');
}

async function init() {
  const res = await fetch('data/urban_fsi_summary.json');
  STATE.summary = await res.json();
  const t = STATE.summary.totals;
  document.getElementById('hero-sub').innerHTML =
    `<b>${STATE.summary.city_count} Indian metros</b> · <b>${fmt(t.conflated_buildings)}</b> conflated buildings (${fmt(t.ms_buildings)} Microsoft + OSM gap-fill) · ` +
    `<b>${fmt(t.total_billion_sqft,2)}B sq ft</b> modeled stock · <b>${fmt(t.total_headroom_billion_sqft,2)}B sq ft</b> theoretical headroom · ` +
    `<b>${fmt(t.total_ghsl_pop_2025/1e6,1)}M</b> GHSL E2025 population.`;
  bindHover();
  const params = new URLSearchParams(window.location.search);
  const reqCity = (params.get('city') || '').toLowerCase();
  const validCities = new Set(STATE.summary.cities.map(c => c.slug));
  const initialCity = validCities.has(reqCity) ? reqCity : 'mumbai';
  const navHome = document.querySelector('a.nav-link');
  if (navHome && window.location.pathname.startsWith('/fsi-atlas')) {
    navHome.href = '/';
    navHome.textContent = '← FrontDoor';
  }
  await selectCity(initialCity);
}

document.querySelectorAll('#layer-btns button[data-layer]').forEach(btn => btn.addEventListener('click', () => {
  document.querySelectorAll('#layer-btns button[data-layer]').forEach(b=>b.classList.remove('active'));
  btn.classList.add('active'); STATE.layer = btn.dataset.layer; renderMap();
}));
document.getElementById('clear-ward').addEventListener('click', () => {
  STATE.selectedWard = null; document.getElementById('clear-ward').style.display='none'; renderCityDetails(); renderMap();
});
function initTurntables() {
  document.querySelectorAll('.studio-card[data-turntable]').forEach(card => {
    const slug = card.dataset.turntable;
    const img = card.querySelector('.tt-img');
    const bp = card.querySelector('.bp-svg');
    const range = card.querySelector('.tt-range');
    const playBtn = card.querySelector('.tt-play');
    const bpBtn = card.querySelector('.tt-bp');
    const wrap = card.querySelector('.turntable-wrap');
    const frames = 24;
    let idx = 0, timer = null, dragging = false, startX = 0, startIdx = 0;

    // Preload frames lazily on first hover/click so page loads instantly
    let preloaded = false;
    const preload = () => {
      if (preloaded) return;
      preloaded = true;
      for (let i = 0; i < frames; i++) {
        const im = new Image();
        im.src = `renders/${slug}_frames/f_${String(i).padStart(2, '0')}.webp`;
      }
    };
    const show = (i) => {
      idx = ((i % frames) + frames) % frames;
      img.src = `renders/${slug}_frames/f_${String(idx).padStart(2, '0')}.webp`;
      range.value = String(idx);
    };
    const stopPlay = () => {
      if (timer) { clearInterval(timer); timer = null; }
      playBtn.textContent = 'Play 360°';
      playBtn.classList.remove('active');
    };
    range.addEventListener('input', () => { preload(); stopPlay(); show(Number(range.value)); });
    playBtn.addEventListener('click', () => {
      preload();
      if (timer) { stopPlay(); return; }
      bp.style.display = 'none'; img.style.display = 'block'; bpBtn.classList.remove('active');
      playBtn.textContent = 'Pause'; playBtn.classList.add('active');
      timer = setInterval(() => show(idx + 1), 160);
    });
    bpBtn.addEventListener('click', () => {
      stopPlay();
      const showBp = bp.style.display !== 'block';
      bp.style.display = showBp ? 'block' : 'none';
      img.style.display = showBp ? 'none' : 'block';
      bpBtn.classList.toggle('active', showBp);
    });
    wrap.addEventListener('pointerdown', (e) => {
      if (bp.style.display === 'block') return;
      preload(); stopPlay(); dragging = true; startX = e.clientX; startIdx = idx;
      wrap.setPointerCapture(e.pointerId);
    });
    wrap.addEventListener('pointermove', (e) => {
      if (!dragging) return;
      const step = Math.round((e.clientX - startX) / 14);
      show(startIdx + step);
    });
    const endDrag = () => { dragging = false; };
    wrap.addEventListener('pointerup', endDrag);
    wrap.addEventListener('pointercancel', endDrag);
  });
}

window.addEventListener('resize', () => renderMap());
initTurntables();
init();
