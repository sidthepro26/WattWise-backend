// coefficients from model/train.py (copied from coefficients.json)
const MODEL = {
  intercept: -96.193,
  ac: 30.363,
  fan: 6.243,
  fridge: 15.217,
  tv: 9.153,
  monitor: 8.882,
  month: 1.250
};
const MODEL_STATS = { r2: 0.54, mae: 71, records: 45345, datasetAvg: 515 };

// rough min/max from df.describe(), just for the "outside training range" warning
const TRAIN_RANGE = { ac:[0,3], fan:[13,23], fridge:[17,23], tv:[3,22], comp:[1,12] };

// dataset has AC and monitors as counts not hours, so i assumed 8h and 6h a day
const BASE_HOURS = { ac: 8, comp: 6 };
const ISEER = { 1:3.65, 2:4.05, 3:4.65, 4:5.0, 5:5.6 };
const FRIDGE_KWH_YR = { 1:486, 2:389, 3:311, 4:249, 5:199 };
const WASHER_KWH_PER_KG = { 1:0.17, 2:0.15, 3:0.125, 4:0.11, 5:0.095 };
const WASHER_LOAD_KG = 6;
const WEEKS_PER_MONTH = 4.33;
const MISC_BASE = 51; // geyser + kettle + lights + iron per month
const MISC_LEVELS = [ {label:'Light', mult:0.6}, {label:'Typical', mult:1}, {label:'Heavy', mult:1.6} ];
const PHYS = { fanW:75, tvW:80, compW:60, kwPerTon:3.517, acLoad:0.9, days:30 };
const GRID_CO2 = 0.710; // kg per unit, CEA baseline database
const SOLAR = { unitsPerKwDay:4, m2PerKw:10 };
const BANDS = { low:430, high:650, max:1200 };

const MONTHS = ['January','February','March','April','May','June','July','August','September','October','November','December'];

const APPS = [
  { key:'ac',     name:'Air conditioners',     sub:'Split or window',            icon:'ac',     max:4,  hours:true, stars:true, ton:true, source:'model' },
  { key:'fan',    name:'Ceiling fans',         sub:'Hours each fan runs',        icon:'fan',    max:8,  hours:true, source:'model' },
  { key:'fridge', name:'Refrigerators',        sub:'Hours plugged in',           icon:'fridge', max:3,  hours:true, stars:true, source:'model' },
  { key:'tv',     name:'Televisions',          sub:'Hours each TV is on',        icon:'tv',     max:4,  hours:true, source:'model' },
  { key:'comp',   name:'Computers & monitors', sub:'Hours each is on',           icon:'comp',   max:12, hours:true, source:'model' },
  { key:'washer', name:'Washing machine',      sub:'Front-loader, 6 kg',         icon:'washer', max:2,  loads:true, stars:true, source:'addon' },
  { key:'misc',   name:'Everything else',      sub:'Geyser, kettle, lights, iron', icon:'misc', level:true, source:'addon' }
];
const SERIES = ['ac','fridge','tv','fan','comp','washer','misc'];
const NAMES = { ac:'Air conditioning', fridge:'Refrigerator', tv:'Television', fan:'Fans', comp:'Computers & monitors', washer:'Washing machine', misc:'Everything else' };

const PRESETS = {
  typical:   { label:'Typical home',   desc:'Dataset-like usage, 1 AC',
    s:{ ac:{count:1,hours:8,star:3,ton:1.5}, fan:{count:1,hours:14}, fridge:{count:1,hours:22,star:3}, tv:{count:1,hours:12}, comp:{count:3,hours:6}, washer:{count:1,loads:5,star:3}, misc:1 } },
  small:     { label:'Small flat',     desc:'No AC, light use',
    s:{ ac:{count:0,hours:6,star:3,ton:1}, fan:{count:2,hours:8}, fridge:{count:1,hours:22,star:3}, tv:{count:1,hours:4}, comp:{count:2,hours:5}, washer:{count:1,loads:3,star:3}, misc:0 } },
  large:     { label:'Large home',     desc:'3 ACs, heavy use',
    s:{ ac:{count:3,hours:8,star:3,ton:1.5}, fan:{count:4,hours:10}, fridge:{count:2,hours:22,star:3}, tv:{count:2,hours:8}, comp:{count:6,hours:8}, washer:{count:1,loads:7,star:3}, misc:2 } },
  efficient: { label:'Efficient home', desc:'5★ appliances, careful use',
    s:{ ac:{count:1,hours:6,star:5,ton:1.5}, fan:{count:3,hours:6}, fridge:{count:1,hours:22,star:5}, tv:{count:1,hours:3}, comp:{count:2,hours:4}, washer:{count:1,loads:4,star:5}, misc:0 } }
};

const clone = (o) => JSON.parse(JSON.stringify(o));
const sum = (o) => Object.values(o).reduce((a,b)=>a+b,0);

function predict(s){
  const acMult = ISEER[3] / ISEER[s.ac.star];
  const fridgeMult = FRIDGE_KWH_YR[s.fridge.star] / FRIDGE_KWH_YR[3];
  const x = {
    ac: s.ac.count * s.ac.hours / BASE_HOURS.ac,
    fan: s.fan.count * s.fan.hours,
    fridge: s.fridge.count * s.fridge.hours,
    tv: s.tv.count * s.tv.hours,
    comp: s.comp.count * s.comp.hours / BASE_HOURS.comp
  };
  const washer = s.washer.count * s.washer.loads * WEEKS_PER_MONTH * WASHER_KWH_PER_KG[s.washer.star] * WASHER_LOAD_KG;
  const misc = MISC_BASE * MISC_LEVELS[s.misc].mult;
  const ml = {
    ac: x.ac * MODEL.ac * acMult,
    fridge: x.fridge * MODEL.fridge * fridgeMult,
    tv: x.tv * MODEL.tv,
    fan: x.fan * MODEL.fan,
    comp: x.comp * MODEL.monitor,
    washer, misc
  };
  const offset = MODEL.intercept + s.month * MODEL.month;
  const raw = ml.ac + ml.fan + ml.fridge + ml.tv + ml.comp + offset;
  const core = Math.max(raw, 0); // can go negative for tiny homes because of the intercept
  const total = core + washer + misc;

  const acKw = s.ac.ton * PHYS.kwPerTon * PHYS.acLoad / ISEER[s.ac.star];
  const ph = {
    ac: s.ac.count * s.ac.hours * acKw * PHYS.days,
    fridge: s.fridge.count * s.fridge.hours * (FRIDGE_KWH_YR[s.fridge.star] / 8760) * PHYS.days,
    tv: s.tv.count * s.tv.hours * PHYS.tvW / 1000 * PHYS.days,
    fan: s.fan.count * s.fan.hours * PHYS.fanW / 1000 * PHYS.days,
    comp: s.comp.count * s.comp.hours * PHYS.compW / 1000 * PHYS.days,
    washer, misc
  };

  const adjusted = {
    ac: s.ac.count > 0 && (s.ac.hours !== BASE_HOURS.ac || s.ac.star !== 3),
    fridge: s.fridge.count > 0 && s.fridge.star !== 3,
    comp: s.comp.count > 0 && s.comp.hours !== BASE_HOURS.comp
  };
  const outside = {};
  Object.keys(TRAIN_RANGE).forEach(k => {
    const v = k === 'ac' ? s.ac.count : x[k];
    const [lo, hi] = TRAIN_RANGE[k];
    const present = k === 'ac' ? s.ac.count > 0 : s[k].count > 0;
    outside[k] = present && (v < lo || v > hi);
  });
  return { x, ml, offset, raw, core, clamped: raw < 0, total, ph, physTotal: sum(ph), adjusted, outside };
}

function bill(units, t){
  if (t.mode === 'flat') return units * t.rate;
  let cost = 0, prev = 0;
  for (const slab of t.slabs){
    const top = Math.max(prev, slab.upTo == null ? Infinity : slab.upTo);
    if (units <= prev) break;
    const inSlab = Math.min(units, top) - prev;
    if (inSlab > 0) cost += inSlab * slab.rate;
    prev = top;
  }
  return cost;
}

function band(total){
  if (total < BANDS.low) return { cls:'low', label:'Low use', icon:'i-check' };
  if (total < BANDS.high) return { cls:'mid', label:'Moderate use', icon:'i-dot' };
  return { cls:'high', label:'High use', icon:'i-up' };
}

// each tip changes the inputs and we just run predict() again to see the difference
const RECS = [
  { id:'ac-hour', app:'ac', when:s=>s.ac.count>0 && s.ac.hours>0,
    title:()=>'Run the AC one hour less each day',
    body:s=>`Your ${s.ac.count>1? s.ac.count+' ACs run':'AC runs'} ${s.ac.hours} hours a day. A sleep timer and a 24–26 °C setting make the cut easy to keep.`,
    apply:s=>{ s.ac.hours -= 1; } },
  { id:'ac-star', app:'ac', when:s=>s.ac.count>0 && s.ac.star<5,
    title:()=>'Choose a 5★ AC at replacement',
    body:s=>`Yours is ${s.ac.star}★. A higher ISEER gives the same cooling for less power, and AC is usually the biggest load in the house.`,
    apply:s=>{ s.ac.star = 5; } },
  { id:'fridge-star', app:'fridge', when:s=>s.fridge.count>0 && s.fridge.star<5,
    title:()=>'Choose a 5★ fridge at replacement',
    body:s=>`Yours is ${s.fridge.star}★. A fridge runs all year, so its rating matters more than its price tag suggests.`,
    apply:s=>{ s.fridge.star = 5; } },
  { id:'fan-hour', app:'fan', when:s=>s.fan.count>0 && s.fan.hours>0,
    title:()=>'Switch fans off in empty rooms',
    body:s=>`One hour less a day for each of your ${s.fan.count} fan${s.fan.count>1?'s':''}. BLDC fans use far less power if you are replacing one.`,
    apply:s=>{ s.fan.hours -= 1; } },
  { id:'tv-hour', app:'tv', when:s=>s.tv.count>0 && s.tv.hours>0,
    title:()=>'Cut TV time by an hour a day',
    body:s=>`${s.tv.count>1? s.tv.count+' TVs are':'The TV is'} on ${s.tv.hours} hours a day. Turning it off at the wall also removes standby draw.`,
    apply:s=>{ s.tv.hours -= 1; } },
  { id:'comp-hour', app:'comp', when:s=>s.comp.count>0 && s.comp.hours>0,
    title:()=>'Shut down computers when idle',
    body:s=>`One hour less a day across your ${s.comp.count} computer${s.comp.count>1?'s and monitors':' or monitor'}. Sleep settings do this automatically.`,
    apply:s=>{ s.comp.hours -= 1; } },
  { id:'wash-load', app:'washer', when:s=>s.washer.count>0 && s.washer.loads>0,
    title:()=>'Wash full loads, one fewer a week',
    body:s=>`You run ${s.washer.loads} loads a week. Combining half loads saves a cycle without leaving clothes unwashed.`,
    apply:s=>{ s.washer.loads -= 1; } },
  { id:'wash-star', app:'washer', when:s=>s.washer.count>0 && s.washer.loads>0 && s.washer.star<5,
    title:()=>'Choose a 5★ washing machine at replacement',
    body:s=>`Yours is ${s.washer.star}★. Savings depend on how often you wash, so this ranks low for light users.`,
    apply:s=>{ s.washer.star = 5; } },
  { id:'misc-down', app:'misc', when:s=>s.misc>0,
    title:()=>'Shorter geyser runs and LED lights',
    body:s=>`Your other appliances are set to ${MISC_LEVELS[s.misc].label.toLowerCase()} use. Heating water is the largest part of this, so a timer on the geyser does most of the work.`,
    apply:s=>{ s.misc -= 1; } }
];

function evaluateRecs(s, rankBy){
  const base = predict(s);
  const baseBill = bill(base.total, s.tariff);
  const list = [];
  RECS.forEach(r => {
    if (!r.when(s)) return;
    const m = clone(s); r.apply(m);
    const p = predict(m);
    const model = base.total - p.total;
    const phys = base.physTotal - p.physTotal;
    const units = rankBy === 'model' ? model : phys;
    if (units < 0.5) return;
    const rupees = rankBy === 'model' ? baseBill - bill(p.total, s.tariff) : unitsToRupees(phys, base.total, s.tariff);
    list.push({ r, model, phys, units, rupees, title:r.title(s), body:r.body(s) });
  });
  list.sort((a,b)=> b.units - a.units);
  return list;
}
function unitsToRupees(units, total, t){
  return bill(total, t) - bill(Math.max(total - units, 0), t);
}

const STORE_KEY = 'wattwise.v2';
const DEFAULT_SLABS = [ {upTo:100, rate:4.0}, {upTo:200, rate:6.0}, {upTo:400, rate:7.5}, {upTo:null, rate:9.0} ];
function freshState(){
  return Object.assign(clone(PRESETS.typical.s), {
    month: new Date().getMonth() + 1,
    tariff: { mode:'flat', rate:8.4, slabs: clone(DEFAULT_SLABS) },
    cov: 1, rankBy: 'phys', showAll: false
  });
}
let state = freshState();
try {
  const saved = JSON.parse(localStorage.getItem(STORE_KEY) || 'null');
  if (saved && saved.ac && saved.tariff) state = Object.assign(freshState(), saved, { showAll:false });
} catch(e){}
function save(){ try { localStorage.setItem(STORE_KEY, JSON.stringify(state)); } catch(e){} }

const $ = (id) => document.getElementById(id);
const fmt = (n) => Math.round(n).toLocaleString('en-IN');
const rupees = (n) => '₹' + Math.round(n).toLocaleString('en-IN');
const svg = (id, cls) => `<svg${cls?` class="${cls}"`:''} aria-hidden="true"><use href="#${id}"/></svg>`;
const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
const sentence = (str) => str.charAt(0).toUpperCase() + str.slice(1);

const rowRefs = {};
function stepper(id, label){
  return `<div class="stepper" role="group" aria-label="${label}">
    <button type="button" class="step" id="${id}-dec" aria-label="Fewer">${svg('i-minus')}</button>
    <output class="step-val" id="${id}-val">0</output>
    <button type="button" class="step" id="${id}-inc" aria-label="More">${svg('i-plus')}</button>
  </div>`;
}
function starsHtml(id){
  let h = `<div class="ctl"><div class="ctl-head"><span id="${id}-stars-label">BEE star rating</span></div><div class="stars" role="radiogroup" aria-labelledby="${id}-stars-label" id="${id}-stars">`;
  for (let i=1;i<=5;i++) h += `<button type="button" class="star" role="radio" data-v="${i}" id="${id}-star-${i}" aria-label="${i} star${i>1?'s':''}">${svg('i-star')}</button>`;
  return h + `<span class="stars-cap" id="${id}-stars-cap"></span></div></div>`;
}
function buildInputs(){
  const host = $('app-rows');
  APPS.forEach(a => {
    const row = document.createElement('div');
    row.className = 'app-row';
    row.id = `row-${a.key}`;
    const srcChip = a.source === 'addon'
      ? `<span class="chip" data-tip="Not in the training data. Estimated from BEE figures and typical usage.">Add-on</span>`
      : `<span class="chip" id="${a.key}-src" data-tip="Uses the learned regression coefficient.">Model</span>`;
    let right = '';
    if (a.level){
      right = `<div class="seg" role="radiogroup" aria-label="How much you use them" id="misc-seg">${MISC_LEVELS.map((l,i)=>`<button type="button" role="radio" data-v="${i}" id="misc-${i}">${l.label}</button>`).join('')}</div>`;
    } else {
      right = stepper(a.key, `Number of ${a.name.toLowerCase()}`);
    }
    let ctls = '';
    if (a.hours){
      ctls += `<div class="ctl"><div class="ctl-head"><label for="${a.key}-hours">Hours per day${a.key==='fridge'?' plugged in':''}</label><output id="${a.key}-hours-out" for="${a.key}-hours"></output></div><input type="range" id="${a.key}-hours" min="0" max="24" step="1"></div>`;
    }
    if (a.loads){
      ctls += `<div class="ctl"><div class="ctl-head"><span>Loads per week</span></div>${stepper(a.key+'-loads','Loads per week')}</div>`;
    }
    if (a.stars) ctls += starsHtml(a.key);
    if (a.ton){
      ctls += `<div class="ctl" style="grid-column:1/-1"><div class="ctl-head"><span id="ac-ton-label">Size</span><span class="hint">Used by the physics check only</span></div>
        <div class="seg" role="radiogroup" aria-labelledby="ac-ton-label" id="ac-ton">${[1,1.5,2].map(t=>`<button type="button" role="radio" data-v="${t}" id="ac-ton-${String(t).replace('.','-')}">${t} ton</button>`).join('')}</div></div>`;
    }
    row.innerHTML = `
      <div class="app-top${a.level ? ' has-seg' : ''}">
        <div class="app-icon">${svg('i-'+a.icon)}<i style="background:var(--s-${a.key})"></i></div>
        <div style="min-width:0">
          <div class="app-name">${a.name}</div>
          <div class="app-sub"><span>${a.sub}</span>${srcChip}<span class="chip warn" id="${a.key}-range" hidden data-tip="This input is outside what the model saw in training, so its estimate is an extrapolation.">${svg('i-warn')}Outside training range</span></div>
        </div>
        ${right}
      </div>
      ${ctls ? `<div class="app-ctls${[a.hours,a.loads,a.stars].filter(Boolean).length > 1 ? '' : ' single'}" id="${a.key}-ctls">${ctls}</div>` : ''}`;
    host.appendChild(row);
    rowRefs[a.key] = row;
  });

  const wireStep = (id, get, set, min, max) => {
    $(id+'-dec').addEventListener('click', ()=>{ set(Math.max(min, get()-1)); update(); });
    $(id+'-inc').addEventListener('click', ()=>{ set(Math.min(max, get()+1)); update(); });
  };
  APPS.forEach(a => {
    if (a.level) return;
    wireStep(a.key, ()=>state[a.key].count, v=>state[a.key].count=v, 0, a.max);
    if (a.hours) $(a.key+'-hours').addEventListener('input', e=>{ state[a.key].hours = +e.target.value; update(); });
    if (a.loads) wireStep(a.key+'-loads', ()=>state[a.key].loads, v=>state[a.key].loads=v, 0, 14);
    if (a.stars) $(a.key+'-stars').addEventListener('click', e=>{ const b=e.target.closest('.star'); if(!b) return; state[a.key].star=+b.dataset.v; update(); });
  });
  $('ac-ton').addEventListener('click', e=>{ const b=e.target.closest('button'); if(!b) return; state.ac.ton=+b.dataset.v; update(); });
  $('misc-seg').addEventListener('click', e=>{ const b=e.target.closest('button'); if(!b) return; state.misc=+b.dataset.v; update(); });

  $('month-seg').innerHTML = MONTHS.map((m,i)=>`<button type="button" role="radio" data-v="${i+1}" id="month-${i+1}" aria-label="${m}">${m.slice(0,3)}</button>`).join('');
  $('month-seg').addEventListener('click', e=>{ const b=e.target.closest('button'); if(!b) return; state.month=+b.dataset.v; update(); });

  $('tariff-mode').addEventListener('click', e=>{ const b=e.target.closest('button'); if(!b) return; state.tariff.mode=b.dataset.mode; update(); });
  $('tariff-rate').addEventListener('input', e=>{ state.tariff.rate=+e.target.value; update(); });
  $('slab-body').innerHTML = state.tariff.slabs.map((s,i)=>`<tr>
      <td>${s.upTo==null ? `<span class="inf">Above ${state.tariff.slabs[i-1].upTo}</span>` : `<input type="number" min="1" step="1" id="slab-${i}-to" aria-label="Slab ${i+1} upper limit in units">`}</td>
      <td><input type="number" min="0" step="0.05" id="slab-${i}-rate" aria-label="Slab ${i+1} rate in rupees per unit"></td></tr>`).join('');
  $('slab-body').addEventListener('input', e=>{
    const m = e.target.id.match(/^slab-(\d)-(to|rate)$/); if(!m) return;
    const i=+m[1], v=parseFloat(e.target.value);
    if (!isFinite(v) || v < 0) return;
    if (m[2]==='to') state.tariff.slabs[i].upTo = Math.round(v); else state.tariff.slabs[i].rate = v;
    const last = state.tariff.slabs.length-1;
    const inf = $('slab-body').querySelector('.inf'); if (inf) inf.textContent = 'Above ' + state.tariff.slabs[last-1].upTo;
    update();
  });

  $('presets').innerHTML = Object.entries(PRESETS).map(([k,p])=>`<button type="button" class="preset" data-k="${k}" id="preset-${k}" aria-pressed="false"><strong>${p.label}</strong><span>${p.desc}</span></button>`).join('');
  $('presets').addEventListener('click', e=>{
    const b=e.target.closest('.preset'); if(!b) return;
    Object.assign(state, clone(PRESETS[b.dataset.k].s));
    update();
  });

  $('rank-seg').addEventListener('click', e=>{ const b=e.target.closest('button'); if(!b) return; state.rankBy=b.dataset.rank; update(); });
  $('cov-seg').addEventListener('click', e=>{ const b=e.target.closest('button'); if(!b) return; state.cov=+b.dataset.cov; update(); });
  $('more-btn').addEventListener('click', ()=>{ state.showAll=!state.showAll; update(); });
  $('apply-top').addEventListener('click', ()=>{
    const top = evaluateRecs(state, state.rankBy).slice(0,3);
    if (!top.length) return;
    const before = clone(state);
    top.forEach(t => t.r.apply(state));
    update();
    showToast(`Applied ${top.length} suggestion${top.length>1?'s':''}.`, before);
  });
  $('rec-grid').addEventListener('click', e=>{
    const b=e.target.closest('[data-apply]'); if(!b) return;
    const r = RECS.find(x=>x.id===b.dataset.apply);
    const before = clone(state);
    const title = r.title(state);
    r.apply(state); update();
    showToast(`Applied: ${title}.`, before);
  });
}

function setRadio(container, attr, value){
  container.querySelectorAll('[role="radio"]').forEach(b=>{
    const on = String(b.dataset[attr]) === String(value);
    b.setAttribute('aria-checked', on ? 'true' : 'false');
    b.tabIndex = on ? 0 : -1;
  });
}
function setRange(el, v){
  el.value = v;
  const pct = (v - el.min) / (el.max - el.min) * 100;
  el.style.setProperty('--pct', pct + '%');
}

function syncInputs(r){
  APPS.forEach(a=>{
    const row = rowRefs[a.key];
    if (a.level){ setRadio($('misc-seg'), 'v', state.misc); return; }
    const st = state[a.key];
    $(a.key+'-val').textContent = st.count;
    $(a.key+'-dec').disabled = st.count <= 0;
    $(a.key+'-inc').disabled = st.count >= a.max;
    row.classList.toggle('is-off', st.count === 0);
    const ctls = $(a.key+'-ctls'); if (ctls) ctls.hidden = st.count === 0;
    if (a.hours){ setRange($(a.key+'-hours'), st.hours); $(a.key+'-hours-out').textContent = st.hours + ' h'; }
    if (a.loads){ $(a.key+'-loads-val').textContent = st.loads; $(a.key+'-loads-dec').disabled = st.loads<=0; $(a.key+'-loads-inc').disabled = st.loads>=14; }
    if (a.stars){
      $(a.key+'-stars').querySelectorAll('.star').forEach(b=>{
        const v=+b.dataset.v; b.classList.toggle('on', v<=st.star);
        b.setAttribute('aria-checked', v===st.star?'true':'false'); b.tabIndex = v===st.star?0:-1;
      });
      $(a.key+'-stars-cap').textContent = st.star + ' star';
    }
    const rangeChip = $(a.key+'-range');
    if (rangeChip) rangeChip.hidden = !r.outside[a.key];
    const src = $(a.key+'-src');
    if (src){
      const adj = r.adjusted[a.key];
      src.textContent = adj ? 'Model, adjusted' : 'Model';
      src.dataset.tip = adj
        ? (a.key==='ac' ? 'Learned coefficient, scaled for your hours and star rating using BEE efficiency data.'
          : a.key==='fridge' ? 'Learned coefficient, scaled for your star rating using BEE consumption data.'
          : 'Learned coefficient, scaled for your hours per day.')
        : 'Uses the learned regression coefficient.';
    }
  });
  setRadio($('ac-ton'), 'v', state.ac.ton);
  setRadio($('month-seg'), 'v', state.month);
  $('month-out').textContent = MONTHS[state.month-1];
  setRadio($('tariff-mode'), 'mode', state.tariff.mode);
  $('flat-ctl').hidden = state.tariff.mode !== 'flat';
  $('slab-ctl').hidden = state.tariff.mode !== 'slabs';
  setRange($('tariff-rate'), state.tariff.rate);
  $('tariff-rate-out').textContent = '₹' + state.tariff.rate.toFixed(1);
  state.tariff.slabs.forEach((s,i)=>{
    const to=$(`slab-${i}-to`), rt=$(`slab-${i}-rate`);
    if (to && document.activeElement!==to) to.value = s.upTo;
    if (rt && document.activeElement!==rt) rt.value = s.rate;
  });
  setRadio($('rank-seg'), 'rank', state.rankBy);
  setRadio($('cov-seg'), 'cov', state.cov);
  const presetKeys = ['ac','fan','fridge','tv','comp','washer','misc'];
  Object.entries(PRESETS).forEach(([k,p])=>{
    const match = presetKeys.every(key => JSON.stringify(p.s[key]) === JSON.stringify(state[key]));
    $('preset-'+k).setAttribute('aria-pressed', match ? 'true' : 'false');
  });
}

let shownTotal = null;
function tweenNumber(el, to){
  if (reduced || shownTotal === null){ el.textContent = fmt(to); shownTotal = to; return; }
  const from = shownTotal, start = performance.now(), dur = 380;
  shownTotal = to;
  const tick = (now)=>{
    const t = Math.min(1, (now-start)/dur), e = 1 - Math.pow(1-t, 3);
    el.textContent = fmt(from + (to-from)*e);
    if (t < 1 && shownTotal === to) requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}

function renderMeter(r){
  const total = r.total;
  tweenNumber($('big-num'), total);
  $('meter-eyebrow').textContent = 'Predicted use · ' + MONTHS[state.month-1];
  const lo = Math.max(0, total - MODEL_STATS.mae), hi = total + MODEL_STATS.mae;
  $('range-line').innerHTML = `Likely <b>${fmt(lo)}–${fmt(hi)}</b> units. The model's typical error is ±${MODEL_STATS.mae}.`;
  const b = band(total);
  const pill = $('band-pill'); pill.className = 'pill ' + b.cls; pill.innerHTML = svg(b.icon) + b.label;

  const pos = (v) => Math.min(Math.max(v / BANDS.max, 0), 1) * 100;
  $('z1').style.flex = `${BANDS.low} 0 0`;
  $('z2').style.flex = `${BANDS.high-BANDS.low} 0 0`;
  $('z3').style.flex = `${BANDS.max-BANDS.high} 0 0`;
  $('scale-marker').style.left = pos(total) + '%';
  $('scale-avg').style.left = pos(MODEL_STATS.datasetAvg) + '%';
  $('scale-labels').innerHTML = `<span style="left:0">0</span><span style="left:${pos(BANDS.low)}%">${BANDS.low}</span><span style="left:${pos(BANDS.high)}%">${BANDS.high}</span><span style="left:100%">${fmt(BANDS.max)}+</span>`;

  const cost = bill(total, state.tariff);
  $('s-bill').textContent = rupees(cost);
  $('s-bill-note').textContent = state.tariff.mode === 'flat' ? `at ₹${state.tariff.rate.toFixed(1)} per unit` : 'using your slabs';
  $('s-day').textContent = (total/30).toFixed(1);
  $('s-co2').textContent = fmt(total * GRID_CO2) + ' kg';
  const diff = (total - MODEL_STATS.datasetAvg) / MODEL_STATS.datasetAvg * 100;
  const avgEl = $('s-avg');
  avgEl.textContent = (diff >= 0 ? '+' : '−') + Math.abs(Math.round(diff)) + '%';
  avgEl.className = 'stat-value ' + (diff > 10 ? 'delta-up' : diff < -10 ? 'delta-down' : '');

  const pd = (r.physTotal - total) / Math.max(total,1) * 100;
  const dir = Math.abs(pd) < 5 ? 'close to the model' : `${Math.abs(Math.round(pd))}% ${pd < 0 ? 'lower' : 'higher'} than the model`;
  $('cc-text').innerHTML = `<b>Physics check: ${fmt(r.physTotal)} units</b><br>${sentence(dir)}.`;

  const parts = SERIES.map(k => ({ k, v: r.ml[k] })).filter(p => p.v > 0.5);
  const partSum = parts.reduce((a,p)=>a+p.v, 0) || 1;
  $('stack').innerHTML = parts.map(p => `<span style="flex-grow:${p.v}; background:var(--s-${p.k})" data-tip="${NAMES[p.k]}: ${fmt(p.v)} units (${Math.round(p.v/partSum*100)}%)"></span>`).join('');
  const sorted = parts.slice().sort((a,b)=>b.v-a.v);
  $('bd-list').innerHTML = sorted.map(p => {
    const isAdd = p.k === 'washer' || p.k === 'misc';
    return `<li class="bd-item"><span class="bd-dot" style="background:var(--s-${p.k})"></span>
      <span class="bd-name">${NAMES[p.k]}<span class="chip">${isAdd ? 'Add-on' : (r.adjusted[p.k] ? 'Model, adjusted' : 'Model')}</span></span>
      <span class="bd-val">${fmt(p.v)}</span><span class="bd-pct">${Math.round(p.v/partSum*100)}%</span></li>`;
  }).join('') || `<li class="bd-item"><span></span><span class="bd-name" style="color:var(--muted)">Add an appliance to see the breakdown.</span><span></span><span></span></li>`;
  let note = `The model also applies a baseline offset of ${r.offset < 0 ? '−' : '+'}${fmt(Math.abs(r.offset))} units (its intercept plus the ${MONTHS[state.month-1]} term). It adjusts the learned appliances only, so the shares above add to more than the total.`;
  if (r.clamped) note += ' With these inputs the learned part fell below zero, so it was floored at 0.';
  $('bd-note').textContent = note;

  $('dock-num').textContent = fmt(total);
  $('dock-bill').textContent = rupees(cost) + ' a month · ' + b.label.toLowerCase();
}

function niceStep(max, target){
  const raw = max / target, pow = Math.pow(10, Math.floor(Math.log10(raw))), n = raw / pow;
  return (n <= 1 ? 1 : n <= 2 ? 2 : n <= 5 ? 5 : 10) * pow;
}
function renderCompare(r){
  $('t-model').textContent = fmt(r.total);
  $('t-phys').textContent = fmt(r.physTotal);
  const keys = ['ac','fridge','tv','fan','comp'];
  const maxV = Math.max(10, ...keys.map(k=>Math.max(r.ml[k], r.ph[k])));
  const step = niceStep(maxV, 4), top = Math.ceil(maxV/step)*step;
  const pct = v => v/top*100;
  const ticks = []; for (let t=0; t<=top+1e-9; t+=step) ticks.push(t);
  const grid = `<div class="cmp-grid" aria-hidden="true">${ticks.slice(1).map(t=>`<i style="left:${pct(t)}%"></i>`).join('')}</div>`;
  $('cmp').innerHTML = grid + keys.map(k => `<div class="cmp-row">
      <span class="cmp-name">${NAMES[k]}</span>
      <div class="cmp-bars">
        <div class="cmp-bar"><span style="width:${pct(r.ml[k])}%; background:var(--c-model)" data-tip="Model: ${fmt(r.ml[k])} units"></span><em>${fmt(r.ml[k])}</em></div>
        <div class="cmp-bar"><span style="width:${pct(r.ph[k])}%; background:var(--c-phys)" data-tip="Physics: ${fmt(r.ph[k])} units"></span><em>${fmt(r.ph[k])}</em></div>
      </div></div>`).join('');
  $('cmp-axis').innerHTML = ticks.map((t,i)=>`<span style="left:${pct(t)}%;${i===ticks.length-1?'transform:translateX(-100%)':''}">${fmt(t)}</span>`).join('');

  let worst = null;
  keys.forEach(k=>{ const g = Math.abs(r.ml[k]-r.ph[k]); if (r.ml[k]+r.ph[k] > 1 && (!worst || g > worst.g)) worst = { k, g }; });
  $('gap-callout').innerHTML = worst
    ? `For your home, the largest disagreement is <strong>${NAMES[worst.k].toLowerCase()}</strong>: the model assigns ${fmt(r.ml[worst.k])} units, physics expects ${fmt(r.ph[worst.k])}.`
    : 'Add some appliances to compare the two estimates.';
}

function renderRecs(){
  const list = evaluateRecs(state, state.rankBy);
  const top = list.slice(0,3);
  if (top.length){
    const m = clone(state); top.forEach(t=>t.r.apply(m));
    const now = predict(state), after = predict(m);
    const units = state.rankBy === 'model' ? now.total - after.total : now.physTotal - after.physTotal;
    const money = state.rankBy === 'model' ? bill(now.total, state.tariff) - bill(after.total, state.tariff) : unitsToRupees(units, now.total, state.tariff);
    $('save-summary').innerHTML = `Do the top three and save about <b>${fmt(units)} units</b>, or <b>${rupees(money)} a month</b> (${rupees(money*12)} a year), by the ${state.rankBy === 'model' ? 'model' : 'physics'} estimate.`;
    $('apply-top').hidden = false;
  } else {
    $('save-summary').textContent = 'Nothing left to trim with these inputs.';
    $('apply-top').hidden = true;
  }
  const shown = state.showAll ? list : list.slice(0,4);
  const altLabel = state.rankBy === 'model' ? 'Physics' : 'Model';
  $('rec-grid').innerHTML = shown.length ? shown.map((x,i)=>`<article class="rec">
      <div class="app-icon">${svg('i-'+APPS.find(a=>a.key===x.r.app).icon)}<i style="background:var(--s-${x.r.app})"></i></div>
      <div style="min-width:0">
        <span class="rank">#${i+1}</span>
        <h3>${x.title}</h3>
        <p>${x.body}</p>
        <div class="rec-foot">
          <div class="rec-save">
            <span class="money">${rupees(x.rupees)}<span style="font-size:13px;font-weight:600">/mo</span></span>
            <span class="units">${fmt(x.units)} units</span>
            <span class="alt">${altLabel}: ${fmt(state.rankBy==='model'? x.phys : x.model)} units</span>
          </div>
          <button class="btn ghost" type="button" data-apply="${x.r.id}" id="apply-${x.r.id}">Apply</button>
        </div>
      </div></article>`).join('') : `<div class="empty" style="grid-column:1/-1">No savings to suggest for these inputs.</div>`;
  $('more-btn').hidden = list.length <= 4;
  $('more-btn').textContent = state.showAll ? 'Show fewer' : `Show all ${list.length}`;
}

function renderSolar(r){
  const covered = r.total * state.cov;
  const kw = covered / (SOLAR.unitsPerKwDay * 30);
  $('sol-kw').innerHTML = (Math.round(kw*10)/10).toFixed(1) + '<small>kW</small>';
  $('sol-gen').textContent = `makes about ${fmt(covered)} units a month`;
  $('sol-area').innerHTML = fmt(kw * SOLAR.m2PerKw) + '<small>m²</small>';
  $('sol-save').textContent = rupees(bill(r.total, state.tariff) - bill(r.total - covered, state.tariff));
  $('sol-co2').innerHTML = (covered * 12 * GRID_CO2 / 1000).toFixed(1) + '<small>t</small>';
}

function renderModelCard(){
  const phys3 = { acKw: 1.5*PHYS.kwPerTon*PHYS.acLoad/ISEER[3], fridgeW: FRIDGE_KWH_YR[3]/8760*1000 };
  const rows = [
    { k:'Air conditioners', c:MODEL.ac, per:'unit (at 8 h/day)', implied: MODEL.ac/(BASE_HOURS.ac*30)*1000, typical: phys3.acKw*1000, tnote:'1.5 ton, 3★' },
    { k:'Fan hours', c:MODEL.fan, per:'hour per day', implied: MODEL.fan/30*1000, typical: PHYS.fanW, tnote:'ceiling fan' },
    { k:'Fridge hours', c:MODEL.fridge, per:'hour per day', implied: MODEL.fridge/30*1000, typical: phys3.fridgeW, tnote:'3★ average' },
    { k:'TV hours', c:MODEL.tv, per:'hour per day', implied: MODEL.tv/30*1000, typical: PHYS.tvW, tnote:'43-inch LED' },
    { k:'Monitors', c:MODEL.monitor, per:'unit (at 6 h/day)', implied: MODEL.monitor/(BASE_HOURS.comp*30)*1000, typical: PHYS.compW, tnote:'laptop or monitor' },
  ];
  const w = (v)=> v >= 1000 ? (v/1000).toFixed(2).replace(/0$/,'') + ' kW' : fmt(v) + ' W';
  let html = rows.map(r=>{
    const ratio = r.implied / r.typical;
    const ok = ratio > 0.67 && ratio < 1.5;
    const label = ok ? 'close' : ratio >= 1 ? `${ratio.toFixed(1)}× too high` : `${(1/ratio).toFixed(1)}× too low`;
    return `<tr><td class="k">${r.k}</td><td class="n">${r.c >= 0 ? '+' : ''}${r.c.toFixed(3)}</td><td>${r.per}</td><td class="n">${w(r.implied)}</td><td><span class="num">${w(r.typical)}</span> <span class="hint">${r.tnote}</span></td><td><span class="ratio${ok?' ok':''}">${label}</span></td></tr>`;
  }).join('');
  html += `<tr><td class="k">Month</td><td class="n">+${MODEL.month.toFixed(3)}</td><td>month number</td><td colspan="3">December gets +${(12*MODEL.month).toFixed(1)} units, January +${MODEL.month.toFixed(2)}.</td></tr>`;
  html += `<tr><td class="k">Intercept</td><td class="n">${MODEL.intercept.toFixed(3)}</td><td>constant</td><td colspan="3">A negative baseline the model offsets against the appliance terms.</td></tr>`;
  $('coef-body').innerHTML = html;

  const A = [
    ['AC efficiency by star (ISEER)', '3.65 / 4.05 / 4.65 / 5.0 / 5.6', 'Representative BEE band values for 1★ to 5★. BEE revises the bands every few years, so check the ISEER printed on your label.'],
    ['Hours behind the AC and monitor weights', '8 h and 6 h per day', 'Assumed. The dataset recorded these as counts, so the hours sliders scale relative to these values.'],
    ['Fridge energy by star', '486 / 389 / 311 / 249 / 199 units a year', 'BEE figures for 1★ to 3★. 4★ and 5★ extend the same 20% step between stars.'],
    ['Washing machine energy', '0.17 / 0.15 / 0.125 / 0.11 / 0.095 units per kg per cycle, 6 kg load', 'BEE front-loader bands for 1★ to 3★. 4★ and 5★ are extrapolated.'],
    ['Everything else', '51 units a month at typical use; ×0.6 light, ×1.6 heavy', 'Geyser 2 kW for 30 min, kettle 1.5 kW for 6 min, five 10 W LEDs for 6 h, iron 1 kW for 15 min, every day.'],
    ['Physics power draws', 'Fan 75 W, TV 80 W, computer 60 W; AC = tons × 3.517 kW × 0.9 ÷ ISEER', 'Typical rated values. The 0.9 factor allows for the compressor cycling.'],
    ['Grid emissions', '0.710 kg CO₂ per unit', 'Central Electricity Authority, CO₂ Baseline Database v21.0, FY 2024-25 weighted average.'],
    ['Rooftop solar', '4 units per kW per day; 10 m² per kW', 'Common planning figures for Indian rooftops. Output varies by location and season.'],
    ['Usage bands', 'Low under 430, high from 650 units', 'Set around the dataset average of 515 units per month.'],
    ['Training ranges', 'AC 0–3, fan-hours 13–23, fridge-hours 17–23, TV-hours 3–22, monitors 1–12', 'Approximate. Used only to flag extrapolation.']
  ];
  $('assume-body').innerHTML = A.map(a=>`<tr><td class="k">${a[0]}</td><td>${a[1]}</td><td>${a[2]}</td></tr>`).join('');
}

let saveTimer = null;
function update(){
  const r = predict(state);
  syncInputs(r);
  renderMeter(r);
  renderCompare(r);
  renderRecs();
  renderSolar(r);
  clearTimeout(saveTimer); saveTimer = setTimeout(save, 250);
}

const root = document.documentElement;
let savedTheme = null;
try { savedTheme = localStorage.getItem('wattwise.theme'); } catch(e){}
root.dataset.theme = savedTheme || (matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light');
$('theme-toggle').addEventListener('click', ()=>{
  const next = root.dataset.theme === 'dark' ? 'light' : 'dark';
  root.dataset.theme = next;
  try { localStorage.setItem('wattwise.theme', next); } catch(e){}
});

const tip = $('tip');
document.addEventListener('pointerover', e=>{
  const t = e.target.closest('[data-tip]');
  if (!t){ tip.classList.remove('show'); return; }
  tip.textContent = t.dataset.tip; tip.classList.add('show');
});
document.addEventListener('pointermove', e=>{
  if (!tip.classList.contains('show')) return;
  const w = tip.offsetWidth, h = tip.offsetHeight;
  let x = e.clientX + 14, y = e.clientY - h - 12;
  if (x + w > innerWidth - 8) x = e.clientX - w - 14;
  if (y < 8) y = e.clientY + 18;
  tip.style.left = x + 'px'; tip.style.top = y + 'px';
});
document.addEventListener('pointerout', e=>{ if (!e.relatedTarget || !e.relatedTarget.closest || !e.relatedTarget.closest('[data-tip]')) tip.classList.remove('show'); });

let undoState = null, toastTimer = null;
function showToast(msg, before){
  undoState = before;
  $('toast-msg').textContent = msg;
  $('toast').classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(()=>$('toast').classList.remove('show'), 6000);
}
$('toast-undo').addEventListener('click', ()=>{
  if (undoState){ state = Object.assign(undoState, { showAll: state.showAll }); undoState = null; update(); }
  $('toast').classList.remove('show');
});

if ('IntersectionObserver' in window){
  const dock = $('dock');
  let meterVisible = false, pastTop = false;
  const sync = ()=> dock.classList.toggle('away', meterVisible || !pastTop);
  new IntersectionObserver(es=>{ meterVisible = es[0].isIntersecting; sync(); }, { threshold:0.15 }).observe($('meter'));
  new IntersectionObserver(es=>{ pastTop = !es[0].isIntersecting; sync(); }).observe(document.querySelector('.hero'));
}

buildInputs();
renderModelCard();
update();
