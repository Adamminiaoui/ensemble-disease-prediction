// A health check: steps, answers, call to the model, result.
import { organ } from './organ.js';

const $ = s => document.querySelector(s);
const lab = $('.lab'), form = $('#form'), steps = [...document.querySelectorAll('.step')], questions = [...document.querySelectorAll('.q')];
const texts = JSON.parse($('#texts').textContent), smooth = matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth';
const OFFLINE = 'We can’t reach the server. Check that it is running, then try again.';
let step = 0, model = { fill() {} };
organ($('#stage'), lab.dataset.organ).then(o => { model = o; level(); }).catch(console.error);

// ---------------------------------------------------------------- Answers
const number = text => /^[-−]?\d+([.,]\d+)?$/.test(text.trim()) ? Number(text.trim().replace(',', '.').replace('−', '-')) : NaN;
const isNumber = q => q.classList.contains('num');
const checked = q => q.querySelector('input:checked');

function read(q) {
  if (isNumber(q)) return q.querySelector('input').value.trim() === '' ? null : number(q.querySelector('input').value);
  return checked(q) ? JSON.parse(checked(q).dataset.value) : null;
}
function write(q, value) {
  if (isNumber(q)) q.querySelector('input').value = value === null ? '' : +Number(value).toFixed(2);
  else q.querySelectorAll('input').forEach(i => { i.checked = value !== null && JSON.parse(i.dataset.value) === value; });
  show(q, '');
}
function problem(q) {
  const value = read(q);
  if (value === null && 'optional' in q.dataset) return '';
  if (value === null) return isNumber(q) ? 'Please enter a number.' : 'Please choose one.';
  if (!isNumber(q)) return '';
  if (Number.isNaN(value)) return 'Please enter a number, for example 12.5.';
  if (q.dataset.col.toLowerCase() === 'age' && +q.dataset.min > 1 && value > 0 && value < +q.dataset.min) return `This check is for people aged ${q.dataset.min} or older.`;
  return value < +q.dataset.min || value > +q.dataset.max ? 'This doesn’t look right. Check the value and its unit.' : '';
}
function show(q, text) {
  q.querySelector('.err').textContent = text;
  q.classList.toggle('bad', !!text);
  if (isNumber(q)) q.querySelector('input').setAttribute('aria-invalid', !!text);
}
// The usual maximum heart rate follows the age: 85 to 100% of (220 - age)
function heartRange() {
  const note = document.querySelector('[data-col="max heart rate"] small'), age = questions.find(q => q.dataset.col === 'age');
  if (note && !problem(age)) { const top = 220 - read(age); note.textContent = `Usual at this age: ${Math.round(top * .85)} to ${Math.round(top)}`; }
}
function level() {
  heartRange();
  model.fill(questions.filter(q => !problem(q)).length / questions.length);
}

// ---------------------------------------------------------------- Steps
function go(i, focus = true) {
  step = i;
  steps.forEach((s, k) => { s.hidden = k !== i; });
  $('.intro').classList.toggle('short', i > 0);
  $('#bar').value = i + 1;
  $('#step-name').textContent = `Step ${i + 1} of ${steps.length}`;
  $('#back').hidden = i === 0;
  $('#next').textContent = i === steps.length - 1 ? 'See my result' : 'Continue';
  if (!focus) return;
  steps[i].querySelector('h2').focus({ preventScroll: true });
  scrollTo({ top: 0, behavior: smooth });
}
function checkStep() {
  const bad = [...steps[step].querySelectorAll('.q')].filter(q => { show(q, problem(q)); return problem(q); });
  if (bad.length) { bad[0].querySelector('input').focus({ preventScroll: true }); bad[0].scrollIntoView({ block: 'center', behavior: smooth }); }
  return !bad.length;
}
form.addEventListener('input', e => {
  const q = e.target.closest('.q');
  if (!q) return;
  if (q.classList.contains('bad') && !problem(q)) show(q, '');
  level();
});
form.addEventListener('focusout', e => { const q = e.target.closest('.num'); if (q && read(q) !== null) show(q, problem(q)); });
$('#back').addEventListener('click', () => go(step - 1));
document.querySelectorAll('.absent').forEach(b => b.addEventListener('click', () => {
  [...b.closest('.step').querySelectorAll('.q')].filter(q => read(q) === null).forEach(q => write(q, 0));
  level();
}));

// ---------------------------------------------------------------- Send
form.addEventListener('submit', async e => {
  e.preventDefault();
  if (!checkStep()) return;
  if (step < steps.length - 1) { go(step + 1); return; }
  $('#next').disabled = true;
  $('#send-error').textContent = '';
  try {
    const body = JSON.stringify(Object.fromEntries(questions.map(q => [q.dataset.col, read(q)])));
    const data = await (await fetch(`/api/predict/${lab.dataset.slug}`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body })).json();
    if (data.errors) {
      questions.forEach(q => show(q, data.errors[q.dataset.col] ?? ''));
      go(steps.indexOf(questions.find(q => data.errors[q.dataset.col]).closest('.step')));
    } else render(data);
  } catch (error) { console.error(error); $('#send-error').textContent = OFFLINE; }
  $('#next').disabled = false;
});

// ---------------------------------------------------------------- Result
const make = (tag, text = '', className = '') => Object.assign(document.createElement(tag), { textContent: text, className });
function row(label, small, value, part, className = '') {
  const li = make('li', '', className), name = make('span', label), track = make('b'), bar = make('i');
  if (small) name.append(make('small', small));
  bar.style.width = `${Math.max(1, part)}%`;
  track.append(bar);
  li.append(name, track, make('em', value));
  return li;
}

function render(r) {
  const match = texts.match, name = ['low', 'medium', 'high'][r.level];
  $('#answer').textContent = match ? `The closest match is ${r.ranking[0].name}.` : { low: texts.no, medium: texts.some, high: texts.yes }[name];
  $('#advice').textContent = match || name === 'high' ? texts.advice : name === 'medium' ? texts.ask : 'This is a good sign for your health, but it only looks at one disease and can miss something. If you have symptoms or a doubt, see a doctor.';
  $('#advice').className = match ? 'lead' : `advice ${name}`;
  $('#outside').hidden = !r.outside.length;
  $('#outside').textContent = `The model never saw a value like yours for ${r.outside.map(x => `“${x}”`).join(', ')}, so take this result with extra care.`;
  $('#gauge').hidden = match;
  $('#gauge').className = `gauge ${name}`;
  if (!match) $('#level').textContent = ['Low', 'Medium', 'High'][r.level];
  $('#ranking').hidden = !match;
  if (match) $('#ranking ol').replaceChildren(...r.ranking.map((x, i) => row(x.name, '', `${x.score}%`, x.score, i ? 'quiet' : '')));

  if (match) {
    const top = Math.max(1, ...r.reasons.map(x => Math.abs(x.effect)));
    const reasons = r.reasons.map(x => row(x.label, x.value, (x.effect > 0 ? '+' : '−') + Math.abs(x.effect), 100 * Math.abs(x.effect) / top, x.effect > 0 ? 'up' : 'quiet'));
    $('#why').replaceChildren(...(reasons.length ? reasons : [make('li', 'No single answer changed the result. They all point the same way.', 'none')]));
  } else {
    const care = r.attention.map(x => {
      const li = make('li', '', 'care'), name = make('span', x.label);
      name.append(make('small', x.usual ? `${x.value} · ${x.usual}` : x.value));
      li.append(name, make('em', x.tag));
      return li;
    });
    $('#order').hidden = !care.length;
    $('#why').replaceChildren(...(care.length ? care : [make('li', r.level ? 'No single value stands out. The result comes from all your answers together.' : 'Nothing unusual in your answers.', 'none')]));
  }
  $('#recap').replaceChildren(...questions.flatMap(q => [make('dt', q.querySelector('legend, label').textContent),
    make('dd', read(q) === null ? 'Not given' : isNumber(q) ? `${q.querySelector('input').value} ${q.querySelector('.field span').textContent}` : checked(q).nextElementSibling.textContent)]));

  $('#date').textContent = new Date().toLocaleDateString('en-GB', { day: 'numeric', month: 'long', year: 'numeric' });
  form.hidden = true;
  $('#result').hidden = false;
  model.fill(match ? 1 : r.score / 100);
  scrollTo({ top: 0 });
  $('#answer').focus({ preventScroll: true });
}

function edit() {
  form.hidden = false;
  $('#result').hidden = true;
  level();
  go(0);
}
$('#edit').addEventListener('click', edit);
$('#restart').addEventListener('click', () => { questions.forEach(q => write(q, null)); edit(); });
$('#print').addEventListener('click', () => { $('.answers').open = true; print(); });
go(0, false);
