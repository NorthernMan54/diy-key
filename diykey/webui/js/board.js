// SPDX-License-Identifier: AGPL-3.0-or-later
// Drawing the Features page.
import {envErrors} from "./apply.js";
import {BACKENDS, BLANK_OK, LANGS, helpOf, isServer, labelOf, langName, lowerFirst, rowById, rowKeys, rowMods, rowOn, rowSettings, rowShared, rowSlots, rows, sentence, serverRow, uploadKinds} from "./board-data.js";
import {camIds, cameras, camsHTML} from "./cameras.js";
import {cloud, cloudHTML, cloudLine, cloudMenu, cloudModelName, cloudProblem, svcHTML, svcNow} from "./cloud.js";
import {EP, EP_PH} from "./data.js";
import {DEVS, devChoice, devName, devSlots, rowDev, rowDevIds} from "./devices.js";
import {matches, refOf} from "./lookup.js";
import {render} from "./main.js";
import {STEPS, expOf, jobName, jobState} from "./model-files.js";
import {base, canDelete, exportersFor, keyOfKind, niceName, rowOfJob, serverModels, slotItems, slotMissing, slotName, slotNow} from "./models.js";
import {keepFocus} from "./render.js";
import {S} from "./state.js";
import {coreState, curBool, curVal, items, jobs, modelsObj, saved, servers, shown} from "./status.js";
import {libWritable} from "./system.js";
import {$, $$, arr, esc, finite, firstLine, fmtB, hostOf, isObj, pathSet, plural} from "./util.js";

// ---------- drawing the board ----------
export function fieldHTML(s) {
  const id = "f-" + s.key, key = esc(s.key), a = ' id="' + id + '" data-fk="' + id + '" data-k="' + key + '"', help = helpOf(s);
  let v = curVal(s.key), ctl, wide = false, extra = "";
  if (s.kind === "csv" && cameras()) return '<div class="f wide" data-f="' + key + '"><b>' + esc(labelOf(s)) + '</b><span></span>' + (help ? '<small>' + esc(help) + '</small>' : "") + camsHTML(s.key, camIds(curVal(s.key)), "Cameras") + '<small class="err" data-err="' + key + '" hidden></small></div>';
  if (s.kind === "bool") ctl = '<input class="sw" type="checkbox" role="switch"' + a + (curBool(s.key) ? " checked" : "") + '>';
  else if (s.kind === "select" || s.key === "DIYKEY_STT_LANGUAGE") {
    const lang = s.key === "DIYKEY_STT_LANGUAGE", list = lang ? [""].concat(LANGS) : arr(s.choices).slice(), backend = s.enableOf && s.enableOf.enable.kind === "backend";
    if (v === "" && !lang) v = String(s.default ?? "");
    if (!list.includes(v)) list.unshift(v);
    const opts = list.map((c) => [c, lang ? (c ? langName(c) : "Detect") : backend ? BACKENDS[c] || c : c + (s.unit === "x" ? "×" : "")]);
    if (lang) opts.sort((x, y) => x[0] === "" ? -1 : y[0] === "" ? 1 : x[1].localeCompare(y[1]));
    ctl = '<select' + a + '>' + opts.map(([c, t]) => '<option value="' + esc(c) + '"' + (c === v ? " selected" : "") + '>' + esc(t) + '</option>').join("") + '</select>';
  } else if (s.kind === "int" || s.kind === "float") {
    ctl = '<input class="txt" type="number"' + a + ' value="' + esc(shown(s)) + '" step="' + (s.kind === "float" && s.max != null && s.max <= 1 ? "0.05" : s.kind === "float" ? "any" : "1") + '"' +
      (s.min != null ? ' min="' + esc(s.min) + '"' : "") + (s.max != null ? ' max="' + esc(s.max) + '"' : "") + (BLANK_OK.has(s.key) ? ' placeholder="never"' : "") + '>';
  } else {
    wide = true;
    const ph = s.secret ? (s.key in S.edits ? (S.edits[s.key] === null ? "Will be removed" : "New key entered") : s.set ? "Saved. Type to replace it" : "None") : EP_PH[s.key] || s.placeholder || "";
    ctl = '<input class="txt" type="' + (s.secret ? "password" : "text") + '"' + a + ' value="' + (s.secret ? "" : esc(v)) + '" placeholder="' + esc(ph) + '" autocomplete="off" spellcheck="false">';
    if (s.secret && s.set && !(s.key in S.edits)) extra = '<button type="button" class="link" data-fk="rm-' + key + '" data-rmkey="' + key + '">Remove the key</button>';
    const p = S.probe[s.key];
    if (p) extra = '<small class="probe ' + p.cls + '" role="status">' + esc(p.t) + '</small>';
  }
  return '<div class="f' + (wide ? " wide" : "") + '" data-f="' + key + '"><label for="' + id + '">' + esc(labelOf(s)) + '</label>' + ctl + (help && !S.probe[s.key] ? '<small>' + esc(help) + '</small>' : "") + extra +
    '<small class="err" data-err="' + key + '" hidden></small></div>';
}
export function optHTML(s, it, sel) {
  const list = slotItems(s), n = niceName(it, list);
  const sub = [it.location === "library" ? "Library" : it.location === "server" ? "Server" : "Built in", it.recommended && it.location !== "server" ? "Recommended" : "", it.note || "", it.check_error ? "Didn't pass its check" : ""].filter(Boolean).join(" · ");
  return pickHTML(s.key, refOf(it), sel, n, finite(it.size_bytes) ? fmtB(it.size_bytes) : "", sub, it.name !== n ? it.name : "") +
    (canDelete(it) ? '<button type="button" class="del" data-fk="x-' + esc(it.id) + '" data-del="' + esc(it.id) + '" aria-label="Delete ' + esc(n) + '">Delete</button>' : "") + '</div>';
}
export const pickHTML = (key, v, sel, name, size, sub, title) => '<div class="opt"><button type="button" class="pick" data-fk="p-' + esc(key + "|" + v) + '" data-pick="' + esc(key + "|" + v) + '" aria-pressed="' + !!sel + '"' + (title ? ' title="' + esc(title) + '"' : "") +
  '><span class="tick" aria-hidden="true">' + (sel ? "✓" : "") + '</span><span>' + esc(name) + '</span><em>' + esc(size) + '</em>' + (sub ? '<small>' + esc(sub) + '</small>' : "") + '</button>';
export function menuHTML(r) {
  if (r.id === "vlm" && svcNow()) return '<div class="menu" id="menu-vlm" role="group" aria-label="AI Summary models">' + cloudMenu(svcNow()) + '</div>';
  const shared = rowShared(r);
  const parts = rowSlots(r).map((s) => {
    const srv = isServer(s.m), now = slotNow(s), host = srv ? hostOf(curVal(EP[s.m.id].url)) : "";
    let h = '<h4>' + esc(srv ? "On the server" : s.label) + '</h4>';
    if (srv) {
      const list = serverModels(s.m), err = (servers()[s.m.id] || {}).error;
      h += list.map((n) => pickHTML(s.key, n, now.name === n, n, "", "", "") + '</div>').join("");
      if (now.name && !list.includes(now.name)) h += pickHTML(s.key, now.name, true, now.name, "", list.length ? "Not in the server's list" : "", "") + '</div>';
      if (!list.length) h += '<p class="mnote">' + esc(!host ? "Enter the server's address in Settings first." : err ? "The server didn't list its models: " + err : "The server hasn't listed its models.") + '</p>';
    } else {
      h += slotItems(s).map((it) => optHTML(s, it, now.item === it && !now.off)).join("");
      if (now.name && !now.item) h += pickHTML(s.key, now.name, true, base(now.name), "", slotMissing(s) ? "The file is missing" : "Your own path", now.name) + '</div>';
      h += exportersFor(s).map((e) => '<div class="opt"><button type="button" class="pick" data-fk="g-' + esc(e.id) + '" data-get="' + esc(s.key + "|" + e.id) + '"><span class="tick"></span><span>' + esc(niceName({name: e.name}, [])) + '</span><em>' +
        (finite(e.approx_bytes) ? fmtB(e.approx_bytes) : "") + '</em><small>' + esc(["Download", e.licence || "", e.cpu_time ? "converting takes " + e.cpu_time : ""].filter(Boolean).join(" · ")) + '</small>' +
        (e.needs_ack ? '<small class="ack">' + esc("Picking it accepts the licence: " + (e.ack_text || e.licence || "")) + '</small>' : "") + '</button></div>').join("");
      if (s.none) h += pickHTML(s.key, s.none[1], !!now.none, s.none[0], "", "", "") + '</div>';
      if (s.note && !slotItems(s).length) h += '<p class="mnote">' + esc(s.note) + '</p>';
    }
    return h;
  });
  const up = uploadKinds(r), ss = rowSlots(r), srv = serverRow(r);
  const own = !S.own ? '<button type="button" class="up" data-fk="o-' + r.id + '" data-ownopen="' + r.id + '">' + (srv ? "Type another name" : "Use a path on the key") + '</button>' :
    '<div class="own">' + ss.map((s) => '<label>' + esc(ss.length > 1 ? s.label : srv ? "Model name on the server" : "Path on the key") + '<input class="txt" type="text" data-fk="own-' + s.key + '" data-own="' + s.key + '" value="' + esc(pathSet(curVal(s.key)) ? curVal(s.key) : "") + '"' + (srv ? "" : ' placeholder="/path/on/the/key"') + ' spellcheck="false"></label>').join("") + '</div>';
  return '<div class="menu" id="menu-' + r.id + '" role="group" aria-label="' + esc(r.n) + ' models">' +
    (shared ? '<p class="mnote">' + esc(shared.note || "") + '</p>' : "") +
    parts.join("") + (up.length ? libWritable() ? '<button type="button" class="up" data-fk="u-' + r.id + '" data-up="' + r.id + '">Upload a model file</button>' :
    '<p class="mnote">' + (modelsObj() ? "The library folder is read-only here, so models can't be added or deleted." : "This key has no model library.") + '</p>' : "") + own + '</div>';
}
export function loadsHTML(r) {
  const out = [], u = S.up;
  if (u && u.row === r.id) out.push('<div class="ld"><span>' + esc((u.checking ? "Checking " : "Uploading ") + u.name) + '</span><button type="button" class="link" data-fk="upx" data-upx>Cancel</button><div class="prog"><b data-upbar style="width:' + u.pct + '%"></b></div></div>');
  for (const j of jobs().filter((x) => active(x) && rowOfJob(x) === r)) {
    const p = Math.round(100 * (finite(j.progress) ? j.progress : 0)), word = j.cancel_requested ? "Cancelling" : jobState(j) === "queued" ? "Waiting to download" : STEPS[j.step] || "Downloading";
    out.push('<div class="ld"><span>' + esc(word + " " + jobName(j)) + '</span>' + (j.cancel_requested ? "" : '<button type="button" class="link" data-fk="jx-' + esc(j.id) + '" data-jcancel="' + esc(j.id) + '">Cancel</button>') + '<div class="prog"><b style="width:' + p + '%"></b></div></div>');
  }
  return out.join("");
}
export const active = (j) => ["queued", "running"].includes(jobState(j));
export function problemsOf(r) {
  if (!rowOn(r, saved)) return [];
  const out = [], c = r.id === "vlm" ? cloudProblem() : null;
  if (c) out.push(c);
  for (const m of rowMods(r)) {
    if (isObj(m.problem)) out.push(m.problem);
    else if (m.problem === undefined && m.fail_reason) out.push({text: r.n + " isn't working: " + sentence(firstLine(m.fail_reason)), fix: null});
  }
  return out;
}
export function failedJobs(r) {
  const seen = new Set();
  return jobs().filter((j) => {
    if (rowOfJob(j) !== r || seen.has(j.exporter)) return false;
    seen.add(j.exporter);
    return jobState(j) === "failed" && !S.dismissed.has(j.id);
  });
}
export function fixLabel(fix) {
  const vals = Object.values(fix.values), it = vals.length === 1 && items().find((i) => i.location !== "server" && matches(i, vals[0]));
  return it ? "Use " + niceName(it, slotItems({kind: it.kind})) : fix.label || "Fix it";
}
export function notesHTML(r) {
  const line = (cls, text, btns) => '<div class="prob ' + cls + '"><p>' + text + '</p>' + (btns ? '<div class="pbtns">' + btns + '</div>' : "") + '</div>';
  const out = [];
  if (rowOn(r, curVal)) problemsOf(r).forEach((p, i) => {
    const vals = isObj(p.fix) && isObj(p.fix.values) ? p.fix.values : null, keys = vals ? Object.keys(vals) : [];
    if (keys.some((k) => k in S.edits || k in S.applying)) out.push(line("ok", "This should work once the key restarts.", ""));
    else if (p.cloud !== undefined) out.push(line(p.level === "warn" ? "wait" : "", esc(p.text), p.cloud ? '<button type="button" class="fix" data-fk="cfix" data-cfix="' + p.cloud + '">' + esc(p.label) + '</button>' : ""));
    else out.push(line(p.level === "warn" ? "wait" : "", esc(p.text), vals ? '<button type="button" class="fix" data-fk="fix-' + r.id + i + '" data-fix="' + r.id + "|" + i + '">' + esc(fixLabel(p.fix)) + '</button>' : ""));
  });
  const msg = S.rowMsg[r.id];
  if (msg) out.push(line("", esc(msg.text), (msg.file ? uploadKinds(r).map((s) => '<button type="button" class="fix" data-fk="as-' + s.key + '" data-upas="' + r.id + "|" + s.kind + '">' + esc(s.label) + '</button>').join("") : "") + '<button type="button" class="quiet" data-fk="md-' + r.id + '" data-msgx="' + r.id + '">Dismiss</button>'));
  for (const j of jobs().filter((x) => active(x) && x.hint && rowOfJob(x) === r)) out.push(line("wait", esc(j.hint), ""));
  for (const j of failedJobs(r)) out.push(line("", esc(jobName(j) + " couldn't be added: " + lowerFirst(sentence(firstLine(j.error) || "the conversion failed"))),
    (exportersFor({kind: j.kind || expOf(j).kind}).some((e) => e.id === j.exporter) ? '<button type="button" class="fix" data-fk="jr-' + esc(j.id) + '" data-get="' + esc(keyOfKind(j.kind || expOf(j).kind) + "|" + j.exporter) + '">Try again</button>' : "") +
    '<button type="button" class="quiet" data-fk="jd-' + esc(j.id) + '" data-jdis="' + esc(j.id) + '">Dismiss</button>'));
  return out.join("");
}
export function devHTML(r) {
  if (r.id === "vlm" && cloud()) return svcHTML();
  const shared = rowShared(r);
  if (shared && (shared.active || shared.waiting)) {
    return '<div class="srv">' + esc(shared.label || "Shared inference") + '<br>' + esc(shared.detail || "") + '</div>';
  }
  if (serverRow(r)) { const h = hostOf(curVal(EP[rowMods(r)[0].id].url)); return '<div class="srv">' + (h ? "Runs on its server<br>" + esc(h) : "No server set") + '</div>'; }
  if (rowMods(r).some((m) => EP[m.id])) return '<div class="srv">Runs in the key</div>';
  const fell = (problemsOf(r).find((p) => p.runs_on) || {}).runs_on;
  const ids = rowDevIds(r);
  const fallback = shared && shared.fallback ? '<div class="srv">Local fallback<br>Shared inference unavailable</div>' : "";
  return fallback + '<div class="dev" role="group" aria-label="' + esc(r.n) + ' runs on">' + devSlots().map((id) => {
    if (!ids.includes(id)) {
      const why = rowDev(r, id).why || DEVS[id] + " is not available";
      return '<span class="dev-gap" title="' + esc(why) + '" aria-label="' + esc(why) + '" role="img">–</span>';
    }
    const d = rowDev(r, id), fk = ' data-fk="d-' + r.id + id + '"';
    return d.why ? '<button type="button" class="no"' + fk + ' data-why="' + esc(sentence(d.why)) + '" title="' + esc(sentence(d.why)) + '" aria-label="Why not ' + DEVS[id] + '?">–</button>' :
      d.fixed ? '<button type="button" class="fixed" aria-pressed="true" disabled title="Runs on the CPU only">' + DEVS[id] + '</button>' :
      '<button type="button"' + fk + ' data-dev="' + r.id + "|" + id + '" aria-pressed="' + !!d.on + '"' + (d.on && fell && fell !== id ? ' class="fell" title="Chosen, but it runs on the ' + esc(devName(r, fell)) + '"' : ' title="' + esc((devChoice(r, id) || {}).detail || "") + '"') + '>' + esc(devName(r, id)) + '</button>';
  }).join("") + '</div>';
}
export function rowHTML(r) {
  const on = rowOn(r, curVal), ss = rowSlots(r), names = ss.map((s) => slotNow(s).none || s.kind === "ram-tags" ? "" : slotName(s)).filter(Boolean), isOpen = S.open.has(r.id), set = rowSettings(r), m = S.menu === r.id;
  const shared = rowShared(r), svc = r.id === "vlm" ? svcNow() : "", none = ss.length ? "No model set" : "Built in";
  if (svc) names.splice(0, names.length, cloudModelName(svc));
  const shownNames = shared ? [shared.label || "Shared inference"] : names;
  return '<article class="fr' + (on ? "" : " off") + '" data-row="' + r.id + '" id="row-' + r.id + '"><div class="fmain">' +
    '<input class="sw" type="checkbox" role="switch" data-fk="sw-' + r.id + '" data-on="' + r.id + '" aria-label="' + esc(r.n) + '"' + (on ? " checked" : "") + '>' +
    '<div class="nm"><h3>' + esc(r.n) + '<span class="dirty" title="Changed, not applied yet" hidden></span></h3><p>' + esc(r.w) + '</p></div>' +
    '<div class="mcell">' + (ss.length ? '<button type="button" class="mbtn' + (!shared && ss.some(slotMissing) ? " miss" : "") + '" data-fk="m-' + r.id + '" data-menu="' + r.id + '" aria-expanded="' + m + '"' + (shared ? ' title="' + esc(shared.note || "") + '"' : "") + ' aria-label="' + esc(r.n + " model: " + (shownNames.join(" + ") || none)) + '"><span>' + esc(shownNames.join(" + ") || none) + '</span><i aria-hidden="true">▼</i></button>' : "") + (m ? menuHTML(r) : "") + loadsHTML(r) + '</div>' +
    '<div class="dcell">' + devHTML(r) + '</div>' +
    '<div class="scell">' + (set.length ? '<button type="button" class="sbtn" data-fk="s-' + r.id + '" data-set="' + r.id + '" aria-expanded="' + isOpen + '" aria-label="' + esc(r.n) + ' settings">Settings <i aria-hidden="true">' + (isOpen ? "▲" : "▼") + '</i></button>' : "") + '</div></div>' +
    (r.id === "vlm" ? cloudLine() : "") + notesHTML(r) + (isOpen && set.length ? '<div class="set">' + (r.id === "vlm" ? cloudHTML() : "") + set.map(fieldHTML).join("") + '</div>' : "") + '</article>';
}
export function renderFeatures() {
  renderDevHead();
  let g = "";
  const html = rows().map((r) => (r.g !== g ? '<h2 class="grp">' + esc(g = r.g) + '</h2>' : "") + rowHTML(r)).join("") || '<p class="grp">This key sent no feature list.</p>';
  if (html !== S.boardHTML) {
    S.boardHTML = html;
    const old = $("#rows .menu"), top = old ? old.scrollTop : 0;
    const typed = $$("#rows [data-cf]").filter((x) => x.value !== x.defaultValue).map((x) => [x.dataset.cf, x.value]);
    keepFocus(() => { $("#rows").innerHTML = html; });
    for (const [f, v] of typed) { const x = $('#rows [data-cf="' + f + '"]'); if (x) x.value = v; }
    const now = $("#rows .menu");
    if (now) now.scrollTop = top;
  }
  const un = items().filter(canDelete);
  const disk = un.length ? '<h2>Models nothing uses</h2><ul>' + un.map((it) => '<li>' + esc(niceName(it, un)) + ' <span>' + fmtB(it.size_bytes) + '</span><button type="button" data-fk="dx-' + esc(it.id) + '" data-del="' + esc(it.id) + '" aria-label="Delete ' + esc(niceName(it, un)) + '">Delete</button></li>').join("") + '</ul>' : "";
  if (S.diskHTML !== disk) { S.diskHTML = disk; keepFocus(() => { $("#disk").innerHTML = disk; }); }
  marks();
}
function renderDevHead() {
  const head = $("#dev-head");
  if (!head) return;
  const html = devSlots().map((id) =>
    '<button type="button" data-all="' + id + '" title="Move every feature to the ' + DEVS[id] + '">' + DEVS[id] + '</button>').join("");
  if (head.innerHTML !== html) head.innerHTML = html;
}
export const fixes = (r) => problemsOf(r).filter((p) => p.level !== "warn");
// Rows that need the owner: a real problem or a failed model download. Notes (it still works) don't count.
export function badRows() { return rows().filter((r) => fixes(r).length || failedJobs(r).length); }
// What changes without redrawing a row, so a field keeps its cursor and a click its target.
export function marks() {
  const ed = new Set(Object.keys(S.edits)), errs = envErrors();
  for (const r of rows()) { const d = $("#row-" + r.id + " .dirty"); if (d) d.hidden = !rowKeys(r).some((k) => ed.has(k)); }
  for (const el of $$("[data-f]")) el.classList.toggle("ch", ed.has(el.dataset.f));
  for (const el of $$("[data-err]")) {
    const x = errs.find((e) => e[0] === el.dataset.err); el.hidden = !x; el.textContent = x ? x[1] : "";
    const f = el.closest(".f"); if (f) f.classList.toggle("bad", !!x);
  }
  const bad = badRows().length, all = rows(), on = all.filter((r) => rowOn(r, curVal)).length;
  const queued = jobs().filter((j) => jobState(j) === "queued").length;
  const head = coreState() !== "running" ? '<span class="bad">The key isn\'t reporting.</span> ' : bad ? '<span class="bad">' + bad + (bad > 1 ? " need" : " needs") + ' a fix.</span> ' :
    S.busy ? "Restarting the key. " : queued ? plural(queued, "download") + " waiting. " : "";
  const sum = !S.status ? "" : head + on + " of " + all.length + " on.";
  if ($("#sum").innerHTML !== sum) $("#sum").innerHTML = sum;
}
export function showMenu() {
  const m = $("#rows .menu");
  if (m) m.scrollIntoView({block: "nearest"});
}
export function closeMenu(focus) {
  const id = S.menu;
  S.menu = null; S.own = "";
  render();
  if (focus && id) { const b = $('[data-menu="' + id + '"]'); if (b) b.focus({preventScroll: true}); }
}
export function goFeature(id) {
  const r = rowById(id);
  if (!r) return;
  if (rowSettings(r).length) S.open.add(r.id);
  render();
  requestAnimationFrame(() => {
    const el = $("#row-" + r.id);
    if (!el) return;
    el.scrollIntoView({block: "start"});
    const b = el.querySelector(".fix,.sbtn,.mbtn");
    if (b) b.focus({preventScroll: true});
  });
}
