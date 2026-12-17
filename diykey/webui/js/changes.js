// SPDX-License-Identifier: AGPL-3.0-or-later
// Changing a setting: edits waiting for the apply bar.
import {bar, schedulePreview} from "./apply.js";
import {showMenu} from "./board.js";
import {BACKENDS, labelOf, langName, rowMods, rowOn, rowSettings, rowSlots, rows} from "./board-data.js";
import {camName} from "./cameras.js";
import {svcNow, svcRow} from "./cloud.js";
import {EP} from "./data.js";
import {curDev, devName} from "./devices.js";
import {refOf, setEdit} from "./lookup.js";
import {render} from "./main.js";
import {probe} from "./model-files.js";
import {candidate, lastPick, slotName} from "./models.js";
import {toast} from "./render.js";
import {S, WAIT} from "./state.js";
import {curVal, saved, spec, st, target} from "./status.js";
import {openUnlock} from "./unlock.js";
import {$, arr, boolOf, isObj, isOff, pathSet} from "./util.js";

// ---------- changing things ----------
export const auto = () => isObj(st().apply) && st().apply.auto === true && target().env_writable !== false;
export const writable = () => !!target().env_writable;
export function changed() {
  S.left = WAIT; S.hold = false; S.refused = ""; S.result = null;
  schedulePreview();
  render();
  if (Object.keys(S.edits).length && writable() && !S.token && !$("#unlock").open) {
    openUnlock("Unlock", () => { S.left = WAIT; const p = S.probeLater; S.probeLater = null; if (p) probe(p); bar(); }, "", () => { S.hold = true; bar(); });
  }
}
export function setOn(r, val) {
  const want = {}, need = [];
  for (const m of rowMods(r)) {
    const e = m.enable || {}, k = e.key;
    if (!k) continue;
    if (e.kind === "flag") want[k] = val ? "1" : "0";
    else if (e.kind === "path") {
      if (!val) { if (pathSet(saved(k))) lastPick.set(k, saved(k)); want[k] = "0"; }
      else if (!pathSet(curVal(k))) {
        const s = rowSlots(r).find((x) => x.key === k), c = pathSet(saved(k)) ? saved(k) : s ? refOf(candidate(s)) : "";
        if (c) want[k] = c; else need.push(k);
      }
    } else if (e.kind === "backend") {
      const on = arr(e.choices).filter((c) => !isOff(c));
      if (!val) { if (!isOff(saved(k))) lastPick.set(k, saved(k)); want[k] = "off"; }
      else want[k] = on.includes(saved(k)) ? saved(k) : on.includes(lastPick.get(k)) ? lastPick.get(k) : on.includes("openai") ? "openai" : on[0];
      if (val && m.id === "vlm" && want[k] === "openai" && on.includes("cloud") && svcNow() && svcRow(svcNow()).connected && !curVal(EP.vlm.url)) want[k] = "cloud";
    }
  }
  if (val) for (const s of rowSlots(r)) {
    if (!s.required || pathSet(curVal(s.key))) continue;
    const c = refOf(candidate(s));
    if (c) want[s.key] = c; else need.push(s.key);
  }
  if (need.length) { S.menu = r.id; S.boardHTML = ""; render(); showMenu(); toast(r.n + " needs a model first. Download or upload one here."); return; }
  for (const [k, v] of Object.entries(want)) setEdit(k, v);
  const url = rowMods(r).filter((m) => EP[m.id] && val && curVal(m.enable.key) === "openai" && !curVal(EP[m.id].url)).map((m) => EP[m.id].url)[0];
  if (url) S.open.add(r.id);
  changed();
  if (url) { const el = document.getElementById("f-" + url); if (el && !$("#unlock").open) el.focus(); toast(r.n + " needs the address of its server."); }
}
// One entry per thing the user did: a device can be two settings, a switch two features.
export function changes() {
  const left = new Set(Object.keys(S.edits)), out = [];
  const take = (keys, text) => { const ks = keys.filter((k) => left.has(k)); if (ks.length) { ks.forEach((k) => left.delete(k)); out.push({keys: ks, text: text()}); } };
  for (const r of rows()) {
    const ms = rowMods(r), on = rowOn(r, curVal);
    if (on !== rowOn(r, saved)) take(ms.map((m) => (m.enable || {}).key), () => r.n + (on ? " on" : " off"));
    take(ms.flatMap((m) => m.device ? arr(m.device.keys) : []), () => r.n + " to " + (devName(r, ms.filter((m) => m.device).map(curDev)[0]) || "another device"));
    for (const s of rowSlots(r)) take([s.key], () => r.n + ": " + (pathSet(curVal(s.key)) || s.none ? slotName(s) : "no " + s.label.toLowerCase()));
    for (const s of rowSettings(r)) take([s.key], () => labelOf(s) + ": " + valueText(s));
  }
  for (const k of [...left]) take([k], () => spec(k) ? labelOf(spec(k)) + ": " + valueText(spec(k)) : k);
  return out;
}
export function valueText(s) {
  const v = S.edits[s.key];
  if (s.secret) return v === null ? "removed" : "changed";
  if (s.kind === "bool") return boolOf(v, s.default) ? "on" : "off";
  if (s.kind === "csv") return String(v || "").split(",").filter(Boolean).map(camName).join(", ") || "none";
  if (s.key === "DIYKEY_STT_LANGUAGE") return v ? langName(v) : "detect";
  if (s.enableOf && s.enableOf.enable.kind === "backend") return BACKENDS[v] || v;
  return v === "" ? "empty" : v;
}
