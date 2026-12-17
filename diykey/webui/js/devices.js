// SPDX-License-Identifier: AGPL-3.0-or-later
// CPU, GPU and NPU choices.
import {rowMods, rows, sentence, serverRow} from "./board-data.js";
import {changed} from "./changes.js";
import {setEdit} from "./lookup.js";
import {toast} from "./render.js";
import {S} from "./state.js";
import {curVal, saved} from "./status.js";
import {arr, isObj} from "./util.js";

// ---------- devices ----------
export const savedDev = (m) => arr(m.device.keys).some((k) => k in S.applying) ? devMatch(m, saved) : m.device.current;
export const rawDev = (m) => devMatch(m, (k) => (m.device.values || {})[k] ?? "");
export function devMatch(m, get) {
  const c = arr(m.device.choices).find((x) => arr(m.device.keys).every((k) => String((x.env || {})[k] ?? "").toUpperCase() === String(get(k) ?? "").trim().toUpperCase()));
  return c ? c.id : "";
}
export const curDev = (m) => arr(m.device.keys).some((k) => k in S.edits) ? devMatch(m, curVal) : savedDev(m);
export const DEVS = {cpu: "CPU", gpu: "GPU", npu: "NPU", coreml: "Core ML", mlprogram: "Low memory"};
// On a Mac the default choice can be the GPU or Core ML, so the key's own label wins.
export function devChoice(r, id) {
  for (const m of rowMods(r)) {
    const c = arr(m.device && m.device.choices).find((x) => x.id === id);
    if (c) return c;
  }
  return null;
}
export const devName = (r, id) => (devChoice(r, id) || {}).label || DEVS[id];
export function rowDev(r, id) {
  const ms = rowMods(r), name = r.n;
  if (!ms.some((m) => m.device)) return id === "cpu" ? {on: true, fixed: true} : {why: name + " runs on the CPU only"};
  for (const m of ms) {
    const d = m.device || {}, c = arr(d.choices).find((x) => x.id === id);
    if (c && c.available !== false) continue;
    const own = devName(r, "cpu");
    if (!c && own !== DEVS.cpu) return {why: name + " uses the " + own + " on this Mac, and there is nothing else to choose"};
    return {why: (isObj(d.missing) && d.missing[id]) || (c && c.why) || name + " runs on the CPU " + (arr(d.choices).some((x) => x.id === "coreml") ? "here" : "only")};
  }
  return {on: ms.every((m) => curDev(m) === id)};
}
export function rowDevIds(r) {
  const ids = [];
  for (const m of rowMods(r)) {
    for (const c of arr(m.device && m.device.choices)) if (!ids.includes(c.id)) ids.push(c.id);
  }
  if (!ids.length) return ["cpu"];
  if (!ids.includes("cpu")) ids.unshift("cpu");
  return ids;
}
export function devSlots() {
  const apple = rows().some((r) => rowMods(r).some((m) =>
    arr(m.device && m.device.choices).some((c) => c.id === "coreml" && c.available !== false)));
  return apple ? ["cpu", "coreml", "mlprogram"] : ["cpu", "gpu", "npu"];
}
export function setDev(r, id) {
  for (const m of rowMods(r)) {
    const c = m.device && arr(m.device.choices).find((x) => x.id === id && x.available !== false);
    if (!c) continue;
    const keys = arr(m.device.keys);
    const current = keys.some((k) => k in S.edits) ? devMatch(m, curVal) : rawDev(m);
    for (const k of keys) {
      if (current === id) delete S.edits[k];
      else setEdit(k, (c.env || {})[k] ?? "");
    }
  }
}
export function moveAll(id) {
  const was = JSON.stringify(S.edits), can = rows().filter((r) => !serverRow(r) && rowMods(r).some((m) => m.device) && !rowDev(r, id).why);
  if (!can.length) { const r = rows().find((x) => rowMods(x).some((m) => m.device)); toast(r ? sentence(rowDev(r, id).why) : "No feature can move."); return; }
  can.forEach((r) => setDev(r, id));
  if (was === JSON.stringify(S.edits)) toast("Everything that can run on the " + DEVS[id] + " already does.");
  else changed();
}
