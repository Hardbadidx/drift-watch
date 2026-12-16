// Drift Watch checks in the browser. A line-by-line port of driftwatch/checks.py,
// driftwatch/profile.py and driftwatch/monitor.py; tests/test_site.py checks that it
// gives the same results as the Python code on the demo batches.
(function (root) {
  "use strict";

  const THRESHOLDS = {
    psi_alert: 0.25, ks_alpha: 0.001, ks_dmin: 0.08, psi_warn: 0.1,
    cat_psi_alert: 0.05, new_cat_share: 0.005,
    missing_min_increase: 0.01, missing_z: 4.0,
    range_share: 0.01, range_min_count: 3,
  };
  const EPS = 1e-4;

  function upperBound(arr, x) { // number of elements <= x in a sorted array
    let lo = 0, hi = arr.length;
    while (lo < hi) { const mid = (lo + hi) >> 1; if (arr[mid] <= x) lo = mid + 1; else hi = mid; }
    return lo;
  }

  function psi(ref, bat) {
    let s = 0;
    for (let i = 0; i < ref.length; i++) {
      const r = Math.max(ref[i], EPS), b = Math.max(bat[i], EPS);
      s += (b - r) * Math.log(b / r);
    }
    return s;
  }

  function kolmogorovP(d, n, m) {
    if (n === 0 || m === 0) return 1;
    const en = Math.sqrt(n * m / (n + m));
    const lam = (en + 0.12 + 0.11 / en) * d;
    if (lam < 0.2) return 1;
    let total = 0, sign = 1;
    for (let k = 1; k <= 100; k++) {
      const term = sign * Math.exp(-2 * k * k * lam * lam);
      total += term;
      if (Math.abs(term) < 1e-12) break;
      sign = -sign;
    }
    return Math.min(1, Math.max(0, 2 * total));
  }

  function ks2samp(refSorted, batch) {
    const a = refSorted, b = Float64Array.from(batch).sort();
    const n = a.length, m = b.length;
    if (!n || !m) return [0, 1];
    let d = 0;
    const visit = (p) => {
      const g = Math.abs(upperBound(a, p) / n - upperBound(b, p) / m);
      if (g > d) d = g;
    };
    for (let i = 0; i < n; i++) visit(a[i]);
    for (let i = 0; i < m; i++) visit(b[i]);
    return [d, kolmogorovP(d, n, m)];
  }

  function missingZ(refRate, rate, n) {
    if (n === 0) return 0;
    const p = Math.min(Math.max(refRate, 0.001), 0.999);
    return (rate - refRate) / Math.sqrt(p * (1 - p) / n);
  }

  const pct = (v) => (100 * v).toFixed(1) + "%";
  const g = (v) => String(+v.toPrecision(6));

  function checkNumeric(spec, x, th) {
    const n = x.length;
    const v = x.filter((t) => t !== null && !Number.isNaN(t));
    const stats = { n, n_present: v.length }, reasons = [];
    const mr = n ? (n - v.length) / n : 0;
    stats.missing_rate = mr; stats.missing_ref = spec.missing_rate;
    if (mr - spec.missing_rate >= th.missing_min_increase && missingZ(spec.missing_rate, mr, n) >= th.missing_z)
      reasons.push(`missing values up: ${pct(mr)} vs ${pct(spec.missing_rate)} in reference`);
    let invalid = 0;
    if (spec.schema) { const [lo, hi] = spec.schema; for (const t of v) if (t < lo || t > hi) invalid++; }
    stats.invalid_count = invalid;
    if (invalid > 0) reasons.push(`${invalid} value(s) outside the valid range ${g(spec.schema[0])} to ${g(spec.schema[1])}`);
    const [lo, hi] = spec.range;
    let out = 0; for (const t of v) if (t < lo || t > hi) out++;
    const share = v.length ? out / v.length : 0;
    stats.out_of_range_share = share;
    if (share >= th.range_share && out >= th.range_min_count)
      reasons.push(`${pct(share)} of values outside the usual range ${g(lo)} to ${g(hi)}`);
    const k = spec.edges.length + 1, counts = new Array(k).fill(0);
    for (const t of v) counts[upperBound(spec.edges, t)]++;
    const shares = counts.map((c) => (v.length ? c / v.length : 0));
    const p = v.length ? psi(spec.ref_shares, shares) : 0;
    const [d, pval] = ks2samp(spec.ks_sample, v);
    Object.assign(stats, { psi: p, ks_d: d, ks_p: pval, batch_shares: shares });
    if (p >= th.psi_alert) reasons.push(`distribution shift: PSI ${p.toFixed(3)}`);
    if (pval < th.ks_alpha && d >= th.ks_dmin) reasons.push(`distribution shift: KS D ${d.toFixed(3)} (p ${pval.toPrecision(2)})`);
    return { stats, reasons, warn: !reasons.length && p >= th.psi_warn };
  }

  function checkCategorical(spec, x, th) {
    const n = x.length;
    const vals = x.map((t) => (t === null || t === undefined ? "" : String(t)));
    const v = vals.filter((t) => t !== "");
    const stats = { n, n_present: v.length }, reasons = [];
    const mr = n ? (n - v.length) / n : 0;
    stats.missing_rate = mr; stats.missing_ref = spec.missing_rate;
    if (mr - spec.missing_rate >= th.missing_min_increase && missingZ(spec.missing_rate, mr, n) >= th.missing_z)
      reasons.push(`missing values up: ${pct(mr)} vs ${pct(spec.missing_rate)} in reference`);
    const idx = new Map(spec.categories.map((c, i) => [c, i]));
    const counts = new Array(spec.categories.length + 1).fill(0), fresh = {};
    for (const t of v) {
      const i = idx.get(t);
      if (i === undefined) { counts[counts.length - 1]++; fresh[t] = (fresh[t] || 0) + 1; } else counts[i]++;
    }
    const total = v.length;
    const shares = counts.map((c) => (total ? c / total : 0));
    const p = total ? psi(spec.ref_shares.concat([0]), shares) : 0;
    const newShare = total ? shares[shares.length - 1] : 0;
    const top = Object.entries(fresh).sort((a, b) => b[1] - a[1]).slice(0, 5);
    Object.assign(stats, { psi: p, new_share: newShare, new_values: Object.fromEntries(top), batch_shares: shares });
    if (newShare >= th.new_cat_share)
      reasons.push(`unseen values (${pct(newShare)}): ${top.slice(0, 3).map((e) => `'${e[0]}'`).join(", ")}`);
    if (p >= th.cat_psi_alert) reasons.push(`category mix changed: PSI ${p.toFixed(3)}`);
    return { stats, reasons, warn: !reasons.length && p >= th.cat_psi_alert / 2 };
  }

  function checkBatch(profile, batch, thresholds) {
    const th = Object.assign({}, THRESHOLDS, thresholds || {});
    const names = Object.keys(batch);
    const n = names.length ? batch[names[0]].length : 0;
    const report = { n_rows: n, columns: {}, missing_columns: [], extra_columns: [] };
    for (const [col, spec] of Object.entries(profile.columns)) {
      if (!(col in batch)) {
        report.missing_columns.push(col);
        report.columns[col] = { type: spec.type, status: "alert", reasons: ["column missing from batch"], stats: {} };
        continue;
      }
      let x = batch[col];
      let r;
      if (spec.type === "numeric") {
        x = x.map((t) => {
          if (t === null || t === undefined) return NaN;
          if (typeof t === "number") return t;
          const s = String(t).trim();
          if (s === "" || ["na", "nan", "null", "none"].includes(s.toLowerCase())) return NaN;
          const f = Number(s);
          return Number.isNaN(f) ? NaN : f;
        });
        r = checkNumeric(spec, x, th);
      } else {
        r = checkCategorical(spec, x, th);
      }
      const status = r.reasons.length ? "alert" : r.warn ? "warn" : "ok";
      report.columns[col] = { type: spec.type, status, reasons: r.reasons, stats: r.stats };
    }
    report.extra_columns = names.filter((c) => !(c in profile.columns));
    report.alert_columns = Object.keys(report.columns).filter((c) => report.columns[c].status === "alert");
    report.problems = n === 0 ? ["batch has no rows"] : [];
    report.status = report.alert_columns.length || report.problems.length ? "alert" : "ok";
    return report;
  }

  function quantile(sorted, q) { // numpy's default (linear) method
    const pos = (sorted.length - 1) * q, lo = Math.floor(pos), hi = Math.ceil(pos);
    return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
  }

  // Build a profile from a reference table in the browser. Unlike the Python
  // version it keeps every reference value for the KS test (no 5,000-value sample).
  function buildProfile(table) {
    const cols = {}, names = Object.keys(table);
    const n = names.length ? table[names[0]].length : 0;
    for (const col of names) {
      const raw = table[col];
      const isNum = raw.every((t) => t === "" || t === null || !Number.isNaN(Number(t)));
      if (isNum) {
        const v = raw.filter((t) => t !== "" && t !== null).map(Number).sort((a, b) => a - b);
        if (!v.length) continue;
        const edges = [...new Set([1, 2, 3, 4, 5, 6, 7, 8, 9].map((i) => +quantile(v, i / 10).toFixed(6)))].sort((a, b) => a - b);
        const counts = new Array(edges.length + 1).fill(0);
        for (const t of v) counts[upperBound(edges, t)]++;
        cols[col] = {
          type: "numeric", missing_rate: (n - v.length) / n, edges,
          ref_shares: counts.map((c) => c / v.length),
          range: [quantile(v, 0.001), quantile(v, 0.999)], schema: null, ks_sample: Float64Array.from(v),
        };
      } else {
        const v = raw.filter((t) => t !== "" && t !== null).map(String);
        const counts = {};
        for (const t of v) counts[t] = (counts[t] || 0) + 1;
        const cats = Object.keys(counts).sort((a, b) => counts[b] - counts[a] || (a < b ? -1 : 1));
        cols[col] = { type: "categorical", missing_rate: (n - v.length) / n, categories: cats,
          ref_shares: cats.map((c) => counts[c] / v.length) };
      }
    }
    return { version: 1, n_rows: n, columns: cols };
  }

  function parseCSV(text) {
    const rows = [];
    let row = [], field = "", q = false;
    for (let i = 0; i < text.length; i++) {
      const c = text[i];
      if (q) {
        if (c === '"') { if (text[i + 1] === '"') { field += '"'; i++; } else q = false; } else field += c;
      } else if (c === '"') q = true;
      else if (c === ",") { row.push(field); field = ""; }
      else if (c === "\n" || c === "\r") {
        if (c === "\r" && text[i + 1] === "\n") i++;
        row.push(field); rows.push(row); row = []; field = "";
      } else field += c;
    }
    if (field !== "" || row.length) { row.push(field); rows.push(row); }
    const body = rows.filter((r) => r.some((t) => t.trim() !== ""));
    if (!body.length) throw new Error("the file is empty");
    const header = body[0].map((h) => h.trim().replace(/^﻿/, ""));
    const table = {};
    header.forEach((h, j) => { table[h] = body.slice(1).map((r) => (r[j] === undefined ? "" : r[j].trim())); });
    return table;
  }

  // Sort ks_sample once so profiles loaded from JSON can be used directly.
  function prepareProfile(profile) {
    for (const spec of Object.values(profile.columns))
      if (spec.type === "numeric" && !(spec.ks_sample instanceof Float64Array))
        spec.ks_sample = Float64Array.from(spec.ks_sample).sort();
    return profile;
  }

  const api = { THRESHOLDS, psi, kolmogorovP, ks2samp, missingZ, checkBatch, buildProfile, parseCSV, prepareProfile, upperBound };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.DriftWatch = api;
})(typeof window !== "undefined" ? window : globalThis);
