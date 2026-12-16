/* Drift Watch in the browser: a line-by-line port of driftwatch/monitor.py
   and stats.py (no schema: column types and valid ranges are learned from the
   reference file). tests/test_js_parity.py checks it gives the same numbers
   and alerts as the Python package. */
(function (root) {
  "use strict";
  var N_BINS = 10, PSI_EPS = 1e-4, RANGE_MARGIN = 0.10, MISSING_Z = 3.0;
  var MISSING = { "": 1, "na": 1, "nan": 1, "null": 1, "none": 1, "n/a": 1 };
  var THRESHOLDS = {
    numeric_rule: "both", psi_numeric: 0.15, ks_alpha: 0.001, psi_categorical: 0.05,
    missing_abs: 0.05, range_share: 0.01, new_category_share: 0.01
  };

  function parseCSV(text) {
    if (text.charCodeAt(0) === 0xfeff) text = text.slice(1);
    var rows = [], row = [], field = "", q = false, i, c;
    for (i = 0; i < text.length; i++) {
      c = text[i];
      if (q) {
        if (c === '"') { if (text[i + 1] === '"') { field += '"'; i++; } else q = false; }
        else field += c;
      } else if (c === '"') q = true;
      else if (c === ",") { row.push(field); field = ""; }
      else if (c === "\n" || c === "\r") {
        if (c === "\r" && text[i + 1] === "\n") i++;
        row.push(field); field = ""; rows.push(row); row = [];
      } else field += c;
    }
    if (field !== "" || row.length) { row.push(field); rows.push(row); }
    rows = rows.filter(function (r) { return !(r.length === 1 && r[0] === ""); });
    var header = rows[0].map(function (h) { return h.trim(); }), cols = {};
    header.forEach(function (h) { cols[h] = []; });
    for (i = 1; i < rows.length; i++)
      header.forEach(function (h, j) { cols[h].push(j < rows[i].length ? rows[i][j] : ""); });
    return cols;
  }

  function isMissing(v) { return MISSING.hasOwnProperty(v.trim().toLowerCase()); }
  function toFloat(v) {
    var s = v.trim();
    if (!/^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$/.test(s)) return null;
    var x = Number(s);
    return isFinite(x) ? x : null;
  }
  function parseNumeric(values) {
    var out = [], miss = 0, bad = 0;
    values.forEach(function (v) {
      if (isMissing(v)) { miss++; return; }
      var x = toFloat(v);
      if (x === null) bad++; else out.push(x);
    });
    return { x: out, miss: miss, bad: bad };
  }
  function looksNumeric(values) {
    var present = values.filter(function (v) { return !isMissing(v); });
    if (!present.length) return false;
    var ok = present.filter(function (v) { return toFloat(v) !== null; }).length;
    return ok / present.length >= 0.95;
  }
  function quantile(sorted, q) { // numpy 'linear'
    var pos = (sorted.length - 1) * q, lo = Math.floor(pos), hi = Math.ceil(pos);
    return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
  }
  function searchLeft(a, x) { var lo = 0, hi = a.length; while (lo < hi) { var m = (lo + hi) >> 1; if (a[m] < x) lo = m + 1; else hi = m; } return lo; }
  function searchRight(a, x) { var lo = 0, hi = a.length; while (lo < hi) { var m = (lo + hi) >> 1; if (a[m] <= x) lo = m + 1; else hi = m; } return lo; }
  function shares(x, edges) {
    var c = new Array(edges.length + 1).fill(0);
    x.forEach(function (v) { c[searchLeft(edges, v)]++; });
    var t = x.length;
    return c.map(function (k) { return t ? k / t : 0; });
  }
  function psi(r, c) {
    var s = 0;
    for (var i = 0; i < r.length; i++) {
      var a = Math.max(r[i], PSI_EPS), b = Math.max(c[i], PSI_EPS);
      s += (b - a) * Math.log(b / a);
    }
    return s;
  }
  function kolmogorovSf(lam) {
    if (lam < 0.2) return 1;
    var total = 0;
    for (var k = 1; k <= 100; k++) {
      var term = 2 * (k % 2 ? 1 : -1) * Math.exp(-2 * k * k * lam * lam);
      total += term;
      if (Math.abs(term) < 1e-12) break;
    }
    return Math.min(1, Math.max(0, total));
  }
  function ks(a, cur) {
    var b = cur.slice().sort(function (p, q) { return p - q; }), n = a.length, m = b.length, d = 0, i, v;
    if (!n || !m) return [0, 1];
    for (i = 0; i < n + m; i++) {
      v = i < n ? a[i] : b[i - n];
      d = Math.max(d, Math.abs(searchRight(a, v) / n - searchRight(b, v) / m));
    }
    var ne = n * m / (n + m), sq = Math.sqrt(ne);
    return [d, kolmogorovSf((sq + 0.12 + 0.11 / sq) * d)];
  }

  function fitReference(table) {
    var cols = {};
    Object.keys(table).forEach(function (name) {
      var values = table[name], n = values.length;
      if (looksNumeric(values)) {
        var p = parseNumeric(values), x = p.x.sort(function (a, b) { return a - b; }), qs = [];
        for (var i = 1; i < N_BINS; i++) qs.push(quantile(x, i / N_BINS));
        var edges = Array.from(new Set(qs)).sort(function (a, b) { return a - b; });
        var span = x[x.length - 1] - x[0], mean = x.reduce(function (s, v) { return s + v; }, 0) / x.length;
        cols[name] = { type: "numeric", n: n, missing_rate: p.miss / n, edges: edges, shares: shares(x, edges),
          sorted_values: x, range: [x[0] - RANGE_MARGIN * span, x[x.length - 1] + RANGE_MARGIN * span], mean: mean };
      } else {
        var counts = {}, total = 0;
        values.forEach(function (v) { if (!isMissing(v)) { v = v.trim(); counts[v] = (counts[v] || 0) + 1; total++; } });
        var cats = Object.keys(counts).sort(function (a, b) { return counts[b] - counts[a] || (a < b ? -1 : a > b ? 1 : 0); });
        cols[name] = { type: "categorical", n: n, missing_rate: (n - total) / n, categories: cats,
          shares: cats.map(function (c) { return counts[c] / total; }) };
      }
    });
    return { columns: cols };
  }

  function checkBatch(profile, table) {
    var names = Object.keys(table), first = names.length ? table[names[0]].length : 0;
    var out = { n_rows: first, columns: {}, extra_columns: names.filter(function (c) { return !profile.columns[c]; }) };
    var numeric = Object.keys(profile.columns).filter(function (c) { return profile.columns[c].type === "numeric"; });
    out.n_numeric = numeric.length;
    Object.keys(profile.columns).forEach(function (name) {
      var ref = profile.columns[name];
      if (!table[name]) { out.columns[name] = { type: ref.type, column_missing: true }; return; }
      var values = table[name], n = values.length;
      if (ref.type === "numeric") {
        var p = parseNumeric(values), nOut = 0;
        p.x.forEach(function (v) { if (v < ref.range[0] || v > ref.range[1]) nOut++; });
        var present = n - p.miss, cur = shares(p.x, ref.edges), k = ks(ref.sorted_values, p.x);
        var mean = p.x.length ? p.x.reduce(function (s, v) { return s + v; }, 0) / p.x.length : 0;
        out.columns[name] = { type: "numeric", n: n, missing_rate: p.miss / n, ref_missing_rate: ref.missing_rate,
          invalid_share: present ? (nOut + p.bad) / present : 0, n_out_of_range: nOut, n_unparseable: p.bad,
          psi: p.x.length ? psi(ref.shares, cur) : 0, ks_d: k[0], ks_p: k[1], ref_shares: ref.shares, cur_shares: cur,
          edges: ref.edges, mean: mean, ref_mean: ref.mean };
      } else {
        var counts = {}, total = 0;
        values.forEach(function (v) { if (!isMissing(v)) { v = v.trim(); counts[v] = (counts[v] || 0) + 1; total++; } });
        var known = {}, nNew = 0, newv = [];
        ref.categories.forEach(function (c) { known[c] = 1; });
        Object.keys(counts).forEach(function (c) { if (!known[c]) { nNew += counts[c]; newv.push(c); } });
        newv.sort(function (a, b) { return counts[b] - counts[a] || (a < b ? -1 : 1); });
        var curS = ref.categories.map(function (c) { return total ? (counts[c] || 0) / total : 0; }).concat([total ? nNew / total : 0]);
        var refS = ref.shares.concat([0]);
        out.columns[name] = { type: "categorical", n: n, missing_rate: (n - total) / n, ref_missing_rate: ref.missing_rate,
          psi: total ? psi(refS, curS) : 0, new_share: total ? nNew / total : 0, new_values: newv.slice(0, 5),
          categories: ref.categories.concat(["(new)"]), ref_shares: refS, cur_shares: curS };
      }
    });
    return out;
  }

  function decide(stats, th) {
    var t = Object.assign({}, THRESHOLDS, th || {}), alpha = t.ks_alpha / Math.max(1, stats.n_numeric || 1), alerts = {};
    Object.keys(stats.columns).forEach(function (name) {
      var s = stats.columns[name], reasons = [];
      if (s.column_missing) { alerts[name] = ["column_missing"]; return; }
      var r0 = s.ref_missing_rate, r1 = s.missing_rate, n = Math.max(1, s.n);
      var se = Math.sqrt(Math.max(r0 * (1 - r0), 1e-6) / n);
      if (r1 - r0 > Math.max(t.missing_abs, MISSING_Z * se)) reasons.push("missing");
      if (s.type === "numeric") {
        if (s.invalid_share > t.range_share) reasons.push("range");
        var byPsi = s.psi >= t.psi_numeric, byKs = s.ks_p < alpha;
        if ((t.numeric_rule === "psi" && byPsi) || (t.numeric_rule === "ks" && byKs) || (t.numeric_rule === "both" && byPsi && byKs)) reasons.push("drift");
      } else {
        if (s.new_share > t.new_category_share) reasons.push("new_category");
        if (s.psi >= t.psi_categorical) reasons.push("drift");
      }
      if (reasons.length) alerts[name] = reasons;
    });
    return { status: Object.keys(alerts).length ? "ALERT" : "OK", alerts: alerts };
  }

  function monitor(profile, table, th) {
    var stats = checkBatch(profile, table), r = decide(stats, th);
    r.stats = stats;
    return r;
  }

  var api = { THRESHOLDS: THRESHOLDS, parseCSV: parseCSV, fitReference: fitReference, checkBatch: checkBatch, decide: decide, monitor: monitor, psi: psi, ks: ks };
  if (typeof module !== "undefined" && module.exports) module.exports = api; else root.DriftWatch = api;
})(this);
