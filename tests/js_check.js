// Runs the browser checks (docs/drift.js) on the demo batches and prints the
// results as JSON, for tests/test_site.py to compare with the Python results.
const path = require("path");
const dw = require(path.join(__dirname, "..", "docs", "drift.js"));
const site = require(path.join(__dirname, "..", "docs", "site_data.js"));
const profile = dw.prepareProfile(site.profile);
const out = {};
for (const ex of site.examples) {
  const rep = dw.checkBatch(profile, ex.data);
  const stats = {};
  for (const [c, r] of Object.entries(rep.columns)) {
    const s = r.stats;
    stats[c] = { psi: s.psi, ks_d: s.ks_d, ks_p: s.ks_p, missing_rate: s.missing_rate,
      out_of_range_share: s.out_of_range_share, new_share: s.new_share, invalid_count: s.invalid_count };
  }
  out[ex.key] = { status: rep.status, alert_columns: rep.alert_columns, stats };
}
process.stdout.write(JSON.stringify(out));
