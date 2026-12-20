// node tests/js_parity.js reference.csv batch.csv -> JSON summary from the JS port
const fs = require("fs");
const DW = require("../docs/driftwatch.js");
const ref = DW.parseCSV(fs.readFileSync(process.argv[2], "utf8"));
const bat = DW.parseCSV(fs.readFileSync(process.argv[3], "utf8"));
const r = DW.monitor(DW.fitReference(ref), bat);
const cols = {};
for (const [k, s] of Object.entries(r.stats.columns)) cols[k] = { type: s.type, psi: s.psi, ks_p: s.ks_p, missing_rate: s.missing_rate, invalid_share: s.invalid_share, new_share: s.new_share };
console.log(JSON.stringify({ status: r.status, alerts: r.alerts, columns: cols }));
