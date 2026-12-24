// Compare the browser phonemizer with the phonemes used in training.
// Usage: node scripts/check_web_g2p.mjs out/vi/text.jsonl [count]
import { readFileSync } from "node:fs";
import { loadG2p, phonemizeVi, regionOf } from "../out/web/vi_g2p.js";
await loadG2p();
const rows = readFileSync(process.argv[2], "utf8").trim().split("\n").slice(0, +(process.argv[3] ?? 2000)).map(JSON.parse);
let bad = 0;
for (const r of rows) {
  const got = await phonemizeVi(r.text, regionOf(r.voice));
  if (got !== r.phonemes && bad++ < 5) console.log(r.text, "\n  py", r.phonemes, "\n  js", got);
}
console.log(`${rows.length - bad}/${rows.length} identical`);
process.exit(bad ? 1 : 0);
