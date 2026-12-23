// Compare two builds of the web page's phonemizer on real and awkward text.
// Usage: node scripts/compare_web_g2p.mjs PAGE_DIR_A PAGE_DIR_B [text.jsonl ...]
import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
const [dirA, dirB, ...files] = process.argv.slice(2);
const [a, b] = await Promise.all([dirA, dirB].map((d) => import(resolve(d, "vi_g2p.js"))));
await Promise.all([a.loadG2p(), b.loadG2p()]);

let seed = 1;
const rnd = (n) => (seed = (seed * 48271) % 2147483647) % n;
const pick = (x) => x[rnd(x.length)];
const lines = (f) => readFileSync(f, "utf8").trim().split("\n");
const sets = {};
for (const f of files) sets[f] = lines(f).map((l) => JSON.parse(l).text);
sets.conversation = [...lines("data/vi_eval.txt"), ...lines("data/vi_conversation.txt")];
const n = () => rnd(10 ** (1 + rnd(9)));
const UNITS = ["km", "kg", "m²", "°C", "USD", "VND", "GB", "km/h", "cm", "ml"];
const FORMS = [
  () => `${n()}`, () => `${n()},${rnd(100)}`, () => `${n()}.${rnd(1000)}`, () => `${rnd(99)}.${100 + rnd(899)}.000đ`,
  () => `${1 + rnd(28)}/${1 + rnd(12)}/${1900 + rnd(150)}`, () => `${1 + rnd(28)}-${1 + rnd(12)}`,
  () => `${rnd(24)}:${10 + rnd(50)}`, () => `${rnd(24)}h${10 + rnd(50)}`, () => `$${n()}.${10 + rnd(89)}`,
  () => `${n()}%`, () => `${n()} ${pick(UNITS)}`, () => `0${900000000 + rnd(99999999)}`,
  () => `+84 ${rnd(999)} ${rnd(999)}`, () => pick(["I", "II", "IV", "IX", "XIV", "XXI"]), () => `-${n()}`,
  () => `${rnd(20)}/${1 + rnd(20)}`, () => `${rnd(30)}-${30 + rnd(30)}`, () => `${1 + rnd(40)}${pick(["st", "nd", "rd", "th"])}`,
  () => `€${n()}`, () => `£${n()}`, () => `${n()}k`, () => `${rnd(99)}tr`, () => `v${rnd(9)}.${rnd(20)}.${rnd(9)}`, () => `#${n()}`,
];
const OTHER = [
  "test@example.com", "https://example.com/a?b=1", "www.vnexpress.net", "TP.HCM", "TP. Hồ Chí Minh", "ThS.", "PGS.TS.",
  "Dr. Smith", "Mr.", "Mrs.", "e.g.", "U.S.A.", "UBND", "WiFi", "iPhone 15", "AI", "ATM", "COVID-19", "K-pop", "5G", "A&B",
  "C++", "R&D", "etc.", "v.v.", "vs.", "&", "+", "=", "@", "*", "…", "—", "“xin chào”", "(ok)", "😀", "don't", "it’s",
  "o'clock", "rock'n'roll", "meeting", "deadline", "email", "Facebook", "café", "naïve", "São Paulo", "Đà Nẵng", "Krông Pắk",
  "Muhammad", "Nguyen", "Singh", "Xi Jinping", "Beyoncé", "Hoà", "Hòa", "thuỷ", "thủy", "ĐỨC", "KHÔNG", "hihi", "haha",
  "ừm", "ờ", "à", "ko", "dc", "\u00ad", "\u200b", "\t",
];
const VI = ["Tôi có", "Hôm nay là", "giá", "khoảng", "vào lúc", "Bạn gọi", "nhé", "được không", "Anh ấy nói", "từ"];
const EN = ["I have", "Today is", "the price is", "about", "at", "please call", "okay", "She said", "from", "we need"];
sets.symbols = Array.from({ length: 6000 }, (_, i) => {
  const parts = Array.from({ length: 2 + rnd(3) }, () => `${pick(i % 3 ? VI : EN)} ${rnd(3) ? pick(FORMS)() : pick(OTHER)}`);
  return parts.join(pick([" ", ", ", "; ", " - "])) + pick([".", "?", "!", "", "...", ":"]);
});
sets.decomposed = sets.conversation.map((t) => t.normalize("NFD"));
sets.upper = sets.conversation.map((t) => t.toUpperCase());
const DICT = "/usr/share/dict/words", NAMES = "/usr/share/dict/propernames";
if (existsSync(DICT)) {
  const w = lines(DICT), p = existsSync(NAMES) ? lines(NAMES) : w;
  sets.english = Array.from({ length: 5000 }, () => `${pick(EN)} ${pick(w)} ${pick(w)}${pick(["", "s", "ed", "'s"])} ${pick(p)} ${pick(w)}.`);
  sets.mixed = Array.from({ length: 3000 }, () => `${pick(VI)} ${pick(w)} ${pick(VI)} ${pick(p)}.`);
}

const run = async (m, t, r) => {
  try { return await m.phonemizeVi(t, r); } catch (e) { return `ERROR ${e.message ?? e}`; }
};
let bad = 0;
for (const [name, texts] of Object.entries(sets)) {
  let same = 0, errors = 0, total = 0;
  for (const [i, t] of texts.entries()) {
    for (const region of name.endsWith(".jsonl") ? [i % 2 ? "north" : "south"] : ["north", "south"]) {
      const x = await run(a, t, region), y = await run(b, t, region);
      total++;
      if (y.startsWith("ERROR")) errors++;
      if (x === y) same++;
      else if (bad++ < 12) console.log(JSON.stringify(t), region, "\n  A", x, "\n  B", y);
    }
  }
  console.log(`${name}: ${same}/${total} identical, ${errors} errors`);
}
process.exit(bad ? 1 : 0);
