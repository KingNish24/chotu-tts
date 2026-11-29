import { toMisaki } from "./misaki.js";

// Lazy loader for phonemizer to keep worker cold-start ultra light
let espeakngPromise = null;
async function getEspeakng() {
  if (!espeakngPromise) {
    espeakngPromise = import("phonemizer").then((m) => m.phonemize);
  }
  return espeakngPromise;
}

function split(text, regex) {
  const result = [];
  let prev = 0;
  for (const match of text.matchAll(regex)) {
    const fullMatch = match[0];
    if (prev < match.index) {
      result.push({ match: false, text: text.slice(prev, match.index) });
    }
    if (fullMatch.length > 0) {
      result.push({ match: true, text: fullMatch });
    }
    prev = match.index + fullMatch.length;
  }
  if (prev < text.length) {
    result.push({ match: false, text: text.slice(prev) });
  }
  return result;
}

function split_num(match) {
  if (match.includes(".")) {
    return match;
  } else if (match.includes(":")) {
    let [h, m] = match.split(":").map(Number);
    if (m === 0) {
      return `${h} o'clock`;
    } else if (m < 10) {
      return `${h} oh ${m}`;
    }
    return `${h} ${m}`;
  }
  let year = parseInt(match.slice(0, 4), 10);
  if (year < 1100 || year % 1000 < 10) {
    return match;
  }
  let left = match.slice(0, 2);
  let right = parseInt(match.slice(2, 4), 10);
  let suffix = match.endsWith("s") ? "s" : "";
  if (year % 1000 >= 100 && year % 1000 <= 999) {
    if (right === 0) {
      return `${left} hundred${suffix}`;
    } else if (right < 10) {
      return `${left} oh ${right}${suffix}`;
    }
  }
  return `${left} ${right}${suffix}`;
}

function flip_money(match) {
  const bill = match[0] === "$" ? "dollar" : "pound";
  if (isNaN(Number(match.slice(1)))) {
    return `${match.slice(1)} ${bill}s`;
  } else if (!match.includes(".")) {
    let suffix = match.slice(1) === "1" ? "" : "s";
    return `${match.slice(1)} ${bill}${suffix}`;
  }
  const [b, c] = match.slice(1).split(".");
  const d = parseInt(c.padEnd(2, "0"), 10);
  let coins = match[0] === "$" ? (d === 1 ? "cent" : "cents") : d === 1 ? "penny" : "pence";
  return `${b} ${bill}${b === "1" ? "" : "s"} and ${d} ${coins}`;
}

function point_num(match) {
  let [a, b] = match.split(".");
  return `${a} point ${b.split("").join(" ")}`;
}

export function normalize_text(text) {
  return (
    text
      // 1. Handle quotes and brackets
      .replace(/[`']/g, "'")
      .replace(/“/g, '"')
      .replace(/”/g, '"')
      .replace(/[""]/g, '"')
      .replace(/\(/g, "«")
      .replace(/\)/g, "»")

      // 2. Replace uncommon punctuation marks
      .replace(/、/g, ", ")
      .replace(/。/g, ". ")
      .replace(/！/g, "! ")
      .replace(/，/g, ", ")
      .replace(/：/g, ": ")
      .replace(/；/g, "; ")
      .replace(/？/g, "? ")

      // 3. Whitespace normalization (collapse newlines and multiple spaces so full text phonemizes in one pass)
      .replace(/\s+/g, " ")

      // 4. Abbreviations
      .replace(/\bD[Rr]\.(?= [A-Z])/g, "Doctor")
      .replace(/\b(?:Mr\.|MR\.(?= [A-Z]))/g, "Mister")
      .replace(/\b(?:Ms\.|MS\.(?= [A-Z]))/g, "Miss")
      .replace(/\b(?:Mrs\.|MRS\.(?= [A-Z]))/g, "Mrs")
      .replace(/\betc\.(?! [A-Z])/gi, "etc")

      // 5. Normalize casual words
      .replace(/\b(y)eah?\b/gi, "$1e'a")

      // 6. Handle numbers and currencies
      .replace(/\d*\.\d+|\b\d{4}s?\b|(?<!:)\b(?:[1-9]|1[0-2]):[0-5]\d\b(?!:)/g, split_num)
      .replace(/(?<=\d),(?=\d)/g, "")
      .replace(/[$£]\d+(?:\.\d+)?(?: hundred| thousand| (?:[bm]|tr)illion)*\b|[$£]\d+\.\d\d?\b/gi, flip_money)
      .replace(/\d*\.\d+/g, point_num)
      .replace(/(?<=\d)-(?=\d)/g, " to ")
      .replace(/(?<=\d)S/g, " S")

      // 7. Handle possessives
      .replace(/(?<=[BCDFGHJ-NP-TV-Z])'?s\b/g, "'S")
      .replace(/(?<=X')S\b/g, "s")

      // 8. Handle hyphenated words/letters
      .replace(/(?:[A-Za-z]\.){2,} [a-z]/g, (m) => m.replace(/\./g, "-"))
      .replace(/(?<=[A-Z])\.(?=[A-Z])/gi, "-")

      // 9. Strip leading and trailing whitespace
      .trim()
  );
}

function escapeRegExp(string) {
  return string.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

const PUNCTUATION = ';:,.!?—…"“”(){}[]«»';
const PUNCTUATION_PATTERN = new RegExp(`(\\s*[${escapeRegExp(PUNCTUATION)}]+\\s*)+`, "g");
const DEFAULT_LANG = "en-us";

function cleanPhonemes(ps) {
  let processed = ps
    .replace(/kəsekˈoːɹoʊ/g, "kˈoʊkəɹoʊ")
    .replace(/kəsekˈoːɹəʊ/g, "kˈəʊkəɹəʊ")
    .replace(/ʝ/g, "j")
    .replace(/r/g, "ɹ")
    .replace(/x/g, "k")
    .replace(/ɬ/g, "l")
    .replace(/(?<=[a-zɹ])(?=hˈʌndɹəd)/g, " ")
    .replace(/ z(?=[;:,.!?—…"“” ]|$)/g, "z");

  processed = processed.replace(/(?<=nˈaɪn)ti(?!ː)/g, "di");
  return processed.trim();
}

/**
 * Phonemizes a single string or an array of strings in one go.
 * Handles both string and string[] inputs natively without caller-side loops.
 *
 * @param {string | string[]} input - Text string or array of text strings.
 * @param {boolean} [norm=true] - Whether to apply Chotu text normalization.
 * @returns {Promise<string | string[]>}
 */
export async function phonemize(input, norm = true) {
  if (Array.isArray(input)) {
    return Promise.all(input.map((t) => phonemizeSingle(t, norm)));
  }
  return phonemizeSingle(input, norm);
}

// Hardcoded Hinglish word overrides using valid config.json vocab phonemes
const WORD_OVERRIDES = {
  chotu: "ʧˈOtu",
};
const WORD_OVERRIDE_SPLIT_RE = /\b(chotu)\b/i;

// LRU cache for clause-level eSpeak-NG phonemization
const clauseG2PCache = new Map();
const MAX_CLAUSE_CACHE = 256;

async function phonemizeClause(clauseText, espeak) {
  const key = clauseText.trim();
  if (!key) return "";
  if (clauseG2PCache.has(key)) {
    const val = clauseG2PCache.get(key);
    clauseG2PCache.delete(key);
    clauseG2PCache.set(key, val);
    return val;
  }
  let out;
  if (WORD_OVERRIDE_SPLIT_RE.test(key)) {
    const parts = await Promise.all(
      key
        .split(WORD_OVERRIDE_SPLIT_RE)
        .map((p) => p.trim())
        .filter(Boolean)
        .map(async (p) => WORD_OVERRIDES[p.toLowerCase()] ?? (await espeak(p, DEFAULT_LANG)).join(" "))
    );
    out = parts.join(" ");
  } else {
    out = (await espeak(key, DEFAULT_LANG)).join(" ");
  }
  if (clauseG2PCache.size >= MAX_CLAUSE_CACHE) {
    const oldest = clauseG2PCache.keys().next().value;
    clauseG2PCache.delete(oldest);
  }
  clauseG2PCache.set(key, out);
  return out;
}

async function phonemizeSingle(text, norm = true) {
  if (!text || typeof text !== "string" || !text.trim()) return "";
  if (norm) {
    text = normalize_text(text);
  }

  const sections = split(text, PUNCTUATION_PATTERN);
  const espeak = await getEspeakng();

  const ps = (
    await Promise.all(
      sections.map(async ({ match, text: segText }) =>
        match ? segText : await phonemizeClause(segText, espeak)
      )
    )
  ).join("");

  return cleanPhonemes(ps);
}

const LEAD_PUNC_RE = /^[;:,.!?—…"“”()«»[\]{}'`]+/;
const TRAIL_PUNC_RE = /[;:,.!?—…"“”()«»[\]{}'`]+$/;
const HAS_COMPLEX_TOKEN_RE = /[\d$£—-]|(?:\b(?:Dr|Mr|Ms|Mrs|etc)\.)/i;

/**
 * Phonemizes full input text in one pass while extracting word-level unit counts
 * and character offsets relative to `text`.
 */
export async function phonemizeWords(text) {
  const rawPs = await phonemize(text);
  const fullPs = toMisaki(rawPs);

  const regex = /\S+/g;
  let match;
  const rawWords = [];
  while ((match = regex.exec(text)) !== null) {
    const raw = match[0];
    const leadMatch = raw.match(LEAD_PUNC_RE);
    const leadRaw = leadMatch ? leadMatch[0] : "";
    const restAfterLead = raw.slice(leadRaw.length);
    const trailMatch = restAfterLead.match(TRAIL_PUNC_RE);
    const trailRaw = trailMatch ? trailMatch[0] : "";
    const cleanLen = raw.length - leadRaw.length - trailRaw.length;

    if (cleanLen > 0) {
      let coreText = raw.slice(leadRaw.length, leadRaw.length + cleanLen);
      let trailWithAbbrev = trailRaw;
      if (trailRaw.startsWith(".") && /^(?:Dr|Mr|Ms|Mrs|etc)$/i.test(coreText)) {
        coreText += ".";
        trailWithAbbrev = trailRaw.slice(1);
      }
      const trailPunc = normalize_text(trailWithAbbrev);
      rawWords.push({
        coreText,
        charStart: match.index + leadRaw.length,
        charEnd: match.index + leadRaw.length + cleanLen,
        hasPunc: /[.,!?;:—…]/.test(trailPunc),
      });
    } else if (rawWords.length > 0 && /[.,!?;:—…]/.test(raw)) {
      rawWords[rawWords.length - 1].hasPunc = true;
    }
  }

  if (rawWords.length === 0) {
    return { rawPs, ps: fullPs, words: [] };
  }

  const cleanPs = rawPs.replace(/[;:,.!?—…()«»[\]"“”]/g, " ");
  const spaceTokens = cleanPs.trim().split(/\s+/).filter(Boolean);
  const isAligned1To1 = spaceTokens.length === rawWords.length;

  let espeak = null;
  const words = await Promise.all(
    rawWords.map(async (w, i) => {
      let wordRawPs = "";
      let unitCount = 1;
      if (isAligned1To1) {
        wordRawPs = spaceTokens[i];
      } else if (HAS_COMPLEX_TOKEN_RE.test(w.coreText)) {
        if (!espeak) espeak = await getEspeakng();
        const lookupText = /^(?:Dr|Mr|Ms|Mrs)\.$/.test(w.coreText) ? `${w.coreText} A` : w.coreText;
        let normWord = normalize_text(lookupText);
        if (lookupText !== w.coreText) {
          normWord = normWord.replace(/\s+A$/, "");
        }
        const stripped = normWord.replace(/[;:,.!?—…"“”()«»[\]{}]+/g, " ").trim();
        if (stripped) {
          const clauses = split(normWord, PUNCTUATION_PATTERN);
          const clausePs = await Promise.all(
            clauses.map(async ({ match: isPunc, text: segText }) =>
              isPunc ? segText : await phonemizeClause(segText, espeak)
            )
          );
          wordRawPs = cleanPhonemes(clausePs.join(""));
        }
        const units = wordRawPs.replace(/[;:,.!?—…()«»[\]"“”]/g, " ").trim().split(/\s+/).filter(Boolean);
        unitCount = Math.max(1, units.length);
      } else {
        wordRawPs = w.coreText;
      }
      const wordPs = isAligned1To1 || HAS_COMPLEX_TOKEN_RE.test(w.coreText) ? toMisaki(wordRawPs) : w.coreText;
      const soundLen = wordPs.replace(/[\s\p{P}]/gu, "").length;
      return {
        text: w.coreText,
        charStart: w.charStart,
        charEnd: w.charEnd,
        hasPunc: w.hasPunc,
        unitCount,
        phonemeWeight: Math.max(1, soundLen + (w.hasPunc ? 2.5 : 0)),
      };
    })
  );

  return { rawPs, ps: fullPs, words };
}
