const input = document.querySelector("#query");
const status = document.querySelector("#status");
const results = document.querySelector("#results");
const metrics = document.querySelector("#metrics");
const tokenPreview = document.querySelector("#tokens");

const K1 = 1.2;
const B = 0.75;
const LIMIT = 10;

const EXAMPLES = [
  "pizza with pineapple",
  "pancakes with maple syrup",
  "fries without salt",
  "burger with extra cheese"
];
const TYPE_MS = 70;
const DELETE_MS = 35;
const HOLD_MS = 1400;
const GAP_MS = 250;

const GENERIC_BRAND_WORDS = new Set([
  "ravintola", "restaurant", "restaurang", "cafe", "pizzeria",
  "pizza", "sushi", "burger", "grill", "kebab", "thai",
  "bar", "pub", "r", "the", "la", "da",
]);

const EXTRA_CUES = new Set(["extra", "double", "more"]);
const ADDITION_PREFIX = new Set(["add", "added", "with"]);
const REMOVAL_PREFIX = new Set(["no", "without", "remove"]);
const RESPONSE_TOKENS = new Set([
  "no", "thanks", "thank", "you", "please", "ok", "okay", "yes",
]);
const ARTICLES = new Set(["a", "an", "the"]);
const CLOSE_PUNCTUATION = new Set([",", ".", "!", "?", ";", ":", ")", "]", "}"]);
const OPEN_PUNCTUATION = new Set(["(", "[", "{"]);

const QUANTITY_RE =
  /(?<![\p{L}\p{N}_])(?:\p{Nd}+\s*[x×]\s*)?\p{Nd}+(?:[.,]\p{Nd}+)?[\s-]*(?:liters?|grams?|pieces?|pcs?|kpl|tk|cm|mm|oz|ml|cl|dl|kg|gr|g|l|st)(?![\p{L}\p{N}_])\.?(?:\s+of(?![\p{L}\p{N}_]))?|(?<![\p{L}\p{N}_])\p{Nd}+\s*[x×](?![\p{L}\p{N}_])/giu;

let indexPromise;
let taggerPromise;
let loaded = false;
let requestId = 0;

async function fetchGzipJson(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  const bytes = new Uint8Array(await response.arrayBuffer());
  const isGzip = bytes.length >= 2 && bytes[0] === 0x1f && bytes[1] === 0x8b;
  if (!isGzip) {
    return JSON.parse(new TextDecoder().decode(bytes));
  }
  const stream = new Blob([bytes])
    .stream()
    .pipeThrough(new DecompressionStream("gzip"));
  return new Response(stream).json();
}

function loadIndex() {
  if (!indexPromise) {
    indexPromise = fetchGzipJson("./public/data/index.json.gz")
      .then((index) => {
        index.tokenIds = new Map(
          index.tokens.map((token, id) => [token, id])
        );
        index.docSets = new Map();
        index.addKeySets = index.add_keys.map(
          (key) => new Set(key.map((id) => index.tokens[id]))
        );
        index.remKeySets = index.rem_keys.map(
          (key) => new Set(key.map((id) => index.tokens[id]))
        );
        return index;
      })
      .catch((error) => {
        indexPromise = undefined;
        throw error;
      });
  }
  return indexPromise;
}

function loadTagger() {
  if (!taggerPromise) {
    taggerPromise = fetchGzipJson("./public/data/tagger.json.gz")
      .then((data) => ({
        window: data.window,
        wordDim: data.word_dim,
        hidden: data.hidden,
        labels: data.labels,
        word2id: new Map(Object.entries(data.word2id)),
        embedding: new Float32Array(data.embedding),
        fcWeight: new Float32Array(data.fc_weight),
        fcBias: new Float32Array(data.fc_bias),
        headWeight: new Float32Array(data.head_weight),
        headBias: new Float32Array(data.head_bias),
      }))
      .catch((error) => {
        taggerPromise = undefined;
        throw error;
      });
  }
  return taggerPromise;
}

function foldText(text) {
  return text
    .toLowerCase()
    .normalize("NFD")
    .replace(/(?![\uFE00-\uFE0F\u{E0100}-\u{E01EF}])\p{M}/gu, "")
    .replace(/['’]/g, "");
}

function tokenize(text) {
  return foldText(text).match(/[a-z0-9]+/g) ?? [];
}

function stripArticle(tokens) {
  return tokens.length && ARTICLES.has(tokens[0])
    ? tokens.slice(1)
    : tokens;
}

function optionKey(text) {
  const tokens = tokenize(text);
  if (!tokens.length || tokens.every((token) => RESPONSE_TOKENS.has(token))) {
    return null;
  }

  const prefix = tokens[0];
  if (REMOVAL_PREFIX.has(prefix) && tokens.length === 1) return null;

  const stripped = tokenize(text.replace(QUANTITY_RE, " "));
  if (!stripped.length) return null;

  const isPrefix = REMOVAL_PREFIX.has(prefix) ||
    ADDITION_PREFIX.has(prefix) ||
    EXTRA_CUES.has(prefix);
  const nameTokens = isPrefix
    ? stripArticle(stripped.slice(1))
    : stripArticle(stripped);

  return nameTokens.length ? new Set(nameTokens) : null;
}

function taggerTokenize(text) {
  return foldText(text).match(/[a-z0-9]+|[^\p{L}\p{N}_\s]/gu) ?? [];
}

function decode(words, tags) {
  const query = { subject: [], additions: [], removals: [] };
  let role = null;
  let buffer = [];
  let previous = "";

  function close() {
    if (role === "SUBJECT") query.subject.push(...buffer);
    else if (role === "ADDITION") query.additions.push(buffer.join(" "));
    else if (role === "REMOVAL") query.removals.push(buffer.join(" "));
  }

  for (let i = 0; i <= words.length; i++) {
    const word = i < words.length ? words[i] : "";
    const tag = i < tags.length ? tags[i] : "O";

    if (tag.startsWith("I-") && tag.slice(2) === role) {
      buffer.push(word);
      previous = word;
      continue;
    }

    close();
    if (tag === "O") {
      role = null;
      buffer = [];
    } else {
      role = tag.slice(2);
      // keep an extra cue ("extra cheese") with the addition it modifies
      buffer = role === "ADDITION" && EXTRA_CUES.has(previous)
        ? [previous, word]
        : [word];
    }
    previous = word;
  }

  return query;
}

function taggerPredict(model, text) {
  const words = taggerTokenize(text);
  const unk = model.word2id.get("<unk>");
  const ids = words.map((word) => model.word2id.get(word) ?? unk);
  const tags = [];
  const { window, wordDim, hidden, labels } = model;
  const width = window * 2 + 1;
  const features = new Float32Array(width * wordDim);
  const activations = new Float32Array(hidden);

  for (let i = 0; i < ids.length; i++) {
    features.fill(0);

    for (let offset = -window; offset <= window; offset++) {
      const position = i + offset;
      if (position < 0 || position >= ids.length) continue;
      const source = ids[position] * wordDim;
      const target = (offset + window) * wordDim;
      for (let dim = 0; dim < wordDim; dim++) {
        features[target + dim] = model.embedding[source + dim];
      }
    }

    for (let unit = 0; unit < hidden; unit++) {
      let value = model.fcBias[unit];
      const row = unit * features.length;
      for (let feature = 0; feature < features.length; feature++) {
        value += model.fcWeight[row + feature] * features[feature];
      }
      activations[unit] = Math.max(0, value);
    }

    let best = 0;
    let bestScore = -Infinity;
    for (let label = 0; label < labels.length; label++) {
      let value = model.headBias[label];
      const row = label * hidden;
      for (let unit = 0; unit < hidden; unit++) {
        value += model.headWeight[row + unit] * activations[unit];
      }
      if (value > bestScore) {
        bestScore = value;
        best = label;
      }
    }

    tags.push(labels[best]);
  }

  return { words, tags, query: decode(words, tags) };
}

function needsSpace(previousWord, word) {
  return !CLOSE_PUNCTUATION.has(word) && !OPEN_PUNCTUATION.has(previousWord);
}

function tokenRole(tag) {
  if (tag.endsWith("SUBJECT")) return "subject";
  if (tag.endsWith("ADDITION")) return "addition";
  if (tag.endsWith("REMOVAL")) return "removal";
  return null;
}

function renderTokens(prediction) {
  tokenPreview.replaceChildren();
  const { words, tags } = prediction;
  let previous = "";

  for (let i = 0; i < words.length;) {
    const tag = tags[i];
    const role = tokenRole(tag);

    // a span is a B-ROLE token plus the following I-ROLE tokens of that role,
    // so its outline covers the whitespace between them
    let end = i;
    if (role && tag.startsWith("B-")) {
      const continuation = `I-${tag.slice(2)}`;
      while (end + 1 < words.length && tags[end + 1] === continuation) {
        end += 1;
      }
    }

    if (i > 0 && needsSpace(previous, words[i])) tokenPreview.append(" ");

    const span = document.createElement("span");
    span.className = role ? `token ${role}` : "token";
    for (let j = i; j <= end; j++) {
      if (j > i && needsSpace(words[j - 1], words[j])) span.append(" ");
      span.append(words[j]);
    }
    tokenPreview.append(span);
    previous = words[end];
    i = end + 1;
  }
}

function chainKey(restaurant) {
  const tokens = tokenize(restaurant);
  if (tokens.length === 0) return restaurant;
  return GENERIC_BRAND_WORDS.has(tokens[0])
    ? tokens.slice(0, 2).join(" ")
    : tokens[0];
}

function bm25(index, queryTokens) {
  const scores = new Map();

  for (const token of new Set(queryTokens)) {
    const tokenId = index.tokenIds.get(token);
    if (tokenId === undefined) continue;

    const flat = index.postings[tokenId];
    const n = flat.length / 2;
    const idf = Math.log(1 + (index.n - n + 0.5) / (n + 0.5));

    for (let i = 0; i < flat.length; i += 2) {
      const doc = flat[i];
      const tf = flat[i + 1];
      const norm = 1 - B + B * index.dl[doc] / index.avgdl;
      const score = idf * tf * (K1 + 1) / (tf + K1 * norm);
      scores.set(doc, (scores.get(doc) ?? 0) + score);
    }
  }

  return [...scores].sort((a, b) => b[1] - a[1]);
}

function isSubset(queryKey, dishKey) {
  if (queryKey.size > dishKey.size) return false;
  for (const token of queryKey) {
    if (!dishKey.has(token)) return false;
  }
  return true;
}

function modifierCandidates(index, queryAdds, queryRems) {
  const docs = new Set();

  function addCandidates(queryKeys, keySets, byKey) {
    for (const queryKey of queryKeys) {
      for (let keyId = 0; keyId < keySets.length; keyId++) {
        if (!isSubset(queryKey, keySets[keyId])) continue;
        for (const doc of byKey[keyId]) docs.add(doc);
      }
    }
  }

  addCandidates(queryRems, index.remKeySets, index.rem_by_key);
  addCandidates(queryAdds, index.addKeySets, index.add_by_key);

  return [...docs].map((doc) => [doc, 0]);
}

// docs a token appears in, built lazily (only for modifier tokens we look up)
function postingHasDoc(index, tokenId, doc) {
  let docs = index.docSets.get(tokenId);
  if (!docs) {
    const flat = index.postings[tokenId];
    docs = new Set();
    for (let i = 0; i < flat.length; i += 2) docs.add(flat[i]);
    index.docSets.set(tokenId, docs);
  }
  return docs.has(doc);
}

function inDishContent(index, doc, key) {
  for (const token of key) {
    const tokenId = index.tokenIds.get(token);
    if (tokenId === undefined) return false;
    if (!postingHasDoc(index, tokenId, doc)) return false;
  }
  return true;
}

// the most specific option this dish offers for the requested key
function matchOpt(docOptions, queryKey, keySets) {
  let best = null;

  for (const [keyId, nameId] of docOptions) {
    const key = keySets[keyId];
    if (!isSubset(queryKey, key)) continue;

    const remaining = key.size - queryKey.size;
    if (best === null || remaining < best.remaining) {
      best = { nameId, remaining };
    }
  }

  return best;
}

function remainingToks(matched) {
  return matched.reduce((sum, match) => sum + match.remaining, 0);
}

// content first unless explicitly asked for extra, then add-on option
function evalAdds(index, doc, queryAdds) {
  const matched = [];
  const mentioned = [];
  let unmatchedCount = 0;
  let notIncludedCount = 0;

  for (const { key, isExtra } of queryAdds) {
    const isIncluded = inDishContent(index, doc, key);

    if (!isExtra && isIncluded) {
      mentioned.push(key);
      continue;
    }

    const match = matchOpt(index.doc_add[doc], key, index.addKeySets);
    if (!match) {
      unmatchedCount += 1;
      continue;
    }

    matched.push(match);
    if (isIncluded) mentioned.push(key);
    else notIncludedCount += 1;
  }

  const rank = [unmatchedCount, notIncludedCount, remainingToks(matched)];
  return { rank, matched, mentioned };
}

// real removal option first, then a dish that never mentions it
function evalRems(index, doc, queryRems) {
  const matched = [];

  for (const key of queryRems) {
    const match = matchOpt(index.doc_rem[doc], key, index.remKeySets);
    if (match) matched.push(match);
    else if (inDishContent(index, doc, key)) return null;
  }

  const rank = [-matched.length, remainingToks(matched)];
  return { rank, matched };
}

function compareRank(a, b) {
  for (let i = 0; i < a.length; i++) {
    if (a[i] !== b[i]) return a[i] - b[i];
  }
  return 0;
}

function scoreDishes(index, parsed) {
  const queryAdds = [];
  for (const addition of parsed.additions) {
    const key = optionKey(addition);
    if (key) {
      queryAdds.push({ key, isExtra: EXTRA_CUES.has(addition.split(" ")[0]) });
    }
  }
  const queryRems = parsed.removals.map(optionKey).filter(Boolean);
  const candidates = parsed.subject.length
    ? bm25(index, parsed.subject)
    : modifierCandidates(
      index, queryAdds.map((add) => add.key), queryRems
    );
  const scored = [];

  for (const [doc, bm25Score] of candidates) {
    const rems = evalRems(index, doc, queryRems);
    if (!rems) continue;
    const adds = evalAdds(index, doc, queryAdds);
    // A dish matches when every addition is mentioned or offered, and evalRems
    // has not rejected it (removals are satisfied by an option or by absence).
    const perfect = adds.rank[0] === 0;
    scored.push({ doc, bm25: bm25Score, adds, rems, perfect });
  }

  scored.sort((a, b) =>
    compareRank(a.rems.rank, b.rems.rank) ||
    compareRank(a.adds.rank, b.adds.rank) ||
    b.bm25 - a.bm25
  );

  // Count matches after collapsing duplicate chains, so the number reflects
  // what the list would show if it weren't capped at LIMIT.
  let matched = 0;
  if (queryAdds.length || queryRems.length) {
    const chains = new Set();
    for (const hit of scored) {
      if (hit.perfect) chains.add(chainKey(index.dishes[hit.doc][1]));
    }
    matched = chains.size;
  }

  return {
    scored,
    retrieved: candidates.length,
    matched,
    additions: queryAdds.length,
    removals: queryRems.length,
  };
}

function dedupeChains(index, hits) {
  const seen = new Set();
  const unique = [];

  for (const hit of hits) {
    const chain = chainKey(index.dishes[hit.doc][1]);
    if (seen.has(chain)) continue;
    seen.add(chain);
    unique.push(hit);
    if (unique.length === LIMIT) break;
  }

  return unique;
}

function formatCount(value) {
  return value.toLocaleString("en-US");
}

function capitalize(text) {
  return text.charAt(0).toUpperCase() + text.slice(1);
}

function renderMetrics(hits, stats) {
  const parts = [];

  if (stats.additions || stats.removals) {
    parts.push(`${formatCount(stats.matched)} perfect matches`);
  } else {
    parts.push(`${formatCount(hits.length)} results`);
  }

  parts.push(`${formatCount(stats.retrieved)} candidates retrieved`);

  const dropped = stats.retrieved - stats.scored.length;
  if (dropped > 0) {
    parts.push(`${formatCount(dropped)} dropped`);
  }

  metrics.textContent = parts.join(" · ");
}

function makeChip(kind, text) {
  const chip = document.createElement("span");
  chip.className = `chip chip-${kind}`;
  chip.textContent = text;
  return chip;
}

function render(index, hits, query, stats) {
  results.replaceChildren();

  if (hits.length === 0) {
    metrics.textContent = "";
    status.textContent = `No matches for "${query}".`;
    return;
  }

  status.textContent = "";
  renderMetrics(hits, stats);

  const fragment = document.createDocumentFragment();
  for (const hit of hits) {
    const [name, restaurant, city] = index.dishes[hit.doc];
    const item = document.createElement("li");

    const main = document.createElement("div");
    main.className = "result-main";

    const dish = document.createElement("div");
    dish.className = "result-dish";
    dish.textContent = name;

    const meta = document.createElement("div");
    meta.className = "result-meta";
    meta.textContent = `${restaurant} · ${capitalize(city)}`;

    main.append(dish, meta);

    const mentioned = hit.adds.mentioned.map(
      (key) => capitalize([...key].join(" "))
    );
    const additions = hit.adds.matched.map(
      (match) => capitalize(index.names[match.nameId].trim())
    );
    const removals = hit.rems.matched.map(
      (match) => capitalize(index.names[match.nameId].trim())
    );

    if (mentioned.length || additions.length || removals.length) {
      const chips = document.createElement("div");
      chips.className = "result-chips";

      if (mentioned.length) {
        for (const item of mentioned) chips.append(makeChip("in", `✓ ${item}`));
      }
      if (additions.length) {
        for (const item of additions) chips.append(makeChip("add", `+ ${item}`));
      }
      if (removals.length) {
        for (const item of removals) chips.append(makeChip("rem", `− ${item}`));
      }

      main.append(chips);
    }

    item.append(main);

    fragment.append(item);
  }

  results.append(fragment);
}

async function search() {
  const query = input.value.trim();
  const current = ++requestId;

  if (!query) {
    results.replaceChildren();
    tokenPreview.replaceChildren();
    metrics.textContent = "";
    status.textContent = "";
    return;
  }

  if (!loaded) status.textContent = "Loading search data…";

  try {
    const [index, tagger] = await Promise.all([loadIndex(), loadTagger()]);
    if (current !== requestId) return;
    loaded = true;

    const prediction = taggerPredict(tagger, query);
    renderTokens(prediction);
    const stats = scoreDishes(index, prediction.query);
    const hits = dedupeChains(index, stats.scored);
    render(index, hits, query, stats);
  } catch (error) {
    if (current !== requestId) return;
    console.error(error);
    metrics.textContent = "";
    status.textContent = "Could not load the search data.";
  }
}

input.addEventListener("input", search);

// Load the search data as soon as the page opens, not on first keystroke.
// Deferred to idle time so the big parse does not stutter the first paint.
function warm() {
  Promise.all([loadIndex(), loadTagger()])
    .then(() => { loaded = true; })
    .catch(() => {});
}

if ("requestIdleCallback" in window) requestIdleCallback(warm);
else setTimeout(warm, 200);

// Type example queries into the placeholder until the user types something.
// Restarts from a fresh example whenever the field is cleared, so clearing
// the box never leaves a half-typed example behind.
const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)");

let placeholderTimer;
let placeholderRun = 0;

function stopPlaceholder() {
  placeholderRun += 1;
  clearTimeout(placeholderTimer);
  placeholderTimer = undefined;
  input.placeholder = "";
}

function startPlaceholder() {
  stopPlaceholder();

  if (reduceMotion.matches) {
    input.placeholder = EXAMPLES[0];
    return;
  }

  const run = placeholderRun;
  let example = 0;
  let char = 0;
  let deleting = false;

  function tick() {
    if (run !== placeholderRun || input.value) return;
    const text = EXAMPLES[example];
    char += deleting ? -1 : 1;
    input.placeholder = text.slice(0, char);

    let delay = deleting ? DELETE_MS : TYPE_MS;
    if (!deleting && char === text.length) {
      deleting = true;
      delay = HOLD_MS;
    } else if (deleting && char === 0) {
      deleting = false;
      example = (example + 1) % EXAMPLES.length;
      delay = GAP_MS;
    }
    placeholderTimer = setTimeout(tick, delay);
  }

  placeholderTimer = setTimeout(tick, GAP_MS);
}

input.addEventListener("input", () => {
  if (input.value) stopPlaceholder();
  else if (placeholderTimer === undefined) startPlaceholder();
});

const initialQuery = new URLSearchParams(location.search).get("q");
if (initialQuery) {
  input.value = initialQuery;
  search();
} else {
  startPlaceholder();
}
