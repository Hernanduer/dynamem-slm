#!/usr/bin/env python3
"""Build strictly additive mix23 training corpora and balanced manifests (FF-02, FF-08, FF-16).

Never deletes or overwrites anything in `data/mix22/` or `data/mix/mix22-*.json`.
Writes new & cleaned files exclusively into `data/mix23/train/` and writes:
  - `data/mix/mix23-train.json`
  - `data/mix/mix23-anneal.json`
  - `data/mix/mix23-longctx-anneal.json`

Usage:
  .venv/bin/python tools/build_mix23.py
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
import re
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from slm.stories import Corpus, marked
from slm.tok import Vocab
from tools import gen_fol_cot, gen_fractions, gen_spelling

DATA_DIR = ROOT / "data"
MIX_DIR = DATA_DIR / "mix"
OUT_DIR = DATA_DIR / "mix23" / "train"
UNI_VOCAB_PATH = (
    ROOT / "runs/diag/words/unigram24k-mix18.json"
    if (ROOT / "runs/diag/words/unigram24k-mix18.json").exists()
    else Path("/home/lucas/agents/slm/runs/diag/words/unigram24k-mix18.json")
)
BENCH_DIR = DATA_DIR / "bench"
HELD_DIR = DATA_DIR / "mix22" / "held"

REFUSAL_SLOP_RE = re.compile(
    r"as an ai language model|developed by openai|i am chatgpt|"
    r"i'm sorry,\s*(?:but\s*)?i\s*(?:can't|cannot)|"
    r"i am not able to provide|i cannot provide|i can't provide",
    re.IGNORECASE,
)

META_FLUFF_START_RE = re.compile(
    r"^(?:the user is asking|user is asking|the user wants|the user is greeting|"
    r"the user said|this is a (?:simple|straightforward|casual|friendly|general|basic)|"
    r"give a (?:clear|brief|short|friendly|concise)|"
    r"i should (?:explain clearly|provide a|give a|answer directly|reply|greet|respond|keep)|"
    r"let me (?:provide|give|answer|explain briefly))",
    re.IGNORECASE,
)

KEEP_UNKNOWN_RE = re.compile(
    r"do not recognize|don't recognize|looks unfamiliar|not a real word|invented word|made-up|niche term|does not match a known word",
    re.IGNORECASE,
)

PASSAGED_OR_EVERYDAY_RE = re.compile(
    r"(?:context:|passage:|story:|read the |based on the (?:text|passage|story)|"
    r"\byou are a \d+|\bact as a\b|\broleplay\b|"
    r"^how do [a-z]+ |^how does (?:the |a |an )?[a-z]+ |^why do [a-z]+ |^why does (?:the |a |an )?[a-z]+ )",
    re.IGNORECASE,
)

POST_LOAD_BOILERPLATE_RE = re.compile(
    r"^<\|think\|>\s*(?:After (?:loading|dynamic fact loading)[^<]{0,160}?(?:loaded facts|compare [^<]+|answer directly|loaded notes)\.?)\s*<\|/think\|>\s*",
    re.IGNORECASE | re.DOTALL,
)

POST_LOAD_PREFIX_RE = re.compile(
    r"^(<\|think\|>)\s*After (?:dynamic fact loading|loading [^:]{1,40}),\s*(?:found in [^:]{1,40}:\s*|using [^:]{1,40}:\s*)?",
    re.IGNORECASE,
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _strip_load_from_answer(ans: str) -> str:
    """Remove `<|load|>...<|/sheet|>` blocks and boilerplate post-load `<|think|>` cleanly,
    preserving any real CoT reasoning (e.g. ScienceQA explanations) inside `<|think|>`."""
    if "<|load|>" not in ans:
        return ans
    last_end = ans.rfind("<|/sheet|>")
    if last_end >= 0:
        rest = ans[last_end + len("<|/sheet|>"):].lstrip()
    else:
        last_res = ans.rfind("<|/res|>")
        if last_res >= 0:
            rest = ans[last_res + len("<|/res|>"):].lstrip()
        else:
            rest = re.sub(r"<\|load\|>[^<]*", "", ans).lstrip()
    rest = POST_LOAD_BOILERPLATE_RE.sub("", rest)
    rest = POST_LOAD_PREFIX_RE.sub(r"\1", rest)
    # Remove any empty think tag left behind
    rest = re.sub(r"<\|think\|>\s*<\|/think\|>\s*", "", rest)
    return rest.strip()


def _format_turns_doc(turns: list[tuple[str, str]]) -> str:
    parts = []
    for i, (u, a) in enumerate(turns):
        head = u.strip() if i == 0 else f"<|user|>\n{u.strip()}"
        parts.append(f"{head}\n<|reply|>\n{a.strip()}")
    return "\n".join(parts) + "\n<|endoftext|>\n"


def clean_corpus_file(
    src_path: Path,
    dst_path: Path,
    *,
    strip_all_loads: bool = False,
    strip_passaged_loads: bool = False,
    scrub_refusals: bool = True,
    strip_meta_fluff: bool = False,
) -> dict:
    """Clean one `<|endoftext|>`-delimited corpus file into `dst_path` (strictly additive)."""
    c = Corpus(str(src_path), raw_utf8=True)
    n_in = len(c)
    kept_docs: list[str] = []
    stats = {
        "src": src_path.name,
        "dst": dst_path.name,
        "in_docs": n_in,
        "out_docs": 0,
        "dropped_refusal": 0,
        "stripped_loads": 0,
        "stripped_fluff": 0,
    }
    for i in range(n_in):
        txt = c[i]
        if not txt.strip():
            continue
        if scrub_refusals and REFUSAL_SLOP_RE.search(txt):
            stats["dropped_refusal"] += 1
            continue
        turns = marked(txt)
        if turns is None:
            # Plain/non-marked document
            if (strip_all_loads or strip_passaged_loads) and "<|load|>" in txt:
                txt = _strip_load_from_answer(txt)
                stats["stripped_loads"] += 1
            kept_docs.append(txt.strip() + "\n<|endoftext|>\n")
            continue

        new_turns: list[tuple[str, str]] = []
        doc_changed = False
        for u, a in turns:
            a_new = a
            if "<|load|>" in a_new:
                should_strip = strip_all_loads
                if not should_strip and strip_passaged_loads:
                    if len(u) > 220 or PASSAGED_OR_EVERYDAY_RE.search(u.strip()):
                        should_strip = True
                if should_strip:
                    a_new = _strip_load_from_answer(a_new)
                    stats["stripped_loads"] += 1
                    doc_changed = True
            if strip_meta_fluff and "<|think|>" in a_new:
                m = re.match(r"^\s*<\|think\|>(.*?)<\|/think\|>\s*(.*)$", a_new, re.S)
                if m:
                    th_body, after = m.group(1).strip(), m.group(2).strip()
                    if (
                        after
                        and not KEEP_UNKNOWN_RE.search(th_body)
                        and META_FLUFF_START_RE.search(th_body)
                        and len(th_body) <= 220
                    ):
                        a_new = after
                        stats["stripped_fluff"] += 1
                        doc_changed = True
            if u.strip() and a_new.strip():
                new_turns.append((u, a_new))
        if new_turns:
            kept_docs.append(_format_turns_doc(new_turns))

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    dst_path.write_text("".join(kept_docs), encoding="utf-8")
    # Remove any stale index beside dst_path so Corpus rebuilds it fresh
    idx_p = Path(str(dst_path) + ".idx.npy")
    if idx_p.exists():
        idx_p.unlink()
    stats["out_docs"] = len(kept_docs)
    return stats


# ---------------------------------------------------------------------------
# In-context no-load contrast corpus generator (4,000 docs, 0 D105 overlap)
# ---------------------------------------------------------------------------

_NC_NAMES_M = (
    "Owen", "Marcus", "Devon", "Mateo", "Victor", "Julian", "Gideon", "Felix",
    "Caleb", "Miles", "Arthur", "Simon", "Grant", "Lucas", "Roman", "Peter",
    "Henry", "Oscar", "Isaac", "Ethan", "Colin", "Bram", "Theo", "Jonas",
    "Milo", "Kieran", "Rowan", "Cedric", "Nolan", "Hugo", "Silas", "Emil",
)
_NC_NAMES_F = (
    "Clara", "Nora", "Elena", "Priya", "Hannah", "Tessa", "Sonia", "Naomi",
    "Nadia", "Iris", "Stella", "Leila", "Eliza", "Maya", "Chloe", "Audrey",
    "Diana", "Grace", "Hazel", "Alice", "Miriam", "Daria", "Lydia", "Freya",
    "Vera", "Sora", "Amina", "Rhea", "Talia", "Maren", "Yara", "Cora",
)
_NC_PLACES = (
    "bakery", "library", "harbor", "greenhouse", "museum", "bookshop",
    "station", "garden", "observatory", "lighthouse", "orchard", "market",
)
_NC_ROOMS = (
    "hallway", "kitchen", "study", "attic", "cellar", "porch",
    "pantry", "studio", "sunroom", "terrace", "workshop", "courtyard",
)
_NC_OBJECTS = (
    "lantern", "compass", "teacup", "journal", "whistle", "scarf",
    "satchel", "umbrella", "thermos", "magnifying glass", "sketchbook", "keychain",
)
_NC_FLAVOR = (
    "They had a wonderful afternoon together.",
    "The weather was crisp and sunny.",
    "Everyone laughed over warm tea afterward.",
    "It was a calm and memorable evening.",
    "They paused to admire the view along the way.",
)
_NC_NOVEL_WORDS = (
    "Vornix", "Blimpet", "Kestrin", "Trelvon", "Dralmok", "Narpel",
    "Plokrin", "Skivorn", "Krendal", "Felnix", "Grombel", "Brixon",
    "Melvorn", "Praxel", "Sornik", "Tarnel", "Velkor", "Drinex",
    "Klomper", "Pelnor", "Vraxen", "Snorvel", "Qelbin", "Zeltrax",
    "Bravik", "Corlen", "Drelin", "Fandor", "Grelik", "Harnel",
    "Jorvik", "Kalmor", "Lendrik", "Morven", "Norval", "Orlent",
    "Pralin", "Quorik", "Ralven", "Seldor", "Torvik", "Ulvren",
)
_NC_NOVEL_DEFS = (
    "a small brass compass used on wooden sailboats",
    "a sweet indigo berry harvested in highland valleys",
    "a folding cedar lantern designed for trail camps",
    "a six-hole silver flute carved by mountain artisans",
    "a woven alpaca cape worn during coastal storms",
    "a pocket glass prism used for sketching rainbows",
    "a ceramic teapot with a curved bamboo handle",
    "a braided linen satchel carried by herbalists",
)
_NC_GENERAL_QAS = (
    ("How do rainbows form?", "Rainbows form when sunlight enters water droplets in the air, refracts, reflects off the back of each droplet, and disperses into its component colors."),
    ("How does the moon affect ocean tides?", "The moon's gravitational pull draws Earth's ocean water slightly toward the side facing the moon and creates a second bulge on the opposite side, producing two high tides and two low tides each day."),
    ("Why is the sky blue during the day?", "Sunlight contains all visible wavelengths, and molecules in Earth's atmosphere scatter shorter blue wavelengths much more strongly than longer red wavelengths."),
    ("How do clouds form?", "Warm moist air rises and cools until water vapor condenses around tiny airborne dust or salt particles, forming millions of microscopic water droplets or ice crystals."),
    ("What causes thunder after lightning?", "A lightning bolt heats the surrounding air almost instantaneously, causing the air to expand explosively and send out a shock wave we hear as thunder."),
    ("How does photosynthesis work?", "Plants capture sunlight with chlorophyll and use that energy to convert water and carbon dioxide into glucose for energy, releasing oxygen into the air."),
    ("Why do seasons change during the year?", "Earth's axis is tilted about 23.5 degrees as it orbits the sun, so each hemisphere leans toward the sun for part of the year (summer) and away during the opposite part (winter)."),
    ("How do echoes happen?", "An echo occurs when sound waves strike a hard, distant surface like a cliff or wall and reflect back to the listener's ears after a brief delay."),
    ("Why does ice float on liquid water?", "When water freezes, its molecules arrange into an open hexagonal crystal lattice that takes up more space and is less dense than liquid water, so ice floats."),
    ("How does a compass point north?", "A compass needle is a lightweight magnetized pointer balanced to spin freely, aligning itself with Earth's magnetic field so its north-seeking pole points toward magnetic north."),
    ("What causes friction between two surfaces?", "Microscopic bumps and intermolecular forces between two surfaces in contact resist sliding motion and convert kinetic energy into heat."),
    ("How do volcanoes erupt?", "Magma formed deep beneath Earth's crust is less dense than surrounding rock and holds dissolved gases; as it rises and pressure drops, expanding gases push lava and ash out through vents."),
    ("Why do stars appear to twinkle?", "Starlight passes through turbulent layers of Earth's atmosphere with varying temperatures and densities, constantly bending the tiny point of light slightly so it seems to flicker."),
    ("How does evaporation cool your skin?", "The fastest, highest-energy water molecules escape from liquid sweat into the air as vapor, lowering the average kinetic energy and temperature of the remaining moisture on your skin."),
    ("What makes a magnet stick to steel?", "A magnet's field aligns magnetic domains inside ferromagnetic metals such as iron and steel, turning the metal into a temporary magnet that attracts strongly."),
    ("How does a lunar eclipse happen?", "A lunar eclipse occurs at full moon when Earth passes directly between the sun and the moon, casting Earth's shadow across the lunar surface."),
    ("Why do autumn leaves change color?", "As days shorten and temperatures drop, deciduous trees stop producing green chlorophyll, revealing yellow and orange carotenoids and sometimes producing red anthocyanins."),
    ("How do birds navigate during migration?", "Migratory birds combine several cues, including Earth's magnetic field, the positions of the sun and stars, visual landmarks, and learned wind patterns."),
    ("Why does salt melt ice on roads?", "Dissolved salt ions interfere with water molecules forming a solid crystal lattice, lowering water's freezing point so ice melts at temperatures below 0 degrees Celsius."),
    ("How do sound waves travel?", "Sound travels as longitudinal pressure waves — alternating compressions and rarefactions — passing from molecule to molecule through air, water, or solids."),
    ("What causes earthquakes?", "Tectonic plates in Earth's outer shell slowly grind past or push against one another, building up stress along faults until the rock snaps and releases seismic waves."),
    ("How do fossils form?", "When an organism is buried quickly in sediment after death, its soft parts decay while minerals slowly replace or cast its hard bones or shells over millions of years."),
    ("Why do hot air balloons rise?", "Heating the air inside the balloon makes it expand and become less dense than the cooler outside air, generating an upward buoyant force greater than the balloon's weight."),
    ("How does static electricity build up?", "Rubbing two different insulating materials together transfers electrons from one surface to the other, leaving one positively charged and the other negatively charged."),
    ("Why does metal feel colder than wood at room temperature?", "Metal conducts heat away from your warm hand much faster than wood does, even when both objects are at the exact same room temperature."),
    ("How do glaciers shape valleys?", "Slow-moving rivers of thick ice pluck rocks from the ground and grind the bedrock underneath, carving wide U-shaped valleys over thousands of years."),
    ("What is the water cycle?", "Solar heat evaporates water from oceans and land; vapor rises and condenses into clouds, falls back as rain or snow, and flows through rivers and groundwater back to the sea."),
    ("Why do we see lightning before we hear thunder?", "Light travels nearly a million times faster through air than sound does, so the flash reaches your eyes almost instantly while the sound wave arrives seconds later."),
    ("How do bees make honey?", "Bees collect floral nectar, mix it with enzymes in their honey stomachs, pass it between worker bees, deposit it in wax cells, and fan it with their wings until excess water evaporates."),
    ("Why do objects fall at the same rate in a vacuum?", "Gravity pulls heavier objects with more force, but their greater mass resists acceleration by the exact same factor, so without air resistance all objects accelerate equally."),
)


def build_in_context_noload_corpus(out_path: Path, n_docs: int = 4000, seed: int = 20262302) -> dict:
    """Generate 4,000 strictly D105-clean 0-load contrast docs across 4 families:
      - 1,600 in-context kinship stories (explicit text-over-gender included!)
      - 1,000 in-context room/object tracking stories
      - 800 everyday general-knowledge QAs (0 loads!)
      - 600 capitalized novel-word honest-unknown + teach-and-recall dialogues (0 loads!)"""
    r = random.Random(seed)
    ban_8 = gen_fol_cot._load_bench_8grams(BENCH_DIR)
    docs: list[str] = []
    counts = {"kinship": 0, "tracking": 0, "general": 0, "novel_unknown": 0}
    seen_p: set[str] = set()

    def _emit_if_clean(turns: list[tuple[str, str]], key: str) -> bool:
        p0 = turns[0][0]
        if p0 in seen_p:
            return False
        blob = " ".join(u + " " + a for u, a in turns)
        if gen_fol_cot._has_8gram_hit(blob, ban_8):
            return False
        seen_p.add(p0)
        docs.append(_format_turns_doc(turns))
        counts[key] += 1
        return True

    # 1. 3,000 in-context multi-hop kinship stories (0 loads!)
    kin_patterns = (
        ("father", "father", "grandfather", "m", "m"),
        ("mother", "mother", "grandmother", "f", "f"),
        ("father", "mother", "grandmother", "m", "f"),
        ("mother", "father", "grandfather", "f", "m"),
        ("brother", "son", "nephew", "m", "m"),
        ("sister", "daughter", "niece", "f", "f"),
        ("brother", "daughter", "niece", "m", "f"),
        ("sister", "son", "nephew", "f", "m"),
        ("father", "brother", "uncle", "m", "m"),
        ("mother", "sister", "aunt", "f", "f"),
        ("son", "brother", "son", "m", "m"),
        ("daughter", "sister", "daughter", "f", "f"),
        ("son", "sister", "daughter", "m", "f"),
        ("daughter", "brother", "son", "f", "m"),
    )
    while counts["kinship"] < 3000:
        r1, r2, comp, g1, g2 = r.choice(kin_patterns)
        # 18% text-over-name-gender to reinforce FF-03 in marked corpus too!
        flip = r.random() < 0.18
        if flip:
            a, b, c = r.sample(_NC_NAMES_M + _NC_NAMES_F, 3)
        else:
            m_pick = r.sample(_NC_NAMES_M, 3)
            f_pick = r.sample(_NC_NAMES_F, 3)
            a = r.choice((m_pick[0], f_pick[0]))
            b = m_pick[1] if g1 == "m" else f_pick[1]
            c = m_pick[2] if g2 == "m" else f_pick[2]
        pl1, pl2 = r.sample(_NC_PLACES, 2)
        flav = r.choice(_NC_FLAVOR)
        s1 = r.choice((
            f"{a} walked to the {pl1} with {r.choice(('his', 'her')) if flip else ('his' if a in _NC_NAMES_M else 'her')} {r1}, {b}.",
            f"{b} is {a}'s {r1}, and they met near the {pl1}.",
        ))
        s2 = r.choice((
            f"Later, {b} invited {'his' if g1 == 'm' else 'her'} {r2} {c} to the {pl2}.",
            f"{c}, who is {b}'s {r2}, joined them at the {pl2}.",
        ))
        sents = [s1, s2, flav] if r.random() < 0.70 else [s2, s1, flav]
        q = r.choice((
            f"How is {c} related to {a}?",
            f"What is {c}'s relationship to {a}?",
            f"Who is {c} to {a}?",
        ))
        prompt = " ".join(sents) + " " + q
        note1 = f" (stated as {r1})" if (flip and ((b in _NC_NAMES_M and g1 == "f") or (b in _NC_NAMES_F and g1 == "m"))) else ""
        note2 = f" (stated as {r2})" if (flip and ((c in _NC_NAMES_M and g2 == "f") or (c in _NC_NAMES_F and g2 == "m"))) else ""
        think = f"All facts are in the story; no load needed. From the story, trace {a} to {c}: {b} is {r1}{note1}; {c} is {r2}{note2}, so {comp}. Reached {c}: {comp}."
        _emit_if_clean([(prompt, f"<|think|>{think}<|/think|>{comp}")], "kinship")

    # 2. 2,100 in-context room & object tracking stories (0 loads!)
    while counts["tracking"] < 2100:
        p1, p2 = r.sample(_NC_NAMES_M + _NC_NAMES_F, 2)
        r1, r2, r3 = r.sample(_NC_ROOMS, 3)
        obj1, obj2 = r.sample(_NC_OBJECTS, 2)
        drop_case = r.random() < 0.45
        if drop_case:
            story = (
                f"{p1} entered the {r1} and picked up the {obj1}. "
                f"{p2} walked into the {r3} carrying the {obj2}. "
                f"{p1} carried the {obj1} to the {r2} and left the {obj1} there. "
                f"Afterward, {p1} moved to the {r3}."
            )
            prompt = f"{story} Where is the {obj1} now?"
            think = (
                f"All facts are in the story; no load needed. "
                f"{p1} picked up the {obj1} in the {r1}, brought it to the {r2}, and dropped it in the {r2}. "
                f"Moving to the {r3} afterward did not move the {obj1}, so it stayed in the {r2}."
            )
            ans = f"in the {r2}"
        else:
            story = (
                f"{p1} went to the {r1} and grabbed the {obj1}. "
                f"{p2} stayed in the {r2} with the {obj2}. "
                f"{p1} walked from the {r1} to the {r3} while still holding the {obj1}."
            )
            prompt = f"{story} Where is the {obj1} now?"
            think = (
                f"All facts are in the story; no load needed. "
                f"{p1} grabbed the {obj1} in the {r1} and carried it to the {r3} without dropping it, so the {obj1} is in the {r3}."
            )
            ans = f"in the {r3}"
        _emit_if_clean([(prompt, f"<|think|>{think}<|/think|>{ans}")], "tracking")

    # 3. 800 everyday general-knowledge 0-load QAs (varied phrasings, never fires `<|load|>`)
    wrappers = (
        "{q}",
        "Can you explain briefly: {q}",
        "In a sentence or two, {q_lo}",
        "Quick question: {q}",
        "Tell me directly, {q_lo}",
        "Without looking anything up, {q_lo}",
        "Simply put, {q_lo}",
        "Please answer concisely: {q}",
        "Hey, {q_lo}",
        "I'm curious: {q_lo}",
        "Explain this simply: {q}",
        "Briefly: {q_lo}",
        "Just wondering, {q_lo}",
        "Help me understand: {q_lo}",
        "Give a short answer: {q}",
        "Can you tell me: {q_lo}",
        "Answer in plain English: {q}",
        "Could you explain: {q_lo}",
        "In plain words, {q_lo}",
        "Do you know: {q_lo}",
        "One quick science question: {q}",
        "Explain how this works: {q}",
        "Short explanation please: {q}",
        "Remind me: {q_lo}",
        "Quick recap: {q_lo}",
        "How would you explain this: {q}",
        "Tell me about this: {q}",
    )
    gen_cands = []
    for q, a in _NC_GENERAL_QAS:
        q_lo = q[0].lower() + q[1:]
        for w_tpl in wrappers:
            gen_cands.append((w_tpl.format(q=q, q_lo=q_lo), a))
    r.shuffle(gen_cands)
    for prompt, ans in gen_cands:
        if counts["general"] >= 800:
            break
        if r.random() < 0.45:
            reply = f"<|think|>This is general knowledge; answer directly with no load needed.<|/think|>{ans}"
        else:
            reply = ans
        _emit_if_clean([(prompt, reply)], "general")

    # 4. 600 capitalized novel/invented word honest-unknown 0-load + teach-and-recall dialogues
    q_templates = (
        "What is a {w}?",
        "What does {w} mean?",
        "Can you define {w}?",
        "Do you know what a {w} is?",
        "Have you ever heard of a {w}?",
        "Tell me what {w} means.",
        "Explain what a {w} is.",
        "What is the meaning of {w}?",
        "Could you tell me what a {w} is?",
        "What does the word {w} refer to?",
        "Do you know what {w} means?",
        "Can you tell me about a {w}?",
        "Please explain {w}.",
        "Define {w} for me.",
        "Wait, what is a {w}?",
    )
    novel_pairs = [(w, t) for w in _NC_NOVEL_WORDS for t in q_templates]
    r.shuffle(novel_pairs)
    for nw, tpl in novel_pairs:
        if counts["novel_unknown"] >= 600:
            break
        p1 = tpl.format(w=nw)
        th1 = f"'{nw}' is not a word or concept I recognize, and no context defines it. No load is needed; I should admit I don't know instead of guessing."
        a1 = r.choice((
            f"I don't know what {nw} means — it's not a word I recognize. If it's a new or made-up term, tell me what it means and I'll remember it.",
            f"I'm not familiar with '{nw}' and don't want to guess. Could you tell me what a {nw} is?",
            f"I don't recognize the word {nw}. Is it an invented term or a typo? Feel free to define it for me.",
        ))
        turns = [(p1, f"<|think|>{th1}<|/think|>{a1}")]
        if r.random() < 0.60:
            defn = r.choice(_NC_NOVEL_DEFS)
            p2 = f"A {nw} is {defn}. Now tell me, what is a {nw}?"
            th2 = f"The user just defined {nw} in this conversation as {defn}; answer directly without loading."
            a2 = f"A {nw} is {defn}."
            turns.append((p2, f"<|think|>{th2}<|/think|>{a2}"))
        _emit_if_clean(turns, "novel_unknown")

    r.shuffle(docs)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("".join(docs), encoding="utf-8")
    idx_p = Path(str(out_path) + ".idx.npy")
    if idx_p.exists():
        idx_p.unlink()
    return {"out_docs": len(docs), "counts": counts}


# ---------------------------------------------------------------------------
# Token-length measurement & balanced manifest builder
# ---------------------------------------------------------------------------

def measure_corpus_stats(path: Path, tok: Vocab, sample_n: int = 1500) -> dict:
    c = Corpus(str(path), raw_utf8=True)
    n_docs = len(c)
    while n_docs > 0 and not c[n_docs - 1].strip():
        n_docs -= 1
    assert n_docs > 0, f"Empty corpus: {path}"
    rng = random.Random(202623)
    idxs = list(range(n_docs)) if n_docs <= sample_n else rng.sample(range(n_docs), sample_n)
    tot_toks = 0
    ans_toks = 0
    for idx in idxs:
        txt = c[idx]
        t_all = len(tok.enc(txt))
        tot_toks += t_all
        turns = marked(txt)
        if turns:
            ans_toks += sum(len(tok.enc(a)) for _, a in turns)
        else:
            ans_toks += t_all
    avg_tok = round(tot_toks / len(idxs), 1)
    avg_ans = round(ans_toks / len(idxs), 1)
    tokens_m = round((avg_tok * n_docs) / 1e6, 2)
    return {
        "end": n_docs,
        "tok_per_text": avg_tok,
        "tok_per_text_full": avg_tok,
        "ans_tok_per_text": avg_ans,
        "tokens_M": max(tokens_m, 0.01),
        "sha256": _sha256(path),
    }


def _rebalance_manifest(
    base_manifest_path: Path,
    out_manifest_path: Path,
    *,
    format_desc: str,
    file_overrides: dict[str, tuple[str, dict]],  # old_basename -> (new_rel_path, stats)
    new_parts: list[dict],
    rep_cap_60k: float,
    story_tokens_M_budget: float = 2162.0,  # 60k steps * 65536 tok/step * 0.55 story-share
    anneal_star_cap: float | None = None,
) -> dict:
    spec = json.loads(base_manifest_path.read_text(encoding="utf-8"))
    parts_out: list[dict] = []
    capped_log = []

    for p in spec["parts"]:
        p2 = dict(p)
        bname = Path(p2["file"]).name
        # Skip old fractions & spelling — replaced by upgraded mix23 versions in `new_parts`
        if bname in ("fractions_cot-train.txt", "spelling_cot_v2-train.txt"):
            continue
        if bname in file_overrides:
            new_rel, st = file_overrides[bname]
            p2["file"] = new_rel
            p2["start"] = 0
            p2["end"] = st["end"]
            p2["tok_per_text"] = st["tok_per_text"]
            p2["tok_per_text_full"] = st["tok_per_text_full"]
            p2["ans_tok_per_text"] = st["ans_tok_per_text"]
            p2["tokens_M"] = st["tokens_M"]
            p2["sha256"] = st["sha256"]
            p2["raw_utf8"] = True
            if "dm_loads" in p2 and "clean" in new_rel:
                p2.pop("dm_loads", None)
                p2["name"] = p2["name"].replace(" [+dM <load>]", " [mix23 clean]")
        # Enforce strict small-set repetition cap (exempt curated 15-doc anchor `user_exemplars-train.txt`, gently trimmed)
        if bname == "user_exemplars-train.txt":
            p2["share"] = round(min(float(p2["share"]), 0.0250), 4)
        elif anneal_star_cap is not None and bname == "star_winners_clean-train.txt":
            old_s = float(p2["share"])
            if old_s > anneal_star_cap:
                p2["share"] = round(anneal_star_cap, 4)
                capped_log.append((bname, old_s, p2["share"]))
        else:
            tm = max(float(p2.get("tokens_M", 0.01)), 0.01)
            max_share = (rep_cap_60k * tm / story_tokens_M_budget) * 100.0
            old_s = float(p2["share"])
            if old_s > max_share:
                p2["share"] = round(max(0.0100, max_share), 4)
                capped_log.append((bname, old_s, p2["share"]))
        parts_out.append(p2)

    # Append our 4 new/upgraded mix23 corpora (also respecting the repetition cap!)
    for np_item in new_parts:
        np2 = dict(np_item)
        tm = max(float(np2.get("tokens_M", 0.01)), 0.01)
        max_share = (rep_cap_60k * tm / story_tokens_M_budget) * 100.0
        if float(np2["share"]) > max_share:
            old_s = float(np2["share"])
            np2["share"] = round(max(0.0100, max_share), 4)
            capped_log.append((Path(np2["file"]).name, old_s, np2["share"]))
        parts_out.append(np2)

    # Redistribute any surplus/deficit proportionally across large diverse high-quality corpora (tokens_M >= 20, < 4x rep)
    cur_sum = sum(float(p["share"]) for p in parts_out)
    diff = 100.0 - cur_sum
    big_idxs = [
        i for i, p in enumerate(parts_out)
        if float(p.get("tokens_M", 0.0)) >= 20.0
           and ((story_tokens_M_budget * (float(p["share"]) / 100.0)) / max(float(p.get("tokens_M", 1.0)), 1.0)) < 5.0
    ]
    assert big_idxs, "No large corpora eligible for share redistribution"
    big_total = sum(float(parts_out[i]["share"]) for i in big_idxs)
    for i in big_idxs:
        w = float(parts_out[i]["share"]) / big_total
        parts_out[i]["share"] = round(float(parts_out[i]["share"]) + diff * w, 4)

    # Exact 4-decimal closure on the single largest part (`climbmix_ext-train.txt` or max-tokens_M part)
    rem = round(100.0 - sum(float(p["share"]) for p in parts_out), 4)
    anchor_i = max(big_idxs, key=lambda i: float(parts_out[i].get("tokens_M", 0.0)))
    parts_out[anchor_i]["share"] = round(float(parts_out[anchor_i]["share"]) + rem, 4)
    final_sum = round(sum(float(p["share"]) for p in parts_out), 4)
    assert final_sum == 100.0, f"Manifest share sum mismatch: {final_sum}"

    out_spec = {
        "format": format_desc,
        "raw_utf8": True,
        "total_share": 100.0,
        "parts": parts_out,
    }
    out_manifest_path.write_text(json.dumps(out_spec, indent=2) + "\n", encoding="utf-8")
    return {
        "manifest": out_manifest_path.name,
        "n_parts": len(parts_out),
        "sum_share": final_sum,
        "n_capped": len(capped_log),
        "capped_top": capped_log[:12],
    }


def main() -> int:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tok = Vocab.load_file(str(UNI_VOCAB_PATH))
    print(f"[mix23] Loaded Unigram vocab ({len(tok)} tokens)")

    # 1. Generate 4 upgraded/new corpora in data/mix23/train/
    print("[mix23] 1/5 Generating fractions_cot_v2-train.txt (50,000 docs)...")
    frac_path = OUT_DIR / "fractions_cot_v2-train.txt"
    frac_recs = gen_fractions.generate_dataset(50000, seed=2026231, split="train", stage=2, multi_turn_rate=0.15)
    with frac_path.open("w", encoding="utf-8") as f:
        for rec in frac_recs:
            f.write(rec["marked"])
    # Verify 0 overlap with held fractions!
    held_frac_p = HELD_DIR / "fractions_cot-held.jsonl"
    if held_frac_p.exists():
        held_keys = {json.loads(ln)["key"] for ln in held_frac_p.read_text().splitlines() if ln.strip()}
        train_keys = {rec["key"] for rec in frac_recs}
        assert train_keys.isdisjoint(held_keys), f"Fractions held overlap: {len(train_keys & held_keys)}"
    frac_st = measure_corpus_stats(frac_path, tok)
    print(f"  -> fractions_cot_v2: {frac_st['end']} docs, {frac_st['tok_per_text']} tok/doc, {frac_st['tokens_M']}M tok")

    print("[mix23] 2/5 Generating spelling_cot_v3-train.txt (60,000 docs, cover_all_train=True)...")
    spell_path = OUT_DIR / "spelling_cot_v3-train.txt"
    spell_recs = gen_spelling.generate_dataset(
        60000, seed=2026232, split="train", multi_turn_rate=0.12, cover_all_train=True
    )
    with spell_path.open("w", encoding="utf-8") as f:
        for rec in spell_recs:
            f.write(rec["marked"])
    held_spell_p = HELD_DIR / "spelling_cot-held.jsonl"
    if held_spell_p.exists():
        held_words = {
            json.loads(ln).get("meta", {}).get("word", "").lower()
            for ln in held_spell_p.read_text().splitlines() if ln.strip()
        } - {""}
        train_words = {rec.get("meta", {}).get("word", "").lower() for rec in spell_recs} - {""}
        assert train_words.isdisjoint(held_words), f"Spelling held overlap: {len(train_words & held_words)}"
        print(f"  -> spelling_cot_v3 unique train words covered: {len(train_words)} (0 held overlap)")
    spell_st = measure_corpus_stats(spell_path, tok)
    print(f"  -> spelling_cot_v3: {spell_st['end']} docs, {spell_st['tok_per_text']} tok/doc, {spell_st['tokens_M']}M tok")

    print("[mix23] 3/5 Generating fol_syllogism_cot-train.txt (25,000 docs, SAT-verified, D105-clean)...")
    fol_path = OUT_DIR / "fol_syllogism_cot-train.txt"
    fol_docs, fol_gen_st = gen_fol_cot.generate_fol_dataset(n_docs=25000, seed=2026233, bench_dir=BENCH_DIR)
    fol_path.write_text("".join(fol_docs), encoding="utf-8")
    fol_st = measure_corpus_stats(fol_path, tok)
    print(f"  -> fol_syllogism_cot: {fol_st['end']} docs ({fol_gen_st['labels']}), {fol_st['tok_per_text']} tok/doc, {fol_st['tokens_M']}M tok")

    print("[mix23] 4/5 Generating in_context_noload_contrast-train.txt (6,500 docs, D105-clean)...")
    nc_path = OUT_DIR / "in_context_noload_contrast-train.txt"
    nc_gen_st = build_in_context_noload_corpus(nc_path, n_docs=6500, seed=2026234)
    nc_st = measure_corpus_stats(nc_path, tok)
    print(f"  -> in_context_noload_contrast: {nc_st['end']} docs ({nc_gen_st['counts']}), {nc_st['tok_per_text']} tok/doc, {nc_st['tokens_M']}M tok")

    # 2. Clean mix22 bogus-<load>, meta-fluff, and refusal-slop files into data/mix23/train/
    print("[mix23] 5/5 Cleaning mix22 corpora into data/mix23/train/ (strictly additive)...")
    mix22_tr = DATA_DIR / "mix22" / "train"
    clean_specs = [
        # (src_name, dst_name, strip_all_loads, strip_passaged_loads, scrub_refusals, strip_meta_fluff)
        ("qasc_dm-train.txt", "qasc_clean-train.txt", True, False, True, False),
        ("sciq_dm-train.txt", "sciq_clean-train.txt", True, False, True, False),
        ("scienceqa_text_cot_dm-train.txt", "scienceqa_text_cot_clean-train.txt", True, False, True, False),
        ("dolly_dm-train.txt", "dolly_clean-train.txt", True, False, True, False),
        ("hotpotqa_dm_v2-train.txt", "hotpotqa_dm_v3-train.txt", False, True, True, False),
        ("hotpot_clues_cot_dm_v2-train.txt", "hotpot_clues_cot_dm_v3-train.txt", False, True, True, False),
        ("smolchat_unified_dm-train.txt", "smolchat_unified_clean-train.txt", False, True, True, False),
        ("smoltalk2_chat_unified_dm-train.txt", "smoltalk2_chat_unified_clean-train.txt", False, True, True, False),
        ("alpaca_cleaned_unified_dm-train.txt", "alpaca_cleaned_unified_clean-train.txt", False, True, True, False),
        ("smoltalk2_think_unified_dm-train.txt", "smoltalk2_think_unified_clean-train.txt", False, True, True, False),
        ("oasst1_dm-train.txt", "oasst1_clean-train.txt", False, True, True, False),
        ("olmicro_wiki_to_rcqa-train.txt", "olmicro_wiki_to_rcqa_clean-train.txt", False, True, True, False),
        ("assistant_cot_chat-train.txt", "assistant_cot_chat_clean-train.txt", False, False, True, True),
        ("wildchat-train.txt", "wildchat_clean-train.txt", False, False, True, False),
        ("arena_pref-train.txt", "arena_pref_clean-train.txt", False, False, True, False),
        ("helpsteer3-train.txt", "helpsteer3_clean-train.txt", False, False, True, False),
        ("helpsteer2-train.txt", "helpsteer2_clean-train.txt", False, False, True, False),
        ("oasst2-train.txt", "oasst2_clean-train.txt", False, False, True, False),
        ("stackexchange-train.txt", "stackexchange_clean-train.txt", False, False, True, False),
        ("eli5-train.txt", "eli5_clean-train.txt", False, False, True, False),
        ("race-train.txt", "race_clean-train.txt", False, False, True, False),
        ("norobots-train.txt", "norobots_clean-train.txt", False, False, True, False),
    ]
    file_overrides: dict[str, tuple[str, dict]] = {}
    clean_reports = []
    for src_nm, dst_nm, s_all, s_pas, s_ref, s_fluff in clean_specs:
        src_p = mix22_tr / src_nm
        dst_p = OUT_DIR / dst_nm
        rep = clean_corpus_file(
            src_p, dst_p,
            strip_all_loads=s_all,
            strip_passaged_loads=s_pas,
            scrub_refusals=s_ref,
            strip_meta_fluff=s_fluff,
        )
        st = measure_corpus_stats(dst_p, tok)
        file_overrides[src_nm] = (f"../mix23/train/{dst_nm}", st)
        clean_reports.append(rep)
        print(
            f"  cleaned {src_nm:38s} -> {dst_nm:38s} "
            f"docs={rep['out_docs']:6d}/{rep['in_docs']:6d} "
            f"ref_drop={rep['dropped_refusal']:3d} load_strip={rep['stripped_loads']:4d} fluff_strip={rep['stripped_fluff']:3d}"
        )

    def _make_new_parts(sh_frac: float, sh_spell: float, sh_fol: float, sh_nc: float) -> list[dict]:
        return [
            {
                "name": "Procedural Fractions CoT v2 (explicit gcd, long-div, common-denom, exact word transfers)",
                "file": "../mix23/train/fractions_cot_v2-train.txt",
                "start": 0,
                "how": "qa",
                "share": sh_frac,
                "source": "slm/tools/gen_fractions.py:mix23-v2",
                "chat": True,
                "raw_utf8": True,
                **frac_st,
            },
            {
                "name": "Procedural Spelling CoT v3 (100% Unigram train-word coverage + unified numbered unpack)",
                "file": "../mix23/train/spelling_cot_v3-train.txt",
                "start": 0,
                "how": "qa",
                "share": sh_spell,
                "source": "slm/tools/gen_spelling.py:mix23-v3",
                "chat": True,
                "raw_utf8": True,
                **spell_st,
            },
            {
                "name": "Procedural FOL & Syllogism CoT (SAT-verified 33/33/33 True/False/Uncertain, D105-clean)",
                "file": "../mix23/train/fol_syllogism_cot-train.txt",
                "start": 0,
                "how": "qa",
                "share": sh_fol,
                "source": "slm/tools/gen_fol_cot.py:mix23-v1",
                "chat": True,
                "raw_utf8": True,
                **fol_st,
            },
            {
                "name": "In-Context & General-Knowledge Zero-Load Contrast + Novel-Word Honesty (D105-clean)",
                "file": "../mix23/train/in_context_noload_contrast-train.txt",
                "start": 0,
                "how": "qa",
                "share": sh_nc,
                "source": "slm/tools/build_mix23.py:noload-contrast-v1",
                "chat": True,
                "raw_utf8": True,
                **nc_st,
            },
        ]

    # 3. Build all 3 balanced mix23 manifests
    m_train = _rebalance_manifest(
        MIX_DIR / "mix22-train.json",
        MIX_DIR / "mix23-train.json",
        format_desc="mix23 Stage-1/2a raw-UTF-8 corpus: mix22 + FF-02/08/16 clean loads, zero refusal-slop, FOL/Fractions-v2/Spelling-v3/NoLoad-Contrast & <=14.5x small-set repetition cap",
        file_overrides=file_overrides,
        new_parts=_make_new_parts(1.40, 1.40, 1.10, 0.42),
        rep_cap_60k=14.5,
    )
    m_anneal = _rebalance_manifest(
        MIX_DIR / "mix22-anneal.json",
        MIX_DIR / "mix23-anneal.json",
        format_desc="mix23 Stage-2c anneal raw-UTF-8 corpus: mix22-anneal + FF-02/08/16 clean loads, zero refusal-slop, FOL/Fractions-v2/Spelling-v3/NoLoad-Contrast & <=15x small-set repetition cap",
        file_overrides=file_overrides,
        new_parts=_make_new_parts(1.60, 1.60, 1.35, 0.45),
        rep_cap_60k=15.0,
        anneal_star_cap=0.65,
    )
    m_long = _rebalance_manifest(
        MIX_DIR / "mix22-longctx-anneal.json",
        MIX_DIR / "mix23-longctx-anneal.json",
        format_desc="mix23 32k-context extension anneal corpus: 28% long-ctx PDFs/code/math + mix23 FF-02/08/16 clean loads, zero refusal-slop, FOL/Fractions-v2/Spelling-v3/NoLoad-Contrast & <=15x cap",
        file_overrides=file_overrides,
        new_parts=_make_new_parts(1.20, 1.20, 1.00, 0.40),
        rep_cap_60k=15.0,
        anneal_star_cap=0.65,
    )

    # 4. End-to-end Corpus load verification across all 3 manifests
    print("[mix23] Verifying Corpus(...) loading across all 3 manifests...")
    for mp in (MIX_DIR / "mix23-train.json", MIX_DIR / "mix23-anneal.json", MIX_DIR / "mix23-longctx-anneal.json"):
        c = Corpus(str(mp))
        assert len(c) > 100000
        rng = random.Random(7)
        for _ in range(30):
            s = c[rng.randrange(len(c))]
            assert isinstance(s, str) and len(s) > 0
        print(f"  OK {mp.name}: len={len(c):,} docs, sum=100.0000%")

    summary = {
        "elapsed_s": round(time.time() - t0, 1),
        "manifests": [m_train, m_anneal, m_long],
        "new_corpora": {
            "fractions_cot_v2": frac_st,
            "spelling_cot_v3": spell_st,
            "fol_syllogism_cot": {**fol_st, **fol_gen_st},
            "in_context_noload_contrast": {**nc_st, **nc_gen_st},
        },
        "cleaned_files": clean_reports,
    }
    (OUT_DIR / "mix23_build_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[mix23] DONE in {summary['elapsed_s']}s! Summary -> {OUT_DIR / 'mix23_build_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
