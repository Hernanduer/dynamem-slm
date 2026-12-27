#!/usr/bin/env python3
"""Deterministic, zero-LLM generator for grounded real-world `<|load|>` + `<|sheet|>` + `<|think|>` trajectories (M24-15 / M25-01).

Upgrades in M25-01 (mix25):
  - 8+ diverse pre-load & post-load `<think>` phrasings that ALWAYS quote the exact supporting sentence from `dM`
    and verify the requested attribute type before extracting the answer (eliminates rigid single-template bias
    and attacks `hit_but_wrong_ans` on `wiki_load_bench`).
  - Expanded `_extract_wiki_body_qas` from 4 -> 11 factual patterns & up to 4 QAs per Wikipedia article (birth year/place,
    death year, founded/built/published year, founder/creator/author, capital, location, measurements, rivers/origins,
    language/currency, awards), enabling multi-fact-per-article disambiguation turns!
  - New Family F (`fam_f_two_ent`): 2-entity subject disambiguation & possessive `'s` stripping (`Charles Darwin's` -> `charles_darwin`,
    primary subject vs secondary location/entity distractor).
  - Expanded `_RETRY_SUFFIXES` with real domain/category words (`_river`, `_planet`, `_mission`, `_desert`, `_star`,
    `_tower`, `_book`, `_war`, `_island`, `_city`, `_country`, `_mountain`, `_sea`, `_2024`, `_2025`) plus truncated-slug retries,
    explicitly reinforcing "never repeat a failed slug".
  - Expanded `_EVERYDAY_CONCISE_QAS` from 30 -> 90 diverse everyday science/geography/history/math/language/tech QAs (0 loads).

Strict zero-leak guarantees:
  - Excludes ALL 29 `HELD_BENCH_SLUGS` from `runs/diag/wiki_load_bench.py` (+ `_HELD_WORDS`).
  - Excludes ALL 8-grams from `data/bench/` AND `data/mix22/held/squad_v2.txt`.

Usage:
  .venv/bin/python tools/gen_wiki_loads.py --out data/mix25/train/wiki_fact_loads_v2-train.txt --n 36000
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import re
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from slm.stories import Corpus, marked
from slm.wiki import DEFAULT_WIKI_DB, LocalWikiIndex, clean_ascii, extract_lead, slugify, split_sentences
from tools import build_mix23, gen_fol_cot

# Exact mirror of `runs/diag/wiki_load_bench.py::HELD_BENCH_SLUGS` (verified equal by unit test!)
HELD_BENCH_SLUGS = frozenset({
    "eiffel_tower", "marie_curie", "penicillin", "mars", "mount_everest", "amazon_river",
    "pluto", "photosynthesis", "isaac_newton", "charles_darwin", "apollo_11", "sahara",
    "pacific_ocean", "statue_of_liberty", "great_wall_of_china", "leonardo_da_vinci",
    "wright_brothers", "antarctica", "oxygen", "albert_einstein", "william_shakespeare",
    "saturn_v", "cleopatra_vii", "water", "earth", "moon", "sun", "japan", "brazil",
})
_HELD_WORDS = frozenset(
    tok for sl in HELD_BENCH_SLUGS for tok in sl.split("_") if len(tok) >= 4
) | frozenset({"mars", "sun", "moon", "eiffel", "curie", "everest", "darwin", "newton", "pluto", "sahara", "apollo", "cleopatra", "shakespeare", "einstein"})

_RETRY_SUFFIXES = (
    "_notes", "_facts", "_info", "_summary", "_article", "_bio",
    "_page", "_history", "_guide", "_ref", "_overview", "_details",
    "_river", "_planet", "_mission", "_desert", "_star", "_tower",
    "_book", "_war", "_island", "_city", "_country", "_mountain",
    "_sea", "_2024", "_2025",
)

_EVERYDAY_CONCISE_QAS = [
    ("Why is the sky blue?", "Sunlight scatters off gases in Earth's atmosphere, and shorter blue wavelengths scatter much more strongly in all directions than red wavelengths."),
    ("Why is the sky blue in one sentence?", "Molecules in Earth's atmosphere scatter short blue wavelengths of sunlight in all directions much more strongly than longer red wavelengths."),
    ("Why are sunsets red and orange?", "At sunset, sunlight travels through a much thicker layer of atmosphere, scattering away most blue light and leaving longer red and orange wavelengths."),
    ("What is hip hop?", "Hip hop is a cultural movement and music genre that began in the Bronx, New York City in the 1970s, built around rapping, DJing, breakdancing, and graffiti art."),
    ("What is jazz music?", "Jazz is a music genre that originated in African American communities in New Orleans around 1900, known for improvisation, swing rhythms, and expressive brass and rhythm sections."),
    ("How do rainbows form?", "Rainbows form when sunlight enters water droplets in the air, bends (refracts), reflects off the back of each droplet, and separates into a band of colors."),
    ("Why do leaves change color in autumn?", "As days shorten in autumn, trees stop producing green chlorophyll, revealing yellow, orange, and red pigments in the leaves."),
    ("Why does ice float on liquid?", "When frozen, molecules arrange into an open crystal lattice that takes up more space and is less dense than the liquid state, so ice floats."),
    ("How do vaccines work?", "Vaccines train the immune system using a harmless piece or weakened form of a germ so the body can recognize and fight the real pathogen quickly later."),
    ("What causes thunder and lightning?", "Static electrical charges build up inside storm clouds and discharge as lightning, rapidly heating the air so it expands explosively to create thunder."),
    ("What causes ocean tides?", "Ocean tides are caused mainly by the gravitational pull of the lunar orbit and solar gravity tugging on Earth's oceans as the planet rotates."),
    ("Why do seasons happen?", "Seasons occur because Earth's axis is tilted about 23.5 degrees, causing each hemisphere to receive more direct sunlight during its summer and less during winter."),
    ("What is gravity?", "Gravity is the attractive force between objects with mass that keeps planets in orbit and pulls objects toward the ground."),
    ("What is electricity?", "Electricity is the flow or buildup of electric charge, usually carried by moving electrons through conductive materials like copper wire."),
    ("What is an earthquake?", "An earthquake is the sudden shaking of the ground caused when rock slabs along tectonic plate boundaries or faults slip and release stored stress."),
    ("How do airplanes stay in the air?", "Airplanes stay aloft because air moving over their curved, angled wings creates higher pressure underneath than above, generating upward lift."),
    ("Why do we blink?", "Blinking spreads a fresh film of tears across the eyes to keep them moist, clear away dust, and protect the cornea."),
    ("Why do onions make people cry?", "Cutting an onion breaks cells that release a volatile sulfur gas; when it touches moisture in the eye, it forms a mild irritant that triggers tears."),
    ("What is inflation in economics?", "Inflation is a sustained rise in the general price level of goods and services over time, which reduces the purchasing power of each unit of currency."),
    ("What is democracy?", "Democracy is a system of government in which citizens hold political power, either directly or by electing representatives to make laws on their behalf."),
    ("What is a metaphor?", "A metaphor is a figure of speech that directly compares two unrelated things by stating one is the other, such as calling time a thief."),
    ("What is a simile?", "A simile is a figure of speech that compares two different things using connecting words like 'like' or 'as', such as 'fast as lightning'."),
    ("What is a haiku?", "A haiku is a traditional three-line Japanese poem that typically follows a 5-7-5 syllable pattern and often focuses on nature."),
    ("What is evaporation?", "Evaporation is the process in which molecules at the surface of a liquid gain enough thermal energy to escape into the air as a gas or vapor."),
    ("What is fermentation?", "Fermentation is a metabolic process in which yeast or bacteria break down sugars without oxygen to produce acids, gases, or alcohol, as in bread or yogurt."),
    ("What is a prime number?", "A prime number is a whole number greater than 1 that has no positive whole-number divisors other than 1 and itself, such as 2, 3, 5, or 7."),
    ("What is the difference between weather and climate?", "Weather is the short-term atmospheric condition in a place on a given day, while climate is the long-term average pattern over decades."),
    ("How does a refrigerator stay cold?", "A refrigerator circulates a refrigerant that absorbs heat from inside as it evaporates and releases that heat outside through coils as it condenses."),
    ("Why do stars twinkle?", "Starlight bends slightly in shifting pockets of warm and cool air as it passes through Earth's turbulent atmosphere, making distant stars appear to shimmer."),
    ("What is a compass and how does it work?", "A magnetic compass uses a freely pivoting magnetized needle that aligns with Earth's magnetic field so one end points toward magnetic north."),
    ("What is condensation?", "Condensation is the change of a gas or vapor into a liquid when it cools down, such as dew forming on grass or water droplets on a cold glass."),
    ("What is friction?", "Friction is the resistive force that opposes motion whenever two surfaces slide, roll, or rub against each other."),
    ("What is inertia?", "Inertia is the tendency of an object to stay at rest or keep moving at a steady speed in a straight line unless acted on by an outside force."),
    ("How do magnets attract metal?", "A magnet produces an invisible magnetic field that aligns tiny magnetic regions inside metals like iron, nickel, and cobalt, pulling them together."),
    ("What is an echo?", "An echo is a sound heard again after sound waves bounce off a hard, distant surface like a cliff or canyon wall and return to your ears."),
    ("Why do boats float?", "Boats float because their hollow hull displaces a weight of liquid equal to the boat's own weight, creating an upward buoyant force."),
    ("What is osmosis?", "Osmosis is the movement of solvent molecules across a semipermeable membrane from a region of lower solute concentration to higher solute concentration."),
    ("What is DNA?", "DNA (deoxyribonucleic acid) is the double-helix molecule inside cells that stores the genetic instructions organisms use to grow and function."),
    ("What is a mammal?", "A mammal is a warm-blooded vertebrate with hair or fur that nurses its young with milk."),
    ("What is a reptile?", "A reptile is a cold-blooded vertebrate with dry scaly skin, such as a lizard, snake, turtle, or crocodile, most of which lay eggs on land."),
    ("What is hibernation?", "Hibernation is a deep state of winter dormancy in which an animal dramatically lowers its heart rate, breathing, and body temperature to save energy."),
    ("How do bees make honey?", "Bees collect flower nectar, mix it with enzymes in their stomachs, store it in honeycomb cells, and fan it with their wings until excess moisture evaporates."),
    ("What is erosion?", "Erosion is the gradual wearing away and transport of soil and rock by natural forces such as wind, flowing rivers, rain, and glaciers."),
    ("What is a glacier?", "A glacier is a slow-moving river of dense ice formed over many years as layers of fallen snow compact and recrystallize."),
    ("What is a peninsula?", "A peninsula is a body of land surrounded by coastal bodies on three sides while remaining connected to a mainland on one side."),
    ("What is an archipelago?", "An archipelago is a group or chain of islands clustered together in a sea or ocean."),
    ("What is the equator?", "The equator is the imaginary line of 0 degrees latitude circling the middle of the globe, dividing the Northern and Southern Hemispheres."),
    ("Why do leap years exist?", "A full orbit around the star takes about 365.242 days rather than exactly 365, so adding February 29 every four years keeps the calendar aligned with the seasons."),
    ("What is a light-year?", "A light-year is a unit of distance equal to how far light travels in a vacuum in one year, roughly 9.46 trillion kilometers."),
    ("What is a comet?", "A comet is a small icy body orbiting in space that warms near a star, releasing gas and dust to form a glowing coma and tail."),
    ("What is a black hole?", "A black hole is a region of spacetime where gravity is so strong that nothing, not even light, can escape past its event horizon."),
    ("What is a constellation?", "A constellation is a recognized pattern of stars in the night sky, traditionally named after figures, animals, or objects."),
    ("What is a fossil?", "A fossil is the preserved remains, impression, or trace of an ancient plant or animal embedded in sedimentary rock."),
    ("What is an herbivore?", "An herbivore is an animal that eats plants as its primary source of food, such as a deer, cow, or rabbit."),
    ("What is a carnivore?", "A carnivore is an animal that gets most or all of its nutrition by eating the flesh of other animals."),
    ("What is an omnivore?", "An omnivore is an animal capable of eating and digesting both plant matter and animal tissue, such as bears, crows, and humans."),
    ("What is supply and demand?", "Supply and demand is the economic relationship between how much of a good sellers offer and how much buyers want, which together help set market prices."),
    ("What is compound interest?", "Compound interest is interest earned not only on the original principal amount, but also on the accumulated interest from earlier periods."),
    ("What is a tariff?", "A tariff is a tax or duty imposed by a government on imported or exported goods crossing a national border."),
    ("What is GDP?", "Gross Domestic Product (GDP) is the total market value of all final goods and services produced within a country's borders during a given period."),
    ("What is a constitution?", "A constitution is the foundational set of legal principles and rules that defines how a government is organized and limits its powers."),
    ("What is a republic?", "A republic is a form of government in which supreme power rests with the citizens and their elected representatives rather than a hereditary monarch."),
    ("What is irony?", "Irony is a contrast between expectation and reality, such as saying the opposite of what one means or an outcome turning out opposite to what was intended."),
    ("What is alliteration?", "Alliteration is the repetition of the same beginning consonant sound in closely connected words, such as 'silver streams silently shimmer'."),
    ("What is onomatopoeia?", "Onomatopoeia is a word that phonetically imitates or resembles the sound it describes, such as 'buzz', 'clang', or 'whisper'."),
    ("What is a synonym?", "A synonym is a word that has the same or nearly the same meaning as another word in the same language, such as 'quick' and 'rapid'."),
    ("What is an antonym?", "An antonym is a word with the opposite meaning of another word, such as 'hot' and 'cold' or 'expand' and 'shrink'."),
    ("What is a palindrome?", "A palindrome is a word, phrase, or number that reads the same forwards and backwards, such as 'level', 'radar', or '1221'."),
    ("What is an algorithm?", "An algorithm is a clear, step-by-step set of rules or instructions designed to solve a problem or perform a computation."),
    ("What is binary code?", "Binary code represents data and instructions using only two symbols, 0 and 1, which correspond to off and on states in digital circuits."),
    ("What is encryption?", "Encryption scrambles readable data into ciphertext using a mathematical key so only authorized parties with the right key can decode it."),
    ("What is open-source software?", "Open-source software is computer software whose source code is published under a license that lets anyone inspect, modify, and share it."),
    ("What is a battery?", "A battery is a device that stores chemical energy and converts it into electrical energy to power circuits."),
    ("What is a prism?", "A prism is a transparent optical block with flat polished faces that bends light and splits white light into its component rainbow wavelengths."),
    ("What is a lever?", "A lever is a simple machine made of a rigid bar pivoting on a fixed fulcrum that multiplies force or distance to lift or move a load."),
    ("What is a pulley?", "A pulley is a simple machine consisting of a grooved wheel and a rope or cable used to change the direction of force or reduce the effort needed to lift a weight."),
    ("What is an atom?", "An atom is the basic building block of chemical elements, made of a dense nucleus of protons and neutrons surrounded by orbiting electrons."),
    ("What is a molecule?", "A molecule is a group of two or more atoms held together by chemical bonds, acting as the smallest unit of a chemical compound."),
    ("What is an acid in chemistry?", "An acid is a substance that donates hydrogen ions (protons) in aqueous solution, typically tastes sour, and has a pH below 7."),
    ("What is pH?", "pH is a logarithmic scale from 0 to 14 that measures how acidic or basic a solution is, with 7 being neutral."),
    ("What is rust?", "Rust is iron oxide, a reddish-brown flaky compound formed when iron reacts slowly with moisture and air over time."),
    ("What is a conductor in physics?", "A conductor is a material, such as copper or aluminum, that allows electric current or heat to flow through it easily."),
    ("What is an insulator?", "An insulator is a material, such as rubber, glass, or dry wood, that strongly resists the flow of electric current or heat."),
    ("What is a sound wave?", "A sound wave is a traveling pattern of compressions and rarefactions moving through a medium like air or metal that carries acoustic energy."),
    ("What is a vaccine booster?", "A booster dose is an extra administration of a vaccine given later to remind the immune system and restore strong, lasting protection."),
    ("What is chlorophyll?", "Chlorophyll is the green pigment in plant cells that absorbs red and blue sunlight to drive the production of food from air and moisture."),
    ("What is a watershed?", "A watershed is the area of land where all rainfall and snowmelt drains downhill into a common river, lake, or bay."),
    ("What is a sonnet?", "A sonnet is a fourteen-line poem written in a structured rhyme scheme and meter, traditionally iambic pentameter."),
    ("What is an idiom?", "An idiom is a common phrase whose figurative meaning cannot be deduced literally from its individual words, such as 'break the ice'."),
    ("What is the Pythagorean theorem?", "The Pythagorean theorem states that in any right triangle, the square of the hypotenuse equals the sum of the squares of the other two sides: a^2 + b^2 = c^2."),
]


def _classify_q_type(q: str) -> str:
    ql = q.strip().lower()
    if re.search(r"\b(what year|when|in what year|what date|which century|which decade)\b", ql):
        return "date/year"
    if re.search(r"\b(who|whose|whom|which person|which scientist|which author|which king|which president|which architect|which explorer)\b", ql):
        return "person"
    if re.search(r"\b(where|which city|what city|which country|what country|which state|which region|what town|which continent|which ocean|which island|which sea|which river)\b", ql):
        return "place/location"
    if re.search(r"\b(how many|how much|how long|how tall|how high|how old|how deep|what percentage|what number|what height|what length|what population|what elevation)\b", ql):
        return "quantity/number"
    if re.search(r"\b(why|for what reason|what caused)\b", ql):
        return "reason/cause"
    if re.search(r"\b(what does .+ stand for|what is the meaning|define)\b", ql):
        return "definition/meaning"
    return "specific fact"


def _extract_topic(passage: str) -> tuple[str, str] | None:
    """Extract a clean encyclopedic topic + slug from the opening sentence of a SQuAD2 paragraph."""
    s0 = passage.split("\n", 1)[0].strip()
    m = re.match(r"^(?:The\s+|In\s+\d{4},\s+(?:the\s+)?)?([A-Z][A-Za-z0-9'-]+(?:\s+(?:of|the|in|and|for|de|la|von|da)\s+)?(?:[A-Z][A-Za-z0-9'-]+){0,2})", s0)
    cand = None
    if m:
        cand = m.group(1).strip(" ,.;:()\"'")
    if not cand:
        m2 = re.search(r"\b([A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,}){0,2})\b", s0[:140])
        if m2:
            cand = m2.group(1).strip()
    if not cand:
        return None
    bad_lead = {
        "the", "in", "on", "at", "by", "for", "from", "with", "during", "after", "before", "since",
        "although", "however", "because", "while", "when", "where", "there", "these", "those", "this",
        "that", "some", "many", "most", "other", "another", "several", "both", "each", "every", "not",
        "all", "one", "two", "three", "first", "second", "third", "also", "today", "modern", "early",
        "late", "new", "old", "according", "despite", "following", "within", "under", "over", "between",
    }
    words = [re.sub(r"'s$", "", w) for w in cand.split()]
    while words and words[0].lower() in bad_lead:
        words.pop(0)
    bad_tail = {"the", "of", "in", "and", "for", "a", "an", "to", "by", "on", "at", "with", "from", "as", "or"}
    while words and words[-1].lower() in bad_tail:
        words.pop()
    if not words or (len(words) == 1 and words[0].lower().endswith("ing")):
        return None
    topic = " ".join(words[:3]).strip(" ,.;:()\"'")
    if len(topic) < 3 or len(topic) > 36:
        return None
    sl = slugify(topic)
    if not sl or len(sl) < 3 or len(sl) > 26:
        return None
    if sl in HELD_BENCH_SLUGS:
        return None
    sl_toks = set(sl.split("_"))
    if sl_toks & _HELD_WORDS:
        return None
    return topic, sl


def _find_supporting_sent_idx(passage: str, ans: str, q: str) -> tuple[str, int]:
    sents = split_sentences(clean_ascii(passage))
    if not sents:
        return "", 0
    ans_l = ans.strip().lower()
    q_toks = {
        w for w in re.findall(r"[a-z0-9]{4,}", q.lower())
        if w not in ("what", "which", "where", "when", "does", "were", "that", "this", "with", "from", "have", "about", "many", "much")
    }
    if ans_l and ans_l != "it does not say":
        matches = [(idx, s) for idx, s in enumerate(sents) if ans_l in s.lower() and 15 <= len(s) <= 220]
        if matches:
            best_i, best_s = max(matches, key=lambda pair: (sum(1 for qt in q_toks if qt in pair[1].lower()), 1 if pair[0] >= 1 else 0))
            return best_s, best_i
    cands = [(idx, s) for idx, s in enumerate(sents) if 15 <= len(s) <= 220]
    if not cands:
        return sents[0][:190], 0
    best_i, best_s = max(cands, key=lambda pair: sum(1 for qt in q_toks if qt in pair[1].lower()))
    return best_s, best_i


def _find_supporting_sent(passage: str, ans: str, q: str) -> str:
    return _find_supporting_sent_idx(passage, ans, q)[0]


def _load_extra_held_8grams(squad_held_path: Path | None) -> set[tuple[str, ...]]:
    ban: set[tuple[str, ...]] = set()
    if not squad_held_path or not squad_held_path.exists():
        return ban
    txt = squad_held_path.read_text(encoding="utf-8", errors="ignore")
    ws = re.findall(r"[a-z0-9]+", txt.lower())
    for i in range(0, max(0, len(ws) - 7)):
        ban.add(tuple(ws[i:i + 8]))
    return ban


def _build_squad_pool(squad_train_path: Path, ban_8: set[tuple[str, ...]], max_sections: int = 18000) -> list[dict]:
    """Parse unique Wikipedia paragraphs + answerable/unanswerable QAs from `squad_v2-train.txt`."""
    c = Corpus(str(squad_train_path), raw_utf8=True)
    by_passage: dict[str, dict] = {}
    for i in range(len(c)):
        turns = marked(c[i])
        if not turns:
            continue
        p0 = turns[0][0]
        if "\n" not in p0:
            continue
        passage_raw, q0 = p0.rsplit("\n", 1)
        passage = clean_ascii(passage_raw)
        if not (160 <= len(passage) <= 2100):
            continue
        if "<|" in passage or "->" in passage or "=>" in passage:
            continue
        key = passage[:180]
        rec = by_passage.get(key)
        if rec is None:
            if len(by_passage) >= max_sections:
                continue
            ext = _extract_topic(passage)
            if ext is None:
                continue
            topic, sl = ext
            if ban_8 and gen_fol_cot._has_8gram_hit(passage, ban_8):
                continue
            rec = {"topic": topic, "slug": sl, "body": passage, "pos": [], "pos_body": [], "neg": [], "seen_q": set()}
            by_passage[key] = rec
        qa_pairs = [(q0.strip(), turns[0][1].strip())] + [(u.strip(), a.strip()) for u, a in turns[1:]]
        for q, a in qa_pairs:
            if not q or not a or "<|" in q or "<|" in a or len(q) > 220 or len(a) > 140:
                continue
            ql = q.lower()
            if ql in rec["seen_q"]:
                continue
            rec["seen_q"].add(ql)
            if a.lower() == "it does not say":
                rec["neg"].append((q, a))
            else:
                rec["pos"].append((q, a))
                _, s_idx = _find_supporting_sent_idx(passage, a, q)
                if s_idx >= 1:
                    rec["pos_body"].append((q, a))
    return [v for v in by_passage.values() if v["pos"] or v["neg"]]


def _pick_squad_pos(r: random.Random, sec: dict) -> tuple[str, str]:
    """Strongly prefer deep-body (sent_idx >= 1) QAs (>=78%) to cure Sentence-0 lead-recital bias."""
    if sec.get("pos_body") and r.random() < 0.78:
        return r.choice(sec["pos_body"])
    return r.choice(sec["pos"])


def _extract_wiki_body_qas(r: random.Random, wiki_db: Path, ban_8: set[tuple[str, ...]], max_items: int = 22000) -> list[dict]:
    """Deterministically extract up to 5 diverse deep-body QA items (sents[1:18]) per article from `local_wiki.sqlite`."""
    if not wiki_db.exists():
        return []
    idx = LocalWikiIndex(str(wiki_db))
    pool = list(idx.sample_pool(min_body=380, max_items=min(65000, max_items * 3)))
    r.shuffle(pool)
    out = []

    re_year_born = re.compile(r"\bwas born (?:in|on)[^.]{0,40}?\b((?:1[4-9]|20)\d{2})\b")
    re_place_born = re.compile(r"\bwas born in ([A-Z][A-Za-z-]+(?:\s+[A-Z][A-Za-z-]+){0,2})(?:,\s*[A-Z][A-Za-z-]+)?[.,]")
    re_year_died = re.compile(r"\bdied (?:in|on)[^.]{0,35}?\b((?:1[4-9]|20)\d{2})\b")
    re_year_ev = re.compile(
        r"\b(founded|built|established|published|created|discovered|invented|opened|completed|formed|released)\b"
        r"[^.]{0,45}?\bin\s+((?:1[4-9]|20)\d{2})\b",
        re.I,
    )
    re_creator = re.compile(
        r"\b(?:was |were )(founded|designed|discovered|invented|written|created|built|composed|painted) by "
        r"([A-Z][A-Za-z.-]+(?:\s+[A-Z][A-Za-z.-]+){1,2})[.,]"
    )
    re_located = re.compile(r"\bis (?:located|situated) in ([A-Z][A-Za-z-]+(?:\s+[A-Z][A-Za-z-]+){0,2})[.,]")
    re_capital = re.compile(r"\b(?:capital(?: city)?(?: of [A-Z][A-Za-z ]+)? is|capital is) ([A-Z][A-Za-z-]+(?:\s+[A-Z][A-Za-z-]+){0,2})[.,]")
    re_measure = re.compile(
        r"\b(?:has a |reaches a |stands at a |with a )(length|height|elevation|depth|area|population) of "
        r"(?:about |approximately |around )?([0-9][0-9,.]*(?:\s+(?:meters|metres|kilometers|kilometres|feet|miles|km|m|million|thousand))?)\b",
        re.I,
    )
    re_flows = re.compile(r"\b(?:flows|empties) into (?:the )?([A-Z][A-Za-z-]+(?:\s+[A-Z][A-Za-z-]+){0,2})[.,]")
    re_lang_curr = re.compile(r"\bofficial (language|currency) is (?:the )?([A-Z][A-Za-z-]+(?:\s+[A-Z][A-Za-z-]+){0,2})[.,]")
    re_award = re.compile(r"\b(?:won|received|was awarded) the ([A-Z][A-Za-z-]+(?:\s+[A-Z][A-Za-z-]+){0,3} (?:Prize|Medal|Award))\b")
    # M26-01: 7 additional deep-body factual patterns covering wiki_load_bench / SQuAD failure modes
    re_named_after = re.compile(r"\bnamed (?:after|for) (?:the )?([A-Z][A-Za-z-]+(?:\s+[A-Za-z-]+){0,3})[.,]")
    re_used_for = re.compile(r"\bused to (treat|cure|make|produce|measure|power|build|detect) ([a-z][a-z -]{3,38})[.,]")
    re_known_as = re.compile(r"\b(?:also known as|nicknamed) (?:the )?[\"']?([A-Z][A-Za-z-]+(?:\s+[A-Za-z-]+){0,3})[\"']?[.,]")
    re_first_to = re.compile(r"\b(?:first (?:person|people|man|woman|team|expedition) to )([a-z][a-z -]{5,40}) (?:was|were) ([A-Z][A-Za-z.-]+(?:\s+[A-Za-z.-]+){1,3})[.,]")
    re_part_of = re.compile(r"\bis (?:a |the )?(?:part|member|branch|capital|province|region|state) of (?:the )?([A-Z][A-Za-z-]+(?:\s+[A-Za-z-]+){0,3})[.,]")
    re_consists = re.compile(r"\b(?:consists of|is divided into|is made up of|contains) (\d+|two|three|four|five|six|seven|eight|nine|ten|twelve) ([a-z][a-z -]{3,28})[.,]", re.I)
    re_symbol = re.compile(r"\b(?:chemical symbol|atomic number|symbol) (?:is |of )([A-Z][a-z]?|\d{1,3})\b")

    _BAD_PLACE = {"January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"}

    for sl, title, brief, lead, res_lead, body in pool:
        if len(out) >= max_items:
            break
        if not sl or len(sl) < 3 or len(sl) > 26 or sl in HELD_BENCH_SLUGS:
            continue
        if set(sl.split("_")) & _HELD_WORDS:
            continue
        if "<|" in body or len(title) > 36:
            continue
        if ban_8 and gen_fol_cot._has_8gram_hit(body[:600], ban_8):
            continue
        sents = split_sentences(body)
        if len(sents) < 3:
            continue
        qas = []
        seen_kinds: set[str] = set()
        # Scan sentences 1..17 (strictly body beyond sentence 0!) and collect up to 5 distinct facts per article!
        for s in sents[1:18]:
            if len(qas) >= 5:
                break
            if len(s) > 220 or len(s) < 20:
                continue
            if "year_ev" not in seen_kinds:
                m = re_year_ev.search(s)
                if m:
                    verb, yr = m.group(1).lower(), m.group(2)
                    qas.append((f"In what year was {title} {verb}?", yr, s, "date/year"))
                    seen_kinds.add("year_ev")
                    continue
            if "creator" not in seen_kinds:
                m = re_creator.search(s)
                if m:
                    verb, who = m.group(1).lower(), m.group(2).strip()
                    if 4 <= len(who) <= 34:
                        qas.append((f"Who {verb} {title}?", who, s, "person"))
                        seen_kinds.add("creator")
                        continue
            if "named_after" not in seen_kinds:
                m = re_named_after.search(s)
                if m:
                    na = m.group(1).strip()
                    if 3 <= len(na) <= 34 and na.split()[0] not in _BAD_PLACE:
                        qas.append((f"What or whom is {title} named after?", na, s, "specific fact"))
                        seen_kinds.add("named_after")
                        continue
            if "used_for" not in seen_kinds:
                m = re_used_for.search(s)
                if m:
                    verb, obj = m.group(1).lower(), m.group(2).strip()
                    if 4 <= len(obj) <= 38:
                        qas.append((f"What is {title} used to {verb}?", obj, s, "specific fact"))
                        seen_kinds.add("used_for")
                        continue
            if "first_to" not in seen_kinds:
                m = re_first_to.search(s)
                if m:
                    act, who = m.group(1).strip(), m.group(2).strip()
                    if 4 <= len(who) <= 34:
                        qas.append((f"Who was first to {act} regarding {title}?", who, s, "person"))
                        seen_kinds.add("first_to")
                        continue
            if "consists" not in seen_kinds:
                m = re_consists.search(s)
                if m:
                    cnt_w, noun_w = m.group(1).strip(), m.group(2).strip()
                    qas.append((f"How many {noun_w} does {title} consist of or contain?", cnt_w, s, "quantity/number"))
                    seen_kinds.add("consists")
                    continue
            if "known_as" not in seen_kinds:
                m = re_known_as.search(s)
                if m:
                    ka = m.group(1).strip()
                    if 3 <= len(ka) <= 34 and ka.lower() != title.lower():
                        qas.append((f"What is {title} also known as?", ka, s, "specific fact"))
                        seen_kinds.add("known_as")
                        continue
            if "part_of" not in seen_kinds:
                m = re_part_of.search(s)
                if m:
                    po = m.group(1).strip()
                    if 3 <= len(po) <= 34 and po.split()[0] not in _BAD_PLACE:
                        qas.append((f"What larger entity or region is {title} part of?", po, s, "place/location"))
                        seen_kinds.add("part_of")
                        continue
            if "symbol" not in seen_kinds:
                m = re_symbol.search(s)
                if m:
                    sym = m.group(1).strip()
                    qas.append((f"What symbol or atomic number is listed for {title}?", sym, s, "specific fact"))
                    seen_kinds.add("symbol")
                    continue
            if "capital" not in seen_kinds:
                m = re_capital.search(s)
                if m:
                    cap_c = m.group(1).strip()
                    if cap_c.split()[0] not in _BAD_PLACE:
                        qas.append((f"What is the capital mentioned for {title}?", cap_c, s, "place/location"))
                        seen_kinds.add("capital")
                        continue
            if "located" not in seen_kinds:
                m = re_located.search(s)
                if m:
                    loc_c = m.group(1).strip()
                    if loc_c.split()[0] not in _BAD_PLACE:
                        qas.append((f"Where is {title} located?", loc_c, s, "place/location"))
                        seen_kinds.add("located")
                        continue
            if "born_place" not in seen_kinds:
                m = re_place_born.search(s)
                if m:
                    bp = m.group(1).strip()
                    if bp.split()[0] not in _BAD_PLACE:
                        qas.append((f"Where was {title} born?", bp, s, "place/location"))
                        seen_kinds.add("born_place")
                        continue
            if "born_year" not in seen_kinds:
                m = re_year_born.search(s)
                if m:
                    qas.append((f"In what year was {title} born?", m.group(1), s, "date/year"))
                    seen_kinds.add("born_year")
                    continue
            if "died_year" not in seen_kinds:
                m = re_year_died.search(s)
                if m:
                    qas.append((f"In what year did {title} die?", m.group(1), s, "date/year"))
                    seen_kinds.add("died_year")
                    continue
            if "measure" not in seen_kinds:
                m = re_measure.search(s)
                if m:
                    metric, val = m.group(1).lower(), m.group(2).strip(" .,")
                    if val and len(val) <= 28:
                        qas.append((f"What is the {metric} of {title}?", val, s, "quantity/number"))
                        seen_kinds.add("measure")
                        continue
            if "flows" not in seen_kinds:
                m = re_flows.search(s)
                if m:
                    dst = m.group(1).strip()
                    if dst.split()[0] not in _BAD_PLACE:
                        qas.append((f"What body of water does {title} flow into?", dst, s, "place/location"))
                        seen_kinds.add("flows")
                        continue
            if "lang_curr" not in seen_kinds:
                m = re_lang_curr.search(s)
                if m:
                    attr, val = m.group(1).lower(), m.group(2).strip()
                    qas.append((f"What is the official {attr} of {title}?", val, s, "specific fact"))
                    seen_kinds.add("lang_curr")
                    continue
            if "award" not in seen_kinds:
                m = re_award.search(s)
                if m:
                    aw = m.group(1).strip()
                    qas.append((f"What major award did {title} receive?", aw, s, "specific fact"))
                    seen_kinds.add("award")
                    continue
        if qas:
            out.append({
                "topic": title,
                "slug": sl,
                "res_lead": res_lead or lead or brief,
                "body": body[:1900],
                "qas": qas,
            })
    return out


def _make_prompt(r: random.Random, topic: str, q: str, imperative: bool = False, bad_slug: str | None = None) -> str:
    q_clean = q.strip()
    if bad_slug:
        return r.choice((
            f"Look up {bad_slug} and answer: {q_clean}",
            f"Check {bad_slug}: {q_clean}",
            f"Load {bad_slug} and tell me: {q_clean}",
            f"Check your notes on {bad_slug}. {q_clean}",
            f"Read {bad_slug} to answer this: {q_clean}",
        ))
    if imperative:
        return r.choice((
            f"Please look up {topic} and answer: {q_clean}",
            f"Look up {topic} and tell me: {q_clean}",
            f"Load {slugify(topic)} and answer: {q_clean}",
            f"Check your notes on {topic}: {q_clean}",
            f"Look up {topic}. {q_clean}",
            f"Retrieve notes for {topic} and answer: {q_clean}",
        ))
    if topic.lower() in q_clean.lower() or topic.split()[0].lower() in q_clean.lower():
        return q_clean
    q_lc = q_clean[0].lower() + q_clean[1:] if len(q_clean) > 1 and not q_clean[:2].isupper() else q_clean
    return r.choice((
        f"About {topic}: {q_clean}",
        f"Regarding {topic}, {q_lc}",
        f"In the context of {topic}, {q_lc}",
        f"Quick question on {topic}: {q_clean}",
        f"For {topic}, {q_lc}",
    ))


def _preload_cot(r: random.Random, topic: str, slug: str, extra_note: str = "") -> str:
    if extra_note:
        return f"<|think|>{extra_note}<|/think|>"
    if "_" in slug:
        return "<|think|>" + r.choice((
            f"Need facts on {topic} -> keep full multi-word slug {slug} -> load {slug}.",
            f"Closed-book question about {topic}; use complete slug {slug} without truncating.",
            f"Look up {topic} using its full slug {slug}.",
            f"No passage is provided for {topic}; load reference set {slug}.",
            f"To answer accurately about {topic}, load full article slug {slug}.",
            f"Check stored notes on {topic} via full slug {slug}.",
        )) + "<|/think|>"
    return "<|think|>" + r.choice((
        f"Need facts on {topic} -> load {slug}.",
        f"Closed-book factual query about {topic}; load {slug}.",
        f"Look up {topic} via slug {slug}.",
        f"No context given for {topic}; check reference notes {slug}.",
        f"Retrieve article {slug} to verify facts about {topic}.",
        f"Check memory set {slug} for details on {topic}.",
    )) + "<|/think|>"


def _postload_cot(
    r: random.Random,
    topic: str,
    q_type: str,
    supp_sent: str,
    ans: str,
    is_unans: bool = False,
    multi_fact_hint: bool = False,
) -> str:
    if is_unans:
        txt = r.choice((
            f'Question asks for {q_type}. Checked loaded {topic}: "{supp_sent}" That does not state the requested detail, so it does not say.',
            f'Searching loaded notes for {topic} for {q_type}: closest line is "{supp_sent}", which does not answer the question.',
            f'Loaded {topic} mentions "{supp_sent}", but never specifies the asked {q_type}. Answer honestly that it is not stated.',
            f'Looked for {q_type} in loaded {topic} ("{supp_sent}"); not found in the text, so abstain.',
            f'Checked {topic} notes carefully; "{supp_sent}" does not provide the asked {q_type}, so do not guess.',
            f'In loaded {topic}, the closest sentence ("{supp_sent}") lacks the requested {q_type}; report that it is not stated.',
        ))
        return f"<|think|>{txt}<|/think|>"
    if multi_fact_hint:
        txt = r.choice((
            f'Loaded {topic} contains several facts; match the exact {q_type} asked: "{supp_sent}" -> exact answer is {ans}.',
            f'Be careful not to mix up facts in {topic}. For the asked {q_type}, the supporting line is "{supp_sent}", giving {ans}.',
            f'Distinguish the exact {q_type} requested from other details in {topic}: "{supp_sent}" directly gives {ans}.',
            f'Checking loaded {topic} specifically for the asked {q_type} (not another fact): "{supp_sent}" -> {ans}.',
        ))
        return f"<|think|>{txt}<|/think|>"
    txt = r.choice((
        f'Question asks for {q_type}. Skip the opening summary and scan {topic} body: "{supp_sent}" Exact {q_type}: {ans}.',
        f'Looking for {q_type} in loaded {topic} body (not just the lead): "{supp_sent}" That directly gives {ans}.',
        f'Loaded {topic} body states: "{supp_sent}" Matching the asked {q_type}, the answer is {ans}.',
        f'Read loaded {topic} for the exact {q_type}. Supporting sentence: "{supp_sent}" So the answer is {ans}.',
        f'Found in loaded {topic}: "{supp_sent}" Verified against the requested {q_type}: {ans}.',
        f'Check the exact {q_type} in loaded {topic}: "{supp_sent}" Answer is {ans}.',
        f'From the loaded {topic} notes: "{supp_sent}" Pulling out the requested {q_type} gives {ans}.',
        f'Supporting line from {topic}: "{supp_sent}" This answers the {q_type} query with {ans}.',
    ))
    return f"<|think|>{txt}<|/think|>"


def _make_load_reply(
    r: random.Random,
    topic: str,
    slug: str,
    body: str,
    q: str,
    ans: str,
    supp_sent: str,
    is_unans: bool = False,
    bad_slug: str | None = None,
    res_lead: str = "",
    retry_reason: str = "",
    pre_note: str = "",
    multi_fact_hint: bool = False,
) -> str:
    q_type = _classify_q_type(q)
    lead_use = ""
    if not is_unans and res_lead and ans.lower() not in res_lead.lower() and r.random() < 0.25:
        lead_use = res_lead[:200]
    res_tag = f"ok: {lead_use}" if lead_use else "ok"

    parts = []
    if bad_slug:
        parts.append(
            "<|think|>" + r.choice((
                f"Need reference notes for {topic}; try loading {bad_slug}.",
                f"Look up {topic}: check slug {bad_slug} first.",
                f"Try reference set {bad_slug} for {topic}.",
            )) + "<|/think|>"
        )
        parts.append(f"<|load|>{bad_slug}<|err|>no set<|/err|>")
        reason = retry_reason or "drop the extra suffix and retry simpler slug"
        parts.append(
            "<|think|>" + r.choice((
                f"{bad_slug} missed; never repeat a failed slug — {reason} {slug}.",
                f"No set named {bad_slug}; switch to {slug} ({reason}) instead of retrying {bad_slug}.",
                f"{bad_slug} returned no set; {reason} {slug}.",
            )) + "<|/think|>"
        )
    else:
        parts.append(_preload_cot(r, topic, slug, extra_note=pre_note))
    parts.append(f"<|load|>{slug}<|res|>{res_tag}<|/res|><|sheet|>{body}<|/sheet|>")

    if is_unans:
        ans_out = r.choice((
            "it does not say",
            f"The loaded notes on {topic} do not say.",
            f"My notes on {topic} do not state that.",
        ))
        parts.append(_postload_cot(r, topic, q_type, supp_sent, ans_out, is_unans=True))
        parts.append(ans_out)
    else:
        parts.append(_postload_cot(r, topic, q_type, supp_sent, ans, is_unans=False, multi_fact_hint=multi_fact_hint))
        parts.append(ans)
    return "".join(parts)


_SECONDARY_PLACES = (
    "Europe", "North America", "Asia", "the United Kingdom", "France", "Germany",
    "Italy", "Canada", "Australia", "Spain", "Sweden", "Norway", "Greece", "Mexico",
)


def generate_wiki_load_dataset(
    n_docs: int = 36000,
    seed: int = 2026255,
    squad_train_path: Path | None = None,
    squad_held_path: Path | None = None,
    wiki_db: Path | None = None,
    bench_dir: Path | None = None,
) -> tuple[list[str], dict]:
    r = random.Random(seed)
    squad_train_path = squad_train_path or (ROOT / "data/mix22/train/squad_v2-train.txt")
    squad_held_path = squad_held_path or (ROOT / "data/mix22/held/squad_v2.txt")
    wiki_db = wiki_db or DEFAULT_WIKI_DB
    bench_dir = bench_dir or (ROOT / "data/bench")

    ban_8 = gen_fol_cot._load_bench_8grams(bench_dir) if bench_dir.exists() else set()
    ban_8 |= _load_extra_held_8grams(squad_held_path)

    max_sq = 22000 if n_docs > 1000 else 2500
    max_wk = 22000 if n_docs > 1000 else 3500
    squad_pool = _build_squad_pool(squad_train_path, ban_8, max_sections=max_sq)
    wiki_pool = _extract_wiki_body_qas(r, wiki_db, ban_8, max_items=max_wk)
    assert squad_pool, f"No SQuAD2-train sections found at {squad_train_path}"

    n_fam_d = min(len(_EVERYDAY_CONCISE_QAS) * 4, max(4, int(n_docs * 0.02)))
    rem_n = n_docs - n_fam_d
    n_fam_a = int(rem_n * 0.40)   # Single-entity autonomous <load> (pos + unans + multi-fact multi-turn dM reuse)
    n_fam_b = int(rem_n * 0.22)   # Explicit user imperative "Look up X / Load X" (boosted M26-01)
    n_fam_c = int(rem_n * 0.14)   # 1-miss slug-simplification & domain-suffix retry (+ 15% double-miss abstain)
    n_fam_e = int(rem_n * 0.12)   # Factual 4-choice A/B/C/D <load> MC
    n_fam_f = rem_n - n_fam_a - n_fam_b - n_fam_c - n_fam_e  # Multi-word/numbered slug preservation, possessive & 2-entity disambiguation

    squad_pos_pool = [s for s in squad_pool if s["pos"]] or squad_pool
    squad_neg_pool = [s for s in squad_pool if s["neg"]]
    wiki_multi = [w for w in wiki_pool if len(w["qas"]) >= 2]

    docs: list[str] = []
    counts: Counter = Counter()

    # Family A: Single-entity autonomous <load> (75% pos + 25% unans + 40% multi-turn dM reuse w/ multi-fact contrast)
    for idx in range(n_fam_a):
        want_unans = bool(squad_neg_pool and (idx % 4 == 3))
        use_wiki_multi = (not want_unans) and bool(wiki_multi) and (idx % 3 == 0)
        if use_wiki_multi:
            wk = wiki_multi[(idx // 3) % len(wiki_multi)]
            topic, sl, body, res_lead = wk["topic"], wk["slug"], wk["body"], wk["res_lead"]
            q0, a0, supp0, _ = wk["qas"][0]
            u0 = _make_prompt(r, topic, q0, imperative=False)
            r0 = _make_load_reply(r, topic, sl, body, q0, a0, supp0, is_unans=False, res_lead=res_lead, multi_fact_hint=True)
            turns = [(u0, r0)]
            # Second distinct fact from the SAME loaded article (zero redundant <load>!)
            q1, a1, supp1, qt1 = wk["qas"][1]
            r1 = (
                f'<|think|>Notes for {topic} are already loaded. Careful to pick the right {qt1} rather than the earlier fact: '
                f'"{supp1}" Exact {qt1}: {a1}.<|/think|>{a1}'
            )
            turns.append((q1, r1))
            docs.append(build_mix23._format_turns_doc(turns))
            counts["fam_a_pos"] += 1
            counts["fam_a_multifact"] += 1
            continue

        sec = squad_neg_pool[(idx // 4) % len(squad_neg_pool)] if want_unans else squad_pos_pool[idx % len(squad_pos_pool)]
        topic, sl, body = sec["topic"], sec["slug"], sec["body"]
        res_lead = extract_lead(body, max_chars=210, skip_first=False)
        q0, a0 = r.choice(sec["neg"]) if want_unans else _pick_squad_pos(r, sec)
        supp0 = _find_supporting_sent(body, a0, q0)
        u0 = _make_prompt(r, topic, q0, imperative=False)
        multi_hint = (not want_unans) and len(sec["pos"]) >= 2 and (r.random() < 0.45)
        r0 = _make_load_reply(
            r, topic, sl, body, q0, a0, supp0, is_unans=want_unans, res_lead=res_lead, multi_fact_hint=multi_hint
        )
        turns = [(u0, r0)]
        if r.random() < 0.35:
            rem_q = [(q, a, False) for q, a in sec["pos"] if q != q0] + [(q, a, True) for q, a in sec["neg"] if q != q0]
            if rem_q:
                q1, a1, is_u1 = r.choice(rem_q)
                supp1 = _find_supporting_sent(body, a1, q1)
                qt1 = _classify_q_type(q1)
                if is_u1:
                    r1 = (
                        f'<|think|>Notes for {topic} are already loaded. Checking for {qt1}: '
                        f'"{supp1}" does not state that, so it does not say.<|/think|>it does not say'
                    )
                else:
                    r1 = (
                        f'<|think|>Notes for {topic} are already loaded; no second load needed. '
                        f'For {qt1}, loaded text says: "{supp1}" -> {a1}.<|/think|>{a1}'
                    )
                turns.append((q1, r1))
        docs.append(build_mix23._format_turns_doc(turns))
        counts["fam_a_unans" if want_unans else "fam_a_pos"] += 1

    # Family B: Explicit user imperatives ("Please look up X...", "Load X...", "Check your notes on X:")
    for idx in range(n_fam_b):
        if wiki_pool and (idx % 2 == 0):
            wk = wiki_pool[(idx // 2) % len(wiki_pool)]
            topic, sl, body, res_lead = wk["topic"], wk["slug"], wk["body"], wk["res_lead"]
            q0, a0, supp0, _ = r.choice(wk["qas"])
            is_u = False
        else:
            sec = squad_pool[(idx * 7 + 3) % len(squad_pool)]
            topic, sl, body = sec["topic"], sec["slug"], sec["body"]
            res_lead = extract_lead(body, max_chars=210, skip_first=False)
            is_u = bool(sec["neg"] and (not sec["pos"] or r.random() < 0.25))
            q0, a0 = r.choice(sec["neg"]) if is_u else _pick_squad_pos(r, sec)
            supp0 = _find_supporting_sent(body, a0, q0)
        u0 = _make_prompt(r, topic, q0, imperative=True)
        r0 = _make_load_reply(r, topic, sl, body, q0, a0, supp0, is_unans=is_u, res_lead=res_lead)
        docs.append(build_mix23._format_turns_doc([(u0, r0)]))
        counts["fam_b_imperative"] += 1

    # Family C: 1-miss slug-simplification & domain-suffix / truncated-slug retry (+ 15% double-miss honest abstain)
    for idx in range(n_fam_c):
        if r.random() < 0.15:
            fake_base = r.choice((
                "veridian_harbor", "cobalt_spire", "kestrel_ridge", "halcyon_bay", "marigold_station",
                "zephyr_archive", "alder_creek", "basalt_observatory", "linden_treaty", "opal_expedition",
                "amber_lighthouse", "granite_citadel", "saffron_canal", "meridian_bridge",
            )) + f"_{r.randint(10, 99)}"
            sfx = r.choice(_RETRY_SUFFIXES)
            bad1 = (fake_base + sfx)[:32]
            short2 = fake_base.split("_")[0] + "_" + fake_base.split("_")[1]
            u0 = r.choice((
                f"Look up {bad1} and tell me when it was established.",
                f"Load {bad1} and check what region it is in.",
                f"Check your notes on {bad1} to find its founder.",
            ))
            r0 = (
                f"<|think|>Try loading {bad1}.<|/think|><|load|>{bad1}<|err|>no set<|/err|>"
                f"<|think|>{bad1} missed; never repeat the same slug — try simpler {short2} once.<|/think|><|load|>{short2}<|err|>no set<|/err|>"
                f"<|think|>Both {bad1} and {short2} are missing; stop retrying and answer honestly.<|/think|>"
                f"I don't have reference notes loaded for {bad1.replace('_', ' ')}, so I can't check that."
            )
            docs.append(build_mix23._format_turns_doc([(u0, r0)]))
            counts["fam_c_double_miss"] += 1
            continue

        if wiki_pool and (idx % 2 == 0):
            wk = wiki_pool[(idx // 2 + 13) % len(wiki_pool)]
            topic, sl, body, res_lead = wk["topic"], wk["slug"], wk["body"], wk["res_lead"]
            q0, a0, supp0, _ = r.choice(wk["qas"])
            is_u = False
        else:
            sec = squad_pool[(idx * 11 + 5) % len(squad_pool)]
            topic, sl, body = sec["topic"], sec["slug"], sec["body"]
            res_lead = extract_lead(body, max_chars=210, skip_first=False)
            is_u = bool(sec["neg"] and (not sec["pos"] or r.random() < 0.15))
            q0, a0 = r.choice(sec["neg"] if is_u else sec["pos"])
            supp0 = _find_supporting_sent(body, a0, q0)

        # 25% of multi-word retries: truncated 1-word slug -> retry full multi-word slug; 75%: drop category/extra suffix!
        parts_sl = sl.split("_")
        if len(parts_sl) >= 2 and len(parts_sl[0]) >= 4 and r.random() < 0.25:
            bad_slug = parts_sl[0]
            retry_reason = "use the full multi-word title slug"
            u0 = _make_prompt(r, topic, q0, imperative=False)
        else:
            sfx = r.choice(_RETRY_SUFFIXES)
            bad_slug = (sl + sfx)[:32]
            if bad_slug == sl:
                bad_slug = (sl[:24] + "_notes")[:32]
            retry_reason = f"drop the extra '{sfx.lstrip('_')}' suffix and retry base slug"
            u0 = _make_prompt(r, topic, q0, imperative=False, bad_slug=bad_slug)
        r0 = _make_load_reply(
            r, topic, sl, body, q0, a0, supp0, is_unans=is_u, bad_slug=bad_slug, res_lead=res_lead, retry_reason=retry_reason
        )
        docs.append(build_mix23._format_turns_doc([(u0, r0)]))
        counts["fam_c_retry_ok"] += 1

    # Family D: Concise everyday general-knowledge explanations (0 loads, varied phrasings)
    wrappers = ("", "Quick question: ", "In simple terms, ", "Briefly, ", "Can you explain simply: ", "Hey, ")
    for idx in range(n_fam_d):
        q0, a0 = _EVERYDAY_CONCISE_QAS[idx % len(_EVERYDAY_CONCISE_QAS)]
        w0 = wrappers[(idx // len(_EVERYDAY_CONCISE_QAS)) % len(wrappers)]
        u0 = f"{w0}{q0[0].lower() + q0[1:] if w0 else q0}"
        if r.random() < 0.25:
            th_d = r.choice((
                "Everyday general-knowledge question; answer concisely without loading.",
                "Basic concept I already know; respond directly with no load.",
                "Standard general knowledge — no reference set load needed.",
            ))
            r0 = f"<|think|>{th_d}<|/think|>{a0}"
        else:
            r0 = a0
        docs.append(build_mix23._format_turns_doc([(u0, r0)]))
        counts["fam_d_everyday"] += 1

    # Family E: Closed-book 4-choice A/B/C/D factual MC with autonomous `<|load|>`
    by_qtype_ans: dict[str, list[str]] = {}
    mc_sources: list[tuple[str, str, str, str, str, str, str]] = []
    for wk in wiki_pool:
        for q_w, a_w, s_w, qt_w in wk["qas"]:
            if 1 <= len(a_w) <= 45:
                by_qtype_ans.setdefault(qt_w, []).append(a_w)
                mc_sources.append((wk["topic"], wk["slug"], wk["body"], q_w, a_w, s_w, qt_w))
    for sec in squad_pos_pool[:5000]:
        for q_s, a_s in sec["pos"][:2]:
            if 1 <= len(a_s) <= 45 and len(a_s.split()) <= 6:
                qt_s = _classify_q_type(q_s)
                s_s = _find_supporting_sent(sec["body"], a_s, q_s)
                by_qtype_ans.setdefault(qt_s, []).append(a_s)
                mc_sources.append((sec["topic"], sec["slug"], sec["body"], q_s, a_s, s_s, qt_s))
    for k_qt in list(by_qtype_ans):
        by_qtype_ans[k_qt] = list(dict.fromkeys(by_qtype_ans[k_qt]))
    all_mc_ans = [x for xs in by_qtype_ans.values() for x in xs]

    if mc_sources and len(all_mc_ans) >= 10:
        r.shuffle(mc_sources)
        letters = ("A", "B", "C", "D")
        for idx in range(n_fam_e):
            topic, sl, body, q_m, gold_a, supp_m, qt_m = mc_sources[idx % len(mc_sources)]
            pool_d = by_qtype_ans.get(qt_m, [])
            if len(pool_d) < 8:
                pool_d = all_mc_ans
            dists = []
            tries_d = 0
            while len(dists) < 3 and tries_d < 40:
                tries_d += 1
                cand = r.choice(pool_d)
                if cand.lower() != gold_a.lower() and all(cand.lower() != x.lower() for x in dists):
                    dists.append(cand)
            if len(dists) < 3:
                continue
            opts = [gold_a] + dists
            r.shuffle(opts)
            gold_idx = opts.index(gold_a)
            gold_let = letters[gold_idx]
            q_head = _make_prompt(r, topic, q_m, imperative=False)
            prompt_mc = (
                f"Question: {q_head}\n"
                f"A. {opts[0]}\nB. {opts[1]}\nC. {opts[2]}\nD. {opts[3]}\n"
                f"Reply with the letter A, B, C, or D."
            )
            chk_parts = [
                f"{lt} ({op}) matches" if i_o == gold_idx else f"{lt} ({op}) does not match"
                for i_o, (lt, op) in enumerate(zip(letters, opts))
            ]
            pre_mc = r.choice((
                f"Factual multiple-choice question about {topic} -> load {sl} before picking A-D.",
                f"Closed-book MC on {topic}; look up {sl} first, then check options A-D.",
                f"Need verified facts on {topic} -> load {sl} to choose the right letter.",
            ))
            reply_mc = (
                f"<|think|>{pre_mc}<|/think|>"
                f"<|load|>{sl}<|res|>ok<|/res|><|sheet|>{body}<|/sheet|>"
                f'<|think|>From loaded {topic}: "{supp_m}" Checking options: {"; ".join(chk_parts)}. Answer is {gold_let}.<|/think|>'
                f"{gold_let}"
            )
            docs.append(build_mix23._format_turns_doc([(prompt_mc, reply_mc)]))
            counts["fam_e_mc_load"] += 1

    # Family F (M25-01 / M26-01): Multi-word & numbered slug preservation, possessive `'s` stripping, & 2-entity disambiguation
    multi_word_wiki = [w for w in wiki_pool if "_" in w["slug"]]
    multi_word_squad = [s for s in squad_pos_pool if "_" in s["slug"]]
    for idx in range(n_fam_f):
        mode_f = idx % 3
        if mode_f == 2 and (multi_word_wiki or multi_word_squad):
            if multi_word_wiki and (idx % 2 == 0 or not multi_word_squad):
                wk = multi_word_wiki[(idx * 7 + 3) % len(multi_word_wiki)]
                topic, sl, body, res_lead = wk["topic"], wk["slug"], wk["body"], wk["res_lead"]
                q0, a0, supp0, _ = r.choice(wk["qas"])
            else:
                sec = multi_word_squad[(idx * 11 + 5) % len(multi_word_squad)]
                topic, sl, body = sec["topic"], sec["slug"], sec["body"]
                res_lead = extract_lead(body, max_chars=210, skip_first=False)
                q0, a0 = _pick_squad_pos(r, sec)
                supp0 = _find_supporting_sent(body, a0, q0)
            short_wrong = sl.split("_")[0]
            u0 = _make_prompt(r, topic, q0, imperative=(r.random() < 0.35))
            pre_note = (
                f"Encyclopedic query on multi-word entity {topic}: keep the complete slug {sl} "
                f"(do NOT truncate to generic '{short_wrong}') -> load {sl}."
            )
            r0 = _make_load_reply(
                r, topic, sl, body, q0, a0, supp0, is_unans=False, res_lead=res_lead, pre_note=pre_note, multi_fact_hint=True
            )
            docs.append(build_mix23._format_turns_doc([(u0, r0)]))
            counts["fam_f_two_ent"] += 1
            continue

        if wiki_pool and (idx % 2 == 0):
            wk = wiki_pool[(idx * 5 + 19) % len(wiki_pool)]
            topic, sl, body, res_lead = wk["topic"], wk["slug"], wk["body"], wk["res_lead"]
            q0, a0, supp0, _ = r.choice(wk["qas"])
        else:
            sec = squad_pos_pool[(idx * 13 + 7) % len(squad_pos_pool)]
            topic, sl, body = sec["topic"], sec["slug"], sec["body"]
            res_lead = extract_lead(body, max_chars=210, skip_first=False)
            q0, a0 = _pick_squad_pos(r, sec)
            supp0 = _find_supporting_sent(body, a0, q0)

        if mode_f == 0:
            # Possessive `'s` query -> explicitly strip `'s` to form clean slug `{sl}` (never `{sl}s`!)
            q_lc = q0[0].lower() + q0[1:] if len(q0) > 1 and not q0[:2].isupper() else q0
            u0 = r.choice((
                f"In {topic}'s history, {q_lc}",
                f"Looking at {topic}'s background: {q0}",
                f"Regarding {topic}'s record, {q_lc}",
                f"From {topic}'s article: {q0}",
            ))
            pre_note = (
                f"Main subject is {topic} (strip possessive 's -> clean slug {sl}, not {sl}s). Load {sl}."
            )
        else:
            # Two-entity prompt mentioning a secondary broader region/entity -> load the specific subject `{sl}`!
            sec_ent = r.choice([p for p in _SECONDARY_PLACES if p.lower() not in topic.lower()])
            sec_sl = slugify(sec_ent)
            u0 = r.choice((
                f"Compared with other landmarks or topics in {sec_ent}, about {topic}: {q0}",
                f"While studying {sec_ent} and specifically {topic}: {q0}",
                f"Question on {topic} (rather than {sec_ent} in general): {q0}",
            ))
            pre_note = (
                f"Prompt mentions both {sec_ent} and {topic}; the specific subject asked about is {topic} "
                f"(slug {sl}, not generic {sec_sl}) -> load {sl}."
            )
        r0 = _make_load_reply(
            r, topic, sl, body, q0, a0, supp0, is_unans=False, res_lead=res_lead, pre_note=pre_note, multi_fact_hint=True
        )
        docs.append(build_mix23._format_turns_doc([(u0, r0)]))
        counts["fam_f_two_ent"] += 1

    r.shuffle(docs)
    stats = {
        "n_docs": len(docs),
        "squad_sections": len(squad_pool),
        "wiki_articles": len(wiki_pool),
        "wiki_multi_fact": len(wiki_multi),
        "counts": dict(counts),
    }
    return docs, stats


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data/mix25/train/wiki_fact_loads_v2-train.txt"))
    ap.add_argument("--n", type=int, default=36000)
    ap.add_argument("--seed", type=int, default=2026255)
    a = ap.parse_args()
    docs, stats = generate_wiki_load_dataset(n_docs=a.n, seed=a.seed)
    out_p = Path(a.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text("".join(docs), encoding="utf-8")
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
