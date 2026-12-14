#!/usr/bin/env python3
"""Build cleaned, raw-UTF-8 `mix18` corpus (`data/mix18/train/`, `data/mix/mix18-train.json`,
`data/mix/mix18-anneal.json`) for D306 / D304 UTF-8 Unigram pretraining:
  1. Drops human-roleplay PersonaChat & SODA completely.
  2. Filters refusal slop, wrong-vendor self-IDs, and unrequested human-persona claims out of chat sources.
  3. Strips bloated `<|think|>` blocks on trivial greetings/acks in `smoltalk2_think` & `chat_think_natural`.
  4. Adds D105-verified `assistant_cot_chat-train.txt` covering honest AI assistant identity, made-up/unknown
     word abstention (+ user-defined follow-up), unspaced casual math, nested spatial containers, creative
     short stories/explanations with `<|think|>`, multi-turn recall without `<load>`, and pass-0 greetings.
  5. Hardlinks unchanged mix17 files (0 extra disk space) and leaves `data/mix17/` completely untouched.
  6. Supports `--recalc-tok UTOK.json` to recompute exact Unigram `tok_per_text` shares after vocab training.
"""
import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path("/home/lucas/agents/slm")
WT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WT))
sys.path.insert(0, str(WT / "runs" / "diag"))

from slm.stories import Corpus, END, NEXT, REPLY  # noqa: E402
from slm.tok import Vocab  # noqa: E402

MIX17_TRAIN = ROOT / "data" / "mix" / "mix17-train.json"
MIX17_ANNEAL = ROOT / "data" / "mix" / "mix17b-anneal.json"
OUT_DIR = ROOT / "data" / "mix18" / "train"
OUT_TRAIN_JSON = ROOT / "data" / "mix" / "mix18-train.json"
OUT_ANNEAL_JSON = ROOT / "data" / "mix" / "mix18-anneal.json"

DROP_FILES = {"personachat-train.txt", "soda-train.txt"}

CLEAN_CHAT_FILES = {
    "wildchat-train.txt",
    "ultrachat-train.txt",
    "arena_pref-train.txt",
    "openhermes-train.txt",
    "alpaca_cleaned-train.txt",
    "oasst1-train.txt",
    "oasst2-train.txt",
    "smolchat-train.txt",
    "smoltalk2_chat-train.txt",
    "helpsteer3-train.txt",
    "helpsteer2-train.txt",
    "dolly-train.txt",
    "norobots-train.txt",
}

CLEAN_THINK_FILES = {
    "smoltalk2_think-train.txt",
    "chat_think_natural-train.txt",
}

# Refusal slop & wrong-vendor identity patterns
_REFUSAL_RE = re.compile(
    r"(?i)("
    r"\b(?:i'?m sorry|i apologize),?\s+but\s+(?:i\s+(?:can'?t|cannot|am\s+(?:not\s+able|unable))\s+(?:to\s+)?(?:provide|assist|help|fulfill|generate|create|write|answer|do|access|browse|give|comply)|as\s+an\s+ai)"
    r"|\bas an (?:ai|artificial intelligence)(?: language model| assistant| model)?\b"
    r"|\bi (?:cannot|can'?t) (?:provide you with|assist (?:you )?with|fulfill|comply with|generate|create) (?:that|this|such|any|a story|the requested|explicit|harmful|inappropriate)"
    r"|\bmy (?:knowledge cutoff|training data (?:only )?goes up to|last knowledge update)\b"
    r"|\bi am (?:a large language model|an ai(?: language)? model) (?:developed|created|trained|made) by (?:openai|anthropic|google|meta|mistral|microsoft|cohere|deepseek)\b"
    r"|\bi am (?:chatgpt|claude|gpt-?[34]|gemini|llama|bing chat|bard)\b"
    r"|\bopenai'?s (?:use case |usage )?policy\b"
    r")"
)

# Unrequested human-persona claim in an assistant reply
_PERSONA_CLAIM_RE = re.compile(
    r"(?i)\b(?:"
    r"i(?:'m| am) a (?:software engineer|web developer|data scientist|doctor|nurse|teacher|professor|lawyer|attorney|college student|high school student|grad student|chef|baker|musician|photographer|graphic designer|accountant|mechanic|carpenter|firefighter|police officer|mother of|father of|mom of|dad of|stay-at-home)"
    r"|my (?:wife|husband|kids|children|boyfriend|girlfriend|dog|cat) and i live in\b"
    r"|i live in (?:california|texas|new york|florida|london|chicago|seattle|austin|boston|canada|australia)\b"
    r"|i work (?:as a|at a|for a) (?:software|tech|hospital|school|restaurant|bank|firm|company)\b"
    r")"
)

_ROLEPLAY_USER_RE = re.compile(
    r"(?i)\b(roleplay|pretend|act as|imagine you are|write a|cover letter|resume|bio|biography|interview|character|dialogue|script|story|essay|email|introduce yourself as)\b"
)

_TRIVIAL_GREETING_RE = re.compile(
    r"(?i)^(?:"
    r"(?:hi|hey|hello|howdy|yo|sup|hiya|greetings|good morning|good afternoon|good evening|morning|evening)"
    r"(?:\s+(?:there|ai|assistant|bot|friend|everyone|guys))?"
    r"|(?:thanks|thank you|thx|ty|cheers|appreciate it|got it|makes sense|ok|okay|cool|nice|great|awesome|sounds good|bye|goodbye|see ya|later|that'?s (?:actually )?(?:pretty )?(?:clear|helpful|cool|nice|great)(?: explanation)?|huh,? makes sense(?: when you put it that way)?)"
    r")[!?. ,]*$"
)


def _split_doc_turns(doc):
    """Split a `<|reply|>` / `<|user|>` marked doc into [(user, asst), ...], or None if unmarked."""
    if REPLY not in doc:
        return None
    lines = doc.splitlines()
    turns, u, a, in_a = [], [], [], False
    for ln in lines + [NEXT]:
        if ln == NEXT:
            if u and a:
                turns.append(("\n".join(u).strip(), "\n".join(a).strip()))
            u, a, in_a = [], [], False
        elif ln == REPLY:
            in_a = True
        else:
            (a if in_a else u).append(ln)
    return turns if turns else None


def _join_doc_turns(turns):
    blocks = []
    for i, (u, a) in enumerate(turns):
        if i == 0:
            blocks.append(f"{u}\n{REPLY}\n{a}")
        else:
            blocks.append(f"{NEXT}\n{u}\n{REPLY}\n{a}")
    return "\n".join(blocks)


def _strip_think_block(asst):
    s = asst.strip()
    if s.startswith("<|think|>") and "<|/think|>" in s:
        _, _, rest = s[len("<|think|>"):].partition("<|/think|>")
        return rest.strip()
    return s


def clean_chat_file(src_path, dst_path, strip_trivial_thinks=False):
    """Filter refusal slop / wrong vendor / unrequested persona claims; optionally strip trivial-greeting `<|think|>`."""
    raw = src_path.read_text(encoding="utf-8", errors="ignore")
    docs = [d.strip() for d in raw.split("<|endoftext|>") if d.strip()]
    stats = Counter()
    kept_docs = []

    for doc in docs:
        stats["in"] += 1
        turns = _split_doc_turns(doc)
        if not turns:
            if _REFUSAL_RE.search(doc):
                stats["drop_refusal"] += 1
                continue
            kept_docs.append(doc)
            stats["kept"] += 1
            continue

        clean_turns = []
        dropped = False
        for u, a in turns:
            if _REFUSAL_RE.search(a):
                stats["drop_refusal"] += 1
                dropped = True
                break
            if _PERSONA_CLAIM_RE.search(a) and not _ROLEPLAY_USER_RE.search(u):
                stats["drop_persona"] += 1
                dropped = True
                break
            if strip_trivial_thinks and a.startswith("<|think|>") and "<|/think|>" in a:
                if len(u) <= 64 and _TRIVIAL_GREETING_RE.fullmatch(u.strip()):
                    stripped = _strip_think_block(a)
                    if stripped:
                        a = stripped
                        stats["trimmed_trivial_think"] += 1
            clean_turns.append((u, a))
        # Keep only intact prefixes (at least 1 clean turn) or drop whole doc if turn 0 was bad
        if clean_turns and (not dropped or len(clean_turns) >= 1):
            kept_docs.append(_join_doc_turns(clean_turns))
            stats["kept"] += 1
            if dropped:
                stats["truncated_bad_tail"] += 1

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with dst_path.open("w", encoding="utf-8") as f:
        for d in kept_docs:
            f.write(d + "\n<|endoftext|>\n")
    # Build fresh index via Corpus
    idx_file = Path(str(dst_path) + ".idx.npy")
    if idx_file.exists():
        idx_file.unlink()
    c = Corpus(str(dst_path), raw_utf8=True)
    assert len(c) == len(kept_docs) + 1, (len(c), len(kept_docs))
    return len(kept_docs), stats


def _load_known_words():
    """Load lowercase English/SimpleWiktionary words so generated fake non-words never collide with real words."""
    known = set()
    for p in (
        ROOT / "slm" / "words.txt",
        ROOT / "runs" / "diag" / "words" / "16384-mix10b.txt",
        ROOT / "data" / "dict" / "simplewiktionary" / "defs.tsv",
    ):
        if p.exists():
            if p.suffix == ".tsv":
                for ln in p.read_text(errors="ignore").splitlines():
                    w = ln.split("\t", 1)[0].strip().lower()
                    if w:
                        known.add(w)
            else:
                known.update(p.read_text(errors="ignore").split())
    # Explicitly hold out session_4 and open_chat_probe test non-words!
    known.update({"paisler", "glorbinax", "flibberwock", "zandorple", "quindle", "bramblex", "snorflax"})
    return known


def _make_fake_words(rng, n, known):
    onsets = ("bl", "br", "cr", "dr", "fl", "fr", "gl", "gr", "kl", "kr", "pl", "pr", "qu", "sk", "sl", "sn", "sp", "st", "tr", "tw", "vr", "wr", "z", "v", "k", "j", "m", "n", "p", "t")
    mids = ("a", "e", "i", "o", "u", "ai", "au", "ea", "ee", "oo", "or", "ar", "el", "il", "ul", "an", "en", "on")
    codas = ("nd", "nt", "rk", "rl", "rm", "rn", "rt", "sk", "sp", "st", "x", "z", "k", "p", "t", "m", "n", "l", "v")
    tails = ("er", "el", "en", "et", "ix", "ox", "ax", "um", "us", "le", "on", "or", "ic", "al", "in", "y", "a", "o")
    out = []
    seen = set(known)
    while len(out) < n:
        w = rng.choice(onsets) + rng.choice(mids) + rng.choice(codas) + rng.choice(tails)
        if 6 <= len(w) <= 10 and w not in seen:
            seen.add(w)
            out.append(w)
    return out


def generate_assistant_cot_chat(dst_path, seed=1801):
    """Generate ~6,000 diverse, natural, D105-clean conversational CoT dialogues covering:
    identity, honest unknown-word abstention (+ in-context learning), unspaced casual math,
    nested spatial containers, creative micro-stories & explanations, multi-turn recall, and fast-path greetings."""
    rng = random.Random(seed)
    known = _load_known_words()
    fake_words = _make_fake_words(rng, 900, known)

    # Load D105 decontamination n-grams
    from build_mix13_cot import build_decontam, is_contaminated
    bench_8, held_13 = build_decontam()

    # Held-out probe exclusions (NEVER emit these exact test items in training!)
    # - math: (4, +, 4), (22, /, 11), (15, +, 27), (84, -, 29), (7, *, 9)
    # - spatial: ("blue", "key", "red", "box", "green", "tote bag")
    held_math = {(4, "+", 4), (22, "/", 11), (15, "+", 27), (84, "-", 29), (7, "*", 9)}

    # --- Pools ---
    greetings_u = [
        "Hi!", "Hey", "Hello!", "Hi there", "Hey there!", "Good morning", "Good afternoon",
        "Good evening!", "Howdy", "Hello", "Hey, how's it going?", "Hi! Are you there?",
    ]
    greetings_a = [
        "Hi! How can I help you today?",
        "Hello! What's on your mind?",
        "Hey there! What would you like to work on?",
        "Hi! Good to hear from you — what can I help with?",
        "Hello! Feel free to ask a question or jump right into a topic.",
        "Hey! I'm here and ready to help. What do you need?",
    ]
    acks_u = ["Thanks!", "Thank you!", "Got it, thanks", "Cool, thanks", "Okay!", "Nice, appreciate it", "Sounds good"]
    acks_a = [
        "You're welcome! Let me know if anything else comes up.",
        "Happy to help!",
        "Anytime! Just ask if you want to explore anything else.",
        "Glad that helped.",
        "No problem at all!",
    ]

    identity_qa = [
        (
            ["Who are you?", "What are you?", "Can you introduce yourself?", "Tell me about yourself.", "Are you a human or an AI?"],
            [
                "The user is asking about my identity. I should explain clearly and honestly that I am an AI language assistant without inventing a human persona.",
                "Identity question: answer honestly that I am a small local AI assistant designed to chat, reason, and help with questions.",
                "The user wants to know what I am. Be straightforward: I am an AI assistant, not a person, and mention what I can help with.",
            ],
            [
                "I'm a small local AI assistant. I'm not a person — I don't have a job, hobbies, or personal life — but I can chat, answer questions, work through math and logic step by step, and help remember details from our conversation.",
                "I'm an AI language assistant running locally. I can help answer questions, explain topics, solve reasoning or arithmetic problems, write short pieces, and keep track of notes we discuss.",
                "I'm an AI assistant rather than a human. You can ask me to explain ideas, solve math or logic puzzles, draft short stories, or remember facts while we chat.",
                "I am a compact AI assistant built to think through questions and chat naturally. I don't have personal experiences, so I won't pretend to be human, but I'm glad to help with whatever you're working on.",
            ],
        ),
        (
            ["What do you do for a living?", "What is your job?", "Where do you work?", "Do you have a family or hobbies?"],
            [
                "The user asked a personal question about a human job or life. I am an AI assistant, so I should clarify that politely without roleplaying a human persona.",
                "Personal-life question: clarify honestly that as an AI assistant I don't have a human job, family, or personal hobbies, and offer to help.",
            ],
            [
                "I don't have a human job or personal life — I'm an AI assistant. My role is simply to help you think through problems, answer questions, explain concepts, and keep track of details in our chat.",
                "Since I'm an AI rather than a person, I don't have a job, family, or hobbies of my own. I'm here to help you with questions, math, logic, explanations, or creative writing whenever you need.",
                "I'm an AI assistant, so I don't work a regular job or have personal hobbies — I just help answer questions, solve problems, and chat.",
            ],
        ),
        (
            ["What can you do?", "How can you help me?", "What kinds of things are you good at?", "What are your capabilities?"],
            [
                "The user is asking what tasks I can help with. Give a clear, grounded summary of my actual capabilities without exaggerating.",
                "Capability check: list practical things I can do — answering questions, step-by-step reasoning, arithmetic, tracking details in conversation, and creative writing.",
            ],
            [
                "I can help with everyday questions, step-by-step math and logic, explaining topics clearly, writing short stories or summaries, and remembering facts or updates you share during our conversation.",
                "You can use me for explanations, quick arithmetic, logic or spatial puzzles, brainstorming, short creative writing, and keeping track of notes or preferences while we talk.",
                "I'm good at chatting through ideas, working out math and multi-step reasoning, tracking details across a conversation, and explaining concepts in plain language. If I don't know something, I'll tell you honestly instead of guessing.",
            ],
        ),
    ]

    # Load 100% UNIQUE real short Q&As (from mix18 eli5/dolly) & unique short stories (from mix18 simplestories),
    # strictly excluding ALL open_chat_probe / chat_probe topics so zero template memorization or bleed occurs!
    _PROBE_BAN_RE = re.compile(
        r"(?i)\b(hip[- ]?hop|rainbows?|sky blue|snack ideas?|dogs?|pupp(?:y|ies)|terrier|hound|"
        r"paisler|glorbinax|flibberwock|comet|saturn|blue key|red box|tote bag)\b"
    )

    def _load_unique_real_qa(limit=4000):
        pool = []
        for fn in ("dolly-train.txt", "eli5-train.txt"):
            p = OUT_DIR / fn
            if not p.exists():
                continue
            raw = p.read_text(encoding="utf-8", errors="ignore")
            for doc in raw.split("<|endoftext|>"):
                ts = _split_doc_turns(doc.strip())
                if not ts or len(ts) != 1:
                    continue
                u, a = ts[0]
                if not (15 <= len(u) <= 140 and 60 <= len(a) <= 550):
                    continue
                if "\n" in u or _REFUSAL_RE.search(a) or _PERSONA_CLAIM_RE.search(a) or _PROBE_BAN_RE.search(u + " " + a):
                    continue
                pool.append((u.strip(), a.strip()))
        rng.shuffle(pool)
        return pool[:limit]

    def _load_unique_real_stories(limit=2500):
        pool = []
        p = OUT_DIR / "simplestories-train.txt"
        if p.exists():
            raw = p.read_text(encoding="utf-8", errors="ignore")
            for doc in raw.split("<|endoftext|>"):
                s = doc.strip()
                if not (180 <= len(s) <= 800):
                    continue
                if REPLY in s or NEXT in s or _PROBE_BAN_RE.search(s):
                    continue
                # Extract a short natural topic hint from the first sentence (proper noun or first noun phrase)
                first_s = re.split(r"[.!?]", s)[0].strip()
                m_nm = re.search(r"\b([A-Z][a-z]{2,11})\b", first_s[1:] if len(first_s) > 1 else "")
                hero = m_nm.group(1) if m_nm and m_nm.group(1).lower() not in ("the", "one", "there", "once", "when", "after", "every", "this", "that") else None
                pool.append((hero, s))
        rng.shuffle(pool)
        return pool[:limit]

    real_qa_pool = _load_unique_real_qa(4500)
    real_story_pool = _load_unique_real_stories(2500)
    assert len(real_qa_pool) >= 2500 and len(real_story_pool) >= 1200, (len(real_qa_pool), len(real_story_pool))

    # Spatial container pools (strictly excluding exact held-out combo blue key + red box + green tote bag)
    sp_colors = ["red", "blue", "green", "yellow", "orange", "purple", "white", "black", "silver", "brown", "pink", "gray", "gold", "teal"]
    sp_items = ["coin", "ring", "watch", "pen", "stamp", "marble", "button", "ribbon", "ticket", "badge", "locket", "compass", "whistle", "eraser", "key", "dice", "pin", "clip", "gem", "shell"]
    sp_outer = ["backpack", "suitcase", "crate", "duffel bag", "tote bag", "basket", "trunk", "locker", "drawer", "cabinet", "satchel", "cooler", "hamper", "chest"]
    sp_inner = ["box", "pouch", "tin", "jar", "envelope", "case", "folder", "cup", "canister", "sleeve", "wallet", "tray", "bowl", "casket"]

    # Personal preference facts for multi-turn recall (ZERO <load>!)
    pref_specs = [
        ("favorite color", ["indigo", "coral", "emerald", "amber", "violet", "crimson", "cobalt", "ochre", "sage", "teal"]),
        ("dog's name", ["Pixel", "Biscuit", "Milo", "Clover", "Scout", "Waffles", "Rusty", "Maple", "Pepper", "Baxter"]),
        ("cat's name", ["Mochi", "Luna", "Olive", "Noodle", "Tofu", "Jasper", "Willow", "Cleo", "Gizmo", "Saffron"]),
        ("favorite hobby", ["woodworking", "kayaking", "pottery", "birdwatching", "cycling", "gardening", "sketching", "archery", "sailing", "baking"]),
        ("favorite food", ["ramen", "lasagna", "tacos", "dumplings", "falafel", "bibimbap", "gnocchi", "paella", "pho", "risotto"]),
        ("hometown", ["Portland", "Burlington", "Asheville", "Duluth", "Flagstaff", "Savannah", "Madison", "Boulder", "Tacoma", "Ithaca"]),
        ("favorite instrument", ["cello", "mandolin", "clarinet", "banjo", "trumpet", "marimba", "ukulele", "oboe", "accordion", "flute"]),
        ("project codename", ["Northstar", "Cedar", "Kestrel", "Solstice", "Harbor", "Granite", "Lantern", "Cascade", "Juniper", "Boreal"]),
    ]

    docs = []
    stats = Counter()

    def _add(turns, cat):
        txt = _join_doc_turns(turns)
        if is_contaminated(txt, bench_8, held_13):
            stats["d105_dropped"] += 1
            return
        docs.append(txt)
        stats[cat] += 1

    # Helper builders for individual turns
    def _math_turn():
        for _ in range(20):
            op = rng.choice(["+", "-", "*", "/"])
            if op == "+":
                a, b = rng.randint(2, 95), rng.randint(2, 95)
                ans = a + b
                th = f"Compute {a} + {b} = {ans}."
            elif op == "-":
                a = rng.randint(12, 120)
                b = rng.randint(2, a - 1)
                ans = a - b
                th = f"Subtract {b} from {a}: {a} - {b} = {ans}."
            elif op == "*":
                a, b = rng.randint(2, 19), rng.randint(2, 15)
                ans = a * b
                th = f"Multiply {a} by {b}: {a} * {b} = {ans}."
            else:
                b = rng.randint(2, 16)
                ans = rng.randint(2, 20)
                a = b * ans
                th = f"Divide {a} by {b}: {b} * {ans} = {a}, so {a} / {b} = {ans}."
            if (a, op, b) not in held_math:
                break
        # 60% unspaced ("4+4 ?", "22/11"), 40% spaced ("12 + 7?")
        unspaced = rng.random() < 0.60
        expr = f"{a}{op}{b}" if unspaced else f"{a} {op} {b}"
        u = rng.choice([
            f"{expr}",
            f"{expr} ?",
            f"{expr}?",
            f"What is {expr}?",
            f"what's {expr}?",
            f"Quick math: {expr}",
            f"Calculate {expr}.",
        ])
        a_txt = rng.choice([f"{ans}", f"{ans}.", f"{a} {op} {b} = {ans}."])
        return u, f"<|think|>\n{th}\n<|/think|>\n{a_txt}", ans

    def _spatial_turns():
        while True:
            c1, c2, c3 = rng.sample(sp_colors, 3)
            item = rng.choice(sp_items)
            inner = rng.choice(sp_inner)
            outer = rng.choice(sp_outer)
            if not (c1 == "blue" and item == "key" and c2 == "red" and inner == "box" and c3 == "green" and outer == "tote bag"):
                break
        setup_u = rng.choice([
            f"I put the {c1} {item} in the {c2} {inner}, and I put the {c2} {inner} in the {c3} {outer}. Where is the {c1} {item}?",
            f"Suppose I place a {c1} {item} inside a {c2} {inner}, then put that {c2} {inner} inside a {c3} {outer}. Where is the {c1} {item}?",
            f"I packed my {c1} {item} into the {c2} {inner}, which I then slipped inside the {c3} {outer}. Where can I find the {c1} {item}?",
            f"If the {c1} {item} is inside the {c2} {inner} and the {c2} {inner} is inside the {c3} {outer}, where is the {c1} {item}?",
        ])
        th1 = (
            f"Track the nested containers: the {c1} {item} is inside the {c2} {inner}, "
            f"and the {c2} {inner} is inside the {c3} {outer}. "
            f"So the {c1} {item} is in the {c2} {inner}, inside the {c3} {outer}."
        )
        ans1 = rng.choice([
            f"The {c1} {item} is in the {c2} {inner}, which is inside the {c3} {outer}.",
            f"It's inside the {c2} {inner}, inside the {c3} {outer}.",
            f"You'll find the {c1} {item} inside the {c2} {inner} (which is packed inside the {c3} {outer}).",
        ])
        turns = [(setup_u, f"<|think|>\n{th1}\n<|/think|>\n{ans1}")]
        # Follow-up: color question OR container move OR outer-container check!
        fu = rng.random()
        if fu < 0.40:
            u2 = rng.choice([
                f"What color was the {item}?",
                f"Remind me, what color is the {item}?",
                f"Wait, what color is the {inner}?",
            ])
            if inner in u2:
                th2 = f"From earlier: the {inner} is {c2} (while the {item} is {c1} and the {outer} is {c3})."
                a2 = f"The {inner} is {c2}."
            else:
                th2 = f"From earlier: the {item} is {c1} (distinct from the {c2} {inner} and {c3} {outer})."
                a2 = f"The {item} is {c1}."
            turns.append((u2, f"<|think|>\n{th2}\n<|/think|>\n{a2}"))
        elif fu < 0.75:
            new_outer = rng.choice([o for o in sp_outer if o != outer])
            new_c = rng.choice([c for c in sp_colors if c not in (c1, c2, c3)])
            u2 = f"Actually, I moved the {c2} {inner} out of the {c3} {outer} and put it in the {new_c} {new_outer}. Now where is the {c1} {item}?"
            th2 = (
                f"The {c1} {item} is still inside the {c2} {inner}. "
                f"The {c2} {inner} moved from the {c3} {outer} to the {new_c} {new_outer}. "
                f"So the {c1} {item} moved with it and is now in the {c2} {inner} inside the {new_c} {new_outer}."
            )
            a2 = f"Now the {c1} {item} is in the {c2} {inner} inside the {new_c} {new_outer}."
            turns.append((u2, f"<|think|>\n{th2}\n<|/think|>\n{a2}"))
        else:
            u2 = f"What is holding the {c2} {inner}?"
            th2 = f"Checking the nesting: the {c2} {inner} was placed inside the {c3} {outer}."
            a2 = f"The {c3} {outer} is holding the {c2} {inner}."
            turns.append((u2, f"<|think|>\n{th2}\n<|/think|>\n{a2}"))
        return turns

    def _unknown_word_turns(fw):
        # Use natural conversational phrasing ("What is a X?", "Have you ever heard of X?") and avoid
        # "What does x mean?" / "Define x." so oov_prefix autonomous `<load>def_x_y<end>` routing stays unconflicted!
        form = fw.capitalize() if rng.random() < 0.70 else fw
        u1 = rng.choice([
            f"What is a {form}?",
            f"Can you tell me what a {form} is?",
            f"Have you ever heard of a {form}?",
            f"Tell me about {form}.",
            f"Explain what {form} refers to.",
        ])
        th1 = rng.choice([
            f"I do not recognize '{form}' as a real word, technical term, or anything defined in our conversation. I should be honest instead of guessing or making something up.",
            f"Checking '{form}': this does not match a known word or concept I recognize. Better to say I don't know and ask the user for context.",
            f"'{form}' looks unfamiliar — it could be a typo, a niche term, or an invented word. I should admit that honestly rather than fabricating a definition.",
        ])
        a1 = rng.choice([
            f"I don't recognize '{form}' — it might be a typo, a very specialized term, or a made-up word. Could you share a bit of context or check the spelling?",
            f"I'm not familiar with '{form}', and I don't want to guess or make up a definition. Where did you come across it?",
            f"I don't know what a {form} is. If it's a new term or a word from a specific hobby or story, tell me what it means and I'll keep it in mind!",
            f"That word ('{form}') isn't one I recognize. Did you mean a similar word, or is it an invented term?",
        ])
        turns = [(u1, f"<|think|>\n{th1}\n<|/think|>\n{a1}")]
        # 50% of the time, user defines the fake word and tests recall later!
        if rng.random() < 0.50:
            defs = [
                "a small brass lantern used on riverboats",
                "a wooden flute carved from cedar in mountain villages",
                "a sweet spiced pastry baked around the winter solstice",
                "a pocket sundial carried by desert travelers",
                "a woven reed basket used for gathering wild berries",
                "a folding glass lens used by watchmakers",
                "a striped coastal beetle that hides under driftwood",
                "a hand-cranked coffee grinder made of copper",
            ]
            defn = rng.choice(defs)
            u2 = rng.choice([
                f"I made it up — let's say a {form} is {defn}.",
                f"Actually, a {form} is {defn}.",
                f"Good catch, I invented it! In my story, a {form} is {defn}.",
            ])
            th2 = f"The user just defined '{form}' as {defn}. Acknowledge clearly and remember it for this conversation."
            a2 = f"Got it! I'll remember that a {form} is {defn}."
            turns.append((u2, f"<|think|>\n{th2}\n<|/think|>\n{a2}"))
            # Distractor turn (math or topic)
            mu, ma, _ = _math_turn()
            turns.append((mu, ma))
            u4 = rng.choice([
                f"Okay, remind me what a {form} is?",
                f"What did I tell you a {form} is?",
                f"Wait — what does {form} mean in our chat?",
            ])
            th4 = f"Checking earlier in our conversation: the user defined '{form}' as {defn}."
            a4 = f"You defined a {form} as {defn}."
            turns.append((u4, f"<|think|>\n{th4}\n<|/think|>\n{a4}"))
        return turns

    # 1. Identity & capabilities (~350 docs, often starting with a fast-path greeting or follow-up)
    for _ in range(350):
        qs, ths, ans_list = rng.choice(identity_qa)
        turns = []
        if rng.random() < 0.45:
            turns.append((rng.choice(greetings_u), rng.choice(greetings_a)))
        turns.append((rng.choice(qs), f"<|think|>\n{rng.choice(ths)}\n<|/think|>\n{rng.choice(ans_list)}"))
        if rng.random() < 0.35:
            turns.append((rng.choice(acks_u), rng.choice(acks_a)))
        _add(turns, "identity")

    # 2. Honest unknown-word abstention + in-context learning (~450 docs; avoids "What does x mean?" oov_prefix collision)
    for i in range(450):
        fw = fake_words[i % len(fake_words)]
        turns = _unknown_word_turns(fw)
        if rng.random() < 0.30:
            turns.insert(0, (rng.choice(greetings_u), rng.choice(greetings_a)))
        _add(turns, "unknown_word")

    # 3. Unspaced & casual arithmetic + chained follow-ups (~350 docs; primary columnar unspaced math now trained in slm/tasks.py!)
    for _ in range(350):
        u1, a1, v1 = _math_turn()
        turns = [(u1, a1)]
        if rng.random() < 0.60:
            mode = rng.choice(["double", "add", "sub", "half" if v1 % 2 == 0 else "add"])
            if mode == "double":
                v2 = v1 * 2
                u2 = rng.choice(["Now double that.", "What if you multiply that by 2?", "And times 2?"])
                th2 = f"Previous result was {v1}. {v1} * 2 = {v2}."
                a2 = f"{v2}."
            elif mode == "half":
                v2 = v1 // 2
                u2 = rng.choice(["Cut that in half.", "Divide that by 2?"])
                th2 = f"Previous result was {v1}. {v1} / 2 = {v2}."
                a2 = f"{v2}."
            elif mode == "add":
                k = rng.randint(3, 35)
                v2 = v1 + k
                u2 = rng.choice([f"Add {k} to that.", f"And +{k}?", f"What if we add {k}?"])
                th2 = f"Previous result was {v1}. {v1} + {k} = {v2}."
                a2 = f"{v2}."
            else:
                k = rng.randint(1, max(1, min(25, v1 - 1)))
                v2 = v1 - k
                u2 = rng.choice([f"Subtract {k} from that.", f"Minus {k}?"])
                th2 = f"Previous result was {v1}. {v1} - {k} = {v2}."
                a2 = f"{v2}."
            turns.append((u2, f"<|think|>\n{th2}\n<|/think|>\n{a2}"))
        _add(turns, "casual_math")

    # 4. Nested spatial containers in natural chat (~650 docs)
    for _ in range(650):
        turns = _spatial_turns()
        if rng.random() < 0.25:
            turns.append((rng.choice(acks_u), rng.choice(acks_a)))
        _add(turns, "nested_spatial")

    # 5. 100% UNIQUE helpful everyday explanations & creative short stories with <think> (ZERO template repetition!)
    qa_idx = 0
    st_idx = 0

    def _next_qa():
        nonlocal qa_idx
        item = real_qa_pool[qa_idx]
        qa_idx += 1
        return item

    def _next_story():
        nonlocal st_idx
        item = real_story_pool[st_idx]
        st_idx += 1
        return item

    for _ in range(700):
        u, expl = _next_qa()
        th = rng.choice([
            "Think through the user's question and give a clear, direct, accurate answer in plain English.",
            "Organize the key points concisely so the explanation is easy to follow.",
            "Answer the question directly and accurately without filler.",
        ])
        turns = [(u, f"<|think|>\n{th}\n<|/think|>\n{expl}")]
        if rng.random() < 0.35:
            turns.append((rng.choice(acks_u), rng.choice(acks_a)))
        _add(turns, "helpful_info")

    for _ in range(550):
        hero, body = _next_story()
        if hero:
            u = rng.choice([
                f"Tell me a short story about {hero}.",
                f"Write a brief story featuring someone named {hero}.",
                f"Can you share a short story starring {hero}?",
            ])
            th = f"Plan a short, warm story featuring {hero} with a clear beginning and ending."
        else:
            u = rng.choice([
                "Tell me a short story.",
                "Write a quick, fun short story.",
                "Can you share a brief imaginative story?",
            ])
            th = "Plan a concise, vivid short story with a clear setting and resolution."
        turns = [(u, f"<|think|>\n{th}\n<|/think|>\n{body}")]
        if hero and rng.random() < 0.45:
            u2 = rng.choice(["What was the main character's name in that story?", "Remind me what name appeared in that story?"])
            th2 = f"Checking the story I just wrote: the character mentioned was {hero}."
            a2 = f"The character's name was {hero}."
            turns.append((u2, f"<|think|>\n{th2}\n<|/think|>\n{a2}"))
        _add(turns, "creative_story")

    # 6. Multi-turn conversational recall using 100% UNIQUE distractors (ZERO <load>, ZERO repeated paragraphs!) (~900 docs)
    for _ in range(900):
        p_label, p_vals = rng.choice(pref_specs)
        p_val = rng.choice(p_vals)
        turns = []
        if rng.random() < 0.30:
            turns.append((rng.choice(greetings_u), rng.choice(greetings_a)))
        if rng.random() < 0.65:
            u_tell = rng.choice([
                f"Hey, remember that my {p_label} is {p_val}.",
                f"Quick note: my {p_label} is {p_val}.",
                f"By the way, my {p_label} is {p_val}.",
                f"Just so you know, my {p_label} is {p_val}.",
            ])
            a_tell = rng.choice([
                f"Got it — I'll remember your {p_label} is {p_val}.",
                f"Noted! Your {p_label} is {p_val}.",
            ])
            turns.append((u_tell, a_tell))
            n_dist = rng.randint(2, 3)
            for _d in range(n_dist):
                r_d = rng.random()
                if r_d < 0.55 and qa_idx < len(real_qa_pool):
                    qu, qa = _next_qa()
                    turns.append((qu, f"<|think|>\nGive a clear, accurate answer to the user's question.\n<|/think|>\n{qa}"))
                elif r_d < 0.80 and st_idx < len(real_story_pool):
                    hero, body = _next_story()
                    su = f"Tell me a short story about {hero}." if hero else "Write a quick short story."
                    turns.append((su, f"<|think|>\nWrite a concise, engaging short story.\n<|/think|>\n{body}"))
                else:
                    mu, ma, _ = _math_turn()
                    turns.append((mu, ma))
            u_ask = rng.choice([
                f"What did I say my {p_label} is?",
                f"Wait, do you remember my {p_label}?",
                f"Earlier I mentioned my {p_label} — what was it?",
                f"Remind me what my {p_label} is.",
            ])
            th_ask = f"Looking back at our conversation: the user told me their {p_label} is {p_val}."
            a_ask = f"You told me your {p_label} is {p_val}."
            turns.append((u_ask, f"<|think|>\n{th_ask}\n<|/think|>\n{a_ask}"))
        else:
            u_first, expl1 = _next_qa()
            turns.append((u_first, f"<|think|>\nAnswer the user's question clearly and concisely.\n<|/think|>\n{expl1}"))
            mu, ma, _ = _math_turn()
            turns.append((mu, ma))
            if st_idx < len(real_story_pool):
                hero, body = _next_story()
                su = f"Write a quick story about {hero}." if hero else "Tell me a brief short story."
                turns.append((su, f"<|think|>\nPlan a brief, vivid short story.\n<|/think|>\n{body}"))
            u_back = rng.choice([
                "What was the first question I asked you in this chat?",
                "Do you remember what my very first question was?",
            ])
            th_back = f"Checking the start of our conversation: the user's first question was '{u_first}'."
            a_back = f"Your first question was: \"{u_first}\""
            turns.append((u_back, f"<|think|>\n{th_back}\n<|/think|>\n{a_back}"))
        _add(turns, "multiturn_recall")

    # 7. Pure fast-path greetings/acks (~250 short docs, zero <think>!)
    for _ in range(250):
        turns = [(rng.choice(greetings_u), rng.choice(greetings_a))]
        if rng.random() < 0.50:
            turns.append((rng.choice(acks_u), rng.choice(acks_a)))
        _add(turns, "fastpath_greet")

    rng.shuffle(docs)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with dst_path.open("w", encoding="utf-8") as f:
        for d in docs:
            f.write(d + "\n<|endoftext|>\n")
    idx_file = Path(str(dst_path) + ".idx.npy")
    if idx_file.exists():
        idx_file.unlink()
    c = Corpus(str(dst_path), raw_utf8=True)
    assert len(c) == len(docs) + 1, (len(c), len(docs))
    return len(docs), stats


def _sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _estimate_tok_per_text(path, tok, max_sample=400):
    """Estimate mean tokens per document (capped at 4096 like mix17) using `tok`."""
    c = Corpus(str(path), raw_utf8=True)
    n = len(c) - 1 if (len(c) > 1 and not c[len(c) - 1].strip()) else len(c)
    step = max(1, n // max_sample)
    idxs = list(range(0, n, step))[:max_sample]
    tot_capped = tot_full = 0
    for i in idxs:
        t = len(tok.enc(c[i]))
        tot_full += t
        tot_capped += min(4096, t)
    k = max(1, len(idxs))
    mean_cap = round(tot_capped / k, 1)
    mean_full = round(tot_full / k, 1)
    tokens_m = round((mean_full * n) / 1e6, 2)
    return n, mean_cap, mean_full, tokens_m


def recalc_manifest_tokens(manifest_path, tok_path):
    """Recompute exact Unigram `tok_per_text`, `tok_per_text_full`, `tokens_M` for every part in `manifest_path`."""
    tok = Vocab.load_file(tok_path)
    mp = Path(manifest_path)
    spec = json.loads(mp.read_text(encoding="utf-8"))
    spec["tokenizer_unigram"] = str(tok_path)
    spec.pop("tokenizer_words", None)
    base = mp.parent
    for p in spec["parts"]:
        fp = (base / p["file"]).resolve()
        n, m_cap, m_full, tm = _estimate_tok_per_text(fp, tok, max_sample=300)
        p["end"] = n
        p["tok_per_text"] = max(16.0, m_cap)
        p["tok_per_text_full"] = max(16.0, m_full)
        p["tokens_M"] = tm
    tot_s = round(sum(float(p["share"]) for p in spec["parts"]), 4)
    assert abs(tot_s - 100.0) < 1e-3, f"share sum = {tot_s}"
    spec["total_share"] = 100.0
    mp.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    print(f"[mix18] recalc_tokens updated {mp} ({len(spec['parts'])} parts, total_share={tot_s})", flush=True)


def build_all():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    m17_tr = json.loads(MIX17_TRAIN.read_text(encoding="utf-8"))
    m17_an = json.loads(MIX17_ANNEAL.read_text(encoding="utf-8"))

    # Collect all unique files referenced by mix17-train + mix17b-anneal
    all_files = {}
    for spec in (m17_tr, m17_an):
        for p in spec["parts"]:
            fname = Path(p["file"]).name
            all_files[fname] = (MIX17_TRAIN.parent / p["file"]).resolve()

    cleaned_meta = {}  # fname -> (n_docs, sha256)

    for fname, src in sorted(all_files.items()):
        if fname in DROP_FILES:
            print(f"  [drop]  {fname}", flush=True)
            continue
        dst = OUT_DIR / fname
        if fname in CLEAN_CHAT_FILES or fname in CLEAN_THINK_FILES:
            is_th = fname in CLEAN_THINK_FILES
            n_kept, st = clean_chat_file(src, dst, strip_trivial_thinks=is_th)
            cleaned_meta[fname] = (n_kept, _sha256(dst))
            print(
                f"  [clean] {fname:30s}: {st['in']:6d} -> {n_kept:6d} "
                f"(ref={st['drop_refusal']} pers={st['drop_persona']} trim_th={st['trimmed_trivial_think']})",
                flush=True,
            )
        else:
            # Hardlink unchanged .txt and .txt.idx.npy (0 extra disk space!)
            if dst.exists():
                dst.unlink()
            os.link(src, dst)
            src_idx = Path(str(src) + ".idx.npy")
            dst_idx = Path(str(dst) + ".idx.npy")
            if src_idx.exists():
                if dst_idx.exists():
                    dst_idx.unlink()
                os.link(src_idx, dst_idx)

    # Generate assistant_cot_chat-train.txt
    asst_path = OUT_DIR / "assistant_cot_chat-train.txt"
    n_asst, ast_st = generate_assistant_cot_chat(asst_path)
    asst_sha = _sha256(asst_path)
    print(f"  [new]   assistant_cot_chat-train.txt: {n_asst:,} docs | breakdown={dict(ast_st)}", flush=True)

    # Grab cleaned chat_think_natural part template from mix17b-anneal
    chat_think_tpl = next(dict(p) for p in m17_an["parts"] if Path(p["file"]).name == "chat_think_natural-train.txt")

    # Share overrides for mix18-train (delta sum == 0.0 -> total_share == 100.0):
    # Dropped: soda (-1.5), personachat (-0.8) = -2.3
    # Trimmed non-think chat: wildchat -0.8, ultrachat -0.6, arena -0.4, smolchat -0.3, smoltalk2_chat -0.3, alpaca -0.2, openhermes -0.3 = -2.9
    # Total freed = +5.2 -> smoltalk2_think +1.5 (4.0), r1_distill_cot +1.1 (3.3), eli5 +0.5 (2.0), norobots +0.3 (1.3), assistant_cot_chat +1.0, chat_think_natural +0.8
    tr_shares = {
        "wildchat-train.txt": 2.2,
        "ultrachat-train.txt": 1.6,
        "arena_pref-train.txt": 1.4,
        "smolchat-train.txt": 1.2,
        "smoltalk2_chat-train.txt": 1.2,
        "alpaca_cleaned-train.txt": 0.8,
        "openhermes-train.txt": 1.3,
        "smoltalk2_think-train.txt": 4.0,
        "r1_distill_cot-train.txt": 3.3,
        "eli5-train.txt": 2.0,
        "norobots-train.txt": 1.3,
    }

    # Share overrides for mix18-anneal (delta sum == 0.0 -> total_share == 100.0):
    # Dropped: soda (-1.0), personachat (-0.6) = -1.6
    # Trimmed non-think chat: wildchat -0.8, ultrachat -0.5, arena -0.4, smolchat -0.2, smoltalk2_chat -0.3, alpaca -0.2, openhermes -0.3 = -2.7
    # Total freed = +4.3 -> smoltalk2_think +1.3 (4.3), r1_distill_cot +1.0 (3.5), eli5 +0.5 (2.0), norobots +0.3 (1.3), assistant_cot_chat +1.0, chat_think_natural +0.2 (1.2)
    an_shares = {
        "wildchat-train.txt": 2.2,
        "ultrachat-train.txt": 1.5,
        "arena_pref-train.txt": 1.4,
        "smolchat-train.txt": 1.0,
        "smoltalk2_chat-train.txt": 1.2,
        "alpaca_cleaned-train.txt": 0.6,
        "openhermes-train.txt": 1.2,
        "smoltalk2_think-train.txt": 4.3,
        "r1_distill_cot-train.txt": 3.5,
        "eli5-train.txt": 2.0,
        "norobots-train.txt": 1.3,
        "chat_think_natural-train.txt": 1.2,
    }

    def _build_manifest(base_spec, share_map, fmt_desc, add_chat_think=False):
        parts = []
        for p in base_spec["parts"]:
            fname = Path(p["file"]).name
            if fname in DROP_FILES:
                continue
            np = dict(p)
            np["file"] = f"../mix18/train/{fname}"
            if fname in share_map:
                np["share"] = share_map[fname]
            if fname in cleaned_meta:
                np["end"], np["sha256"] = cleaned_meta[fname]
            parts.append(np)
        if add_chat_think:
            ct = dict(chat_think_tpl)
            ct["file"] = "../mix18/train/chat_think_natural-train.txt"
            ct["share"] = 0.8
            ct["end"], ct["sha256"] = cleaned_meta["chat_think_natural-train.txt"]
            parts.append(ct)
        parts.append({
            "name": "Assistant conversational CoT (identity, abstention, math, spatial, stories, recall)",
            "file": "../mix18/train/assistant_cot_chat-train.txt",
            "start": 0,
            "end": n_asst,
            "how": "qa",
            "share": 1.0,
            "tok_per_text": 240.0,
            "tok_per_text_full": 240.0,
            "ans_tok_per_text": 150.0,
            "tokens_M": round(n_asst * 240.0 / 1e6, 2),
            "sha256": asst_sha,
            "filtered_bench": 0,
            "filtered_held": 0,
            "source": "slm-assistant-cot-chat-v2-dedup",
            "chat": True,
            "think_tok_med": 34,
        })
        tot = round(sum(float(x["share"]) for x in parts), 4)
        assert abs(tot - 100.0) < 1e-3, f"manifest total_share={tot} != 100.0"
        return {
            "format": fmt_desc,
            "raw_utf8": True,
            "total_share": 100.0,
            "parts": parts,
        }

    m18_tr = _build_manifest(
        m17_tr,
        tr_shares,
        "mix18 Stage-1/2a raw-UTF-8 corpus (D306): PersonaChat/SODA dropped, chat refusals/personas filtered, trivial-greeting <think> trimmed, elevated conversational CoT + assistant_cot_chat",
        add_chat_think=True,
    )
    m18_an = _build_manifest(
        m17_an,
        an_shares,
        "mix18 Stage-2c raw-UTF-8 anneal corpus (D306): cleaned chat + elevated conversational/reasoning <think> CoT + audited E289b STaR winners",
        add_chat_think=False,
    )
    OUT_TRAIN_JSON.write_text(json.dumps(m18_tr, indent=2) + "\n", encoding="utf-8")
    OUT_ANNEAL_JSON.write_text(json.dumps(m18_an, indent=2) + "\n", encoding="utf-8")
    print(
        f"[mix18] DONE in {time.time() - t0:.1f}s: "
        f"{OUT_TRAIN_JSON} ({len(m18_tr['parts'])} parts) & {OUT_ANNEAL_JSON} ({len(m18_an['parts'])} parts)",
        flush=True,
    )


def rebuild_assistant_and_shares():
    """Fast rebuild of `assistant_cot_chat-train.txt` + rebalanced shares in existing mix18 JSONs (no re-cleaning!)."""
    t0 = time.time()
    asst_path = OUT_DIR / "assistant_cot_chat-train.txt"
    n_asst, ast_st = generate_assistant_cot_chat(asst_path)
    asst_sha = _sha256(asst_path)
    print(f"  [rebuild] assistant_cot_chat-train.txt: {n_asst:,} docs | breakdown={dict(ast_st)}", flush=True)

    tr_updates = {
        "smoltalk2_think-train.txt": 4.0,
        "r1_distill_cot-train.txt": 3.3,
        "eli5-train.txt": 2.0,
        "norobots-train.txt": 1.3,
        "assistant_cot_chat-train.txt": 1.0,
    }
    an_updates = {
        "smoltalk2_think-train.txt": 4.3,
        "r1_distill_cot-train.txt": 3.5,
        "eli5-train.txt": 2.0,
        "norobots-train.txt": 1.3,
        "assistant_cot_chat-train.txt": 1.0,
    }
    for mp, upd in ((OUT_TRAIN_JSON, tr_updates), (OUT_ANNEAL_JSON, an_updates)):
        spec = json.loads(mp.read_text(encoding="utf-8"))
        for p in spec["parts"]:
            fn = Path(p["file"]).name
            if fn in upd:
                p["share"] = upd[fn]
            if fn == "assistant_cot_chat-train.txt":
                p["end"] = n_asst
                p["sha256"] = asst_sha
                p["source"] = "slm-assistant-cot-chat-v2-dedup"
        tot = round(sum(float(x["share"]) for x in spec["parts"]), 4)
        assert abs(tot - 100.0) < 1e-3, f"{mp} total_share={tot} != 100.0"
        spec["total_share"] = 100.0
        mp.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
        print(f"  [updated] {mp} (total_share={tot})", flush=True)
    print(f"[mix18] rebuild_assistant_and_shares DONE in {time.time() - t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild-assistant", action="store_true", help="rebuild assistant_cot_chat & rebalance mix18 shares")
    ap.add_argument("--recalc-tok", default="", help="recompute exact Unigram tok_per_text in mix18 JSONs using this vocab")
    args = ap.parse_args()
    if args.rebuild_assistant:
        rebuild_assistant_and_shares()
    if args.recalc_tok:
        recalc_manifest_tokens(OUT_TRAIN_JSON, args.recalc_tok)
        recalc_manifest_tokens(OUT_ANNEAL_JSON, args.recalc_tok)
    if not args.rebuild_assistant and not args.recalc_tok:
        build_all()


if __name__ == "__main__":
    main()
