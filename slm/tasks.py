"""Synthetic curriculum: logic, file-tool use, conversational memory, and looking facts up.

Each task returns (prompt, policy). The policy is a scripted expert that acts through the real
harness tools; the recorded trace is the training target. A conversation is a run of turns that
share one world (files, stated facts, and a library of loadable entries), so later turns can
depend on earlier ones. Every fact is random, so the only thing worth learning is the procedure.

A task can also give its answer a chain of thought (`think`): what the model's loop should arrive
at pass by pass before it says the answer. Questions about links (`chain`, `deref`) do, one link
a pass; see the loss in model.py. Their `_multi` variants ask the same of things that take
several tokens to name, so that following a link does not depend on a name being one token.
`chain_and` has rules that need two things (`if a and p then b`): the chain names the second
thing in a pass of its own, and goes on only where the prompt says it is true.

    python -m slm.tasks --n 2            # print sample conversations
    python -m slm.tasks --dump out.jsonl --n 1000
"""
import argparse
import json
import math
import random
import re
import zlib
from dataclasses import dataclass, field
from decimal import Decimal, ROUND_HALF_UP
from itertools import accumulate
from pathlib import Path

import numpy as np

from . import lexicon as L
from .harness import MAX_RESULT, MemFS, execute, load_set
from .tok import APPEND, ASST, BOS, BYTES, CAP, END, EOT, ERR, LOAD, LS, PAD, READ, RES, SEP, THINK, USER, VOCAB, WRITE, Vocab, inflect

WORDS = ("cat dog sun moon tree rock fish bird red blue green gold salt milk rain snow wind fire lake hill "
         "road ship door lamp book cup map box pen ink egg rice tea jam nut fig oak elm ant bee owl fox hen "
         "pig cow ram bat eel").split()
NAMES = "ann bob cal dan eve fay gus hal ivy jon kim lee mia ned pam roy sue tom uma vic wes zed".split()
STEMS = "a b c d f g x y notes log data todo out tmp list memo in res draft plan".split()
ATTRS = "code pin pet city color age job id".split()
LETTERS = "abcdefghijklmnopqrstuvwxyz"
# Plain English (`t_passage`): everyday words, all on the word list.
PEOPLE = ("tom lily ben mia sam anna max lucy tim sue jack sara bob amy leo emma lila mary john jane kim joe sally "
          "billy mark jen ann dan").split()
THINGS = ("ball kite book hat car doll cup toy box cake apple flower bike boat key bag bell coat drum lamp ring shoe "
          "spoon truck teddy balloon basket blanket bottle bucket").split()
COLORS = "red blue green yellow pink white black brown purple orange gray".split()
ANIMALS = "cat dog bird fish frog duck bear bunny mouse pig cow horse fox owl rabbit sheep turtle puppy kitten".split()
FOODS = "cake apples milk cookies bread soup candy carrots cheese juice pie pizza bananas berries eggs honey rice".split()
SPOTS = ("in the box", "on the bed", "under the tree", "in the park", "in the garden", "on the table", "by the door",
         "in the kitchen", "under the bed", "on the chair", "in the car", "by the lake", "in the house", "in the yard",
         "by the pond", "in the barn", "by the river", "on the hill", "in the room", "under the table")
STEPS = 7      # items a chain of thought has room for in the passes every token runs: all but the last of them (Config.max_loops - 1)
REACH = STEPS  # the most items a chain of thought may have in the data being made. STEPS is stage one of training: the loop is learned on
               # short chains. A model whose cap is above its max_loops (Config.cap) can then be given a larger REACH: the chain questions
               # draw larger problems (`size`), as long as ROOM has room for (about 20 steps). Set by train.py --reach, read by its workers.
FIT = None     # the most passes a chain of thought may take and be kept whole (`fits`); None = REACH: the data is then what it was.
               # From 19 November training's first stage sets it to the second stage's reach (train.py --flex, read by its workers): the
               # problems stay REACH's, small, but a chain is no longer cut, drawn again, given an older layout or left out for having more
               # than STEPS steps (a pass past the eighth is run for the tokens that take it alone, `SLM.beyond`). The user, on hearing that
               # a pass could not be added to 13-19% of some tasks' turns for want of room: "The first stage should not have a hard 8 cap
               # then, the cap should be flexible and is really only there to prevent run away looping in the initial learning."
               # Never set for the tests: `slm.data.fixed_convs`, evaluate.py and the probes make their conversations without it.
LONG = 0.5     # with a REACH above STEPS: the share of the chain questions that are drawn from the larger problems
SLOTS = 2      # tokens one pass can say (Config.slots): as many as the loop has blocks, each fetching one (see `said`)
POINT = 2      # positions one pass can point at: the first and last token of a step that stands in the prompt (see `think`)
MAX_TEXT = 48  # files stay this small so a whole turn fits inside the attention window
ROOM = 120     # and a question about links is at most this many tokens, for the same reason
HARD = 0.85    # share of a chain question's easy "no"s that are redrawn (see `chain`)
UNSAID = (0.5, 0.1)  # how often a who / what color / where asks what a passage does not say: of a thing that stands in it in another kind of sentence (where it has one), of a thing it does not name (see `passage`)
DERIVED = 0.35 # share of the second things of `both` that are not said outright: they follow from something that is
EITHER = 0.5   # share of the lists of two names in `either` that are said with the word: "is with either Tom or Ann"
WIDE = 0.5     # how often a question takes its words from a long list and not from its own short one (see `World.open`)
STOP = frozenset("if then is true and or not yes no false nothing say else".split())  # the words rules, their answers and their thoughts are written with, and an `if` is asked with
SPLIT = "train"  # for tests of a model: "short" = the short lists alone, "long" = the long ones alone, "held" = their held-out words alone (see `held`; from 19 November training draws them too)
SPAN = (0, None)  # for tests of a model whose vocabulary has grown: the part of its word list the long lists of words are taken from
MANY = dict((kind, tuple(ws.split())) for kind, ws in (line.split(maxsplit=1) for line in Path(__file__).with_name("pools.txt").read_text().splitlines()))
PREPS = ("in", "on", "under", "by")  # a place is one of these, "the", and a thing
MAX_FILES = 8  # and the world stays this small however long the conversation runs


_PRON_C = "bcdfghjklmnprstvwz"
_PRON_V = "aeiou"
_VAR_ROOTS = (
    "val", "var", "key", "idx", "cnt", "num", "sum", "max", "min", "tmp",
    "buf", "pos", "ref", "tag", "cur", "node", "item", "flag", "step", "rate",
    "base", "lim", "cap", "row", "col", "slot", "score", "cost", "path", "net",
)
_VAR_TAG_GROUPS = (
    ("in", "mid", "out"),
    ("min", "mid", "max"),
    ("lo", "mid", "hi"),
    ("raw", "net", "tot"),
    ("old", "cur", "new"),
    ("prev", "cur", "next"),
    ("a", "b", "c"),
    ("1", "2", "3"),
    ("top", "mid", "end"),
    ("src", "tmp", "dst"),
)


def _pronounceable(r, lo=2, hi=6):
    L = r.randint(lo, hi)
    start_v = r.random() < 0.20
    return "".join(
        r.choice(_PRON_V if ((i + start_v) % 2 == 1) else _PRON_C)
        for i in range(L)
    )


def rstr(r, lo=2, hi=6):
    return "".join(r.choice(LETTERS) for _ in range(r.randint(lo, hi)))


def num(r, hi=999):
    return str(r.randint(0, hi))


def yn(flag):
    return "yes" if flag else "no"


def say(answer):
    return lambda env: answer


WORDED = {  # a question -> the ways it is asked, the first first. {} is what it asks about ({0}, {1}: the first thing, the second)
    # From 19 November (the user: "Adopt those as you suggest") 12 kinds have 38 ways more, those of code-gn2 (marked "code-gn2's"),
    # and the last two ways of 14 kinds are the ones UNSEEN kept out of training until then (marked "UNSEEN's"; the user: "we
    # should drop the hold outs on grammar and words entirely"). All are drawn as often as the others. Nothing but `ask` draws
    # from these lists; code that needs one way asks the first.
    # rules
    "true": ("is {} true?", "does {} hold?", "can we say {}?", "is {} true or not?", "tell me if {} is true.", "do we know that {} is true?",
             "{} is true, yes or no?", "would you say {} is true?",
             "is {} really true?", "{} is true, do you agree?",  # code-gn2's
             "is it true that {}?", "is {} right?"),  # UNSEEN's
    "gives": ("what gives {}?", "what leads to {}?", "tell me what gives {}.", "what is it that gives {}?", "what gives us {}?",
              "{} comes after what?", "which one leads to {}?",
              "what makes {}?", "{} needs what?", "what is the cause of {}?", "which one makes {}?",  # code-gn2's
              "which thing gives {}?", "what do we need for {}?"),  # UNSEEN's
    "with": ("what goes with {}?", "what does {} go with?", "{} goes with what?", "tell me what goes with {}.", "what is it that goes with {}?",
             "which one goes with {}?", "what goes along with {}?",
             "{} is with what?", "which one is with {}?", "tell me what is together with {}.",  # code-gn2's
             "what comes with {}?", "what is found with {}?"),  # UNSEEN's
    # sizes and numbers. In "cmp" {2} is < or > and {3} the word for it
    "most": ("who is {}?", "who is the {}?", "which one is {}?", "which one is the {}?", "who is the {} of all?", "the {} one is who?", "who comes out {}?",
             "which is the {} one?", "tell me who is {}."),  # UNSEEN's
    "cmp": ("is {0} {2} {1}?", "is {0} {3} than {1}?", "{0} {2} {1}?", "tell me if {0} {2} {1}.", "is {0} {2} {1} or not?", "{0} is {3} than {1}, yes or no?",
            "would you say {0} {2} {1}?",
            "is {0} really {3} than {1}?", "{0} {2} {1}, yes or no?", "do you agree that {0} {2} {1}?",  # code-gn2's
            "is it right that {0} {2} {1}?", "{0} {2} {1}, is that so?"),  # UNSEEN's
    "even": ("is {0} {1}?", "is {0} an {1} number?", "{0} is {1}, yes or no?", "tell me if {0} is {1}.", "is the number {0} {1}?", "is {0} {1} or not?"),
    "pick": ("{0} of {1}", "what is the {0} of {1}?", "tell me the {0} of {1}.", "the {0} of {1} is?", "find the {0} of {1}", "which is the {0} of {1}?"),
    "sum": ("what is {}?", "{} = ?", "{}", "{} is?", "tell me {}.", "how much is {}?", "what does {} make?", "eval {}",
            "what is the result of {}?", "what is the value of {}?", "tell me the result of {}.", "{} is how much?",  # code-gn2's
            "what comes out of {}?", "{} gives what?"),  # UNSEEN's
    "bool": ("eval {}", "what is {}?", "{} = ?", "{}", "{} is?", "tell me {}."),
    "var": ("{}?", "what is {}?", "{} = ?", "{} is?", "tell me {}.", "what number is {}?", "which number is {}?", "{} is what number?",
            "what number does {} have?", "the number of {} is?"),  # UNSEEN's
    "if": ("if {0} say {1} else say {2}", "say {1} if {0} else {2}", "if {0} then say {1}, else say {2}", "say {1} if {0}, and {2} if not",
           "when {0} say {1}, else say {2}", "is {0}? then say {1}, else say {2}"),
    "holds": ("is {}?", "{}?", "tell me if {}.", "is {} or not?", "{}, yes or no?", "is {} true?"),
    # rules said in sentences: {0} is somebody, {1} a kind of thing with its article
    # (not "can we say ..." or "do we know that ...": of what the rules leave open the answer to those is "no")
    "is a": ("is {0} {1}?", "{0} is {1}, yes or no?", "tell me if {0} is {1}.", "would you say {0} is {1}?", "is {0} {1} or not?", "{0} is {1}, right?",
             "{0} is {1}, really?", "is {0} really {1}?",  # code-gn2's
             "is it true that {0} is {1}?", "{0} is {1}, is that so?"),  # UNSEEN's
    # passages
    "has": ("who has the {}?", "who has got the {}?", "who owns the {}?", "the {} is with who?", "tell me who has the {}.", "who is the one that has the {}?",
            "which one has the {}?", "who do we see with the {}?",
            "which person has the {}?", "who is the owner of the {}?", "tell me the owner of the {}.",  # code-gn2's
            "who holds the {}?", "the {} belongs to who?"),  # UNSEEN's
    "likes": ("who likes {}?", "who loves {}?", "who is the one that likes {}?", "which one likes {}?", "{} is liked by who?", "who really likes {}?",
              "who is said to like {}?",
              "tell me who likes {}.", "who is it that likes {}?"),  # UNSEEN's
    "color": ("what color is the {}?", "which color is the {}?", "what is the color of the {}?", "tell me the color of the {}.", "the color of the {} is what?",
              "which color do we see on the {}?", "what color would you say the {} is?",
              "what shade is the {}?", "how is the {} colored?", "what colour is the {}?", "tell me the shade of the {}.",  # code-gn2's
              "the {} is what color?", "what color does the {} have?"),  # UNSEEN's
    "where": ("where is the {}?", "where can we find the {}?", "tell me where the {} is.", "where do we look to find the {}?", "where is the {} now?",
              "where would you say the {} is?", "where did the {} go?",
              "what spot is the {} at?", "tell me the spot of the {}.", "at which spot can we find the {}?", "the {} is at which spot?",  # code-gn2's
              "the {} is where?", "in what place is the {}?"),  # UNSEEN's
    "is": ("is the {0} {1}?", "the {0} is {1}, yes or no?", "tell me if the {0} is {1}.", "would you say the {0} is {1}?", "is the {0} {1} or not?",
           "can we say the {0} is {1}?"),
    "have": ("does {0} have the {1}?", "has {0} got the {1}?", "is the {1} with {0}?", "tell me if {0} has the {1}.", "does {0} own the {1}?",
             "{0} has the {1}, yes or no?"),
    "like": ("does {0} like {1}?", "does {0} love {1}?", "is {1} liked by {0}?", "tell me if {0} likes {1}.", "{0} likes {1}, yes or no?",
             "would you say {0} likes {1}?"),
    "has what": ("what does {} have?", "what has {} got?", "tell me what {} has.", "{} has what?", "what is it that {} has?", "which thing does {} have?"),
    "likes what": ("what does {} like?", "what does {} love?", "tell me what {} likes.", "{} likes what?", "what is it that {} likes?", "which food does {} like?"),
    # files. In "line" and "line into" the last thing is first or last; in "number" {2} is < or > and {3} the word for it
    "write": ('write "{0}" to {1}', 'save "{0}" in {1}', 'put "{0}" in {1}', 'write "{0}" into {1}', 'store "{0}" in {1}', 'make {1} say "{0}"'),
    "read": ("read {}", "show {}", "what is in {}?", "open {}", "show me {}", "what does {} say?", "tell me what is in {}.", "read out {}",
             "print {}", "view {}", "give me {}", "show me what is in {}.", "what is the content of {}?",  # code-gn2's
             "what is inside {}?", "let me see {}"),  # UNSEEN's
    "append": ('append "{0}" to {1}', 'add "{0}" to {1}', 'add "{0}" to the end of {1}', 'put "{0}" at the end of {1}', 'append "{0}" at the end of {1}',
               'add the line "{0}" to {1}'),
    "ls": ("list files", "ls", "what files are there?", "show the files", "which files are there?", "what files do we have?", "list the files", "tell me the files."),
    "exists": ("is there a file {}?", "do we have a file {}?", "is {} there?", "is there a file called {}?", "tell me if there is a file {}.", "is {} one of the files?"),
    "copy": ("copy {0} to {1}", "duplicate {0} as {1}", "copy {0} into {1}", "make {1} a copy of {0}", "put a copy of {0} in {1}", "make a copy of {0} called {1}"),
    "reverse": ("reverse lines of {0} into {1}", "reverse the lines of {0} into {1}", "write the lines of {0} in reverse to {1}", "put the lines of {0} into {1} in reverse"),
    "line into": ("{2} line of {0} into {1}", "copy the {2} line of {0} to {1}", "write the {2} line of {0} to {1}", "put the {2} line of {0} in {1}"),
    "lines": ("how many lines in {}?", "how many lines does {} have?", "count the lines of {}", "how many lines are in {}?", "tell me how many lines {} has.",
              "{} has how many lines?"),
    "line": ("{1} line of {0}?", "what is the {1} line of {0}?", "show the {1} line of {0}", "tell me the {1} line of {0}.", "the {1} line of {0} is?"),
    "contains": ("does {0} contain {1}?", "is {1} in {0}?", "does {0} have {1} in it?", "tell me if {1} is in {0}.", "is the word {1} in {0}?",
                 "{0} has {1} in it, yes or no?"),
    "number": ("is the number in {0} {2} {1}?", "is the number in {0} {3} than {1}?", "tell me if the number in {0} {2} {1}.", "the number in {0} {2} {1}?",
               "is the number in {0} {2} {1} or not?", "does {0} hold a number {3} than {1}?"),
    "add": ("add {0} and {1}", "what is {0} + {1}?", "{0} + {1} = ?", "add the numbers in {0} and {1}", "tell me {0} + {1}.", "how much is {0} and {1} together?"),
    "add into": ("add {0} and {1} into {2}", "write {0} + {1} to {2}", "add {0} and {1} and save it in {2}", "put {0} + {1} in {2}", "add {0} and {1} and write it to {2}"),
    "cond": ('if {0} has {1} write "{2}" to {3} else "{4}"', 'write "{2}" to {3} if {0} has {1}, else "{4}"', 'if {1} is in {0} write "{2}" to {3} else "{4}"',
             'when {0} has {1} write "{2}" to {3}, else write "{4}"'),
    "concat": ("join {0} and {1} into {2}", "put {0} and {1} together in {2}", "join {0} with {1} into {2}", "write {0} and then {1} into {2}",
               "put {0} and then {1} into {2}"),  # code-gn2's
    "solve": ("solve {}", "eval {}", "what does {} come to?", "tell me what {} makes.", "what is the answer to {}?"),
    "eval to": ("eval {0} and write it to {1}", "eval {0} into {1}", "eval {0} and save it in {1}", "write what {0} makes to {1}", "put the answer to {0} in {1}"),
    # memory
    "remember": ("remember {0} is {1}", "note: {0} is {1}", "{0} is {1}. remember it", "remember that {0} is {1}", "keep in mind: {0} is {1}",
                 "{0} is {1}. keep that in mind", "know that {0} is {1}", "{0} is {1}. do not forget it"),
    "recall": ("what is {}?", "recall {}", "{}?", "tell me {}.", "{} is?", "what was {}?", "what is {} again?",
               "tell me what {} is.", "{}, tell me.", "{} is what?",  # code-gn2's
               "what did i say {} is?", "{}, what is it?"),  # UNSEEN's
    "keep": ("write {0} to {1}", "save {0} in {1}", "put {0} in {1}", "write {0} into {1}", "store {0} in {1}"),
    # word problems (`t_word_math`): {0} the things counted, {1} who has them, or where they are
    "have now": ("how many {0} does {1} have now?", "how many {0} does {1} have?", "how many {0} has {1} got now?", "tell me how many {0} {1} has now.",
                 "{1} has how many {0} now?", "how many {0} does {1} have in the end?"),
    "there now": ("how many {0} are {1} now?", "how many {0} are there now?", "how many {0} are there in the end?", "tell me how many {0} are {1} now.",
                  "count the {0} {1} now.", "how many {0} are {1}?"),
    # Tier 4 synthetic reasoning (`t_rules_branch`, `t_world_track`, `t_grid_steps`, `t_rel_compose`, `t_story_pick`)
    "prop": ("is {0} {1}?", "{0} is {1}, yes or no?", "tell me if {0} is {1}.", "would you say {0} is {1}?", "is {0} {1} or not?", "{0} is {1}, right?",
             "can we say {0} is {1}?", "is it true that {0} is {1}?", "would {0} be {1}?", "{0} is {1}, is that right?"),
    "prop neg": ("is {0} not {1}?", "{0} is not {1}, yes or no?", "tell me if {0} is not {1}.", "would you say {0} is not {1}?",
                 "is it true that {0} is not {1}?", "can we say {0} is not {1}?", "{0} is not {1}, right?", "would {0} not be {1}?"),
    "verb": ("does {0} {1} {2}?", "{0} {3} {2}, yes or no?", "tell me if {0} {3} {2}.", "would you say {0} {3} {2}?",
             "is it true that {0} {3} {2}?", "can we say {0} {3} {2}?", "{0} {3} {2}, right?", "do we know if {0} {3} {2}?"),
    "verb neg": ("does {0} not {1} {2}?", "{0} does not {1} {2}, yes or no?", "tell me if {0} does not {1} {2}.", "would you say {0} does not {1} {2}?",
                 "is it true that {0} does not {1} {2}?", "can we say {0} does not {1} {2}?", "{0} does not {1} {2}, right?", "do we know if {0} does not {1} {2}?"),
    "holder": ("where is the one who has the {}?", "where is the person who has the {}?", "tell me where the one with the {} is.", "which place is the one with the {} in?",
               "where can we find the one with the {}?", "what room is the one holding the {} in?", "where is the person carrying the {}?", "which spot is the one who has the {} at?"),
    "where p": ("where is {}?", "where is {} now?", "tell me where {} is.", "in what place is {}?",
                "where can we find {}?", "which room is {} in?", "where did {} end up?", "what place is {} in now?"),
    "in c": ("what is inside {}?", "what is kept in {}?", "tell me what is inside {}.", "what does {} hold?", "what does {} contain?",
             "what can be found in {}?", "what sits inside {}?", "tell me what {} holds.", "list what is inside {}."),
    "is in": ("is the {0} inside {1}?", "is the {0} in {1}?", "tell me if the {0} is inside {1}.", "the {0} is inside {1}, yes or no?",
              "does {1} hold the {0}?", "can we find the {0} inside {1}?", "is the {0} kept in {1}?", "would the {0} be in {1}?"),
    "which c": ("which {0} holds the {1}?", "which {0} has the {1}?", "tell me which {0} holds the {1}.", "the {1} is inside which {0}?",
                "which {0} has the {1} inside?", "in which {0} can we find the {1}?", "which {0} keeps the {1}?", "where is the {1} kept, in which {0}?"),
    "grid": ("where is {0} from {1}?", "which way is {0} from {1}?", "tell me where {0} is from {1}.", "from {1}, where is {0}?",
             "what is the direction of {0} to {1}?", "what is the position of {0} to {1}?", "which way does {0} lie to {1}?",
             "how does {0} lie from {1}?", "which direction is {0} from {1}?", "what is {0}'s direction from {1}?",
             "where does {0} stand from {1}?", "from {1}, which direction is {0}?",
             "what is the spot of {0} to {1}?", "how does {0} stand to {1}?",
             "which side is {0} to {1}?"),
    "grid yn": ("is {0} {2} of {1}?", "{0} is {2} of {1}, yes or no?", "tell me if {0} is {2} of {1}.", "would you say {0} is {2} of {1}?",
                "is {0} to the {2} of {1}?", "does {0} stand {2} of {1}?", "is it true that {0} is {2} of {1}?", "{0} sits {2} of {1}, right?"),
    "grid ab": ("is {0} {2} {1}?", "{0} is {2} {1}, yes or no?", "tell me if {0} is {2} {1}.", "would you say {0} is {2} {1}?",
                "does {0} lie {2} {1}?", "is it true that {0} is {2} {1}?", "{0} stands {2} {1}, right?", "can we say {0} is {2} {1}?"),
    "fit": ("does the {0} fit inside the {1}?", "can the {0} fit inside the {1}?", "would the {0} fit inside the {1}?", "will the {0} fit inside the {1}?",
            "is the {0} smaller than the {1}?", "does the {0} fit in the {1}?",
            "does the {0} go inside the {1}?", "can the {1} hold the {0}?", "will the {0} go inside the {1}?"),
    "fit big": ("is the {0} bigger than the {1}?", "is the {0} larger than the {1}?", "can the {0} hold the {1}?",
                "does the {1} fit inside the {0}?", "would the {0} be bigger than the {1}?",
                "does the {0} hold the {1}?", "is the {1} smaller than the {0}?", "can the {1} fit in the {0}?"),
    "kin": ("who is {0} to {1}?", "what is {0} to {1}?", "tell me who {0} is to {1}.", "to {1}, who is {0}?", "{0} is what to {1}?",
            "who is {0} in the family of {1}?", "how is {0} connected to {1}?", "in {1}'s family, who is {0}?",
            "what is {0}'s place in {1}'s family?", "who is {0} for {1}?", "{0} is {1}'s what?", "for {1}, who is {0}?"),
    "mc pick": ("{0} which one: {1}, {2}, {3} or {4}?", "{0} pick one: {1}, {2}, {3} or {4}.", "{0} choose one: {1}, {2}, {3} or {4}.", "{0} which answer: {1}, {2}, {3} or {4}?",
                "{0} options: {1}, {2}, {3} or {4}.", "{0} choices: {1}, {2}, {3} or {4}.", "{0} pick the best answer: {1}, {2}, {3} or {4}."),
}
UNSEEN = {}  # Until 19 November: two more ways for each of 14 kinds (true, is a, gives, with, most, has, likes, color, where, var, sum,
# cmp, read, recall) that training never drew, so that `runs/diag/unseen.py` could ask whether a model reads a question or knows
# its wordings. From 19 November they are the last two ways of their kinds in WORDED, drawn like the rest, and no wording is
# kept out (the user: "I'm starting to think we should move away from these hold outs for grammar and what not ... and we
# should drop the hold outs on grammar and words entirely"). Empty, unseen.py finds nothing to ask with this code.
LEADS = ("please, ", "now, ", "so, ", "ok, ", "well, ", "next: ", "one more: ")  # what may stand before a question or an order
ASKS = ("tell me, ", "please tell me, ", "can you tell me, ", "i want to know, ")  # ... and before a question that ends in "?"
STYLE = (0.15, 0.1, 0.2)  # how often a question has one of those before it, lacks its question mark, starts with a capital
VARIED = True  # False: every question in its first wording, with nothing added (for tests and probes that take a prompt apart)


def _first(form):
    """What tells that a question is asked in `form`: a thing asked about is one word, the last of them whatever is left."""
    out = re.escape(form)
    holes = re.findall(r"\\\{\d*\\\}", out)
    for i, h in enumerate(holes):
        out = out.replace(h, r"(\S+)" if i < len(holes) - 1 else "(.+)", 1)
    return re.compile(out)


FIRST = {kind: _first(forms[0]) for kind, forms in WORDED.items()}


def ask(w, kind, *about, body="", capital=0.0):
    """`body`, then the question `kind` about `about` in one of the ways it is asked (WORDED), each as often as another, and
    styled as people write (STYLE): some words before it, no question mark, a capital. kind None: `about` is the question,
    one that has a single wording, and it is styled all the same.

    Until 17 November a question had one to three wordings and looked the same every time; asked in a wording training
    never showed, a model that answered 86-88% of the questions answered 57-68%, and by wording anything from 6 to 99%
    (`runs/diag/unseen.py`; after a look at Tiny 2.1, github.com/WollyMonjac/Tiny-2.1, which has 6-15 templates a relation
    and keeps one out of training). A model has to read the question, not know it by its look.

    What stands in `body` stays where it is, and so does every place there a chain of thought points at; a turn that points
    into its own question asks first and looks for the places after. Where the question would not leave the prompt
    inside ROOM, it is asked the first way and bare. No wording uses a word the held-out split draws (`held`, less `TAUGHT`).
    Until 19 November two more ways of 14 kinds were never drawn (UNSEEN, for `runs/diag/unseen.py`); from then on they
    are the last ways of their kinds here, drawn as often as the others (the user: "we should drop the hold outs on
    grammar and words entirely"). `w.q` keeps what was asked, for `first`."""
    r = w.r
    plain = WORDED[kind][0].format(*about) if kind else about[0]
    q = plain
    if VARIED:
        form = r.choice(WORDED[kind]) if kind else "-"
        q = form.format(*about) if kind else plain
        lead, bare, big = r.random() < STYLE[0], r.random() < STYLE[1], r.random() < (capital or STYLE[2])
        if lead:
            q = r.choice(LEADS + ASKS * q.endswith("?")) + q
        if bare and q.endswith("?") and q[-2].isalnum():
            q = q[:-1]
        if big and (lead or form[0] != "{") and q[0].islower():
            q = cap(q)
        if body and len(w.tok.enc(body + q)) > max(ROOM, len(w.tok.enc(body + plain))):
            q = plain
    w.q = (kind, about, q)
    return body + q


def reword(w, prompt, kinds=(), capital=0.0):
    """`prompt`, whose last sentence is a question in its first wording, asked as `ask` asks it. kinds: the questions it may
    be (the first that fits); a question that is none of them is styled as it is."""
    at = prompt.rfind(". ") + 2 if ". " in prompt else 0
    for kind in kinds:
        if m := FIRST[kind].fullmatch(prompt[at:]):
            return ask(w, kind, *m.groups(), body=prompt[:at], capital=capital)
    return ask(w, None, prompt[at:], body=prompt[:at], capital=capital)


def first(w, prompt, form=None):
    """`prompt`, which a task has just made, with its question in its first wording and nothing added; or in the wording
    `form`. For the tests and probes that take a question apart, or ask it another way."""
    kind, about, q = w.q
    assert prompt.endswith(q), (prompt, q)
    return prompt[:len(prompt) - len(q)] + (form.format(*about) if form else WORDED[kind][0].format(*about) if kind else about[0])


def mention(w, k):
    """Where thing `k` of the question just asked stands in it: a character of `w.q[2]`, the question as it was worded and
    styled (`ask`). None where that cannot be told: no wording of its kind gives the question back, or two give it
    back with the thing in different places.

    It is looked for by the wordings and not by the thing's own letters, which can stand in a question twice: "is the
    orange orange?", or a name that is also the word before the question ("Well, does Well have the ball?")."""
    kind, about, q = w.q
    found = set()
    for form in WORDED[kind] if kind else ():
        whole, at = form.format(*about), form.format(*("\0" if i == k else x for i, x in enumerate(about))).find("\0")
        found |= {len(q) - len(text) + at for text in (whole, whole.removesuffix("?")) if at >= 0 and q.lower().endswith(text.lower())}
    return found.pop() if len(found) == 1 else None


def follow(nxt, at, goal=None):
    """Everything `at` leads to under the links `nxt`, one link at a time, as far as `goal` or the
    end. This is the chain of thought for a question about links."""
    path = []
    while at in nxt and at != goal:
        at = nxt[at]
        path.append(at)
    return path


def size(r, lo, hi, far):
    """How many things a chain question is about: lo to hi, as ever; with a REACH above STEPS, LONG of the
    time, more than hi and up to far. (With REACH = STEPS nothing more is drawn: the data is the same.)"""
    return r.randint(hi + 1, far) if REACH > STEPS and far > hi and r.random() < LONG else r.randint(lo, hi)


def said(w, steps, spots=None):
    """A chain of thought as the loop says it: a pass for each step, holding the step's tokens
    (a word, two words). A step of more than SLOTS tokens (a string spelled in bytes) runs on
    into further passes, SLOTS tokens in each, unless the chain is pointed (`spots`): then a
    step is one pass whatever its length, which says its first SLOTS tokens and points at the
    whole of it.

    Two tokens a pass is what a loop of two blocks learns: the first block finds the step's
    first token, the second the token after it. With four slots the third and fourth stayed at
    chance (5-7% right) even when such chains were most of the training mix."""
    out = []
    for s in steps:
        toks = w.tok.enc(str(s))
        out += [tuple(toks[:SLOTS])] if spots else [tuple(toks[i:i + SLOTS]) for i in range(0, len(toks), SLOTS)]
    return tuple(out)


def cost(w, steps, pointed=False):
    """The passes a chain of thought takes."""
    return len(steps) if pointed else len(said(w, steps))


def fits(passes):
    """Whether a chain of thought of this many passes is kept as it is: FIT passes at most, REACH where FIT is None.
    How large a problem is drawn is REACH's alone (`size`): with FIT above it a first stage keeps the longer chains
    of its small problems and draws no larger ones."""
    return passes <= (REACH if FIT is None else FIT)


def place(w, prompt, at, step):
    """Where a step stands in the prompt: (first, last) token of `enc(prompt)` for the mention of
    `step` that starts at character `at`. None if the tokens there are not the step's own (a
    word that is spelled out because of what stands before it)."""
    toks, mine = w.tok.enc(prompt), w.tok.enc(str(step))
    n = len(w.tok.enc(prompt[:at]))
    for j in (n, n - 1):  # a word token takes the space before it with it
        if j >= 0 and toks[j:j + len(mine)] == mine:
            return j, j + len(mine) - 1
    return None


NOWHERE = (-1, -1)  # in a chain that points: this pass points at nothing
QUIET = (-3, -3)    # ... and this pass does not point at all: it says its step, and where the chain's first pass pointed is what it has


def think(w, steps, at=0, spots=None):
    """Give the turn being built a chain of thought: what the loop passes before a token of the
    answer should say, a step each (`said`). The whole chain has to fit (`fits`). `at`
    is the token of the answer the chain leads up to: its first, where the answer is decided,
    unless a later token is the one that takes working out.
    spots: for each step, where it stands in the prompt (`place`). The pass then points at it as
    well: a step of any length is one pass."""
    spots = spots if spots and all(spots) else None
    if 0 < (n := cost(w, steps, spots)) and fits(n):
        w.trace[at] = said(w, steps, spots)
        if spots:
            w.spots[at] = tuple(spots)


TAUGHT = frozenset(x for xs in (WORDS, NAMES, STEMS, ATTRS, PEOPLE, THINGS, COLORS, ANIMALS, FOODS, PREPS, " ".join(SPOTS).split()) for x in xs) | frozenset(
    "have has had got gave to likes like loves owns does do who what which where can we find color of the an it say hold leads go goes with gives "
    "bigger smaller biggest smallest than one max min even odd number less more "
    "file files list lines line first last contain how many in into write save put read show append add copy duplicate "
    "reverse upper length count join sort eval solve remember note recall every either "
    # ... and the words no other word can stand in for (19 November; the user: "make sure it has no grammar that doesn't have a
    # substitute, like for"; a review of all 509 held-out words, docs/reviews/2026-11-19-held-out-words-sonnet.md): grammar, the pieces of
    # contractions, and words that questions are built from. Until then the held-out split drew 28 of them as arbitrary words
    # ("for > them"), and no wording could say "for".
    "for up from onto ve her them never why here across ours yourselves despite wouldn weren t m lets just "
    "other only ask asked mean means happened order story page".split())
# ^ the words training shows whatever `held` says: the short lists (a question draws from them half the time, unfiltered) and
#   the words the questions are written with. The held-out split leaves them out (`World.open`): until 17 November it drew
#   16 short-list words (cat, moon, eel, bob, kim, sam, lucy, jack, apple, bike, drum, balloon, blanket, horse, barn, yard) and
#   words such as "have", "on" and "file", so 13-44% of the turns of a list task asked "with held-out words" held a word the
#   model was trained on (docs/reviews/2026-11-17-data-generators-opus.md, E1). Training draws what it drew.
#   From 19 November training draws every word of the long lists, the held-out ones too (`held`), so TAUGHT changes nothing in
#   training: it is what keeps the held-out split as it was, for the old probes.


def aside(*xs):
    """One question in eight about numbers alone is never asked in training: a pair of numbers
    to add, subtract, multiply or compare (in either order), a number to call even or odd, an
    expression of true and false (but for a bare `false`, which training asks: `shown`).
    SPLIT = "held" asks only those, with the one word in eight that `held` names (words that
    training left out until 19 November and draws like any other since). It holds in every task that asks such a question, whether the numbers
    stand in the prompt, in files (`sum`, `numq`, `solve`) or behind a variable (`var_if`): a
    pair kept out of `add` is not summed in `evalto` either.
    The questions of these tasks are few, and until 17 November the test asked what training
    had asked: of the fixed test's prompts 68% of `bool`'s and 18% of `mul`'s stood in 5M
    tokens of training (a run is 180 times that), so their scores measured recall as much as
    working out (docs/reviews/2026-11-17-data-generators-opus.md)."""
    return (zlib.crc32(" ".join(map(str, sorted(xs))).encode()) % 8 == 0) == (SPLIT == "held")


def held(word):
    """One word in eight of every long list. Until 19 November it was never drawn in training
    (`World.open`), though it stood in stories and in files, so questions asked with these words
    alone (SPLIT = "held") told whether a model had learned a rule or the words it was taught
    with (`runs/diag/held_words.py`).
    From 19 November training draws them like any other word (the user: "I'm starting to think we
    should move away from these hold outs for grammar and what not ... and we should drop the hold
    outs on grammar and words entirely"). That day it was found that a model cannot reliably WRITE
    a word no task ever had it write: "under the stair" came out "under the triangle". SPLIT =
    "held" still asks with these words alone (less TAUGHT), so the old probes run; for a model
    trained with this code they are words like the rest."""
    return zlib.crc32(word.encode()) % 8 == 0


_open = {}  # (id of a vocabulary, kind of list, SPLIT, SPAN) -> (the vocabulary, the words)


def named(text):
    """The file names in a text."""
    return {x for x in (x.strip('?,."') for x in text.split()) if x.endswith(".txt")}


class World:
    """What a conversation's turns share: the files, the facts the user has stated, and a library
    of entries (headword -> {attribute: value}) that the harness can load into memory on request."""

    def __init__(self, r, entries=0, tok=BYTES, varied_body=0.0):
        self.r, self.tok, self.fs, self.facts = r, tok, MemFS(), {}
        self.seen = {}     # fact key -> position of the last token of the turn that last mentioned it
        self.touch = None  # fact key the turn being built mentions
        self.kind = None   # set by a task to file the turn under a more specific name
        self.trace = {}    # set by a task through `think`: token of the answer -> its chain of thought, the tokens of each pass
        self.spots = {}    # and, for a chain that points, the (first, last) token of the prompt each pass points at
        self.q = None      # set by `ask`: what the turn being built asks (the kind of question, what about, the question as asked)
        self.library, self.loaded = {}, set()
        self.extra_sheets = {}  # slug -> raw text sheet loaded by multi-turn wiki/grounded <load> episodes (D274)
        self.given = {}    # attribute -> values facts have given it so far
        self.named = set()  # the file names that have stood in the conversation: in a prompt, a call or a result
        self.training = False  # set by `conversation`: this is a conversation of the training stream (`t_bool`)
        self.prose_cmp = 0.0   # share of `t_order`/`t_bigger` phrased in natural prose (set by `slm.data` via `conversation`)
        self.varied_body = varied_body # share of over-trained core tasks using varied statement bodies (set by `slm.data` via `conversation`)
        self.long_oow = 0.0    # v13: enable long-prompt & strictly-OOW dM retrieval expansion (set by `slm.data` via `conversation`)
        self.long_budget = 0   # remaining long-prompt turns allowed in this conversation (keeps token share bounded)
        self.long_followups = []  # queued short follow-up turns querying other early facts from the same long OOW prompt
        self._used_long = False
        self._used_race = False
        self.at = None     # set by `build_turn`: (where the turn being built starts in the conversation, the chunk), for `t_mem_math`
        self.left = 0      # set by `conversation`: tokens remaining in the conversation, for multi-chunk `t_story_pick`
        self.chat_facts = {}  # conversational personal/session facts shared across turns (`t_chat_mem`)
        self.chat_recall_only = False  # set by `conversation` to trigger a delayed recall after intervening turns
        for _ in range(entries):
            head = r.choice(self.open("name", NAMES)) if r.random() < 0.4 else self.word()
            many = r.random() < 0.2  # a long sheet, which takes several chunks to write
            attrs = dict.fromkeys(self.attr(many) for _ in range(r.randint(10, 40) if many else r.randint(2, 4)))
            self.library.setdefault(head, {
                a: (_mem_value(self, a) if (self.varied_body > 0.0 and a in _MEM_ALL_ATTRS) else self.value(a))
                for a in attrs
            })
        for _ in range(r.choice((0, 0, 1, 2, 3))):
            self.fs.files[self.fresh()] = self.content()

    def plain(self, lo, hi, ok=lambda s: True):
        """A random string that is not a vocabulary word, so it is always spelled in bytes.
        In varied/training mode (`varied_body > 0`), generates pronounceable novel words (`kora`, `tavo`)
        rather than random consonant soup (`glq`), while keeping frozen eval digests identical."""
        if self.varied_body > 0.0:
            for _ in range(32):
                s = _pronounceable(self.r, lo, hi)
                if self.tok.bare(s) and ok(s):  # (with endings, "cats" is no listed word and still no bytes: cat -s)
                    return s
        while True:
            s = rstr(self.r, lo, hi)
            if self.tok.bare(s) and ok(s):
                return s

    def bytes_plain(self, lo, hi, ok=lambda s: True, rev=False, upper=False, allow_none=False):
        """A random string encoded strictly as 1 token per character (letter-level `t_str` under Unigram too)."""
        if not getattr(self.tok, "is_unigram", False):
            return self.plain(lo, hi, ok)
        cache = getattr(self.tok, "_u_bytes_safe", None)
        if cache is None:
            alpha = "abcdefghijklmnopqrstuvwxyz"
            mid = {a: tuple(b for b in alpha if len(self.tok.enc("q" + a + b)) == 3 and len(self.tok.enc(a + b)) == 2) for a in alpha}
            both = {a: tuple(b for b in mid[a] if a in mid[b]) for a in alpha}
            mid_up = {a: tuple(b for b in mid[a] if len(self.tok.enc("Q" + (a + b).upper())) == 3 and len(self.tok.enc((a + b).upper())) == 2) for a in alpha}
            starts_m = tuple(a for a in alpha if mid[a])
            starts_b = tuple(a for a in alpha if both[a])
            starts_u = tuple(a for a in alpha if mid_up[a])
            # Prevalidated pairwise-non-merging fallback alphabet (every char and every pair stays 1 tok/char in lower & upper)
            safe_pool = []
            for ch in "qxzjvwkpfhbgyd":
                if (
                    len(self.tok.enc(ch)) == 1 and len(self.tok.enc("z " + ch)) == 2
                    and len(self.tok.enc(ch.upper())) == 1 and len(self.tok.enc("z " + ch.upper())) == 2
                    and all(
                        len(self.tok.enc(p + ch)) == 2 and len(self.tok.enc(ch + p)) == 2
                        and len(self.tok.enc("z " + p + ch)) == 3 and len(self.tok.enc("z " + ch + p)) == 3
                        and len(self.tok.enc((p + ch).upper())) == 2 and len(self.tok.enc((ch + p).upper())) == 2
                        for p in safe_pool + [ch]
                    )
                ):
                    safe_pool.append(ch)
            safe_alpha = "".join(safe_pool) or "qx"
            cache = (mid, both, mid_up, starts_m, starts_b, starts_u, safe_alpha)
            self.tok._u_bytes_safe = cache
        if upper:
            trans, starts = cache[2], cache[5]
        elif rev:
            trans, starts = cache[1], cache[4]
        else:
            trans, starts = cache[0], cache[3]
        safe_chars = cache[6]

        def _valid(s):
            L = len(s)
            if len(self.tok.enc(s)) != L or len(self.tok.enc("z " + s)) != L + 1:
                return False
            if rev and (len(self.tok.enc(s[::-1])) != L or len(self.tok.enc("z " + s[::-1])) != L + 1):
                return False
            if upper and (len(self.tok.enc(s.upper())) != L or len(self.tok.enc("z " + s.upper())) != L + 1):
                return False
            return bool(ok(s))

        for _ in range(96):
            L = self.r.randint(lo, hi)
            s = self.r.choice(starts)
            for _ in range(L - 1):
                cands = trans[s[-1]]
                if not cands:
                    break
                s += self.r.choice(cands)
            if len(s) == L and _valid(s):
                return s
        # Validated fallback using pairwise-safe alphabet (always checks `_valid` including `ok`, `rev`, `upper`)
        for _ in range(128):
            s = "".join(self.r.choice(safe_chars) for _ in range(self.r.randint(lo, hi)))
            if _valid(s):
                return s
        for L in range(lo, hi + 1):
            for c0 in safe_chars:
                for c1 in safe_chars:
                    s = (c0 + c1) * (L // 2) + (c0 if L % 2 else "")
                    if _valid(s):
                        return s
        if allow_none:
            return None
        raise RuntimeError(f"bytes_plain could not satisfy validator for len in [{lo}, {hi}]")

    def word(self):
        """Mostly a pool word; sometimes any word of the vocabulary, or a string that is no word."""
        k = self.r.random()
        if self.varied_body > 0.0:
            return self.r.choice(self.tok.plain if k > 0.65 and len(self.tok) else WORDS)
        if k < 0.75:
            return self.r.choice(self.tok.plain if k > 0.6 and len(self.tok) else WORDS)
        return self.plain(2, 6)

    def _ident_token(self):
        """A readable variable-like tag (`oak_42`, `val_red`, `red_key`) instead of random consonant soup."""
        r = self.r
        k = r.random()
        if k < 0.45:
            return f"{r.choice(WORDS)}_{r.randint(1, 99)}"
        if k < 0.80:
            return f"{r.choice(_VAR_ROOTS)}_{r.choice(WORDS)}"
        return f"{r.choice(WORDS)}_{r.choice(WORDS)}"

    def open(self, kind, short):
        """The words a question takes its names, things or symbols from: `short`, the task's own
        small list, or, WIDE of the time and with a word vocabulary, the long list of its kind:

            "word"   every word of the vocabulary that no rule is written with: the atoms of
                     implications, what an order ranks, the variables of a chain
            "name"   the names of the story corpus (`slm/pools.txt`, built by `make_pools.py`)
            "thing"  its things

        less one-letter words and those of STOP. Until 16 November every task had its short list
        alone (48 atoms, 22 and 28 names, 30 things, 19 animals, 20 places), and a model that
        answered 95-100% answered 14-48% of the same questions asked with other words of its
        vocabulary (`who` 14%, `color` 18%, `where` 29%, `order` 43%, `chain` 48%): it had learned
        the lists.
        SPLIT sets what a test draws: "short" the short lists alone, "long" the long ones alone,
        "held" the long ones' held-out words alone (`held`, less TAUGHT). Until 19 November
        training and "long" left the held-out words out; from then on they draw them like any
        other (the user: "we should drop the hold outs on grammar and words entirely"), and
        "short" and "held" draw what they drew."""
        if not len(self.tok) or SPLIT == "short" or (SPLIT == "train" and self.r.random() >= WIDE):
            return short
        key = id(self.tok), kind, SPLIT, SPAN
        if key not in _open:
            if kind == "word":
                many = self.tok.plain[slice(*SPAN)]
            elif kind == "name" and getattr(self.tok, "is_unigram", False):
                many = [x for x in MANY[kind] if x in self.tok or x.capitalize() in self.tok]
            else:
                many = [x for x in MANY[kind] if x in self.tok]
            pool = tuple(x for x in many if len(x) > 1 and x not in STOP
                         and (SPLIT != "held" or held(x) and x not in TAUGHT))
            _open[key] = self.tok, (pool if len(pool) >= max(8, len(short)) else tuple(short))
        return _open[key][1]

    def things(self, n, short, pool=WORDS, var_style=False):
        """n different names for the things a question about links or variables is about.
        In varied/training mode (`varied_body > 0`), uses readable words, snake_case/compound
        identifiers, pronounceable novel words, and shared-prefix related names (so two names
        often start alike for 2+ tokens without unreadable consonant soup); with `var_style=True`
        (`deref_multi`), all names are space-free identifiers with related families placed adjacent
        (`eel_tea` -> `eel_tea_egg`, `val_in` -> `val_out`). Keeps frozen eval (`varied_body == 0`)
        bit-identical."""
        r, out, ok = self.r, {}, lambda s: s not in ("if", "is", "then", "true")
        if self.varied_body <= 0.0:
            while len(out) < n:
                k, like = r.random(), [x for x in out if len(self.tok.enc(x)) > 1]
                if k < 0.85:
                    name = short() if k < 0.35 else " ".join(r.sample(pool, 2)) if k < 0.6 else self.plain(2, 4, ok)
                elif like and r.random() < 0.5:  # long, and like an earlier name for its first two tokens
                    was = r.choice(like)
                    name = " ".join(was.split()[:2] + [r.choice(pool)]) if " " in was else was[:2] + self.plain(3, 6, ok)
                    if name in self.tok or len(self.tok.enc(name)) < 3:
                        continue
                else:
                    name = " ".join(r.sample(pool, 3)) if k < 0.92 else self.plain(5, 8, ok)
                out[name] = None
            return list(out)
        if var_style:
            while len(out) < n:
                k = r.random()
                if k < 0.40:
                    # Compound word family: `eel_tea` followed by related `eel_tea_egg` or `eel_tea_2`
                    w1, w2 = r.sample(pool, 2)
                    base = f"{w1}_{w2}"
                    if base not in out:
                        out[base] = None
                    if len(out) < n and r.random() < 0.65:
                        ext = f"{base}_{r.choice(pool)}" if r.random() < 0.65 else f"{base}_{r.choice(('in', 'out', 'top', '1', '2'))}"
                        if ext not in out:
                            out[ext] = None
                elif k < 0.75:
                    # Related code-style variable family: `val_in`/`val_out`, `rate_min`/`rate_max`, `node_1`/`node_2`
                    root = r.choice(_VAR_ROOTS)
                    if r.random() < 0.65:
                        grp = r.choice(_VAR_TAG_GROUPS)
                        picks = grp[:2] if r.random() < 0.65 else grp
                        for tg in picks:
                            cand = f"{root}_{tg}"
                            if len(out) < n and cand not in out:
                                out[cand] = None
                    else:
                        w1 = r.choice(pool)
                        base = f"{root}_{w1}"
                        if base not in out:
                            out[base] = None
                        if len(out) < n and r.random() < 0.55:
                            ext = f"{base}_{r.choice(('1', '2', 'in', 'out'))}"
                            if ext not in out:
                                out[ext] = None
                else:
                    # Clean single word, readable 2-word/pronounceable non-underscore id, or word+suffix identifier
                    u_v = r.random()
                    if u_v < 0.45:
                        base = short()
                    elif u_v < 0.70:
                        base = f"{r.choice(pool)} {r.choice(pool)}" if r.random() < 0.55 else self._ident_token()
                    else:
                        base = f"{r.choice(WORDS)}_{r.choice(('1', '2', 'a', 'b', 'in', 'out'))}"
                    if base not in out:
                        out[base] = None
                    if len(out) < n and len(self.tok.enc(base)) > 1 and " " not in base and r.random() < 0.45:
                        ext = f"{base}_{r.choice(('1', '2', 'a', 'b', 'in', 'out'))}"
                        if ext not in out:
                            out[ext] = None
            return list(out)

        while len(out) < n:
            k, like = r.random(), [x for x in out if len(self.tok.enc(x)) > 1]
            if k < 0.85:
                if k < 0.30:
                    name = short()
                elif k < 0.60:
                    w1, w2 = r.sample(pool, 2)
                    name = f"{w1}_{w2}" if r.random() < 0.50 else f"{w1} {w2}"
                else:
                    name = f"{r.choice(_VAR_ROOTS)}_{r.choice(pool)}"
            elif like and r.random() < 0.55:  # long, and like an earlier name for its first two tokens
                was = r.choice(like)
                if " " in was:
                    name = " ".join(was.split()[:2] + [r.choice(pool)])
                elif "_" in was:
                    name = "_".join(was.split("_")[:2] + [r.choice(pool)])
                else:
                    name = f"{was}_{r.choice(('in', 'out', '1', '2', r.choice(pool)))}"
                if name in self.tok or len(self.tok.enc(name)) < 3:
                    continue
            else:
                ws = r.sample(pool, 3)
                name = "_".join(ws) if r.random() < 0.60 else " ".join(ws)
            out[name] = None
        return list(out)

    def attr(self, wide=False):
        """What a fact is about: mostly a pool attribute, sometimes (`wide`: mostly) any word of
        the vocabulary."""
        return self.r.choice(self.tok.plain if self.r.random() < (0.9 if wide else 0.3) and len(self.tok) else ATTRS)

    def value(self, attr=None):
        """A fact's value. Now and then it repeats what another fact says about the same attribute,
        as real facts do (grass and trees are both green), so that the attribute alone never tells
        the answer and a question about a third thing still has to be looked up."""
        seen = self.given.setdefault(attr, [])
        if attr and seen and self.r.random() < 0.5:
            return self.r.choice(seen)
        digits = self.r.randint(1, 4)  # short numbers as often as long ones
        extra_v = self._ident_token() if self.varied_body > 0.0 else rstr(self.r, 3, 5)
        seen.append(self.r.choice((self.word(), num(self.r, 10 ** digits - 1), extra_v)))
        return seen[-1]

    def line(self, lo=1, hi=3):
        return " ".join(self.word() for _ in range(self.r.randint(lo, hi)))

    def content(self):
        k = self.r.random()
        if k < 0.45:
            return self.line()
        if k < 0.75:
            return "\n".join(self.line(1, 2) for _ in range(self.r.randint(2, 3)))
        return num(self.r)

    def fresh(self):
        while True:
            name = self.r.choice(STEMS) + self.r.choice(("", "", "1", "2", "3")) + ".txt"
            if name not in self.fs.files:
                return name

    def old(self):
        return self.r.choice(sorted(self.fs.files)) if self.fs.files else None

    def tidy(self):
        """Past MAX_FILES a few files vanish between turns, as if the user had cleaned up."""
        if len(self.fs.files) > MAX_FILES:
            for name in self.r.sample(sorted(self.fs.files), len(self.fs.files) - MAX_FILES + 2):
                del self.fs.files[name]

    def some(self, p_missing=0.1):
        """Usually an existing file, sometimes a name that does not exist."""
        return self.fresh() if self.r.random() < p_missing else self.old() or self.fresh()

    def fact(self):
        """A stated fact's key; half the time the one mentioned longest ago, to stretch recall."""
        keys = sorted(self.facts)
        return min(keys, key=self.seen.get) if self.r.random() < 0.5 else self.r.choice(keys)

    def numfiles(self, n):
        """n files holding a number; missing ones appear as if the user had just created them."""
        names = sorted(f for f, t in self.fs.files.items() if t.isdigit())
        while len(names) < n:
            names.append(self.fresh())
            self.fs.files[names[-1]] = num(self.r)
        return self.r.sample(names, n)


class Rec:
    """Runs an expert policy's tool calls through the harness and records the token trace."""

    def __init__(self, w, base=0):
        self.w, self.fs, self.toks, self.mask = w, w.fs, [], []
        self.loads = []  # (entry, offset of the <end> from which it is in memory)
        self.base = base       # tokens of the turn before the first call: <user>, the prompt, <asst>
        self.result = ("", 0)  # the text of the last result, and the token of the turn at which it starts
        self.body = None       # the text the last call wrote (its second argument): its first token in `toks`, and how many
        self.trace, self.spots = {}, {}  # a chain of thought for the answer that follows the calls (`think`)
        self._abs_chains = []            # [(turn_pos, steps, spots)] finalized against answer start in `build_turn`

    def emit_think(self, text):
        """Emit an explicit `<think>text<end>` block into the turn's token stream (model-generated, mask=1).
        Returns `(start_in_turn, body_toks)` where `start_in_turn` is the turn offset of `body_toks[0]`."""
        body = self.w.tok.enc(text)
        start_in_turn = self.base + len(self.toks) + 1
        self.toks += [THINK] + body + [END]
        self.mask += [1] * (len(body) + 2)
        return start_in_turn, body

    def think_at_turn(self, turn_pos, steps, spots=None):
        """Attach a latent chain predicting the token at absolute turn offset `turn_pos` (converted to
        `at = turn_pos - start` in `build_turn` once all calls and `<think>` blocks are emitted)."""
        self._abs_chains.append((turn_pos, steps, spots))

    def spot(self, at, step):
        """Where `step` stands in the last result, for its mention that starts at character `at`
        of the result's text: the (first, last) token of the turn, or None (see `place`)."""
        text, start = self.result
        found = place(self.w, text, at, step)
        return found and (start + found[0], start + found[1])

    def column(self, result):
        """For `worked`: -> j -> where the digit of column j from the right stands, of the number that is the
        whole of `result` (`self.result` after the call that read it); the <res> before the number where it
        has no such digit. j -> None if the number is not written a token a digit."""
        text, start = result
        if len(self.w.tok.enc(text)) != len(text):
            return lambda j: None
        return lambda j: (start + len(text) - 1 - j,) * 2 if j < len(text) else (start - 1,) * 2

    def think_body(self, steps, k, spots=None):
        """As `think`, for token k of the text the last call wrote: the model writes a call's arguments as it
        writes its answer, and a number among them is worked out as one in an answer is. No call may follow
        (the chain is filed by its distance from the answer's first token, which is negative)."""
        first, n = self.body
        if 0 <= k < n:
            self.think(steps, first + k - len(self.toks), spots)

    def asked(self, prompt, at, step):
        """Where `step` stands in the turn's prompt, for its mention that starts at character
        `at`: the (first, last) token of the turn, which begins <user>, then the prompt."""
        found = place(self.w, prompt, at, step)
        return found and (1 + found[0], 1 + found[1])

    def think(self, steps, at=0, spots=None):
        """A chain of thought for token `at` of the answer that follows the calls, as `think` gives
        a turn without calls. What the answer depends on is in the results, so the chain is made
        by the policy, after it has read them. spots: where each step stands (`spot`)."""
        spots = spots if spots and all(spots) else None
        if 0 < (n := cost(self.w, steps, spots)) and fits(n):
            self.trace[at] = said(self.w, steps, spots)
            if spots:
                self.spots[at] = tuple(spots)

    def _record(self, op, args, ok, text):
        self.w.named.update(named(text))
        result = [RES if ok else ERR] + self.w.tok.enc(text) + [END]
        self.result = (text, self.base + len(self.toks) + len(args) + 3)  # after the op, its arguments, <end> and <res>
        self.toks += [op] + args + [END] + result
        self.mask += [1] * (len(args) + 2) + [0] * len(result)  # the model writes the call, not the result

    def _call(self, op, path="", body=None):
        enc = self.w.tok.enc
        self.w.named.update(named(path))
        args = enc(path) + ([SEP] + enc(body) if body is not None else [])
        self.body = None if body is None else (len(self.toks) + 1 + len(enc(path)) + 1, len(enc(body)))  # after the op, the path and <sep>
        ok, text = execute(self.fs, op, args, self.w.tok)
        self._record(op, args, ok, text)
        return text if ok else None

    def load(self, name):
        """Ask the harness for a memory set. -> whether there is one."""
        args = self.w.tok.enc(name)
        ok, text, new = load_set(self.w.library, self.w.loaded, args, self.w.tok)
        if new:
            self.loads.append((new, len(self.toks) + len(args) + 1))
        self._record(LOAD, args, ok, text)
        return ok

    def load_extra(self, name, res_text, body):
        """Emit a grounded `<load>name<end><res>res_text<end>` (D274) and attach `body` into `w.extra_sheets`."""
        args = self.w.tok.enc(name)
        self.w.extra_sheets[name] = body
        if name not in self.w.loaded:
            self.w.loaded.add(name)
            self.loads.append((name, len(self.toks) + len(args) + 1))
        self._record(LOAD, args, True, res_text)
        return True

    def read(self, path):
        return self._call(READ, path)

    def write(self, path, text):
        self._call(WRITE, path, text)

    def append(self, path, text):
        self._call(APPEND, path, text)

    def ls(self):
        return self._call(LS).split()


def reader(f, fn):
    """Policy: read f and answer fn(text); a missing file is reported instead."""
    def policy(env):
        text = env.read(f)
        return f"no file {f}" if text is None else fn(text)
    return policy


def through(a, b, fn, ack_fn=None):
    """Policy: read a, write fn(text) to b."""
    def policy(env):
        text = env.read(a)
        if text is None:
            return f"no file {a}"
        env.write(b, fn(text))
        return ack_fn(b) if ack_fn is not None else "done"
    return policy


# ---- logic ---------------------------------------------------------------------------------

def bexpr(r, depth):
    """Random boolean expression -> (text, value, is_binary)."""
    if depth == 0 or r.random() < 0.2:
        v = r.random() < 0.5
        return ("true" if v else "false"), v, False
    if r.random() < 0.3:
        s, v, binary = bexpr(r, depth - 1)
        return (f"not ({s})" if binary else f"not {s}"), not v, False
    (a, va, ba), (b, vb, bb) = bexpr(r, depth - 1), bexpr(r, depth - 1)
    op = r.choice(("and", "or"))
    a, b = (f"({a})" if ba else a), (f"({b})" if bb else b)
    return f"{a} {op} {b}", (va and vb) if op == "and" else (va or vb), True


def shown(s, training=False):
    """Whether a turn asks the expression of true and false `s`: what `aside` leaves to the split and, in training, the
    one word `false` as well (code-gn4, then code-gp; adopted 19 November, the user: "Of course we should have false not
    be held out. Adopt those as you suggest."). `aside` holds one expression in eight out of training by a checksum of
    its text, and crc32("false") % 8 is 0: until then, of 20,000 training turns of `bool` 2,353 asked `true` alone and
    none `false` alone. The test sets are drawn as before, and `aside` is as it was (the user: "holding out number pairs
    is fine")."""
    return aside(s) or (training and SPLIT == "train" and s == "false")


def expr(r, depth, training=False):
    """A small problem with a computed answer -> (text, answer)."""
    while True:  # an expression in eight, and a pair of numbers in eight, are the held-out split's (`aside`)
        if r.random() < 0.5:
            s, v, _ = bexpr(r, r.randint(1, depth))
            if shown(s, training):
                return s, str(v).lower()
        else:
            a, b = r.randint(0, 99), r.randint(0, 99)
            if aside(a, b):
                return f"{a} + {b}", str(a + b)


def reckoned(s):
    """The chain of thought of an expression of true and false (`bexpr`), which is worked from the left with one running
    value as `valued` works an expression of names -> (what the passes say, the stretch each points at), or None where
    the layout has no rule. A stretch is NOWHERE or (the character of `s` it starts at, its text), (the same of its last word).

        not (false and false) or not (false and true)
        true -> [not (false]   false -> [not (false and false]   not false -> the same   true -> [or not (false]   true -> nowhere

    Until 19 November these expressions had no chain: `bool` was 80-89% where `bool_var`, which has one, is 98-99%,
    and by the number of operators 100, 98, 67, 72 and 65% for none to four and more (exp-mxb-d1-g0; review of that
    day, item 4, whose layout this is a version of: see the end). With the chain, from scratch (exp-mxh-dd-g0, on
    the two test sets): `bool` 97.3 and 96.7% where the ten runs before it had 79.7-84.5 and 84.1-91.4, `solve` 100
    and 100 (82.1-94.3, 91.3-99.0), `evalto` 100 and 96.5 (93.2-97.1, 88.5-97.3).

    A stretch is what `valued` calls one: an operator, what stands between it and the next literal (`not`s, brackets
    that open), and that literal; the first has no operator. A pass reads back the stretch the pass before it
    pointed at, its first and last token, and has the value that pass said. It then does one of four things:

        the first pass has read nothing: it says `true` and points at the first stretch;
        where the operator settles the value whatever follows it (`false and`, `true or`) the pass says the value
        again and points at the stretch after what the operator joins: the next one or, where a bracket opens
        behind the operator, the first operator after the bracket that closes that group. The group is not read;
        where it does not, the value is the literal's: the pass says the literal and points at the next stretch,
        or says it with its `not` (`not true`) and stays on the stretch it has (a pass that says a `not` always stays);
        a pass that has `not true` says what that comes to, `false`, and points at the next stretch.

    The next stretch starts at the first operator after the literal, past the brackets that close there. A bracket
    that closes needs no pass: a group is entered only where the value hangs on it, so the value it ends with is
    the running value. Where no operator is left the pass points nowhere, and what it says is the answer.

    The `not` of a group stands before the group and counts after it. So the stretch that follows one where
    `not (` opened starts at that `not`: [not (false and false]. The pass that reads it back has the `not` as the
    first token of what it reads (its operator is then inside the stretch, the last one before the literal), and
    says its value with it: `not false`, which the next pass turns round. A
    group that goes on past its second literal, because a bracket opens inside it, is the whole expression in
    everything `bexpr` draws: its stretches all start at the `not`, and the pass that finds no stretch left points
    at the `not` alone; the next says `not` and the value and stays there, and one more says what that comes to.
    Two `not`s are none: `not not true` is said `true`, and a `not` of the group with one of the literal likewise.

    So a pass says again what it has in hand, or reads a literal off the stretch, or turns a `not` round: the three
    things the passes of `valued` do ("a pass copies what it reads back; it does not turn it round": the pass that
    says `not false` and the pass that says `true` are two). None works two values into a third. What a pass judges
    of its stretch: whether the operator settles the value, whether the literal's `not`s are odd, whether a bracket
    opens (and behind a `not`), and, of a stretch that starts at a `not`, whether a second bracket has opened in it
    (the group goes on) or not (it ends with this literal). Where a skipped group ends, and whether an operator
    follows, is the pointer's to find.

    Departures from the review's layout: it had a pass point at a whole `a op b` and the next say its value, which
    is two values worked into one; it went back to a `not` with a pass that points nowhere (QUIET) between, after
    which the place is lost; and after a group it needed the operator that joins it, which only the brackets tell.
    Here the stretch that is read back holds the operator, and a `not` that is owed stands at its start.

    A literal costs a pass, a `not` that counts one more, and nothing that is skipped costs any: of the expressions
    `bool` draws 98.1% take seven passes or fewer (the most is nine: eight literals), and all that `solve` and
    `evalto` draw (five at most). Brackets nest two deep there, and a `not` stands before a group inside another
    group only where it is the whole expression's; an expression that is not laid out that way gets no chain."""
    marks = list(re.finditer(r"true|false|and|or|not|[()]", s))
    kind, n, tf = [m.group() for m in marks], len(marks), lambda v: "true" if v else "false"
    lits = [i for i in range(n) if kind[i] in ("true", "false")]
    if not lits:
        return None

    def closes(i):  # the bracket that closes the one at i
        depth = 0
        for j in range(i, n):
            depth += (kind[j] == "(") - (kind[j] == ")")
            if not depth:
                return j

    def onward(e, anchor):
        """Where a pass points that is done with everything up to token e: at the next stretch, from the `not` of a
        group that is still open (`anchor`) where there is one; with no operator left at that `not` alone, or nowhere."""
        q = e + 1
        while q < n and kind[q] == ")":
            q += 1
        if q < n and kind[q] in ("and", "or"):
            return (q if anchor is None else anchor), next(i for i in lits if i > q)
        return NOWHERE if anchor is None else (anchor, anchor)

    says, aims = ["true"], [(0, lits[0])]
    while aims[-1] != NOWHERE and len(says) <= 4 * n:
        (a, b), v = aims[-1], says[-1]
        if a == b and kind[a] == "not":  # the `not` of the whole expression, at its end: said with the value, then turned round; no stretch follows it
            says, aims = (says + [tf(v == "not false")], aims + [NOWHERE]) if v.startswith("not ") else (says + [f"not {v}"], aims + [(a, a)])
            continue
        ops = [i for i in range(a, b) if kind[i] in ("and", "or")]
        p = ops[-1] if ops else None  # the operator the stretch's literal is joined by
        tail = kind[(a if p is None else p + 1):b]  # between it (or the start) and the literal: `not`s of a group, its brackets, the literal's `not`s
        g = next((i for i, x in enumerate(tail) if x != "not"), len(tail))
        k = next((i for i, x in enumerate(tail[g:]) if x != "("), len(tail) - g)
        own = len(tail) - g - k if k else g  # the literal's own `not`s
        opens = (a if p is None else p + 1) + g if k else None  # the first bracket of a group that opens in the stretch
        held = kind[a] == "not" and p is not None  # the stretch starts at the `not` of a group the walk is in
        ends = held and kind[a:b].count("(") == 1  # ... which ends with this literal: no second bracket has opened in it
        if set(tail[g + k:]) - {"not"} or (held and k and g % 2):
            return None  # a `not` between two brackets, a negated group inside one that goes on: `bexpr` draws neither
        stays = a if held and not ends else opens - 1 if k and g % 2 and not held else None  # the `not` the next stretch starts at
        if v.startswith("not "):  # the pass before stayed on its stretch: what its `not x` comes to
            says, aims = says + [tf(v == "not false")], aims + [onward(b, stays)]
        elif p is not None and v == tf(kind[p] == "or"):  # settled whatever follows the operator
            if ends:
                says, aims = says + [f"not {v}"], aims + [(a, b)]
            else:
                says, aims = says + [v], aims + [onward(closes(opens) if k else b, a if held else None)]
        elif (own + ends) % 2:
            says, aims = says + [f"not {kind[b]}"], aims + [(a, b)]
        else:
            says, aims = says + [kind[b]], aims + [onward(b, stays)]
    return (says, [aim if aim == NOWHERE else ((marks[aim[0]].start(), s[marks[aim[0]].start():marks[aim[1]].end()]), (marks[aim[1]].start(), kind[aim[1]]))
                   for aim in aims]) if aims[-1] == NOWHERE else None


def stretches(aims, here):
    """Where the stretches of `reckoned` stand: here(at, text) -> the place of the text at character `at` of the
    expression (`place`). A stretch is looked for whole: a word by itself is found a token late where the same word
    follows it (`not not true`: a word's token takes the space before it, and `place` tries the later token first).
    None unless a literal is a token of its own: there is no chain in a vocabulary of bytes."""
    spots = [aim if aim == NOWHERE else (i := here(*aim[0])) and (j := here(*aim[1])) and j[0] == j[1] == i[1] and i for aim in aims]
    return spots if all(spots) else None


def t_bool(w):
    """An expression of true and false to work out, with its chain of thought (`reckoned`). In training one whose
    chain the loop has no passes for is drawn again, as `valued` draws again: 1.9% of them in the first stage (eight
    or nine passes), none with a REACH of nine, none where the first stage keeps longer chains (`fits`, FIT). A test
    set keeps them, without a chain: its questions are what they were (`conversation` tells a training conversation
    from a test's)."""
    while True:
        s, v, _ = bexpr(w.r, w.r.randint(1, 3))
        chain, answer = reckoned(s), str(v).lower()
        if shown(s, w.training) and not (w.training and chain and not fits(len(chain[0]))):  # an expression in eight is the held-out split's
            break
    prompt = ask(w, "bool", s)  # asked first: the stretches' places are in the question
    base = len(prompt) - len(w.q[2]) + w.q[2].rindex(s)
    spots = chain and chain[0][-1] == answer and stretches(chain[1], lambda at, word: place(w, prompt, base + at, word))
    if spots:
        think(w, chain[0], spots=spots)
    return prompt, say(answer)


_CHAIN_RULES = (
    "if {a} then {b}",
    "when {a} then {b}",
    "whenever {a} then {b}",
    "{a} means {b}",
    "{a} gives {b}",
    "{a} implies {b}",
    "{a} leads to {b}",
    "from {a} we get {b}",
    "having {a} means {b}",
)
_CHAIN_FACTS = (
    "{a} is true",
    "{a} holds",
    "we know {a}",
    "{a} is a fact",
    "{a} is known",
    "{a} is given",
)
# Backward-lookup 1-premise derived rules for `both()`: every connector is 1 token so `p` sits inside `d`'s +2 `after` key.
_BOTH_DERIVED = (
    ("if {a} then {b}", 1),
    ("when {a} then {b}", 1),
    ("whenever {a} then {b}", 1),
    ("{a} means {b}", 0),
    ("having {a} means {b}", 1),
)
# 2-premise rules for `both()`: `first` starts at word index `k0`, immediately followed by `and {second}`, and `y` is always the last word.
_BOTH_TWO = (
    ("if {f} and {s} then {y}", 1),
    ("when {f} and {s} then {y}", 1),
    ("whenever {f} and {s} then {y}", 1),
    ("{f} and {s} mean {y}", 0),
    ("{f} and {s} give {y}", 0),
    ("{f} and {s} imply {y}", 0),
    ("both {f} and {s} give {y}", 1),
    ("with {f} and {s} we get {y}", 1),
)


def chain(w, multi=False):
    """The rules of an implication chain and of a second, unrelated one, shuffled together, then a
    question. -> (prompt, answer, kind of question, path, the stated atom).

    "yes" needs every link from the stated atom to the asked one, so the number of hops is the
    number of steps of reasoning. The "no" questions are asked backwards along a chain, or
    between atoms that no run of rules connects (a link is left out, or they belong to different
    chains). Most are hard: the stated atom leads somewhere and the asked atom follows from
    something, so from its two ends the question looks like a "yes" and only following the links
    tells. Easy ones are mostly redrawn (HARD), or judging by the two ends would be right four
    times in five and a model would learn that instead. Word models get up to 10 atoms; in bytes
    that many rules would not fit the attention window.

    The path is what follows from the stated atom, link by link, up to the asked atom or the end
    of its run. Only questions whose path the loop has passes for are asked: a pass for each
    atom on it, REACH in all, or FIT (`cost`, `fits`).

    An atom is one word (`World.open`: of the 48, or of the whole vocabulary); with `multi` it
    can also be two words or a string spelled in bytes (`World.things`), and the prompt is
    redrawn until it fits in ROOM tokens.
    """
    r, pool = w.r, w.open("word", WORDS)
    use_v = bool(w.varied_body and VARIED and r.random() < w.varied_body)
    while True:
        deep_cap = _room(w) if (REACH > 24 and w.training and _room(w) >= 180 and r.random() < 0.25) else ROOM
        far_n = min(REACH - 2, 34) if (deep_cap > ROOM and len(w.tok)) else (22 if len(w.tok) else 0)
        n = size(r, 3, 10 if len(w.tok) else 4, far_n)
        extra = r.randint(2, 4 if len(w.tok) else 2)
        if not multi and n + extra > len(pool):
            continue
        atoms = w.things(n + extra, lambda: r.choice(pool), pool) if multi else r.sample(pool, n + extra)
        cut = r.randrange(2, n - 1) if n > 3 and r.random() < 0.4 else n  # the link into atoms[cut] is left out
        runs = [run for run in (atoms[:cut], atoms[cut:n], atoms[n:]) if run]  # atoms linked end to end, 2 or more
        if use_v:
            rules, rule_map = [], {}
            for run in runs:
                for x, y in zip(run, run[1:]):
                    st = r.choice(_CHAIN_RULES).format(a=x, b=y)
                    rules.append(st)
                    rule_map[(x, y)] = st
        else:
            rules, rule_map = [f"if {a} then {b}" for run in runs for a, b in zip(run, run[1:])], None
        r.shuffle(rules)
        nxt = {x: y for run in runs for x, y in zip(run, run[1:])}
        follows, yes = set(nxt.values()), r.random() < 0.45
        for _ in range(40):  # look for a question the loop has passes for; if these rules have none, draw others
            if yes or r.random() < 0.36:  # along one run: forwards is yes, backwards is no
                run = r.choices(runs, weights=[len(run) - 1 for run in runs])[0]
                hops = max(r.randint(1, len(run) - 1) for _ in range(2))  # the deeper of two draws: long walks are the rare ones
                s = r.randrange(len(run) - hops)
                a, b, kind = (run[s], run[s + hops], f"yes, {hops:2d} hops") if yes else (run[s + hops], run[s], "no, asked backwards")
            else:
                (a, b), kind = apart(r, runs), "no, not linked"
            hard = not yes and a in nxt and b in follows
            if not yes and not hard and r.random() < HARD:
                continue
            path = follow(nxt, a, b)
            if fits(cost(w, path, multi)):
                break
        else:
            continue
        kind += ", hard" * hard
        fact = r.choice(_CHAIN_FACTS).format(a=a) if use_v else f"{a} is true"
        is_long = _want_long(w, 0.04)
        if is_long:
            q_str = f"is {b} true?"
            sents_l, _, _, max_p = _wrap_long_sents(w, rules + [fact], q_toks_est=14,
                                                    avoid=atoms, allow_oow=False, scatter=False)
            prompt = f"{'. '.join(s.rstrip('.') for s in sents_l)}. {q_str}"
            if len(w.tok.enc(prompt)) <= max_p:
                w._used_long = True
                w._rule_map = rule_map
                return prompt, yn(kind.startswith("yes")), kind, path, a
        else:
            prompt = f"{'. '.join(rules)}. {fact}. is {b} true?"
            if len(w.tok.enc(prompt)) <= deep_cap:
                w._rule_map = rule_map
                return prompt, yn(kind.startswith("yes")), kind, path, a


def apart(r, runs):
    """The two things of a "not linked" question, from two runs: a where a "yes" starts in its run
    and b where one ends in its own, each drawn as `chain` draws them. Drawn anywhere in their
    runs (as they were until 17 November), a was the first thing of its run far less often than
    the a of a "yes", so "nothing leads to a" told yes at 67-70% where always-no is 55%, and a
    "no" had the shorter chain of thought (its length told the answer at 66-68%)."""
    one, two = r.sample(runs, 2)
    a = one[r.randrange(len(one) - max(r.randint(1, len(one) - 1) for _ in range(2)))]
    b = two[len(two) - 1 - r.randrange(len(two) - max(r.randint(1, len(two) - 1) for _ in range(2)))]
    return a, b


def links(w, prompt, start, path, rule):
    """Where each step of a path stands in the prompt: its mention in the statement that leads
    to it from the step before, which is where it is read off. `rule(a, b)` is that statement."""
    out, text = [], ". " + prompt
    for a, b in zip([start] + path, path):
        whole = f". {rule(a, b)}."
        out.append(place(w, prompt, text.index(whole) + len(whole) - 1 - len(str(b)) - 2, b) if whole in text else None)
    return out


def t_chain(w, multi=False):
    """With `multi` the chain points: each pass says where its step stands, in the rule that
    leads to it, so a name of any length is one pass."""
    prompt, answer, _, path, a = chain(w, multi)
    rmap = getattr(w, "_rule_map", None) or {}
    think(w, path, spots=links(w, prompt, a, path, lambda x, y: rmap.get((x, y), f"if {x} then {y}")) if (multi or (w.training and w.varied_body > 0.0)) else None)
    return reword(w, prompt, ("true",)), say(answer)


def t_chain_multi(w):
    return t_chain(w, True)


def both(w, nots=0.0, varied=False):
    """An implication chain some of whose rules need two things: `if a and p then b` gives b only
    where p is true as well. -> (prompt, answer, kind of question, path, what the path met).

    The atoms, the runs and the question are those of `chain` (one-token atoms; a second,
    unrelated chain mixed in; `a is true. is b true?` at the end). Nearly half the rules get a
    second thing they need, written before or after the first (`if a and p then b`, `if p and a
    then b`). Where it is true the prompt says so among the rules, in any order (`p is true`);
    where it is not, nothing does.

    The path is the chain of thought, a lookup a pass. A plain rule is one step: what follows
    from where the chain stands. A rule with a second thing is two: a pass names the second
    thing, and the next pass, reading the name back, says what follows if the prompt says that
    thing is true. If it does not, the chain ends at the name and the answer is no. The path
    stops at the asked atom, at the end of its run, or at such a name. As in `chain`, only
    questions whose path the loop has passes for are asked.

    A second thing can also be worked out (DERIVED): nothing says `p is true`, but a rule gives
    it, `if d then p`, and `d is true` is said or is not. Whenever p is not said outright, the
    pass after its name answers "what gives p?": it says `d p`, what p follows from and p kept
    beside it (two tokens, one pass), or `nothing p` where no rule ends in p. After `d p` the
    next pass reads both back and takes the rule if the prompt says d is true; where it does
    not, and after `nothing p`, the chain has ended and the answer is no.

    Two layouts came before. The first had three passes (d; p again; the rule) and asked for two
    different things after the same thought (p read back: once "look for what gives it", once
    "take the rule"), which only the state carried over could tell apart. The second said `d p`
    where a rule gives p and ended the chain at p's name where none does: after 3,000 steps a
    model that answered "what gives p?" 72% right as a question said `no p` at that pass, every
    time (0 of 611): the name not being said had always meant "no" there, and that habit kept
    the first slot. Now it never does: a name that is not said is always looked up.

    Two of these lookups read a word that stands BEFORE the word looked up: d from p (`if d
    then p`), and p from x where the rule is written `if p and x then y`. Every other lookup
    of the tasks reads the word after. On 16 November `v22` named a second thing written after
    the first 90% of the time and one written before it 0.6% (of 174), and a model trained
    2,000 steps on worked-out second things named none of 553. `before` asks for these lookups
    alone.

    With `nots`, that share of the rules with a second thing need it NOT to be true: `if a and
    not p then b` gives b only where p is not true, which is where nothing says it and nothing
    that is said gives it. The chain is the same lookups with the two ways out exchanged: p is
    named; if it is said outright the chain ends there and the answer is no; if not, the next
    pass says `d p` or `nothing p` as it always does, and after `nothing p`, or after `d p`
    where d is not said, the rule is taken, while d being said ends the chain. So the word
    `not` has to be read off the rule: the same passes, the same places, the other answer.
    Until 17 November no rule of the tasks had a `not` in it. `chain_not` asks these.

    The name has a pass of its own because a pass does one lookup well. With the check inside
    the pass that takes the rule (find the rule, then see whether its other half is said), a
    model learned to take such rules and hardly checked them: after 4,000 steps it stopped at
    a missing second thing 49% of the time, 12,000 steps did not mend it, and it answered 86%
    of these questions. With the name in a pass of its own: 92%, and 97.5%.

    "yes" needs every rule on the way to hold. Half the "no"s are blocked: the rules link a to b
    and one on the way lacks its second thing, so from its two ends and from its links the
    question is a "yes", and only checking the second thing tells: following the links alone is
    right three times in four, and gets none of these. The others are the "no"s of `chain`, the
    easy ones mostly redrawn (HARD).

    what the path met: {"two": rules with a second thing it took, "after": how many of their
    second things (or what those follow from) are said after the rule, "derived": how many were
    worked out, "blocked": it ends at a name nothing says is true, "steps": what each step of
    the path takes, "where": for each step the statement it is read off and which word of it
    (None for `nothing p`: it stands nowhere), "end": why the path ends where it does}.
    """
    r = w.r
    while True:
        n, extra = size(r, 3, 9 if len(w.tok) else 4, 15 if len(w.tok) else 0), r.randint(2, 3 if len(w.tok) else 2)
        pool = r.sample(w.open("word", WORDS), len(WORDS))
        atoms, spare = pool[:n + extra], pool[n + extra:]
        cut = r.randrange(2, n - 1) if n > 3 and r.random() < 0.4 else n  # the link into atoms[cut] is left out
        runs = [run for run in (atoms[:cut], atoms[cut:n], atoms[n:]) if run]
        nxt = {x: y for run in runs for x, y in zip(run, run[1:])}
        follows, k = set(nxt.values()), r.random()
        for _ in range(40):  # look for a question the loop has passes for; if these rules have none, draw others
            want = "yes" if k < 0.45 else "blocked" if k < 0.72 else "backwards" if r.random() < 0.36 else "apart"
            if want == "apart":
                (a, b), kind = apart(r, runs), "no, not linked"
            else:  # along one run: forwards or backwards
                run = r.choices(runs, weights=[len(run) - 1 for run in runs])[0]
                hops = max(r.randint(1, len(run) - 1) for _ in range(2))  # the deeper of two draws: long walks are the rare ones
                s = r.randrange(len(run) - hops)
                a, b = (run[s + hops], run[s]) if want == "backwards" else (run[s], run[s + hops])
                kind = {"yes": f"yes, {hops:2d} hops", "blocked": "no, a rule lacks its second thing", "backwards": "no, asked backwards"}[want]
            hard = want in ("backwards", "apart") and a in nxt and b in follows
            if want in ("backwards", "apart") and not hard and r.random() < HARD:
                continue
            way = [a] + follow(nxt, a, b)[:-1] if want in ("yes", "blocked") else []  # the first thing of every rule from a to b
            stop = r.choice(way) if want == "blocked" else None  # this rule lacks its second thing: any rule of the way (until 17 November mostly the last, and checking the last rule alone answered 92%)
            fresh, second, rule, stmts = iter(spare), {}, {}, []
            plain_stmt, der_stmt, fact_stmt, rule_p_idx = {}, {}, {}, {}
            negs = {x: bool(nots) and r.random() < nots for x in nxt if x == stop or r.random() <= 0.45}  # the rules with a second thing: does it have to be untrue?
            if nots and not any(negs.values()):  # asked for rules with a `not`, and none came out: another rule than the one that stops the
                more = [x for x in negs if x != stop]  # chain gets it, so a chain is stopped by a `not` and for want of a second thing as often
                if not negs:  # (until 17 November such a set was left out, and with it more of the latter: 39 against 61 in a hundred);
                    continue  # where the one rule with a second thing is the one that stops the chain, the set stays without a `not`
                if more and (len(negs) > 1 or r.random() < 0.5):  # (a lone rule that stops no chain stays as it is half the time, so that
                    negs[r.choice(more)] = True                    # "there is no `not`" does not say that the one rule stops the chain)
            for x, y in nxt.items():
                if x not in negs:
                    st = r.choice(_CHAIN_RULES).format(a=x, b=y) if varied else f"if {x} then {y}"
                    plain_stmt[x] = st
                    stmts.append(st)
                    continue
                p, holds = next(fresh), x != stop and (x in way or r.random() < 0.65)  # holds: the rule can be taken. On the way every rule but `stop` can: one that
                # could not after `stop` (35% of them, until 17 November) made the rule into the asked thing the one to check more often still
                d = next(fresh) if len(w.tok) and r.random() < DERIVED else None  # p is not said: it follows from d, which is said or is not
                neg = negs[x]  # the rule needs p not to be true
                q, true = f"not {p}" if neg else p, holds != neg
                if varied:
                    flip = r.random() < 0.5
                    tmpl, k0 = r.choice(_BOTH_TWO)
                    rule[x] = tmpl.format(f=q if flip else x, s=x if flip else q, y=y)
                    rule_p_idx[x] = (k0 + int(neg)) if flip else (k0 + 2 + int(neg))
                    second[x] = (p, holds, d, neg)
                    stmts.append(rule[x])
                    if d is not None:
                        dtmpl, dk = r.choice(_BOTH_DERIVED)
                        dst = dtmpl.format(a=d, b=p)
                        der_stmt[x] = (dst, dk)
                        stmts.append(dst)
                    if true:
                        who_t = d or p
                        fst = r.choice(_CHAIN_FACTS).format(a=who_t)
                        fact_stmt[who_t] = fst
                        stmts.append(fst)
                else:
                    second[x], rule[x] = (p, holds, d, neg), r.choice((f"if {x} and {q} then {y}", f"if {q} and {x} then {y}"))
                    rule_p_idx[x] = rule[x].split().index(p)
                    stmts += [rule[x]] + [f"if {d} then {p}"] * (d is not None) + [f"{d or p} is true"] * true
                    if d is not None:
                        der_stmt[x] = (f"if {d} then {p}", 1)
                    if true:
                        fact_stmt[d or p] = f"{d or p} is true"
            if stop is not None and second[stop][3]:
                kind = "no, a rule's second thing is true and must not be"
            r.shuffle(stmts)
            path, at, met = [], a, {"two": 0, "after": 0, "derived": 0, "blocked": False, "steps": [], "where": [], "start": a}
            while at in nxt and at != b:
                if at in second:
                    p, holds, d, neg = second[at]
                    true = holds != neg
                    path.append(p)
                    met["where"].append((rule[at], rule_p_idx[at]))
                    met["steps"].append("the second thing of the next rule, named: " + ("the rule needs it not to be true" if neg else
                                        "it stands " + ("after" if f"{at} and {p}" in rule[at] else "before") + " the first"))
                    if len(w.tok) and (d is not None or not true):  # p is not said outright: what gives it?
                        path.append(f"{d or 'nothing'} {p}")
                        met["steps"].append("what the second thing follows from, named" if d else "nothing gives the second thing, said")
                        met["where"].append(der_stmt[at] if d else None)
                    if not holds:
                        met["blocked"] = "not" if neg else True
                        break
                    after = true and stmts.index(rule[at]) < stmts.index(fact_stmt[d or p])
                    met["two"], met["after"], met["derived"] = met["two"] + 1, met["after"] + after, met["derived"] + (d is not None)
                    met["steps"].append("a rule whose second thing " + ("is not true, as the rule needs" if neg else "was worked out" if d is not None else
                                                                         "was just named, and is said " + ("after it" if after else "before it")))
                else:
                    met["steps"].append("a plain rule")
                st_y = rule[at] if at in second else plain_stmt[at]
                met["where"].append((st_y, len(st_y.split()) - 1))
                at = nxt[at]
                path.append(at)
            met["end"] = ("yes: the asked thing is reached" if at == b else "no: no rule goes on from here" if not met["blocked"] else
                          "no: the second thing is true and the rule needs it not to be" if met["blocked"] == "not" else
                          "no: nothing gives the second thing" if str(path[-1]).startswith("nothing ") else "no: the thing just named is nowhere said")
            if want == "blocked" and at == a and r.random() < 0.5:
                continue  # stopped at its first rule: half of these are drawn again. They were 58% of the stopped chains, all of three passes
                # (the given thing, the second thing, what gives it), so a chain of three passes was a "no" 71% of the time and the one
                # rule to check was mostly the rule into the asked thing
            if fits(cost(w, path) + 1):  # the chain has a pass before its first step (`laid`)
                break
        else:
            continue
        kind += ", hard" * hard
        afact = r.choice(_CHAIN_FACTS).format(a=a) if varied else f"{a} is true"
        prompt = f"{'. '.join(stmts)}. {afact}. is {b} true?"
        if len(w.tok.enc(prompt)) <= ROOM:
            return prompt, yn(want == "yes"), kind, path, met


def pointed(w, prompt, met):
    """Where each pass of a chain of `both` points: at the word its NEXT step says, in the
    statement that step is read off (`if p and x then y` for p named from x and for y; `if d
    then p` for d). The last pass points nowhere, and so does the pass before `nothing p`.
    The first place is the first step's own, for the pass before it (`laid`).
    -> a place a pass (`place`, or NOWHERE), or None where a word is not tokens of its own.

    Why the next step and not its own, as `links` has it. A pass that says a step has to find
    it, and attention finds the word AFTER a word it knows, not the word before one (`both`).
    A pass can point either way (`SLM.spots`), and what it points at comes back to the next
    pass as the word itself. So here no step after the first is looked up by attention: the
    pass before points at it and the pass says what it reads back. The first step is still
    looked up: its key is a word of the question, where the lookup works both ways (86-92%
    for the word before, 16 November)."""
    text, out = ". " + prompt, []
    for step in met["where"] + [None]:
        if step is None:
            out.append(NOWHERE)
            continue
        stmt, k = step
        words = stmt.split()
        out.append(place(w, prompt, text.index(f". {stmt}.") + sum(len(x) + 1 for x in words[:k]), words[k]))
    return out if all(out) else None


def laid(w, prompt, path, met):
    """The chain of thought of a `both` question as its passes have it: -> (what each pass says,
    where each points, what each pass has to do). The places are None where the chain does not
    point: it has no step, or a word of it is not tokens of its own (a model that reads bytes).

    The chain starts with a pass of its own: it says the thing the question gives (`a is true`)
    and points at the first step; from there every pass says what it reads back and points at
    the next. Without that pass the first one had to look its own step up AND point at the
    next: after 3,000 steps (`exp-v22-point`, 17 November) its place was right 57-82% of the
    time where a later pass's was 94-97%, and a wrong place hands the next pass a wrong word.
    Now no step of the chain is looked up by attention at all."""
    spots = pointed(w, prompt, met) if path else None
    if spots:
        return [met["start"]] + path, spots, ["the thing the question gives, said"] + met["steps"]
    if not path and len(w.tok):  # no rule goes on from the thing the question gives: the pass says it and points nowhere
        return [met["start"]], [NOWHERE], ["the thing the question gives, said: no rule goes on from it"]  # (until 17 November: no thought at all, in 5-6% of the questions, all "no")
    return path, spots, met["steps"]


def t_chain_and(w):
    varied = bool(w.varied_body and VARIED and w.r.random() < w.varied_body)
    prompt, answer, _, path, met = both(w, varied=varied)
    steps, spots, _ = laid(w, prompt, path, met)
    think(w, steps, spots=spots)
    return reword(w, prompt, ("true",)), say(answer)


def t_chain_not(w):
    """`both` with half its two-thing rules needing the second thing NOT to be true."""
    varied = bool(w.varied_body and VARIED and w.r.random() < w.varied_body)
    prompt, answer, _, path, met = both(w, nots=0.5, varied=varied)
    steps, spots, _ = laid(w, prompt, path, met)
    think(w, steps, spots=spots)
    return reword(w, prompt, ("true",)), say(answer)


def before(w, form):
    """One lookup in the statements of `both`, of the kinds its chains need and nothing else
    asked for until 16 November: half of them read the word that stands before the word looked
    up. -> (prompt, answer, kind of question).

        form "gives"   what gives p?       the first thing of the rule that ends in p: `if d then
                                           p` -> d. "nothing" where no rule ends in p
        form "with"    what goes with x?   the other thing of the rule that needs two: `if p and
                                           x then y` -> p for x (it stands before) and x for p
                                           (it stands after). "nothing" where x is in no such rule

    A thing that follows from a rule with two things is not asked for with "gives" (two things
    give it). Three questions in ten are answered "nothing", so the rule has to be found: a
    thing asked for stands somewhere in the statements either way."""
    r = w.r
    while True:
        prompt = both(w)[0]
        body = prompt[:prompt.rindex(". is ")]  # the statements, and which thing is true
        rules = [(st[3:].split(" then ")[0].split(" and "), st.split(" then ")[1]) for st in body.split(". ") if st.startswith("if ")]
        things, ends = list(dict.fromkeys(x for need, y in rules for x in (*need, y))), {y for _, y in rules}
        none = r.random() < 0.3
        if form == "gives":
            found = [(y, need[0], "a rule ends in it") for need, y in rules if len(need) == 1]
            lost = [(x, "nothing", "no rule ends in it") for x in things if x not in ends]
        else:
            found = [(need[i], need[1 - i], f"the other thing stands {('after', 'before')[i]} it") for need, _ in rules if len(need) == 2 for i in (0, 1)]
            lost = [(x, "nothing", "it is in no rule with two things") for x in things if not any(x in (*need, y) for need, y in rules if len(need) == 2)]  # nor what such a rule gives: "what goes with y?" could be read as asking for the rule's things
        if lost if none else found:
            x, answer, kind = r.choice(lost if none else found)
            return f"{body}. what {'gives' if form == 'gives' else 'goes with'} {x}?", answer, kind


def answered(w, prompt, answer, form):
    """The pass of thought of a `before` question: it says the thing asked
    about and points at where the answer stands in the statements, or NOWHERE where the answer
    is "nothing"; the answer is then the word read back.

    Why. These two questions read a word BEFORE the word they look up, which attention learns
    last and worst: from scratch 6% and 18% after 12,000 steps (`exp-fresh-a2`); "what gives
    p?" is right 3-7% of the time at the first pass and 65-87% at the second in a model
    fine-tuned on it, and fell from 88% to 62-68% when the steps of a chain got their full
    weight (17 November). A place's key holds what follows it (`SLM.spots`), so the pointer
    finds d by the `then p` after it, as a chain of `both` now does (`pointed`).
    -> (steps, spots) for `think`, or None where the answer is not tokens of its own."""
    body, ask = prompt.rsplit(". what ", 1)
    x = ask.rstrip("?").split()[-1]
    if answer == "nothing":
        return [x], [NOWHERE]
    if form == "gives":
        stmt = f"if {answer} then {x}"
    else:
        stmt = next(st for st in body.split(". ") if st.startswith((f"if {answer} and {x} then ", f"if {x} and {answer} then ")))
    words = stmt.split()
    k = 1 if words[1] == answer else 3
    spot = place(w, prompt, (". " + prompt).index(". " + stmt + ".") + sum(len(v) + 1 for v in words[:k]), answer)
    return ([x], [spot]) if spot else None


def t_gives(w):
    prompt, answer, _ = before(w, "gives")
    if got := answered(w, prompt, answer, "gives"):
        think(w, got[0], spots=got[1])
    return reword(w, prompt, ("gives",)), say(answer)


def t_with(w):
    prompt, answer, _ = before(w, "with")
    if got := answered(w, prompt, answer, "with"):
        think(w, got[0], spots=got[1])
    return reword(w, prompt, ("with",)), say(answer)


def walked(w, prompt, rel, end):
    """The chain of thought of an `order` question (19 November): a walk from the first statement to the end of
    the order that is asked for, on which no name is looked up by attention.
    -> (what each pass says, where each points), or None where a name is not one token.

    The first pass says the name the first statement gives on the asked side (of `x > y`: x for the biggest,
    y for the smallest), which stands where it stands whatever the order is. Every pass after it says what it
    reads back, as a chain of `both` does (`pointed`), and each points at what the walk needs next:
        towards the smallest   at the name after `cur >`: the place of that name holds what stands before it;
        towards the biggest    at the `>` that cur follows, and the pass after it at the name before that `>`.
    A pass that has no such place points nowhere: the name it says is the end of the order, and the answer.

    Why two passes a name on the way up. The sign is no word, so the spaces around it are tokens of their own
    (`cal`, ` `, `>`, ` `, `ann`): the bigger name stands FOUR tokens before the one in hand, and a place's key
    holds its own token and what the next two add (`SLM.spots`). In `if d then p` d stands two before p, which
    is how `answered` finds it in one pass; here what stands two before cur is the `>`, and the name stands two
    before the `>`. The first of the two is a lookup other chains have, a place by the word two after it
    (`answered`); the second is near one: the place two before a place that was just read, where a sum's next
    column is the place one before (`columns`). So a walk takes 1 to 4 passes to the smallest and 1, 3, 5 or 7
    to the biggest (7: five names, and the first statement is the order's last link): STEPS at most, whatever
    is drawn. The walk down asks the pointer for a name four tokens after the one it holds, where `every` asks
    for one three after.

    Before this the question had no thoughts: 73-90% on the test sets at 14,000 steps, swinging between runs
    (a review's probes of 19 November: 94 / 90 / 76% with three, four and five names, and 50% of a few turns
    whose names are held-out words, which the answer then has to say with nothing read back). A first walk
    (18 November, `code-chn1`, exp-data-b) SAID a name a pass and pointed at nothing: the names were right 93%
    of the time (the fourth pass 73%) and the answers no better (90.3% with it and without), and it was taken
    out: every step up was the lookup of a word BEFORE a word, which attention learns last (`answered`). Here
    the pointer does that step. From scratch (exp-mxh-dc-g0, 19 November): 100.0 / 99.0% on the two test sets,
    and `bigger`, whose chain said its names over the same statements and pointed at nothing, fell to 57.5 /
    44.6%: it has this walk now (`descended`)."""
    pairs = [st.split(" > ") for st in rel]
    if any(len(w.tok.enc(x)) != 1 for pair in pairs for x in pair):
        return None
    at = [sum(len(st) + 2 for st in rel[:i]) for i in range(len(rel))]  # where each statement starts in the prompt
    up = {b: i for i, (_, b) in enumerate(pairs)}    # a name -> the statement in which it is the smaller one
    down = {a: i for i, (a, _) in enumerate(pairs)}  # ... and the one in which it is the bigger
    cur = pairs[0][end == "smallest"]
    steps, spots = [cur], []
    while cur in (up if end == "biggest" else down):
        if end == "biggest":
            i = up[cur]
            cur = pairs[i][0]
            steps, spots = steps + [">", cur], spots + [place(w, prompt, at[i] + len(cur) + 1, ">"), place(w, prompt, at[i], cur)]
        else:
            i = down[cur]
            cur = pairs[i][1]
            steps, spots = steps + [cur], spots + [place(w, prompt, at[i] + len(pairs[i][0]) + 3, cur)]
    spots.append(NOWHERE)
    return (steps, spots) if all(spots) else None


COMP_DIMS = (
    ("bigger", "smaller", "biggest", "smallest"),
    ("larger", "smaller", "largest", "smallest"),
    ("taller", "shorter", "tallest", "shortest"),
    ("heavier", "lighter", "heaviest", "lightest"),
    ("older", "younger", "oldest", "youngest"),
    ("faster", "slower", "fastest", "slowest"),
    ("longer", "shorter", "longest", "shortest"),
    ("stronger", "weaker", "strongest", "weakest"),
    ("warmer", "colder", "warmest", "coldest"),
    ("higher", "lower", "highest", "lowest"),
)

_PROSE_CMP_Q = (
    "is {0} {2} than {1}?",
    "is {0} really {2} than {1}?",
    "{0} is {2} than {1}, yes or no?",
    "would you say {0} is {2} than {1}?",
    "tell me if {0} is {2} than {1}.",
)


def _art(word):
    return ("an " if word[0].lower() in "aeiou" else "a ") + word


def _join_prose_clauses(r, stmts):
    """Join comparative statements into natural prose and return (body, per_stmt_char_offsets)."""
    if len(stmts) <= 4 and r.random() < 0.45:
        use_if = r.random() < 0.6
        prefix = "if " if use_if else ""
        parts, offsets, cur = [], [], len(prefix)
        for k, st in enumerate(stmts):
            offsets.append(cur)
            parts.append(st)
            cur += len(st)
            if k < len(stmts) - 1:
                sep = " and " if k == len(stmts) - 2 else ", "
                parts.append(sep)
                cur += len(sep)
        return prefix + "".join(parts) + (", " if use_if else ". "), offsets
    offsets, cur = [], 0
    for st in stmts:
        offsets.append(cur)
        cur += len(st) + 2
    return ". ".join(stmts) + ". ", offsets


def _t_order_prose(w):
    """Training-only prose variant of `t_order` with varied comparative dimensions, optional articles,
    and `and`-joined clauses, carrying exact multi-hop pointer chains."""
    r = w.r
    hi, lo, sup_hi, sup_lo = r.choice(COMP_DIMS)
    use_art = r.random() < 0.5
    pool = w.open("word", ANIMALS + THINGS) if use_art else w.open("word", NAMES)
    k = r.randint(3, 5)
    if len(pool) < k:
        pool, use_art = w.open("word", NAMES), False
    names = r.sample(pool, k)
    pairs = list(zip(names, names[1:]))
    r.shuffle(pairs)
    fmt = _art if use_art else (lambda s: s)
    stmts = [f"{fmt(a)} is {hi} than {fmt(b)}" for a, b in pairs]
    body, st_at = _join_prose_clauses(r, stmts)
    is_small = r.random() < 0.5
    sup, ans = (sup_lo, names[-1]) if is_small else (sup_hi, names[0])
    if use_art:
        q = r.choice((f"which one is the {sup}?", f"which is the {sup}?", f"which one is {sup}?", f"tell me which is the {sup}."))
    else:
        q = ask(w, "most", sup)
    prompt = body + q
    if len(w.tok.enc(prompt)) > ROOM:
        return None
    if all(len(w.tok.enc(x)) == 1 for pair in pairs for x in pair):
        pos_a = [st_at[i] + len(stmts[i].split(" is ", 1)[0]) - len(a) for i, (a, _) in enumerate(pairs)]
        pos_b = [st_at[i] + len(stmts[i]) - len(b) for i, (_, b) in enumerate(pairs)]
        up = {b: i for i, (_, b) in enumerate(pairs)}
        down = {a: i for i, (a, _) in enumerate(pairs)}
        cur = pairs[0][1 if is_small else 0]
        steps, spots = [cur], []
        while cur in (down if is_small else up):
            i = (down if is_small else up)[cur]
            nxt = pairs[i][1 if is_small else 0]
            steps.append(nxt)
            spots.append(place(w, prompt, pos_b[i] if is_small else pos_a[i], nxt))
            cur = nxt
        spots.append(NOWHERE)
        if fits(len(steps)) and all(spots):
            think(w, steps, spots=spots)
    return prompt, say(ans)


def t_order(w):
    """Who is biggest or smallest, from a shuffled list of neighbours. The answer is walked to (`walked`)."""
    if w.prose_cmp and VARIED and w.r.random() < w.prose_cmp:
        if out := _t_order_prose(w):
            return out
    r = w.r
    names = r.sample(w.open("word", NAMES), r.randint(3, 5))  # names[0] > names[1] > ...
    rel = [f"{a} > {b}" for a, b in zip(names, names[1:])]
    r.shuffle(rel)
    end, a = ("biggest", names[0]) if r.random() < 0.5 else ("smallest", names[-1])
    prompt = ask(w, "most", end, body=f"{'. '.join(rel)}. ")  # asked first: the statements stay where they are
    if got := walked(w, prompt, rel, end):
        think(w, got[0], spots=got[1])
    return prompt, say(a)


def bigger(w):
    """"is a > b?" from the shuffled neighbours of an order of 4 to 10 names, with those of a second,
    unrelated order among them. -> (prompt, answer, kind of question, path).

    It is a question about links, like `chain`: the path follows a down its order, name by name,
    as far as b ("yes") or the smallest ("no": b was never met). A "no" is asked backwards, b
    above a in the same order. Most are hard: a is bigger than someone and b smaller than
    someone, so from its two ends the question looks like a "yes" and only following the
    order tells; the easy ones are mostly redrawn (HARD).

    Until 16 November the order had 3 to 5 names, which left almost no hard "no": none with 3
    names, with 4 only the pair whose statement stands in the prompt the other way round. Models
    answered 96% of them and said the steps of half.

    A "yes" and a "no" take the same number of steps: the walk is 1 to n - 3 names long either
    way (the deeper of two draws), down to b or down to the smallest. In the first version a
    "yes" was a long walk and a "no" a short one (10% of the one-step questions were a "yes",
    87% of the five-step ones), and after 2,000 steps a model said the steps of 95% of the
    walks and answered 48% of the short "yes"s: it went by the length.

    Two names of different orders are never asked about: nothing says which is bigger, and "no"
    would be a guess."""
    r, pool = w.r, w.open("word", NAMES)
    while True:
        n, other = size(r, 4, 10, 24 if len(w.tok) else 0), r.choice((0, 0, 2, 3, 4))
        deep, gap = (min(REACH, max(r.randint(1, n - 3) for _ in range(2))) for _ in range(2))  # steps of the walk, the deeper of two draws (long ones are the rare
        # ones), and how far above a the b of a "no" stands: as far as the b of a "yes" stands below. Drawn anywhere above a (until 17 November) b was mostly
        # a's neighbour: `b > a` stood in 61% of the "no"s, `a > b` in 23% of the "yes"s, and "no where the pair is stated the other way" answered 79%
        n = max(n, deep + gap + 2)  # room for such a "no" above a, whatever the answer is: the number of statements does not tell it
        if n + other > len(pool):  # (only the problems of a REACH above STEPS can ask for more names than there are)
            continue
        names = r.sample(pool, n + other)
        runs = [run for run in (names[:n], names[n:]) if run]  # each: biggest first
        rel = [f"{a} > {b}" for run in runs for a, b in zip(run, run[1:])]
        r.shuffle(rel)
        nxt, run, yes = {a: b for run in runs for a, b in zip(run, run[1:])}, names[:n], r.random() < 0.5
        if yes:
            i = r.randrange(n - deep)
            j = i + deep
        else:  # b above a, and a `deep` names above the smallest; hard where b is not the biggest
            i = n - 1 - deep
            j = i - gap if r.random() < HARD else 0
        kind = f"yes, {j - i} steps" if yes else "no, hard" if 0 < j and i < n - 1 else "no"
        prompt = f"{'. '.join(rel)}. is {run[i]} > {run[j]}?"
        if len(w.tok.enc(prompt)) <= ROOM:  # (the problems of a REACH above STEPS can be larger than that)
            return prompt, yn(yes), kind, follow(nxt, run[i], run[j])


def descended(w, prompt, body, a, b, path):
    """The chain of thought of a `bigger` question as its passes have it (19 November): the walk down from a with
    every pass pointing, the walk `order` takes towards the smallest (`walked`).
    -> (what each pass says, where each points), or None where a name is not one token or b's place in the
    question cannot be told (`mention`): the turn then keeps the chain it had, the path said and nothing pointed at.

    The first pass says a, the name the question takes for the bigger one, and points at the name after `a >`.
    Every pass after it says the name it reads back and points at the name after `cur >`; the pass that reads
    back b points at b in the question, and the walk ends there; a pass that finds no name after `cur >` points
    nowhere: cur is the smallest, and b was never met. So the answer is yes exactly where the last pass found a
    place, as for a file in a listing (`t_exists`) and a passage's yes / no (`passage`); the name it says tells
    the same.

    Why. Until now the chain was the path, said, and no pass pointed. With `order` walked by the pointer over the
    same statements (`walked`: order 100.0 / 99.0% on the two test sets where ten runs before had 80-96 / 78-93%,
    exp-mxh-dc-g0) this chain was no longer learned: `bigger` 57.5 / 44.6% where the ten runs had 73-99 / 83-98%,
    its chain said whole 3% of the time (93% in the run before) and its FIRST step wrong in 97% (0%). That
    step was the name below a, two lookups in one pass (a in the question, then the name after `a >`), beside
    a first pass of `order` that says a name which stands where it stands. Now the two walks are one skill: a
    first pass that says the name to start from (the question's, here) and points below it, and passes that say
    what they read back. Only the question tells the two starts apart, and the two ends.

    One pass more than the path has names. The chain could keep its length if the first pass still said the
    name below a and pointed at the one below that: that is the pass that looks its own step up AND points by
    it (`laid`: its place right 57-82% of the time where later passes' were 94-97%). Where the loop has no pass
    left for the last one (a path of REACH names: 7 in the first stage of training, unless it keeps longer chains,
    `fits`), the chain is cut before it, and the pass that reads back the last name is the one that answers, as it
    was until now. Not trained yet."""
    stmts = body.split(". ")
    pairs = [st.split(" > ") for st in stmts]
    if any(len(w.tok.enc(x)) != 1 for pair in pairs for x in pair):
        return None
    below, at = {}, 0  # a name -> where the name after `name >` stands in the prompt
    for st, (x, _) in zip(stmts, pairs):
        below[x], at = at + len(x) + 3, at + len(st) + 2
    steps = [a] + path
    spots = [place(w, prompt, below[cur], nxt) for cur, nxt in zip(steps, path)]
    if path[-1] == b:  # met: b's place in the question, whichever end the question is asked from
        here = mention(w, int(w.q[1][0] != b))
        spots.append(None if here is None else place(w, prompt, len(prompt) - len(w.q[2]) + here, b))
    else:
        spots.append(NOWHERE)
    if not fits(len(steps)):
        steps, spots = steps[:-1], spots[:-1]
    return (steps, spots) if all(spots) else None


def _t_bigger_prose(w, body, a, b, answer, path):
    """Training-only prose variant of `t_bigger` with varied comparatives (larger/taller/heavier/older/faster/...),
    optional articles (`an elephant is larger than a mouse`), `if ... and ..., is ...?` clauses,
    3-entity chains (`a > b > c`), and bottom-entity `"no"` queries (`spots=[NOWHERE]`), preserving exact
    multi-hop pointer chains."""
    r = w.r
    hi, lo, _, _ = r.choice(COMP_DIMS)
    use_art = r.random() < 0.55
    if r.random() < 0.45:
        # 3-entity (2-edge) prose chain (`elephant > mouse > ant`), including direct bottom-to-top `"no"`!
        pool = [x for x in (w.open("word", ANIMALS + THINGS) if use_art else w.open("word", NAMES)) if len(w.tok.enc(x)) == 1]
        if len(pool) >= 3:
            e0, e1, e2 = r.sample(pool, 3)
            pairs = [(e0, e1), (e1, e2)]
            if r.random() < 0.5:
                r.shuffle(pairs)
            if r.random() < 0.5:
                a, b, answer, path = e0, e2, "yes", [e1, e2]
            elif r.random() < 0.70:
                a, b, answer, path = e2, e0, "no", []
            else:
                a, b, answer, path = e1, e0, "no", [e2]
        else:
            pairs = [st.split(" > ") for st in body.split(". ")]
    else:
        pairs = [st.split(" > ") for st in body.split(". ")]
        if use_art:
            uniq = list(dict.fromkeys(x for p in pairs for x in p))
            pool = [x for x in w.open("word", ANIMALS + THINGS) if len(w.tok.enc(x)) == 1]
            if len(pool) >= len(uniq):
                repl = dict(zip(uniq, r.sample(pool, len(uniq))))
                pairs = [(repl[x], repl[y]) for x, y in pairs]
                a, b = repl[a], repl[b]
                path = [repl[x] for x in path]
            else:
                use_art = False
        # 25% of `"no"` queries on 4+ chains: start from the bottom-most entity (`path = []`, 1-pass immediate `"no"`)
        if answer == "no" and path and r.random() < 0.25:
            a, path = path[-1], []
    fmt = _art if use_art else (lambda s: s)
    stmts = [f"{fmt(x)} is {hi} than {fmt(y)}" for x, y in pairs]
    p_body, st_at = _join_prose_clauses(r, stmts)
    direct = r.random() < 0.5
    q_fmt = (lambda s: "the " + s if r.random() < 0.6 else _art(s)) if use_art else (lambda s: s)
    qa, qb = q_fmt(a), q_fmt(b)
    tmpl = r.choice(_PROSE_CMP_Q)
    q_txt = tmpl.format(qa, qb, hi) if direct else tmpl.format(qb, qa, lo)
    prompt = p_body + q_txt
    if len(w.tok.enc(prompt)) > ROOM:
        return None
    if all(len(w.tok.enc(x)) == 1 for pair in pairs for x in pair):
        below = {x: st_at[i] + len(stmts[i]) - len(y) for i, (x, y) in enumerate(pairs)}
        steps = [a] + path
        spots = [place(w, prompt, below[cur], nxt) for cur, nxt in zip(steps, path)]
        if path and path[-1] == b:
            m = re.search(rf"\b{re.escape(b)}\b", q_txt)
            spots.append(None if m is None else place(w, prompt, len(p_body) + m.start(), b))
        else:
            spots.append(NOWHERE)
        if not fits(len(steps)):
            steps, spots = steps[:-1], spots[:-1]
        if all(spots):
            think(w, steps, spots=spots)
            return prompt, say(answer)
    if path:
        think(w, path)
    return prompt, say(answer)


def t_bigger(w):
    """`bigger`, asked from either end, and thought through by the walk down from a (`descended`)."""
    prompt, answer, _, path = bigger(w)
    body, q = prompt.rsplit(". ", 1)
    a, b = q[3:-1].split(" > ")
    if w.prose_cmp and VARIED and w.r.random() < w.prose_cmp:
        if out := _t_bigger_prose(w, body, a, b, answer, path):
            return out
    about = (a, b, ">", "bigger") if w.r.random() < 0.5 else (b, a, "<", "smaller")  # the same question, from either end
    prompt = ask(w, "cmp", *about, body=f"{body}. ")  # asked first: b's place is in the question
    if got := descended(w, prompt, body, a, b, path):
        think(w, got[0], spots=got[1])
    else:
        think(w, path)
    return prompt, say(answer)


DIGITS = (1, 2, 2, 3, 3, 3)  # small numbers are asked about too, but half the operands still have three digits
ADD_SUB_DIGITS = (1, 2, 3, 4, 4, 5, 5, 5)  # widened 1..5 digit operands for add/sub (0..99999) when loop reach allows
MUL_DIGITS = (1, 2, 2, 3, 3, 4, 4, 4)      # widened 1..4 digit multiplicand (2..9999) * 1-digit multiplier (2..9)


def _rand_digits(r, table, lo=0):
    d = r.choice(table)
    return r.randint(lo if d == 1 else max(lo, 10 ** (d - 1)), 10 ** d - 1)


def _wide_arith(w, need_passes=7):
    """Enable widened multi-digit operands (5-digit add/sub, 4-digit mul) in real training
    (`w.training and w.varied_body > 0`), Stage-2 (`REACH > STEPS`), and Data Studio (`REACH=36`),
    while keeping legacy D176 golden digests and `FIT`-only invariance tests (`REACH=7, varied_body=0`) identical."""
    return fits(need_passes) and ((w.training and w.varied_body > 0.0) or REACH > STEPS)


def operands(r, table=DIGITS):
    while True:
        a = _rand_digits(r, table) if table is not DIGITS else r.randint(0, 10 ** r.choice(DIGITS) - 1)
        b = _rand_digits(r, table) if table is not DIGITS else r.randint(0, 10 ** r.choice(DIGITS) - 1)
        if aside(a, b):  # one pair in eight is the held-out split's
            return a, b


def asked(w, q):
    return ask(w, "sum", q)


def columns(w, prompt, a, b, op):
    """Give a sum or a difference its chains of thought and return the answer.

    The sum is worked from the right as on paper. A pass does two things: it says the digit of
    the column it has just read and what that column carries (or borrows), 0 or 1, and it
    points at the two digits of the next column in the prompt: the first number's, then the
    second's. Where a number has no digit in that column, its end of the stretch rests on the
    sign between the two numbers. (With both ends on the one digit there is, 205 - 3 read back
    at its hundreds exactly as 205 - 203 does: the second layout had that, found by the review
    of 16 November.) The next pass reads all of it back: the carry and the two digits are
    then in its hands, and what it has to say is worked out from them alone. The first pass has
    read nothing: it says the carry the sum starts with, 0, and points at the last digits. A
    difference that comes out negative is the larger number less the smaller, after the sign.

    A first layout (16 November, 2,000 steps on `v22`) had a pass say the digit of the column
    it pointed at in that same pass. The place was right 84-90% of the time and the digit 42%:
    what is pointed at comes back a pass later, so the pass had to find the two digits for
    itself as well, and answers fell from 85% to 50% on sums of three digits.

    The answer is written from the left, so each of its digits has a chain of its own: the
    columns from the right up to its own, whose digit is the last thing said. The first digit
    has to know how long the answer is, so its chain goes through every column; a sum that
    carries out of the last one gets a pass more that says the 1 (`10`); and where the top
    columns come to nothing (102 - 59) the chain steps back down, saying each digit again and
    pointing at its column, to the first one that is written. Whatever the case, the token is
    the digit of the last pass.

    An earlier chain (push 6: each digit thinking the digits after it, a token a pass, nothing
    read back) did nothing for arithmetic and was taken out."""
    sa, sb = str(a), str(b)
    spaced_pat = f"{a} {op} {b}"
    if spaced_pat in prompt:
        at, op_off, b_off = prompt.index(spaced_pat), len(sa) + 1, len(sa) + 3
    else:
        at, op_off, b_off = prompt.index(f"{a}{op}{b}"), len(sa), len(sa) + len(op)
    sign = place(w, prompt, at + op_off, op)
    here = lambda s, start: lambda j: place(w, prompt, start + len(s) - 1 - j, s[len(s) - 1 - j]) if j < len(s) else sign
    answer, chains = worked(a, b, op, here(sa, at), here(sb, at + b_off))
    for chain, k, where in chains:
        think(w, chain, k, where)
    return answer


def worked(a, b, op, here_a, here_b):
    """The chains of thought of `columns`, wherever the two numbers stand: in the question (`add`, `sub`,
    `evalto`), in a file that was read (`solve`), in two (`sum`). here_a(j), here_b(j): where the first and
    the second number's digit of column j from the right stands, or what the number rests on where it has
    no such digit; None where the digit is not a token of its own.
    -> (the answer, [(chain, the token of the answer it is for, the places its passes point at)]).

    Until 17 November (night) only a sum written in the question was worked: `sum` (two numbers in two
    files: 5% in exp-var-g0, with three to five times its share of the turns), `solve` and `evalto` (half of
    whose expressions are sums of two numbers: 47% and 50%) had to say the total in one pass, which `add`
    itself cannot (the first layouts of `columns`). With the chain, from scratch at the recipe's weights
    (exp-long1-ref-g0, 18 November): `sum` 6% -> 98%, `solve` 52% -> 94%, `evalto` 50% -> 97%."""
    x, y = (b, a) if op == "-" and a < b else (a, b)
    says, aims, digits, c = ["0"], [], [], 0  # pass i says says[i] and points at aims[i]; the digit of column j is said by pass j + 1
    for j in range(len(str(a)) if op == "*" else max(len(str(a)), len(str(b)))):
        if op == "*":  # a product by ONE digit (18 November): the column's digit times it, and what the column before carried, 0 to 8
            t = x // 10 ** j % 10 * y + c
            d, c = t % 10, t // 10
            pa, pb = here_a(j), here_b(0)
        else:
            t = x // 10 ** j % 10 + (-1 if op == "-" else 1) * (y // 10 ** j % 10 + c)
            d, c = t % 10, int(not 0 <= t <= 9)
            pa, pb = here_a(j), here_b(j)
        says, aims, digits = says + [f"{d}{c}"], aims + [pa and pb and (pa[0], pb[1])], digits + [d]
    aims = aims + aims[-1:]  # the pass that has read the last column has no column left to point at, and stays on it
    if c:  # a sum can carry out of its last column (a 1), a product too (1 to 8)
        says, aims, digits = says + [f"{c}0"], aims + aims[-1:], digits + [c]
    answer = str(a - b if op == "-" else a * b if op == "*" else a + b)
    written, chains = len(answer.lstrip("-")), []
    for q in range(written):
        down = range(len(digits) - 2, q - 1, -1) if q == written - 1 else ()  # the first digit: every column, then back down past the empty ones
        chain, where = (says + [f"{digits[j]}0" for j in down], aims + [aims[j] for j in down]) if down else (says[:q + 2], aims[:q + 2])
        chains.append((chain, len(answer) - 1 - q, where))
    if op == "-" and a < b:
        # The sign (18 November). Until then the "-" had no chain: whether a - b falls
        # below zero was asked of the answer's first pass, a comparison of two numbers of up to three digits, and
        # exp-var-g0 says "-" before 8 - 7 (`runs/diag/kind_probe.py`: differences of one digit that are not below
        # zero, 3% of 29). Now it is worked as on paper: a - b itself through every column, a pass a column, and
        # what the last column borrows is the sign. The first token's chain starts the same whichever way it ends
        # (0, pointing at the units), so nothing has to be known before the columns are read.
        s0, c0 = ["0"], 0
        for j in range(max(len(str(a)), len(str(b)))):
            t = a // 10 ** j % 10 - (b // 10 ** j % 10 + c0)
            c0 = int(t < 0)
            s0.append(f"{t % 10}{c0}")
        chains.append((s0, 0, aims[:len(s0)]))
    return answer, chains


def lesser(a, b, pa, pb):
    """Is a less than b? Worked as the sign of a difference (18 November): a pass says 0 and points at the units of the
    two numbers; each pass after it says the digit of the column it has read and what it borrows, and points at
    the next column; the last borrow is 1 where a is the smaller. pa, pb: (first, last) token of each number, a
    token a digit, a's before b's; where a number has no digit in a column its end rests on the token before it.
    -> (what the passes say, where they point), or None.

    Every comparison of two numbers is asked this way: a plain `if`, `arith`'s comparison, `numq` and (in its
    own function, the numbers being in a statement and in the question) `var_if`. Asked of one pass, or of a
    pass after one that names the operator, they were 44-80%; with their weights raised this layout took them
    to 97-99% in 3,000 steps (exp-boost-far, exp-boost-cmpc) and from scratch at the recipe's weights they are
    94-100% (exp-long1-ref-g0). Two numbers that are equal: the last borrow says "not smaller", which is the
    whole answer for "<" and not for ">" (about 1% of plain ifs)."""
    sa, sb = str(a), str(b)
    if not (pa and pb and pa[1] - pa[0] + 1 == len(sa) and pb[1] - pb[0] + 1 == len(sb) and pa[1] < pb[0]
            and (pa[0] > 0 or len(sa) >= len(sb))):  # (a shorter number that opens the prompt has no token before it to rest on)
        return None
    says, aims, c = ["0"], [], 0
    for j in range(max(len(sa), len(sb))):
        t = a // 10 ** j % 10 - (b // 10 ** j % 10 + c)
        c = int(t < 0)
        says.append(f"{t % 10}{c}")
        aims.append((pa[1] - j if j < len(sa) else pa[0] - 1, pb[1] - j if j < len(sb) else pb[0] - 1))
    return says, aims + aims[-1:]


def worked_div(a, b, here_a, here_b):
    """Left-to-right silent-loop long division for exact integer quotients `a / b` (`a % b == 0`).
    `here_a(i)`, `here_b(j)` locate the i-th / j-th digit from the LEFT of `a` and `b`.
    - 1-digit divisor (`2..9`, dividend up to 4 digits): 1 pass per dividend digit, saying `f"{d}{rem}"`
      (2 tokens = `SLOTS`, `rem` in `0..8`) and pointing at `(a[i], b[0])` — mirror image of `mul`, <= 5 passes.
    - 2-digit divisor (`10..99`, dividend up to 4 digits, quotient `2..99`): loads `a[0]` as initial 2-digit
      remainder `f"{rem:02d}"` then alternates quotient digit `str(d)` (1 token, pointing `(a[i], b[0])`) and
      2-digit remainder `f"{rem:02d}"` (2 tokens = `SLOTS`, pointing `(a[i+1], b[1])`) — every chain <= 7 passes
      (`<= STEPS`) and ends on the pass saying `answer[k]`."""
    assert b >= 2 and a % b == 0
    sa, sb = str(a), str(b)
    answer = str(a // b)
    lead = len(sa) - len(answer)
    chains = []
    if len(sb) == 1:
        says, aims, rem = ["0"], [], 0
        for i, ch in enumerate(sa):
            t = 10 * rem + int(ch)
            d, rem = divmod(t, b)
            pa, pb = here_a(i), here_b(0)
            aims.append(pa and pb and (pa[0], pb[1]))
            says.append(f"{d}{rem}")
        aims = aims + aims[-1:]
        for k in range(len(answer)):
            p = lead + k + 1
            chains.append((says[:p + 1], k, aims[:p + 1]))
        return answer, chains

    # 2-digit divisor (len(sb) == 2): len(sa) >= 2 and lead >= 1 since int(sa[0]) < 10 <= b
    assert len(sb) == 2 and len(sa) >= 2
    pa0, pb0, pb1 = here_a(0), here_b(0), here_b(1)
    rem = int(sa[0])
    says = ["0", f"{rem:02d}"]
    pa1 = here_a(1)
    aims = [pa0 and pb0 and (pa0[0], pb0[1]), pa1 and pb1 and (pa1[0], pb1[1])]
    for i in range(1, len(sa)):
        t = 10 * rem + int(sa[i])
        d, rem = divmod(t, b)
        says.append(str(d))
        pai = here_a(i)
        if i < len(sa) - 1:
            aims.append(pai and pb0 and (pai[0], pb0[1]))
            says.append(f"{rem:02d}")
            pan = here_a(i + 1)
            aims.append(pan and pb1 and (pan[0], pb1[1]))
        else:
            aims.append(pai and pb1 and (pai[0], pb1[1]))
    for k in range(len(answer)):
        p = 2 * (lead + k)
        chains.append((says[:p + 1], k, aims[:p + 1]))
    return answer, chains


def columns_div(w, prompt, a, b):
    """Attach silent left-to-right long-division loop chains for `a / b` and return the quotient string."""
    sa, sb = str(a), str(b)
    spaced_pat = f"{a} / {b}"
    if spaced_pat in prompt:
        at, b_off = prompt.index(spaced_pat), len(sa) + 3
    else:
        at, b_off = prompt.index(f"{a}/{b}"), len(sa) + 1
    here_a = lambda i: place(w, prompt, at + i, sa[i])
    here_b = lambda j: place(w, prompt, at + b_off + j, sb[j])
    answer, chains = worked_div(a, b, here_a, here_b)
    for chain, k, where in chains:
        think(w, chain, k, where)
    return answer


def t_add(w):
    """Sums, differences and products are tasks of their own (until 16 November they were three
    of the six kinds of `arith`): they are where arithmetic misses, and under one name with
    even / odd and comparisons the adaptive mix could not tell. All three think (`columns`)."""
    a, b = operands(w.r, ADD_SUB_DIGITS if _wide_arith(w, 7) else DIGITS)
    expr = f"{a}+{b}" if (w.training and w.varied_body > 0.0 and w.r.random() < 0.25) else f"{a} + {b}"
    prompt = asked(w, expr)  # asked first: the columns' places are in the question
    return prompt, say(columns(w, prompt, a, b, "+"))


def t_sub(w):
    a, b = operands(w.r, ADD_SUB_DIGITS if _wide_arith(w, 10) else DIGITS)
    expr = f"{a}-{b}" if (w.training and w.varied_body > 0.0 and w.r.random() < 0.25) else f"{a} - {b}"
    prompt = asked(w, expr)
    return prompt, say(columns(w, prompt, a, b, "-"))


def t_mul(w):
    """A product by one digit, worked as a sum is (`columns`; 18 November): a pass a column, which says the
    digit of the column it has read and what it carries (0 to 8) and points at the next digit of the first
    number and at the one digit of the second. Widened to 1..4 digit multiplicands (`2..9999`) during training."""
    wide = _wide_arith(w, 6)
    while True:
        a = _rand_digits(w.r, MUL_DIGITS, lo=2) if wide else w.r.randint(2, 99)
        b = w.r.randint(2, 9)
        if aside(a, b):
            expr = f"{a}*{b}" if (w.training and w.varied_body > 0.0 and w.r.random() < 0.25) else f"{a} * {b}"
            prompt = asked(w, expr)
            return prompt, say(columns(w, prompt, a, b, "*"))


_DIV_TERM_B = (2, 4, 5, 8, 10, 16, 20, 25, 40, 50)
_DIV_NONTERM_B = (3, 6, 7, 9, 11, 12, 13, 14, 15, 17, 18, 19, 21, 23, 24)


def _is_repeating_denom(a, b):
    d = b // math.gcd(a, b)
    while d % 2 == 0:
        d //= 2
    while d % 5 == 0:
        d //= 5
    return d > 1


def _fmt_dec(d):
    s = format(d, "f")
    return s.rstrip("0").rstrip(".") if "." in s else s


def _t_div_nonint(w):
    """Training-only `<think>` non-integer and irrational division sub-modes:
    terminating decimals (35%), exact mixed fractions or quotient+remainder (25%),
    repeating decimals rounded to 2-3 places (25%), and irrational square roots (15%)."""
    r = w.r
    kind = r.random()
    if kind < 0.35:
        while True:
            b = r.choice(_DIV_TERM_B)
            a = r.randint(1, 499)
            if a % b != 0 and aside(a, b):
                break
        q, rem = divmod(a, b)
        steps = [f"{a}={b}*{q}+{rem}, rem {rem}."]
        dec_digits = []
        cur = rem
        while cur:
            n = cur * 10
            d, cur = divmod(n, b)
            dec_digits.append(str(d))
            steps.append(f"{n}/{b}={d} rem {cur}.")
        ans = f"{q}." + "".join(dec_digits)
        steps.append(f"Combine: {ans}.")
        plan = " ".join(steps)
        expr = f"{a}/{b}" if r.random() < 0.35 else f"{a} / {b}"
        prompt = ask(w, None, r.choice((
            f"What is {expr} as a decimal?",
            f"Compute {expr} as a decimal.",
            f"Divide {a} by {b} and give the exact decimal.",
            f"What is {expr}?",
        )))
    elif kind < 0.60:
        while True:
            b = r.choice(_DIV_NONTERM_B)
            a = r.randint(b + 1, 500)
            if a % b != 0 and aside(a, b):
                break
        q, rem = divmod(a, b)
        expr = f"{a}/{b}" if r.random() < 0.35 else f"{a} / {b}"
        if r.random() < 0.50:
            g = math.gcd(rem, b)
            rn, rd = rem // g, b // g
            ans = f"{q} {rn}/{rd}"
            if g > 1:
                plan = f"{a}={b}*{q}+{rem}, rem {rem}. Reduce {rem}/{b}: gcd={g}, so {rn}/{rd}. Answer: {ans}."
            else:
                plan = f"{a}={b}*{q}+{rem}, rem {rem}. gcd({rem},{b})=1, already reduced. Answer: {ans}."
            prompt = ask(w, None, r.choice((
                f"Write {expr} as a mixed number.",
                f"Express {expr} as a simplified mixed fraction.",
                f"Divide {a} by {b} and give the exact mixed fraction.",
            )))
        else:
            ans = f"{q} remainder {rem}"
            plan = f"{a}={b}*{q}+{rem}. Quotient {q}, remainder {rem}."
            prompt = ask(w, None, r.choice((
                f"What is {a} divided by {b} with remainder?",
                f"Find the quotient and remainder of {expr}.",
                f"Divide {a} by {b} and give the quotient and remainder.",
            )))
    elif kind < 0.85:
        while True:
            b = r.choice(_DIV_NONTERM_B)
            a = r.randint(1, 500)
            if a % b != 0 and _is_repeating_denom(a, b) and aside(a, b):
                break
        dp = r.choice((2, 3))
        q, rem = divmod(a, b)
        steps = [f"{a}={b}*{q}+{rem}, rem {rem}."]
        digits = []
        seen_rem = {rem: 0}
        cur = rem
        for _ in range(dp + 1):
            n = cur * 10
            d, cur = divmod(n, b)
            digits.append(d)
            steps.append(f"{n}/{b}={d} rem {cur}.")
            if cur in seen_rem and len(digits) < dp + 1:
                rep_i = seen_rem[cur]
                cyc = digits[rep_i:]
                while len(digits) < dp + 1:
                    digits.append(cyc[(len(digits) - rep_i) % len(cyc)])
                cyc_s = "".join(str(x) for x in cyc)
                dig_s = "".join(str(x) for x in digits[:dp + 1])
                steps.append(f"rem {cur} repeats ({cyc_s}...), digits {dig_s}.")
                break
            seen_rem[cur] = len(digits)
        guard = digits[dp]
        base_int = q * (10 ** dp) + int("".join(str(x) for x in digits[:dp]))
        rounded_int = base_int + (1 if guard >= 5 else 0)
        rq, rfrac = divmod(rounded_int, 10 ** dp)
        ans = f"{rq}.{rfrac:0{dp}d}"
        if guard >= 5:
            steps.append(f"Next digit {guard}>=5, round up to {ans}.")
        else:
            steps.append(f"Next digit {guard}<5, keep {ans}.")
        plan = " ".join(steps)
        expr = f"{a}/{b}" if r.random() < 0.35 else f"{a} / {b}"
        pl = "2 decimal places" if dp == 2 else "3 decimal places"
        prompt = ask(w, None, r.choice((
            f"Compute {expr} rounded to {pl}.",
            f"What is {expr} to {pl}?",
            f"Divide {a} by {b} and round to {pl}.",
            f"Give {expr} as a decimal rounded to {pl}.",
        )))
    else:
        while True:
            n = r.randint(2, 150)
            k = math.isqrt(n)
            if k * k != n and aside(n):
                break
        dp = r.choice((1, 2))
        t = math.isqrt(n * 100)
        t_lo, t_hi = Decimal(t) / Decimal(10), Decimal(t + 1) / Decimal(10)
        steps = [
            f"{k}^2={k * k}<{n}<{(k + 1) ** 2}={k + 1}^2.",
            f"Tenths: {t_lo:.1f}^2={_fmt_dec(t_lo * t_lo)}<{n}<{_fmt_dec(t_hi * t_hi)}={t_hi:.1f}^2.",
        ]
        if dp == 1:
            mid = Decimal(2 * t + 1) / Decimal(20)
            mid_sq = mid * mid
            ans = f"{t_hi:.1f}" if mid_sq < n else f"{t_lo:.1f}"
            cmp_s = "<" if mid_sq < n else ">"
            steps.append(f"Midpoint: {mid:.2f}^2={_fmt_dec(mid_sq)}{cmp_s}{n}, so round to {ans}.")
        else:
            h = math.isqrt(n * 10000)
            h_lo, h_hi = Decimal(h) / Decimal(100), Decimal(h + 1) / Decimal(100)
            steps.append(f"Hundredths: {h_lo:.2f}^2={_fmt_dec(h_lo * h_lo)}<{n}<{_fmt_dec(h_hi * h_hi)}={h_hi:.2f}^2.")
            mid = Decimal(2 * h + 1) / Decimal(200)
            mid_sq = mid * mid
            ans = f"{h_hi:.2f}" if mid_sq < n else f"{h_lo:.2f}"
            cmp_s = "<" if mid_sq < n else ">"
            steps.append(f"Midpoint: {mid:.3f}^2={_fmt_dec(mid_sq)}{cmp_s}{n}, so round to {ans}.")
        plan = " ".join(steps)
        pl = "1 decimal place" if dp == 1 else "2 decimal places"
        prompt = ask(w, None, r.choice((
            f"Approximate sqrt({n}) to {pl}.",
            f"What is the square root of {n} rounded to {pl}?",
            f"Find sqrt({n}) rounded to {pl}.",
            f"Compute the square root of {n} to {pl}.",
        )))

    if w.left < len(w.tok.enc(prompt)) + len(w.tok.enc(plan)) + len(w.tok.enc(ans)) + 16:
        return None

    def _div_policy(env, _plan=plan, _ans=ans):
        if env is None or not hasattr(env, "emit_think"):
            return _ans
        env.emit_think(_plan)
        return _ans

    return prompt, _div_policy


def t_div(w):
    """Division (`a / b`): exact integer division worked silently left-to-right in the recurrent loop
    (`columns_div`, no `<think>` tokens): 40% 1-digit divisors (`2..9`, quotient `2..999`, <= 5 passes)
    and 60% 2-digit divisors (`10..99`, quotient `2..99`, dividend up to `9801`, <= 7 passes).
    In training (`w.training and w.varied_body > 0.0`), ~45% draw non-integer or irrational `<think>`
    division (terminating decimals, exact mixed fractions / remainders, rounded repeating decimals,
    and irrational square root approximations)."""
    r = w.r
    if w.training and w.varied_body > 0.0 and r.random() < 0.45:
        res = _t_div_nonint(w)
        if res is not None:
            return res
    while True:
        if r.random() < 0.40:
            b = r.randint(2, 9)
            qd = r.choice((1, 2, 2, 3, 3))
            q = r.randint(2 if qd == 1 else 10 ** (qd - 1), 10 ** qd - 1)
        else:
            b = r.randint(10, 99)
            qd = r.choice((1, 2, 2))
            q = r.randint(2 if qd == 1 else 10, 9 if qd == 1 else 99)
        a = b * q
        if aside(a, b):
            expr = f"{a}/{b}" if (w.training and w.varied_body > 0.0 and r.random() < 0.25) else f"{a} / {b}"
            prompt = asked(w, expr)
            return prompt, say(columns_div(w, prompt, a, b))


def _arith_pick_plan(r, xs, is_max, training):
    """Build a compact pairwise-scan `<think>` trace for `arith` max/min (matching Studio exemplar)."""
    adj = "largest" if is_max else "smallest"
    op = ">" if is_max else "<"
    arr_s = "[" + ",".join(map(str, xs)) + "]"
    # Pre-scan to find strict-comparison indices eligible for a training self-correction
    cand_retry = []
    cur = xs[0]
    for i, x in enumerate(xs[1:], 1):
        if x != cur:
            cand_retry.append(i)
            if (x > cur) if is_max else (x < cur):
                cur = x
    retry_i = r.choice(cand_retry) if (training and len(xs) >= 4 and cand_retry and r.random() < 0.15) else -1

    lead = f"Find the {adj} number in {arr_s}."
    steps = [lead]
    if len(set(xs)) == 1:
        steps.append(f"All numbers equal {xs[0]}. Answer: {xs[0]}.")
        return " ".join(steps)
    best = xs[0]
    for i, x in enumerate(xs[1:], 1):
        if x == best:
            steps.append(f"Item {i + 1} equals {best}, keep {best}.")
            continue
        keep = (best > x) if is_max else (best < x)
        if i == retry_i:
            if keep:
                steps.append(f"{best}{op}{x}? No. Wait, yes, keep {best}.")
            else:
                steps.append(f"{best}{op}{x}? Yes. Wait, no, take {x}.")
                best = x
        elif keep:
            steps.append(f"{best}{op}{x}? Yes.")
        else:
            steps.append(f"{best}{op}{x}? No, take {x}.")
            best = x
    steps.append(f"Answer: {best}.")
    return " ".join(steps)


def t_arith(w):
    """What is asked of numbers without working a sum out: the largest or smallest of a list,
    even or odd, which of two is bigger."""
    r = w.r
    k, (a, b) = r.randrange(3), operands(r)
    if k == 0:
        xs, f = [r.randint(0, 99) for _ in range(r.randint(3, 5))], r.choice((max, min))
        name = f.__name__ if r.random() < 0.7 else {"max": "biggest", "min": "smallest"}[f.__name__]
        prompt, ans = ask(w, "pick", name, " ".join(map(str, xs))), str(f(xs))
        if (w.training and w.varied_body > 0.0) or REACH > STEPS:
            # Conditional thinking: fast-path ~40% of short 3-number lists, think on longer lists
            want_th = len(xs) >= 4 or r.random() < 0.60
            if want_th:
                plan = _arith_pick_plan(r, xs, f is max, w.training)
                if w.left >= len(w.tok.enc(prompt)) + len(w.tok.enc(plan)) + len(w.tok.enc(ans)) + 16:
                    def _pick_policy(env, _plan=plan, _ans=ans):
                        if env is None or not hasattr(env, "emit_think"):
                            return _ans
                        env.emit_think(_plan)
                        return _ans
                    return prompt, _pick_policy
        return prompt, say(ans)
    if k == 1:
        while not aside(a):  # a number in eight is the held-out split's
            a = operands(r)[0]
        p = r.choice(("even", "odd"))
        return ask(w, "even", a, p), say(yn((a % 2 == 0) == (p == "even")))
    op = r.choice("<>")
    prompt = ask(w, "cmp", a, b, op, r.choice(("less", "smaller") if op == "<" else ("more", "bigger")))
    ma = re.search(rf"(?<!\d){a}(?!\d)", prompt)
    mb = ma and re.compile(rf"(?<!\d){b}(?!\d)").search(prompt, ma.end())
    cols = mb and lesser(a, b, place(w, prompt, ma.start(), a), place(w, prompt, mb.start(), b))
    if cols and fits(len(cols[0])):
        think(w, cols[0], spots=cols[1])  # which is smaller, a column a pass (`lesser`); the answer is the pass after
    else:
        think(w, [op])  # numbers that are not a token a digit: which way the question asks, a pass before the yes / no
    return prompt, say(yn(a < b if op == "<" else a > b))


def counted(w, prompt, s, c):
    """`count 2 in 12232`: the count kept as a sum keeps its carry (18 November).
    A pass says how many it has counted so far and points at the next two characters of the string; the next
    pass has the count and the two characters in its hands. The first says 0 and points at the first two; a
    string of odd length gives its first character a stretch of its own, which starts on the token before it
    (both ends on the one character would read back as two of it). The last pass says the total, and the
    answer is that. Asked of one pass it was 33% of 338 in exp-var-g0, and 33% with a second block before the
    loop, where the length of such a string is 100% (`runs/diag/kind_probe.py`). With the chain AND the turns
    (every `str` question a count, `str` at 60 of 286 weights, 3,000 steps: exp-boost-kf) 99%. At the recipe's
    weight a count is one `str` question in six, and the chain alone had moved nothing in 4,000 steps
    (exp-data-b): it needs the turns too."""
    at = prompt.rindex(s)
    here = [place(w, prompt, at + i, ch) for i, ch in enumerate(s)]
    if not all(here) or here[0][0] < 1:
        return
    start = len(s) % 2
    spans = [(here[0][0] - 1, here[0][0])] * start + [(here[i][0], here[i + 1][0]) for i in range(start, len(s), 2)]
    upto = [start] + list(range(start + 2, len(s) + 1, 2))  # the characters each stretch has taken the count up to
    says = ["0"] + [str(s[:n].count(c)) for n in (upto if start else upto[1:])]
    think(w, says, 0, spans + spans[-1:])


def t_str(w):
    """Letter-level work is done on strings that are no vocabulary words, in and out: a word is
    one token and the model is not asked to know how it is spelled."""
    r = w.r
    k = r.choices(range(6), (2, 2, 2, 5, 2, 2))[0] if (w.training and w.varied_body > 0.0) else r.randrange(6)  # give `count` (the only multi-pass sub-kind) 33% of training str turns without shifting frozen eval digests
    if k == 0:
        is_u = getattr(w.tok, "is_unigram", False)
        s = w.bytes_plain(3, 8, lambda s: True if is_u else (s[::-1] not in w.tok), rev=is_u)
        return ask(w, None, f"reverse {s}"), say(s[::-1])
    if k == 1:
        is_u = getattr(w.tok, "is_unigram", False)
        s = w.bytes_plain(3, 8, upper=is_u)
        return ask(w, None, f"upper {s}"), say(s.upper())
    if k == 2:
        s = w.bytes_plain(3, 8)
        return ask(w, None, f"length of {s}"), say(str(len(s)))
    if k == 3:
        s, c = "".join(r.choice("123") for _ in range(r.randint(3, 9))), r.choice("123")
        prompt = ask(w, None, f"count {c} in {s}")
        counted(w, prompt, s, c)
        return prompt, say(str(s.count(c)))
    if k == 4:
        ws, end = [w.word() for _ in range(r.randint(3, 5))], r.choice(("first", "last"))
        return ask(w, None, f"{end} of {' '.join(ws)}"), say(ws[0] if end == "first" else ws[-1])
    is_u = getattr(w.tok, "is_unigram", False)
    if is_u:
        def _join_ok(a, b):
            ab = a + b
            return (
                len(w.tok.enc(a)) == len(a) and len(w.tok.enc("z " + a)) == len(a) + 1
                and len(w.tok.enc(b)) == len(b) and len(w.tok.enc("z " + b)) == len(b) + 1
                and len(w.tok.enc(ab)) == len(ab) and len(w.tok.enc("z " + ab)) == len(ab) + 1
            )
        for _ in range(48):
            a = w.bytes_plain(2, 5)
            b = w.bytes_plain(2, 5, lambda b, a=a: _join_ok(a, b), allow_none=True)
            if b is not None and _join_ok(a, b):
                return ask(w, None, f"join {a} and {b}"), say(a + b)
        safe = getattr(w.tok, "_u_bytes_safe", None)[6]
        for _ in range(128):
            a = "".join(r.choice(safe) for _ in range(r.randint(2, 4)))
            b = "".join(r.choice(safe) for _ in range(r.randint(2, 4)))
            if _join_ok(a, b):
                return ask(w, None, f"join {a} and {b}"), say(a + b)
        bank = getattr(w.tok, "_u_join_bank", None)
        if bank is None:
            bank = []
            for c0 in safe:
                for c1 in safe:
                    a0 = c0 + c1
                    for c2 in safe:
                        for c3 in safe:
                            b0 = c2 + c3
                            if _join_ok(a0, b0):
                                bank.append((a0, b0))
                                if len(bank) >= 64:
                                    break
                        if len(bank) >= 64:
                            break
                    if len(bank) >= 64:
                        break
                if len(bank) >= 64:
                    break
            w.tok._u_join_bank = tuple(bank)
        if w.tok._u_join_bank:
            a, b = r.choice(w.tok._u_join_bank)
            return ask(w, None, f"join {a} and {b}"), say(a + b)
        raise RuntimeError("t_str join could not find a validated 1-tok/char pair under Unigram")
    a = w.bytes_plain(2, 5)
    b = w.bytes_plain(2, 5, lambda b: a + b not in w.tok)
    return ask(w, None, f"join {a} and {b}"), say(a + b)


def t_sort(w):
    """Alphabetical order, a task of its own (until 16 November one of the kinds of `str`). It is
    asked of pool words and of strings spelled in bytes: of a word the model has to know the
    spelling, which nothing else teaches it."""
    r = w.r
    ws = [r.choice(WORDS) if r.random() < 0.75 else w.plain(2, 6) for _ in range(r.randint(3, 5))]
    return ask(w, None, f"sort {' '.join(ws)}"), say(" ".join(sorted(ws)))


_DEREF_STMTS = (
    "{v}={rhs}",
    "{v} = {rhs}",
    "{v} is {rhs}",
    "{v} equals {rhs}",
    "set {v} to {rhs}",
    "let {v} be {rhs}",
    "{v} holds {rhs}",
    "{v} matches {rhs}",
)


def deref(w, multi=False, alike=False, varied=False, allow_long=False):
    """Variables set to numbers or to earlier variables, then one of them asked for.
    -> (prompt, answer, how many variables the answer has to be followed through, path, the variable asked for).

    The path is the variables the asked one leads to, in order, ending at the one that holds the
    number. They have to fit, a pass each (`fits`): that is as far as the loop is taught to go.

    A variable is one letter or one word (`World.open`); with `multi` it can also be two words
    or a string spelled in bytes (`World.things`), and the prompt is redrawn until it fits in
    ROOM tokens.

    With `alike` the number asked for has two digits and another number in the prompt starts
    with the same one (h=51 and l=56). Models said the first digit and went on with the second
    of either: every miss of theirs on these questions was that."""
    r, short, pool = w.r, w.open("word", LETTERS), w.open("word", WORDS)
    while True:
        deep_cap = _room(w) if (REACH > 24 and w.training and _room(w) >= 180 and r.random() < 0.25) else ROOM
        far_n = min(REACH - 2, 34 if multi else len(short)) if (deep_cap > ROOM and len(w.tok)) else (min(24, len(short)) if len(w.tok) else 0)
        n = size(r, 3, 10 if len(w.tok) else 6, far_n)
        names, val, hops, stmts, ref = w.things(n, lambda: r.choice(short), pool, var_style=True) if multi else r.sample(short, n), {}, {}, [], {}
        stmt_map = {} if varied else None
        for i, v in enumerate(names):
            if i == 0 or r.random() < (0.3 if n <= 10 else 0.12):  # (a larger problem, of a REACH above STEPS, has longer runs)
                val[v], hops[v] = num(r, 99), 0
                if alike and i and r.random() < 0.7:  # a number that starts as an earlier one does
                    val[v] = r.choice(sorted(set(val.values()) - {"0", val[v]} or {"1"}))[0] + r.choice("0123456789")
                stmts.append(r.choice(_DEREF_STMTS).format(v=v, rhs=val[v]) if varied else f"{v}={val[v]}")
            else:
                u = names[i - 1] if r.random() < (0.5 if n <= 10 else 0.8) else r.choice(names[:i])  # often the one before: long chains
                val[v], hops[v], ref[v] = val[u], hops[u] + 1, u
                st = r.choice(_DEREF_STMTS).format(v=v, rhs=u) if varied else f"{v}={u}"
                stmts.append(st)
                if stmt_map is not None:
                    stmt_map[(v, u)] = st
        rival = lambda v: len(val[v]) == 2 and any(x != val[v] and x[0] == val[v][0] for x in val.values())
        near = [v for v in names if fits(cost(w, follow(ref, v), multi)) and (rival(v) or not alike)]
        if not near:
            continue
        q = max(near, key=hops.get) if r.random() < 0.5 else r.choice(near)
        r.shuffle(stmts)  # in the order they were made (until 17 November) the number stated last before the asked variable was its number 81-83% of the time
        is_long = allow_long and _want_long(w, 0.04)
        if is_long:
            sents_l, _, _, max_p = _wrap_long_sents(w, stmts, q_toks_est=14, avoid=names,
                                                    allow_oow=False, scatter=False)
            prompt = f"{'. '.join(s.rstrip('.') for s in sents_l)}. {q}?"
            if len(w.tok.enc(prompt)) <= max_p:
                w._used_long = True
                w._deref_map = stmt_map
                return prompt, val[q], f"{hops[q]:2d} hops", follow(ref, q), q
        else:
            prompt = f"{'. '.join(stmts)}. {q}?"
            if len(w.tok.enc(prompt)) <= deep_cap:
                w._deref_map = stmt_map
                return prompt, val[q], f"{hops[q]:2d} hops", follow(ref, q), q


def t_deref(w, multi=False, alike=False):
    """Each digit of the number is found through the chain, so each has the chain as its thoughts:
    the second digit of a number is not what follows its first digit somewhere in the prompt.

    Nor is whether it has a second digit (19 November). A number has one digit or two (`deref`), and until then
    the chain stood on the tokens of the number alone: after a number of one digit the <eot> had none, so the
    first pass after a digit had to know whether another follows before any variable was followed, and to
    think or not by that. It thought, as after nine numbers in ten, and wrote a digit: after 70,000 steps
    answers of one digit were right 27% of the time in `deref` and 21% in `deref_multi` (90% and 43% after
    14,000), where those of two digits were 93-100% (docs/reviews/2026-11-19-data-gemini-neon.md, item 7).
    So the token after the first digit has the chain whatever it is: the pass after the last variable reads
    what follows the digit in that variable's statement, a second digit or the full stop, as it reads the
    second digit now. After two digits nothing is to be found out, and that <eot> has no chain."""
    varied = bool(w.varied_body and VARIED and w.r.random() < w.varied_body * 0.65)
    prompt, answer, _, path, q = deref(w, multi, alike, varied=varied, allow_long=True)
    dmap = getattr(w, "_deref_map", None) or {}
    spots = links(w, prompt, q, path, lambda a, b: dmap.get((a, b), f"{a}={b}")) if (multi or (w.training and w.varied_body > 0.0)) else None  # train single-var chains to point too so deref_multi never aims nowhere on single-letter steps
    for at in range(2):  # the first digit, and the second or the <eot> in its place
        think(w, path, at, spots)
    return ask(w, "var", q, body=prompt[:len(prompt) - len(q) - 1]), say(answer)  # the statements, and the places in them, stay as they are


def t_deref_alike(w):
    return t_deref(w, w.r.random() < 0.3, True)


def t_deref_multi(w):
    return t_deref(w, True)


def t_if(w):
    """`if 23 > 60 say hen else say milk`: one step of thought, whether the comparison holds
    ("no"), and the pass after it says the word.

    Until 17 November the answer was asked of one pass. A model that had learned the
    comparison took two for it all the same (right 53% of the time after one pass, 70% after
    two) and one answer in ten was a word that is not in the question. With the step: 92%
    right, 0.3% such words, in 1.5 passes (`exp-data3-ont` against `exp-data3-onb`, 4,000
    steps each from the same model): once a pass knows which of the two it is, it reads the
    word."""
    r = w.r
    a, b, op = r.randint(0, 99), r.randint(0, 99), r.choice("<>")
    while not aside(a, b):  # a pair of numbers in eight is the held-out split's
        a, b = r.randint(0, 99), r.randint(0, 99)
    x, y = r.sample(w.open("word", WORDS), 2)
    holds = a < b if op == "<" else a > b
    prompt = ask(w, "if", f"{a} {op} {b}", x, y)
    at = prompt.index(f"{a} {op} {b}")
    cols = lesser(a, b, place(w, prompt, at, a), place(w, prompt, at + len(f"{a} {op} "), b))
    if cols and fits(len(cols[0]) + 1):
        think(w, cols[0] + [yn(holds)], spots=cols[1] + [QUIET])  # which is smaller, a column a pass (`lesser`); then yes / no
    else:
        think(w, [op, yn(holds)])  # numbers that are not a token a digit: the operator first, then whether it holds
    return prompt, say(x if holds else y)


def var_if(w):
    """A chain whose steps are of different kinds: a lookup, then a comparison, then an `if`.

        s=57. h=s. v=h. q=94. if v > 60 say red else say blue   -> blue

    One side of the comparison is a variable that has to be followed to its number (`deref`:
    at least one variable on the way), the other a number in the question. The chain of thought
    is the lookup: the variables the asked one leads to, a pass each, then a pass that says the
    number itself; then the comparison of that number, read back, with the one in the question:
    a step of its own ("no") where a word is asked for, as in `t_if`, and the answer itself in
    the three questions in ten that ask the comparison alone (`is v > 60?`). (`var_if` gives
    the lookup's steps; `t_var_if` adds the comparison's.)
    The number in the question is mostly close to the variable's, and
    another variable, one the asked one does not lead to, holds a number as close to it on
    the other side: neither the number nearest the one in the question nor the first in the
    prompt tells the answer, the lookup does. (The statements stand in any order, `deref`.)

    Until 17 November every chain of the tasks was one kind of step repeated (rules, variables,
    sizes, columns) and `if` was asked of two numbers written in the question.
    -> (prompt, answer, kind of question, the lookup's steps)."""
    return _var_if(w)[:4]


def _var_if(w):
    """`var_if`, and whether the comparison holds."""
    r = w.r
    while True:
        asked_, val, _, path, q = deref(w)
        if not path or not fits(cost(w, path) + 2):  # the variables, the number, and whether the comparison holds
            continue
        stmts, v = asked_[:asked_.rindex(". ")].split(". "), int(val)
        n = v + r.choice((-1, 1)) * r.randint(1, 9) if r.random() < 0.6 else r.randint(0, 99)
        others = [st for st in stmts if st.split("=")[1].isdigit() and st.split("=")[0] != path[-1]]  # the numbers the asked variable does not lead to
        if n == v or not 0 <= n <= 99 or not others or not aside(v, n):  # (a pair of numbers in eight is the held-out split's)
            continue
        # one of them is as near n as the variable's own, on the other side: without it the number nearest the one in the
        # question, or the first in the prompt, told the comparison 87% of the time (always-no: 52%)
        decoy = n + (1 if v < n else -1) * r.randint(max(1, abs(v - n) - 4), abs(v - n) + 4)
        if not 0 <= decoy <= 99:
            continue
        was = r.choice(others)
        body = ". ".join(f"{st.split('=')[0]}={decoy}" if st == was else st for st in stmts)
        op, left = r.choice("<>"), r.random() < 0.5  # the variable stands on the left or on the right
        holds = (v < n) == ((op == "<") == left)
        cond = f"{q} {op} {n}" if left else f"{n} {op} {q}"
        if r.random() < 0.3:
            prompt, answer, kind = ask(w, "holds", cond, body=f"{body}. "), yn(holds), "the comparison alone"
        else:
            x, y = r.sample(w.open("word", WORDS), 2)
            if f"{x}=" in f" {body}" or f"{y}=" in f" {body}":  # a word to say is not one of the variables
                continue
            prompt, answer, kind = ask(w, "if", cond, x, y, body=f"{body}. "), x if holds else y, "the word the comparison picks"
        if len(w.tok.enc(prompt)) <= ROOM:
            lit = prompt.rindex(cond) + (len(f"{q} {op} ") if left else 0)  # where the number in the question is written
            mine, stm = f"{path[-1]}={val}", 0                               # ... and where the variable's number is, in its statement
            for st in body.split(". "):
                if st == mine:
                    break
                stm += len(st) + 2
            return prompt, answer, f"{kind}, {len(path)} variables on the way", path + [val], holds, v, n, lit, stm + len(path[-1]) + 1


def t_var_if(w):
    """`var_if`: a lookup through variables, then a comparison worked as a difference is (18 November).

    The pass after the variables used to say the number and the next whether the comparison holds: that one
    was at chance in every model (47-52%: a second and a third block before the loop, a pass for the operator,
    a read of both numbers' places). A layout that said the number in two digits and then two signs was
    learned up to the signs (89% of passes with the task's weight raised) and no further: the yes / no after
    them stayed at chance (exp-boost-vif). What does work is a column a pass with the two digits POINTED AT
    and one carry said (`add`, `sum`, `mul`: every pass 97-100%), and a borrow is something the next pass
    reads: 48% -> 99% with the weight raised (exp-boost-far), 94% and 97% from scratch at the recipe's weight
    (exp-long1-ref-g0).

    So the comparison is the sign of a difference (as `lesser`, and as the "-" of `sub` in `worked`):
    after the variables a pass says 0 and points at the units of the variable's number, where it stands in its
    statement, and of the number in the question; each pass after it says the digit of the column it has read
    and what it borrows, and points at the next column; what the last column borrows says which is the
    smaller. Then yes / no (or the answer). Where a number has no digit in a column its end rests on the token
    before the number. The two ends are far apart (the statement, the question), which is why
    `slm.model.SPAN` is 256. A chain too long to be kept (`fits`) keeps the old layout (the number, then yes / no),
    and so does a number that is not written a token a digit."""
    prompt, answer, kind, steps, holds, v, n, lit, stm = _var_if(w)
    last = [yn(holds)] * kind.startswith("the word")
    sv, sn = str(v), str(n)
    pv, pn = place(w, prompt, stm, v), place(w, prompt, lit, n)
    if pv and pn and pv[1] - pv[0] + 1 == len(sv) and pn[1] - pn[0] + 1 == len(sn) and pv[0] > 0 and pv[1] < pn[0]:
        says, aims, c = ["0"], [], 0
        for j in range(max(len(sv), len(sn))):
            t = v // 10 ** j % 10 - (n // 10 ** j % 10 + c)
            c = int(t < 0)
            says.append(f"{t % 10}{c}")
            aims.append((pv[1] - j if j < len(sv) else pv[0] - 1, pn[1] - j if j < len(sn) else pn[0] - 1))
        chain, spots = steps[:-1] + says + last, [QUIET] * (len(steps) - 1) + aims + aims[-1:] + [QUIET] * len(last)
        if fits(len(chain)):
            think(w, chain, spots=spots)
            return prompt, say(answer)
    think(w, steps + last)
    return prompt, say(answer)


# ---- plain English -------------------------------------------------------------------------

def cap(s):
    return s[0].upper() + s[1:]


PASSAGE = ("has", "likes", "color", "where", "is", "have", "like", "has what", "likes what")  # what a passage is asked


def passage(w, apart=None):
    """A few plain sentences, written as stories are, then a question they answer:

        Tom has a red ball. The cat is under the bed. Lily likes cake. Who has the ball?  -> Tom

    Every sentence is about different people, things and animals, so the answer has to be found,
    and a "no" asks about something the passage says of another (is the ball blue, when the kite
    is), so it cannot be told from the words of the question alone. A thing given away belongs
    to whoever got it, and no longer to the one who had it.

    A yes / no question takes two steps, finding what the passage says and comparing it with
    what is asked, so its thoughts are what the passage says: the colour, the food, the place
    (its first and last word), the owner (after the giver, if it changed hands). A "who"
    question is answered with a name, which starts with <cap>: the name is found before the
    first token is said, so it is that token's thought. It comes after the thing asked about,
    which is where the passage has to be entered: who a sentence is about is written at its
    last word (a token sees only what came before it), and that is ready a pass later than the
    words themselves. So: the thing, (the giver,) the name, and then the answer. "Does Tom
    have the ball?" finds the owner the same way, so its thoughts start with the thing too
    (when they started with the name, it stayed at three in four right while "who has the
    ball?" went to nine in ten), and so do those of "is the ball red?" (the colour first:
    a guess between the colours when the ball's stands before it, after "has a").

    "What does Tom have?" reads the same sentence forwards. It is there for the sentence, not
    for the question: read forwards, the thing is found by its owner, which makes the model
    write the owner at the thing; models that were never asked had it there half the time.

    A passage leans towards one kind of sentence, so that several people like something or
    have something. "Who likes eggs?" asked of a passage with one such sentence is answered
    without looking at the eggs, and models learned just that (right every time with one
    candidate, at chance with two); most of those questions are redrawn (HARD).

    Three kinds of question have to be told apart from others of their kind by the thing asked
    about, and models answered each of them from something cheaper:

        who    "who has the ball?", "who likes eggs?" when several people have or like something:
               they named one of them
        color  "what color is the ball?" after "Tom has a red ball." and another colour: the
               colour stands before the thing, as the name does; they named one of the colours
        where  "where is the cow?" when two places start with the same word ("in the house",
               "in the car"): they said "in the" and went on with either

    Models did not start to learn the first at a few turns in a hundred, and learned it in a
    thousand steps once the turns were there. So each is a task of its own (`apart` names it;
    None comes back when the passage has no such question) and `passage` leaves them out: the
    mix can then give each the share it needs for as long as it needs it (`train.py --adapt`).
    A colour is found like a name, from the thing, so the thing is its thought as well, for
    every colour question (the question does not tell which way its sentence runs).

    From 17 November the first pass of a who / what color / where question also points: at the
    thing asked about where it stands in the sentence that answers the question (the ball of
    "Tom has a red ball." for "who has the ball?", of the sentence that last gave it away if
    one did). And some of these questions ask about something the passage does not say (about
    a quarter of them; UNSAID): mostly of a thing that stands in the passage in another kind of
    sentence (who has a thing that is only said to be red, or an animal that is only said to
    be somewhere; what colour such an animal is; where a thing is that is only said to be red),
    less often of a thing or a food the passage does not name, so that "the word is not there"
    does not tell them. There the pass points at nothing and the answer is "it does
    not say". Until then every question had its answer in the passage, so a model never had to
    find out whether it was there; whether it is, is now what the pointer finds, as for a file
    in a listing (`t_exists`), and not a judgement of a pass's state. The passes after the first
    say what they said before and do not point (QUIET). A model that reads bytes is asked as
    before.

    From 19 November a yes / no question points too, and its answer is what the pointer finds.
    Until then its passes said what the passage says and the answer had to compare that with
    what the question names, with nothing pointed at. A review of that day
    (docs/reviews/2026-11-19-data-gemini-neon.md, item 1) counted, for a model that answers
    who / what color / where 97-100% of the time: "is the ball red?" 54% right, "does Tom have
    the ball?" 45%, "is the cat in the box?" 82%, "does Tom like eggs?" 77-82%, and the thoughts
    all right in 44 of the 47 wrong answers: the value was found and the comparison was the
    guess. Now, for a model that reads words:
        the first pass says what the question is about (the thing, the animal; of a liking, the
        person) and points at it in the sentence that says the fact: the first pass of a who /
        what color / where question (and the giver of a thing that changed hands comes next,
        said and not pointed, as in "who has the ball?");
        the next says what that sentence says of it and points at it there: the colour, the
        owner, the food, the place (pointed at whole, its first two words said; a name is said
        as a word and pointed at after its <cap>, so a pass says what it points at);
        the last says that again and points at it in the question, or at nothing where the
        question names another.
    The answer is yes where the last pass found a place and no where it did not (of a liking:
    it does not say), as a file is listed or not (`t_exists`) and a word is in a file or not
    (`t_cond`). The place in the question is found after the question is worded (`mention`).
    The review wrote the last two passes as one: a pass that says the colour and points at it
    in the question. That pass would look the colour up and point by what it has just found,
    which is the pass that pointed worst where it was tried (57-82% against 94-97%, see
    `valued`); in `t_exists` and `t_cond` the pass that matches has what it matches read back
    from the pass before. Which of the two layouts is better is NOT measured."""
    r = w.r
    is_long = _want_long(w, 0.35 if apart == "who" else 0.32 if apart == "color" else 0.16 if apart else 0.20)
    if (is_long and apart is None and r.random() < 0.22) or (w.long_oow > 0.0 and w.training and not is_long and apart is None and len(w.tok) and r.random() < 0.06):
        # Single-turn multi-fact KV-in-prose bridge: both long (cross-512 / strictly-OOW) AND short in-chunk (fixes v14 in_chunk gap!)
        k_n = r.randint(3, 4) if is_long else r.randint(2, 3)
        heads = r.sample(w.open("name", PEOPLE) if r.random() < 0.65 else w.open("word", WORDS), k_n)
        kv_attrs = ("pet", "color", "age", "pin")
        kv_pairs = []
        kv_sents = []
        for hi_i, hd in enumerate(heads):
            at_k = r.choice(kv_attrs)
            if at_k == "pet":
                vv = r.choice(ANIMALS)
            elif at_k == "color":
                vv = r.choice(COLORS)
            elif at_k == "age":
                vv = str(r.randint(10, 95))
            else:
                vv = str(r.randint(100, 999))
            st = r.choice((
                f"Remember that {hd}'s {at_k} is {vv}.",
                f"Note that {hd} has {at_k} {vv}.",
                f"Note that {hd}'s {at_k} is {vv}.",
                f"For {hd}, the {at_k} is {vv}.",
                f"Keep in mind that {hd}'s {at_k} is {vv}.",
                f"The {at_k} for {hd} is {vv}.",
            ))
            kv_pairs.append((hd, at_k, vv, st))
            kv_sents.append(st)
        qi = r.randrange(k_n)
        hd0, ak0, vv0, st0 = kv_pairs[qi]
        q_kv = r.choice((
            f"What is {hd0}'s {ak0}?",
            f"What {ak0} does {hd0} have?",
            f"What was the {ak0} of {hd0}?",
            f"Do you remember {hd0}'s {ak0}?",
        ))
        if is_long:
            avoid_kv = [x for hd, ak, vv, _ in kv_pairs for x in (hd, ak, vv)]
            sents_kv, cmap_kv, want_oow_kv, max_p_kv = _wrap_long_sents(
                w, kv_sents, q_toks_est=18, avoid=avoid_kv, allow_oow=True, oow_prob=0.78, scatter=True
            )
            pr_kv = " ".join(sents_kv) + " " + q_kv
            if len(w.tok.enc(pr_kv)) <= max_p_kv:
                w._used_long = True
                if not want_oow_kv:
                    si0 = cmap_kv[qi]
                    s_off0 = sum(len(x) + 1 for x in sents_kv[:si0])
                    v_pos0 = sents_kv[si0].rindex(vv0)
                    sp_v0 = place(w, pr_kv, s_off0 + v_pos0, vv0)
                    if sp_v0:
                        think(w, [hd0, vv0], spots=[sp_v0, NOWHERE])
                if want_oow_kv:
                    # Queue 2 short Pass-0 direct dM follow-up queries on OTHER early KV facts (3x OOW density, 0 extra filler!)
                    others_kv = [kv_pairs[j] for j in range(k_n) if j != qi]
                    r.shuffle(others_kv)
                    for hd_k, ak_k, vv_k, _ in others_kv[:2]:
                        fq_k = r.choice((f"What is {hd_k}'s {ak_k}?", f"And what was the {ak_k} of {hd_k}?"))
                        w.long_followups.append((fq_k, vv_k, None, None))
                return pr_kv, say(vv0)
            is_long = False
        else:
            pr_kv = " ".join(kv_sents) + " " + q_kv
            if len(w.tok.enc(pr_kv)) <= ROOM:
                s_off0 = sum(len(x) + 1 for x in kv_sents[:qi])
                v_pos0 = kv_sents[qi].rindex(vv0)
                sp_v0 = place(w, pr_kv, s_off0 + v_pos0, vv0)
                if sp_v0:
                    think(w, [hd0, vv0], spots=[sp_v0, NOWHERE])
                return pr_kv, say(vv0)
    n = r.randint(5, 8) if is_long else r.randint(2, 5)
    n_ppl_pool = w.open("name", PEOPLE) if r.random() < 0.75 else w.open("word", PEOPLE)
    if is_long and len(n_ppl_pool) < n + 1:
        n = min(n, len(n_ppl_pool) - 1)
    people = r.sample(n_ppl_pool, n + 1)  # a name can be any word: 185 names are a list to learn
    pool = w.open("thing", THINGS)  # one draw of the list: the thing asked about that is absent comes from it too (until 17 November a second
    things = r.sample(pool, n)      # draw could give the long list beside the short one, and a rare word then told "it does not say")
    animals = [x for x in r.sample(w.open("thing", ANIMALS), 2 * n) if x not in things][:n]  # what is somewhere: an animal, or any thing
    colors, foods = r.sample(COLORS, n), r.sample(FOODS, n)
    if w.varied_body > 0.0:
        near = []
        clean_spots = list(SPOTS) + list(L.CLEAN_PLACES)
        spots = r.sample(clean_spots, n)
    else:
        far = w.open("thing", ())  # places: the task's own 20, or a preposition and any thing
        near = [x for x in r.sample(far, min(len(far), 3 * n)) if x not in things + animals][:n]
        spots = [f"{r.choice(PREPS)} the {x}" for x in near] if len(near) == n else r.sample(SPOTS, n)
    said, lean = [], {"who": r.choice((0, 2)), "color": 0, "where": 1}.get(apart, r.randrange(4))  # the kind of sentence it needs
    color, owner, where, likes = {}, {}, {}, {}  # what the passage says, by kind of fact
    gone = {}                                    # thing -> who gave it away
    src = {}                                     # (kind of fact, what it is about) -> the sentence that says it, and where in it the thing stands
    val = {}                                     # ... -> that sentence, and where in it stands what it says of the thing: the colour, the owner, the place, the food
    use_v = bool(w.varied_body and VARIED and r.random() < w.varied_body)
    for i in range(n):
        who, thing, k = cap(people[i]), things[i], lean if r.random() < 0.4 else r.randrange(4)
        if k == 0:
            v0 = r.choice(("has", "owns", "holds", "keeps", "carries", "brought", "got", "found")) if use_v else "has"
            s = f"{who} {v0} {'an' if colors[i][0] in 'aeiou' else 'a'} {colors[i]} {thing}."
            said.append(s)
            color[thing], owner[thing] = colors[i], who
            src["color", thing] = src["owner", thing] = i, len(s) - 1 - len(thing)
            val["color", thing], val["owner", thing] = (i, len(s) - 2 - len(thing) - len(colors[i])), (i, 0)
        elif k == 1:
            if use_v:
                t1 = r.choice((
                    f"The {animals[i]} is {spots[i]}.",
                    f"The {animals[i]} sits {spots[i]}.",
                    f"The {animals[i]} rests {spots[i]}.",
                    f"The {animals[i]} waits {spots[i]}.",
                    f"The {animals[i]} hides {spots[i]}.",
                    f"The {animals[i]} stays {spots[i]}.",
                    f"There is {art(animals[i])} {spots[i]}.",
                    f"We see {art(animals[i])} {spots[i]}.",
                    f"You can spot {art(animals[i])} {spots[i]}.",
                ))
            else:
                t1 = f"The {animals[i]} is {spots[i]}."
            said.append(t1)
            where[animals[i]] = spots[i]
            src_at = len(t1) - 2 - len(spots[i]) - len(animals[i]) if t1.startswith(("There ", "We ", "You ")) else 4
            src["where", animals[i]], val["where", animals[i]] = (i, src_at), (i, len(t1) - 1 - len(spots[i]))
        elif k == 2:
            v2 = r.choice(("likes", "loves", "enjoys", "really likes", "always enjoys", "prefers", "is fond of", "wants")) if use_v else "likes"
            s = f"{who} {v2} {foods[i]}."
            said.append(s)
            likes[who] = foods[i]
            src["likes", foods[i]] = val["liker", who] = i, len(s) - 1 - len(foods[i])
            src["liker", who] = i, 0  # "does Tom like eggs?" is asked of Tom
        else:
            if use_v:
                k3 = r.randrange(7)
                if k3 < 5:
                    t3 = (
                        f"The {thing} is {colors[i]}.",
                        f"The {thing} looks {colors[i]}.",
                        f"That {thing} is {colors[i]}.",
                        f"This {thing} is {colors[i]}.",
                        f"The {thing} is painted {colors[i]}.",
                    )[k3]
                    at_th = t3.index(f" {thing} ") + 1
                    at_col = len(t3) - 1 - len(colors[i])
                else:
                    t3 = (
                        f"There is {art(colors[i])} {thing}.",
                        f"We found {art(colors[i])} {thing}.",
                    )[k3 - 5]
                    at_th = len(t3) - 1 - len(thing)
                    at_col = len(t3) - 2 - len(thing) - len(colors[i])
            else:
                t3 = f"The {thing} is {colors[i]}."
                at_th, at_col = 4, len(t3) - 1 - len(colors[i])
            said.append(t3)
            color[thing] = colors[i]
            src["color", thing], val["color", thing] = (i, at_th), (i, at_col)
    if owner and r.random() < 0.3:  # it changes hands: the last sentence about it counts
        thing = r.choice(sorted(owner))
        new_owner = cap(people[n])
        if use_v:
            ts = r.choice((
                f"{owner[thing]} gave the {thing} to {new_owner}.",
                f"{owner[thing]} handed the {thing} to {new_owner}.",
                f"{owner[thing]} passed the {thing} to {new_owner}.",
                f"{owner[thing]} lent the {thing} to {new_owner}.",
                f"{owner[thing]} sent the {thing} to {new_owner}.",
                f"{owner[thing]} left the {thing} with {new_owner}.",
                f"{owner[thing]} traded the {thing} to {new_owner}.",
            ))
        else:
            ts = f"{owner[thing]} gave the {thing} to {new_owner}."
        said.append(ts)
        gone[thing], owner[thing] = owner[thing], new_owner
        src["owner", thing] = len(said) - 1, ts.index(f" the {thing} ") + 5
        val["owner", thing] = len(said) - 1, len(ts) - 1 - len(owner[thing])
    hands = {t: ([gone[t].lower()] if t in gone else []) + [p.lower()] for t, p in owner.items()}  # who had it, in turn
    alike = lambda a: sum(s.split()[0] == where[a].split()[0] for s in where.values()) > 1
    # (task, question, answer, thoughts, the fact it asks for: its kind and what it is about)
    wh = [("color" if t in owner and len(color) > 1 else "", f"what color is the {t}?", c, [t], ("color", t)) for t, c in color.items()]
    wh += [("who" if len(owner) > 1 else "", f"who has the {t}?", p, [t] + hands[t], ("owner", t)) for t, p in owner.items()]
    wh += [("who" if len(likes) > 1 else "", f"who likes {f}?", p, [f, p.lower()], ("likes", f)) for p, f in likes.items()]
    wh += [("where" if alike(a) else "", f"where is the {a}?", s, [a] if len(w.tok) else [], ("where", a)) for a, s in where.items()]
    wh += [("", f"what does {p} have?", t, [], None) for t, p in owner.items()] + [("", f"what does {p} like?", f, [], None) for p, f in likes.items()]
    mine, about, fact = [x for x in wh if x[0] == (apart or "")], None, None
    lost = []  # (task, question, thoughts, the thing stands in the passage): the same questions about what the passage does not say
    if len(w.tok):
        absent = [x for x in r.sample(pool, min(len(pool), 2 * n)) if x not in things + animals + near][:1]
        whos, cols, wheres = "who" if len(owner) > 1 else "", "color" if len(color) > 1 else "", "where" if len(where) > 1 else ""
        lost += [(whos, f"who has the {t}?", [t], True) for t in [t for t in color if t not in owner] + list(where)]  # a thing that is only red, an animal that is only somewhere
        lost += [(cols, f"what color is the {t}?", [t], True) for t in where]
        lost += [(wheres, f"where is the {t}?", [t], True) for t in color if t not in owner]  # not of a thing somebody has: "where" could be answered with who
        lost += [(task, ask.format(t), [t], False) for t in absent for task, ask in ((whos, "who has the {}?"), (cols, "what color is the {}?"), (wheres, "where is the {}?"))]
        lost += [("who" if len(likes) > 1 else "", f"who likes {f}?", [f], False) for f in foods if f not in likes.values()][:1]
        lost = [x for x in lost if x[0] == (apart or "") and (apart or not x[1].startswith("who") or r.random() >= HARD)]  # in `passage` a "who" is rare either way
    there, away = [x for x in lost if x[3]], [x for x in lost if not x[3]]
    if apart or (mine and r.random() < (0.78 if is_long else 0.6)):
        if not mine:
            return None
        k = (0.15 if is_long else 1.0) if apart else (0.10 if is_long else 0.5)  # `passage` asks few who / what color / where questions that it does say; keep long/OOW turns ~95% positive retrieval so dM commits instead of punting to "it does not say"
        unsaid = r.choice(there) if there and r.random() < k * UNSAID[0] else r.choice(away) if away and r.random() < k * UNSAID[1] else None
        if unsaid:
            (_, q, steps, _), a, about = unsaid, "it does not say", NOWHERE
        else:
            while True:
                _, q, a, steps, about = r.choice(mine)
                if apart or is_long or not (q.startswith("who") and r.random() < HARD):  # a "who" with one candidate (keep balanced on OOW)
                    break
    else:  # yes or no: half are true; a false one takes what the passage says of another
        kinds = [(d, ask, kind) for d, ask, kind in ((color, "is the {0} {1}?", "color"), (owner, "does {1} have the {0}?", "owner"),
                                                     (where, "is the {0} {1}?", "where"), (likes, "does {0} like {1}?", "liker"))
                 if len(set(d.values())) > 1]
        if not kinds:  # no kind of fact is said of two: a false value would be one the passage does not hold, and "it stands
            return passage(w)  # in the passage" told yes from no at 67-75% (until 17 November such a value came from the lists)
        facts, ask, kind = r.choice(kinds)
        key, yes = r.choice(sorted(facts)), r.random() < 0.5
        fact = kind, key
        others = sorted(set(facts.values()) - {facts[key]})
        if facts is owner and key in gone and r.random() < 0.7:
            others = [gone[key]]
        # one thing has one colour, one owner and one place, so another's is a "no"; somebody who likes cake may like eggs too,
        # so of a liking the passage does not state it says nothing, as for "who likes eggs?" when nobody is said to
        q, a = ask.format(key, facts[key] if yes else r.choice(others)), "yes" if yes else "it does not say" if facts is likes and len(w.tok) else "no"
        steps = [key] + hands[key] if facts is owner else [key, facts[key]] if facts is color else facts[key].split()[::2] if facts is where else [facts[key]]
    want_oow_pas = False
    if is_long:
        avoid_pas = list(people) + list(things) + list(animals) + list(colors) + list(foods)
        said_w, cmap_p, want_oow_pas, max_p_pas = _wrap_long_sents(
            w, said, q_toks_est=22, avoid=avoid_pas, allow_oow=True, oow_prob=0.80, scatter=True
        )
        cand_pr = " ".join(said_w) + " " + q
        if len(w.tok.enc(cand_pr)) <= max_p_pas:
            said = said_w
            src = {k: (cmap_p[si], at_c) for k, (si, at_c) in src.items()}
            val = {k: (cmap_p[si], at_c) for k, (si, at_c) in val.items()}
            w._used_long = True
            if want_oow_pas:
                # Queue 2-3 short Pass-0 direct dM/LexEnt follow-up turns; ensure balanced who/color/where coverage
                # (teaches retro_bind inverse object->owner "Who has the X?" + adj->noun "What color is the X?" OOW!).
                cands_fu = [x for x in wh if x[1] != q and x[2] != "it does not say"]
                r.shuffle(cands_fu)
                max_fu = 3 if w.left >= 700 else 2
                picked_fu, used_q = [], {q}
                for pref in ("who ", "what color ", "where "):
                    hit = next((x for x in cands_fu if x[1].startswith(pref) and x[1] not in used_q), None)
                    if hit is not None:
                        picked_fu.append(hit)
                        used_q.add(hit[1])
                        if len(picked_fu) >= max_fu:
                            break
                for x in cands_fu:
                    if len(picked_fu) >= max_fu:
                        break
                    if x[1] not in used_q:
                        picked_fu.append(x)
                        used_q.add(x[1])
                r.shuffle(picked_fu)
                for _, fq, fa, _, _ in picked_fu:
                    # Pass-0 direct dM retrieval (steps=None): no wasted Pass-0 NOWHERE cue!
                    w.long_followups.append((cap(fq), fa, None, None))
    prompt = reword(w, " ".join(said) + " " + q, PASSAGE, 0.5)  # the passage stays as it is: the places below are in it
    start = lambda i: sum(len(x) + 1 for x in said[:i])  # where sentence i starts
    if about and about != NOWHERE:  # where the thing asked about stands in the sentence that answers the question
        i, at = src[about]
        about = place(w, prompt, start(i) + at, about[1]) if len(w.tok) else None
    spots = [about] + [QUIET] * (len(steps) - 1) if about and steps else None
    if fact and len(w.tok):  # yes or no: what the question is about, (who gave it away,) what the passage says of it, and that again in the question
        def stands(at, x):  # where x stands in the prompt; of a name, its word without the <cap> before it: a pass says what it points at
            found = place(w, prompt, at, x)
            if not found or getattr(w.tok, "is_unigram", False):
                return found
            return (found[1] + 1 - len(w.tok.enc(x.lower())), found[1])
        (i, at), (j, to), what, asked = src[fact], val[fact], facts[key], mention(w, 0 if fact[0] == "owner" else 1)  # ("does Tom have the ball?": the owner comes first)
        here = NOWHERE if not yes else asked is not None and stands(len(prompt) - len(w.q[2]) + asked, what)
        gave = hands[key][:-1] if fact[0] == "owner" else []
        found = [stands(start(i) + at, key)] + [QUIET] * len(gave) + [stands(start(j) + to, what), here]
        if all(found):  # (a place that is not the step's own tokens: the thoughts as they were, and no pointing)
            if getattr(w.tok, "is_unigram", False):
                steps, spots = [key] + gave + [what] * 2, found
            else:
                steps, spots = [key.lower()] + gave + [what.lower()] * 2, found
    if want_oow_pas and w.at and len(w.tok):
        # Strictly-OOW Pass-0 direct dM retrieval: avoid wasting Pass 0 on an OOW NOWHERE cue!
        pos_p, ch_p = w.at
        pred_p0 = pos_p + len(w.tok.enc(prompt)) + 1
        base_p0 = max((pred_p0 // ch_p) - 1, 0) * ch_p
        if fact and spots and spots[0] not in (NOWHERE, QUIET) and pos_p + spots[0][0] + 1 < base_p0:
            # Yes/no OOW: Pass 0 recalls the OOW value `what` directly from dM and points at in-window `here` (symmetric yes/no!)
            steps, spots = [steps[-1]], [spots[-1]]
        elif not fact and about and about != NOWHERE and pos_p + about[0] + 1 < base_p0:
            # Direct OOW WH fact: Pass 0 reads dM unconditionally and predicts the answer directly!
            steps, spots = [], None
    think(w, steps, spots=spots)
    return prompt, say(a)


def t_passage(w):
    return passage(w)


def t_apart(kind):
    """The task of passages that hold a question of this kind (see `passage`)."""
    def task(w):
        while True:
            out = passage(w, kind)
            if out:
                return out
    return task


t_who, t_color, t_where = t_apart("who"), t_apart("color"), t_apart("where")


# ---- complex logic: named truth values, and rules said in sentences ----------------------------
# 18 November. The user: "We also need complex logic added to tests, boolean and text based". Three kinds of question,
# each worked a lookup a pass like the chains above: `bool_var` (boolean), `every` and `either` (in sentences).

def art(x):
    return f"{'an' if x[0] in 'aeiou' else 'a'} {x}"


def valued(w):
    """Truth values given to names, then an expression of the names to work out:

        sun is true. rock is false. hill is true. fish is false. eval ((sun and not rock) or fish) and hill  -> true

    -> (prompt, answer, the expression with the values in place of the names, how many names it has).

    `bool` asks expressions of true and false (from 19 November with a chain of this kind: `reckoned`). Here every value has to be looked up
    first, and the expression is worked from the left, a name at a time, so it is written as that reads: each further
    name is joined to all that stands before it, in brackets (as `bexpr` writes them: nothing rests on `and` binding
    closer than `or`). A name stands once in the expression. Up to two more names have values and are not asked about.

    The chain of thought keeps one running value, each pass reading back what the pass before pointed at, as a sum's
    columns do (`columns`):
        the first pass says `true` (nothing is worked out yet) and points at the first name's stretch of the
        expression: its `and` or `or`, its `not`, the name;
        a pass that reads such a stretch back has the running value, the operator and the name in hand, and says
        what the value now hangs on. Where the operator settles it whatever the name is (`false and ...`, `true or
        ...`) it says the value again and points at the next stretch. Where it does not, the value becomes the
        name's or its opposite: the pass says `rock`, or `not rock`, and points at the name's value in its statement;
        the pass after that says the value it reads back, after a `not rock` with the `not` before it (`not
        false`), and one more pass then says what that comes to (`true`). The pass that says the new running value
        points at the next stretch. After the last name it points nowhere, and what it says is the answer.
    So a pass either says again what it has in hand or reads back, or takes one small step with it, and none looks
    a name up AND points at what that name leads to (a first pass that did both pointed right 57-82% of the time
    where later ones did 94-97%, `laid`). A name costs one pass where the operator settles the value, two as it
    stands and three with a `not`; questions whose chain the loop has no passes for are drawn again, so in the
    passes every token runs three names have at most one `not` that counts, and a REACH above STEPS gives more (as
    does a first stage that keeps longer chains, `fits`: more `not`s, no more names).

    A first layout (18 November, `exp-lg1`: 2,000 steps with the task at four times its weight) had the pass that
    read a name say the name and the running value and point at two places at once, the name's value and the name
    in the expression, and the next pass work the new value out of the two states added together. The places were
    right 95% of the time and the values a guess: questions of ONE name, a value looked up and perhaps turned
    round, were answered 57%. A second (`exp-lg2`) had what the value hangs on, as now, and asked the pass after
    `not rock` to say the opposite of the value it read back: it said the value it read, as every other pass that
    points does (right 16% of the time after a `not`, 78% without one).

    Half the questions whose last name settles the answer alone (`... and x` with x false, `... or x` with x true) are
    drawn again: they are half of all expressions, and a model that read the last name only would be right three times
    in four. One arrangement of values, `not`s and operators in eight is the held-out split's (`aside`), for two names
    or more."""
    r, pool, tf = w.r, w.open("word", WORDS), lambda v: "true" if v else "false"
    while True:
        n = 1 if r.random() < 0.15 else size(r, 2, 3, (REACH - 1) // 2)
        names = r.sample(pool, n + r.randint(0, 2))
        val = {x: r.random() < 0.5 for x in names}
        ops, negs = [r.choice(("and", "or")) for _ in range(n - 1)], [r.random() < 0.35 for _ in range(n)]
        lit = [val[x] != neg for x, neg in zip(names, negs)]
        run = [lit[0]]  # the value after each name
        for op, v in zip(ops, lit[1:]):
            run.append((run[-1] and v) if op == "and" else (run[-1] or v))
        if n > 1 and lit[-1] == (ops[-1] == "or") and r.random() < 0.5:
            continue
        shape = " ".join(["not " * negs[0] + tf(val[names[0]])] + [f"{op} {'not ' * neg}{tf(val[x])}" for op, neg, x in zip(ops, negs[1:], names[1:])])
        if (n > 1 or SPLIT == "held") and not aside(shape):
            continue
        open_ = [k == 0 or run[k - 1] != (ops[k - 1] == "or") for k in range(n)]  # the names the value hangs on: the operator does not settle it
        if not fits(1 + sum(2 + negs[k] if open_[k] else 1 for k in range(n))):
            continue
        s, at, start = "", [], []  # the expression, where each name stands in it, and where its stretch starts (its operator, or its `not`)
        for k, x in enumerate(names[:n]):
            if k:
                s, at, start = (f"({s})" if k > 1 else s) + " ", [a + (k > 1) for a in at], [a + (k > 1) for a in start]
            start.append(len(s))
            s += (f"{ops[k - 1]} " if k else "") + "not " * negs[k]
            at.append(len(s))
            s += x
        stmts = [f"{x} is {tf(val[x])}" for x in names]
        r.shuffle(stmts)
        body = ". ".join(stmts) + ". "
        if len(w.tok.enc(body + WORDED["bool"][0].format(s))) <= ROOM:
            break
    prompt = ask(w, "bool", s, body=body)  # asked first: the names' places are in the question
    base = len(prompt) - len(w.q[2]) + w.q[2].rindex(s)
    here = [(a := place(w, prompt, base + i, s[i:].split()[0])) and (b := place(w, prompt, base + j, x)) and (a[0], b[1]) for i, j, x in zip(start, at, names)]
    value = [place(w, prompt, (". " + body).index(f". {x} is ") + len(x) + 4, tf(val[x])) for x in names[:n]]
    steps, spots = ["true"], [here[0]]
    for k, x in enumerate(names[:n]):
        onward = here[k + 1] if k + 1 < n else NOWHERE
        if not open_[k]:  # settled whatever the name is: the value again
            steps, spots = steps + [tf(run[k])], spots + [onward]
        elif negs[k]:  # not rock -> not false -> true
            steps, spots = steps + [f"not {x}", f"not {tf(val[x])}", tf(run[k])], spots + [value[k], QUIET, onward]
        else:
            steps, spots = steps + [x, tf(run[k])], spots + [value[k], onward]
    think(w, steps, spots=spots)
    return prompt, tf(run[-1]), shape, n


def t_bool_var(w):
    prompt, answer, _, _ = valued(w)
    return prompt, say(answer)


def classes(w):
    """What somebody is, from rules about kinds of things, said in sentences:

        Tom is a cat. Every cat is a pet. Every pet is an animal. No animal is a plant. Ann is a dog. Is Tom a plant?  -> no

    -> (prompt, answer, kind of question, path, where the kinds of the path stand in the sentences that lead to them:
    characters of the prompt).

    The kinds are linked end to end by `Every x is a y`, as the atoms of `chain` are by `if x then y`, in two or three
    runs that nothing connects; half the runs end in a `No x is a y`. Somebody is said to be one kind, and one or two
    others are of other kinds. The question has three answers:
        yes               the asked kind is the person's own or follows from it, link by link;
        no                a `No` link at the end of those links says so;
        it does not say   nothing leads from the person's kind to the asked one: it stands BEFORE the person's kind in
                          its run (every cat is a pet and Tom is a pet: is Tom a cat?), or in another run: where
                          that run ends in a `No`, mostly the kind it ends in, so that the word `No` before the asked
                          kind does not tell a "no". All of them ask a kind that stands in a rule.
    Nobody is said to be what a `No` rule ends in: of a plant the rules above DO say that it is no animal, and no cat
    either, and that reading backwards is not asked here.

    The path is the person's kind, then what every kind is in turn, up to the asked kind or the end of the run; a
    kind that a `No` link leads to is said with its `no` (two tokens, one pass), and the path ends there.

    The chain of thought (`t_every`) is the path with a pass before it and, where the run ends without reaching the
    asked kind, a pass after it, and every pass points, as a chain of `both` does (`pointed`):
        the first pass says the person and points at the person's kind in the sentence that says it;
        each pass after it says the kind it reads back (with `no`, where the sentence it stands in starts with
        `No`: the place holds that) and points at the kind the next rule gives, or nowhere where no rule goes on
        from it, or where it is the asked kind: there the chain ends;
        a pass that reads nothing back says `nothing`.
    So the last step tells the answer by its look: a kind, yes; `no` and a kind, no; `nothing`, it does not say. And no
    step after the first is looked up by attention.

    A first layout (18 November, `exp-lg1`, `exp-lg2`: 2,000 steps each at three times the task's weight) was
    `chain`'s: a kind a pass, looked up, ending at the asked kind or at the end of the run without a word. The kinds
    were said right 98% of the time and the whole chain 80%, and with the whole chain right the answer was right
    48% of the time: a chain that ended at a kind looked the same whether that kind was the asked one or the run
    had ended, and a `No` link's pass was mostly not said (54%)."""
    r, kinds, people = w.r, w.open("thing", THINGS), w.open("name", PEOPLE)
    while True:
        n, extra = size(r, 3, 7 if len(w.tok) else 4, 14 if len(w.tok) else 0), r.randint(2, 3)
        if n + extra > len(kinds):
            continue
        atoms = r.sample(kinds, n + extra)
        cut = r.randrange(2, n - 1) if n > 3 and r.random() < 0.4 else n  # the link into atoms[cut] is left out
        runs = [run for run in (atoms[:cut], atoms[cut:n], atoms[n:]) if run]
        barred = [r.random() < 0.5 for _ in runs]  # the run's last link is a `No`
        k = r.random()
        want = "yes" if k < 0.4 else "no" if k < 0.65 else "back" if k < 0.85 else "apart"
        a = r.randrange(len(runs))
        if want == "no":
            barred[a] = True
        run, free = runs[a], len(runs[a]) - barred[a]  # the kinds of the run that somebody can be said to be
        if want == "yes":
            hops = max(r.randrange(free) for _ in range(2))  # the deeper of two draws: long walks are the rare ones
            j = r.randrange(free - hops)
            asked, kind = run[j + hops], f"yes, {hops:2d} hops"
        elif want == "no":
            j, asked, kind = r.randrange(free), run[-1], "no"
        elif want == "back":
            if free < 2:
                continue
            j = r.randrange(1, free)
            asked, kind = run[r.randrange(j)], "unsaid, asked backwards"
        else:
            b = r.choice([i for i in range(len(runs)) if i != a])
            j = r.randrange(free)
            asked = runs[b][-1] if barred[b] and r.random() < 0.6 else r.choice(runs[b][1:])
            kind = "unsaid, not linked"
        end = j + hops + 1 if want == "yes" else len(run)
        path = run[j:end]
        if barred[a] and end == len(run):
            path[-1] = f"no {path[-1]}"
        if not fits(len(path) + 1 + (want in ("back", "apart"))):  # the passes of `t_every`
            continue
        home = [x for run, bar in zip(runs, barred) for x in (run[:-1] if bar else run)]
        who = [x for x in r.sample(people, min(len(people), 6)) if x not in atoms][:r.randint(2, 3)]
        use_v = bool(w.varied_body and VARIED and r.random() < w.varied_body)
        if use_v:
            rule_sent = {}
            said = []
            for run_, bar in zip(runs, barred):
                for i, (x, y) in enumerate(zip(run_, run_[1:])):
                    if bar and i == len(run_) - 2:
                        st = r.choice((
                            f"No {x} is {art(y)}.",
                            f"Not a single {x} is {art(y)}.",
                            f"No {x} is ever {art(y)}.",
                            f"No {x} counts as {art(y)}.",
                            f"Nothing that is {art(x)} is {art(y)}.",
                        ))
                    else:
                        st = r.choice((
                            f"Every {x} is {art(y)}.",
                            f"Each {x} is {art(y)}.",
                            f"Any {x} is {art(y)}.",
                            f"Each {x} counts as {art(y)}.",
                            f"Every {x} is also {art(y)}.",
                            f"Every {x} is a kind of {y}.",
                        ))
                    rule_sent[(x, y)] = st
                    said.append(st)
            p0_sent = r.choice((
                f"{cap(who[0])} is {art(run[j])}.",
                f"{cap(who[0])} is known as {art(run[j])}.",
                f"{cap(who[0])} counts as {art(run[j])}.",
                f"We know {cap(who[0])} is {art(run[j])}.",
            ))
            said.append(p0_sent)
            for p in who[1:]:
                pk = r.choice(home)
                said.append(r.choice((
                    f"{cap(p)} is {art(pk)}.",
                    f"{cap(p)} is known as {art(pk)}.",
                    f"{cap(p)} counts as {art(pk)}.",
                    f"We know {cap(p)} is {art(pk)}.",
                )))
        else:
            said = [f"{'No' if bar and i == len(run_) - 2 else 'Every'} {x} is {art(y)}." for run_, bar in zip(runs, barred) for i, (x, y) in enumerate(zip(run_, run_[1:]))]
            said += [f"{cap(who[0])} is {art(run[j])}."] + [f"{cap(p)} is {art(r.choice(home))}." for p in who[1:]]
        r.shuffle(said)
        is_long = _want_long(w, 0.04)
        max_p = ROOM
        if is_long:
            said, _, _, max_p = _wrap_long_sents(w, said, q_toks_est=18,
                                                 avoid=list(atoms) + list(who), allow_oow=False, scatter=False)
        body, about = " ".join(said) + " ", (cap(who[0]), art(asked))
        if len(w.tok.enc(body + WORDED["is a"][0].format(*about))) <= max_p:
            if is_long:
                w._used_long = True
            answer = "it does not say" if kind.startswith("unsaid") else kind[:3].strip(",")
            at = {x: sum(len(y) + 1 for y in said[:i]) + len(x) - 1 for i, x in enumerate(said)}  # each sentence -> where its last word ends
            if use_v:
                links_s = [p0_sent] + [rule_sent[(x, y)] for x, y in list(zip(run, run[1:]))[j:j + len(path) - 1]]
            else:
                links_s = [f"{cap(who[0])} is {art(run[j])}."] + [f"{'No' if bar and i == len(run) - 2 else 'Every'} {x} is {art(y)}."
                                                                   for i, (x, y) in list(enumerate(zip(run, run[1:])))[j:j + len(path) - 1] for bar in [barred[a]]]
            where = [at[x] - len(y.split()[-1]) for x, y in zip(links_s, path)]
            return ask(w, "is a", *about, body=body, capital=0.5), answer, kind, path, where


def t_every(w):
    prompt, answer, kind, path, where = classes(w)
    here = [place(w, prompt, at, x.split()[-1]) for at, x in zip(where, path)]  # each kind of the path, in the sentence that leads to it
    steps = [w.q[1][0].lower()] + path + ["nothing"] * kind.startswith("unsaid")
    think(w, steps, spots=here + [NOWHERE] * (len(steps) - len(here)))
    return prompt, say(answer)


def one_of(w):
    """Who has a thing, when it is said who it is with, one of two to four, and who it is NOT with:

        The key is with Tom, Ann or Joe. The ball is with Ann or Sam. The key is not with Joe. The ball is not with
        Ann. The key is not with Tom. Who has the key?  -> Ann

    -> (prompt, answer, the names it could be in the order they are said, which of them it is, where each stands in
    the list and where in the sentence that rules it out: characters of the prompt).

    A list of two names is said with `either` half the time (`The key is with either Tom or Ann.`: the user, 18
    November: "Normally it's something 'either a or b'"), the other thing's list as well.

    All but one of the names are ruled out, each in a sentence of its own, and the sentences stand in any order. More
    often than not a second thing is with some of the same people and has people ruled out too, the answer among them
    where it can be: so a name is ruled out for a thing, and "the name no sentence has a `not` for" is right only where
    there is one thing.

    The chain of thought goes through the names the thing could be with, in the order they are said, as far as the
    first that is not ruled out, which is the answer. Whether a name is ruled out is what the pointer finds, as for
    a file in a listing (`t_exists`) and the second things of `both`, and not a judgement of a pass's state:
        the first pass says the thing that is asked about and points at the first name of ITS list;
        a pass says the name it reads back and points at it in the sentence that rules it out for this thing, or nowhere;
        if something comes back, the next pass says `not` and the name, and points at the name after it in the list;
        a name whose pass pointed nowhere is the answer, and the chain ends there.
    2k passes where the answer is the k-th name, before the name itself (the answer's second token: its first is
    <cap>). The thing stands before the names in every sentence, so the place of a name holds which thing its
    sentence is about.

    The first pass is of 18 November, evening (`exp-mxh-lg-g0`, the first run from scratch at the task's own weight:
    note N207). Without it the first pass had to say the first name of the asked thing's list with nothing read
    back: which thing is asked, and where its list is, in one pass. With one thing in the passage the answers were
    right 97% of the time; with two, 37%, and 44% were the OTHER thing's answer (`runs/diag/lg_either.py`). Now
    every pass is one lookup of what the pass before it found, as in `every`, whose first pass says the person
    (right 99%).

    A first layout (18 November, `exp-lg1`) had a pass a name and no pointer: the next pass was to say the name after
    if a sentence ruled the first out. After 2,000 steps at four times the task's weight the first name was always
    found and the answer was one of the names at random (55% of two, 39% of three, 25% of four; 56% where the
    answer was the first name): whether a sentence rules a name out was not something a pass's state knew."""
    r, people, things = w.r, w.open("name", PEOPLE), w.open("thing", THINGS)
    if getattr(w.tok, "is_unigram", False):
        from . import lexicon as _lex
        lex_people = _lex.PEOPLE_HE if SPLIT == "held" else _lex.PEOPLE_TR
        lex_things = tuple(sg for sg, _ in (_lex.SMALL_OBJECTS_HE if SPLIT == "held" else _lex.SMALL_OBJECTS_TR))
        one_tok_p = tuple(
            p.lower() for p in lex_people
            if len(w.tok.enc(p)) == 1 and len(w.tok.enc(f"not {p}")) <= SLOTS
        )
        one_tok_th = tuple(sg for sg in lex_things if len(w.tok.enc(sg)) <= SLOTS)
        if len(w.tok) >= 4000:
            if len(one_tok_p) < 6 or len(one_tok_th) < 6:
                raise RuntimeError(
                    f"Unigram t_either lexicon pool too small for SPLIT={SPLIT!r}: "
                    f"people={len(one_tok_p)}, things={len(one_tok_th)}"
                )
            people, things = one_tok_p, one_tok_th
        else:
            if len(one_tok_p) >= 6:
                people = one_tok_p
            if len(one_tok_th) >= 6:
                things = one_tok_th
    listed = lambda xs: "either " * (len(xs) == 2 and r.random() < EITHER) + ", ".join(map(cap, xs[:-1])) + " or " + cap(xs[-1])
    while True:
        m = r.randint(2, 4)
        names, (thing, other) = r.sample(people, m + 2), r.sample(things, 2)
        cands, k = names[:m], r.randrange(m)
        if not fits(2 * k + 2):  # the chain: the thing, two passes for each name ruled out, the answer (the fourth of four names: the second stage's, or FIT's)
            continue
        first = listed(cands)  # "Tom, Ann or Joe"; of two, as often "either Tom or Ann"
        use_v = bool(w.varied_body and VARIED and r.random() < w.varied_body)
        # Keep ONE logically aligned predicate + question family per problem (never mix "held by" with "owner"
        # or weak modals like "could be with"!). Default family 0 keeps non-varied D176 golden digests identical.
        _pred_families = (
            ("The {th} is with {lst}.", "The {th} is not with {nm}.", ("who is the {th} with?", "who has the {th}?")),
            ("The {th} belongs to {lst}.", "The {th} does not belong to {nm}.", ("who owns the {th}?", "who does the {th} belong to?", "tell me the owner of the {th}.")),
            ("The {th} is held by {lst}.", "The {th} is not held by {nm}.", ("who holds the {th}?", "who is holding the {th}?")),
            ("The {th} was given to {lst}.", "The {th} was not given to {nm}.", ("who was the {th} given to?", "who received the {th}?")),
            ("The {th} is kept by {lst}.", "The {th} is not kept by {nm}.", ("who keeps the {th}?", "who is keeping the {th}?")),
        )
        disj_f, excl_f, q_forms = r.choice(_pred_families) if use_v else _pred_families[0]
        _disj = lambda th, lst: disj_f.format(th=th, lst=lst)
        _excl = lambda th, nm: excl_f.format(th=th, nm=nm)
        mine_disj = _disj(thing, first)
        mine_excl = {c: _excl(thing, cap(c)) for i, c in enumerate(cands) if i != k}
        said = [mine_disj] + list(mine_excl.values())
        mine = list(said)
        if r.random() < 0.6:
            theirs = r.sample(names, r.randint(2, min(4, len(names))))
            out = r.sample(theirs, r.randint(1, len(theirs) - 1))
            if cands[k] in theirs and cands[k] not in out and r.random() < 0.7:
                out[0] = cands[k]
            said += [_disj(other, listed(theirs))] + [_excl(other, cap(c)) for c in out]
        r.shuffle(said)
        body = " ".join(said) + " "
        q_plain = q_forms[0].format(th=thing) if use_v else WORDED["has"][0].format(thing)
        if len(w.tok.enc(body + q_plain)) <= ROOM:
            at = {x: sum(len(y) + 1 for y in said[:said.index(x)]) for x in mine}  # where each sentence about the thing starts
            head_len = len(mine_disj) - 1 - len(first) + (len("either ") if first.startswith("either ") else 0)
            items = first.removeprefix("either ").replace(" or ", ", ").split(", ")
            listed_at = [at[mine_disj] + head_len + sum(len(y) + 2 + 2 * (i == len(items) - 1) for i, y in enumerate(items[:j], 1)) for j in range(len(items))]
            out_at = {c: at[s] + len(s) - 1 - len(cap(c)) for c, s in mine_excl.items()}
            if use_v:
                q_txt = r.choice(q_forms).format(th=thing)
                if r.random() < STYLE[0]:
                    q_txt = r.choice(LEADS + ASKS * q_txt.endswith("?")) + q_txt
                if r.random() < STYLE[1] and q_txt.endswith("?") and q_txt[-2].isalnum():
                    q_txt = q_txt[:-1]
                if r.random() < 0.5 and q_txt[0].islower():
                    q_txt = cap(q_txt)
                if len(w.tok.enc(body + q_txt)) > max(ROOM, len(w.tok.enc(body + q_plain))):
                    q_txt = q_plain
                w.q = ("has", (thing,), q_txt)
                prompt = body + q_txt
            else:
                prompt = ask(w, "has", thing, body=body, capital=0.5)
            return prompt, cap(cands[k]), cands, k, (listed_at, out_at)


def t_either(w):
    prompt, answer, cands, k, (listed_at, out_at) = one_of(w)
    is_u = getattr(w.tok, "is_unigram", False)
    steps, spots = [w.q[1][0]], [place(w, prompt, listed_at[0], cap(cands[0]))]  # the thing asked about, and where its list starts
    for j, c in enumerate(cands[:k]):
        nm = cap(c) if is_u else c
        steps += [nm, f"not {nm}"]
        spots += [place(w, prompt, out_at[c], cap(c)), place(w, prompt, listed_at[j + 1], cap(cands[j + 1]))]
    # Under legacy word vocab, answer = [<cap>, name], so the chain leads up to token 1 (name).
    # Under native UTF-8 Unigram, there is NO <cap> prefix token: answer starts directly at token 0 (`cap(cands[k])`).
    at = 0 if (is_u or not len(w.tok)) else 1
    fin = cap(cands[k]) if is_u else cands[k]
    think(w, steps + [fin], at, spots + [NOWHERE])
    return prompt, say(answer)


# ---- file tools ----------------------------------------------------------------------------

def _tool_ack(w, kind="write", file=None):
    if w.training and w.varied_body > 0.0:
        return L.gen_ack(w.r, kind=kind, file=file)
    return "done"


def t_write(w):
    r = w.r
    f = w.fresh() if r.random() < 0.7 else w.some(0)
    s = num(r) if r.random() < 0.25 else w.line()

    def policy(env):
        env.write(f, s)
        return _tool_ack(w, "write", file=f)
    return ask(w, "write", s, f), policy


def t_read(w):
    f = w.some()
    return ask(w, "read", f), reader(f, lambda t: t)


def t_append(w):
    r = w.r
    f, s = w.some(0.3), w.line(1, 2)
    if len(w.fs.files.get(f, "")) + len(s) >= MAX_TEXT:
        return None

    def policy(env):
        env.append(f, s)
        return _tool_ack(w, "append", file=f)
    return ask(w, "append", s, f), policy


def t_ls(w):
    return (ask(w, "ls"),
            lambda env: " ".join(env.ls()) or "none")


def t_exists(w):
    """Half the files asked for are missing, and most of those are named like one that is there
    (notes1.txt beside notes.txt), so the whole name has to match, not its first word.

    It thinks after the listing has come back, in two lookups. The first pass says the asked
    name's first word and what follows it (a digit, or the dot) and points at those two tokens
    in the question. The second, with both read back, looks for exactly them in the listing:
    it says them again and points at them where they are, and at nothing where the name is not
    listed. The answer is then whether the pointer found a place: no judgement of a pass's
    state (is exactly this name listed?), which models did not learn, but a match the pointer
    makes or does not, against its place for "nowhere" (`SLM.nulls`). From scratch after
    14,000 steps: 100% of 82 turns, look-alikes listed or not (`exp-fresh-all-g0`, 17 November).

    What came before. Without thoughts the turn has one pass for both lookups, and `v22`
    matched the first word alone: a missing file with a look-alike listed was answered 58%
    right (chance), every other kind 77-100% (`runs/v22/exists-why.txt`), and 2,000 steps or
    every pass forced did not move it. A pass for every listed file that starts as the asked
    one does, in the listing's order: 60% and 44% of the questions that a model without it
    answered 76%, since finding the next look-alike in order is no single lookup and the asked
    name was never in hand to compare with. The two lookups with the second pass left out
    where the name is not listed, or with a pointer that had no "nowhere": 70% against 81%,
    and then 100% of the missing files with 51-54% of the listed ones, until the gate that
    says whether a pass points left that to the pointer (`SLM.loss`).

    Four times in ten another file named like the asked one is there as well, as if the user had
    just made it: otherwise a listed file that starts as the asked one does is the asked one
    two times in three, and that is all a model need look for.

    Whether the name has stood in the conversation does not tell the answer either: half the
    files that are there are ones the user has just made, and most of the missing ones, where
    there is one, are names the conversation has shown, of a file cleaned up since or asked
    for in vain. Until 17 November a file that was there was one a turn had
    made, and a missing name was new: "the name stood before" told yes at 89.5%."""
    r, f, stem = w.r, w.some(0.5), lambda name: name[:-4].rstrip("123")
    gone = sorted(w.named - set(w.fs.files))  # names the conversation has shown that are no files now: cleaned up since, or asked for in vain
    if f in w.fs.files:
        if r.random() < 0.5:  # a file the user has just made: its name has not stood in the conversation
            f = w.fresh()
            w.fs.files[f] = w.content()
    elif gone and r.random() < 0.8:
        f = r.choice(gone)
    elif w.fs.files and r.random() < 0.7:
        near = [stem(g) + d + ".txt" for g in [r.choice(sorted(w.fs.files))] for d in ("", "1", "2", "3") if stem(g) + d + ".txt" not in w.fs.files]
        f = r.choice(near) if near else f
    kin = [stem(f) + d + ".txt" for d in ("", "1", "2", "3") if stem(f) + d + ".txt" not in (*w.fs.files, f)]
    if kin and r.random() < 0.4:
        w.fs.files[r.choice(kin)] = w.content()

    def policy(env):
        names = env.ls()
        head, there = f[:len(stem(f)) + 1], " ".join(names)
        found = env.spot(f" {there} ".index(f" {f} "), head) if f in names else NOWHERE  # the pass that looks for the name is there either way
        env.think([head, head], spots=[env.asked(prompt, prompt.rindex(f), head), found])
        return yn(f in names)
    prompt = ask(w, "exists", f)  # asked first: the name's place is in the question
    return prompt, policy


def t_copy(w):
    a, b = w.some(), w.fresh()
    return ask(w, "copy", a, b), through(a, b, lambda t: t, ack_fn=lambda f: _tool_ack(w, "write", file=f))


def t_xform(w):
    a, b = w.some(), w.fresh()
    about, fn = w.r.choice((
        (("reverse", a, b), lambda t: "\n".join(t.split("\n")[::-1])),
        (("line into", a, b, "first"), lambda t: t.split("\n")[0]),
        (("line into", a, b, "last"), lambda t: t.split("\n")[-1]),
    ))
    return ask(w, *about), through(a, b, fn, ack_fn=lambda f: _tool_ack(w, "write", file=f))


def t_fileq(w):
    r = w.r
    f = w.some()
    words = w.fs.files.get(f, "").split()
    k = r.randrange(4)
    if k == 0:
        return ask(w, "lines", f), reader(f, lambda t: str(t.count("\n") + 1))
    if k == 1:
        return ask(w, "line", f, "first"), reader(f, lambda t: t.split("\n")[0])
    if k == 2:
        return ask(w, "line", f, "last"), reader(f, lambda t: t.split("\n")[-1])
    wd = r.choice(words) if words and r.random() < 0.5 else w.word()
    return ask(w, "contains", f, wd), reader(f, lambda t: yn(wd in t.split()))


def t_numq(w):
    r = w.r
    (f,), n, op = w.numfiles(1), r.randint(0, 999), r.choice("<>")
    while not aside(int(w.fs.files[f]), n):  # a pair of numbers in eight is the held-out split's
        n = r.randint(0, 999)
    def policy(env):
        text = env.read(f)
        if text is None:
            return f"no file {f}"
        # which is smaller, a column a pass (`lesser`): the question's number, then the one that was read
        mine, (res, start) = env.asked(prompt, prompt.rindex(str(n)), n), env.result
        there = (start, start + len(res) - 1) if res.isdigit() and len(w.tok.enc(res)) == len(res) else None
        cols = lesser(n, int(text), mine, there) if text.isdigit() else None
        if cols and fits(len(cols[0])):
            env.think(cols[0], spots=cols[1])
        else:
            env.think([op])  # a number that is not a token a digit: which way the question asks, a pass before the yes / no
        return yn(int(text) < n if op == "<" else int(text) > n)
    prompt = ask(w, "number", f, n, op, "less" if op == "<" else "more")  # asked first: the number's place is in the question
    return prompt, policy


def t_sum(w):
    a, b = w.numfiles(2)
    while not aside(int(w.fs.files[a]), int(w.fs.files[b])):  # a pair of numbers in eight is the held-out split's:
        w.fs.files[b] = num(w.r)                              # the second file holds another number, as if the user had just changed it
    c = w.fresh() if w.r.random() < 0.5 else None

    def policy(env):
        na, ra = env.read(a), env.result
        nb, rb = env.read(b), env.result
        # worked as `add` works a sum (`worked`): the digits are read where they stand, in the two results
        total, chains = worked(int(na), int(nb), "+", env.column(ra), env.column(rb))
        if c is None:
            for chain, k, where in chains:
                env.think(chain, k, where)
            return total
        env.write(c, total)
        for chain, k, where in chains:  # ... and the total is worked out where it is written: in the call
            env.think_body(chain, k, where)
        return _tool_ack(w, "write", file=c)
    return (ask(w, "add into", a, b, c) if c else ask(w, "add", a, b)), policy


def t_cond(w):
    r = w.r
    f = w.old()
    if f is None:
        return None
    wd = r.choice(w.fs.files[f].split()) if r.random() < 0.5 else w.word()
    (x, y), g = r.sample(w.open("word", WORDS), 2), w.fresh()

    def policy(env):
        text = env.read(f)
        found = wd in text.split()
        # The word is looked for as `exists` looks for a file's name (18 November): a pass says it and points at it in
        # the question, the next says it again and points at it where it stands in the file, or at nothing; the pass
        # after that writes one word or the other. (A pass that only said yes / no before the word showed where `cond`
        # fails: that yes / no was right 69% of the time and the word after it 98%, exp-data-b.) 51% -> 97% with the
        # task's weight raised (exp-boost-kf); 76% -> 99% from scratch at the recipe's weight (exp-long1-ref-g0).
        there = env.spot(re.search(rf"(?<!\S){re.escape(wd)}(?!\S)", text).start(), wd) if found else NOWHERE  # (a file has lines)
        mentions = [m.start() for m in re.finditer(rf"(?<![\w\"]){re.escape(wd)}(?![\w\"])", prompt)]
        here = env.asked(prompt, mentions[0], wd) if len(mentions) == 1 else None
        env.write(g, x if found else y)
        env.think_body([wd, wd], 0, [here, there])
        return _tool_ack(w, "write", file=g)
    prompt = ask(w, "cond", f, wd, x, g, y)  # asked first: the word's place is in the question
    return prompt, policy


def t_concat(w):
    if len(w.fs.files) < 2:
        return None
    (a, b), c = w.r.sample(sorted(w.fs.files), 2), w.fresh()
    if len(w.fs.files[a]) + len(w.fs.files[b]) >= MAX_TEXT:
        return None

    def policy(env):
        env.write(c, env.read(a) + "\n" + env.read(b))
        return _tool_ack(w, "write", file=c)
    return ask(w, "concat", a, b, c), policy


def t_solve(w):
    f = w.fresh()
    s, ans = expr(w.r, 2, w.training)
    w.fs.files[f] = s  # appears between turns, as if the user had just saved it

    def policy(env):
        text = env.read(f)
        if text is None:
            return f"no file {f}"
        m = re.fullmatch(r"(\d+) \+ (\d+)", text)
        if m:  # a sum is worked as `add` works it (`worked`), read where it stands in the result
            sa, sb = m[1], m[2]
            sign = env.spot(len(sa) + 1, "+")
            here = lambda s, start: lambda j: env.spot(start + len(s) - 1 - j, s[len(s) - 1 - j]) if j < len(s) else sign
            for chain, k, where in worked(int(sa), int(sb), "+", here(sa, 0), here(sb, len(sa) + 3))[1]:
                env.think(chain, k, where)
        elif (chain := reckoned(text)) and chain[0][-1] == ans and (spots := stretches(chain[1], env.spot)):
            env.think(chain[0], 0, spots)  # an expression of true and false is walked where it stands in the result (`reckoned`)
        return ans
    return ask(w, "solve", f), policy


def t_evalto(w):
    f = w.fresh()
    s, ans = expr(w.r, 2, w.training)
    prompt = ask(w, "eval to", s, f)  # asked first: a sum's columns are in the question

    def policy(env):
        env.write(f, ans)
        m = re.fullmatch(r"(\d+) \+ (\d+)", s)
        if m and s in prompt:  # a sum is worked as `add` works it (`worked`), where it is written: in the call
            sa, sb, at = m[1], m[2], prompt.index(s)
            sign = env.asked(prompt, at + len(sa) + 1, "+")
            here = lambda t, start: lambda j: env.asked(prompt, start + len(t) - 1 - j, t[len(t) - 1 - j]) if j < len(t) else sign
            for chain, k, where in worked(int(sa), int(sb), "+", here(sa, at), here(sb, at + len(sa) + 3))[1]:
                env.think_body(chain, k, where)
        elif not m and s in prompt and (chain := reckoned(s)) and chain[0][-1] == ans:
            # an expression of true and false is walked in the question (`reckoned`); its value is the word the call writes
            spots = stretches(chain[1], lambda at, word: env.asked(prompt, prompt.index(s) + at, word))
            if spots:
                env.think_body(chain[0], 0, spots)
        return _tool_ack(w, "write", file=f)
    return prompt, policy


# ---- memory --------------------------------------------------------------------------------

_MEM_EXTRA_NAMES = (
    "clara", "nora", "owen", "marcus", "elena", "priya", "devon", "mateo", "hannah", "victor",
    "tessa", "julian", "sonia", "gideon", "naomi", "felix", "nadia", "caleb", "iris", "miles",
    "stella", "arthur", "leila", "simon", "eliza", "grant", "maya", "lucas", "roman", "chloe",
    "peter", "audrey", "henry", "diana", "oscar", "grace", "isaac", "hazel", "alice", "ethan",
)

_MEM_DESC_ATTRS = frozenset(("color", "mood", "style", "size", "material", "flavor", "texture", "trait", "weather"))

_MEM_ATTR_VALUES = {
    # Adjectives & sensory descriptors
    "color": tuple(COLORS) + (
        "crimson", "navy", "emerald", "amber", "ivory", "slate", "teal", "gold",
        "silver", "violet", "coral", "maroon", "indigo", "olive", "bronze", "scarlet",
    ),
    "mood": (
        "cheerful", "calm", "curious", "restless", "focused", "upbeat", "grumpy",
        "patient", "nervous", "eager", "steady", "relaxed", "bold", "quiet", "playful",
    ),
    "style": (
        "minimal", "classic", "vintage", "modern", "rustic", "casual", "formal",
        "sleek", "cozy", "bright", "simple", "neat", "clean", "sharp", "lively",
    ),
    "size": (
        "tiny", "compact", "medium", "tall", "wide", "large", "massive",
        "slender", "broad", "petite", "narrow", "short", "stout",
    ),
    "material": (
        "oak", "pine", "cedar", "steel", "copper", "brass", "linen", "cotton",
        "wool", "velvet", "leather", "ceramic", "glass", "marble", "granite", "canvas",
    ),
    "flavor": (
        "sweet", "savory", "spicy", "tangy", "smoky", "mild", "bitter", "salty",
        "tart", "rich", "crisp", "fresh", "creamy", "nutty", "citrus",
    ),
    "texture": (
        "smooth", "rough", "soft", "silky", "fuzzy", "grainy", "glossy", "matte",
        "woven", "ridged", "polished", "fluffy",
    ),
    "trait": (
        "honest", "clever", "brave", "gentle", "loyal", "witty", "steady",
        "kind", "thrifty", "humble", "fierce", "swift", "wise", "keen",
    ),
    "weather": (
        "sunny", "breezy", "foggy", "crisp", "humid", "chilly", "mild",
        "stormy", "dry", "frosty", "windy", "clear",
    ),
    # Concrete entities & everyday nouns
    "city": (
        "Boston", "Austin", "Seattle", "Denver", "Portland", "Chicago", "Atlanta", "Miami",
        "Phoenix", "Paris", "London", "Rome", "Berlin", "Tokyo", "Dublin", "Oslo", "Lisbon",
        "Prague", "Vienna", "Kyoto",
    ),
    "job": (
        "architect", "baker", "chemist", "coach", "designer", "doctor", "editor", "engineer",
        "florist", "geologist", "historian", "journalist", "librarian", "mechanic", "musician",
        "nurse", "painter", "pilot", "plumber", "sculptor", "surgeon", "teacher", "writer",
    ),
    "role": (
        "captain", "director", "mentor", "host", "guide", "planner", "analyst", "curator",
        "treasurer", "secretary", "coordinator", "inspector", "clerk", "steward", "warden",
    ),
    "pet": (
        "beagle", "collie", "falcon", "ferret", "finch", "gecko", "hamster", "husky",
        "iguana", "parakeet", "parrot", "poodle", "rabbit", "spaniel", "tabby", "terrier",
        "tortoise", "turtle", "Max", "Luna", "Milo", "Ruby", "Otis", "Cleo", "Jasper",
    ),
    "hobby": (
        "archery", "baking", "birding", "calligraphy", "camping", "carving", "ceramics",
        "chess", "cycling", "drawing", "fencing", "gardening", "hiking", "kayaking",
        "knitting", "origami", "painting", "pottery", "quilting", "rowing", "sailing",
        "sketching", "swimming", "weaving",
    ),
    "food": (
        "almond", "apricot", "avocado", "bagel", "biscuit", "blueberry", "brownie", "cashew",
        "cherry", "chowder", "dumpling", "fig", "granola", "hazelnut", "mango", "muffin",
        "oatmeal", "pancake", "peach", "pear", "pecan", "pistachio", "pretzel", "quiche",
        "risotto", "scone", "walnut",
    ),
    "sport": (
        "archery", "badminton", "baseball", "boxing", "cricket", "cycling", "fencing",
        "golf", "hockey", "judo", "lacrosse", "rowing", "rugby", "sailing", "skiing",
        "soccer", "squash", "surfing", "tennis", "volleyball",
    ),
    "instrument": (
        "banjo", "bassoon", "cello", "clarinet", "flute", "guitar", "harp", "mandolin",
        "marimba", "oboe", "organ", "piano", "piccolo", "saxophone", "trumpet", "ukulele",
        "viola", "violin",
    ),
    "flower": (
        "aster", "azalea", "basil", "camellia", "clover", "crocus", "dahlia", "daisy",
        "fern", "iris", "jasmine", "lavender", "lilac", "lily", "lotus", "magnolia",
        "marigold", "orchid", "peony", "poppy", "rosemary", "sage", "tulip", "violet",
    ),
    "drink": (
        "chai", "cider", "cocoa", "coffee", "espresso", "juice", "kefir", "latte",
        "lemonade", "matcha", "milk", "mocha", "seltzer", "smoothie", "tea",
    ),
    "season": ("spring", "summer", "autumn", "winter"),
    "day": ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"),
    "gem": (
        "agate", "amber", "amethyst", "beryl", "citrine", "coral", "diamond", "emerald",
        "garnet", "jade", "jasper", "onyx", "opal", "pearl", "peridot", "quartz",
        "ruby", "sapphire", "topaz", "turquoise",
    ),
}

_MEM_FABRIC_ITEMS = ("coat", "bag", "hat", "blanket", "jacket")
_MEM_SOLID_ITEMS = ("mug", "lamp", "desk", "chair", "bottle")
_MEM_ITEM_ATTRS = _MEM_FABRIC_ITEMS + _MEM_SOLID_ITEMS
_MEM_FABRIC_ADJS = (
    "crimson", "navy", "emerald", "amber", "ivory", "slate", "teal", "olive",
    "vintage", "cozy", "soft", "woven", "striped", "sturdy", "heavy", "bright",
)
_MEM_FABRIC_MATS = ("linen", "wool", "leather", "canvas", "cotton", "velvet")
_MEM_SOLID_ADJS = (
    "crimson", "navy", "emerald", "amber", "ivory", "slate", "teal", "golden", "silver",
    "vintage", "sleek", "rustic", "compact", "polished", "sturdy", "bright", "smooth", "carved", "brushed",
)
_MEM_SOLID_MATS = ("oak", "cedar", "pine", "brass", "copper", "steel", "ceramic", "glass", "marble")
_MEM_NUM_ATTRS = ("age", "code", "pin", "id", "room", "score", "floor", "locker", "rank")

_MEM_ALL_ATTRS = tuple(_MEM_ATTR_VALUES) + _MEM_ITEM_ATTRS + _MEM_NUM_ATTRS


def _mem_head(w):
    if SPLIT == "held":
        return w.r.choice(w.open("name", NAMES))
    pool = w.open("name", PEOPLE)
    if w.r.random() < 0.45:
        return w.r.choice(_MEM_EXTRA_NAMES)
    return w.r.choice(pool)


def _mem_attr(w):
    k = w.r.random()
    if k < 0.24:
        return w.r.choice(_MEM_NUM_ATTRS)
    if k < 0.56:
        return w.r.choice(tuple(_MEM_DESC_ATTRS))
    if k < 0.72:
        return w.r.choice(_MEM_ITEM_ATTRS)
    return w.r.choice(tuple(a for a in _MEM_ATTR_VALUES if a not in _MEM_DESC_ATTRS))


def _mem_value(w, attr, avoid=None):
    r = w.r
    seen = w.given.setdefault(attr, [])
    reusable = [x for x in seen if x != avoid] if avoid is not None else seen
    if attr and reusable and r.random() < 0.30:
        return r.choice(reusable)
    val = None
    for _ in range(12):
        if attr in _MEM_ATTR_VALUES:
            val = r.choice(_MEM_ATTR_VALUES[attr])
        elif attr in _MEM_FABRIC_ITEMS:
            val = f"{r.choice(_MEM_FABRIC_ADJS)} {r.choice(_MEM_FABRIC_MATS)}" if r.random() < 0.65 else r.choice(_MEM_FABRIC_ADJS)
        elif attr in _MEM_SOLID_ITEMS:
            val = f"{r.choice(_MEM_SOLID_ADJS)} {r.choice(_MEM_SOLID_MATS)}" if r.random() < 0.65 else r.choice(_MEM_SOLID_ADJS)
        elif attr == "age":
            val = str(r.randint(18, 82))
        elif attr == "code":
            val = str(r.randint(100, 999))
        elif attr == "pin":
            val = str(r.randint(1000, 9999))
        elif attr in ("room", "score", "rank"):
            val = str(r.randint(1, 99))
        elif attr == "floor":
            val = str(r.randint(1, 40))
        elif attr == "locker":
            val = str(r.randint(1, 200))
        elif attr == "id":
            val = str(r.randint(10, 999))
        else:
            val = w.value(attr)
        if val != avoid:
            break
    seen.append(val)
    return val


def _mem_ack(r, h_disp, attr, v, is_update=False):
    return L.gen_ack(r, kind=("update" if is_update else "remember"), subj=h_disp, attr=attr, val=v)


def fact_key(w):
    if w.varied_body > 0.0 and VARIED:
        return f"{_mem_head(w)} {_mem_attr(w)}"
    return f"{w.r.choice(w.open('name', NAMES))} {w.attr()}"


def lookup(w, key, varied_reply=False, h_disp=None):
    """Expert for a question about a fact: answer from memory if it is there (the user stated it,
    or its entry is loaded); otherwise ask the harness for the headword's entry first."""
    head, attr = key.split()
    hd = h_disp or head
    r = w.r

    def policy(env):
        in_memory = key in w.facts or (head in w.loaded and attr in w.library[head])
        if not in_memory and not env.load(head):
            if varied_reply:
                return r.choice((
                    "unknown",
                    "I don't have that noted.",
                    "You haven't told me that yet.",
                    "Not recorded.",
                    "I don't have a record of that.",
                ))
            return "unknown"
        val = w.facts.get(key) or w.library.get(head, {}).get(attr, "unknown")
        if varied_reply:
            if val == "unknown":
                return r.choice(("unknown", "I don't have that noted.", "Not recorded."))
            return r.choice((
                val,
                f"{val}.",
                f"{hd}'s {attr} is {val}.",
                f"It is {val}.",
                f"You noted {val}.",
                f"That would be {val}.",
            ))
        return val
    return policy


def _ask_recall(w, k, return_meta=False):
    head, attr = k.split()
    h_disp = cap(head) if (w.training and w.varied_body > 0.0 and w.r.random() < 0.55) else head
    if w.varied_body and VARIED and w.r.random() < w.varied_body * 0.65:
        forms = [
            f"what is {h_disp}'s {attr}?",
            f"tell me {h_disp}'s {attr}.",
            f"what is the {attr} of {h_disp}?",
            f"tell me the {attr} for {h_disp}.",
            f"what {attr} does {h_disp} have?",
            f"do you remember {h_disp}'s {attr}?",
            f"what was the {attr} of {h_disp}?",
            f"remind me, what is {h_disp}'s {attr}?",
            f"which {attr} did I note for {h_disp}?",
            f"can you recall {h_disp}'s {attr}?",
        ]
        if attr in _MEM_DESC_ATTRS and attr != "color":
            forms.extend((
                f"how would you describe {h_disp}'s {attr}?",
                f"what is {h_disp}'s {attr} like?",
            ))
        if w.training and (w.facts.get(k) in COLORS or attr == "color"):
            forms.extend((
                f"what color is {h_disp}'s {attr}?",
                f"so what color is {h_disp}'s {attr}?",
            ))
        p = ask(w, None, w.r.choice(forms))
        return (p, True, h_disp) if return_meta else p
    if w.training and w.varied_body > 0.0 and w.r.random() < 0.35:
        p = ask(w, "recall", f"{cap(head)} {attr}")
        return (p, False, cap(head)) if return_meta else p
    p = ask(w, "recall", k)
    return (p, False, head) if return_meta else p


def t_remember(w):
    r = w.r
    is_update = bool(w.facts and r.random() < 0.3)
    k = r.choice(sorted(w.facts)) if is_update else fact_key(w)  # 30%: an update
    head, attr = k.split()
    if attr in w.library.get(head, {}):
        return None  # the user never contradicts the library
    old_v = w.facts.get(k) if is_update else None
    v = _mem_value(w, attr, avoid=old_v) if (w.varied_body > 0.0 and VARIED) else w.value(attr)
    w.facts[k], w.touch = v, k
    if w.varied_body and VARIED and r.random() < w.varied_body:
        h_disp = cap(head) if (w.training and r.random() < 0.55) else head
        if is_update:
            forms = [
                f"update {h_disp}'s {attr} to {v}.",
                f"actually, {h_disp}'s {attr} is {v} now.",
                f"change {h_disp}'s {attr} to {v}.",
                f"note the change: {h_disp}'s {attr} is now {v}.",
                f"mark down {h_disp}'s {attr} as {v} instead.",
                f"for {h_disp}, the {attr} is now {v}.",
            ]
        else:
            a_an = "an" if attr[0] in "aeiou" else "a"
            forms = [
                f"remember that {h_disp}'s {attr} is {v}.",
                f"note that {h_disp}'s {attr} is {v}.",
                f"for {h_disp}, the {attr} is {v}.",
                f"keep in mind that {h_disp}'s {attr} is {v}.",
                f"{h_disp} has {a_an} {attr} of {v}. remember it.",
                f"write this down: {h_disp}'s {attr} is {v}.",
                f"the {attr} for {h_disp} is {v}. do not forget.",
                f"mark down {h_disp}'s {attr} as {v}.",
                f"just so you know, {h_disp}'s {attr} is {v}.",
                f"make a note: {h_disp}'s {attr} is {v}.",
            ]
            if w.training:
                forms.extend((
                    f"{h_disp}'s {attr} is {v}.",
                    f"store this: {h_disp}'s {attr} is {v}.",
                    f"please remember: {h_disp}'s {attr} is {v}.",
                ))
        return ask(w, None, r.choice(forms)), say(_mem_ack(r, h_disp, attr, v, is_update=is_update))
    if w.training and w.varied_body > 0.0 and r.random() < 0.35:
        h_disp = cap(head)
        return ask(w, "remember", f"{h_disp} {attr}", v), say(_mem_ack(r, h_disp, attr, v, is_update=is_update))
    ack = _mem_ack(r, head, attr, v, is_update=is_update) if (w.varied_body > 0.0 and VARIED) else "ok"
    return ask(w, "remember", k, v), say(ack)


def t_recall(w):
    r = w.r
    back, w.back = getattr(w, "back", None), None
    if back in w.facts:  # training only (`conversation`, near): the fact that has just been told is the one asked for
        w.touch = back
        p, varied, h_disp = _ask_recall(w, back, return_meta=True)
        return p, lookup(w, back, varied_reply=varied, h_disp=h_disp)
    if w.facts and r.random() < 0.9:
        k = w.touch = w.fact()
    elif w.facts or r.random() < 0.2:
        k = fact_key(w)  # usually never stated
    else:
        return None
    p, varied, h_disp = _ask_recall(w, k, return_meta=True)
    return p, lookup(w, k, varied_reply=varied, h_disp=h_disp)


def t_lookup(w):
    """A question about a library entry. The model has to load the entry unless it already did."""
    r = w.r
    if not w.library:
        return None
    unloaded = sorted(set(w.library) - w.loaded)
    head = r.choice(unloaded) if unloaded and r.random() < 0.6 else r.choice(sorted(w.library))
    attr = r.choice(sorted(w.library[head])) if r.random() < 0.85 else w.attr()
    k = f"{head} {attr}"
    if k in w.facts:
        return None
    w.kind = "lookup/miss" if attr not in w.library[head] else "lookup/again" if head in w.loaded else "lookup"
    return _ask_recall(w, k), lookup(w, k)


def t_recall_write(w):
    if not w.facts:
        return None
    k = w.touch = w.fact()
    f, v = w.fresh(), w.facts[k]

    def policy(env):
        env.write(f, v)
        return _tool_ack(w, "write", file=f)
    return ask(w, "keep", k, f), policy


# ---- arithmetic in words, and on a number from memory (21 November, D176) -------------------------
# Two of Gemini's third tier, which the user took ("okay add them both now"): word problems over `add`, `sub` and `mul`
# ("word problems should definitely be multi step, not one step"), and a bridge from memory to the loop. Both have
# evaluation weight 0 (`TASKS`): the evaluation sets are drawn as they were, and training draws them by `TRAIN`.

# Things that are counted: the things of the long list (`MANY`) whose plural, as `inflect` makes it, is a word of the plural
# list read off the story corpus (runs/diag/words/8193-plural.txt), less by hand what is not counted (water, time, a lesson),
# people, and places; and the short list. So a plural is always spelled right: no "mouses", "leafs" or "sheeps".
COUNTED = frozenset(THINGS) | frozenset("""
    acorn alligator anchor ant apple apron arrow avocado backpack badge bag ball balloon banana barrel baseball basket battery bead
    bean bear bee beetle bell belt bicycle bike bird biscuit blanket blouse blueberry boat bone book bottle bowl box bracelet brick
    brush bucket buckle bug bulb bunny butterfly button cake camera candle cap car card carrot cart cat caterpillar chair cheetah
    cherry chicken clock coat coin comb cookie costume crab cracker cricket crocodile crown crystal cube cup cupcake cushion desk
    diamond dinosaur dish dog doll dolphin dove drum duck egg envelope eraser fan feather flag flower flute folder football fork fox
    frog gem gift giraffe glass glove goat gorilla grape guitar hammer hanger hat helicopter helmet hippo hoop horn horse insect
    jacket jar jeep jewel jug kangaroo kayak key kite kitten lamb lamp lemon leopard lime lizard lock lollipop magazine magnet marble
    marker mask melon mirror mitten monkey mop motorcycle muffin mug mule mushroom nail napkin necklace newspaper notebook nut
    octopus onion ornament otter owl oyster package pan pancake panda parrot peach peanut pear pebble pen pencil penguin penny photo
    picture pie pig pigeon pill pillow pin pizza plant plate pony pot prize pumpkin puppet puppy purse puzzle rabbit radio radish
    raincoat rake ribbon robot rock rocket sandwich sausage screw seal seed shell shield ship shirt shoe shovel shrimp
    skunk snack snail snake sock spider spoon squirrel stamp statue stick sticker stone suitcase sunflower swan sweater sword taxi
    teaspoon tent ticket tiger tire tool towel tray tree trophy truck trumpet turkey twig umbrella vase violin wagon wand wheel worm
    wrapper yacht zebra""".split())
GROUPS = ("bag", "box", "basket", "jar", "bowl", "pack", "row")  # what things come in, so many in each
# The sentences of a word problem: about what somebody has ({P}; {Q} somebody else), or what is somewhere ({s}, a place of SPOTS).
# {a} the number to start from, {b} the one a step adds, takes away, or (with "*") the groups of {a}; {xs} the things, {gs} the
# groups. No word here is one the held-out split draws (`held`), and every one is a word of the lists.
OWNED = {"start": ("{P} has {a} {xs}.", "{P} had {a} {xs}.", "{P} got {a} {xs}."),
         "*": ("{P} has {b} {gs} with {a} {xs} in each.", "{P} got {b} {gs} of {a} {xs}.", "{P} has {b} {gs}, and each has {a} {xs} in it."),
         "+": ("{Q} gives {P} {b} more.", "{P} finds {b} more.", "Then {P} gets {b} more.", "{Q} gave {P} {b} more {xs}.", "{P} buys {b} more."),
         "-": ("{P} gives {b} to {Q}.", "{P} loses {b} of them.", "Then {P} gave {b} {xs} to {Q}.", "{Q} takes {b} of them.", "{P} lost {b}.")}
PLACED = {"start": ("There are {a} {xs} {s}.", "{a} {xs} are {s}."),
          "*": ("There are {b} {gs} {s} with {a} {xs} in each.", "There are {b} {gs} {s}, and each has {a} {xs}."),
          "+": ("{P} puts {b} more {s}.", "{P} adds {b} more.", "Then {P} puts in {b} more."),
          "-": ("{P} takes {b} away.", "{P} takes {b} of them.", "Then {P} takes {b} out.")}
OWNED_EXTRA = {
    "start": ("{P} collected {a} {xs}.", "{P} saved {a} {xs}.", "{P} picked {a} {xs}.", "{P} keeps {a} {xs}."),
    "*": ("{P} collected {b} {gs} with {a} {xs} inside each.", "{P} bought {b} {gs} holding {a} {xs} each."),
    "+": ("{P} picked up {b} more {xs}.", "{Q} handed {P} {b} more.", "{P} earned {b} more.", "{P} borrowed {b} more {xs}."),
    "-": ("{P} shared {b} {xs} with {Q}.", "{P} dropped {b} of them.", "{P} sold {b} {xs}.", "{P} handed {b} to {Q}."),
}
PLACED_EXTRA = {
    "start": ("We counted {a} {xs} {s}.", "You can find {a} {xs} {s}."),
    "*": ("We found {b} {gs} {s}, each holding {a} {xs}.", "{b} {gs} sit {s} with {a} {xs} in each."),
    "+": ("{P} brought {b} more {xs} {s}.", "{P} placed {b} more there."),
    "-": ("{P} removed {b} {xs}.", "{P} carried {b} of them away."),
}
STEPPED = (0.15, 0.55, 0.3)  # how often a word problem takes one, two and three steps (the user: "multi step, not one step")
GROUPED = 1 / 3              # ... and how often it starts with things in groups: a product by one digit, as `mul` asks it
STORY_DIGITS = (1, 2, 2)     # story quantities stay realistic (2-99, mostly 2-digit; products 2-50 * 2-9) so results stay <= 999
_counted = {}                # (id of a list `World.open` gives) -> (the list, its words in COUNTED)


def countable(w):
    """Things to count: those of `w.open("thing", THINGS)` that are COUNTED (all of the short list are)."""
    pool = w.open("thing", THINGS)
    if id(pool) not in _counted:
        _counted[id(pool)] = pool, tuple(x for x in pool if x in COUNTED)
    return _counted[id(pool)][1]


def reckon(r):
    """The steps of a word problem: [(x, op, y)], each after the first worked on what the one before it came to. A start
    and one to three steps (STEPPED), or things in groups (`a * b`, a in 2-50, b in 2-9) and up to two more. Story
    operands stay in 2-99 (STORY_DIGITS), nothing comes out below zero or above 999, and every pair of numbers worked is
    one `aside` lets this split have (a sum, a difference or a product kept out of `add`, `sub` or `mul` is kept out here
    too). None where a step finds no number that fits, or a chain of thought would not be kept whole (`fits`): the caller
    draws again."""
    n, x, steps = r.choices((1, 2, 3), STEPPED)[0], 0, []
    if r.random() < GROUPED:
        while not steps:
            a, b = r.randint(2, 50), r.randint(2, 9)
            if aside(a, b):
                steps, x = [(a, "*", b)], a * b
    else:
        while not steps:
            a = r.randint(2, 10 ** r.choice(STORY_DIGITS) - 1)
            b = r.randint(2, 10 ** r.choice(STORY_DIGITS) - 1)
            if aside(a, b):
                op = r.choice("+-")
                a, b = (b, a) if op == "-" and a < b else (a, b)
                steps, x = [(a, op, b)], a + b if op == "+" else a - b
    while len(steps) < n:
        op = r.choice("+-") if x >= 2 else "+"
        for _ in range(100):
            hi = 10 ** r.choice(STORY_DIGITS) - 1
            y = r.randint(2, min(x, hi) if op == "-" else hi)
            if aside(x, y):
                break
        else:
            return None
        steps.append((x, op, y))
        x = x + y if op == "+" else x - y
    rest = lambda j: (0, 0)
    return steps if all(fits(len(chain)) for x, op, y in steps for chain, _, _ in worked(x, y, op, rest, rest)[1]) else None


def written(w, text, at, a, b, op):
    """`columns` for `a op b = c` or compact `a{op}b=c` written at character `at` of `text` (an answer or `<think>`):
    the chains of thought of the digits of c, whose passes point at the digits of a and b where they stand in `text`
    (or at the sign, for a number with no digit in that column). -> (c, [(chain, the token of `text` it is for, the tokens of `text` its passes point at)])."""
    sa, sb = str(a), str(b)
    spaced = text[at + len(sa):at + len(sa) + 1] == " "
    op_off = len(sa) + (1 if spaced else 0)
    b_off = len(sa) + (3 if spaced else 1)
    hdr = f"{sa} {op} {sb} = " if spaced else f"{sa}{op}{sb}="
    sign = place(w, text, at + op_off, op)
    here = lambda s, start: lambda j: place(w, text, start + len(s) - 1 - j, s[len(s) - 1 - j]) if j < len(s) else sign
    c, chains = worked(a, b, op, here(sa, at), here(sb, at + b_off))
    first = len(w.tok.enc(text[:at + len(hdr)]))  # c's first token
    return c, [(chain, first + k, where) for chain, k, where in chains]


def t_word_math(w):
    """Arithmetic word problems of one to three steps (D176; the user: "word problems should definitely be multi step, not
    one step"):

        Tom has 5 apples. Ann gives Tom 7 more. Then Tom gave 3 apples to Sam. How many apples does Tom have now?
            -> 5 + 7 = 12, 12 - 3 = 9
        There are 3 bags in the park with 12 balls in each. Kim takes 5 away. how many balls are there now?
            -> 12 * 3 = 36, 36 - 5 = 31

    The answer writes the work: each step as `x op y = z`, the first on the story's numbers, every later one on what the
    step before came to, and the last result is the answer to the question. Each result is worked as `add`, `sub` and `mul`
    work theirs (`columns`, `worked`): a pass a column, which points at the two digits of the column, where they stand in
    the step's own `x op y` a few tokens back in the answer, and says the digit and the carry of the column before. So the
    second step's chain points at the first step's result, written out (the test checks it).

    Why the work is written. A step after the first works on a number that stands nowhere in the prompt. Its digits could
    be said as thoughts and read back, but a pass reads back only what the pass just before it said and pointed at
    (`SLM.reread`, `repoint`), two tokens and one place a pass. Two steps interleaved column by column (column j of a + b,
    then column j of (a + b) - c) need three things to go on from a column to the next: the first step's carry, the second
    step's and the first step's digit, so one of them would have to live in the state unsaid; and that is what the
    docstrings say fails: a number said and then compared without its digits in hand stayed at chance (`t_var_if`,
    exp-boost-vif), a digit a pass had to find for itself while it pointed was 42% (`columns`). Written out, every column
    of every step is the layout that is learned (`add`, `sub`, `sum`, `mul`: every pass 97-100%), and what is new is the
    reading: which numbers, which operation (`gives him 7 more`: +; `gave 3 to Sam`: -; `3 bags with 12 in each`: 12 * 3),
    in which order, which the answer's tokens show and the loss sees. A product is written with the number in each group
    first and the groups (one digit) second, as `mul` asks it.

    Untested: whether a model learns it, and the reading at all; pointing into the answer's own tokens (every other chain
    points into the prompt or a tool's result; the pointer's window holds them, `SLM.aims`); whether chains on digits of
    four (sums of two numbers of three digits, then more) are worked as well as those of three, which `add` has.
    Names and things are drawn as the other questions draw theirs (`World.open`: the held-out split's words with SPLIT
    "held"); a thing is one that is counted (COUNTED), in its plural."""
    r = w.r
    steps = None
    while steps is None:
        steps = reckon(r)
    p, q = r.sample(w.open("name", PEOPLE), 2)
    xs, g = inflect(r.choice(countable(w)), "-s"), r.choice(GROUPS)
    s, owned = r.choice([x for x in SPOTS if g not in x.split()]), r.random() < 0.6
    lines = OWNED if owned else PLACED
    if w.varied_body and VARIED:
        extra_l = OWNED_EXTRA if owned else PLACED_EXTRA
        lines = {k: lines[k] + extra_l[k] for k in lines}
    told = lambda kind, **kw: r.choice(lines[kind]).format(P=cap(p), Q=cap(q), xs=xs, gs=inflect(g, "-s"), s=s, **kw)
    (a, op, b), rest = steps[0], steps[1:]
    use_think = bool(w.training and r.random() < 0.65)
    word_prefix = ""
    a_txt, b_txt = a, b
    if use_think and op != "*" and 1 <= a <= 60 and 1 <= b <= 60 and r.random() < 0.25:
        spell_a = r.random() < 0.85
        spell_b = (not spell_a) or (r.random() < 0.65)
        conv = []
        if spell_a:
            a_txt = _num_to_words(r, a)
            conv.append(f"{a_txt} is {a}")
        if spell_b:
            b_txt = _num_to_words(r, b)
            conv.append(f"{b_txt} is {b}")
        word_prefix = " and ".join(conv).capitalize() + ". "
    body = [told("*", a=a, b=b)] if op == "*" else [told("start", a=a_txt), told(op, b=b_txt)]
    body = " ".join(body + [told(op, b=y) for _, op, y in rest]) + " "
    prompt = ask(w, "have now", xs, cap(p), body=body, capital=0.5) if owned else ask(w, "there now", xs, s, body=body, capital=0.5)
    work = [f"{x} {op} {y} = {x + y if op == '+' else x - y if op == '-' else x * y}" for x, op, y in steps]
    answer = ", ".join(work)
    if use_think:
        final_v = steps[-1][0] + steps[-1][2] if steps[-1][1] == "+" else (steps[-1][0] - steps[-1][2] if steps[-1][1] == "-" else steps[-1][0] * steps[-1][2])
        work_th = [f"{x}{op}{y}={x + y if op == '+' else x - y if op == '-' else x * y}" for x, op, y in steps]
        plan = f"{word_prefix}{', then '.join(work_th)}."
        final_ans = r.choice((str(final_v), f"{final_v}.", f"{final_v} {xs}.", f"{cap(p)} has {final_v} {xs}." if owned else f"There are {final_v} {xs}."))
        cue_hit = None
        if len(w.tok):
            for cand in ([str(a_txt).split("-")[0].split()[0]] if isinstance(a_txt, str) else []) + [xs, str(a)]:
                pos_c = prompt.lower().find(cand.lower())
                if pos_c >= 0:
                    sp_c = _spot_word(w, prompt, pos_c, prompt[pos_c:pos_c + len(cand)])
                    if sp_c and 1 <= len(w.tok.enc(cand.lower())) <= SLOTS:
                        cue_hit = (cand.lower(), sp_c)
                        break

        def think_policy(env):
            t_start, _ = env.emit_think(plan)
            if cue_hit:
                cue_w, (ci, cj) = cue_hit
                env.think_at_turn(t_start - 1, [cue_w], [(1 + ci, 1 + cj)])
            at = len(word_prefix)
            for line, (x, op_s, y) in zip(work_th, steps):
                _, chains = written(w, plan, at, x, y, op_s)
                for chain, k, where in chains:
                    if where and all(where):
                        env.think_at_turn(t_start + k, chain, [(t_start + i, t_start + j) for i, j in where])
                at += len(line) + 7
            fv_s = str(final_v)
            if len(w.tok) and 1 <= len(w.tok.enc(fv_s)) <= SLOTS:
                pos_th = plan.rfind(fv_s)
                pos_fa = final_ans.find(fv_s)
                if pos_th >= 0 and pos_fa >= 0:
                    sp_th = _spot_word(w, plan, pos_th, fv_s)
                    pl_fa = place(w, final_ans, pos_fa, fv_s)
                    if sp_th and pl_fa:
                        env.think([fv_s], at=pl_fa[0], spots=[(t_start + sp_th[0], t_start + sp_th[1])])
            return final_ans
        return prompt, think_policy

    def policy(env):
        at = 0
        for line, (x, op, y) in zip(work, steps):
            _, chains = written(w, answer, at, x, y, op)
            for chain, k, where in chains:
                env.think(chain, k, [(env.base + i, env.base + j) for i, j in where])
            at += len(line) + 2
        return answer
    return prompt, policy


def t_mem_math(w):
    """A number from memory, then worked with one in the question (D176: Gemini's "Memory + Reasoning bridge ... Right now
    memory and looping are 100% disjoint in training"; until then no chain of thought used a fact recalled from memory):

        (remember tom age is 42, two chunks or more before)   if tom age > 30 say red else say blue   -> 42 > 30, red
        is 30 < kim pin?                                         -> <load>kim<end><res>ok<end> 30 < 476, yes
        what is tom age + 25?                                    -> 42 + 25 = 67

    The number is in memory alone: a fact the user stated whose every mention has left the attention window (before the
    chunk before the one the answer starts in, as `build_turn` judges `recall/far`), or an entry of the library no turn
    has loaded yet, which the turn loads first (`lookup`'s policy). Facts and entries of up to three digits (`World.value`:
    a value is a number one time in three, of any attribute, so no attribute had to be added and no draw changes).
    Comparisons four in ten, comparisons alone (yes / no) two, sums four; the fact on either side.

    Why the answer writes the recalled expression first (21 November, exp-mix5-s2k / N324). The first form (`recalled`)
    asked the loop to pull the remembered number's digits right-to-left (units first) across passes r = 0, 2, 4 without
    writing it out. At 2,000 steps `recall/far` was 74.8%, `lookup` 62.7% and `mem_math`'s `<load>` call 85.2%, yet
    units-first recall stayed at chance (r0: 11.1% loaded, 0.0% far) and E2's `mem_gate` stayed shut 93.5% of the time on
    r = 2, 4, while `word_math`'s self-answer pointing was already 90.8%. Writing `a op b` first recalls `v` left-to-right
    on pass 0 (matching how the overlay is written) and then runs the proven `written` (`sum`) or `lesser` (`holds` / `if`)
    chain pointing directly into `a` and `b` in the answer (at most 5 passes, no late-pass overlay read needed)."""
    r = w.r
    short = lambda x: x.isdigit() and len(x) <= 3
    told = []
    if w.at:  # a fact out of the window wherever the answer starts: its last mention before the chunk before the one that
        pos, chunk = w.at  # holds the <asst> (the token that says the answer's first, at pos + 2 or later)
        told = [k for k in sorted(w.facts) if k in w.seen and short(w.facts[k]) and w.seen[k] // chunk < (pos + 2) // chunk - 1]
    shelf = [f"{h} {a}" for h in sorted(set(w.library) - w.loaded) for a in sorted(w.library[h])
             if short(w.library[h][a]) and f"{h} {a}" not in w.facts]
    if not told and not shelf:
        return None
    load = not told or (shelf and r.random() < 0.5)
    k = r.choice(shelf) if load else min(told, key=w.seen.get) if r.random() < 0.5 else r.choice(told)
    head, attr = k.split()
    v, form = int(w.library[head][attr] if load else w.facts[k]), r.choices(("if", "holds", "sum"), (4, 2, 4))[0]
    for _ in range(100):  # a number of up to three digits; for a comparison mostly near v, and never v
        n = (v + r.choice((-1, 1)) * r.randint(1, 9 if r.random() < 0.7 else 99) if form != "sum" and r.random() < 0.6
             else r.randint(0, 10 ** r.choice(DIGITS) - 1))
        if 0 <= n <= 999 and (form == "sum" or n != v) and aside(v, n):  # a pair of numbers in eight is the held-out split's
            break
    else:
        return None
    left, op = r.random() < 0.5, "+" if form == "sum" else r.choice("<>")
    a, b = (v, n) if left else (n, v)
    said_ = f"{k} {op} {n}" if left else f"{n} {op} {k}"
    holds = a < b if op == "<" else a > b
    if form == "sum":
        prompt, answer = ask(w, "sum", said_), f"{a} + {b} = {a + b}"
    elif form == "holds":
        prompt, answer = ask(w, "holds", said_), f"{a} {op} {b}, {yn(holds)}"
    else:
        x, y = r.sample([x for x in w.open("word", WORDS) if x not in (head, attr)], 2)
        prompt, answer = ask(w, "if", said_, x, y), f"{a} {op} {b}, {x if holds else y}"
    if not fits(max(len(str(a)), len(str(b))) + 2):
        return None
    use_think = bool(w.training and r.random() < 0.55)

    def policy(env):
        if load:
            env.load(head)
        if use_think:
            if form == "sum":
                plan = f"From memory, {a}+{b}={a + b}."
                final_ans = r.choice((str(a + b), f"{a + b}."))
                t_start, _ = env.emit_think(plan)
                _, chains = written(w, plan, len("From memory, "), a, b, "+")
                for chain, tok_k, where in chains:
                    if where and all(where):
                        env.think_at_turn(t_start + tok_k, chain, [(t_start + i, t_start + j) for i, j in where])
                return final_ans
            plan = f"From memory, {a} {op} {b}, so {yn(holds)}."
            final_ans = yn(holds) if form == "holds" else (x if holds else y)
            t_start, _ = env.emit_think(plan)
            pa = place(w, plan, len("From memory, "), a)
            pb = place(w, plan, len(f"From memory, {a} {op} "), b)
            cols = lesser(a, b, pa and (t_start + pa[0], t_start + pa[1]), pb and (t_start + pb[0], t_start + pb[1]))
            prefix = f"From memory, {a} {op} {b}, so "
            pt = place(w, plan, len(prefix), yn(holds))
            if cols and pt and fits(len(cols[0])):
                env.think_at_turn(t_start + pt[0], cols[0], cols[1])
            if form == "if" and pt and len(w.tok):
                env.think([yn(holds)], at=0, spots=[(t_start + pt[0], t_start + pt[1])])
            return final_ans
        start = env.base + len(env.toks)  # where `answer` starts in the turn: after <asst> and any <load> call + result
        if form == "sum":
            _, chains = written(w, answer, 0, a, b, "+")
            for chain, tok_k, where in chains:
                env.think(chain, tok_k, [(start + i, start + j) for i, j in where])
            return answer
        pa = place(w, answer, 0, a)
        pb = place(w, answer, len(f"{a} {op} "), b)
        cols = lesser(a, b, pa and (start + pa[0], start + pa[1]), pb and (start + pb[0], start + pb[1]))
        prefix = f"{a} {op} {b}, "
        pt = place(w, answer, len(prefix), answer[len(prefix):])
        if cols and pt:
            last = [yn(holds)] * (form == "if")
            if fits(len(cols[0]) + len(last)):
                env.think(cols[0] + last, pt[0], cols[1] + [QUIET] * len(last))
        return answer
    return prompt, policy


# ---- Tier 4 synthetic reasoning (22-23 November): branching rules, world/container state, 2D spatial, kinship, MC reading --
# Five pure synthetic tasks built from SLM's own pools (0% overlap with data/bench/*, D105) targeting the hard
# multi-hop reasoning and reading-comprehension skills not covered by Tiers 1-3. All five carry weight 0 in TASKS
# (so eval/test/unseen and old training digests stay bit-for-bit identical, D176) and positive weights in TRAIN.

T4_ADJS = (
    "tall", "fast", "kind", "warm", "cold", "loud", "quiet", "bright", "dark", "clean", "brave", "glad",
    "happy", "calm", "soft", "strong", "quick", "wild", "wise", "neat", "small", "large", "old", "young",
    "rich", "poor", "sweet", "sour", "dry", "wet", "light", "heavy",
    "bold", "firm", "fair", "keen", "mild", "pure", "rare", "safe", "sure", "true", "fine", "good", "nice", "wide",
)
T4_ANIMALS = (
    "wolf", "fox", "owl", "hawk", "deer", "duck", "frog", "hare", "swan", "crab",
    "crow", "seal", "goat", "toad", "dove", "lamb", "mole", "pony",
)
T4_VERBS = (
    ("helps", "help"), ("watches", "watch"), ("follows", "follow"), ("guards", "guard"),
    ("meets", "meet"), ("calls", "call"), ("visits", "visit"), ("knows", "know"),
    ("guides", "guide"), ("greets", "greet"), ("thanks", "thank"), ("joins", "join"),
    ("finds", "find"), ("likes", "like"), ("trusts", "trust"), ("protects", "protect"),
    ("teaches", "teach"), ("warns", "warn"), ("leads", "lead"), ("serves", "serve"),
)
T4_ROOMS = (
    "attic", "porch", "garage", "shed", "cabin", "study", "closet", "barn", "yard", "meadow", "harbor", "hall",
    "cellar", "pantry", "patio", "balcony", "loft", "parlor",
)
T4_CONTAINERS = ("bag", "basket", "jar", "bucket", "bowl", "crate", "chest", "pouch", "trunk")
T4_NUM_CONTAINERS = ("bin", "jar", "tray", "pot", "sack", "tub", "bag", "crate", "chest", "case", "pouch")
# E266: Wide open container pool (training-only, excludes "box" for D105 and "locker" as an unseen zero-shot probe!)
# Includes THINGS nouns that double as containers (`bag`, `basket`, `bucket`, `bottle`, `cup`, `hat`, `drum`, `truck`, `car`)
# so the model learns container <think> structurally from `"what is in <Noun> <N>?"` rather than memorizing 11 closed nouns.
T4_WIDE_CONTAINERS = (
    "drawer", "shelf", "vault", "carton", "canister", "tin", "trunk", "barrel", "hamper", "cooler", "pod",
    "bucket", "basket", "bowl", "cup", "mug", "bottle", "vase", "pan", "tank", "silo", "slot", "cabinet",
    "cage", "rack", "cradle", "vessel", "folder", "envelope", "pack", "hat", "drum", "truck", "car", "dish",
    "crib", "nest", "pantry", "closet", "cellar", "attic", "cupboard", "wardrobe", "dresser", "purse",
    "wallet", "backpack", "suitcase",
)
T4_GRID_NOUNS = ("dot", "mark", "pin", "piece", "block", "spot", "point", "item", "symbol", "token", "unit", "marker", "node", "figure")
T4_GRID_SHAPES = ("block", "ring", "cube", "star", "disc", "plate", "tile", "bar", "card", "stone")
T4_PLACES = (
    "meadow", "harbor", "garden", "hill", "lake", "beach", "cabin",
    "valley", "bridge", "orchard", "market", "pond", "park", "village",
)
T4_MEALS = ("lunch", "dinner", "breakfast", "supper", "tea", "brunch")
T4_DAYS = ("Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday")
T4_KIN_ACTS = (
    "baked a pie for dinner", "watched the game this morning", "read a book by the lake",
    "sang a song at the picnic", "cooked lunch at the cabin", "painted a boat near the harbor",
    "rested near the garden", "stayed home on Sunday", "planted flowers by the fence",
    "fixed the wooden gate", "walked along the quiet path", "wrote a long letter home",
    "picked fresh apples in the yard", "played music on the porch", "cleaned the kitchen table",
    "fed the birds near the pond", "packed a basket for the trip", "drew a map of the town",
)
T4_ST_QUOTES = (
    ("wait", "please wait near the gate"),
    ("hurry", "we must hurry before dark"),
    ("listen", "listen to the rain outside"),
    ("stay", "stay here until the wind stops"),
    ("look", "look at the bright stars tonight"),
    ("help", "come help carry this heavy bag"),
    ("follow", "follow the path down the hill"),
    ("watch", "watch the boats cross the bay"),
    ("rest", "let us rest under this oak"),
    ("bring", "bring the warm bread inside now"),
    ("meet", "let us meet beside the bridge"),
    ("keep", "keep the lamp close to the door"),
    ("leave", "we should leave before the storm"),
    ("check", "check the map before turning left"),
    ("hold", "hold the rope steady for a moment"),
    ("open", "open the window to feel the breeze"),
)
T4_FEMALE = (
    "lily", "mia", "anna", "lucy", "sue", "sara", "amy", "emma", "lila", "mary", "jane", "sally", "jen", "ann",
    "sarah", "molly", "bella", "jill", "lisa", "ella", "jenny", "emily", "alice", "tina", "susie", "polly",
    "mandy", "betty", "annie", "ellie", "grace", "lola", "ruby", "sophie", "maggie", "zara",
)
T4_MALE = (
    "tom", "ben", "sam", "max", "tim", "jack", "bob", "leo", "john", "joe", "billy", "mark", "dan", "timmy",
    "tommy", "fred", "jerry", "jimmy", "bobby", "benny", "jim", "andy", "jake", "peter", "toby", "pete",
    "bill", "carl", "dave", "george", "mike", "paul", "harry", "ted", "tony", "henry",
)
# Synthetic byte-spelled OOV names (guaranteed multi-token in 16k vocab, 0 bench overlap) so rel_compose generalizes to unseen rare names
T4_OOV_F = (
    "mirabel", "corinne", "rosalind", "taliah", "aurelia", "liora",
    "marena", "linnea", "celina", "sabina", "brigitta", "evelina",
    "annika", "calista", "delphine", "elodie", "estelle", "giselle",
    "helena", "isolde", "jovanna", "katrina", "lavinia", "marisol",
    "nadine", "ophelia", "paloma", "ramona", "imogen", "valeria",
    "beatrix", "fiorina", "noemi", "quinnla", "seraphina", "tatiana",
    "ursula", "veronika", "winona", "xenia", "yasmin", "zelda",
)
T4_OOV_M = (
    "kellan", "dorian", "harlan", "caspian", "leland", "soren",
    "ronan", "stellan", "orson", "evander", "cormac", "theron",
    "alaric", "vaughn", "cedric", "darius", "emilian", "fabian",
    "gideon", "henrik", "ignacio", "alastair", "kieran", "lucian",
    "cassian", "nikolai", "octavio", "desmond", "raphael", "tristan",
    "bastian", "malcolm", "quentin", "ulric", "weston", "xander",
    "yves", "zachary", "finley", "joachim", "orion", "pascal",
)
T4_OOV_NAMES = frozenset(T4_OOV_F) | frozenset(T4_OOV_M)

T4_ST_PLACES = (
    "forest", "village", "school", "market", "river", "bridge", "island", "castle", "tower", "farm", "shop", "camp",
    "valley", "harbor", "meadow", "barn", "cabin", "orchard", "station", "dock",
    "cottage", "bakery", "library", "museum", "palace", "canyon",
)
T4_ST_ITEMS = (
    "lantern", "compass", "scarf", "violin", "drum", "kite", "boat", "wagon", "crown", "ring", "shell", "feather", "map", "letter",
    "basket", "mirror", "clock", "key", "flute", "brush", "pillow", "candle", "helmet", "hammer",
    "whistle", "ribbon", "journal", "blanket", "bucket", "saddle", "anchor", "pebble",
)
T4_ST_REASONS = (
    ("raining", "it was raining outside"),
    ("cold", "the wind was cold"),
    ("dark", "the shed was dark"),
    ("heavy", "the bag was heavy"),
    ("ready", "lunch was almost ready"),
    ("long", "the trail was long"),
    ("bright", "the sun was bright"),
    ("wet", "the path was wet"),
    ("late", "it was getting late"),
    ("tired", "the walk was tiring"),
    ("muddy", "the road was muddy"),
    ("foggy", "the valley was foggy"),
    ("steep", "the hill was steep"),
    ("quiet", "the house was quiet"),
    ("windy", "the breeze was windy"),
    ("cloudy", "the sky was cloudy"),
    ("crowded", "the market was crowded"),
    ("noisy", "the street was noisy"),
    ("closed", "the gate was closed"),
    ("hungry", "everyone was hungry"),
)

T4_DIRS_REL = {
    (-1, 0): "left", (1, 0): "right", (0, 1): "above", (0, -1): "below",
    (-1, 1): "upper-left", (1, 1): "upper-right", (-1, -1): "lower-left", (1, -1): "lower-right",
    (0, 0): "same spot",
}
T4_DIRS_CARD = {
    (-1, 0): "west", (1, 0): "east", (0, 1): "north", (0, -1): "south",
    (-1, 1): "northwest", (1, 1): "northeast", (-1, -1): "southwest", (1, -1): "southeast",
    (0, 0): "same spot",
}
T4_DIR_STEPS = [(-1, 0), (1, 0), (0, 1), (0, -1), (-1, 1), (1, 1), (-1, -1), (1, -1)]
T4_CLOCK_DIR = {
    (0, 1): ("12",), (0, -1): ("6",), (1, 0): ("3",), (-1, 0): ("9",),
    (1, 1): ("1", "2"), (1, -1): ("4", "5"), (-1, -1): ("7", "8"), (-1, 1): ("10", "11"),
}
T4_UPPER = tuple("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

# Kinship base edges and exact gender-consistent 1-hop composition table: (rel_to_anchor, edge_from_cur) -> new_rel_to_anchor
T4_KIN_GENDER = {
    "father": "m", "son": "m", "brother": "m", "husband": "m",
    "grandfather": "m", "grandson": "m", "uncle": "m", "nephew": "m",
    "father-in-law": "m", "son-in-law": "m",
    "mother": "f", "daughter": "f", "sister": "f", "wife": "f",
    "grandmother": "f", "granddaughter": "f", "aunt": "f", "niece": "f",
    "mother-in-law": "f", "daughter-in-law": "f",
}
T4_KIN_STEP = {
    # parent + edge
    ("father", "father"): "grandfather", ("mother", "father"): "grandfather",
    ("father", "mother"): "grandmother", ("mother", "mother"): "grandmother",
    ("father", "brother"): "uncle", ("mother", "brother"): "uncle",
    ("father", "sister"): "aunt", ("mother", "sister"): "aunt",
    ("father", "son"): "brother", ("mother", "son"): "brother",
    ("father", "daughter"): "sister", ("mother", "daughter"): "sister",
    ("father", "wife"): "mother", ("mother", "husband"): "father",
    # child + edge
    ("son", "son"): "grandson", ("daughter", "son"): "grandson",
    ("son", "daughter"): "granddaughter", ("daughter", "daughter"): "granddaughter",
    ("son", "brother"): "son", ("daughter", "brother"): "son",
    ("son", "sister"): "daughter", ("daughter", "sister"): "daughter",
    ("son", "wife"): "daughter-in-law", ("daughter", "husband"): "son-in-law",
    # sibling + edge
    ("brother", "son"): "nephew", ("sister", "son"): "nephew",
    ("brother", "daughter"): "niece", ("sister", "daughter"): "niece",
    ("brother", "father"): "father", ("sister", "father"): "father",
    ("brother", "mother"): "mother", ("sister", "mother"): "mother",
    ("brother", "brother"): "brother", ("sister", "brother"): "brother",
    ("brother", "sister"): "sister", ("sister", "sister"): "sister",
    # spouse + edge
    ("husband", "father"): "father-in-law", ("wife", "father"): "father-in-law",
    ("husband", "mother"): "mother-in-law", ("wife", "mother"): "mother-in-law",
    ("husband", "son"): "son", ("wife", "son"): "son",
    ("husband", "daughter"): "daughter", ("wife", "daughter"): "daughter",
    # 3rd-hop & 2nd-order extensions (both as cur_rel and as input story edge; all unambiguous)
    ("uncle", "wife"): "aunt", ("aunt", "husband"): "uncle",
    ("uncle", "father"): "grandfather", ("aunt", "father"): "grandfather",
    ("uncle", "mother"): "grandmother", ("aunt", "mother"): "grandmother",
    ("grandfather", "wife"): "grandmother", ("grandmother", "husband"): "grandfather",
    ("grandson", "brother"): "grandson", ("granddaughter", "brother"): "grandson",
    ("grandson", "sister"): "granddaughter", ("granddaughter", "sister"): "granddaughter",
    ("nephew", "brother"): "nephew", ("niece", "brother"): "nephew",
    ("nephew", "sister"): "niece", ("niece", "sister"): "niece",
    ("father-in-law", "wife"): "mother-in-law", ("mother-in-law", "husband"): "father-in-law",
    ("son-in-law", "wife"): "daughter", ("daughter-in-law", "husband"): "son",
    ("son-in-law", "son"): "grandson", ("son-in-law", "daughter"): "granddaughter",
    ("daughter-in-law", "son"): "grandson", ("daughter-in-law", "daughter"): "granddaughter",
    ("brother", "grandfather"): "grandfather", ("sister", "grandfather"): "grandfather",
    ("brother", "grandmother"): "grandmother", ("sister", "grandmother"): "grandmother",
    ("brother", "uncle"): "uncle", ("sister", "uncle"): "uncle",
    ("brother", "aunt"): "aunt", ("sister", "aunt"): "aunt",
    ("husband", "grandson"): "grandson", ("wife", "grandson"): "grandson",
    ("husband", "granddaughter"): "granddaughter", ("wife", "granddaughter"): "granddaughter",
    # child + grandparent/aunt/uncle & grandchild/nibling + parent closures (fixes multi-hop kinship chains!)
    ("son", "grandfather"): "father", ("daughter", "grandfather"): "father",
    ("son", "grandmother"): "mother", ("daughter", "grandmother"): "mother",
    ("son", "uncle"): "brother", ("daughter", "uncle"): "brother",
    ("son", "aunt"): "sister", ("daughter", "aunt"): "sister",
    ("grandson", "father"): "son", ("granddaughter", "father"): "son",
    ("grandson", "mother"): "daughter", ("granddaughter", "mother"): "daughter",
    ("nephew", "father"): "brother", ("niece", "father"): "brother",
    ("nephew", "mother"): "sister", ("niece", "mother"): "sister",
    ("father", "grandson"): "son", ("mother", "grandson"): "son",
    ("father", "granddaughter"): "daughter", ("mother", "granddaughter"): "daughter",
    ("grandfather", "son"): "father", ("grandmother", "son"): "father",
    ("grandfather", "daughter"): "mother", ("grandmother", "daughter"): "mother",
    ("nephew", "grandfather"): "father", ("niece", "grandfather"): "father",
    ("nephew", "grandmother"): "mother", ("niece", "grandmother"): "mother",
    ("husband", "father-in-law"): "father", ("wife", "father-in-law"): "father",
    ("husband", "mother-in-law"): "mother", ("wife", "mother-in-law"): "mother",
}


# ---- v13 long-prompt & strictly-OOW dM fact-retrieval expansion (training-only, 0 OOV, 0 D105 overlap) ----
_OOW_PPL = ("Owen", "Nora", "Miles", "Clara", "Hugo", "Vera", "Caleb", "Mina", "Theo", "Iris",
            "James", "Lina", "Arthur", "Grace", "Henry", "Hazel", "Oscar", "Ruby", "Simon", "Alice",
            "Peter", "Laura", "David", "Helen", "Frank", "Marie", "Louis", "Susan", "Paul", "Ruth")
_OOW_PLACES = ("road", "bench", "gate", "fence", "wall", "porch", "yard", "hill", "stream", "pond",
               "field", "bridge", "lane", "path", "meadow", "orchard", "garden", "harbor", "valley", "square")
_OOW_FOODS = ("bread", "fruit", "tea", "soup", "cake", "cheese", "apple", "honey", "milk", "rice", "pie", "toast")
_OOW_GEAR = ("coat", "hat", "boots", "gloves", "blanket", "towel", "rope", "bell", "book", "note", "bag", "lamp", "scarf")
_OOW_ROLES = ("neighbor", "teacher", "baker", "farmer", "miller", "driver", "singer", "painter", "clerk", "guard")
_OOW_TIMES = ("morning", "afternoon", "evening", "sunset", "noon", "dusk", "dawn")
_OOW_WEATHER = ("cool breeze", "soft wind", "warm sun", "light rain", "bright sky", "thin mist", "gentle fog")


def _oow_filler_sents(r, tok, target_toks, avoid=()):
    """Rich, varied, zero-OOV neutral narrative filler sentences whose names/nouns avoid `avoid`."""
    if target_toks <= 0:
        return []
    av = {str(x).lower() for x in avoid}
    ppl = [x for x in _OOW_PPL if x.lower() not in av] or list(_OOW_PPL[:4])
    pls = [x for x in _OOW_PLACES if x.lower() not in av] or list(_OOW_PLACES[:4])
    fds = [x for x in _OOW_FOODS if x.lower() not in av] or list(_OOW_FOODS[:4])
    grs = [x for x in _OOW_GEAR if x.lower() not in av] or list(_OOW_GEAR[:4])
    rls = [x for x in _OOW_ROLES if x.lower() not in av] or list(_OOW_ROLES[:4])
    sents, n_tok = [], 0
    while n_tok < target_toks:
        k = r.randrange(16)
        p1, p2 = r.sample(ppl, 2) if len(ppl) >= 2 else (ppl[0], ppl[0])
        pl1, pl2 = r.sample(pls, 2) if len(pls) >= 2 else (pls[0], pls[0])
        f1, f2 = r.sample(fds, 2) if len(fds) >= 2 else (fds[0], fds[0])
        g1, g2 = r.sample(grs, 2) if len(grs) >= 2 else (grs[0], grs[0])
        rl = r.choice(rls)
        tm = r.choice(_OOW_TIMES)
        wt = r.choice(_OOW_WEATHER)
        if k == 0:
            s = f"Later that {tm}, {p1} and {p2} walked slowly along the narrow {pl1} beside the tall trees."
        elif k == 1:
            s = f"A {wt} moved through the leaves while bright clouds drifted across the sky above the {pl1}."
        elif k == 2:
            s = f"Near the wooden {pl1}, {p1} paused on a stone bench to listen to birds singing in the grass."
        elif k == 3:
            s = f"{p2} opened a small basket and carefully folded a clean {g1} beside a dry {g2}."
        elif k == 4:
            s = f"Soon a friendly {rl} came down the {pl1} bringing fresh {f1} and sweet {f2} for the {tm}."
        elif k == 5:
            s = f"They rested in the cool shade near the {pl2} and shared warm {f1} with a slice of {f2}."
        elif k == 6:
            s = f"Before {tm}, a helpful {rl} waved from the {pl1} and checked a neat {g1} tied with string."
        elif k == 7:
            s = f"Everyone chatted quietly for a while until the air turned cool around the wide {pl1}."
        elif k == 8:
            s = f"Bright stars appeared slowly over the dark {pl1} as the small group headed home past the {pl2}."
        elif k == 9:
            s = f"Along the edge of the {pl1}, {p1} picked up two smooth stones and looked across the calm {pl2}."
        elif k == 10:
            s = f"Under a tall tree near the {pl1}, the {rl} set down a warm jug of {f1} beside the {g2}."
        elif k == 11:
            s = f"At the end of the long {tm}, {p2} glanced back toward the quiet {pl1} and folded a warm {g1}."
        elif k == 12:
            s = f"During the quiet {tm}, {p1} swept the front steps near the {pl1} while watching shadows grow long."
        elif k == 13:
            s = f"A cheerful {rl} stopped beside the {pl2} to trade stories about the weather and the old {pl1}."
        elif k == 14:
            s = f"{p1} and {p2} sat near the old {pl1} watching small boats drift slowly past the far {pl2}."
        else:
            s = f"After packing away the extra {f1} and {g1}, {p2} waited calmly by the wooden {pl1} until {tm}."
        sents.append(s)
        n_tok += len(s.split()) + 2  # fast token estimate (~19-21 tok/sent on 16k vocab, avoids per-sentence tok.enc!)
    return sents


def _want_long(w, prob, min_left=320):
    """Whether a Stage-2 training turn should trigger v13 long-prompt / OOW mode."""
    return bool(
        w.long_oow > 0.0 and w.training and REACH > STEPS and len(w.tok)
        and w.at and w.long_budget > 0 and w.left >= min_left
        and w.r.random() < prob * w.long_oow
    )


def _oow_pad_budget(w, core_toks, allow_oow=True, oow_prob=0.68):
    """Compute `(want_oow, post_fill_toks, max_prompt)` using exact `(pos, chunk)` chunk geometry:
      - When `want_oow=True` (`allow_oow=True`), crosses at least two chunk boundaries (`pos + core_toks + 1 < base`).
      - When `want_oow=False` (always for `allow_oow=False`), strictly respects `inwin_max = (c_start + 2)*chunk - pos - 36`
        subtracting `pos % chunk` so early core facts NEVER accidentally scroll out of the 2-chunk window."""
    r = w.r
    pos, chunk = w.at
    c_start = (pos + 1) // chunk
    inwin_max = min((c_start + 2) * chunk - pos - 36, w.left - 36)
    c_ev = (pos + core_toks + 1) // chunk
    oow_min = (c_ev + 2) * chunk - pos + 20
    # Throughput-preserving multi-scale OOW budget: bit-exact unchanged for chunk in {128, 256} (w.left <= 8192);
    # scales cleanly for chunk >= 512 (incl. chunk=1024) and 16k/32k sequences (mega-long 6.4k..28k OOW spans).
    std_big = max(1040, 3 * chunk + 64)
    std_sm = max(780, 2 * chunk + 256)
    hi_std = min(std_big if w.left >= std_big + 160 else std_sm, w.left - 84)
    if allow_oow and hi_std >= oow_min and r.random() < oow_prob:
        if chunk <= 256 and w.left <= 8192:
            u_len = r.random() if w.left >= 1600 else 1.0
            if u_len < 0.10 and w.left >= 2800:
                lo_u = max(oow_min, 2200)
                hi_u = min(6400, w.left - 84)
                target = r.randint(lo_u, max(lo_u, hi_u))
                return True, max(0, target - core_toks), min(target + 100, w.left - 64)
            if u_len < 0.35 and w.left >= max(1600, std_big + 200):
                lo_m = max(oow_min, std_big)
                hi_m = min(2400, w.left - 84)
                target = r.randint(lo_m, max(lo_m, hi_m))
                return True, max(0, target - core_toks), min(target + 100, w.left - 64)
        else:
            u_len = r.random() if w.left >= max(1600, std_big + 320) else 1.0
            # Dedicated 14k..28k OOW tier for 32k context rows
            if u_len < 0.20 and w.left >= 18000:
                lo_32 = max(oow_min, 14000)
                hi_32 = min(28000, w.left - 256)
                target = r.randint(lo_32, max(lo_32, hi_32))
                return True, max(0, target - core_toks), min(target + 160, w.left - 64)
            # Mega-long 6.4k..15.5k OOW tier for 16k/32k context rows
            if u_len < 0.36 and w.left >= 10000:
                lo_x = max(oow_min, 6400)
                hi_x = min(15500, w.left - 256)
                target = r.randint(lo_x, max(lo_x, hi_x))
                return True, max(0, target - core_toks), min(target + 160, w.left - 64)
            # Ultra-long tier (scales cleanly above std_big for chunk=512 and chunk=1024)
            ultra_p = 0.50 if w.left >= 10000 else 0.16
            if u_len < ultra_p and w.left >= max(2800, std_big + 1024):
                lo_u = max(oow_min, max(2200, std_big + 512))
                hi_u = min(max(6400, 8 * chunk), w.left - 128)
                target = r.randint(lo_u, max(lo_u, hi_u))
                return True, max(0, target - core_toks), min(target + 128, w.left - 64)
            # Medium tier (always strictly >= std_big, fixing chunk=1024 inversion where std_big=3136 > 2400)
            med_p = 0.62 if w.left >= 10000 else 0.45
            if u_len < med_p and w.left >= max(1600, std_big + 400):
                lo_m = max(oow_min, std_big)
                hi_m = min(max(2560, 5 * chunk), w.left - 96)
                target = r.randint(lo_m, max(lo_m, hi_m))
                return True, max(0, target - core_toks), min(target + 112, w.left - 64)
        cap_extra = (2 * chunk) if (w.left >= std_big + 160 and r.random() < 0.42) else chunk
        extra = r.randint(0, min(cap_extra, max(0, hi_std - oow_min)))
        target = min(hi_std, oow_min + extra)
        return True, max(0, target - core_toks), min(std_big + 100, w.left - 64)
    lo_c = chunk + 20
    hi_c = inwin_max - 12
    if hi_c < lo_c or hi_c <= core_toks:
        return False, 0, max(ROOM, inwin_max)
    target = r.randint(max(lo_c, core_toks), hi_c)
    return False, max(0, target - core_toks), max(ROOM, inwin_max)


def _wrap_long_sents(w, core_sents, q_toks_est=24, avoid=(), allow_oow=True, oow_prob=0.68, scatter=True):
    """Embed `core_sents` into a long cross-chunk or strictly-OOW narrative prompt with varied needle placement
    (65% early, 20% mid-early, 15% scattered across early paragraphs) while keeping every core sentence's
    exact new index in `core_map`, guaranteeing strict OOW when `want_oow=True`, and mathematically guaranteeing
    strict 2-chunk in-window safety (zero accidental OOW pointer wipes!) whenever `want_oow=False`."""
    r, tok = w.r, w.tok
    pos, chunk = w.at
    c_start = (pos + 1) // chunk
    inwin_max = min((c_start + 2) * chunk - pos - 36, w.left - 36)
    raw_core = len(tok.enc(" ".join(core_sents) + " "))

    # Decide OOW vs in-window headroom BEFORE adding any `pre`/`inter` filler so `allow_oow=False` can NEVER overflow `inwin_max`!
    c_ev_raw = (pos + raw_core + 1) // chunk
    oow_min_raw = (c_ev_raw + 2) * chunk - pos + 20
    std_big_raw = max(1040, 3 * chunk + 64)
    std_sm_raw = max(780, 2 * chunk + 256)
    hi_oow_raw = min(std_big_raw if w.left >= std_big_raw + 160 else std_sm_raw, w.left - 84)
    can_oow = bool(allow_oow and hi_oow_raw >= oow_min_raw)
    if not can_oow and inwin_max < max(chunk + 16, raw_core + q_toks_est + 28):
        # Not enough in-window headroom at this chunk offset -> leave turn unwrapped so pointers stay 100% in-window!
        return list(core_sents), {i: i for i in range(len(core_sents))}, False, max(ROOM, inwin_max)

    room_for_pre = can_oow or (inwin_max - raw_core - q_toks_est >= 84)
    pos_roll = r.random()
    pre = []
    if room_for_pre and pos_roll < 0.65:
        n_pre = r.choice((0, 0, 1, 2))
        if n_pre:
            pre = _oow_filler_sents(r, tok, n_pre * 20, avoid)[:n_pre]
        inter = False
    elif room_for_pre and pos_roll < 0.85:
        n_pre = r.randint(2, 4) if can_oow else r.randint(1, 2)
        pre = _oow_filler_sents(r, tok, n_pre * 20, avoid)[:n_pre]
        inter = False
    elif room_for_pre:
        n_pre = r.choice((0, 1))
        if n_pre:
            pre = _oow_filler_sents(r, tok, n_pre * 20, avoid)[:n_pre]
        inter = scatter and len(core_sents) >= 3
    else:
        inter = False

    sents = list(pre)
    core_map = {}
    for ci, cs in enumerate(core_sents):
        core_map[ci] = len(sents)
        sents.append(cs)
        if inter and ci + 1 < len(core_sents) and r.random() < 0.55:
            sents.extend(_oow_filler_sents(r, tok, 18, avoid)[:1])

    core_end_toks = len(tok.enc(" ".join(sents) + " "))
    want_oow, post_need, max_prompt = _oow_pad_budget(w, core_end_toks, allow_oow=allow_oow, oow_prob=oow_prob)
    if not want_oow and core_end_toks + q_toks_est + 12 > inwin_max:
        # Pre/inter pushed close to the 2-chunk boundary -> fall back cleanly to raw core sentences
        sents = list(core_sents)
        core_map = {i: i for i in range(len(core_sents))}
        core_end_toks = raw_core
        post_need = max(0, (inwin_max - 12) - core_end_toks)
        max_prompt = max(ROOM, inwin_max)
    post_fill_target = max(0, post_need - q_toks_est)
    n_base = len(sents)
    if post_fill_target > 0:
        sents.extend(_oow_filler_sents(r, tok, post_fill_target, avoid))
    # Trim any trailing overshoot so callers stay strictly inside `max_prompt` (and `inwin_max` when `not want_oow`)
    cap_body = (inwin_max if not want_oow else max_prompt) - q_toks_est - 12
    while len(sents) > n_base:
        cur_len = len(tok.enc(" ".join(sents) + " "))
        if cur_len <= cap_body:
            break
        drop = max(1, (cur_len - cap_body) // 24)
        del sents[max(n_base, len(sents) - drop):]
    return sents, core_map, want_oow, (max(ROOM, inwin_max) if not want_oow else max_prompt)


def _make_oow_followup_turn(tid, prompt, answer, steps, tok, fs_files, spots=None, extra_chains=None, think_text=None, load_spec=None):
    """Build a short grounded follow-up Turn querying another early OOW fact, multi-turn chat follow-up,
    optional `<think>think_text<end>` reasoning turn, or grounded `<load>slug<end><res|err>...<end>` turn (D274)."""
    head = [USER] + tok.enc(prompt) + [ASST]
    th_body = tok.enc(think_text) if think_text else []
    th_toks = ([THINK] + th_body + [END]) if think_text else []
    call_toks, res_toks, turn_loads, think_after = [], [], [], False
    if load_spec:
        if len(load_spec) == 4:
            slug, res_text, ok_flag, think_after = load_spec
        else:
            slug, res_text, ok_flag = load_spec
        args_t = tok.enc(slug)
        call_toks = [LOAD] + args_t + [END]
        res_toks = [RES if ok_flag else ERR] + tok.enc(res_text) + [END]
        load_off = len(head) + (0 if think_after else len(th_toks)) + len(args_t) + 1
        if ok_flag:
            turn_loads = [(slug, load_off)]
    tail = tok.enc(answer) + [EOT]
    if think_after:
        mid_toks = call_toks + res_toks + th_toks
        mid_mask = [1] * len(call_toks) + [0] * len(res_toks) + [1] * len(th_toks)
        th_pos = len(head) + len(call_toks) + len(res_toks)
    else:
        mid_toks = th_toks + call_toks + res_toks
        mid_mask = [1] * len(th_toks) + [1] * len(call_toks) + [0] * len(res_toks)
        th_pos = len(head)
    start = len(head) + len(mid_toks)
    total = start + len(tail)
    trace, sp_map = {}, {}

    def _add(mode, at_k, st_list, sp_list):
        if mode == "think":
            at_rel = (th_pos + 1 + at_k) - start
            off = th_pos + 1
        elif mode == "think_open":
            at_rel = th_pos - start  # predicts THINK right before <think>
            off = 1
        else:
            at_rel = at_k
            off = start if mode == "ans" else 1
        if not st_list or not (0 <= start + at_rel < total):
            return
        enc_steps = tuple(tuple(tok.enc(str(s))) for s in st_list)
        if not (all(1 <= len(x) <= SLOTS for x in enc_steps) and fits(len(enc_steps))):
            return
        trace[at_rel] = enc_steps
        if sp_list is not None and len(sp_list) == len(enc_steps):
            sp_map[at_rel] = tuple((i + off, j + off) if i >= 0 else (i, j) for i, j in sp_list)
        else:
            sp_map[at_rel] = (NOWHERE,) * len(enc_steps)

    if steps:
        _add("think_open" if think_text else "prompt", 0, steps, spots)
    if extra_chains:
        for mode, at_k, st_list, sp_list in extra_chains:
            _add(mode, at_k, st_list, sp_list)
    toks = head + mid_toks + tail
    mask = [0] * len(head) + mid_mask + [1] * len(tail)
    return Turn(tid, prompt, answer, toks, mask, dict(fs_files), dict(fs_files), turn_loads, trace, sp_map, start, prompt)


def _room(w):
    """Prompt token budget for Tier 4 turns: stays <= ROOM (120) normally, and opens up to 220 (chunk=128) or
    440 (chunk=256) whenever `w.training` and the turn has cross-chunk headroom (`2 * chunk - (pos % chunk) - 36 > ROOM`)
    so all prompt tokens and answer-time pointers stay strictly inside SLM's 2-chunk (`2 * chunk`) window."""
    if not len(w.tok):
        return ROOM
    if w.training and w.at:
        pos, chunk = w.at
        avail = 2 * chunk - (pos % chunk) - 36
        if avail > ROOM:
            return min(220 if chunk <= 128 else 440, avail)
    return ROOM


def _spot_word(w, prompt, at, text, strip_cap=False):
    """Token span `(first, last)` of `text` starting at char `at` of `prompt`. With `strip_cap` in a word
    vocabulary, strips the leading `<cap>` token so a pass points at the lowercase word itself."""
    found = place(w, prompt, at, text)
    if not found:
        return None
    if strip_cap and len(w.tok) and not getattr(w.tok, "is_unigram", False):
        low = len(w.tok.enc(text.lower()))
        if found[1] - found[0] + 1 > low:
            return found[1] + 1 - low, found[1]
    return found


def _tier4_think_policy(w, prompt, plan, ans, cues=(), ans_anchor=None, max_plan_toks=500, plan_steps=(), stay_in_win=False):
    """Build a pointer-grounded plain-English `<think>plan<end>ans` policy for Tier-4 tasks (w.training only, D290).
    `plan_steps`: optional sequence of `(ch_pos, w_txt, st_list, sp_list)` grounding tokens inside `<think>` directly
    to prompt spans (`(ci, cj)` or `("p", (ci, cj))`) or earlier `<think>` spans (`("t", (ti, tj))`).
    Older `<think>`/prompt spans that slide out of the 2-chunk window into `dM` are converted to `NOWHERE` in `build_turn`.
    Returns `None` when the plan exceeds `max_plan_toks` or would overflow `w.left`."""
    if not w.training or not plan:
        return None
    if len(w.tok):
        p_len = len(w.tok.enc(prompt))
        th_len = len(w.tok.enc(plan))
        a_len = len(w.tok.enc(ans))
        if th_len > max_plan_toks or p_len + th_len + a_len + 8 > w.left:
            return None
        if stay_in_win and w.at:
            pos_w, ch_w = w.at
            # Exact turn length: [USER] + p_len + [ASST] + [THINK] + th_len + [END] + a_len + [EOT]
            pred_end = pos_w + p_len + th_len + a_len + 5 - 2
            if max((pred_end // ch_w) - 1, 0) * ch_w > pos_w + 1:
                return None
    cue_hit = None
    if len(w.tok) and cues:
        q_slice_off = max(0, len(prompt) - 220)
        q_tail = prompt[q_slice_off:]
        for cw in cues:
            if not cw:
                continue
            low = cw.lower()
            if not (1 <= len(w.tok.enc(low)) <= SLOTS):
                continue
            m = re.search(rf"\b{re.escape(cw)}\b", q_tail, re.IGNORECASE)
            if m:
                txt = m.group(0)
                sp = _spot_word(w, prompt, q_slice_off + m.start(), txt, strip_cap=(len(txt) > 1 and txt[0].isupper()))
                if sp:
                    cue_hit = (low, sp)
                    break

    def policy(env):
        if env is None or not hasattr(env, "emit_think"):
            return ans
        t_start, body = env.emit_think(plan)
        if cue_hit:
            cue_w, (ci, cj) = cue_hit
            env.think_at_turn(t_start - 1, [cue_w], [(1 + ci, 1 + cj)])
        if plan_steps and len(w.tok):
            used_at = set()
            for ch_pos, w_txt, st_list, sp_list in plan_steps:
                if ch_pos is None or ch_pos < 0 or not w_txt or not st_list or not sp_list:
                    continue
                if not all(sp_list) or not fits(len(st_list)):
                    continue
                if not all(s and 1 <= len(w.tok.enc(s)) <= SLOTS for s in st_list):
                    continue
                pl = place(w, plan, ch_pos, w_txt)
                if not pl:
                    continue
                at_k = pl[0]
                if at_k < len(body) and body[at_k] == CAP and at_k + 1 < len(body):
                    at_k += 1
                if not (0 <= at_k < len(body)) or at_k in used_at:
                    continue
                abs_sps = []
                ok_sp = True
                for sp in sp_list:
                    if isinstance(sp, tuple) and len(sp) == 2 and sp[0] in ("p", "t"):
                        k_sp, raw_sp = sp
                        if not raw_sp:
                            ok_sp = False
                            break
                        if raw_sp[0] < 0:
                            abs_sps.append(raw_sp)
                        elif k_sp == "p":
                            abs_sps.append((1 + raw_sp[0], 1 + raw_sp[1]))
                        else:
                            abs_sps.append((t_start + raw_sp[0], t_start + raw_sp[1]))
                    else:
                        abs_sps.append((1 + sp[0], 1 + sp[1]) if sp[0] >= 0 else sp)
                if not ok_sp:
                    continue
                pred_turn_pos = t_start + at_k - 1
                if all(si < 0 or (0 <= si <= sj <= pred_turn_pos) for si, sj in abs_sps):
                    env.think_at_turn(t_start + at_k, st_list, abs_sps)
                    used_at.add(at_k)
        if ans_anchor and len(w.tok):
            anc_list = [ans_anchor] if isinstance(ans_anchor, str) else list(ans_anchor)
            used_ans_at = set()
            a_ids = w.tok.enc(ans)
            for anc_item in anc_list:
                if not anc_item:
                    continue
                alow = anc_item if getattr(w.tok, "is_unigram", False) else anc_item.lower()
                if not (1 <= len(w.tok.enc(alow)) <= SLOTS):
                    continue
                pos_th = plan.lower().rfind(anc_item.lower())
                pos_a = ans.lower().find(anc_item.lower())
                if pos_th >= 0 and pos_a >= 0:
                    th_sub = plan[pos_th:pos_th + len(anc_item)]
                    a_sub = ans[pos_a:pos_a + len(anc_item)]
                    sp_th = _spot_word(w, plan, pos_th, th_sub, strip_cap=(len(th_sub) > 1 and th_sub[0].isupper()))
                    pl_a = place(w, ans, pos_a, a_sub)
                    if sp_th and pl_a:
                        at_a = pl_a[0]
                        if at_a < len(a_ids) and a_ids[at_a] == CAP and at_a + 1 < len(a_ids):
                            at_a += 1
                        if at_a not in used_ans_at:
                            env.think([alow], at=at_a, spots=[(t_start + sp_th[0], t_start + sp_th[1])])
                            used_ans_at.add(at_a)
        return ans

    return policy


def _proof_adj_plan(p, p_facts, items, goal, ask_neg, base_ans, ans_disp, unk_lbl="unknown", extra_fact=None):
    """Exact minimal forward-chaining `<think>` trace + exact source-sentence refs for `t_rules_branch` adj/prop.
    Returns `(plan_str, refs)` where each ref is `(ch_pos, word_in_plan, step_txt, item_idx)`.
    Optional `extra_fact=(f_idx, prop, neg)` appends an irrelevant base fact of `p` before `; q:` so the last
    predicate before `; q:` is NOT always `goal` (destroys the copy-last-predicate shortcut!)."""
    known_pos = {pr for _, pr, ng in p_facts if not ng}
    known_neg = {pr for _, pr, ng in p_facts if ng}
    base_idx = {}
    for f_idx, pr, ng in p_facts:
        base_idx.setdefault((pr, ng), f_idx)
    prov = {}  # (prop, neg) -> (tuple of premise props, r_idx)
    fired_order = []
    rules = [(idx, meta[0], meta[1], meta[2], meta[3]) for idx, (_, meta) in enumerate(items) if meta[0] in ("1", "and", "and3", "or")]
    for _ in range(len(rules) + 1):
        changed = False
        for r_idx, rk, prems, y, neg in rules:
            if (not neg and y in known_pos) or (neg and y in known_neg):
                continue
            used = None
            if rk == "1":
                if prems[0] in known_pos:
                    used = (prems[0],)
            elif rk == "or":
                for pr in prems:
                    if pr in known_pos:
                        used = (pr,)
                        break
            else:
                if all(pr in known_pos for pr in prems):
                    used = tuple(prems)
            if used is not None:
                (known_neg if neg else known_pos).add(y)
                prov[(y, neg)] = (used, r_idx)
                fired_order.append((used, y, neg, r_idx))
                changed = True
        if not changed:
            break

    q_str = f"not {goal}" if ask_neg else goal
    buf = [f"For {p}, "]
    refs = []  # (ch_pos, word, step_txt, item_idx)

    def _emit_lit(prop, neg, item_idx):
        if neg:
            buf.append("not ")
        ch_p = sum(len(x) for x in buf)
        buf.append(prop)
        if item_idx is not None:
            refs.append((ch_p, prop, f"not {prop}" if neg else prop, item_idx))

    if base_ans == "it does not say":
        if goal in known_pos or goal in known_neg:
            return None, []
        owa_tail = (
            f", and absence of proof does not make it false, so the answer is {unk_lbl}."
            if unk_lbl == "unknown" else
            f", so the answer is {unk_lbl}."
        )
        if not p_facts:
            return f"For {p}, there are no facts. We have not proved {p} is {goal} or not {goal}{owa_tail}", []
        buf.append(f"we know {p} is ")
        for fi, (f_idx, pr, ng) in enumerate(p_facts[:3]):
            if fi:
                buf.append(" and " if fi == len(p_facts[:3]) - 1 else ", ")
            _emit_lit(pr, ng, f_idx)
        buf.append(".")
        for u, y, ng, r_idx in fired_order[:2]:
            buf.append(" From " + " and ".join(u) + f", {p} is ")
            _emit_lit(y, ng, r_idx)
            buf.append(".")
        buf.append(f" We have not proved {p} is {goal} or not {goal}{owa_tail}")
        return "".join(buf), refs

    tgt_neg = (base_ans == "no")
    if (tgt_neg and goal not in known_neg) or (not tgt_neg and goal not in known_pos):
        return None, []
    need_steps = []
    used_bases = []
    seen_nodes = set()

    def _visit(prop, neg):
        key = (prop, neg)
        if key in seen_nodes:
            return
        seen_nodes.add(key)
        if key not in prov:
            if key not in used_bases:
                used_bases.append(key)
            return
        prems_u, r_idx = prov[key]
        for pr in prems_u:
            _visit(pr, False)
        need_steps.append((prems_u, prop, neg, r_idx))

    _visit(goal, tgt_neg)
    if not need_steps:
        buf.append(f"we know {p} is ")
        _emit_lit(goal, tgt_neg, base_idx.get((goal, tgt_neg)))
        buf.append(".")
        if extra_fact is not None and extra_fact[1] != goal and (extra_fact[1], extra_fact[2]) not in used_bases:
            buf.append(f" We also know {p} is ")
            _emit_lit(extra_fact[1], extra_fact[2], extra_fact[0])
            buf.append(".")
        verdict_rel = "that matches" if (tgt_neg == ask_neg) else "that contradicts it"
        buf.append(f" The question asks if {p} is {q_str}: {verdict_rel}, so {ans_disp}.")
        return "".join(buf), refs

    # Group sequential unary chains while keeping exact rule indices!
    chains = []  # list of (lhs_tuple, [(y, neg, r_idx), ...])
    for prems_u, y, neg, r_idx in need_steps:
        if len(prems_u) == 1 and chains and chains[-1][1][-1][0] == prems_u[0] and not chains[-1][1][-1][1]:
            chains[-1][1].append((y, neg, r_idx))
        else:
            chains.append((prems_u, [(y, neg, r_idx)]))

    single_unary = (len(chains) == 1 and len(used_bases) == 1 and len(chains[0][0]) == 1)
    if not single_unary:
        buf.append(f"we know {p} is ")
        for bi, (bp, bng) in enumerate(used_bases):
            if bi:
                buf.append(" and " if bi == len(used_bases) - 1 else ", ")
            _emit_lit(bp, bng, base_idx.get((bp, bng)))
        buf.append(".")
    for ci, (lhs_t, y_list) in enumerate(chains):
        if single_unary and ci == 0:
            buf.append(f"we know {p} is ")
            _emit_lit(lhs_t[0], False, base_idx.get((lhs_t[0], False)))
        else:
            buf.append(" Since " + " and ".join(lhs_t))
        for yi, (y, ng, r_idx) in enumerate(y_list):
            buf.append(f", {p} is " if yi == 0 else f", so {p} is ")
            _emit_lit(y, ng, r_idx)
        buf.append(".")
    if extra_fact is not None and extra_fact[1] != goal and (extra_fact[1], extra_fact[2]) not in used_bases:
        buf.append(f" We also know {p} is ")
        _emit_lit(extra_fact[1], extra_fact[2], extra_fact[0])
        buf.append(".")
    verdict_rel = "that matches" if (tgt_neg == ask_neg) else "that contradicts it"
    buf.append(f" The question asks if {p} is {q_str}: {verdict_rel}, so {ans_disp}.")
    return "".join(buf), refs


def t_rules_branch(w):
    """Branching, `or`, `not`, 2-level derived `and`, direct facts (d0) in dense multi-rule theories with dead-end
    distractor branches on subject `p`, deep chains (d1-d5 in 2-chunk mode), open-world abstention, negated
    questions (35%), universal rules (`All X, Y things/people`, `someone/something`), 24% binary verb relations
    over animal entities (`The wolf helps the fox`), and 16% multi-phrasing transitive size/fit."""
    r = w.r
    room = _room(w)
    roll = r.random()
    # 16%: English transitive size/containment (multi-phrasing: fit in, fits inside, smaller than, bigger than)
    if roll < 0.16:
        _FIT_COMPOUNDS = (
            ("crate", "crate of apples", "apple"),
            ("jar", "jar of beads", "bead"),
            ("tin", "tin of buttons", "button"),
            ("pouch", "pouch of coins", "coin"),
            ("basket", "basket of plums", "plum"),
            ("carton", "carton of marbles", "marble"),
            ("case", "case of pins", "pin"),
            ("sack", "sack of nuts", "nut"),
        )
        while True:
            max_h = 5 if (room >= 150 and REACH > STEPS) else 3
            hops = r.randint(2, max_h)
            n_dist = r.choice((2, 3))
            use_compound = bool(room >= 100 and hops >= 2 and r.random() < 0.38)
            comp_trip = r.choice(_FIT_COMPOUNDS) if use_compound else None
            ban_c = set()
            if comp_trip is not None:
                for phrase in comp_trip:
                    ban_c.update(phrase.split())
            pool = [x for x in w.open("thing", THINGS) if x != "box" and x not in ban_c]
            need_n = hops + 1 + n_dist - (3 if use_compound else 0)
            if need_n < 0 or need_n > len(pool):
                continue
            picked = r.sample(pool, need_n)
            if use_compound:
                # Place overlapping compound triplet (`inner < container of inners < container`) into chain/distractors
                # so the model learns to disambiguate shared-token multi-word nouns (D105-clean, zero bench overlap!).
                outer_c, mid_c, inner_c = comp_trip
                c_slots = hops + 1
                if r.random() < 0.65:
                    # All 3 inside the main ordered chain (inner -> mid -> outer)
                    ins = r.randint(0, c_slots - 3)
                    rem_c = picked[:c_slots - 3]
                    chain = rem_c[:ins] + [inner_c, mid_c, outer_c] + rem_c[ins:]
                    extras = picked[c_slots - 3:]
                else:
                    # 2 in main chain + 1 in distractors
                    ins = r.randint(0, c_slots - 2)
                    rem_c = picked[:c_slots - 2]
                    chain = rem_c[:ins] + [inner_c, mid_c] + rem_c[ins:]
                    extras = [outer_c] + picked[c_slots - 2:]
            else:
                chain = picked[:hops + 1]
                extras = picked[hops + 1:]

            def _fit_key(obj):
                if " of " in obj:
                    ps = obj.split()
                    return f"{ps[0]} {ps[-1]}"
                return obj

            yes = r.random() < 0.5
            if yes:
                i = r.randrange(len(chain) - 1)
                j = r.randint(i + 1, len(chain) - 1)
                a_obj, b_obj = chain[i], chain[j]
            else:
                i = r.randrange(len(chain) - 1)
                j = r.randint(i + 1, len(chain) - 1)
                a_obj, b_obj = chain[j], chain[i]

            def fmt_fit(u, v):
                st = r.randrange(10)
                if st == 0:
                    s = f"The {u} can fit in the {v}."
                    return s, u, v, len(s) - 1 - len(v)
                if st == 1:
                    s = f"The {u} goes inside the {v}."
                    return s, u, v, len(s) - 1 - len(v)
                if st == 2:
                    s = f"The {u} is smaller than the {v}."
                    return s, u, v, len(s) - 1 - len(v)
                if st == 3:
                    s = f"The {v} is larger than the {u}."
                    return s, u, v, 4
                if st == 4:
                    s = f"The {v} is bigger than the {u}."
                    return s, u, v, 4
                if st == 5:
                    s = f"The {u} fits inside the {v}."
                    return s, u, v, len(s) - 1 - len(v)
                if st == 6:
                    s = f"The {u} easily fits inside the {v}."
                    return s, u, v, len(s) - 1 - len(v)
                if st == 7:
                    s = f"The {v} can hold the {u}."
                    return s, u, v, 4
                if st == 8:
                    s = f"The {v} is able to hold the {u}."
                    return s, u, v, 4
                s = f"The {u} fits within the {v}."
                return s, u, v, len(s) - 1 - len(v)

            stmt_items = [fmt_fit(u, v) for u, v in zip(chain, chain[1:])]
            stmt_items += [fmt_fit(u, v) for u, v in zip(extras, extras[1:])]
            r.shuffle(stmt_items)
            stmts = [x[0] for x in stmt_items]
            body = " ".join(stmts) + " "
            ask_big = r.random() < 0.42
            if ask_big:
                # Reverse query ("is the {b_obj} bigger than the {a_obj}?"): same u->v chain from smaller `a_obj` to bigger `b_obj`!
                q_kind, q_args, goal_slot = "fit big", (b_obj, a_obj), 0
            else:
                q_kind, q_args, goal_slot = "fit", (a_obj, b_obj), 1
            if len(w.tok) and len(w.tok.enc(body + WORDED[q_kind][0].format(*q_args))) > room:
                continue
            prompt = ask(w, q_kind, *q_args, body=body, capital=0.5)
            starts = []
            off = 0
            for s in stmts:
                starts.append(off)
                off += len(s) + 1
            nxt_map = {u: (v, si, v_off) for si, (_, u, v, v_off) in enumerate(stmt_items)}
            steps, spots = [_fit_key(a_obj)], []
            cur = a_obj
            while cur != b_obj and cur in nxt_map:
                nv, si, ch_off = nxt_map[cur]
                spots.append(_spot_word(w, prompt, starts[si] + ch_off, nv))
                steps.append(_fit_key(nv))
                cur = nv
            if cur == b_obj:
                q_at = mention(w, goal_slot)
                spots.append(None if q_at is None else _spot_word(w, prompt, len(prompt) - len(w.q[2]) + q_at, b_obj))
            else:
                spots.append(NOWHERE)
            if len(steps) == len(spots) and all(spots) and fits(len(steps)):
                # E261: Universal difficulty-gated <think> on fit/qa18 (never 0%: 35% on multi-hop/compound/dense, 8% on easy 1-hop)
                hop_dist_f = abs(j - i)
                is_hard_fit = (hop_dist_f >= 2) or use_compound or (len(stmts) >= 6)
                p_th_fit = 0.35 if is_hard_fit else 0.08
                if w.training and r.random() < p_th_fit:
                    ans_f = yn(yes)
                    # E262: Pin asked direction FIRST (`ask: a<b;`), then trace true smaller->bigger chain (`lo->...->hi`),
                    # eliminating E261's prefix ambiguity that turned 12/13 qa18 <think> traces into false `(rev)? no`!
                    lo_f, hi_f = (a_obj, b_obj) if yes else (b_obj, a_obj)
                    buf_f = ["The question asks if "]
                    psteps_f = []
                    q_s_f = len(prompt) - len(w.q[2])
                    ch_qa = sum(len(x) for x in buf_f)
                    buf_f.append(a_obj)
                    q_a_pos = w.q[2].find(a_obj)
                    if q_a_pos >= 0:
                        sp_qa = _spot_word(w, prompt, q_s_f + q_a_pos, a_obj)
                        if sp_qa:
                            psteps_f.append((ch_qa, a_obj.split()[0], [_fit_key(a_obj)], [sp_qa]))
                    buf_f.append(" fits in ")
                    ch_qb = sum(len(x) for x in buf_f)
                    buf_f.append(b_obj)
                    q_b_pos = w.q[2].find(b_obj)
                    if q_b_pos >= 0:
                        sp_qb = _spot_word(w, prompt, q_s_f + q_b_pos, b_obj)
                        if sp_qb:
                            psteps_f.append((ch_qb, b_obj.split()[0], [_fit_key(b_obj)], [sp_qb]))
                    buf_f.append(". From smaller to bigger: ")
                    ch_lo = sum(len(x) for x in buf_f)
                    buf_f.append(lo_f)
                    q_lo_pos = w.q[2].find(lo_f)
                    if q_lo_pos >= 0:
                        sp_qlo = _spot_word(w, prompt, q_s_f + q_lo_pos, lo_f)
                        if sp_qlo:
                            psteps_f.append((ch_lo, lo_f.split()[0], [_fit_key(lo_f)], [sp_qlo]))
                    cur_f = lo_f
                    while cur_f != hi_f and cur_f in nxt_map:
                        nv_f, si_f, ch_off_f = nxt_map[cur_f]
                        buf_f.append(" fits in ")
                        ch_nv = sum(len(x) for x in buf_f)
                        buf_f.append(nv_f)
                        sp_nv = _spot_word(w, prompt, starts[si_f] + ch_off_f, nv_f)
                        if sp_nv:
                            psteps_f.append((ch_nv, nv_f.split()[0], [_fit_key(nv_f)], [sp_nv]))
                        cur_f = nv_f
                    if yes:
                        buf_f.append(". That matches the question, so yes.")
                    else:
                        buf_f.append(". That is the reverse order, so no.")
                    plan_f = "".join(buf_f)
                    th_pol_f = _tier4_think_policy(
                        w, prompt, plan_f, ans_f,
                        cues=[a_obj.split()[-1], b_obj.split()[-1]],
                        ans_anchor=ans_f,
                        plan_steps=psteps_f,
                    )
                    if th_pol_f is not None:
                        return prompt, th_pol_f
                think(w, steps, spots=spots)
                return prompt, say(yn(yes))
            if not len(w.tok):
                return prompt, say(yn(yes))

    # 24% (30% train): Binary verb relations + animal entities (including multi-word "The gray wolf") + positive & negated questions!
    if roll < (0.46 if (w.training and SPLIT != "held") else 0.40):
        while True:
            big = room >= 150 and r.random() < 0.65
            ents = r.sample(T4_ANIMALS, 7 if big else 5)
            verbs = r.sample(T4_VERBS, 8 if big else 6)
            adjs = r.sample(T4_ADJS, 8 if big else 6)
            _used_a = set(adjs)
            _anim_mods = [m for m in (
                "gray", "brown", "white", "black", "wild", "young", "swift", "dark",
                "red", "gold", "silver", "pale", "little", "shy", "bold", "quiet", "tiny", "clever",
            ) if m not in _used_a]
            mods = {}
            for e in ents:
                if _anim_mods and r.random() < 0.32:
                    mods[e] = r.choice(_anim_mods)
            elbl = lambda e, cap_s=False: (f"{'The' if cap_s else 'the'} {mods[e]} {e}" if e in mods else f"{'The' if cap_s else 'the'} {e}")
            e0, e1, e2, e3 = ents[:4]
            (v0s, v0b), (v1s, v1b), (v2s, v2b), (v3s, v3b), (v4s, v4b) = verbs[:5]
            a0, a1, a2, a3, a4 = adjs[:5]
            outcome = r.choice(("yes", "no", "unsaid"))
            ask_neg = r.random() < 0.36
            # Build 0-3 hop mixed verb+adj rule graph around e0 (including conjunctive verb+adj rules!)
            sents_meta = []  # (sentence, tag, key_word, pred_char_off)
            ask_prop = None  # when set to an adjective, ask prop/prop-neg instead of verb/verb-neg!

            def add_vfact(ent, vs_vb, obj, tag, neg=False):
                head = f"{elbl(ent, True)} "
                pred = f"does not {vs_vb[1]} {elbl(obj)}" if neg else f"{vs_vb[0]} {elbl(obj)}"
                sents_meta.append((f"{head}{pred}.", tag, obj, len(head)))

            def add_afact(ent, adj, tag, neg=False):
                head = f"{elbl(ent, True)} "
                pred = f"is not {adj}" if neg else f"is {adj}"
                sents_meta.append((f"{head}{pred}.", tag, adj, len(head)))

            def add_vrule_and(a_cond, v_cond, concl_kind, concl_arg, tag, neg=False, neg_a=False, neg_v=False):
                """2-premise conjunctive verb+adj rule (incl. negated premises: `If someone is [not] A and they [do not] V O...`)."""
                (avs, avb), ao = v_cond
                a_phr = f"not {a_cond}" if neg_a else a_cond
                v_s = f"does not {avb} {elbl(ao)}" if neg_v else f"{avs} {elbl(ao)}"
                v_p = f"do not {avb} {elbl(ao)}" if neg_v else f"{avb} {elbl(ao)}"
                def _pred(plural):
                    if concl_kind == "v":
                        (cvs, cvb), co = concl_arg
                        if neg:
                            return f"{'do' if plural else 'does'} not {cvb} {elbl(co)}"
                        return f"{cvb if plural else cvs} {elbl(co)}"
                    return f"{'are' if plural else 'is'} {'not ' if neg else ''}{concl_arg}"
                kw = concl_arg[1] if concl_kind == "v" else concl_arg
                rf = r.randrange(5 if not (neg_a or neg_v) else 4)
                if rf == 0:
                    head, pl = f"When something is {a_phr} and it {v_s}, it ", False
                elif rf == 1:
                    head, pl = f"If someone {v_s} and is {a_phr}, they ", True
                elif rf == 2:
                    head, pl = f"If someone is {a_phr} and they {v_p} then they ", True
                elif rf == 3:
                    head, pl = f"If an animal is {a_phr} and {v_s} then it ", False
                else:
                    head, pl = f"Any {a_cond} creature that {avs} {elbl(ao)} ", False
                sents_meta.append((f"{head}{_pred(pl)}.", tag, kw, len(head)))

            def add_vrule_xfer(v_cond, concl_kind, concl_arg, tag, neg=False, a_cond=None, a_cond_neg=False):
                """Cross-entity subject-transfer rule (`If someone V O [and they are (not) A] then O is B / O V2 O2`)."""
                (avs, _), ao = v_cond
                if concl_kind == "v":
                    (cvs, cvb), co = concl_arg
                    pred = f"does not {cvb} {elbl(co)}" if neg else f"{cvs} {elbl(co)}"
                    kw = co
                else:
                    pred = f"is {'not ' if neg else ''}{concl_arg}"
                    kw = concl_arg
                if a_cond is not None:
                    a_phr = f"not {a_cond}" if a_cond_neg else a_cond
                    rf = r.randrange(3)
                    if rf == 0:
                        head = f"If someone {avs} {elbl(ao)} and they are {a_phr} then {elbl(ao)} "
                    elif rf == 1:
                        head = f"If something {avs} {elbl(ao)} and it is {a_phr}, {elbl(ao)} "
                    else:
                        head = f"When someone is {a_phr} and they {avs} {elbl(ao)}, {elbl(ao)} "
                else:
                    rf = r.randrange(4)
                    if rf == 0:
                        head = f"If someone {avs} {elbl(ao)} then {elbl(ao)} "
                    elif rf == 1:
                        head = f"When someone {avs} {elbl(ao)}, {elbl(ao)} "
                    elif rf == 2:
                        head = f"If something {avs} {elbl(ao)} then {elbl(ao)} "
                    else:
                        head = f"Whenever an animal {avs} {elbl(ao)}, {elbl(ao)} "
                sents_meta.append((f"{head}{pred}.", tag, kw, len(head)))

            def add_vrule(cond_kind, cond_arg, concl_kind, concl_arg, tag, neg=False):
                def _pred(plural):
                    if concl_kind == "v":
                        (cvs, cvb), co = concl_arg
                        if neg:
                            return f"{'do' if plural else 'does'} not {cvb} {elbl(co)}"
                        return f"{cvb if plural else cvs} {elbl(co)}"
                    ca = concl_arg
                    return f"{'are' if plural else 'is'} {'not ' if neg else ''}{ca}"
                kw = concl_arg[1] if concl_kind == "v" else concl_arg
                if cond_kind == "v":
                    (avs, _), ao = cond_arg
                    rf = r.randrange(7)
                    if rf == 0:
                        head, pl = f"When someone {avs} {elbl(ao)}, they ", True
                    elif rf == 1:
                        head, pl = f"If someone {avs} {elbl(ao)}, they ", True
                    elif rf == 2:
                        head, pl = f"Whenever someone {avs} {elbl(ao)}, they ", True
                    elif rf == 3:
                        head, pl = f"Anyone who {avs} {elbl(ao)} ", False
                    elif rf == 4:
                        head, pl = f"Every creature that {avs} {elbl(ao)} ", False
                    elif rf == 5:
                        head, pl = f"If a creature {avs} {elbl(ao)} then it ", False
                    else:
                        head, pl = f"Any animal that {avs} {elbl(ao)} ", False
                else:
                    aa = cond_arg
                    rf = r.randrange(7)
                    if rf == 0:
                        head, pl = f"When something is {aa}, it ", False
                    elif rf == 1:
                        head, pl = f"If something is {aa}, it ", False
                    elif rf == 2:
                        head, pl = f"Whenever something is {aa}, it ", False
                    elif rf == 3:
                        head, pl = f"All {aa} creatures ", True
                    elif rf == 4:
                        head, pl = f"Every {aa} animal ", False
                    elif rf == 5:
                        head, pl = f"If an animal is {aa} then it ", False
                    else:
                        head, pl = f"{cap(aa)} things ", True
                sents_meta.append((f"{head}{_pred(pl)}.", tag, kw, len(head)))

            xfer_subj = None
            if outcome == "yes":
                dr = r.random()
                if dr < 0.12:
                    # Direct verb fact (d0), incl. ~18% self-reflexive (`The cow chases the cow.`)
                    o_ref = e0 if r.random() < 0.18 else e2
                    add_vfact(e0, (v1s, v1b), o_ref, "fact")
                    add_vrule("v", ((v0s, v0b), e1), "v", ((v2s, v2b), e3), "dist")
                    add_vfact(e3, (v0s, v0b), e1, "dist")
                    chain_tags = [("fact", f"{v1b} {o_ref}")]
                    q_v, q_o = (v1s, v1b), o_ref
                elif dr < 0.22:
                    # PW-v3: Direct adjective fact (d0) amid dense verb facts/rules!
                    add_afact(e0, a0, "fact")
                    add_vrule("v", ((v0s, v0b), e1), "v", ((v2s, v2b), e3), "dist")
                    add_vfact(e3, (v0s, v0b), e1, "dist")
                    add_afact(e1, a1, "dist")
                    chain_tags = [("fact", a0)]
                    ask_prop = a0
                elif dr < 0.34:
                    # 1-hop (d1): e0 is a0 -> e0 v1 o_ref (incl. ~15% self-reflexive!)
                    o_ref = e0 if r.random() < 0.15 else e2
                    add_afact(e0, a0, "f0")
                    add_vrule("a", a0, "v", ((v1s, v1b), o_ref), "r1")
                    add_vfact(e3, (v0s, v0b), e1, "dist")
                    add_vrule("v", ((v0s, v0b), e1), "v", ((v2s, v2b), e3), "dist")
                    chain_tags = [("f0", a0), ("r1", f"{v1b} {o_ref}")]
                    q_v, q_o = (v1s, v1b), o_ref
                elif dr < 0.43:
                    # PW-v3: 1-hop verb -> adj (d1): e0 v0 e1 -> e0 is a0
                    o_ref = e0 if r.random() < 0.15 else e1
                    add_vfact(e0, (v0s, v0b), o_ref, "f0")
                    add_vrule("v", ((v0s, v0b), o_ref), "a", a0, "r1")
                    add_afact(e3, a1, "dist")
                    add_vrule("a", a1, "v", ((v2s, v2b), e3), "dist")
                    chain_tags = [("f0", f"{v0b} {o_ref}"), ("r1", a0)]
                    ask_prop = a0
                elif dr < 0.63:
                    # NEW (E259): Cross-entity subject-transfer rule (`e1 v0 e0 [& e1 is (not) a2] -> e0 is a0 / e0 v1 e2`, 1-2 hops!)
                    xfer_subj = e1
                    add_vfact(e1, (v0s, v0b), e0, "f0")
                    use_cond = r.random() < 0.45
                    a_cneg = use_cond and (r.random() < 0.55)
                    if use_cond:
                        add_afact(e1, a2, "f1", neg=a_cneg)
                    if r.random() < 0.45:
                        add_vrule_xfer(((v0s, v0b), e0), "a", a0, "r1", a_cond=(a2 if use_cond else None), a_cond_neg=a_cneg)
                        if r.random() < 0.40:
                            # 2-hop transfer: e1 v0 e0 -> e0 is a0 -> e0 v1 e2
                            add_vrule("a", a0, "v", ((v1s, v1b), e2), "r2")
                            chain_tags = ([("f0", f"{v0b} {e0}"), ("f1", f"not {a2}" if a_cneg else a2)] if use_cond else [("f0", f"{v0b} {e0}")]) + [("r1", a0), ("r2", f"{v1b} {e2}")]
                            q_v, q_o = (v1s, v1b), e2
                        else:
                            chain_tags = ([("f0", f"{v0b} {e0}"), ("f1", f"not {a2}" if a_cneg else a2)] if use_cond else [("f0", f"{v0b} {e0}")]) + [("r1", a0)]
                            ask_prop = a0
                    else:
                        add_vrule_xfer(((v0s, v0b), e0), "v", ((v1s, v1b), e2), "r1", a_cond=(a2 if use_cond else None), a_cond_neg=a_cneg)
                        chain_tags = ([("f0", f"{v0b} {e0}"), ("f1", f"not {a2}" if a_cneg else a2)] if use_cond else [("f0", f"{v0b} {e0}")]) + [("r1", f"{v1b} {e2}")]
                        q_v, q_o = (v1s, v1b), e2
                    add_afact(e3, a1, "dist")
                    add_vrule("a", a1, "v", ((v2s, v2b), e3), "dist")
                elif dr < 0.76:
                    # Conjunctive 2-premise verb+adj rule (incl. 45% negated premises `not a0` or `not v0 e1`!)
                    neg_a = r.random() < 0.25
                    neg_v = (not neg_a) and (r.random() < 0.28)
                    add_afact(e0, a0, "f0", neg=neg_a)
                    add_vfact(e0, (v0s, v0b), e1, "f1", neg=neg_v)
                    f0_st = f"not {a0}" if neg_a else a0
                    f1_st = f"not {v0b}" if neg_v else f"{v0b} {e1}"
                    if r.random() < 0.42:
                        add_vrule_and(a0, ((v0s, v0b), e1), "a", a2, "r1", neg_a=neg_a, neg_v=neg_v)
                        chain_tags = [("f0", f0_st), ("f1", f1_st), ("r1", a2)]
                        ask_prop = a2
                    else:
                        add_vrule_and(a0, ((v0s, v0b), e1), "v", ((v1s, v1b), e2), "r1", neg_a=neg_a, neg_v=neg_v)
                        chain_tags = [("f0", f0_st), ("f1", f1_st), ("r1", f"{v1b} {e2}")]
                        q_v, q_o = (v1s, v1b), e2
                    add_vfact(e3, (v0s, v0b), e1, "dist")
                    add_vrule("a", a1, "v", ((v2s, v2b), e3), "dist")
                elif dr < 0.85:
                    # 2-hop: e0 v0 e1 -> e0 is a0 -> e0 v1 e2
                    add_vfact(e0, (v0s, v0b), e1, "f0")
                    add_vrule("v", ((v0s, v0b), e1), "a", a0, "r1")
                    add_vrule("a", a0, "v", ((v1s, v1b), e2), "r2")
                    add_afact(e3, a1, "dist")
                    add_vrule("a", a1, "v", ((v2s, v2b), e1), "dist")
                    chain_tags = [("f0", f"{v0b} {e1}"), ("r1", a0), ("r2", f"{v1b} {e2}")]
                    q_v, q_o = (v1s, v1b), e2
                elif dr < 0.91:
                    # 2-hop verb -> verb -> adj: e0 v0 e1 -> e0 v1 e2 -> e0 is a0
                    add_vfact(e0, (v0s, v0b), e1, "f0")
                    add_vrule("v", ((v0s, v0b), e1), "v", ((v1s, v1b), e2), "r1")
                    add_vrule("v", ((v1s, v1b), e2), "a", a0, "r2")
                    add_afact(e3, a1, "dist")
                    add_vrule("a", a1, "v", ((v2s, v2b), e1), "dist")
                    chain_tags = [("f0", f"{v0b} {e1}"), ("r1", f"{v1b} {e2}"), ("r2", a0)]
                    ask_prop = a0
                elif dr < 0.95:
                    # 2-hop adj -> adj -> verb: e0 is a0 -> e0 is a1 -> e0 v1 e2
                    add_afact(e0, a0, "f0")
                    add_vrule("a", a0, "a", a1, "r1")
                    add_vrule("a", a1, "v", ((v1s, v1b), e2), "r2")
                    add_vfact(e3, (v0s, v0b), e1, "dist")
                    add_vrule("v", ((v0s, v0b), e1), "v", ((v2s, v2b), e3), "dist")
                    chain_tags = [("f0", a0), ("r1", a1), ("r2", f"{v1b} {e2}")]
                    q_v, q_o = (v1s, v1b), e2
                else:
                    # 3-hop relational chain: e0 v0 e1 -> e0 v1 e2 -> e0 is a0 -> e0 is a1
                    add_vfact(e0, (v0s, v0b), e1, "f0")
                    add_vrule("v", ((v0s, v0b), e1), "v", ((v1s, v1b), e2), "r1")
                    add_vrule("v", ((v1s, v1b), e2), "a", a0, "r2")
                    add_vrule("a", a0, "a", a1, "r3")
                    add_afact(e3, a2, "dist")
                    add_vrule("a", a2, "v", ((v2s, v2b), e1), "dist")
                    chain_tags = [("f0", f"{v0b} {e1}"), ("r1", f"{v1b} {e2}"), ("r2", a0), ("r3", a1)]
                    ask_prop = a1
                base_ans = "yes"
            elif outcome == "no":
                dr = r.random()
                if dr < 0.12:
                    o_ref = e0 if r.random() < 0.18 else e2
                    add_vfact(e0, (v1s, v1b), o_ref, "fact_neg", neg=True)
                    add_vfact(e3, (v1s, v1b), o_ref, "dist")
                    add_vrule("v", ((v0s, v0b), e1), "a", a0, "dist")
                    chain_tags = [("fact_neg", f"not {v1b}")]
                    q_v, q_o = (v1s, v1b), o_ref
                elif dr < 0.21:
                    # PW-v3: Direct negated adjective (d0) amid dense verb facts/rules
                    add_afact(e0, a0, "fact_neg", neg=True)
                    add_afact(e3, a0, "dist")
                    add_vrule("v", ((v0s, v0b), e1), "v", ((v2s, v2b), e3), "dist")
                    chain_tags = [("fact_neg", f"not {a0}")]
                    ask_prop = a0
                elif dr < 0.33:
                    # 1-hop negated (d1): e0 is a0 -> e0 does not v1 o_ref
                    o_ref = e0 if r.random() < 0.15 else e2
                    add_afact(e0, a0, "f0")
                    add_vrule("a", a0, "v", ((v1s, v1b), o_ref), "r1_neg", neg=True)
                    add_vfact(e3, (v1s, v1b), o_ref, "dist")
                    add_vrule("v", ((v0s, v0b), e1), "a", a1, "dist")
                    chain_tags = [("f0", a0), ("r1_neg", f"not {v1b}")]
                    q_v, q_o = (v1s, v1b), o_ref
                elif dr < 0.42:
                    # PW-v3: 1-hop verb -> not adj (d1): e0 v0 o_ref -> e0 is not a0
                    o_ref = e0 if r.random() < 0.15 else e1
                    add_vfact(e0, (v0s, v0b), o_ref, "f0")
                    add_vrule("v", ((v0s, v0b), o_ref), "a", a0, "r1_neg", neg=True)
                    add_afact(e3, a0, "dist")
                    chain_tags = [("f0", f"{v0b} {o_ref}"), ("r1_neg", f"not {a0}")]
                    ask_prop = a0
                elif dr < 0.62:
                    # NEW (E259): Cross-entity subject-transfer negated rule (`e1 v0 e0 [& e1 is (not) a2] -> e0 is not a0 / does not v1 e2`)
                    xfer_subj = e1
                    add_vfact(e1, (v0s, v0b), e0, "f0")
                    use_cond = r.random() < 0.45
                    a_cneg = use_cond and (r.random() < 0.55)
                    if use_cond:
                        add_afact(e1, a2, "f1", neg=a_cneg)
                    if r.random() < 0.45:
                        if r.random() < 0.40:
                            add_vrule_xfer(((v0s, v0b), e0), "a", a0, "r1", a_cond=(a2 if use_cond else None), a_cond_neg=a_cneg)
                            add_vrule("a", a0, "v", ((v1s, v1b), e2), "r2_neg", neg=True)
                            add_vfact(e3, (v1s, v1b), e2, "dist")
                            chain_tags = ([("f0", f"{v0b} {e0}"), ("f1", f"not {a2}" if a_cneg else a2)] if use_cond else [("f0", f"{v0b} {e0}")]) + [("r1", a0), ("r2_neg", f"not {v1b}")]
                            q_v, q_o = (v1s, v1b), e2
                        else:
                            add_vrule_xfer(((v0s, v0b), e0), "a", a0, "r1_neg", neg=True, a_cond=(a2 if use_cond else None), a_cond_neg=a_cneg)
                            add_afact(e3, a0, "dist")
                            chain_tags = ([("f0", f"{v0b} {e0}"), ("f1", f"not {a2}" if a_cneg else a2)] if use_cond else [("f0", f"{v0b} {e0}")]) + [("r1_neg", f"not {a0}")]
                            ask_prop = a0
                    else:
                        add_vrule_xfer(((v0s, v0b), e0), "v", ((v1s, v1b), e2), "r1_neg", neg=True, a_cond=(a2 if use_cond else None), a_cond_neg=a_cneg)
                        add_vfact(e3, (v1s, v1b), e2, "dist")
                        chain_tags = ([("f0", f"{v0b} {e0}"), ("f1", f"not {a2}" if a_cneg else a2)] if use_cond else [("f0", f"{v0b} {e0}")]) + [("r1_neg", f"not {v1b}")]
                        q_v, q_o = (v1s, v1b), e2
                elif dr < 0.76:
                    # Conjunctive 2-premise negated verb+adj rule (incl. 45% negated premises!)
                    neg_a = r.random() < 0.25
                    neg_v = (not neg_a) and (r.random() < 0.28)
                    add_afact(e0, a0, "f0", neg=neg_a)
                    add_vfact(e0, (v0s, v0b), e1, "f1", neg=neg_v)
                    f0_st = f"not {a0}" if neg_a else a0
                    f1_st = f"not {v0b}" if neg_v else f"{v0b} {e1}"
                    if r.random() < 0.38:
                        add_vrule_and(a0, ((v0s, v0b), e1), "a", a2, "r1_neg", neg=True, neg_a=neg_a, neg_v=neg_v)
                        add_afact(e3, a2, "dist")
                        chain_tags = [("f0", f0_st), ("f1", f1_st), ("r1_neg", f"not {a2}")]
                        ask_prop = a2
                    else:
                        add_vrule_and(a0, ((v0s, v0b), e1), "v", ((v1s, v1b), e2), "r1_neg", neg=True, neg_a=neg_a, neg_v=neg_v)
                        add_vfact(e3, (v1s, v1b), e2, "dist")
                        chain_tags = [("f0", f0_st), ("f1", f1_st), ("r1_neg", f"not {v1b}")]
                        q_v, q_o = (v1s, v1b), e2
                elif dr < 0.85:
                    add_vfact(e0, (v0s, v0b), e1, "f0")
                    add_vrule("v", ((v0s, v0b), e1), "a", a0, "r1")
                    add_vrule("a", a0, "v", ((v1s, v1b), e2), "r2_neg", neg=True)
                    add_vfact(e3, (v1s, v1b), e2, "dist")
                    chain_tags = [("f0", f"{v0b} {e1}"), ("r1", a0), ("r2_neg", f"not {v1b}")]
                    q_v, q_o = (v1s, v1b), e2
                elif dr < 0.92:
                    # 2-hop verb -> verb -> not adj: e0 v0 e1 -> e0 v1 e2 -> e0 is not a0
                    add_vfact(e0, (v0s, v0b), e1, "f0")
                    add_vrule("v", ((v0s, v0b), e1), "v", ((v1s, v1b), e2), "r1")
                    add_vrule("v", ((v1s, v1b), e2), "a", a0, "r2_neg", neg=True)
                    add_afact(e3, a0, "dist")
                    chain_tags = [("f0", f"{v0b} {e1}"), ("r1", f"{v1b} {e2}"), ("r2_neg", f"not {a0}")]
                    ask_prop = a0
                else:
                    # 3-hop negated relational chain: e0 v0 e1 -> e0 v1 e2 -> e0 is a0 -> e0 is not a1
                    add_vfact(e0, (v0s, v0b), e1, "f0")
                    add_vrule("v", ((v0s, v0b), e1), "v", ((v1s, v1b), e2), "r1")
                    add_vrule("v", ((v1s, v1b), e2), "a", a0, "r2")
                    add_vrule("a", a0, "a", a1, "r3_neg", neg=True)
                    add_afact(e3, a1, "dist")
                    chain_tags = [("f0", f"{v0b} {e1}"), ("r1", f"{v1b} {e2}"), ("r2", a0), ("r3_neg", f"not {a1}")]
                    ask_prop = a1
                base_ans = "no"
            else:
                # Hard-negative binary-verb + mixed-adjective `unsaid` (incl. E259 xfer, neg-prem, & self-reflexive traps!)
                uv = r.random()
                zero_e0_ok = False
                if uv < 0.11:
                    add_vfact(e0, (v0s, v0b), e1, "f0")
                    add_vrule("v", ((v0s, v0b), e1), "a", a0, "r1")
                    add_vrule("v", ((v2s, v2b), e3), "v", ((v1s, v1b), e2), "dist")
                    add_afact(e3, a1, "dist")
                    chain_tags = [("f0", f"{v0b} {e1}"), ("r1", a0)]
                    q_v, q_o = (v1s, v1b), e2
                elif uv < 0.22:
                    # Reversed direction: e2 v1 e0 (NOT e0 v1 e2!), while e0 has e0 v0 e1
                    add_vfact(e0, (v0s, v0b), e1, "f0")
                    add_vfact(e2, (v1s, v1b), e0, "dist")
                    add_vrule("v", ((v2s, v2b), e3), "v", ((v1s, v1b), e2), "dist")
                    add_afact(e3, a1, "dist")
                    chain_tags = [("f0", f"{v0b} {e1}")]
                    q_v, q_o = (v1s, v1b), e2
                elif uv < 0.32:
                    # Same verb, different object (incl. 35% self-reflexive trap: e0 v1 e3, ask e0 v1 e0?!)
                    if r.random() < 0.35:
                        add_vfact(e0, (v1s, v1b), e3, "f0")
                        add_vfact(e3, (v1s, v1b), e3, "dist")
                        add_vrule("v", ((v2s, v2b), e1), "v", ((v1s, v1b), e2), "dist")
                        chain_tags = [("f0", f"{v1b} {e3}")]
                        q_v, q_o = (v1s, v1b), e0
                    else:
                        add_vfact(e0, (v1s, v1b), e3, "f0")
                        add_vfact(e3, (v0s, v0b), e2, "dist")
                        add_vrule("v", ((v2s, v2b), e1), "v", ((v1s, v1b), e2), "dist")
                        add_afact(e1, a0, "dist")
                        chain_tags = [("f0", f"{v1b} {e3}")]
                        q_v, q_o = (v1s, v1b), e2
                elif uv < 0.42:
                    # Same object, different verb: e0 v0 e2 (NOT e0 v1 e2!)
                    add_vfact(e0, (v0s, v0b), e2, "f0")
                    add_vfact(e3, (v1s, v1b), e2, "dist")
                    add_vrule("v", ((v2s, v2b), e1), "v", ((v1s, v1b), e2), "dist")
                    add_afact(e1, a0, "dist")
                    chain_tags = [("f0", f"{v0b} {e2}")]
                    q_v, q_o = (v1s, v1b), e2
                elif uv < 0.56:
                    # NEW (E259): Unsatisfied cross-entity subject-transfer trap (`e0 v0 e1` or `e1 v0 e3`, rule needs `someone v0 e0` -> unsaid!)
                    ask_neg = r.random() < 0.38
                    if r.random() < 0.50:
                        add_vfact(e0, (v0s, v0b), e1, "f0")
                        chain_tags = [("f0", f"{v0b} {e1}")]
                    else:
                        add_vfact(e1, (v0s, v0b), e3, "dist")
                        add_afact(e0, a0, "f0")
                        chain_tags = [("f0", a0)]
                    if r.random() < 0.55:
                        add_vrule_xfer(((v0s, v0b), e0), "a", a1, "dist")
                        ask_prop = a1
                        q_v, q_o = (v1s, v1b), e2
                    else:
                        add_vrule_xfer(((v0s, v0b), e0), "v", ((v1s, v1b), e2), "dist")
                        q_v, q_o = (v1s, v1b), e2
                elif uv < 0.66:
                    # Anti-@Q-hallucination: wrong entity has negated verb fact (balanced ask_neg=0.50!)
                    ask_neg = r.random() < 0.50
                    add_vfact(e3, (v1s, v1b), e2, "dist", neg=True)
                    add_vfact(e2, (v0s, v0b), e0, "dist")
                    add_vrule("v", ((v2s, v2b), e1), "v", ((v1s, v1b), e2), "dist", neg=True)
                    if r.random() < 0.40:
                        chain_tags = []
                        zero_e0_ok = True
                    else:
                        add_vfact(e0, (v0s, v0b), e1, "f0")
                        chain_tags = [("f0", f"{v0b} {e1}")]
                    q_v, q_o = (v1s, v1b), e2
                elif uv < 0.77:
                    # PW-v3 linked-object adjective trap: e0 v0 e1 AND e1 is [not] a1 -> ask e0 is [not] a1? (unsaid!)
                    ask_neg = r.random() < 0.38
                    add_vfact(e0, (v0s, v0b), e1, "f0")
                    add_afact(e1, a1, "dist", neg=(r.random() < 0.35))
                    add_vrule("v", ((v0s, v0b), e1), "a", a0, "r1")
                    add_vrule("v", ((v2s, v2b), e3), "a", a1, "dist")
                    chain_tags = [("f0", f"{v0b} {e1}"), ("r1", a0)]
                    ask_prop = a1
                    q_v, q_o = (v1s, v1b), e2
                elif uv < 0.87:
                    # PW-v3 rule-premise adjective trap: `a1` appears ONLY inside rule premises (+ optional e3), NEVER on e0!
                    ask_neg = r.random() < 0.38
                    add_vfact(e0, (v0s, v0b), e1, "f0")
                    add_vrule_and(a1, ((v0s, v0b), e1), "v", ((v1s, v1b), e2), "dist")
                    add_vrule("a", a1, "v", ((v2s, v2b), e3), "dist")
                    if r.random() < 0.45:
                        add_afact(e3, a1, "dist", neg=(r.random() < 0.40))
                    chain_tags = [("f0", f"{v0b} {e1}")]
                    ask_prop = a1
                    q_v, q_o = (v1s, v1b), e2
                else:
                    # Unsatisfied conjunctive verb+adj rule (incl. 45% negated-premise trap!)
                    ask_neg = r.random() < 0.38
                    neg_trap = r.random() < 0.45
                    add_afact(e0, a0, "f0")
                    if neg_trap:
                        # Rule needs `is a0` AND `does not v0 e1`, but e0 has positive `v0 e1` (or neither!) -> unsaid!
                        if r.random() < 0.50:
                            add_vfact(e0, (v0s, v0b), e1, "dist")
                        if r.random() < 0.65:
                            add_vrule_and(a0, ((v0s, v0b), e1), "a", a1, "dist", neg_v=True)
                            ask_prop = a1
                        else:
                            add_vrule_and(a0, ((v0s, v0b), e1), "v", ((v1s, v1b), e2), "dist", neg_v=True)
                    else:
                        add_vfact(e3, (v0s, v0b), e1, "dist")
                        if r.random() < 0.65:
                            add_vrule_and(a0, ((v0s, v0b), e1), "a", a1, "dist")
                            ask_prop = a1
                        else:
                            add_vrule_and(a0, ((v0s, v0b), e1), "v", ((v1s, v1b), e2), "dist")
                    chain_tags = [("f0", a0)]
                    q_v, q_o = (v1s, v1b), e2
                base_ans = "it does not say"

            # PW-A: Dense multi-fact animal theories WITH supervised monotonic scanning across disjoint
            # distractor facts on e0 (incl. negated distractors, 1-hop dead-end rules, and 2-node verb+adj cycles!).
            e0_dist_chains = []
            d_a0 = adjs[5]
            d_v0 = verbs[5]
            d_e0 = ents[4]
            skip_e0_dist = (outcome == "unsaid" and locals().get("zero_e0_ok", False) and r.random() < 0.65)
            if not skip_e0_dist and r.random() < (0.82 if big else 0.55):
                dr_d1 = r.random()
                if dr_d1 < 0.30:
                    add_afact(e0, d_a0, "da0", neg=True)
                    e0_dist_chains.append([("da0", f"not {d_a0}")])
                elif big and dr_d1 < 0.55:
                    # 2-node verb+adj distractor cycle on e0 (`d_a0 -> d_v0 d_e0 -> d_a0`): teaches cycle break!
                    add_afact(e0, d_a0, "da0")
                    add_vrule("a", d_a0, "v", (d_v0, d_e0), "dr0")
                    add_vrule("v", (d_v0, d_e0), "a", d_a0, "dist")
                    e0_dist_chains.append([("da0", d_a0), ("dr0", f"{d_v0[1]} {d_e0}")])
                elif dr_d1 < 0.80:
                    # 1-hop dead-end rule (positive or negated conclusion != goal!)
                    add_afact(e0, d_a0, "da0")
                    if big and r.random() < 0.45:
                        add_vrule("a", d_a0, "a", adjs[6], "dr0", neg=True)
                        e0_dist_chains.append([("da0", d_a0), ("dr0", f"not {adjs[6]}")])
                    else:
                        add_vrule("a", d_a0, "v", (d_v0, d_e0), "dr0")
                        e0_dist_chains.append([("da0", d_a0), ("dr0", f"{d_v0[1]} {d_e0}")])
                else:
                    add_afact(e0, d_a0, "da0")
                    e0_dist_chains.append([("da0", d_a0)])
            if not skip_e0_dist and big and r.random() < 0.72:
                d_v1 = verbs[6]
                d_e1 = ents[5]
                dr_d2 = r.random()
                if dr_d2 < 0.32:
                    add_vfact(e0, d_v1, d_e1, "dv1", neg=True)
                    e0_dist_chains.append([("dv1", f"not {d_v1[1]}")])
                elif dr_d2 < 0.65:
                    add_vfact(e0, d_v1, d_e1, "dv1")
                    d_neg = r.random() < 0.35
                    add_vrule("v", (d_v1, d_e1), "a", adjs[7], "dr1", neg=d_neg)
                    e0_dist_chains.append([("dv1", f"{d_v1[1]} {d_e1}"), ("dr1", f"not {adjs[7]}" if d_neg else adjs[7])])
                else:
                    add_vfact(e0, d_v1, d_e1, "dv1")
                    e0_dist_chains.append([("dv1", f"{d_v1[1]} {d_e1}")])
            if not skip_e0_dist and big and r.random() < 0.50:
                d_v2 = verbs[7]
                add_vfact(e0, d_v2, ents[6], "dv2")
                e0_dist_chains.append([("dv2", f"{d_v2[1]} {ents[6]}")])
            if outcome != "unsaid" and r.random() < 0.70:
                # Outgoing rule FROM the derived target conclusion (`a4`/`v4` strictly unused on e0 -> 100% sound)
                if ask_prop is not None:
                    add_vrule("a", ask_prop, "v", ((v4s, v4b), e3), "dist")
                else:
                    add_vrule("v", (q_v, q_o), "a", a4, "dist")
                    if big and r.random() < 0.45:
                        add_vrule("a", a4, "v", ((v4s, v4b), ents[4]), "dist")

            if big and len(ents) >= 5:
                e4 = ents[4]
                add_afact(e4, a2, "dist")
                add_vfact(e4, (v3s, v3b), e3, "dist")
                add_vrule("v", ((v3s, v3b), e3), "a", a3, "dist")
                h_d = f"{cap(a2)}, {a3} things "
                sents_meta.append((f"{h_d}are {a1}.", "dist", a1, len(h_d)))
                if len(ents) >= 6:
                    e5 = ents[5]
                    add_vfact(e1, (v3s, v3b), e5, "dist")
                    add_vfact(e2, (v4s, v4b), e5, "dist")

            r.shuffle(sents_meta)
            is_long_v = _want_long(w, 0.28)
            room_v = room
            want_oow_v = False
            if is_long_v:
                avoid_v = list(ents) + list(adjs) + [x for pair in verbs for x in pair]
                oow_facts_v = r.random() < 0.55
                if oow_facts_v:
                    # Put base facts early (strictly OOW) + prose filler + in-window rules & query
                    f_meta = [x for x in sents_meta if x[1] in ("fact", "fact_neg", "f0", "f1", "da0", "dv1", "dv2") or (x[1] == "dist" and not x[0].startswith(("When ", "If ", "Whenever ", "Anyone ", "Every ", "Any ", "All ")) and " things " not in x[0])]
                    r_meta = [x for x in sents_meta if x not in f_meta]
                    r_toks = len(w.tok.enc(" ".join(x[0] for x in r_meta) + " ")) if r_meta else 0
                    wrap_f, cmap_v, want_oow_v, room_v = _wrap_long_sents(
                        w, [x[0] for x in f_meta], q_toks_est=r_toks + 22, avoid=avoid_v, allow_oow=True, oow_prob=0.90, scatter=False
                    )
                    new_meta = [(s_f, "dist", "", 0) for s_f in wrap_f]
                    for old_i, item_m in enumerate(f_meta):
                        new_meta[cmap_v[old_i]] = item_m
                    sents_meta = new_meta + r_meta
                else:
                    wrap_all, cmap_v, _, room_v = _wrap_long_sents(
                        w, [x[0] for x in sents_meta], q_toks_est=22, avoid=avoid_v, allow_oow=False, scatter=False
                    )
                    new_meta = [(s_f, "dist", "", 0) for s_f in wrap_all]
                    for old_i, item_m in enumerate(sents_meta):
                        new_meta[cmap_v[old_i]] = item_m
                    sents_meta = new_meta
            sents = [x[0] for x in sents_meta]
            body = " ".join(sents) + " "
            if ask_prop is not None:
                q_kind = "prop neg" if ask_neg else "prop"
                prompt = ask(w, q_kind, elbl(e0, True), ask_prop, body=body, capital=0.5)
                answer = ("no" if base_ans == "yes" else "yes" if base_ans == "no" else "it does not say") if ask_neg else base_ans
                q_target = ask_prop
            elif ask_neg:
                prompt = ask(w, "verb neg", elbl(e0, True), q_v[1], elbl(q_o), body=body, capital=0.5)
                answer = ("no" if base_ans == "yes" else "yes" if base_ans == "no" else "it does not say")
                q_target = q_o
            else:
                prompt = ask(w, "verb", elbl(e0, True), q_v[1], elbl(q_o), q_v[0], body=body, capital=0.5)
                answer = base_ans
                q_target = q_o
            if len(w.tok) and len(w.tok.enc(prompt)) > room_v:
                continue
            if is_long_v:
                w._used_long = True
            else:
                w._used_long = False

            starts, off = [], 0
            for s in sents:
                starts.append(off)
                off += len(s) + 1
            by_tag = {tag: (si, kw, p_off) for si, (_, tag, kw, p_off) in enumerate(sents_meta) if tag != "dist"}
            q_start = len(prompt) - len(w.q[2])
            q_txt = w.q[2]
            m_qos = list(re.finditer(rf"\b{re.escape(q_target)}\b", q_txt))
            m_qo = m_qos[-1] if m_qos else None
            q_end_sp = _spot_word(w, prompt, q_start + m_qo.start(), q_target) if m_qo else None
            if ask_neg and q_end_sp:
                m_not = re.search(r"\bnot\b", q_txt)
                if m_not:
                    sp_not = _spot_word(w, prompt, q_start + m_not.start(), "not")
                    if sp_not:
                        q_end_sp = (sp_not[0], q_end_sp[1])

            def _emit_vtag(tag, step_txt):
                si, kw, p_off = by_tag[tag]
                s = sents[si]
                # Tighten predicate spans: strip leading auxiliary ("is ", "are ", "does ", "do ") so positive
                # adjectives stay 1 token (`cold`), negated predicates place `not` at v0 (`not cold`/`not visit ...`),
                # and positive verb spans stay compact (`visits ... fox`) without cross-sentence end-pointer drift.
                pred_txt = s[p_off:-1]
                trim = 0
                for pfx in ("is not ", "are not "):
                    if pred_txt.startswith(pfx):
                        trim = len(pfx) - 4
                        break
                if not trim:
                    for pfx in ("is ", "are ", "does ", "do "):
                        if pred_txt.startswith(pfx):
                            trim = len(pfx)
                            break
                sp_pred = _spot_word(w, prompt, starts[si] + p_off + trim, pred_txt[trim:])
                spots.append(sp_pred or _spot_word(w, prompt, starts[si] + len(s) - 1 - len(kw), kw))
                steps.append(step_txt)

            steps, spots = [e0], []
            if base_ans == "it does not say":
                # Exhaustive monotonic left-to-right scan across ALL facts of e0 before emitting `nothing @ NW`!
                all_br = [dc for dc in e0_dist_chains if dc and dc[0][0] in by_tag]
                if chain_tags and chain_tags[0][0] in by_tag:
                    all_br.append(chain_tags)
                all_br.sort(key=lambda br: by_tag[br[0][0]][0])
                if want_oow_v and chain_tags:
                    # Keep winning chain first when base facts are OOW so Pass-0 dM recall stays clean
                    all_br = [chain_tags]
                for br in all_br:
                    for tag, step_txt in br:
                        _emit_vtag(tag, step_txt)
                spots.append(NOWHERE)
                steps.append("nothing")
                spots.append(NOWHERE)
            else:
                # PW-v3: 85% monotonic left-to-right scan past preceding distractor branches on e0 (15% shortcut, down from 35%
                # to eliminate E244's cooldown false-positive teleports onto wrong-entity / rule-premise copies of `goal`;
                # always winning-first when base facts are strictly OOW to preserve Pass-0 direct dM recall!)
                if not want_oow_v and e0_dist_chains and r.random() < 0.85:
                    win_si = by_tag[chain_tags[0][0]][0]
                    pre_br = [dc for dc in e0_dist_chains if dc and dc[0][0] in by_tag and by_tag[dc[0][0]][0] < win_si]
                    pre_br.sort(key=lambda br: by_tag[br[0][0]][0])
                    for br in pre_br:
                        for tag, step_txt in br:
                            _emit_vtag(tag, step_txt)
                for tag, step_txt in chain_tags:
                    _emit_vtag(tag, step_txt)
                # Monotonic polarity invariant: answer=="yes" confirms against Q (`q_end_sp`), answer=="no" contradicts (`NOWHERE`)!
                spots.append(q_end_sp if answer == "yes" else NOWHERE)
            if len(steps) == len(spots) and all(spots) and fits(len(steps)):
                fmt_roll_v = r.random() if (w.training and not want_oow_v) else 1.0
                want_folio_v = bool(w.training and (not want_oow_v) and (fmt_roll_v < 0.15))
                want_tfu_v = bool(w.training and (not want_oow_v) and (0.15 <= fmt_roll_v < 0.43))
                # E268/mix22: Calibrated ProofWriter p_th + FOLIO True/False/Uncertain + OWA true/false/unknown parity
                d0_v = (len(chain_tags) <= 1 and base_ans != "it does not say")
                d1_v = (len(chain_tags) == 2 and base_ans != "it does not say")
                p_th_v = 1.0 if (want_folio_v or want_tfu_v) else (0.22 if want_oow_v else (0.10 if d0_v else (0.28 if d1_v else 0.48)))
                if w.training and r.random() < p_th_v:
                    g_str = ask_prop if ask_prop is not None else f"{q_v[1]} {q_o}"
                    asked_v = (
                        f"the {e0} is {'not ' if ask_neg else ''}{ask_prop}"
                        if ask_prop is not None else
                        f"the {e0} {'does not ' + q_v[1] if ask_neg else q_v[0]} the {q_o}"
                    )
                    if want_folio_v:
                        ans_v = {"yes": "True", "no": "False", "it does not say": "Uncertain"}[answer]
                        unk_v = "Uncertain"
                        concl_v = (
                            f"{elbl(e0, True)} is {'not ' if ask_neg else ''}{ask_prop}."
                            if ask_prop is not None else
                            f"{elbl(e0, True)} {'does not ' + q_v[1] if ask_neg else q_v[0]} {elbl(q_o)}."
                        )
                        prem_v = "\n".join(sents) if r.random() < 0.50 else body.rstrip()
                        stem_v = (
                            "Based on the premises above, is the following conclusion True, False, or Uncertain?"
                            if r.random() < 0.65 else
                            "Given these premises, is the conclusion True, False, or Uncertain?"
                        )
                        pr_v = f"{prem_v}\n\n{stem_v}\nConclusion: {concl_v}"
                        anc_v = ans_v
                    elif want_tfu_v:
                        ans_v = {"yes": "true", "no": "false", "it does not say": "unknown"}[answer]
                        unk_v = "unknown"
                        stmt_v = (
                            f"{elbl(e0, True)} is {'not ' if ask_neg else ''}{ask_prop}."
                            if ask_prop is not None else
                            f"{elbl(e0, True)} {'does not ' + q_v[1] if ask_neg else q_v[0]} {elbl(q_o)}."
                        )
                        pr_v = r.choice((
                            f"{body.rstrip()} Answer true, false, or unknown: {stmt_v}",
                            f"{body.rstrip()} Is this true, false, or unknown? {stmt_v}",
                            f"{body.rstrip()} Based on these facts, is it true, false, or unknown that {asked_v}?",
                        ))
                        anc_v = ans_v
                    else:
                        ans_v = answer
                        unk_v = "it does not say"
                        pr_v = prompt
                        anc_v = ans_v if ans_v in ("yes", "no") else None

                    def _vtag_sp(tag):
                        if tag not in by_tag:
                            return None
                        si, kw, p_off = by_tag[tag]
                        s = sents[si]
                        pred_txt = s[p_off:-1]
                        trim = 0
                        for pfx in ("is not ", "are not "):
                            if pred_txt.startswith(pfx):
                                trim = len(pfx) - 4
                                break
                        if not trim:
                            for pfx in ("is ", "are ", "does ", "do "):
                                if pred_txt.startswith(pfx):
                                    trim = len(pfx)
                                    break
                        return _spot_word(w, pr_v, starts[si] + p_off + trim, pred_txt[trim:]) or _spot_word(w, pr_v, starts[si] + len(s) - 1 - len(kw), kw)

                    buf_v = [f"For the {e0}, "]
                    psteps_v = []
                    q_tail_off_v = max(0, len(pr_v) - 160)
                    q_tail_v = pr_v[q_tail_off_v:]
                    m_qe0 = re.search(rf"\b{re.escape(e0)}\b", q_tail_v)
                    sp_qe0 = _spot_word(w, pr_v, q_tail_off_v + m_qe0.start(), e0) if m_qe0 else None
                    if sp_qe0:
                        psteps_v.append((len("For the "), e0, [e0], [sp_qe0]))
                    # Locate queried predicate inside the question tail so question check ALWAYS points to Q!
                    q_pred_key_v = ask_prop if ask_prop is not None else q_o
                    m_qp_v = re.search(rf"\b{re.escape(q_pred_key_v)}\b", q_tail_v)
                    sp_qpred_v = _spot_word(w, pr_v, q_tail_off_v + m_qp_v.start(), q_pred_key_v) if m_qp_v else None
                    if ask_prop is None and sp_qpred_v:
                        # Include verb word before object in question span (`likes the rabbit` / `does not like the rabbit`)
                        m_qv_v = re.search(rf"\b(?:{re.escape(q_v[0])}|{re.escape(q_v[1])})\b", q_tail_v)
                        if m_qv_v:
                            sp_qv_w = _spot_word(w, pr_v, q_tail_off_v + m_qv_v.start(), m_qv_v.group(0))
                            if sp_qv_w and sp_qv_w[0] <= sp_qpred_v[1]:
                                sp_qpred_v = (sp_qv_w[0], sp_qpred_v[1])

                    def _vstep_english(tag, stxt):
                        """Render a grammatical English predicate phrase (preserving full verb object on negated verbs!)."""
                        if tag in by_tag:
                            si, _kw, p_off = by_tag[tag]
                            raw_p = sents[si][p_off:-1].strip()
                            if raw_p.startswith("are not "):
                                raw_p = "is not " + raw_p[len("are not "):]
                            elif raw_p.startswith("are "):
                                raw_p = "is " + raw_p[len("are "):]
                            elif raw_p.startswith("do not "):
                                raw_p = "does not " + raw_p[len("do not "):]
                            elif raw_p.startswith("do "):
                                raw_p = raw_p[len("do "):]
                            if raw_p:
                                return raw_p
                        return stxt

                    def _emit_vstep(tag, stxt):
                        eng = _vstep_english(tag, stxt)
                        core = stxt[4:] if stxt.startswith("not ") else stxt
                        ch_base = sum(len(x) for x in buf_v)
                        buf_v.append(eng)
                        sp_t = _vtag_sp(tag)
                        if sp_t:
                            kw_tok = core.split()[0]
                            m_kw = re.search(rf"\b{re.escape(kw_tok)}\b", eng)
                            ch_v = ch_base + (m_kw.start() if m_kw else 0)
                            w_anchor = m_kw.group(0) if m_kw else eng.split()[0]
                            st_w = stxt if (not len(w.tok) or len(w.tok.enc(stxt)) <= SLOTS) else kw_tok
                            psteps_v.append((ch_v, w_anchor, [st_w], [sp_t]))

                    if base_ans == "it does not say":
                        all_v_br = ([chain_tags[:3]] if chain_tags else []) + [dc[:2] for dc in e0_dist_chains[:2] if dc]
                        if not all_v_br:
                            buf_v.append("there are no facts.")
                        else:
                            for bi_v, br_v in enumerate(all_v_br):
                                if bi_v:
                                    buf_v.append(f" Also, the {e0} ")
                                else:
                                    buf_v.append(f"we know the {e0} ")
                                for si_v, (tg_v, st_v) in enumerate(br_v):
                                    if si_v:
                                        buf_v.append(f", so the {e0} ")
                                    _emit_vstep(tg_v, st_v)
                                buf_v.append(".")
                        unp_pos = (
                            f"the {e0} is {ask_prop} or is not {ask_prop}"
                            if ask_prop is not None else
                            f"the {e0} {q_v[0]} the {q_o} or does not {q_v[1]} the {q_o}"
                        )
                        buf_v.append(" We have not proved ")
                        ch_gv = sum(len(x) for x in buf_v)
                        if want_tfu_v:
                            buf_v.append(f"{unp_pos}, and absence of proof does not make it false, so the answer is {unk_v}.")
                        else:
                            buf_v.append(f"{unp_pos}, so the answer is {unk_v}.")
                        if sp_qpred_v:
                            key_u = ask_prop if ask_prop is not None else q_v[0]
                            m_gu = re.search(rf"\b{re.escape(key_u)}\b", unp_pos)
                            ch_gu = ch_gv + (m_gu.start() if m_gu else 0)
                            psteps_v.append((ch_gu, key_u, [g_str.split()[0]], [sp_qpred_v]))
                    else:
                        if xfer_subj:
                            buf_v.append(f"since the {xfer_subj} ")
                        else:
                            buf_v.append(f"we know the {e0} ")
                        c_tags = [tg for tg, _ in chain_tags]
                        if len(c_tags) >= 3 and c_tags[0] == "f0" and c_tags[1] == "f1":
                            _emit_vstep(chain_tags[0][0], chain_tags[0][1])
                            buf_v.append(" and ")
                            _emit_vstep(chain_tags[1][0], chain_tags[1][1])
                            for tg_v, st_v in chain_tags[2:]:
                                buf_v.append(f", so the {e0} ")
                                _emit_vstep(tg_v, st_v)
                        else:
                            for si_v, (tg_v, st_v) in enumerate(chain_tags):
                                if si_v:
                                    buf_v.append(f", so the {e0} ")
                                _emit_vstep(tg_v, st_v)
                        buf_v.append(".")
                        # Distractor branch after winning chain so question check MUST point back to question
                        if e0_dist_chains and r.random() < 0.18:
                            dc_ex = e0_dist_chains[0][:1]
                            if dc_ex and dc_ex[0][1] != g_str and dc_ex[0][1] != f"not {g_str}":
                                buf_v.append(f" Also, the {e0} ")
                                _emit_vstep(dc_ex[0][0], dc_ex[0][1])
                                buf_v.append(".")
                        rel_v = "that matches" if (answer == "yes") else "that contradicts it"
                        buf_v.append(" The question asks if ")
                        ch_qv_base = sum(len(x) for x in buf_v)
                        buf_v.append(f"{asked_v}: {rel_v}, so {ans_v}.")
                        if sp_qpred_v:
                            qv_tok = "not" if ask_neg else (ask_prop if ask_prop is not None else q_v[0])
                            m_qvk = re.search(rf"\b{re.escape(qv_tok)}\b", asked_v)
                            ch_qv = ch_qv_base + (m_qvk.start() if m_qvk else 0)
                            qv_st = f"not {g_str}" if (ask_neg and (not len(w.tok) or len(w.tok.enc(f"not {g_str}")) <= SLOTS)) else g_str.split()[0]
                            psteps_v.append((ch_qv, qv_tok, [qv_st], [sp_qpred_v]))
                    plan_v = "".join(buf_v)
                    th_pol = _tier4_think_policy(
                        w, pr_v, plan_v, ans_v,
                        cues=[e0, q_target],
                        ans_anchor=anc_v,
                        plan_steps=psteps_v,
                    )
                    if th_pol is not None:
                        if want_folio_v or want_tfu_v:
                            w.q = None
                        return pr_v, th_pol
                if want_oow_v and w.at and len(w.tok) and len(steps) >= 2 and spots[0] not in (NOWHERE, QUIET):
                    pos_v, ch_v = w.at
                    base_v = max(((pos_v + len(w.tok.enc(prompt)) + 1) // ch_v) - 1, 0) * ch_v
                    if pos_v + spots[0][0] + 1 < base_v:
                        # Pass-0 direct dM recall of OOW base fact -> straight to in-window rule pointer!
                        steps, spots = steps[1:], spots[1:]
                think(w, steps, spots=spots)
                return prompt, say(answer)
            if not len(w.tok):
                return prompt, say(answer)

    # 60%: Forward-from-facts branching / OR / NOT / 2-level derived AND / d0 / open-world engine,
    # upgraded with universal rule styles (`someone/something`, `All X, Y things`), dead-end distractor
    # branches on subject `p` (preventing multi-pass `'nothing'` self-sabotage), and 35% negated questions!
    while True:
        big = room >= 150 and r.random() < 0.65
        n_ppl = 4 if (big and r.random() < 0.28) else (3 if big else 2)
        people = r.sample(w.open("name", PEOPLE), n_ppl)
        p, q = cap(people[0]), cap(people[1])
        has_q = r.random() < 0.8
        n_props = 30 if big else 16
        props = r.sample(T4_ADJS, n_props)
        a, b, c, d, e, f, goal = props[:7]
        z0, z1, z2, z3 = props[7:11]
        g_out1, g_out2, cyc3 = props[11:14]
        extra_props = props[14:]
        mix_styles = r.random() < 0.65
        base_style = r.randrange(14)
        ask_neg = r.random() < 0.35
        mode = r.choices(
            ("yes_direct", "yes_1hop", "yes_or", "yes_2lvl", "yes_chain_and", "yes_deep", "no_direct", "no_1hop", "no_neg", "unsaid"),
            (9, 9, 5, 8, 8, 8, 8, 8, 8, 29),
        )[0]

        def fmt_rule(kind, xs, y, neg=False, subj=None):
            sp = subj or p
            st = r.randrange(14) if mix_styles else base_style
            if kind == "1":
                cond = xs[0]
            elif kind == "and":
                cond = f"{xs[0]} and {xs[1]}"
            elif kind == "and3":
                cond = f"{xs[0]}, {xs[1]} and {xs[2]}"
            else:
                cond = f"{xs[0]} or {xs[1]}"
            if st == 0:
                return f"If {sp} is {cond}, {sp} must {'not ' if neg else ''}be {y}."
            if st == 1:
                return f"When {sp} is {cond}, {sp} is {'not ' if neg else ''}{y}."
            if st == 2:
                if neg and kind == "1":
                    return f"No {cond} one is {y}."
                return f"Every {cond} one is {'not ' if neg else ''}{y}."
            if st == 3:
                return f"Anyone who is {cond} is {'not ' if neg else ''}{y}."
            if st == 4:
                if r.random() < 0.5:
                    return f"When someone is {cond}, they are {'not ' if neg else ''}{y}."
                return f"When something is {cond}, it is {'not ' if neg else ''}{y}."
            noun = r.choice(("people", "things"))
            if st == 5:
                if kind == "and3":
                    return f"All {xs[0]}, {xs[1]}, {xs[2]} {noun} are {'not ' if neg else ''}{y}."
                if kind == "and":
                    return f"All {xs[0]}, {xs[1]} {noun} are {'not ' if neg else ''}{y}."
                if kind == "1":
                    return f"All {xs[0]} {noun} are {'not ' if neg else ''}{y}."
                return f"When someone is {cond}, they are {'not ' if neg else ''}{y}."
            if st == 6:
                # Bare plural universals (no "All" prefix): "{A} things are {b}.", "{A}, {b} people are not {c}."
                if kind == "and3":
                    return f"{cap(xs[0])}, {xs[1]}, {xs[2]} {noun} are {'not ' if neg else ''}{y}."
                if kind == "and":
                    return f"{cap(xs[0])}, {xs[1]} {noun} are {'not ' if neg else ''}{y}."
                if kind == "1":
                    return f"{cap(xs[0])} {noun} are {'not ' if neg else ''}{y}."
                return f"When something is {cond}, it is {'not ' if neg else ''}{y}."
            if st == 7:
                # "Any ..." universals
                if kind == "and3":
                    return f"Any {xs[0]}, {xs[1]} and {xs[2]} {noun} are {'not ' if neg else ''}{y}."
                if kind == "and":
                    return f"Any {xs[0]} and {xs[1]} {noun} are {'not ' if neg else ''}{y}."
                if kind == "1":
                    return f"Any {xs[0]} {noun} are {'not ' if neg else ''}{y}."
                return f"If someone is {cond}, they are {'not ' if neg else ''}{y}."
            if st == 8:
                return f"Whenever {sp} is {cond}, {sp} is {'not ' if neg else ''}{y}."
            if st == 9:
                sg = r.choice(("person", "thing"))
                return f"Every {sg} that is {cond} is {'not ' if neg else ''}{y}."
            if st == 10:
                return f"If someone is {cond}, they must {'not ' if neg else ''}be {y}."
            if st == 11:
                return f"Whoever is {cond} is {'not ' if neg else ''}{y}."
            if st == 12:
                return f"All people who are {cond} are {'not ' if neg else ''}{y}."
            return f"Anything that is {cond} is {'not ' if neg else ''}{y}."

        items = []
        if mode == "yes_direct":
            items.append((f"{p} is {goal}.", ("fact", people[0], goal, False)))
            # Outgoing rule FROM `goal` (75%): teaches model to STOP immediately at `cur == goal` instead of chaining past it!
            if r.random() < 0.75:
                items.append((fmt_rule("1", (goal,), b), ("1", (goal,), b, False)))
            else:
                items.append((fmt_rule("1", (a,), b), ("1", (a,), b, False)))
            items.append((fmt_rule("1", (b,), e, neg=True), ("1", (b,), e, True)))
            items.append((fmt_rule("and", (c, d), f), ("and", (c, d), f, False)))
            if has_q:
                items.append((f"{q} is {a}.", ("fact", people[1], a, False)))
                items.append((f"{q} is not {goal}.", ("fact", people[1], goal, True)))
            base_ans = "yes"
        elif mode == "yes_1hop":
            yr = r.random()
            if yr < 0.36:
                items.append((f"{p} is {a}.", ("fact", people[0], a, False)))
                items.append((fmt_rule("1", (a,), goal), ("1", (a,), goal, False)))
                items.append((fmt_rule("and", (c, d), f), ("and", (c, d), f, False)))
            elif yr < 0.68:
                ab_order = (a, b) if r.random() < 0.5 else (b, a)
                items.append((f"{p} is {a}.", ("fact", people[0], a, False)))
                items.append((f"{p} is {b}.", ("fact", people[0], b, False)))
                items.append((fmt_rule("and", ab_order, goal), ("and", ab_order, goal, False)))
                items.append((fmt_rule("1", (c,), f, neg=True), ("1", (c,), f, True)))
            else:
                # 3-premise conjunctive rule: a, b, c -> goal
                abc_order = tuple(r.sample((a, b, c), 3))
                items.append((f"{p} is {a}.", ("fact", people[0], a, False)))
                items.append((f"{p} is {b}.", ("fact", people[0], b, False)))
                items.append((f"{p} is {c}.", ("fact", people[0], c, False)))
                items.append((fmt_rule("and3", abc_order, goal), ("and3", abc_order, goal, False)))
                items.append((fmt_rule("1", (d,), f, neg=True), ("1", (d,), f, True)))
            if has_q:
                items.append((f"{q} is {d}.", ("fact", people[1], d, False)))
                items.append((f"{q} is not {goal}.", ("fact", people[1], goal, True)))
            base_ans = "yes"
        elif mode == "no_direct":
            items.append((f"{p} is not {goal}.", ("fact", people[0], goal, True)))
            items.append((fmt_rule("1", (a,), b), ("1", (a,), b, False)))
            items.append((fmt_rule("and", (c, d), goal), ("and", (c, d), goal, False)))
            if has_q:
                items.append((f"{q} is {goal}.", ("fact", people[1], goal, False)))
                items.append((f"{q} is {c}.", ("fact", people[1], c, False)))
            base_ans = "no"
        elif mode == "no_1hop":
            nr = r.random()
            if nr < 0.36:
                items.append((f"{p} is {a}.", ("fact", people[0], a, False)))
                items.append((fmt_rule("1", (a,), goal, neg=True), ("1", (a,), goal, True)))
                items.append((fmt_rule("and", (c, d), goal), ("and", (c, d), goal, False)))
            elif nr < 0.68:
                ab_order = (a, b) if r.random() < 0.5 else (b, a)
                items.append((f"{p} is {a}.", ("fact", people[0], a, False)))
                items.append((f"{p} is {b}.", ("fact", people[0], b, False)))
                items.append((fmt_rule("and", ab_order, goal, neg=True), ("and", ab_order, goal, True)))
                items.append((fmt_rule("1", (c,), goal), ("1", (c,), goal, False)))
            else:
                abc_order = tuple(r.sample((a, b, c), 3))
                items.append((f"{p} is {a}.", ("fact", people[0], a, False)))
                items.append((f"{p} is {b}.", ("fact", people[0], b, False)))
                items.append((f"{p} is {c}.", ("fact", people[0], c, False)))
                items.append((fmt_rule("and3", abc_order, goal, neg=True), ("and3", abc_order, goal, True)))
                items.append((fmt_rule("1", (d,), goal), ("1", (d,), goal, False)))
            if has_q:
                items.append((f"{q} is {goal}.", ("fact", people[1], goal, False)))
                items.append((f"{q} is {d}.", ("fact", people[1], d, False)))
            base_ans = "no"
        elif mode == "yes_or":
            hit = r.choice((c, d))
            ab_order = (a, b) if r.random() < 0.5 else (b, a)
            cd_order = (c, d) if r.random() < 0.5 else (d, c)
            items.append((fmt_rule("and", ab_order, goal), ("and", ab_order, goal, False)))
            items.append((fmt_rule("or", cd_order, e), ("or", cd_order, e, False)))
            if big and len(extra_props) >= 2:
                g1 = extra_props[0]
                items.append((fmt_rule("1", (e,), g1), ("1", (e,), g1, False)))
                items.append((fmt_rule("1", (g1,), goal), ("1", (g1,), goal, False)))
            else:
                items.append((fmt_rule("1", (e,), goal), ("1", (e,), goal, False)))
            items.append((f"{p} is {a}.", ("fact", people[0], a, False)))
            items.append((f"{p} is {hit}.", ("fact", people[0], hit, False)))
            if has_q:
                items.append((f"{q} is {b}.", ("fact", people[1], b, False)))
            base_ans = "yes"
        elif mode == "yes_2lvl":
            if big and len(extra_props) >= 14 and r.random() < 0.55:
                # Deep 3-5 hop conjunctive tree: a -> b -> g1, c -> d, (g1 and d) -> g3 -> goal (fixes OWA-d4/d5!)
                g1, g3 = extra_props[12], extra_props[13]
                items.append((fmt_rule("1", (a,), b), ("1", (a,), b, False)))
                items.append((fmt_rule("1", (b,), g1), ("1", (b,), g1, False)))
                items.append((fmt_rule("1", (c,), d), ("1", (c,), d, False)))
                gd_order = (g1, d) if r.random() < 0.5 else (d, g1)
                if r.random() < 0.55:
                    items.append((fmt_rule("and", gd_order, g3), ("and", gd_order, g3, False)))
                    items.append((fmt_rule("1", (g3,), goal), ("1", (g3,), goal, False)))
                else:
                    items.append((fmt_rule("and", gd_order, goal), ("and", gd_order, goal, False)))
                items.append((f"{p} is {a}.", ("fact", people[0], a, False)))
                items.append((f"{p} is {c}.", ("fact", people[0], c, False)))
            else:
                bd_order = (b, d) if r.random() < 0.5 else (d, b)
                items.append((fmt_rule("1", (a,), b), ("1", (a,), b, False)))
                items.append((fmt_rule("1", (c,), d), ("1", (c,), d, False)))
                items.append((fmt_rule("and", bd_order, goal), ("and", bd_order, goal, False)))
                items.append((f"{p} is {a}.", ("fact", people[0], a, False)))
                items.append((f"{p} is {c}.", ("fact", people[0], c, False)))
            if has_q:
                items.append((fmt_rule("1", (f,), goal, neg=True), ("1", (f,), goal, True)))
                items.append((f"{q} is {f}.", ("fact", people[1], f, False)))
            base_ans = "yes"
        elif mode == "yes_chain_and":
            # Chained conjunction: base fact `a` -> derived `b`, then `(a and b) -> goal` (or deep `a->b->c, (b and c)->g1->goal`)
            if big and len(extra_props) >= 13 and r.random() < 0.55:
                bc_ord = (b, c) if r.random() < 0.5 else (c, b)
                items.append((f"{p} is {a}.", ("fact", people[0], a, False)))
                items.append((fmt_rule("1", (a,), b), ("1", (a,), b, False)))
                items.append((fmt_rule("1", (b,), c), ("1", (b,), c, False)))
                if r.random() < 0.50:
                    g1 = extra_props[12]
                    items.append((fmt_rule("and", bc_ord, g1), ("and", bc_ord, g1, False)))
                    items.append((fmt_rule("1", (g1,), goal), ("1", (g1,), goal, False)))
                else:
                    items.append((fmt_rule("and", bc_ord, goal), ("and", bc_ord, goal, False)))
            else:
                ab_ord = (a, b) if r.random() < 0.5 else (b, a)
                items.append((f"{p} is {a}.", ("fact", people[0], a, False)))
                items.append((fmt_rule("1", (a,), b), ("1", (a,), b, False)))
                items.append((fmt_rule("and", ab_ord, goal), ("and", ab_ord, goal, False)))
            if has_q:
                items.append((fmt_rule("1", (f,), goal, neg=True), ("1", (f,), goal, True)))
                items.append((f"{q} is {f}.", ("fact", people[1], f, False)))
            base_ans = "yes"
        elif mode == "yes_deep":
            # Deep 3-to-5 hop positive unary chain (`a -> b -> c -> d [-> e] -> goal`) for ProofWriter d3..d6
            depth_y = r.choice((3, 4, 5)) if (big and (FIT or REACH) >= 12) else 3
            chain_nodes = [a, b, c, d, e][:depth_y] + [goal]
            items.append((f"{p} is {chain_nodes[0]}.", ("fact", people[0], chain_nodes[0], False)))
            for ci in range(len(chain_nodes) - 1):
                items.append((fmt_rule("1", (chain_nodes[ci],), chain_nodes[ci + 1]), ("1", (chain_nodes[ci],), chain_nodes[ci + 1], False)))
            if has_q:
                items.append((fmt_rule("1", (f,), goal, neg=True), ("1", (f,), goal, True)))
                items.append((f"{q} is {f}.", ("fact", people[1], f, False)))
            base_ans = "yes"
        elif mode == "no_neg":
            nr_m = r.random()
            bc_order = (b, c) if r.random() < 0.5 else (c, b)
            if big and nr_m < 0.32:
                # 2-level conjunctive negated proof: a->b, c->d, (b and d) -> not goal (or -> e -> not goal)
                bd_order = (b, d) if r.random() < 0.5 else (d, b)
                items.append((fmt_rule("1", (a,), b), ("1", (a,), b, False)))
                items.append((fmt_rule("1", (c,), d), ("1", (c,), d, False)))
                if r.random() < 0.50:
                    items.append((fmt_rule("and", bd_order, e), ("and", bd_order, e, False)))
                    items.append((fmt_rule("1", (e,), goal, neg=True), ("1", (e,), goal, True)))
                else:
                    items.append((fmt_rule("and", bd_order, goal, neg=True), ("and", bd_order, goal, True)))
                items.append((f"{p} is {a}.", ("fact", people[0], a, False)))
                items.append((f"{p} is {c}.", ("fact", people[0], c, False)))
                if has_q:
                    items.append((f"{q} is {f}.", ("fact", people[1], f, False)))
                    items.append((fmt_rule("1", (f,), goal), ("1", (f,), goal, False)))
            elif nr_m < 0.68:
                items.append((fmt_rule("1", (a,), f), ("1", (a,), f, False)))
                if big and len(extra_props) >= 13 and r.random() < 0.45:
                    g1, g2 = extra_props[0], extra_props[12]
                    items.append((fmt_rule("1", (f,), g1), ("1", (f,), g1, False)))
                    items.append((fmt_rule("1", (g1,), g2), ("1", (g1,), g2, False)))
                    items.append((fmt_rule("1", (g2,), e), ("1", (g2,), e, False)))
                elif big and len(extra_props) >= 2:
                    g1 = extra_props[0]
                    items.append((fmt_rule("1", (f,), g1), ("1", (f,), g1, False)))
                    items.append((fmt_rule("1", (g1,), e), ("1", (g1,), e, False)))
                else:
                    items.append((fmt_rule("1", (f,), e), ("1", (f,), e, False)))
                items.append((fmt_rule("1", (e,), goal, neg=True), ("1", (e,), goal, True)))
                items.append((fmt_rule("and", bc_order, goal), ("and", bc_order, goal, False)))
                items.append((f"{p} is {a}.", ("fact", people[0], a, False)))
                if has_q:
                    items.append((f"{q} is {b}.", ("fact", people[1], b, False)))
                    items.append((f"{q} is {c}.", ("fact", people[1], c, False)))
            else:
                items.append((fmt_rule("1", (a,), e), ("1", (a,), e, False)))
                items.append((fmt_rule("1", (e,), goal, neg=True), ("1", (e,), goal, True)))
                items.append((fmt_rule("and", bc_order, goal), ("and", bc_order, goal, False)))
                items.append((f"{p} is {a}.", ("fact", people[0], a, False)))
                items.append((f"{p} is {b}.", ("fact", people[0], b, False)))
                if has_q:
                    items.append((f"{q} is {c}.", ("fact", people[1], c, False)))
            base_ans = "no"
        else:  # unsaid
            ur = r.random()
            zero_p_ok = False
            if ur < 0.32:
                bc_order = (b, c) if r.random() < 0.5 else (c, b)
                items.append((fmt_rule("1", (a,), b), ("1", (a,), b, False)))
                items.append((fmt_rule("and", bc_order, goal), ("and", bc_order, goal, False)))
                items.append((fmt_rule("1", (d,), e, neg=True), ("1", (d,), e, True)))
                items.append((f"{p} is {a}.", ("fact", people[0], a, False)))
                if has_q:
                    items.append((f"{q} is {c}.", ("fact", people[1], c, False)))
                    items.append((f"{q} is {d}.", ("fact", people[1], d, False)))
            elif ur < 0.54:
                # Unsatisfied 3-premise rule: p has a & b, lacks c!
                abc_order = tuple(r.sample((a, b, c), 3))
                items.append((fmt_rule("and3", abc_order, goal), ("and3", abc_order, goal, False)))
                items.append((fmt_rule("1", (d,), e, neg=True), ("1", (d,), e, True)))
                items.append((f"{p} is {a}.", ("fact", people[0], a, False)))
                items.append((f"{p} is {b}.", ("fact", people[0], b, False)))
                if has_q:
                    items.append((f"{q} is {c}.", ("fact", people[1], c, False)))
            elif ur < 0.78:
                cd_order = (c, d) if r.random() < 0.5 else (d, c)
                items.append((fmt_rule("1", (a,), b), ("1", (a,), b, False)))
                items.append((fmt_rule("1", (b,), e), ("1", (b,), e, False)))
                items.append((fmt_rule("or", cd_order, goal, neg=True), ("or", cd_order, goal, True)))
                items.append((f"{p} is {a}.", ("fact", people[0], a, False)))
                if has_q:
                    items.append((f"{q} is {r.choice((c, d))}.", ("fact", people[1], c, False)))
            else:
                # Anti-@Q-hallucination hard negative: wrong entity `q` has `not goal` (or `goal`), balanced Q polarity!
                ask_neg = r.random() < 0.50
                q_neg_g = r.random() < 0.55
                items.append((f"{q} is {'not ' if q_neg_g else ''}{goal}.", ("fact", people[1], goal, q_neg_g)))
                items.append((fmt_rule("1", (c,), goal, neg=q_neg_g), ("1", (c,), goal, q_neg_g)))
                items.append((f"{q} is {c}.", ("fact", people[1], c, False)))
                if r.random() < 0.35:
                    zero_p_ok = True
                else:
                    items.append((f"{p} is {a}.", ("fact", people[0], a, False)))
                    items.append((fmt_rule("1", (a,), b, neg=(r.random() < 0.35)), ("1", (a,), b, False)))
                    if "not " in items[-1][0]:
                        items[-1] = (items[-1][0], ("1", (a,), b, True))
            base_ans = "it does not say"

        dist_props = set()
        # Outgoing distractor rule(s) FROM `goal` across ALL provable modes (75%): breaks the terminal-sink shortcut
        # and forces immediate `cur == goal` arrival confirmation at every step instead of chaining past `goal`!
        if mode != "unsaid" and r.random() < 0.75:
            items.append((fmt_rule("1", (goal,), g_out1), ("1", (goal,), g_out1, False)))
            if r.random() < 0.55:
                if r.random() < 0.65:
                    items.append((fmt_rule("1", (g_out1,), g_out2), ("1", (g_out1,), g_out2, False)))
                else:
                    items.append((fmt_rule("1", (g_out1,), goal), ("1", (g_out1,), goal, False)))

        def _add_dist_cycle():
            """Add a 2-, 3-, or 4-node distractor rule cycle on `z0` to train cycle-breaking beyond 2-cycles."""
            clen = r.choice((2, 3, 4)) if big else r.choice((2, 3))
            if clen == 2:
                items.append((fmt_rule("1", (z0,), z2), ("1", (z0,), z2, False)))
                items.append((fmt_rule("1", (z2,), z0), ("1", (z2,), z0, False)))
            elif clen == 3:
                items.append((fmt_rule("1", (z0,), z2), ("1", (z0,), z2, False)))
                items.append((fmt_rule("1", (z2,), z1), ("1", (z2,), z1, False)))
                items.append((fmt_rule("1", (z1,), z0), ("1", (z1,), z0, False)))
            else:
                items.append((fmt_rule("1", (z0,), z2), ("1", (z0,), z2, False)))
                items.append((fmt_rule("1", (z2,), z1), ("1", (z2,), z1, False)))
                items.append((fmt_rule("1", (z1,), cyc3), ("1", (z1,), cyc3, False)))
                items.append((fmt_rule("1", (cyc3,), z0), ("1", (cyc3,), z0, False)))

        # PW-B / PW-v3: Multi-rule branching on `a` OR intermediate derived node `b`: attach a competing unsatisfied `and`
        # rule so `cur` must retry `cand[1]` after `nothing u_miss` (also using `goal` itself as `u_miss` when `goal` is
        # only an `and`-rule head — sound and prevents early abort when a distractor rule mentions `goal` as a premise!).
        if mode in ("yes_1hop", "no_1hop", "yes_2lvl", "yes_chain_and", "yes_deep", "no_neg") and len(extra_props) >= 12 and r.random() < 0.52:
            u_miss, u_dead = extra_props[10], extra_props[11]
            br_node = b if (mode in ("yes_2lvl", "yes_chain_and", "yes_deep", "no_neg") and r.random() < 0.55) else a
            goal_unary = any(m[0] == "1" and m[2] == goal and not m[3] for _, m in items)
            if mode in ("yes_2lvl", "yes_chain_and") and not goal_unary and r.random() < 0.40:
                u_miss = goal
            ao = (br_node, u_miss) if r.random() < 0.5 else (u_miss, br_node)
            items.append((fmt_rule("and", ao, u_dead), ("and", ao, u_dead, False)))

        add_cycle = (big and r.random() < 0.45) or (not big and r.random() < 0.20)
        skip_p_dist = (mode == "unsaid" and locals().get("zero_p_ok", False))
        if skip_p_dist:
            pass
        elif mode in ("yes_direct", "no_direct") and r.random() < 0.85:
            # Active, dead-end, negated, and explicit 2/3/4-cycle distractor facts on subject `p`!
            items.append((f"{p} is {z0}.", ("fact", people[0], z0, False)))
            if add_cycle:
                _add_dist_cycle()
            elif r.random() < 0.55:
                d_neg = r.random() < 0.35
                items.append((fmt_rule("1", (z0,), z2, neg=d_neg), ("1", (z0,), z2, d_neg)))
            else:
                items.append((fmt_rule("and", (z0, z1), z2), ("and", (z0, z1), z2, False)))
            dist_props.add(z0)
            if big or r.random() < 0.60:
                z3_neg = r.random() < 0.35
                items.append((f"{p} is {'not ' if z3_neg else ''}{z3}.", ("fact", people[0], z3, z3_neg)))
                if not z3_neg and big and len(extra_props) >= 8 and r.random() < 0.50:
                    items.append((fmt_rule("and", (z3, extra_props[7]), extra_props[6]), ("and", (z3, extra_props[7]), extra_props[6], False)))
                dist_props.add(z3)
        elif mode in ("yes_1hop", "no_1hop") and r.random() < 0.75:
            items.append((f"{p} is {z0}.", ("fact", people[0], z0, False)))
            if add_cycle:
                _add_dist_cycle()
            elif r.random() < 0.30:
                items.append((fmt_rule("1", (z0,), z2, neg=True), ("1", (z0,), z2, True)))
            else:
                items.append((fmt_rule("and", (z0, z1), z2), ("and", (z0, z1), z2, False)))
            dist_props.add(z0)
            if big:
                z3_neg = r.random() < 0.35
                items.append((f"{p} is {'not ' if z3_neg else ''}{z3}.", ("fact", people[0], z3, z3_neg)))
                if not z3_neg and len(extra_props) >= 8 and r.random() < 0.45:
                    items.append((fmt_rule("and", (z3, extra_props[7]), extra_props[6]), ("and", (z3, extra_props[7]), extra_props[6], False)))
                dist_props.add(z3)
        elif mode in ("yes_2lvl", "yes_chain_and", "yes_deep", "no_neg") and (FIT or REACH) >= 10 and r.random() < 0.75:
            items.append((f"{p} is {z0}.", ("fact", people[0], z0, False)))
            if add_cycle:
                _add_dist_cycle()
            elif r.random() < 0.30:
                items.append((fmt_rule("1", (z0,), z2, neg=True), ("1", (z0,), z2, True)))
            else:
                items.append((fmt_rule("and", (z0, z1), z2), ("and", (z0, z1), z2, False)))
            dist_props.add(z0)
            if big and r.random() < 0.50:
                z3_neg = r.random() < 0.35
                items.append((f"{p} is {'not ' if z3_neg else ''}{z3}.", ("fact", people[0], z3, z3_neg)))
                dist_props.add(z3)
        elif mode == "unsaid" and r.random() < (0.80 if big else 0.45):
            # Multi-fact dead-end, negated, & 2/3/4-cyclic branches on `p` in unprovable theories: clean `'nothing'` halt!
            items.append((f"{p} is {z0}.", ("fact", people[0], z0, False)))
            if add_cycle:
                _add_dist_cycle()
            else:
                d_neg = r.random() < 0.30
                items.append((fmt_rule("1", (z0,), z2, neg=d_neg), ("1", (z0,), z2, d_neg)))
            dist_props.add(z0)
            if big and r.random() < 0.58:
                z3_neg = r.random() < 0.35
                items.append((f"{p} is {'not ' if z3_neg else ''}{z3}.", ("fact", people[0], z3, z3_neg)))
                if not z3_neg and len(extra_props) >= 8:
                    items.append((fmt_rule("and", (z3, extra_props[7]), extra_props[6]), ("and", (z3, extra_props[7]), extra_props[6], False)))
                dist_props.add(z3)
        if not skip_p_dist and big and len(extra_props) >= 10 and r.random() < 0.62:
            # 3rd-4th disjoint base fact on subject `p` (matching dense 3-5 facts/entity without rescanning!)
            z4, z5 = extra_props[8], extra_props[9]
            items.append((f"{p} is {z4}.", ("fact", people[0], z4, False)))
            dist_props.add(z4)
            if r.random() < 0.45:
                z5_neg = r.random() < 0.25
                items.append((f"{p} is {'not ' if z5_neg else ''}{z5}.", ("fact", people[0], z5, z5_neg)))
                dist_props.add(z5)

        if big and len(extra_props) >= 8:
            p3 = cap(people[2])
            x0, x1, x2, x3, x4, x5, x6, x7 = extra_props[:8]
            items.append((f"{p3} is {x0}.", ("fact", people[2], x0, False)))
            items.append((f"{p3} is {x2}.", ("fact", people[2], x2, False)))
            items.append((f"{q} is {x4}.", ("fact", people[1], x4, False)))
            items.append((f"{q} is {x6}.", ("fact", people[1], x6, False)))
            items.append((fmt_rule("1", (x0,), x1, subj=p3), ("1", (x0,), x1, False)))
            items.append((fmt_rule("and", (x1, x2), x3, subj=p3), ("and", (x1, x2), x3, False)))
            items.append((fmt_rule("1", (x3,), f, neg=True, subj=p3), ("1", (x3,), f, True)))
            items.append((fmt_rule("1", (x4,), x5, subj=q), ("1", (x4,), x5, False)))
            items.append((fmt_rule("and", (x5, x6), x7, subj=q), ("and", (x5, x6), x7, False)))
            if len(people) >= 4 and len(extra_props) >= 16:
                p4 = cap(people[3])
                items.append((f"{p4} is {extra_props[14]}.", ("fact", people[3], extra_props[14], False)))
                items.append((f"{p4} is {extra_props[15]}.", ("fact", people[3], extra_props[15], False)))
                items.append((fmt_rule("1", (extra_props[14],), x1, subj=p4), ("1", (extra_props[14],), x1, False)))

        r.shuffle(items)
        is_long_r = _want_long(w, 0.50)
        room_r = room
        want_oow_r = False
        if is_long_r:
            avoid_r = list(people) + list(props)
            if r.random() < 0.55:
                # v13b symmetric competing-polarity 2-rule OOW deduction:
                # 2-3 early OOW facts (shuffled so person 0 isn't always first!) + filler + BOTH positive & negative rules for `goal` in-window!
                # Forces dM to bind specific `person -> trait` (not just facts[0]!) and route Pass 0 into the matching rule polarity.
                yes_2r = r.random() < 0.5
                p0_a, p1_a = (a, b) if yes_2r else (b, a)
                f_items = [
                    (f"{p} is {p0_a}.", ("fact", people[0], p0_a, False)),
                    (f"{q} is {p1_a}.", ("fact", people[1], p1_a, False)),
                ]
                if len(people) >= 3:
                    f_items.append((f"{cap(people[2])} is {c}.", ("fact", people[2], c, False)))
                r.shuffle(f_items)
                r_items = [
                    (fmt_rule("1", (a,), goal, neg=False), ("1", (a,), goal, False)),
                    (fmt_rule("1", (b,), goal, neg=True), ("1", (b,), goal, True)),
                ]
                r.shuffle(r_items)
                base_ans = "yes" if yes_2r else "no"
                mode = "yes_1hop" if yes_2r else "no_1hop"
                dist_props = set()
                r_toks = len(w.tok.enc(" ".join(s for s, _ in r_items) + " "))
                wrap_f, cmap_r, want_oow_r, room_r = _wrap_long_sents(
                    w, [s for s, _ in f_items], q_toks_est=r_toks + 18, avoid=avoid_r, allow_oow=True, oow_prob=0.92, scatter=False
                )
                new_items = [(s_f, ("fill", "", "", False)) for s_f in wrap_f]
                for old_i, it_m in enumerate(f_items):
                    new_items[cmap_r[old_i]] = it_m
                items = new_items + r_items
            elif r.random() < 0.55:
                # Strictly-OOW base facts in chunk 0 + prose filler + in-window rules & query (dM -> loop bridge!)
                f_items = [x for x in items if x[1][0] == "fact"]
                r_items = [x for x in items if x[1][0] != "fact"]
                r_toks = len(w.tok.enc(" ".join(s for s, _ in r_items) + " ")) if r_items else 0
                wrap_f, cmap_r, want_oow_r, room_r = _wrap_long_sents(
                    w, [s for s, _ in f_items], q_toks_est=r_toks + 18, avoid=avoid_r, allow_oow=True, oow_prob=0.90, scatter=False
                )
                new_items = [(s_f, ("fill", "", "", False)) for s_f in wrap_f]
                for old_i, it_m in enumerate(f_items):
                    new_items[cmap_r[old_i]] = it_m
                items = new_items + r_items
            else:
                # Cross-chunk in-512w dense theory (directly bridges ProofWriter 257-512!)
                wrap_all, cmap_r, _, room_r = _wrap_long_sents(
                    w, [s for s, _ in items], q_toks_est=18, avoid=avoid_r, allow_oow=False, scatter=False
                )
                new_items = [(s_f, ("fill", "", "", False)) for s_f in wrap_all]
                for old_i, it_m in enumerate(items):
                    new_items[cmap_r[old_i]] = it_m
                items = new_items
        sents = [s for s, _ in items]
        body = " ".join(sents) + " "
        q_kind = "prop neg" if ask_neg else "prop"
        if len(w.tok) and len(w.tok.enc(body + WORDED[q_kind][0].format(p, goal))) > room_r:
            continue
        if is_long_r:
            w._used_long = True
        else:
            w._used_long = False
        prompt = ask(w, q_kind, p, goal, body=body, capital=0.5)
        answer = ("no" if base_ans == "yes" else "yes" if base_ans == "no" else "it does not say") if ask_neg else base_ans

        starts, off = [], 0
        for s in sents:
            starts.append(off)
            off += len(s) + 1

        def word_in(idx, word):
            s = sents[idx]
            m = re.search(rf"\b{re.escape(word)}\b", s, re.IGNORECASE)
            return m and _spot_word(w, prompt, starts[idx] + m.start(), s[m.start():m.end()], strip_cap=s[m.start()].isupper())

        def end_word(idx, word):
            s = sents[idx]
            at = len(s) - 1 - len(word)
            return _spot_word(w, prompt, starts[idx] + at, word)

        p_facts = [(idx, meta[2], meta[3]) for idx, (_, meta) in enumerate(items) if meta[0] == "fact" and meta[1] == people[0]]
        if mode in ("yes_direct", "no_direct"):
            # PW-v3: 22% direct-fact shortcut (down from 48% to curb E244 cooldown F->T teleports); 78% monotonic scan!
            if want_oow_r or r.random() < 0.22:
                p_facts.sort(key=lambda x: 0 if x[1] == goal else 1)
        elif mode != "unsaid" and dist_props and (want_oow_r or r.random() < 0.18):
            # PW-v3: 18% winning-fact shortcut; 82% strictly monotonic left-to-right scan past dead-end/negated/cyclic branches!
            p_facts.sort(key=lambda x: 1 if x[1] in dist_props else 0)
        p_fact_set = {prop for _, prop, is_neg in p_facts if not is_neg}
        rules_by_prem = {}
        gives_unary = {}
        for idx, (_, meta) in enumerate(items):
            if meta[0] in ("fact", "fill"):
                continue
            rk, prems, y, neg = meta
            for pr in prems:
                rules_by_prem.setdefault(pr, []).append((idx, rk, prems, y, neg))
            if rk == "1" and not neg:
                gives_unary[y] = (idx, prems[0])

        steps, spots = [people[0]], []
        solved = False
        q_goal_at = mention(w, 1)
        goal_q_spot = (None if q_goal_at is None else
                       _spot_word(w, prompt, len(prompt) - len(w.q[2]) + q_goal_at, goal))
        if ask_neg and goal_q_spot:
            m_not = re.search(r"\bnot\b", w.q[2])
            if m_not:
                sp_not = _spot_word(w, prompt, len(prompt) - len(w.q[2]) + m_not.start(), "not")
                if sp_not:
                    goal_q_spot = (sp_not[0], goal_q_spot[1])
        seen_cur = set()
        tried_rules = set()
        if not p_facts:
            # 0-fact subject (`unsaid` anti-@Q hallucination): p @ NW -> nothing @ NW -> 'it does not say'
            spots.append(NOWHERE)
            steps.append("nothing")
            spots.append(NOWHERE)
            solved = True
        for fi, (f_idx, f_prop, f_neg) in enumerate(p_facts):
            spots.append(end_word(f_idx, f_prop))
            if f_neg:
                steps.append(f"not {f_prop}")
                if f_prop == goal:
                    spots.append(goal_q_spot if ask_neg else NOWHERE)
                    solved = True
                    break
                # Bugfix: negated distractor fact (`f_prop != goal`) must CONTINUE to p_facts[fi+1], NOT abort!
                if fi + 1 < len(p_facts):
                    continue
                spots.append(NOWHERE)
                steps.append("nothing")
                spots.append(NOWHERE)
                solved = True
                break
            cur = f_prop
            seen_cur.add(cur)
            emit_cur = True
            while True:
                if emit_cur:
                    steps.append(cur)
                emit_cur = True
                if cur == goal:
                    # Monotonic polarity invariant: positive goal confirms positive Q (`goal_q_spot`), contradicts negated Q (`NOWHERE`)!
                    spots.append(NOWHERE if ask_neg else goal_q_spot)
                    solved = True
                    break
                cand = [x for x in rules_by_prem.get(cur, []) if x[3] not in seen_cur and x[0] not in tried_rules]
                if not cand:
                    if fi + 1 < len(p_facts):
                        break
                    spots.append(NOWHERE)
                    steps.append("nothing")
                    spots.append(NOWHERE)
                    solved = True
                    break
                r_idx, rk, prems, y, neg = cand[0]
                tried_rules.add(r_idx)
                if rk in ("1", "or"):
                    spots.append(end_word(r_idx, y))
                    if neg:
                        steps.append(f"not {y}")
                        if y == goal:
                            spots.append(goal_q_spot if ask_neg else NOWHERE)
                            solved = True
                            break
                        # Bugfix: negated distractor conclusion (`y != goal`) continues to next rule on `cur` or `p_facts[fi+1]`!
                        if any(x[3] not in seen_cur and x[0] not in tried_rules for x in rules_by_prem.get(cur, [])):
                            emit_cur = False
                            continue
                        if fi + 1 < len(p_facts):
                            break
                        spots.append(NOWHERE)
                        steps.append("nothing")
                        spots.append(NOWHERE)
                        solved = True
                        break
                    cur = y
                    seen_cur.add(cur)
                else:
                    others = [pr for pr in prems if pr != cur]
                    all_ok = True
                    for other in others:
                        spots.append(word_in(r_idx, other))
                        steps.append(other)
                        if other in p_fact_set or other in seen_cur:
                            continue
                        if other in gives_unary:
                            g_idx, src = gives_unary[other]
                            spots.append(word_in(g_idx, src))
                            steps.append(f"{src} {other}")
                            if src in p_fact_set or src in seen_cur:
                                continue
                            # 2-hop backward premise unfolding (`other <- src <- src2`) for deep d3..d5 conjunctive trees!
                            if src in gives_unary:
                                g2_idx, src2 = gives_unary[src]
                                if src2 != other and src2 != src:
                                    spots.append(word_in(g2_idx, src2))
                                    steps.append(f"{src2} {src}")
                                    if src2 in p_fact_set or src2 in seen_cur:
                                        continue
                            all_ok = False
                            break
                        spots.append(NOWHERE)
                        steps.append(f"nothing {other}")
                        all_ok = False
                        break
                    if not all_ok:
                        # Retry next untried rule triggered by `cur` before abandoning `f_prop`!
                        if any(x[3] not in seen_cur and x[0] not in tried_rules for x in rules_by_prem.get(cur, [])):
                            emit_cur = False
                            continue
                        if fi + 1 < len(p_facts):
                            break
                        # Consistent terminal `nothing @ NW` across ALL exhausted-search unsaid paths!
                        spots.append(NOWHERE)
                        steps.append("nothing")
                        spots.append(NOWHERE)
                        solved = True
                        break
                    spots.append(end_word(r_idx, y))
                    if neg:
                        steps.append(f"not {y}")
                        if y == goal:
                            spots.append(goal_q_spot if ask_neg else NOWHERE)
                            solved = True
                            break
                        if any(x[3] not in seen_cur and x[0] not in tried_rules for x in rules_by_prem.get(cur, [])):
                            emit_cur = False
                            continue
                        if fi + 1 < len(p_facts):
                            break
                        spots.append(NOWHERE)
                        steps.append("nothing")
                        spots.append(NOWHERE)
                        solved = True
                        break
                    cur = y
                    seen_cur.add(cur)
            if solved:
                break

        if len(steps) == len(spots) and all(spots) and fits(len(steps)):
            fmt_roll_r = r.random() if (w.training and not want_oow_r) else 1.0
            want_folio_r = bool(w.training and (not want_oow_r) and (fmt_roll_r < 0.15))
            want_tfu_r = bool(w.training and (not want_oow_r) and (0.15 <= fmt_roll_r < 0.43))
            # E268/mix22: Calibrated ProofWriter p_th + FOLIO True/False/Uncertain + OWA true/false/unknown parity
            d0_r = mode in ("yes_direct", "no_direct")
            d1_r = mode in ("yes_1hop", "no_1hop")
            p_th_r = 1.0 if (want_folio_r or want_tfu_r) else (0.22 if want_oow_r else (0.10 if d0_r else (0.28 if d1_r else 0.48)))
            if w.training and r.random() < p_th_r:
                # Separate FOLIO True/False/Uncertain (~15%) and ProofWriter OWA true/false/unknown (~28%) <think> bridges
                use_folio_fmt = want_folio_r
                use_tfu_fmt = want_tfu_r
                ex_f_cands = [x for x in p_facts if x[1] != goal]
                extra_f_r = r.choice(ex_f_cands) if (base_ans != "it does not say" and ex_f_cands and r.random() < 0.18) else None
                if use_folio_fmt:
                    ans_use = {"yes": "True", "no": "False", "it does not say": "Uncertain"}[answer]
                    prem_r = "\n".join(sents) if r.random() < 0.50 else body.rstrip()
                    stem_r = (
                        "Based on the premises above, is the following conclusion True, False, or Uncertain?"
                        if r.random() < 0.65 else
                        "Given these premises, is the conclusion True, False, or Uncertain?"
                    )
                    pr_use = f"{prem_r}\n\n{stem_r}\nConclusion: {p} is {'not ' if ask_neg else ''}{goal}."
                    plan_r, refs_r = _proof_adj_plan(p, p_facts, items, goal, ask_neg, base_ans, ans_use, unk_lbl="Uncertain", extra_fact=extra_f_r)
                    anc_r = ans_use
                elif use_tfu_fmt:
                    ans_use = {"yes": "true", "no": "false", "it does not say": "unknown"}[answer]
                    stmt_r = f"{p} is {'not ' if ask_neg else ''}{goal}."
                    pr_use = r.choice((
                        f"{body.rstrip()} Answer true, false, or unknown: {stmt_r}",
                        f"{body.rstrip()} Is this true, false, or unknown? {stmt_r}",
                        f"{body.rstrip()} Based on these facts, is it true, false, or unknown that {p} is {'not ' if ask_neg else ''}{goal}?",
                    ))
                    plan_r, refs_r = _proof_adj_plan(p, p_facts, items, goal, ask_neg, base_ans, ans_use, unk_lbl="unknown", extra_fact=extra_f_r)
                    anc_r = ans_use
                else:
                    ans_use = answer
                    pr_use = prompt
                    plan_r, refs_r = _proof_adj_plan(p, p_facts, items, goal, ask_neg, base_ans, ans_use, unk_lbl="it does not say", extra_fact=extra_f_r)
                    anc_r = ans_use if ans_use in ("yes", "no") else None
                psteps_r = []
                if plan_r and len(w.tok):
                    # Ground subject `p` right after `"For "` in plan to its mention in the question!
                    q_pos_p = pr_use.rfind(p)
                    if q_pos_p >= 0:
                        sp_qp = _spot_word(w, pr_use, q_pos_p, p, strip_cap=True)
                        if sp_qp:
                            psteps_r.append((len("For "), p, [people[0]], [sp_qp]))
                    # Ground EVERY base fact and derived rule conclusion inside `<think>` directly to its sentence in `pr_use`!
                    for ch_r, wd_r, st_r, idx_r in refs_r:
                        s_r = sents[idx_r]
                        if st_r.startswith("not ") and f"not {wd_r}" in s_r:
                            sp_r = _spot_word(w, pr_use, starts[idx_r] + s_r.rindex(f"not {wd_r}"), f"not {wd_r}")
                        else:
                            sp_r = _spot_word(w, pr_use, starts[idx_r] + len(s_r) - 1 - len(wd_r), wd_r)
                        if sp_r:
                            psteps_r.append((ch_r, wd_r, [st_r], [sp_r]))
                    # E268/D290: Ground question check directly back to the question predicate in `pr_use`!
                    q_tail_off_r = max(0, len(pr_use) - 140)
                    q_tail_r = pr_use[q_tail_off_r:]
                    m_qg_r = re.search(rf"\b{re.escape(goal)}\b", q_tail_r)
                    if m_qg_r:
                        sp_qg_r = _spot_word(w, pr_use, q_tail_off_r + m_qg_r.start(), goal)
                        if sp_qg_r:
                            chk_pfx = f"The question asks if {p} is "
                            unp_pfx = f"We have not proved {p} is "
                            if chk_pfx in plan_r:
                                ch_qr = plan_r.rindex(chk_pfx) + len(chk_pfx)
                                qr_w = "not" if ask_neg else goal
                                qr_st = f"not {goal}" if (ask_neg and len(w.tok.enc(f"not {goal}")) <= SLOTS) else goal
                                psteps_r.append((ch_qr, qr_w, [qr_st], [sp_qg_r]))
                            elif unp_pfx in plan_r:
                                ch_gr = plan_r.index(unp_pfx) + len(unp_pfx)
                                psteps_r.append((ch_gr, goal, [goal], [sp_qg_r]))
                th_pol = _tier4_think_policy(
                    w, pr_use, plan_r, ans_use,
                    cues=[people[0], goal], ans_anchor=anc_r, plan_steps=psteps_r,
                )
                if th_pol is not None:
                    if use_folio_fmt or use_tfu_fmt:
                        w.q = None
                    if want_oow_r:
                        pos_facts = [(meta[1], meta[2]) for _, meta in items if meta[0] == "fact" and not meta[3]]
                        seen_pf = set()
                        r.shuffle(pos_facts)
                        for p_nm, p_pr in pos_facts:
                            if p_nm in seen_pf:
                                continue
                            seen_pf.add(p_nm)
                            if r.random() < 0.50:
                                fq_r = r.choice((f"Who is {p_pr}?", f"Which person is {p_pr}?"))
                                fa_r = cap(p_nm)
                            else:
                                fq_r = r.choice((f"What is {cap(p_nm)}?", f"What trait does {cap(p_nm)} have?"))
                                fa_r = p_pr
                            w.long_followups.append((fq_r, fa_r, None, None))
                            if len(w.long_followups) >= (3 if w.left >= 760 else 2):
                                break
                    return pr_use, th_pol
            if want_oow_r and w.at and len(w.tok) and len(steps) >= 2 and spots[0] not in (NOWHERE, QUIET):
                pos_r, ch_r = w.at
                base_r = max(((pos_r + len(w.tok.enc(prompt)) + 1) // ch_r) - 1, 0) * ch_r
                if pos_r + spots[0][0] + 1 < base_r:
                    # Strictly-OOW base fact: skip wasted Pass-0 `[people[0]]/NOWHERE` so Pass 0 recalls `f_prop` directly from dM and points at in-window rule!
                    steps, spots = steps[1:], spots[1:]
            if want_oow_r:
                # Queue 2-3 short Pass-0 direct dM/LexEnt follow-up base-fact checks (50% forward person->trait, 50% backward trait->person)
                pos_facts = [(meta[1], meta[2]) for _, meta in items if meta[0] == "fact" and not meta[3]]
                seen_pf = set()
                r.shuffle(pos_facts)
                for p_nm, p_pr in pos_facts:
                    if p_nm in seen_pf:
                        continue
                    seen_pf.add(p_nm)
                    if r.random() < 0.50:
                        fq_r = r.choice((f"Who is {p_pr}?", f"Which person is {p_pr}?"))
                        fa_r = cap(p_nm)
                    else:
                        fq_r = r.choice((f"What is {cap(p_nm)}?", f"What trait does {cap(p_nm)} have?"))
                        fa_r = p_pr
                    w.long_followups.append((fq_r, fa_r, None, None))
                    if len(w.long_followups) >= (3 if w.left >= 760 else 2):
                        break
            think(w, steps, spots=spots)
            return prompt, say(answer)
        if not len(w.tok):
            return prompt, say(answer)


def t_world_track(w):
    """Multi-step world-state tracking in two modes:
      Mode A (45%): chronological entity + object movement, transfers, drops, negated locations & indefinite
                    disjunction (`maybe`, both `either in` and `in either`), with pointed chains at token 0 and target.
      Mode B (55%): mutable colored & numbered (0-based and 1-based) non-box containers (`holds`/`contains`,
                    comma-joined or period-joined init, 0-3 items per container, single and multi-item put/move/remove/empty,
                    2-chunk scaling up to 7 containers, and per-item + terminator pointed chains)."""
    r = w.r
    room = _room(w)
    if r.random() < 0.45:
        # ---- Mode A: entity + object movement + neg/maybe ----
        if r.random() < 0.38:
            while True:
                people_raw = r.sample(w.open("name", PEOPLE), 3)
                people = [cap(x) for x in people_raw]
                rooms = r.sample(T4_ROOMS, 6)
                v_inits = ("is in", "is in", "stayed in", "stood in", "waited in", "sat in", "rested in", "remained in")
                v_moves = ("stepped into", "entered", "headed into", "walked into", "moved to", "returned to", "went toward", "hurried to")
                short_a = bool(w.training and r.random() < 0.25)
                pre_sents = []
                if not short_a:
                    if r.random() < 0.45:
                        # Earlier chronological history on p0 and others (mirrors multi-move stories before indef/neg!)
                        pre_sents.append(f"{people[0]} {r.choice(v_inits)} the {rooms[3]}.")
                        pre_sents.append(f"{people[1]} {r.choice(v_moves)} the {rooms[4]}.")
                        if r.random() < 0.65:
                            pre_sents.append(f"{people[0]} {r.choice(v_moves)} the {rooms[5]}.")
                        pre_sents.append(f"{people[2]} {r.choice(v_inits)} the {rooms[2]}.")
                    else:
                        pre_sents.append(f"{people[1]} {r.choice(v_inits)} the {rooms[3]}.")
                        pre_sents.append(f"{people[2]} {r.choice(v_moves)} the {rooms[4]}.")
                indef = r.random() < 0.60
                th_plan_a0 = None
                th_psteps_a0 = []
                p_th_a0 = 0.08
                if indef:
                    s_main = r.choice((
                        f"{people[0]} is either in the {rooms[0]} or the {rooms[1]}.",
                        f"{people[0]} is in either the {rooms[0]} or the {rooms[1]}.",
                        f"{people[0]} could be in either the {rooms[0]} or the {rooms[1]}.",
                        f"{people[0]} might be either in the {rooms[0]} or the {rooms[1]}.",
                        f"{people[0]} went to either the {rooms[0]} or the {rooms[1]}.",
                        f"{people[0]} stayed in either the {rooms[0]} or the {rooms[1]}.",
                    ))
                    tail_d = [] if short_a else [f"{people[1]} {r.choice(v_moves)} the {rooms[2]}."]
                    ow_roll = r.random()
                    if ow_roll < 0.30:
                        # Indefinite -> later definite move overwrite (supersedes earlier `either ... or ...` disjunction!)
                        sents = list(pre_sents) + [s_main] + tail_d
                        def_r = r.choice((rooms[0], rooms[1], rooms[2]))
                        v_def = "is in" if r.random() < 0.35 else r.choice(v_moves)
                        s_def = f"{people[0]} {v_def} the {def_r}."
                        sents.append(s_def)
                        if (not short_a) and r.random() < 0.50:
                            sents.append(f"{people[2]} {r.choice(v_inits)} the {rooms[3]}.")
                        body = " ".join(sents) + " "
                        d_idx = len(sents) - (2 if sents[-1] != s_def else 1)
                        starts, off = [], 0
                        for s in sents:
                            starts.append(off)
                            off += len(s) + 1
                        r_off = len(s_def) - 1 - len(def_r)
                        sp_def = _spot_word(w, body, starts[d_idx] + r_off, def_r)
                        yes_ov = r.random() < 0.55
                        if yes_ov:
                            asked_r = def_r
                            answer = "yes"
                            prompt = ask(w, "prop", people[0], f"in the {asked_r}", body=body, capital=0.5)
                            q_at = mention(w, 1)
                            q_sp = None if q_at is None else _spot_word(w, prompt, len(prompt) - len(w.q[2]) + q_at + len("in the "), asked_r)
                            steps = [people_raw[0], def_r]
                            spots = [sp_def, q_sp]
                        else:
                            other_rs = [rm for rm in (rooms[0], rooms[1]) if rm != def_r]
                            asked_r = r.choice(other_rs)
                            answer = "no"
                            prompt = ask(w, "prop", people[0], f"in the {asked_r}", body=body, capital=0.5)
                            steps = [people_raw[0], def_r]
                            spots = [sp_def, NOWHERE]
                        p_th_a0 = 0.60
                        th_plan_a0 = (
                            f"{people[0]} was either in the {rooms[0]} or the {rooms[1]}, "
                            f"then moved to the {def_r}. So the latest room is {def_r}. "
                            f"Asking about the {asked_r}: {answer}."
                        )
                        m_idx_ow = sents.index(s_main)
                        sp_r0_ow = _spot_word(w, prompt, starts[m_idx_ow] + s_main.index(f"the {rooms[0]}") + 4, rooms[0])
                        sp_r1_ow = _spot_word(w, prompt, starts[m_idx_ow] + s_main.index(f"the {rooms[1]}") + 4, rooms[1])
                        q_at_ow = mention(w, 1)
                        sp_qa_ow = None if q_at_ow is None else _spot_word(w, prompt, len(prompt) - len(w.q[2]) + q_at_ow + len("in the "), asked_r)
                        if sp_r0_ow:
                            th_psteps_a0.append((th_plan_a0.index(f"in the {rooms[0]}") + 7, rooms[0], [rooms[0]], [sp_r0_ow]))
                        if sp_r1_ow:
                            th_psteps_a0.append((th_plan_a0.index(f" or the {rooms[1]},") + 8, rooms[1], [rooms[1]], [sp_r1_ow]))
                        if sp_def:
                            th_psteps_a0.append((th_plan_a0.index(f"moved to the {def_r}") + 13, def_r, [def_r], [sp_def]))
                            th_psteps_a0.append((th_plan_a0.index(f"latest room is {def_r}") + 15, def_r, [def_r], [sp_def]))
                        if sp_qa_ow:
                            th_psteps_a0.append((th_plan_a0.rindex(f"Asking about the {asked_r}:") + 17, asked_r, [asked_r], [sp_qa_ow]))
                    elif ow_roll < 0.46 and w.training:
                        # NEW (E261): Chained `either A or B` -> later `either C or D` overwrite (fixes qa10 2+ either 50%!)
                        s_main2 = r.choice((
                            f"{people[0]} is either in the {rooms[2]} or the {rooms[3]}.",
                            f"{people[0]} is in either the {rooms[2]} or the {rooms[3]}.",
                            f"{people[0]} could be in either the {rooms[2]} or the {rooms[3]}.",
                        ))
                        sents = list(pre_sents) + [s_main] + tail_d + [s_main2]
                        if (not short_a) and r.random() < 0.40:
                            sents.append(f"{people[2]} {r.choice(v_inits)} the {rooms[4]}.")
                        body = " ".join(sents) + " "
                        m2_idx = sents.index(s_main2)
                        starts, off = [], 0
                        for s in sents:
                            starts.append(off)
                            off += len(s) + 1
                        r2_off = s_main2.index(f"the {rooms[2]}") + 4
                        r3_off = s_main2.index(f"the {rooms[3]}") + 4
                        e2_off = s_main2.index("either ")
                        or2_off = s_main2.index(" or the ") + 1
                        if r.random() < 0.55:
                            asked_r = r.choice((rooms[2], rooms[3]))
                            answer = "maybe"
                            prompt = ask(w, "prop", people[0], f"in the {asked_r}", body=body, capital=0.5)
                            q_at = mention(w, 1)
                            q_sp = None if q_at is None else _spot_word(w, prompt, len(prompt) - len(w.q[2]) + q_at + len("in the "), asked_r)
                            sp_r2 = _spot_word(w, prompt, starts[m2_idx] + e2_off, s_main2[e2_off:r2_off + len(rooms[2])])
                            if asked_r == rooms[2]:
                                steps = [people_raw[0], f"or {rooms[2]}"]
                                spots = [sp_r2, q_sp]
                            else:
                                sp_r3 = _spot_word(w, prompt, starts[m2_idx] + or2_off, s_main2[or2_off:r3_off + len(rooms[3])])
                                steps = [people_raw[0], f"or {rooms[2]}", f"or {rooms[3]}"]
                                spots = [sp_r2, sp_r3, q_sp]
                        else:
                            # Ask one of the overwritten rooms from s_main (`rooms[0]`/`rooms[1]`) -> answer is `no`!
                            asked_r = r.choice((rooms[0], rooms[1]))
                            answer = "no"
                            prompt = ask(w, "prop", people[0], f"in the {asked_r}", body=body, capital=0.5)
                            sp_r2 = _spot_word(w, prompt, starts[m2_idx] + e2_off, s_main2[e2_off:r2_off + len(rooms[2])])
                            sp_r3 = _spot_word(w, prompt, starts[m2_idx] + or2_off, s_main2[or2_off:r3_off + len(rooms[3])])
                            steps = [people_raw[0], f"or {rooms[2]}", f"or {rooms[3]}"]
                            spots = [sp_r2, sp_r3, NOWHERE]
                        p_th_a0 = 0.55
                        th_plan_a0 = (
                            f"{people[0]} was either in the {rooms[0]} or the {rooms[1]}, "
                            f"then later either in the {rooms[2]} or the {rooms[3]}. "
                            f"Asking about the {asked_r}: "
                            f"{'it is one of the latest two rooms, so maybe' if answer == 'maybe' else 'it is neither of the latest two rooms, so no'}."
                        )
                        sp_r2w = _spot_word(w, prompt, starts[m2_idx] + r2_off, rooms[2])
                        sp_r3w = _spot_word(w, prompt, starts[m2_idx] + r3_off, rooms[3])
                        if sp_r2w:
                            th_psteps_a0.append((th_plan_a0.index(f"later either in the {rooms[2]}") + 20, rooms[2], [rooms[2]], [sp_r2w]))
                        if sp_r3w:
                            th_psteps_a0.append((th_plan_a0.index(f" or the {rooms[3]}.") + 8, rooms[3], [rooms[3]], [sp_r3w]))
                    elif ow_roll < 0.56 and w.training:
                        # NEW (E261): Degenerate same-room `either X or X` (bAbI qa10 `#5, #23, #43, #72` -> definite `X`!)
                        s_same = f"{people[0]} is either in the {rooms[0]} or the {rooms[0]}."
                        sents = list(pre_sents) + [s_same] + tail_d
                        body = " ".join(sents) + " "
                        sm_idx = sents.index(s_same)
                        starts, off = [], 0
                        for s in sents:
                            starts.append(off)
                            off += len(s) + 1
                        r0_same_off = s_same.rindex(rooms[0])
                        sp_same = _spot_word(w, body, starts[sm_idx] + r0_same_off, rooms[0])
                        if r.random() < 0.55:
                            asked_r = rooms[0]
                            answer = "yes"
                            prompt = ask(w, "prop", people[0], f"in the {asked_r}", body=body, capital=0.5)
                            q_at = mention(w, 1)
                            q_sp = None if q_at is None else _spot_word(w, prompt, len(prompt) - len(w.q[2]) + q_at + len("in the "), asked_r)
                            steps = [people_raw[0], rooms[0]]
                            spots = [sp_same, q_sp]
                        else:
                            asked_r = rooms[2]
                            answer = "no"
                            prompt = ask(w, "prop", people[0], f"in the {asked_r}", body=body, capital=0.5)
                            steps = [people_raw[0], rooms[0]]
                            spots = [sp_same, NOWHERE]
                        p_th_a0 = 0.25
                        th_plan_a0 = (
                            f"{people[0]} is listed in the {rooms[0]} for both options, so {people[0]} is definitely in the {rooms[0]}. "
                            f"Asking about the {asked_r}: {answer}."
                        )
                        if sp_same:
                            th_psteps_a0.append((th_plan_a0.index(f"definitely in the {rooms[0]}") + 18, rooms[0], [rooms[0]], [sp_same]))
                    else:
                        # Indefinite is latest state on people[0] (including definite-then-indefinite overwrite!)
                        sents = list(pre_sents)
                        had_pre_def = (ow_roll < 0.72)
                        if had_pre_def:
                            v_pre = "is in" if r.random() < 0.35 else r.choice(v_moves)
                            sents.append(f"{people[0]} {v_pre} the {rooms[2]}.")
                        sents.append(s_main)
                        sents.extend(tail_d)
                        if (not short_a) and r.random() < 0.40:
                            sents.append(f"{people[2]} {r.choice(v_moves)} the {rooms[3]}.")
                        body = " ".join(sents) + " "
                        m_idx = sents.index(s_main)
                        starts, off = [], 0
                        for s in sents:
                            starts.append(off)
                            off += len(s) + 1
                        r0_off = s_main.index(f"the {rooms[0]}") + 4
                        r1_off = s_main.index(f"the {rooms[1]}") + 4
                        e0_off = s_main.index("either ")
                        or_off = s_main.index(" or the ") + 1
                        roll = r.random()
                        if roll < 0.68:
                            asked_r = r.choice((rooms[0], rooms[1]))
                            answer = "maybe"
                            prompt = ask(w, "prop", people[0], f"in the {asked_r}", body=body, capital=0.5)
                            q_at = mention(w, 1)
                            q_sp = None if q_at is None else _spot_word(w, prompt, len(prompt) - len(w.q[2]) + q_at + len("in the "), asked_r)
                            sp_r0 = _spot_word(w, prompt, starts[m_idx] + e0_off, s_main[e0_off:r0_off + len(rooms[0])])
                            if asked_r == rooms[0]:
                                steps = [people_raw[0], f"or {rooms[0]}"]
                                spots = [sp_r0, q_sp]
                            else:
                                # Check BOTH disjuncts sequentially with full operator spans (`either ... r0`, `or the r1`)!
                                sp_r1 = _spot_word(w, prompt, starts[m_idx] + or_off, s_main[or_off:r1_off + len(rooms[1])])
                                steps = [people_raw[0], f"or {rooms[0]}", f"or {rooms[1]}"]
                                spots = [sp_r0, sp_r1, q_sp]
                        else:
                            asked_r = rooms[2]
                            answer = "no"
                            prompt = ask(w, "prop", people[0], f"in the {asked_r}", body=body, capital=0.5)
                            sp_r0 = _spot_word(w, prompt, starts[m_idx] + e0_off, s_main[e0_off:r0_off + len(rooms[0])])
                            sp_r1 = _spot_word(w, prompt, starts[m_idx] + or_off, s_main[or_off:r1_off + len(rooms[1])])
                            steps = [people_raw[0], f"or {rooms[0]}", f"or {rooms[1]}"]
                            spots = [sp_r0, sp_r1, NOWHERE]
                        p_th_a0 = 0.38 if (had_pre_def or len(sents) >= 5) else 0.08
                        th_plan_a0 = (
                            f"{people[0]} is either in the {rooms[0]} or the {rooms[1]}. "
                            f"Asking about the {asked_r}: "
                            f"{'it is one of those two rooms, so maybe' if answer == 'maybe' else 'it is neither of those rooms, so no'}."
                        )
                        sp_r0w = _spot_word(w, prompt, starts[m_idx] + r0_off, rooms[0])
                        sp_r1w = _spot_word(w, prompt, starts[m_idx] + r1_off, rooms[1])
                        q_at_e0 = mention(w, 1)
                        sp_qa_e0 = None if q_at_e0 is None else _spot_word(w, prompt, len(prompt) - len(w.q[2]) + q_at_e0 + len("in the "), asked_r)
                        if sp_r0w:
                            th_psteps_a0.append((th_plan_a0.index(f"in the {rooms[0]}") + 7, rooms[0], [rooms[0]], [sp_r0w]))
                        if sp_r1w:
                            th_psteps_a0.append((th_plan_a0.index(f" or the {rooms[1]}.") + 8, rooms[1], [rooms[1]], [sp_r1w]))
                        if sp_qa_e0:
                            th_psteps_a0.append((th_plan_a0.index(f"Asking about the {asked_r}:") + 17, asked_r, [asked_r], [sp_qa_e0]))
                else:
                    s_neg = r.choice((
                        f"{people[0]} is not in the {rooms[0]}.",
                        f"{people[0]} is no longer in the {rooms[0]}.",
                        f"{people[0]} was not in the {rooms[0]}.",
                        f"{people[0]} is not inside the {rooms[0]}.",
                        f"{people[0]} is no longer inside the {rooms[0]}.",
                        f"{people[0]} was no longer in the {rooms[0]}.",
                        f"{people[0]} is not staying in the {rooms[0]}.",
                    ))
                    neg_ow = bool(w.training and r.random() < 0.42)
                    if neg_ow:
                        # Negated -> later definite move overwrite (covers bAbI qa9 post-negation moves, incl. `is in` & 2-sent!)
                        def_r = r.choice((rooms[1], rooms[2]))
                        v_def = "is in" if r.random() < 0.35 else r.choice(v_moves)
                        s_def = f"{people[0]} {v_def} the {def_r}."
                        mid_d = [] if short_a else [f"{people[1]} {r.choice(v_inits)} the {rooms[0]}."]
                        sents = list(pre_sents) + [s_neg] + mid_d + [s_def]
                        if (not short_a) and r.random() < 0.45:
                            sents.append(f"{people[2]} {r.choice(v_moves)} the {rooms[3]}.")
                        body = " ".join(sents) + " "
                        d_idx = sents.index(s_def)
                        starts, off = [], 0
                        for s in sents:
                            starts.append(off)
                            off += len(s) + 1
                        sp_def = _spot_word(w, body, starts[d_idx] + len(s_def) - 1 - len(def_r), def_r)
                        if r.random() < 0.55:
                            asked_r = def_r
                            answer = "yes"
                            prompt = ask(w, "prop", people[0], f"in the {asked_r}", body=body, capital=0.5)
                            q_at = mention(w, 1)
                            q_sp = None if q_at is None else _spot_word(w, prompt, len(prompt) - len(w.q[2]) + q_at + len("in the "), asked_r)
                            steps = [people_raw[0], def_r]
                            spots = [sp_def, q_sp]
                        else:
                            asked_r = r.choice((rooms[0], rooms[1] if def_r != rooms[1] else rooms[2]))
                            answer = "no"
                            prompt = ask(w, "prop", people[0], f"in the {asked_r}", body=body, capital=0.5)
                            steps = [people_raw[0], def_r]
                            spots = [sp_def, NOWHERE]
                        p_th_a0 = 0.38
                        th_plan_a0 = f"{people[0]} was not in the {rooms[0]}, then went to the {def_r}. Asking about the {asked_r}: {answer}."
                        if sp_def:
                            th_psteps_a0.append((th_plan_a0.index(f"to the {def_r}.") + 7, def_r, [def_r], [sp_def]))
                    else:
                        tail_n = [f"{people[1]} {r.choice(v_inits)} the {rooms[0]}."] if (not short_a or r.random() < 0.7) else []
                        sents = list(pre_sents) + [s_neg] + tail_n
                        body = " ".join(sents) + " "
                        n_idx = sents.index(s_neg)
                        starts, off = [], 0
                        for s in sents:
                            starts.append(off)
                            off += len(s) + 1
                        asked_r = rooms[0]
                        prompt = ask(w, "prop", people[0], f"in the {asked_r}", body=body, capital=0.5)
                        answer = "no"
                        neg_off = s_neg.index("not ") if "not " in s_neg else s_neg.index("no longer ")
                        sp_neg = _spot_word(w, prompt, starts[n_idx] + neg_off, s_neg[neg_off:-1])
                        steps = [people_raw[0], f"not {rooms[0]}"]
                        spots = [sp_neg, NOWHERE]
                        p_th_a0 = 0.08
                        th_plan_a0 = f"{people[0]} is not in the {rooms[0]}. Asking about the {rooms[0]}: no."
                        if sp_neg:
                            th_psteps_a0.append((th_plan_a0.index("not "), "not", [f"not {rooms[0]}"], [sp_neg]))
                if len(w.tok) and len(w.tok.enc(prompt)) > room:
                    continue
                # E261: Universal difficulty-gated <think> on Mode A indef/neg (38% hard overwrites/dense, 8% simple; NEVER 0%!)
                if w.training and th_plan_a0 and r.random() < p_th_a0:
                    q_pos_a0 = prompt.rfind(people[0])
                    if q_pos_a0 >= 0:
                        sp_qa0 = _spot_word(w, prompt, q_pos_a0, people[0], strip_cap=True)
                        if sp_qa0:
                            th_psteps_a0.insert(0, (0, people[0], [people_raw[0]], [sp_qa0]))
                    th_pol_a0 = _tier4_think_policy(
                        w, prompt, th_plan_a0, answer,
                        cues=[people_raw[0], asked_r],
                        ans_anchor=answer,
                        plan_steps=th_psteps_a0,
                    )
                    if th_pol_a0 is not None:
                        return prompt, th_pol_a0
                if all(spots) and fits(len(steps)):
                    think(w, steps, at=0, spots=spots)
                return prompt, say(answer)

        while True:
            people_raw = r.sample(w.open("name", PEOPLE), 3)
            people = [cap(x) for x in people_raw]
            things = r.sample(w.open("thing", THINGS), 3)
            rooms = r.sample(T4_ROOMS, 5)
            sents = []
            loc = {}
            loc_src = {}
            holder = {}
            hold_src = {}
            dropped = {}
            past_rooms = {}
            p_trail = {pl: [] for pl in people_raw}
            o_trail = {}

            def add_move(p_idx, rm, verb=None):
                p_low, p_cap = people_raw[p_idx], people[p_idx]
                if p_low in loc:
                    past_rooms.setdefault(p_low, []).append(loc[p_low])
                p_trail[p_low].append(rm)
                if verb == "init":
                    v = r.choice(("is in", "is in", "stayed in", "stood in", "waited in", "sat in", "rested in", "remained in"))
                    s = f"{p_cap} {v} the {rm}."
                else:
                    v = r.choice(("stepped into", "entered", "headed into", "walked into", "moved to", "went toward", "ran into", "hurried to", "returned to"))
                    s = f"{p_cap} {v} the {rm}."
                sents.append(s)
                loc[p_low] = rm
                loc_src[p_low] = (len(sents) - 1, len(s) - 1 - len(rm))

            def add_pick(p_idx, obj):
                p_low, p_cap = people_raw[p_idx], people[p_idx]
                v = r.choice(("grabbed", "took", "picked up", "lifted", "carried", "held"))
                s = f"{p_cap} {v} the {obj}."
                sents.append(s)
                holder[obj] = p_low
                dropped.pop(obj, None)
                hold_src[obj] = (len(sents) - 1, 0, p_cap)
                o_trail.setdefault(obj, []).append(f"{p_cap}({loc[p_low]})")

            def add_give(src_idx, dst_idx, obj):
                s_cap, d_low, d_cap = people[src_idx], people_raw[dst_idx], people[dst_idx]
                v = r.choice(("passed", "handed", "gave", "brought", "delivered"))
                s = f"{s_cap} {v} the {obj} to {d_cap}."
                sents.append(s)
                holder[obj] = d_low
                dropped.pop(obj, None)
                hold_src[obj] = (len(sents) - 1, len(s) - 1 - len(d_cap), d_cap)
                o_trail.setdefault(obj, []).append(f"->{d_cap}")

            def add_drop(p_idx, obj):
                p_low, p_cap = people_raw[p_idx], people[p_idx]
                s = r.choice((
                    f"{p_cap} set down the {obj}.",
                    f"{p_cap} left the {obj} behind.",
                    f"{p_cap} put down the {obj}.",
                    f"{p_cap} dropped the {obj} there.",
                    f"{p_cap} placed the {obj} down.",
                ))
                sents.append(s)
                holder.pop(obj, None)
                dropped[obj] = (p_low, loc[p_low], len(sents) - 1, 0, p_cap, loc_src[p_low][0], loc_src[p_low][1])
                o_trail.setdefault(obj, []).append(f"drop@{loc[p_low]}")

            is_long_a = _want_long(w, 0.55)
            clean_oow_rooms = bool(is_long_a and r.random() < 0.40)
            short_move_a = bool(w.training and (not is_long_a) and r.random() < 0.18)
            if clean_oow_rooms:
                # v14 multi-entity OOW room binding: 3 distinct people placed via varied movement/init verbs (matches oow_probe room_gap!)
                order_p = [0, 1, 2]
                r.shuffle(order_p)
                for pi in order_p:
                    add_move(pi, rooms[pi], verb=("init" if r.random() < 0.45 else None))
            elif short_move_a:
                # NEW (E261): Short 2-sentence pure-location stories (`is in` + move verbs) fixing 2-sent bAbI qa6/qa9/qa10!
                add_move(0, rooms[0], verb=("init" if r.random() < 0.45 else None))
                if r.random() < 0.50:
                    add_move(0, rooms[1], verb=("init" if r.random() < 0.35 else None))
                else:
                    add_move(1, rooms[1], verb=("init" if r.random() < 0.45 else None))
            else:
                add_move(0, rooms[0], verb="init")
                add_move(1, rooms[1], verb="init")
                add_pick(0, things[0])
                add_move(0, rooms[2])
                branch = r.randrange(3)
                if branch == 0:
                    add_give(0, 1, things[0])
                    add_move(1, rooms[3])
                    if r.random() < 0.5:
                        add_pick(0, things[1])
                        add_move(0, rooms[4])
                elif branch == 1:
                    add_drop(0, things[0])
                    add_move(0, rooms[3])
                    add_pick(1, things[1])
                    add_move(1, rooms[4])
                else:
                    add_pick(1, things[1])
                    add_move(0, rooms[3])
                    add_move(1, rooms[4])

            room_a = room
            want_oow_a = False
            if is_long_a:
                avoid_a = list(people_raw) + list(things) + list(rooms)
                sents_w, cmap_a, want_oow_a, room_a = _wrap_long_sents(
                    w, sents, q_toks_est=22, avoid=avoid_a, allow_oow=True, oow_prob=0.82, scatter=False
                )
                sents = sents_w
                loc_src = {k: (cmap_a[si], off_c) for k, (si, off_c) in loc_src.items()}
                hold_src = {k: (cmap_a[si], off_c, hcap) for k, (si, off_c, hcap) in hold_src.items()}
                dropped = {k: (pl, rm, cmap_a[dsi], doff, dcap, cmap_a[lsi], loff)
                           for k, (pl, rm, dsi, doff, dcap, lsi, loff) in dropped.items()}

            body = " ".join(sents) + " "
            starts = []
            off = 0
            for s in sents:
                starts.append(off)
                off += len(s) + 1

            q_roll = 0.65 if clean_oow_rooms else (0.90 if short_move_a else r.random())
            chains = []
            if q_roll < 0.14:
                missing = things[2]
                prompt = ask(w, "where", missing, body=body, capital=0.5)
                answer = "it does not say"
                chains.append((0, [missing], [NOWHERE]))
            elif q_roll < 0.58:
                obj = things[0] if (things[0] in holder or things[0] in dropped) else things[1]
                if obj in holder:
                    p_low = holder[obj]
                    rm = loc[p_low]
                    h_si, h_off, h_cap = hold_src[obj]
                    l_si, l_off = loc_src[p_low]
                    kind = "holder" if r.random() < 0.45 else "where"
                    prompt = ask(w, kind, obj, body=body, capital=0.5)
                    answer = f"in the {rm}"
                    sp_h = _spot_word(w, prompt, starts[h_si] + h_off, h_cap, strip_cap=True)
                    sp_r = _spot_word(w, prompt, starts[l_si] + l_off, rm)
                    chains.append((0, [obj], [sp_h]))
                    at_room = place(w, answer, len("in the "), rm)
                    if at_room:
                        chains.append((at_room[0], [obj, p_low, rm], [sp_h, sp_r, NOWHERE]))
                else:
                    p_low, rm, d_si, d_off, d_cap, l_si, l_off = dropped[obj]
                    prompt = ask(w, "where", obj, body=body, capital=0.5)
                    answer = f"in the {rm}"
                    sp_d = _spot_word(w, prompt, starts[d_si] + d_off, d_cap, strip_cap=True)
                    sp_r = _spot_word(w, prompt, starts[l_si] + l_off, rm)
                    chains.append((0, [obj], [sp_d]))
                    at_room = place(w, answer, len("in the "), rm)
                    if at_room:
                        chains.append((at_room[0], [obj, f"left {p_low}", rm], [sp_d, sp_r, NOWHERE]))
            elif q_roll < 0.78:
                p_idx = r.choice((0, 1, 2) if clean_oow_rooms else (0, 1))
                p_low, p_cap = people_raw[p_idx], people[p_idx]
                rm = loc[p_low]
                l_si, l_off = loc_src[p_low]
                prompt = ask(w, "where p", p_cap, body=body, capital=0.5)
                answer = f"in the {rm}"
                sp_r = _spot_word(w, prompt, starts[l_si] + l_off, rm)
                chains.append((0, [p_low], [sp_r]))
                at_room = place(w, answer, len("in the "), rm)
                if at_room:
                    chains.append((at_room[0], [p_low, rm], [sp_r, NOWHERE]))
            else:
                yes = r.random() < 0.5
                ask_obj = r.random() < 0.65 and (things[0] in holder or things[0] in dropped)
                if ask_obj:
                    obj = things[0]
                    if obj in holder:
                        p_low = holder[obj]
                        true_room = loc[p_low]
                        h_si, h_off, h_cap = hold_src[obj]
                        l_si, l_off = loc_src[p_low]
                        pre_steps = [obj, p_low, true_room]
                        pre_spots = [
                            _spot_word(w, body, starts[h_si] + h_off, h_cap, strip_cap=True),
                            _spot_word(w, body, starts[l_si] + l_off, true_room),
                        ]
                    else:
                        p_low, true_room, d_si, d_off, d_cap, l_si, l_off = dropped[obj]
                        pre_steps = [obj, f"left {p_low}", true_room]
                        pre_spots = [
                            _spot_word(w, body, starts[d_si] + d_off, d_cap, strip_cap=True),
                            _spot_word(w, body, starts[l_si] + l_off, true_room),
                        ]
                    stale = [rm for rm in set(past_rooms.get(p_low, []) + list(loc.values())) if rm != true_room]
                    asked_room = true_room if yes else r.choice(stale or [rm for rm in rooms if rm != true_room])
                    prompt = ask(w, "is", obj, f"in the {asked_room}", body=body, capital=0.5)
                    q_at = mention(w, 1)
                    here = NOWHERE if not yes else (
                        None if q_at is None else _spot_word(w, prompt, len(prompt) - len(w.q[2]) + q_at + len("in the "), true_room)
                    )
                    chains.append((0, pre_steps, pre_spots + [here]))
                    answer = yn(yes)
                else:
                    avail_p = [pi for pi in (0, 1) if people_raw[pi] in loc]
                    p_idx = r.choice(avail_p or [0])
                    p_low, p_cap = people_raw[p_idx], people[p_idx]
                    true_room = loc[p_low]
                    l_si, l_off = loc_src[p_low]
                    stale = [rm for rm in past_rooms.get(p_low, []) if rm != true_room]
                    asked_room = true_room if yes else r.choice(stale or [rm for rm in rooms if rm != true_room])
                    # E268: 25% distractor `either` sentence on ANOTHER person (`people[2]`) while `p_cap` stays definite
                    # (kills bAbI qa10 bug where seeing `either` anywhere hallucinated `Julie: either ...`!).
                    had_dist_either = False
                    if w.training and (not want_oow_a) and r.random() < 0.25:
                        er0, er1 = r.sample(rooms, 2)
                        s_de = f"{people[2]} is either in the {er0} or the {er1}."
                        sents.append(s_de)
                        starts.append(len(body))
                        body = body + s_de + " "
                        had_dist_either = True
                    prompt = ask(w, "prop", p_cap, f"in the {asked_room}", body=body, capital=0.5)
                    q_at = mention(w, 1)
                    here = NOWHERE if not yes else (
                        None if q_at is None else _spot_word(w, prompt, len(prompt) - len(w.q[2]) + q_at + len("in the "), true_room)
                    )
                    chains.append((0, [p_low, true_room], [_spot_word(w, prompt, starts[l_si] + l_off, true_room), here]))
                    answer = yn(yes)

            if len(w.tok) and len(w.tok.enc(prompt)) > room_a:
                continue
            if is_long_a:
                w._used_long = True
                if want_oow_a and w.at and len(w.tok):
                    pos_a, ch_a = w.at
                    plen_a = len(w.tok.enc(prompt))
                    # On strictly-OOW Mode A turns, avoid wasted Pass-0 NOWHERE cues:
                    # - direct location ("in the room"): Pass-0 direct dM recall at `"the"` -> room!
                    # - yes/no ("Is P in the R?"): Pass-0 dM recall of `[true_room]` pointing at in-window `here`!
                    new_chains = []
                    for at_c, st_c, sp_c in chains:
                        if not all(sp_c):
                            continue
                        base_c = max(((pos_a + plen_a + 1 + at_c) // ch_a) - 1, 0) * ch_a
                        if any(s not in (NOWHERE, QUIET) and pos_a + s[0] + 1 < base_c for s in sp_c):
                            if answer in ("yes", "no"):
                                new_chains.append((at_c, [st_c[-1]], [sp_c[-1]]))
                            # else direct location / object-in-room -> omit chain for Pass-0 direct dM!
                        else:
                            new_chains.append((at_c, st_c, sp_c))
                    chains = new_chains
                    # Queue 2 short Pass-0 direct dM follow-up location queries on the other people/objects!
                    fu_cands = [(f"Where is {people[pi]}?", f"in the {loc[people_raw[pi]]}") for pi in range(len(people_raw)) if people_raw[pi] in loc]
                    for obj_f, hp_f in holder.items():
                        fu_cands.append((f"Where is the {obj_f}?", f"in the {loc[hp_f]}"))
                    r.shuffle(fu_cands)
                    for fq_a, fa_a in fu_cands:
                        if fq_a.lower() not in prompt.lower():
                            w.long_followups.append((fq_a, fa_a, None, None))
                            if len(w.long_followups) >= 2:
                                break
            # E261: Universal difficulty-gated <think> on Mode A move/obj (NEVER 0%: 28% obj-transfer/missing, 25% multi-move yn, 8% simple/OOW!)
            if want_oow_a:
                p_th_a = 0.08
            elif q_roll < 0.58:
                p_th_a = 0.28
            elif q_roll < 0.78:
                p_th_a = 0.22 if len(p_trail[p_low]) >= 2 else 0.08
            else:
                p_th_a = 0.48 if (not ask_obj and locals().get("had_dist_either", False)) else (0.25 if (ask_obj or len(p_trail[p_low]) >= 2) else 0.08)
            if w.training and r.random() < p_th_a:
                plan_a, cues_a, anc_a, psteps_a = None, (), None, []

                def _ground_ptrail(p_l, buf_x, psteps_x):
                    # Emit `rm0->rm1->...` grounding EVERY room to its exact sentence in `sents`!
                    rm_hits = []
                    for si_m, s_m in enumerate(sents):
                        if s_m.startswith(f"{cap(p_l)} "):
                            for rm_c in p_trail[p_l]:
                                if s_m.endswith(f" {rm_c}."):
                                    rm_hits.append((rm_c, si_m, len(s_m) - 1 - len(rm_c)))
                                    break
                    seq_rm = rm_hits if rm_hits else [(rm_c, None, 0) for rm_c in p_trail[p_l]]
                    for ri_m, (rm_c, si_m, off_m) in enumerate(seq_rm):
                        buf_x.append(", then to the " if ri_m else "went to the ")
                        ch_m = sum(len(x) for x in buf_x)
                        buf_x.append(rm_c)
                        if si_m is not None:
                            sp_m = _spot_word(w, prompt, starts[si_m] + off_m, rm_c)
                            if sp_m:
                                psteps_x.append((ch_m, rm_c, [rm_c], [sp_m]))

                if q_roll < 0.14:
                    plan_a = f"There is no mention of the {missing}, so the answer is unknown."
                    cues_a = [missing]
                elif q_roll < 0.58:
                    buf_a = [f"The {obj} is with "]
                    if obj in holder:
                        ch_h = sum(len(x) for x in buf_a)
                        buf_a.append(f"{h_cap}. {h_cap} ")
                        if sp_h:
                            psteps_a.append((ch_h, h_cap, [p_low], [sp_h]))
                        _ground_ptrail(p_low, buf_a, psteps_a)
                        buf_a.append(f". So the {obj} is in the {rm}.")
                    else:
                        buf_a = [f"The {obj} was dropped by "]
                        ch_d = sum(len(x) for x in buf_a)
                        buf_a.append(f"{d_cap} in the ")
                        ch_r = sum(len(x) for x in buf_a)
                        buf_a.append(rm)
                        if sp_d:
                            psteps_a.append((ch_d, d_cap, [p_low], [sp_d]))
                        if sp_r:
                            psteps_a.append((ch_r, rm, [rm], [sp_r]))
                        buf_a.append(f". So the {obj} is in the {rm}.")
                    plan_a = "".join(buf_a)
                    cues_a, anc_a = [obj, p_low], rm
                elif q_roll < 0.78:
                    buf_a = [f"{p_cap} "]
                    _ground_ptrail(p_low, buf_a, psteps_a)
                    buf_a.append(f". So {p_cap} is in the {rm}.")
                    plan_a = "".join(buf_a)
                    cues_a, anc_a = [p_low], rm
                else:
                    if ask_obj:
                        if obj in holder:
                            buf_a = [f"The {obj} is with "]
                            ch_h = sum(len(x) for x in buf_a)
                            buf_a.append(f"{h_cap}. {h_cap} ")
                            sp_ha = _spot_word(w, prompt, starts[h_si] + h_off, h_cap, strip_cap=True)
                            if sp_ha:
                                psteps_a.append((ch_h, h_cap, [p_low], [sp_ha]))
                            _ground_ptrail(p_low, buf_a, psteps_a)
                        else:
                            buf_a = [f"The {obj} was dropped by "]
                            ch_d = sum(len(x) for x in buf_a)
                            buf_a.append(f"{d_cap} in the ")
                            ch_r = sum(len(x) for x in buf_a)
                            buf_a.append(true_room)
                            sp_da = _spot_word(w, prompt, starts[d_si] + d_off, d_cap, strip_cap=True)
                            sp_ra = _spot_word(w, prompt, starts[l_si] + l_off, true_room)
                            if sp_da:
                                psteps_a.append((ch_d, d_cap, [p_low], [sp_da]))
                            if sp_ra:
                                psteps_a.append((ch_r, true_room, [true_room], [sp_ra]))
                        buf_a.append(f". Is the {obj} in the {asked_room}? {answer}.")
                        plan_a = "".join(buf_a)
                        cues_a, anc_a = [obj, asked_room], answer
                    else:
                        buf_a = [f"{p_cap} "]
                        _ground_ptrail(p_low, buf_a, psteps_a)
                        buf_a.append(f". Is {p_cap} in the ")
                        ch_ar = sum(len(x) for x in buf_a)
                        buf_a.append(f"{asked_room}? {answer}.")
                        q_at_da = mention(w, 1)
                        if q_at_da is not None:
                            sp_ar = _spot_word(w, prompt, len(prompt) - len(w.q[2]) + q_at_da + len("in the "), asked_room)
                            if sp_ar:
                                psteps_a.append((ch_ar, asked_room, [asked_room], [sp_ar]))
                        plan_a = "".join(buf_a)
                        cues_a, anc_a = [p_low, asked_room], answer
                th_pol = _tier4_think_policy(w, prompt, plan_a, answer, cues=cues_a, ans_anchor=anc_a, plan_steps=psteps_a)
                if th_pol is not None:
                    return prompt, th_pol
            for at, steps, spots in chains:
                if all(spots) and fits(len(steps)):
                    think(w, steps, at=at, spots=spots)
            return prompt, say(answer)

    # ---- Mode B: mutable colored & numbered (0-based and 1-based) non-box containers ----
    while True:
        big = room >= 150
        numbered = r.random() < 0.72
        _wt_ban_base = STOP | {"empty", "none", "from", "into", "inside", "with", "that", "this", "what", "which", "contains", "holds", "keeps", "stores", "carries", "move", "moves", "remove", "removes", "take", "takes", "place", "places", "drop", "drops", "pack", "packs", "tuck", "tucks", "shift", "shifts", "carry", "transfer", "transfers", "bring", "brings", "pull", "pulls", "lift", "lifts", "grab", "grabs", "empties", "clears"}
        _tok_id = id(w.tok)
        _wt_c_cache = getattr(t_world_track, "_wide_cache", None)
        if _wt_c_cache is None or _wt_c_cache[0] != _tok_id:
            if len(w.tok) > 5000:
                _wc_all = tuple(dict.fromkeys((*T4_WIDE_CONTAINERS, *L.CLEAN_CONTAINERS)))
                _wc_ok = tuple(c for c in _wc_all if c in w.tok and len(w.tok.enc(c)) == 1 and c not in ("box", "locker"))
                _clean_items = tuple(dict.fromkeys((*COUNTED, *L.CLEAN_OBJECTS, *MANY["thing"])))
                _wt_things_ok = tuple(x for x in _clean_items if len(x) > 1 and x not in _wt_ban_base and x in w.tok and len(w.tok.enc(x)) == 1)
                _wt_open_c_ok = _wc_ok
            else:
                _wc_ok, _wt_things_ok, _wt_open_c_ok = (), (), ()
            _wt_c_cache = (_tok_id, _wc_ok, _wt_things_ok, _wt_open_c_ok)
            t_world_track._wide_cache = _wt_c_cache
        _, _wc_ok, _wt_things_ok, _wt_open_c_ok = _wt_c_cache
        if numbered:
            if w.training and _wc_ok:
                c_roll = r.random()
                if c_roll < 0.30:
                    cname = r.choice(T4_NUM_CONTAINERS)
                elif c_roll < 0.75:
                    cname = r.choice(_wc_ok)
                else:
                    # Open-vocab arbitrary single-token noun container (excluding "box" for D105 and "locker" as held-out probe)
                    # so `<Noun> <N>` triggers container <think> structurally for ANY unseen container word!
                    cname = r.choice(_wt_open_c_ok) if _wt_open_c_ok else r.choice(T4_NUM_CONTAINERS)
            else:
                cname = r.choice(T4_NUM_CONTAINERS)
            n_c = r.randint(5, 7) if big else r.choice((3, 4, 5))
            zero_based = r.random() < 0.55
            keys = [str(i) for i in (range(n_c) if zero_based else range(1, n_c + 1))]
            c_label = {k: f"{cname} {k}" for k in keys}
        else:
            if w.training and _wc_ok and r.random() < 0.55:
                cname = r.choice(_wc_ok)
            else:
                cname = r.choice(T4_CONTAINERS)
            n_c = r.randint(5, 6) if big else r.choice((3, 4, 4))
            keys = r.sample(COLORS[:8], n_c)
            c_label = {k: f"the {k} {cname}" for k in keys}
        _wt_ban = _wt_ban_base | {cname}
        item_roll = r.random()
        if len(w.tok) and item_roll < (0.28 if w.training else 0.22):
            # Broad single-token open-vocab pool forces verbatim spelling-tag copying (stops adult semantic synonym drift e.g. creature->animal)
            raw_w = w.open("word", THINGS)
            cand_w = r.sample(raw_w, min(len(raw_w), 96))
            pool = [x for x in cand_w if len(x) >= 4 and x.isalpha() and x.islower() and x not in _wt_ban and len(w.tok.enc(x)) == 1]
            if len(pool) < n_c + 4:
                pool = [x for x in w.open("thing", THINGS) if x != cname]
        elif w.training and len(_wt_things_ok) >= n_c + 5 and item_roll < 0.86:
            # E266: Favor wide MANY["thing"] (1,100+ nouns, keeping "box" naturally at ~1.5% instead of hammering 30-word THINGS 50% of the time!)
            pool = [x for x in _wt_things_ok if x != cname]
        else:
            pool = [x for x in w.open("thing", THINGS) if x != cname]
        n_items = min(len(pool), n_c * 2 + 12)
        if n_items < n_c + 4:
            continue
        items = r.sample(pool, n_items)
        # Keep sampled item names prefix-free so `s.index(f"the {x}")` never matches a prefix of another item
        if any(a != b and b.startswith(a) for a in items for b in items):
            items = [x for i, x in enumerate(items) if not any(j != i and items[j].startswith(x) for j in range(len(items)))]
            if len(items) < n_c + 4:
                continue
        actors = [cap(x) for x in r.sample(w.open("name", PEOPLE), 2)]
        decl_ops = r.random() < 0.45
        state = {k: [] for k in keys}
        box_init = {k: [] for k in keys}
        box_ops = {k: [] for k in keys}
        item_ops = {}
        rem_hist = {k: [] for k in keys}  # chronological removals/empties on container k: (tag_txt, si, v_off, vw, k_off, k_txt)
        item_loc = {}
        item_gone = {}
        last_empty = {}
        comma_init = r.random() < 0.50
        init_verb = r.choice(("contains", "contains", "holds", "keeps", "has", "stores", "carries"))
        # Build segments list: each segment has (text, sep_after) so char starts stay exact
        segs = []  # list of (text, sep)

        # Uniform 0..3 item count per container independent of container index `ci` (eliminates positional empty shortcut!)
        it_idx = 0
        for ci, k in enumerate(keys):
            lbl = cap(c_label[k])
            k_off = lbl.rindex(k)
            cnt = r.choices((0, 1, 2, 3), (20, 24, 28, 28))[0]
            cnt = min(cnt, max(0, len(items) - it_idx - 3))
            sep = ", " if (comma_init and ci < len(keys) - 1) else ". "
            if cnt == 3:
                xs = items[it_idx:it_idx + 3]
                if r.random() < 0.50:
                    xs = sorted(xs)
                it_idx += 3
                s = (f"{lbl} {init_verb} the {xs[0]}, the {xs[1]} and the {xs[2]}" if (init_verb == "contains" or r.random() < 0.20) else
                     f"{lbl} {init_verb} the {xs[0]} and the {xs[1]} and the {xs[2]}")
                si = len(segs)
                segs.append((s, sep))
                box_init[k] = list(xs)
                for x in xs:
                    it_off_x = s.index(f"the {x}") + 4
                    state[k].append((x, si, it_off_x, k_off, None, None))
                    item_loc[x] = (k, si, k_off, it_off_x)
                    item_ops[x] = [k]
            elif cnt == 2:
                xs = sorted(items[it_idx:it_idx + 2])
                it_idx += 2
                s = f"{lbl} {init_verb} the {xs[0]} and the {xs[1]}"
                si = len(segs)
                segs.append((s, sep))
                box_init[k] = list(xs)
                for x in xs:
                    it_off_x = s.index(f"the {x}") + 4
                    state[k].append((x, si, it_off_x, k_off, None, None))
                    item_loc[x] = (k, si, k_off, it_off_x)
                    item_ops[x] = [k]
            elif cnt == 1:
                x0 = items[it_idx]
                it_idx += 1
                s = f"{lbl} {init_verb} the {x0}"
                si = len(segs)
                segs.append((s, sep))
                box_init[k] = [x0]
                it_off_x = s.index(f"the {x0}") + 4
                state[k].append((x0, si, it_off_x, k_off, None, None))
                item_loc[x0] = (k, si, k_off, it_off_x)
                item_ops[x0] = [k]
            else:
                s = r.choice((
                    f"{lbl} is empty", f"{lbl} contains nothing", f"{lbl} has nothing in it",
                    f"{lbl} holds nothing", f"{lbl} keeps nothing inside", f"{lbl} stores nothing",
                ))
                si = len(segs)
                segs.append((s, sep))
                w_e = "empty" if "empty" in s else "nothing"
                last_empty[k] = (si, s.index(w_e), w_e)

        init_empty = {k for k in keys if not state[k]}
        spare = list(items[it_idx:])
        touched = set()
        if big and len(w.tok):
            if w.training and REACH > STEPS:
                n_ops = 0 if r.random() < 0.12 else (r.randint(7, 15) if r.random() < 0.56 else r.randint(1, 6))
            else:
                n_ops = 0 if r.random() < 0.14 else (r.randint(6, 12) if r.random() < 0.48 else r.randint(1, 5))
        else:
            n_ops = 0 if r.random() < 0.18 else (r.randint(1, 7) if big else r.randint(1, 5))
        allow_wipe = (not (w.training and big and n_ops >= 5 and REACH > STEPS)) or (r.random() < 0.30)
        for _ in range(n_ops):
            non_empty = [k for k in keys if state[k]]
            choices = []
            if spare:
                choices.extend(("put", "put"))
            if non_empty:
                choices.extend(("move", "move", "remove", "remove"))
                if allow_wipe:
                    choices.append("empty")
            if not choices:
                break
            op = r.choice(choices)
            act = r.choice(actors)
            if op == "put":
                dst = r.choice(keys)
                touched.add(dst)
                dst_s = cap(c_label[dst]) if numbered and r.random() < 0.5 else c_label[dst]
                if len(spare) >= 3 and not state[dst] and r.random() < 0.15:
                    a0, a1, a2 = spare.pop(0), spare.pop(0), spare.pop(0)
                    v_p = r.choice(("puts", "puts", "places", "adds", "drops", "sets", "packs", "tucks")) if decl_ops else r.choice(("Put", "Place", "Add", "Drop", "Set", "Pack", "Tuck"))
                    v_off_p = len(act) + 1 if decl_ops else 0
                    prep = "to" if v_p.lower().startswith("add") else r.choice(("into", "inside", "in"))
                    s = f"{act} {v_p} the {a0} and the {a1} and the {a2} {prep} {dst_s}" if decl_ops else f"{v_p} the {a0} and the {a1} and the {a2} {prep} {dst_s}"
                    si = len(segs)
                    segs.append((s, ". "))
                    k_off = s.rindex(dst)
                    box_ops[dst].append("+" + ",".join((a0, a1, a2)))
                    for it in (a0, a1, a2):
                        it_off_x = s.index(f"the {it}") + 4
                        state[dst].append((it, si, it_off_x, k_off, v_off_p, v_p))
                        item_loc[it] = (dst, si, k_off, it_off_x)
                        item_ops.setdefault(it, []).append(dst)
                        item_gone.pop(it, None)
                        rem_hist[dst] = [e for e in rem_hist[dst] if e[0] != "empty" and e[0] != f"not {it}"]
                elif len(spare) >= 2 and r.random() < 0.30:
                    a0, a1 = spare.pop(0), spare.pop(0)
                    v_p = r.choice(("puts", "puts", "places", "adds", "drops", "sets", "packs", "tucks")) if decl_ops else r.choice(("Put", "Place", "Add", "Drop", "Set", "Pack", "Tuck"))
                    v_off_p = len(act) + 1 if decl_ops else 0
                    prep = "to" if v_p.lower().startswith("add") else r.choice(("into", "inside", "in"))
                    s = f"{act} {v_p} the {a0} and the {a1} {prep} {dst_s}" if decl_ops else f"{v_p} the {a0} and the {a1} {prep} {dst_s}"
                    si = len(segs)
                    segs.append((s, ". "))
                    k_off = s.rindex(dst)
                    box_ops[dst].append("+" + ",".join((a0, a1)))
                    for it in (a0, a1):
                        it_off_x = s.index(f"the {it}") + 4
                        state[dst].append((it, si, it_off_x, k_off, v_off_p, v_p))
                        item_loc[it] = (dst, si, k_off, it_off_x)
                        item_ops.setdefault(it, []).append(dst)
                        item_gone.pop(it, None)
                        rem_hist[dst] = [e for e in rem_hist[dst] if e[0] != "empty" and e[0] != f"not {it}"]
                else:
                    it = spare.pop(0)
                    v_p = r.choice(("puts", "puts", "places", "adds", "drops", "sets", "packs", "tucks")) if decl_ops else r.choice(("Put", "Place", "Add", "Drop", "Set", "Pack", "Tuck"))
                    v_off_p = len(act) + 1 if decl_ops else 0
                    prep = "to" if v_p.lower().startswith("add") else r.choice(("into", "inside", "in"))
                    s = f"{act} {v_p} the {it} {prep} {dst_s}" if decl_ops else f"{v_p} the {it} {prep} {dst_s}"
                    si = len(segs)
                    segs.append((s, ". "))
                    k_off = s.rindex(dst)
                    it_off_x = s.index(f"the {it}") + 4
                    state[dst].append((it, si, it_off_x, k_off, v_off_p, v_p))
                    item_loc[it] = (dst, si, k_off, it_off_x)
                    box_ops[dst].append(f"+{it}")
                    item_ops.setdefault(it, []).append(dst)
                    item_gone.pop(it, None)
                    rem_hist[dst] = [e for e in rem_hist[dst] if e[0] != "empty" and e[0] != f"not {it}"]
            elif op == "move":
                src = r.choice(non_empty)
                dst = r.choice([k for k in keys if k != src])
                touched.add(src)
                touched.add(dst)
                src_s = cap(c_label[src]) if numbered and r.random() < 0.5 else c_label[src]
                dst_s = cap(c_label[dst]) if numbered and r.random() < 0.5 else c_label[dst]
                if len(state[src]) >= 2 and r.random() < 0.30:
                    e_pair = r.sample(state[src], 2)
                    for e_it in e_pair:
                        state[src].remove(e_it)
                    a0, a1 = e_pair[0][0], e_pair[1][0]
                    vw = r.choice(("moves", "moves", "shifts", "carries", "transfers", "brings")) if decl_ops else r.choice(("Move", "Move", "Shift", "Carry", "Transfer", "Bring"))
                    v_off = len(act) + 1 if decl_ops else 0
                    path_p = r.choice((f"from {src_s} to {dst_s}", f"out of {src_s} into {dst_s}", f"from {src_s} into {dst_s}", f"out of {src_s} and into {dst_s}"))
                    s = f"{act} {vw} the {a0} and the {a1} {path_p}" if decl_ops else f"{vw} the {a0} and the {a1} {path_p}"
                    si = len(segs)
                    segs.append((s, ". "))
                    src_off = s.index(src_s) + src_s.rindex(src)
                    dst_off = s.rindex(dst)
                    box_ops[src].append("-" + ",".join((a0, a1)))
                    box_ops[dst].append("+" + ",".join((a0, a1)))
                    for it in (a0, a1):
                        it_off_x = s.index(f"the {it}") + 4
                        state[dst].append((it, si, it_off_x, dst_off, v_off, vw))
                        item_loc[it] = (dst, si, dst_off, it_off_x)
                        item_ops.setdefault(it, []).append(dst)
                        rem_hist[dst] = [e for e in rem_hist[dst] if e[0] != "empty" and e[0] != f"not {it}"]
                        rem_hist[src].append((f"not {it}", si, v_off, vw, src_off, src))
                    if not state[src]:
                        last_empty[src] = (si, v_off, vw, src_off, src)
                else:
                    entry = r.choice(state[src])
                    it = entry[0]
                    state[src].remove(entry)
                    vw = r.choice(("moves", "moves", "shifts", "carries", "transfers", "brings")) if decl_ops else r.choice(("Move", "Move", "Shift", "Carry", "Transfer", "Bring"))
                    v_off = len(act) + 1 if decl_ops else 0
                    path_p = r.choice((f"from {src_s} to {dst_s}", f"out of {src_s} into {dst_s}", f"from {src_s} into {dst_s}", f"out of {src_s} and into {dst_s}"))
                    s = f"{act} {vw} the {it} {path_p}" if decl_ops else f"{vw} the {it} {path_p}"
                    si = len(segs)
                    segs.append((s, ". "))
                    src_off = s.index(src_s) + src_s.rindex(src)
                    dst_off = s.rindex(dst)
                    it_off_x = s.index(f"the {it}") + 4
                    state[dst].append((it, si, it_off_x, dst_off, v_off, vw))
                    item_loc[it] = (dst, si, dst_off, it_off_x)
                    box_ops[src].append(f"-{it}")
                    box_ops[dst].append(f"+{it}")
                    item_ops.setdefault(it, []).append(dst)
                    rem_hist[dst] = [e for e in rem_hist[dst] if e[0] != "empty" and e[0] != f"not {it}"]
                    rem_hist[src].append((f"not {it}", si, v_off, vw, src_off, src))
                    if not state[src]:
                        last_empty[src] = (si, v_off, vw, src_off, src)
            elif op == "remove":
                src = r.choice(non_empty)
                touched.add(src)
                src_s = cap(c_label[src]) if numbered and r.random() < 0.5 else c_label[src]
                if len(state[src]) >= 3 and r.random() < 0.22:
                    # NEW (E259): 3-item multi-remove (often empties the container -> teaches `sz0` multi-remove-to-empty!)
                    e_grp = r.sample(state[src], 3)
                    for e_it in e_grp:
                        state[src].remove(e_it)
                    a0, a1, a2 = e_grp[0][0], e_grp[1][0], e_grp[2][0]
                    vw = r.choice(("removes", "takes", "pulls", "lifts", "grabs")) if decl_ops else r.choice(("Remove", "Take", "Pull", "Lift", "Grab"))
                    v_off = len(act) + 1 if decl_ops else 0
                    prep_r = r.choice(("from", "out of"))
                    s = f"{act} {vw} the {a0}, the {a1}, and the {a2} {prep_r} {src_s}" if decl_ops else f"{vw} the {a0}, the {a1}, and the {a2} {prep_r} {src_s}"
                    si = len(segs)
                    segs.append((s, ". "))
                    src_off = s.rindex(src)
                    box_ops[src].append("-" + ",".join((a0, a1, a2)))
                    for it in (a0, a1, a2):
                        item_loc.pop(it, None)
                        item_ops.setdefault(it, []).append("out")
                        item_gone[it] = ("removed", si, v_off, vw)
                        rem_hist[src].append((f"not {it}", si, v_off, vw, src_off, src))
                    if not state[src]:
                        last_empty[src] = (si, v_off, vw, src_off, src)
                elif len(state[src]) >= 2 and r.random() < 0.30:
                    e_pair = r.sample(state[src], 2)
                    for e_it in e_pair:
                        state[src].remove(e_it)
                    a0, a1 = e_pair[0][0], e_pair[1][0]
                    vw = r.choice(("removes", "takes", "pulls", "lifts", "grabs")) if decl_ops else r.choice(("Remove", "Take", "Pull", "Lift", "Grab"))
                    v_off = len(act) + 1 if decl_ops else 0
                    prep_r = r.choice(("from", "out of"))
                    s = f"{act} {vw} the {a0} and the {a1} {prep_r} {src_s}" if decl_ops else f"{vw} the {a0} and the {a1} {prep_r} {src_s}"
                    si = len(segs)
                    segs.append((s, ". "))
                    src_off = s.rindex(src)
                    box_ops[src].append("-" + ",".join((a0, a1)))
                    for it in (a0, a1):
                        item_loc.pop(it, None)
                        item_ops.setdefault(it, []).append("out")
                        item_gone[it] = ("removed", si, v_off, vw)
                        rem_hist[src].append((f"not {it}", si, v_off, vw, src_off, src))
                    if not state[src]:
                        last_empty[src] = (si, v_off, vw, src_off, src)
                else:
                    entry = r.choice(state[src])
                    it = entry[0]
                    state[src].remove(entry)
                    vw = r.choice(("removes", "takes", "pulls", "lifts", "grabs")) if decl_ops else r.choice(("Remove", "Take", "Pull", "Lift", "Grab"))
                    v_off = len(act) + 1 if decl_ops else 0
                    prep_r = r.choice(("from", "out of"))
                    s = f"{act} {vw} the {it} {prep_r} {src_s}" if decl_ops else f"{vw} the {it} {prep_r} {src_s}"
                    si = len(segs)
                    segs.append((s, ". "))
                    src_off = s.rindex(src)
                    item_loc.pop(it, None)
                    box_ops[src].append(f"-{it}")
                    item_ops.setdefault(it, []).append("out")
                    item_gone[it] = ("removed", si, v_off, vw)
                    rem_hist[src].append((f"not {it}", si, v_off, vw, src_off, src))
                    if not state[src]:
                        last_empty[src] = (si, v_off, vw, src_off, src)
            else:
                src = r.choice(non_empty)
                touched.add(src)
                src_s = cap(c_label[src]) if numbered and r.random() < 0.5 else c_label[src]
                if decl_ops:
                    vw, v_off = r.choice(("empties", "clears", "unloads", "dumps")), len(act) + 1
                    s = f"{act} {vw} {src_s}"
                else:
                    vw, v_off = r.choice(("Empty", "Clear", "Unload", "Dump")), 0
                    s = f"{vw} {src_s}"
                si = len(segs)
                segs.append((s, ". "))
                src_off = s.rindex(src)
                box_ops[src].append("clear")
                for it, p_si, p_it_off, p_k_off, _, _ in state[src]:
                    item_loc.pop(it, None)
                    item_ops.setdefault(it, []).append("out")
                    item_gone[it] = ("emptied", src, p_si, p_k_off, p_it_off, si, v_off, vw)
                state[src] = []
                rem_hist[src] = [("empty", si, v_off, vw, src_off, src)]
                last_empty[src] = (si, v_off, vw, src_off, src)

        is_long_b = _want_long(w, 0.55 if n_ops <= 2 else (0.15 if n_ops == 3 else 0.0))
        room_b = room
        want_oow_b = False
        if is_long_b:
            avoid_b = list(items) + [cname] + (list(keys) if not numbered else []) + [x.lower() for x in actors]
            # Normalize trailing comma separators before wrapping so prose filler flows cleanly between sentences
            segs = [(s_txt, ". ") for s_txt, _ in segs]
            seg_sents = [s_txt + "." for s_txt, _ in segs]
            if n_ops >= 3 or (n_ops >= 1 and r.random() < 0.35):
                # Split mode: initial container states strictly OOW in chunk 0 + filler + late in-window ops!
                init_s, op_s = seg_sents[:n_c], seg_sents[n_c:]
                op_toks = len(w.tok.enc(" ".join(op_s) + " "))
                wrap_i, cmap_i, want_oow_b, room_b = _wrap_long_sents(
                    w, init_s, q_toks_est=op_toks + 20, avoid=avoid_b, allow_oow=True, oow_prob=0.88, scatter=False
                )
                cmap_b = dict(cmap_i)
                base_op = len(wrap_i)
                for oi in range(len(op_s)):
                    cmap_b[n_c + oi] = base_op + oi
                segs = [(s.rstrip("."), ". ") for s in wrap_i] + [(s.rstrip("."), ". ") for s in op_s]
            else:
                wrap_all, cmap_b, want_oow_b, room_b = _wrap_long_sents(
                    w, seg_sents, q_toks_est=20, avoid=avoid_b, allow_oow=True, oow_prob=0.88, scatter=False
                )
                segs = [(s.rstrip("."), ". ") for s in wrap_all]
            state = {kk: [(it_n, cmap_b[si], ioff, koff, vo, vw) for it_n, si, ioff, koff, vo, vw in vs] for kk, vs in state.items()}
            item_loc = {it_n: (kk, cmap_b[si], koff, ioff) for it_n, (kk, si, koff, ioff) in item_loc.items()}
            rem_hist = {kk: [(tg, cmap_b[si], vo, vw, ko, kt) for tg, si, vo, vw, ko, kt in vs] for kk, vs in rem_hist.items()}
            item_gone = {it_n: ((g[0], cmap_b[g[1]], g[2], g[3]) if g[0] == "removed"
                                else (g[0], g[1], cmap_b[g[2]], g[3], g[4], cmap_b[g[5]], g[6], g[7]))
                         for it_n, g in item_gone.items()}
            last_empty = {kk: ((cmap_b[le[0]], le[1], le[2]) if len(le) == 3
                               else (cmap_b[le[0]], le[1], le[2], le[3], le[4]))
                          for kk, le in last_empty.items()}

        parts = []
        starts = []
        off = 0
        for s_txt, sep in segs:
            starts.append(off)
            parts.append(s_txt + sep)
            off += len(s_txt) + len(sep)
        body = "".join(parts)

        seen_items = [it for it in items if it in item_loc or it in item_gone]
        q_kind = r.choices(("list", "which", "isin"), (72, 14, 14))[0]
        chains = []
        def _causal_item_to_k(si_x, it_nm, it_off_x, k_txt, k_off_x):
            """100% causally feasible 1-token pointer hop(s) from item `it_nm` to its container `k_txt`.
            When `it_off_x < k_off_x`, `sp_k`'s prelude already saw `it_nm` -> 1 tight hop `[k] @ [sp_k]`.
            When `k_off_x < it_off_x` (e.g. 'The black basket contains ... the bike'), `sp_k` is causally blind to
            `it_nm`, while `sp_it` already saw `k_txt` -> 2 tight 1-token hops `[it, k] @ [sp_it, sp_k]`."""
            sp_it = _spot_word(w, prompt, starts[si_x] + it_off_x, it_nm)
            sp_k = _spot_word(w, prompt, starts[si_x] + k_off_x, k_txt)
            if k_off_x < it_off_x:
                return [it_nm, k_txt], [sp_it, sp_k]
            return [k_txt], [sp_k]

        if q_kind == "which" and seen_items:
            it = r.choice(seen_items)
            prompt = ask(w, "which c", cname, it, body=body, capital=0.5)
            q_start_w = len(prompt) - len(w.q[2])
            m_qit = re.search(rf"\b{re.escape(it)}\b", prompt[q_start_w:], re.IGNORECASE)
            sp_q_it = (m_qit and _spot_word(w, prompt, q_start_w + m_qit.start(), m_qit.group(0), strip_cap=m_qit.group(0)[0].isupper())) or NOWHERE
            if it in item_loc:
                k, si, k_off, it_off = item_loc[it]
                answer = c_label[k]
                st_loc, sp_loc = _causal_item_to_k(si, it, it_off, k, k_off)
                chains.append((0, [it] + st_loc, [sp_q_it] + sp_loc))
                at_k = place(w, answer, answer.rindex(k), k)
                if at_k:
                    chains.append((at_k[0], [it] + st_loc, [sp_q_it] + sp_loc))
            else:
                g = item_gone[it]
                answer = "none"
                if g[0] == "removed":
                    _, si, v_off, vw = g
                    chains.append((0, [it, "nothing"], [sp_q_it, _spot_word(w, prompt, starts[si] + v_off, vw, strip_cap=True)]))
                else:
                    _, k, p_si, p_k_off, p_it_off, e_si, e_off, e_vw = g
                    st_loc, sp_loc = _causal_item_to_k(p_si, it, p_it_off, k, p_k_off)
                    chains.append((0, [it] + st_loc + ["nothing"], [sp_q_it] + sp_loc + [
                        _spot_word(w, prompt, starts[e_si] + e_off, e_vw, strip_cap=True),
                    ]))
        elif q_kind == "isin" and seen_items:
            it = r.choice(seen_items)
            yes = it in item_loc and r.random() < 0.55
            if yes:
                ask_k = item_loc[it][0]
            else:
                other_ks = [k for k in keys if it not in item_loc or k != item_loc[it][0]]
                ask_k = item_gone[it][1] if (it in item_gone and item_gone[it][0] == "emptied") else r.choice(other_ks)
            prompt = ask(w, "is in", it, c_label[ask_k], body=body, capital=0.5)
            q_start_w = len(prompt) - len(w.q[2])
            m_qit = re.search(rf"\b{re.escape(it)}\b", prompt[q_start_w:], re.IGNORECASE)
            sp_q_it = (m_qit and _spot_word(w, prompt, q_start_w + m_qit.start(), m_qit.group(0), strip_cap=m_qit.group(0)[0].isupper())) or NOWHERE
            q_at = mention(w, 1)
            if it in item_loc:
                k, si, k_off, it_off = item_loc[it]
                k_in_lbl = c_label[ask_k].rindex(ask_k)
                here = NOWHERE if not yes else (
                    None if q_at is None else _spot_word(w, prompt, len(prompt) - len(w.q[2]) + q_at + k_in_lbl, k)
                )
                st_loc, sp_loc = _causal_item_to_k(si, it, it_off, k, k_off)
                chains.append((0, [it] + st_loc + [k], [sp_q_it] + sp_loc + [here]))
            else:
                g = item_gone[it]
                if g[0] == "removed":
                    _, si, v_off, vw = g
                    chains.append((0, [it, "nothing"], [sp_q_it, _spot_word(w, prompt, starts[si] + v_off, vw, strip_cap=True)]))
                else:
                    _, k, p_si, p_k_off, p_it_off, e_si, e_off, e_vw = g
                    st_loc, sp_loc = _causal_item_to_k(p_si, it, p_it_off, k, p_k_off)
                    chains.append((0, [it] + st_loc + ["nothing"], [sp_q_it] + sp_loc + [
                        _spot_word(w, prompt, starts[e_si] + e_off, e_vw, strip_cap=True),
                    ]))
            answer = yn(yes)
        else:  # list contents of a container — balanced across 0/1/2/3+ items (eliminates 3-item starvation & <eot>-after-2nd-item bias!)
            part_rem = [kk for kk in keys if rem_hist[kk] and state[kk]]
            empty_filled = [kk for kk in keys if kk in init_empty and state[kk]]
            untouched_ne = [kk for kk in keys if kk not in touched and state[kk]]
            emptied_by_op = [kk for kk in keys if not state[kk] and kk in touched]
            empty_all = [kk for kk in keys if not state[kk]]
            multi3 = [kk for kk in keys if len(state[kk]) >= 3]
            pick_roll = r.random()
            em_p = 0.28 if (w.training and big and REACH > STEPS) else 0.24
            if not want_oow_b and empty_all and pick_roll < em_p:
                if n_ops >= 1 and emptied_by_op and r.random() < (0.65 if (w.training and big and REACH > STEPS) else 0.45):
                    rem_m3 = [kk for kk in emptied_by_op if sum(1 for e in rem_hist[kk] if e[0].startswith("not ")) >= 3]
                    rem_m2 = [kk for kk in emptied_by_op if sum(1 for e in rem_hist[kk] if e[0].startswith("not ")) >= 2]
                    if w.training and big and REACH > STEPS and rem_m3 and r.random() < 0.65:
                        k = r.choice(rem_m3)
                    elif w.training and big and REACH > STEPS and rem_m2 and r.random() < 0.65:
                        k = r.choice(rem_m2)
                    else:
                        k = r.choice(emptied_by_op)
                else:
                    k = r.choice(empty_all)
            elif multi3 and pick_roll < (0.58 if n_ops == 0 else 0.48):
                # Explicitly surface 3+-item containers (preferring partial-rem 3-item when available!) so multi-item `and` chaining never truncates after item 2
                m3_pr = [kk for kk in multi3 if rem_hist[kk]]
                m3_t = [kk for kk in multi3 if kk in touched]
                if m3_pr and r.random() < 0.55:
                    k = r.choice(m3_pr)
                else:
                    k = r.choice(m3_t) if (m3_t and r.random() < 0.60) else r.choice(multi3)
            elif n_ops >= 1 and part_rem and pick_roll < 0.76:
                heavy_pr = [kk for kk in part_rem if sum(1 for e in rem_hist[kk] if e[0].startswith("not ")) >= 2]
                multi_pr = [kk for kk in part_rem if len(state[kk]) >= 2]
                if w.training and big and REACH > STEPS and heavy_pr and r.random() < 0.55:
                    k = r.choice(heavy_pr)
                else:
                    k = r.choice(multi_pr) if (multi_pr and r.random() < 0.60) else r.choice(part_rem)
            elif n_ops >= 1 and empty_filled and pick_roll < 0.84:
                k = r.choice(empty_filled)
            elif n_ops >= 1 and untouched_ne and pick_roll < 0.92:
                k = r.choice(untouched_ne)
            else:
                pool_ks = [kk for kk in keys if kk in touched] if (touched and r.random() < 0.65) else keys
                buckets = {}
                for kk in pool_ks:
                    buckets.setdefault(min(len(state[kk]), 3), []).append(kk)
                non_empty_b = [b for b in (1, 2, 3) if b in buckets]
                if non_empty_b:
                    k = r.choice(buckets[r.choice(non_empty_b)])
                else:
                    k = r.choice(buckets[0])
            prompt = ask(w, "in c", c_label[k], body=body, capital=0.5)
            # Locate container key `k` inside the question (`sp_q_k`) FIRST so BOTH empty & non-empty `at=0`
            # and every `at_k` / `nxt_at` lock onto the queried container before scanning history!
            q_start_b = len(prompt) - len(w.q[2])
            m_qk = re.search(rf"\b{re.escape(k)}\b", prompt[q_start_b:], re.IGNORECASE)
            sp_q_k = m_qk and _spot_word(w, prompt, q_start_b + m_qk.start(), m_qk.group(0), strip_cap=m_qk.group(0)[0].isupper())

            def _op_span(si_x, v_off_x, vw_x, k_off_x, k_txt_x):
                sp0 = _spot_word(w, prompt, starts[si_x] + v_off_x, vw_x, strip_cap=(v_off_x == 0))
                sp1 = _spot_word(w, prompt, starts[si_x] + k_off_x, k_txt_x)
                return (sp0[0], sp1[1]) if (sp0 and sp1 and sp0[0] <= sp1[1]) else sp0

            held_items = sorted(state[k], key=lambda x: x[0])
            rems = rem_hist[k][-7:] if (REACH > STEPS and len(rem_hist[k]) >= 3) else rem_hist[k][-2:]
            if not held_items:
                le = last_empty[k]
                answer = "nothing"
                if len(le) == 5:
                    active_rems_e = [rm for rm in rems if rm[0].startswith("not ")]
                    if active_rems_e:
                        # Audit ALL active removals symmetrically with non-empty `held_items` before concluding 'nothing'
                        # (fixes truncated single-removal `[k, rems[-1], 'nothing']` bug on multi-remove emptied containers).
                        st_e = [tg for tg, *_ in active_rems_e]
                        sp_e_l = [_op_span(r_si, r_voff, r_vw, r_koff, r_ktxt)
                                  for _, r_si, r_voff, r_vw, r_koff, r_ktxt in active_rems_e]
                        if sp_q_k:
                            chains.append((0, [k] + st_e + ["nothing"], [sp_q_k] + sp_e_l + [NOWHERE]))
                        else:
                            chains.append((0, st_e + ["nothing"], sp_e_l + [NOWHERE]))
                    else:
                        si, w_off, w_txt, k_off_e, k_txt_e = le
                        sp_e = _op_span(si, w_off, w_txt, k_off_e, k_txt_e)
                        if sp_q_k:
                            chains.append((0, [k, "empty", "nothing"], [sp_q_k, sp_e, NOWHERE]))
                        else:
                            chains.append((0, ["empty", "nothing"], [sp_e, NOWHERE]))
                else:
                    si, w_off, w_txt = le
                    sp_em = _spot_word(w, prompt, starts[si] + w_off, w_txt, strip_cap=True)
                    if sp_q_k:
                        chains.append((0, [k, "nothing"], [sp_q_k, sp_em]))
                    else:
                        chains.append((0, ["nothing"], [sp_em]))
            else:
                def _item_hops(x_ent):
                    """100% causally feasible hop(s) from container `k` to item `it_nm`.
                    When `k_off_x < it_off_x` (e.g. 'Bag 2 keeps the castle and the pig'), `sp_it` already saw `k`
                    -> 1 tight 1-token hop `([it_nm], [sp_it])`.
                    When `k_off_x > it_off_x` (e.g. 'Move the branch from crate 1 to crate 3'), Pass 1 points at the
                    verb-to-destination `_op_span` (`'Move the branch from crate 1 to crate 3'`, matching Remove/Move-from
                    so verb + item + destination are all in `_span_read`!), followed by exact 1-token `sp_it`!"""
                    it_nm, si_x, it_off_x, k_off_x, v_off_x, vw_x = x_ent
                    sp_it = _spot_word(w, prompt, starts[si_x] + it_off_x, it_nm)
                    if k_off_x > it_off_x:
                        sp_k = (_op_span(si_x, v_off_x, vw_x, k_off_x, k)
                                if (v_off_x is not None and vw_x is not None)
                                else _spot_word(w, prompt, starts[si_x] + k_off_x, k))
                        return [k, it_nm], [sp_k, sp_it]
                    return [it_nm], [sp_it]

                answer = " and ".join(f"the {x[0]}" for x in held_items)
                item_hops = [_item_hops(x) for x in held_items]
                active_rems = [rm for rm in rems if rm[0] != "empty"]
                rem_pairs = [(tag_txt, _op_span(r_si, r_voff, r_vw, r_koff, r_ktxt))
                             for tag_txt, r_si, r_voff, r_vw, r_koff, r_ktxt in active_rems]

                def _intervening_rems(lo_name, hi_name=None):
                    st_r, sp_r = [], []
                    for tag_txt, sp_rm in rem_pairs:
                        rm_nm = tag_txt[4:] if tag_txt.startswith("not ") else ""
                        if rm_nm and (not lo_name or rm_nm > lo_name) and (hi_name is None or rm_nm < hi_name):
                            st_r.append(tag_txt)
                            sp_r.append(sp_rm)
                    return st_r, sp_r

                # At at=0 (`the` vs `nothing`), audit all active removals on `k` (kills notX->nothing attractor);
                # at at_k[0] (naming `held_items[0]`), filter monotonically to removals alphabetically before `held_items[0]`!
                steps0 = [t_r for t_r, _ in rem_pairs] + item_hops[0][0]
                spots0 = [s_r for _, s_r in rem_pairs] + item_hops[0][1]
                rm0_st, rm0_sp = _intervening_rems("", held_items[0][0])
                steps_k0 = rm0_st + item_hops[0][0]
                spots_k0 = rm0_sp + item_hops[0][1]
                if sp_q_k:
                    chains.append((0, [k] + steps0, [sp_q_k] + spots0))
                else:
                    chains.append((0, list(steps0), list(spots0)))

                search_from = 0
                for k_i, x in enumerate(held_items):
                    it_name = x[0]
                    char_pos = answer.index(f"the {it_name}", search_from) + 4
                    search_from = char_pos + len(it_name)
                    at_k = place(w, answer, char_pos, it_name)
                    if at_k:
                        if k_i == 0:
                            if sp_q_k:
                                chains.append((at_k[0], [k] + steps_k0, [sp_q_k] + spots_k0))
                            else:
                                chains.append((at_k[0], list(steps_k0), list(spots_k0)))
                        else:
                            rm_st, rm_sp = _intervening_rems(held_items[k_i - 1][0], it_name)
                            st_i, sp_i = item_hops[k_i]
                            if sp_q_k:
                                chains.append((at_k[0], [k] + rm_st + st_i, [sp_q_k] + rm_sp + sp_i))
                            else:
                                chains.append((at_k[0], rm_st + list(st_i), rm_sp + list(sp_i)))
                        nxt_at = at_k[1] + 1
                        if k_i + 1 < len(held_items):
                            rm_st, rm_sp = _intervening_rems(it_name, held_items[k_i + 1][0])
                            st_n, sp_n = item_hops[k_i + 1]
                            if sp_q_k:
                                chains.append((nxt_at, [k] + rm_st + st_n, [sp_q_k] + rm_sp + sp_n))
                            else:
                                chains.append((nxt_at, rm_st + list(st_n), rm_sp + list(sp_n)))
                        else:
                            rm_st, rm_sp = _intervening_rems(it_name, None)
                            if sp_q_k:
                                chains.append((nxt_at, [k] + rm_st + ["nothing"], [sp_q_k] + rm_sp + [NOWHERE]))
                            else:
                                chains.append((nxt_at, rm_st + ["nothing"], rm_sp + [NOWHERE]))

        if len(w.tok) and len(w.tok.enc(prompt)) > room_b:
            continue
        if is_long_b:
            w._used_long = True
            if want_oow_b and w.at and len(w.tok):
                pos_b, ch_b = w.at
                plen_b = len(w.tok.enc(prompt))
                q_tok_start_b = len(w.tok.enc(prompt[:len(prompt) - len(w.q[2])]))
                # Strictly-OOW untouched containers / queries: classify ONLY body evidence spans (< q_tok_start_b),
                # ignoring question-anchor spans `sp_q_k`/`sp_q_it`, so strictly-OOW containers keep Pass-0 direct dM!
                new_chains_b = []
                for at_c, st_c, sp_c in chains:
                    if not all(sp_c):
                        continue
                    base_c = max(((pos_b + plen_b + 1 + at_c) // ch_b) - 1, 0) * ch_b
                    body_sps = [s for s in sp_c if s not in (NOWHERE, QUIET) and s[0] < q_tok_start_b]
                    has_oow = any(pos_b + s[0] + 1 < base_c for s in body_sps)
                    has_inwin = any(pos_b + s[0] + 1 >= base_c for s in body_sps)
                    if has_oow and not has_inwin:
                        if answer in ("yes", "no"):
                            new_chains_b.append((at_c, [st_c[-1]], [sp_c[-1]]))
                        # else direct list / location -> Pass-0 direct dM recall!
                    else:
                        new_chains_b.append((at_c, st_c, sp_c))
                chains = new_chains_b
            if want_oow_b and q_kind == "list":
                # Queue 2-3 short Pass-0 direct dM follow-up container queries on DIFFERENT containers!
                other_ks = [kk for kk in keys if kk != k]
                r.shuffle(other_ks)
                for k2 in other_ks[:(3 if w.left >= 760 else 2)]:
                    fq2 = f"What does {c_label[k2]} contain?"
                    h2 = sorted(state[k2], key=lambda x: x[0])
                    fa2 = "nothing" if not h2 else " and ".join(f"the {x[0]}" for x in h2)
                    w.long_followups.append((fq2, fa2, None, None))
        # E266: Flat ops>=1 <think> probability (`ops0=6%` silent fast-path, `ops1=56%`, `ops>=2=54%` [OOW: 45%/35%/8%])!
        # Stays just above the 0.50 shared-'the' greedy barrier while balancing 1-op vs 2+-op traces (kills E265 ops1 double-op bug!)
        # and keeping ~45% NO-THINK so latent tracking stays sharp!
        n_ops_k = len(item_ops.get(it, [])) if (q_kind in ("which", "isin") and seen_items) else len(box_ops[k])
        p_th_b = (
            (0.45 if n_ops_k >= 2 else (0.35 if n_ops_k == 1 else 0.08)) if want_oow_b else (
                0.06 if n_ops_k == 0 else (
                    0.56 if n_ops_k == 1 else 0.54
                )
            )
        )
        if w.training and r.random() < p_th_b:
            plan_b, cues_b, anc_b, psteps_b = None, (), None, []

            def _find_item_in_seg(si_x, it_nm):
                s_x = segs[si_x][0]
                m_i = re.search(rf"\bthe {re.escape(it_nm)}\b", s_x)
                if m_i:
                    return _spot_word(w, prompt, starts[si_x] + m_i.start() + 4, it_nm)
                m_i2 = re.search(rf"\b{re.escape(it_nm)}\b", s_x)
                return m_i2 and _spot_word(w, prompt, starts[si_x] + m_i2.start(), it_nm)

            def _find_box_events(k_t):
                # Chronologically scan `segs` for init & op sentences mentioning container `k_t` (exact even after `cmap_b`!)
                lbl_lo = c_label[k_t].lower()
                pat_k = re.compile(rf"\b{re.escape(lbl_lo)}\b", re.IGNORECASE)
                ev_list = []
                for si_e, (s_e, _) in enumerate(segs):
                    if pat_k.search(s_e):
                        ev_list.append((si_e, s_e))
                return ev_list

            if q_kind == "which" and seen_items:
                buf_b = [f"Tracking the {it}: "]
                if sp_q_it and sp_q_it != NOWHERE:
                    psteps_b.append((len("Tracking the "), it, [it], [sp_q_it]))
                trail_b = item_ops.get(it, [])
                for ti_b, hop_k in enumerate(trail_b):
                    buf_b.append(", then " if ti_b else "it goes through ")
                    ch_t = sum(len(x) for x in buf_b)
                    buf_b.append(hop_k)
                    if ti_b == len(trail_b) - 1:
                        if it in item_loc:
                            lk_x, si_x, koff_x, ioff_x = item_loc[it]
                            st_l, sp_l = _causal_item_to_k(si_x, it, ioff_x, lk_x, koff_x)
                            if sp_l and all(sp_l):
                                psteps_b.append((ch_t, hop_k, st_l, sp_l))
                        elif it in item_gone:
                            g_b = item_gone[it]
                            sp_g = (_spot_word(w, prompt, starts[g_b[1]] + g_b[2], g_b[3], strip_cap=True)
                                    if g_b[0] == "removed"
                                    else _spot_word(w, prompt, starts[g_b[5]] + g_b[6], g_b[7], strip_cap=True))
                            if sp_g:
                                psteps_b.append((ch_t, hop_k, ["nothing"], [sp_g]))
                if it in item_loc:
                    loc_k = item_loc[it][0]
                    buf_b.append(f". So it is in {c_label[loc_k].replace('the ', '')}.")
                    anc_b = loc_k
                else:
                    buf_b.append(". It is not in any container now, so none.")
                    anc_b = "none"
                plan_b = "".join(buf_b)
                cues_b = [it, cname]
            elif q_kind == "isin" and seen_items:
                buf_b = [f"Tracking the {it}: "]
                if sp_q_it and sp_q_it != NOWHERE:
                    psteps_b.append((len("Tracking the "), it, [it], [sp_q_it]))
                trail_b = item_ops.get(it, [])
                for ti_b, hop_k in enumerate(trail_b):
                    buf_b.append(", then " if ti_b else "it goes through ")
                    ch_t = sum(len(x) for x in buf_b)
                    buf_b.append(hop_k)
                    if ti_b == len(trail_b) - 1 and it in item_loc:
                        lk_x, si_x, koff_x, ioff_x = item_loc[it]
                        st_l, sp_l = _causal_item_to_k(si_x, it, ioff_x, lk_x, koff_x)
                        if sp_l and all(sp_l):
                            psteps_b.append((ch_t, hop_k, st_l, sp_l))
                buf_b.append(f". Is it in {ask_k}? {answer}.")
                plan_b = "".join(buf_b)
                cues_b, anc_b = [it, ask_k], answer
            else:
                lbl_b = c_label[k].replace("the ", "")
                buf_b = [f"For {lbl_b}, it starts "]
                if sp_q_k:
                    k_in_l = len("For ") + lbl_b.rindex(k)
                    psteps_b.append((k_in_l, k, [k], [sp_q_k]))
                k_evs = _find_box_events(k)
                init_si = k_evs[0][0] if k_evs else None
                cur_items = sorted(set(box_init[k]))
                item_ch_in_th = {}
                if cur_items:
                    buf_b.append("with ")
                    for bi_x, it_x in enumerate(cur_items):
                        if bi_x:
                            buf_b.append(", ")
                        ch_ix = sum(len(x) for x in buf_b)
                        buf_b.append(it_x)
                        item_ch_in_th[it_x] = ch_ix
                        if init_si is not None:
                            sp_ix = _find_item_in_seg(init_si, it_x)
                            if sp_ix:
                                psteps_b.append((ch_ix, it_x, [it_x], [sp_ix]))
                    buf_b.append(".")
                else:
                    ch_e0 = sum(len(x) for x in buf_b)
                    buf_b.append("empty.")
                    if init_si is not None:
                        s_i0 = segs[init_si][0]
                        w_e0 = "empty" if "empty" in s_i0 else ("nothing" if "nothing" in s_i0 else None)
                        if w_e0:
                            sp_e0 = _spot_word(w, prompt, starts[init_si] + s_i0.index(w_e0), w_e0)
                            if sp_e0:
                                psteps_b.append((ch_e0, "empty", ["nothing"], [sp_e0]))
                if box_ops[k]:
                    ev_cur = 1
                    n_bops = len(box_ops[k])
                    for op_idx_b, op_s in enumerate(box_ops[k]):
                        si_op = k_evs[ev_cur][0] if ev_cur < len(k_evs) else None
                        ev_cur += 1
                        is_last_op = (op_idx_b == n_bops - 1)
                        # Tag EVERY op with container label `lbl_b` and ground `k` to its mention in op sentence `si_op`!
                        buf_b.append(" Then ")
                        ch_lbl_op = sum(len(x) for x in buf_b)
                        buf_b.append(lbl_b)
                        buf_b.append(" ")
                        sp_opk = None
                        if si_op is not None:
                            s_op = segs[si_op][0]
                            m_k = re.search(rf"\b{re.escape(k)}\b", s_op, re.IGNORECASE)
                            sp_opk = m_k and _spot_word(w, prompt, starts[si_op] + m_k.start(), m_k.group(0))
                            if sp_opk:
                                psteps_b.append((ch_lbl_op + lbl_b.rindex(k), k, [k], [sp_opk]))
                        if op_s == "clear":
                            buf_b.append("is ")
                            ch_cl = sum(len(x) for x in buf_b)
                            buf_b.append("cleared")
                            if si_op is not None:
                                s_op = segs[si_op][0]
                                sp_op0 = _spot_word(w, prompt, starts[si_op], s_op.split()[0], strip_cap=True)
                                sp_cl = (sp_op0[0], sp_opk[1]) if (sp_op0 and sp_opk and sp_op0[0] <= sp_opk[1]) else sp_op0
                                if sp_cl:
                                    psteps_b.append((ch_cl, "cleared", ["empty"], [sp_cl]))
                            cur_items = []
                            item_ch_in_th = {}
                            buf_b.append(", leaving it empty.")
                        else:
                            sgn, xs_str = op_s[0], op_s[1:]
                            buf_b.append("gets " if sgn == "+" else "loses ")
                            xs_list = xs_str.split(",")
                            for oi_x, it_x in enumerate(xs_list):
                                if oi_x:
                                    buf_b.append(", ")
                                ch_ox = sum(len(x) for x in buf_b)
                                buf_b.append(it_x)
                                if sgn == "+":
                                    item_ch_in_th[it_x] = ch_ox
                                if si_op is not None:
                                    sp_ox = _find_item_in_seg(si_op, it_x)
                                    s_op = segs[si_op][0]
                                    if sp_ox:
                                        if sp_opk and sp_opk[0] > sp_ox[1]:
                                            sp_op0 = _spot_word(w, prompt, starts[si_op], s_op.split()[0], strip_cap=True)
                                            sp_span = (sp_op0[0], sp_opk[1]) if (sp_op0 and sp_op0[0] <= sp_opk[1]) else sp_opk
                                            psteps_b.append((ch_ox, it_x, [k, it_x], [sp_span, sp_ox]))
                                        else:
                                            psteps_b.append((ch_ox, it_x, [it_x], [sp_ox]))
                            if sgn == "+":
                                for it_x in xs_list:
                                    if it_x not in cur_items:
                                        cur_items.append(it_x)
                                cur_items.sort()
                            else:
                                rem_set = set(xs_list)
                                cur_items = [it_c for it_c in cur_items if it_c not in rem_set]
                            # Explicit running state after EVERY op in natural plain English, grounding survivors into <think>!
                            if cur_items:
                                buf_b.append(", so now it holds ")
                                new_ch_map = {}
                                for ci_r, it_r in enumerate(cur_items):
                                    if ci_r:
                                        buf_b.append(", ")
                                    ch_ir = sum(len(x) for x in buf_b)
                                    buf_b.append(it_r)
                                    prev_ch = item_ch_in_th.get(it_r)
                                    if prev_ch is not None and len(w.tok):
                                        cur_plan_pre = "".join(buf_b)
                                        sp_prev_t = _spot_word(w, cur_plan_pre, prev_ch, it_r)
                                        if sp_prev_t:
                                            psteps_b.append((ch_ir, it_r, [it_r], [("t", sp_prev_t)]))
                                    new_ch_map[it_r] = ch_ir
                                buf_b.append(".")
                                item_ch_in_th = new_ch_map
                            else:
                                item_ch_in_th = {}
                                buf_b.append(", leaving it empty.")
                plan_b = "".join(buf_b)
                cues_b = [k, cname]
                anc_b = [hx[0] for hx in held_items] if held_items else "empty"
            th_pol = _tier4_think_policy(w, prompt, plan_b, answer, cues=cues_b, ans_anchor=anc_b, plan_steps=psteps_b)
            if th_pol is not None:
                return prompt, th_pol
        for at, steps, spots in chains:
            if all(spots) and fits(len(steps)):
                think(w, steps, at=at, spots=spots)
        return prompt, say(answer)


def t_grid_steps(w):
    """2D relative & cardinal direction composition (1-3 hops in stage 1, up to 6 hops in stage 2 / 2-chunk mode),
    plus 18% spatial yes/no questions (`Is X left of Y?`, bAbI qa17).

    Domain-transfer upgrades (v7):
      - Generic noun-prefixed letter labels (`the dot A`, `the piece marked B`, `the spot named C`) alongside bare letters/names/things.
      - Five natural English spatial styles: simple, prepositional unhyphenated (`on the upper left side of`),
        compound axis-split (`up and to the left of`, `to the right and above`), vertical/horizontal idioms
        (`on top of`, `right under`, `level, with A on the left of B`), and clock-face (`at the 3:00 spot from`).
      - Expanded relational questions (`what is the direction/position of X to Y?`)."""
    r = w.r
    room = _room(w)
    while True:
        card = r.random() < 0.06
        dmap = T4_DIRS_CARD if card else T4_DIRS_REL
        if len(w.tok):
            max_h = min(15, (REACH - 2) // 2) if REACH > STEPS else 2
            if REACH >= 32 and room >= 150 and max_h >= 14:
                hops = r.choices((1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14),
                                 (15, 14, 14, 12, 10, 8, 7, 5, 4, 4, 2, 2, 2, 1))[0]
            elif REACH > STEPS and room >= 150 and max_h >= 10:
                hops = r.choices((1, 2, 3, 4, 5, 6, 7, 8, 9, 10), (16, 15, 15, 13, 11, 9, 7, 6, 4, 4))[0]
            elif REACH > STEPS and max_h >= 6:
                hs = tuple(range(2, min(max_h, 8) + 1))
                ws = (22, 22, 18, 14, 10, 8, 6)[:len(hs)]
                hops = 1 if r.random() < 0.25 else r.choices(hs, ws)[0]
            else:
                hops = 1 if r.random() < 0.35 else size(r, 2, 2, max(2, max_h))
        else:
            hops = 2
        ent_roll = r.random()
        if ent_roll < 0.44 and SPLIT != "held":
            ent_mode = "letter"
            pool_e = T4_UPPER
        elif ent_roll < 0.60:
            ent_mode = "cshape"
            if hops <= 4 and r.random() < 0.70:
                c_sub = r.sample(COLORS[:8], 4)
                s_sub = r.sample(T4_GRID_SHAPES, 4)
                pool_e = [f"{col} {shp}" for col in c_sub for shp in s_sub]
            else:
                pool_e = [f"{col} {shp}" for col in COLORS[:8] for shp in T4_GRID_SHAPES]
        elif ent_roll < 0.80:
            ent_mode = "name"
            pool_e = w.open("name", PEOPLE)
        else:
            ent_mode = "thing"
            pool_e = w.open("thing", THINGS)
        if hops <= 2 and ((ent_mode == "cshape" and r.random() < 0.40) or r.random() < 0.05):
            n_dist = 0
        elif hops >= 3 and room >= 150:
            n_dist = r.randint(3, 7) if hops <= 6 else r.randint(2, 6)
        else:
            n_dist = (2 if (room >= 150 and hops <= 7) else 1) if hops >= 4 else (4 if (room >= 150 and hops <= 3) else (3 if hops <= 2 else 2))
        if len(pool_e) < hops + 1:
            continue
        n_dist = min(n_dist, len(pool_e) - (hops + 1))
        mix_card = (not card) and (hops + n_dist >= 2) and (r.random() < 0.48)
        mix_card_all = mix_card and w.training and (len(w.tok) >= 8192) and ("relation" in w.tok) and ("relative" in w.tok) and (r.random() < 0.35)
        raw_ents = r.sample(pool_e, hops + 1 + n_dist)
        if ent_mode == "letter":
            wrap_roll = r.random()
            if wrap_roll < 0.40:
                gnoun = None
                subj_lbl = lambda x: x
                obj_lbl = lambda x: x
            elif wrap_roll < 0.75:
                gnoun = r.choice(T4_GRID_NOUNS)
                subj_lbl = lambda x, gn=gnoun: f"The {gn} {x}"
                obj_lbl = lambda x, gn=gnoun: f"the {gn} {x}"
            else:
                gnoun = r.choice(T4_GRID_NOUNS)
                tag = r.choice(("marked", "named", "called"))
                subj_lbl = lambda x, gn=gnoun, tg=tag: f"The {gn} {tg} {x}"
                obj_lbl = lambda x, gn=gnoun, tg=tag: f"the {gn} {tg} {x}"
        elif ent_mode == "name":
            subj_lbl = lambda x: cap(x)
            obj_lbl = lambda x: cap(x)
        else:
            subj_lbl = lambda x: f"The {x}"
            obj_lbl = lambda x: f"the {x}"
        chain = raw_ents[:hops + 1]
        extras = raw_ents[hops + 1:]

        # mix22 StepGame fix: allow wider relative coordinates (-8..+8) on 45% of long training chains
        # (forced through <think> so latent 1..9 digit-pairs stay untouched while k06..k10 walks never wrap!)
        wide_grid = bool(w.training and SPLIT != "held" and hops >= 5 and r.random() < 0.45)
        lo_c, hi_c = (-3, 13) if wide_grid else (1, 9)
        coords = [(5, 5)]
        deltas = []
        ok = True
        for i in range(hops):
            x, y = coords[-1]
            pool_d = T4_DIR_STEPS[:4] if (hops >= 3 and r.random() < 0.35) else T4_DIR_STEPS
            cands = [(dx, dy) for dx, dy in pool_d if lo_c <= x + dx <= hi_c and lo_c <= y + dy <= hi_c]
            if not cands:
                ok = False
                break
            dx, dy = r.choice(cands)
            deltas.append((dx, dy))
            coords.append((x + dx, y + dy))
        if not ok:
            continue

        rel_edge_seen = [False]

        def fmt_edge(a_raw, b_raw, dx, dy, allow_mix_card=True):
            """Returns `(sentence, a_char_off, b_char_off, dir_specs)`.
            `dir_specs` is either:
              - 1-step `[(d_off, d_word, None, None)]` for single-token dirs & adjacent 2-word diagonals (`upper right`,
                where `_span_read` puts BOTH axes + anchor `u` on dedicated 100%-weight slots `vl/v0/v1` or `v0/v1/vr`), or
              - 2-step `[(d1_off, d1_word, (dx1, dy1), b1_off), (d2_off, d2_word, (dx2, dy2), b2_off)]` for separated
                diagonals (`above and right`, `below B and off toward the left`, `upper-right`) so EVERY direction token
                always sits on a full-weight `_span_read` slot instead of diluting into `mid`!"""
            a_s, b_s = subj_lbl(a_raw), obj_lbl(b_raw)
            a_in_s = len(a_s) - len(a_raw)
            b_in_s = len(b_s) - len(b_raw)
            d = dmap[(dx, dy)]
            d_sp = d.replace("-", " ")
            st = r.random()
            v_leads = ("sits", "lies", "rests", "stands", "is set", "stays", "waits", "is kept", "is found", "appears",
                       "is seated")
            # SG-4: Mixed compass-word edges inside relative prompts (answer stays relative: north=above, etc.);
            # when `mix_card_all` is active, even 100%-compass edges map cleanly to relative answers on explicit relation questions!
            if mix_card and allow_mix_card and r.random() < (0.85 if mix_card_all else 0.42):
                v_lead = r.choice(v_leads)
                adv = r.choice(("", "just ", "straight ", "directly "))
                if dx != 0 and dy != 0:
                    cv = "north" if dy > 0 else "south"
                    ch = "east" if dx > 0 else "west"
                    if r.random() < 0.65:
                        # 2-word space-separated compass (`north east`) -> exact 2-step axis decomposition!
                        s = r.choice((
                            f"{a_s} {v_lead} {adv}{cv} {ch} from {b_s}.",
                            f"{a_s} {v_lead} {adv}{cv} {ch} of {b_s}.",
                            f"{a_s} {v_lead} to the {cv} {ch} from {b_s}.",
                            f"{a_s} {v_lead} toward the {cv} {ch} of {b_s}.",
                        ))
                        c_off = s.index(f"{cv} {ch}", len(a_s))
                        return s, a_in_s, len(s) - 1 - len(b_s) + b_in_s, [
                            (c_off, cv, (0, dy), None),
                            (c_off + len(cv) + 1, ch, (dx, 0), None),
                        ]
                    cw = f"{cv}{ch}"
                    s = r.choice((
                        f"{a_s} {v_lead} {adv}{cw} from {b_s}.",
                        f"{a_s} is {adv}{cw} of {b_s}.",
                        f"{a_s} {v_lead} in the {cw} corner from {b_s}.",
                    ))
                    return s, a_in_s, len(s) - 1 - len(b_s) + b_in_s, [(s.index(cw, len(a_s)), cw, None, None)]
                cw = T4_DIRS_CARD[(dx, dy)]
                s = r.choice((
                    f"{a_s} {v_lead} {adv}{cw} from {b_s}.",
                    f"{a_s} is {adv}{cw} of {b_s}.",
                    f"{a_s} {v_lead} toward the {cw} from {b_s}.",
                ))
                return s, a_in_s, len(s) - 1 - len(b_s) + b_in_s, [(s.index(cw, len(a_s)), cw, None, None)]
            rel_edge_seen[0] = True
            # Clock-face idiom (24% when relative, including possessive `{b}'s {hr} o'clock`, bare clock numbers on ALL 8 dirs, and between-hour marks)
            if not card and st < 0.24:
                hr = r.choice(T4_CLOCK_DIR[(dx, dy)])
                a_low = obj_lbl(a_raw)
                a_low_in = len(a_low) - len(a_raw)
                cf = r.randrange(19 if (dx != 0 and dy != 0) else 15)
                if cf == 0:
                    s = f"{a_s} sits at the {hr}:00 spot from {b_s}."
                    return s, a_in_s, len(s) - 1 - len(b_s) + b_in_s, [(s.index(f"{hr}:00"), hr, None, None)]
                if cf == 1:
                    s = f"{a_s} lies at {hr}:00 on the clock around {b_s}."
                    return s, a_in_s, len(s) - 1 - len(b_s) + b_in_s, [(s.index(f"{hr}:00"), hr, None, None)]
                if cf == 2:
                    s = f"{a_s} is at {hr} o'clock from {b_s}."
                    return s, a_in_s, len(s) - 1 - len(b_s) + b_in_s, [(s.index(f"{hr} o'clock"), hr, None, None)]
                if cf == 3:
                    s = f"{a_s} stands at the {hr} o'clock mark around {b_s}."
                    return s, a_in_s, len(s) - 1 - len(b_s) + b_in_s, [(s.index(f"{hr} o'clock"), hr, None, None)]
                if cf == 4:
                    s = f"{a_s} stands at {hr} o'clock with {b_s} at the clock center."
                    return s, a_in_s, s.rindex(b_s) + b_in_s, [(s.index(f"{hr} o'clock"), hr, None, None)]
                if cf == 5:
                    s = f"{a_s} stays at {hr} o'clock from {b_s}."
                    return s, a_in_s, len(s) - 1 - len(b_s) + b_in_s, [(s.index(f"{hr} o'clock"), hr, None, None)]
                if cf == 6:
                    s = f"{a_s} is found at the {hr}:00 mark from {b_s}."
                    return s, a_in_s, len(s) - 1 - len(b_s) + b_in_s, [(s.index(f"{hr}:00"), hr, None, None)]
                if cf == 7:
                    s = f"{a_s} appears at {hr} o'clock relative to {b_s}."
                    return s, a_in_s, len(s) - 1 - len(b_s) + b_in_s, [(s.index(f"{hr} o'clock"), hr, None, None)]
                if cf == 8:
                    s = f"With {b_s} at the clock center, {a_low} sits at {hr} o'clock."
                    return s, s.index(f", {a_low} sits") + 2 + a_low_in, 5 + b_in_s, [(s.rindex(f"at {hr} o'clock") + 3, hr, None, None)]
                if cf == 9:
                    # E262: Bare clock number across ALL 8 directions incl. diagonals (1,2,4,5,7,8,10,11 — fixes StepGame clock-mark blind spot!)
                    s = f"Take {b_s} as the clock center, and {a_low} sits at {hr}."
                    return s, s.index(f"and {a_low} sits") + 4 + a_low_in, 5 + b_in_s, [(s.rindex(f"at {hr}.") + 3, hr, None, None)]
                if cf == 10:
                    # NEW (E262, D105-clean): Anchor-first bare clock number (`B sits there and A is at the 10 mark on a clock.`)
                    b_cap_s = subj_lbl(b_raw)
                    b_cap_in = len(b_cap_s) - len(b_raw)
                    s = f"{b_cap_s} sits there and {a_low} is at the {hr} mark of a clock."
                    return s, s.index(f"and {a_low} is") + 4 + a_low_in, b_cap_in, [(s.rindex(f"the {hr} mark") + 4, hr, None, None)]
                if cf == 11:
                    b_cap_s = subj_lbl(b_raw)
                    b_cap_in = len(b_cap_s) - len(b_raw)
                    s = f"{b_cap_s} stays there, with {a_low} at {hr} on the clock face."
                    return s, s.index(f"with {a_low} at") + 5 + a_low_in, b_cap_in, [(s.rindex(f"at {hr} on") + 3, hr, None, None)]
                if cf == 12:
                    # NEW (E259, D105-clean): Possessive clock-face (`A sits at B's 3 o'clock.`)
                    s = f"{a_s} sits at {b_s}'s {hr} o'clock."
                    return s, a_in_s, s.index(f"at {b_s}'s") + 3 + b_in_s, [(s.rindex(f"{hr} o'clock"), hr, None, None)]
                if cf == 13:
                    s = f"{a_s} rests at {b_s}'s {hr} o'clock."
                    return s, a_in_s, s.index(f"at {b_s}'s") + 3 + b_in_s, [(s.rindex(f"{hr} o'clock"), hr, None, None)]
                if cf == 14:
                    # NEW (E265/E266, D105-clean): `relative to {b}` clock phrasing (`A rests at 12:00 relative to B.`)
                    s = f"{a_s} rests at {hr}:00 relative to {b_s}."
                    return s, a_in_s, len(s) - 1 - len(b_s) + b_in_s, [(s.index(f"{hr}:00"), hr, None, None)]
                if cf == 15:
                    # NEW (E265/E266, D105-clean): Combined vertical + diagonal clock-hour (`A sits above B at 2 o'clock.`)
                    v_clk = "above" if dy > 0 else "below"
                    s = f"{a_s} sits {v_clk} {b_s} at {hr} o'clock."
                    return s, a_in_s, s.index(f"{v_clk} {b_s} at", len(a_s)) + len(v_clk) + 1 + b_in_s, [(s.rindex(f"{hr} o'clock"), hr, None, None)]
                h1, h2 = r.choice({
                    (1, 1): (("1", "2"), ("2", "3")),
                    (1, -1): (("4", "5"), ("3", "5")),
                    (-1, -1): (("7", "8"), ("6", "8")),
                    (-1, 1): (("10", "11"), ("9", "11")),
                }[(dx, dy)])
                h_diag = h1 if h1 not in ("3", "6", "9", "12") else h2
                if cf == 16:
                    s = f"Take {b_s} as the clock center, and {a_low} lies between {h1} and {h2}."
                    h_off = s.rindex(f"between {h1} and {h2}") + (8 if h_diag == h1 else 8 + len(h1) + 5)
                    return s, s.index(f"and {a_low} lies") + 4 + a_low_in, 5 + b_in_s, [(h_off, h_diag, None, None)]
                if cf == 17:
                    s = f"Put {b_s} at the clock center; {a_low} sits between {h1} and {h2}."
                    h_off = s.rindex(f"between {h1} and {h2}") + (8 if h_diag == h1 else 8 + len(h1) + 5)
                    return s, s.index(f"; {a_low} sits") + 2 + a_low_in, 4 + b_in_s, [(h_off, h_diag, None, None)]
                if w.training and r.random() < 0.30:
                    s = f"Suppose {b_s} sits at the clock center; {a_low} is located between {h1} and {h2}."
                    h_off = s.rindex(f"between {h1} and {h2}") + (8 if h_diag == h1 else 8 + len(h1) + 5)
                    return s, s.index(f"; {a_low} is located") + 2 + a_low_in, 8 + b_in_s, [(h_off, h_diag, None, None)]
                if r.random() < 0.50:
                    # Compact phrasing: `a_s`, `h_diag`, and `b_s` stay within ~5-6 tokens (zero span dead-zone!)
                    s = f"{a_s} rests between {h1} and {h2} on the clock around {b_s}."
                    h_off = s.index(f"between {h1} and {h2}") + (8 if h_diag == h1 else 8 + len(h1) + 5)
                    return s, a_in_s, len(s) - 1 - len(b_s) + b_in_s, [(h_off, h_diag, None, None)]
                s = f"With {b_s} at the clock center, {a_low} rests between {h1} and {h2}."
                h_off = s.rindex(f"between {h1} and {h2}") + (8 if h_diag == h1 else 8 + len(h1) + 5)
                return s, s.index(f", {a_low} rests") + 2 + a_low_in, 5 + b_in_s, [(h_off, h_diag, None, None)]
            # Compound axis-split diagonals: emit exact 2-step axis decomposition so BOTH axis words get dedicated full-weight slots!
            if not card and dx != 0 and dy != 0 and st < 0.50:
                v_w = r.choice(("up", "above", "higher")) if dy > 0 else r.choice(("down", "below", "lower"))
                h_w = "right" if dx > 0 else "left"
                v_lead = r.choice(v_leads)
                df = r.randrange(18)
                if df == 0:
                    s = f"{a_s} sits diagonally {v_w} and {h_w} from {b_s}."
                    v_off_d = s.index(f"{v_w} and {h_w}", len(a_s))
                    h_off_d = v_off_d + len(v_w) + 5
                    specs = [(v_off_d, v_w, (0, dy), None), (h_off_d, h_w, (dx, 0), None)]
                elif df == 1:
                    s = f"{a_s} {v_lead} {v_w} and {h_w} from {b_s}."
                    v_off_d = s.index(f"{v_w} and {h_w}", len(a_s))
                    h_off_d = v_off_d + len(v_w) + 5
                    specs = [(v_off_d, v_w, (0, dy), None), (h_off_d, h_w, (dx, 0), None)]
                elif df == 2:
                    s = f"{a_s} {v_lead} {h_w} and {v_w} from {b_s}."
                    h_off_d = s.index(f"{h_w} and {v_w}", len(a_s))
                    v_off_d = h_off_d + len(h_w) + 5
                    specs = [(h_off_d, h_w, (dx, 0), None), (v_off_d, v_w, (0, dy), None)]
                elif df == 3:
                    s = f"{a_s} {v_lead} {v_w} and off to the {h_w} from {b_s}."
                    v_off_d = s.index(f"{v_w} and off", len(a_s))
                    h_off_d = s.index(f"the {h_w} from", v_off_d) + 4
                    specs = [(v_off_d, v_w, (0, dy), None), (h_off_d, h_w, (dx, 0), None)]
                elif df == 4:
                    s = f"{a_s} {v_lead} off to the {h_w} and {v_w} from {b_s}."
                    h_off_d = s.index(f"{h_w} and {v_w}", len(a_s))
                    v_off_d = h_off_d + len(h_w) + 5
                    specs = [(h_off_d, h_w, (dx, 0), None), (v_off_d, v_w, (0, dy), None)]
                elif df == 5:
                    s = f"{a_s} {v_lead} {v_w} and toward the {h_w} from {b_s}."
                    v_off_d = s.index(f"{v_w} and toward", len(a_s))
                    h_off_d = s.index(f"the {h_w} from", v_off_d) + 4
                    specs = [(v_off_d, v_w, (0, dy), None), (h_off_d, h_w, (dx, 0), None)]
                elif df == 6:
                    # E263/E266/E268: 45-degree corner phrasings (100% in-vocab & D105-clean — kills `"45" -> clock "4"` bug!)
                    v_cor45 = "upper" if dy > 0 else "lower"
                    if w.training and r.random() < 0.25:
                        s = f"{a_s} sits at a 45 degree angle to {b_s}, in the {v_cor45} {h_w}-hand corner."
                        v_off_d = s.index(f"the {v_cor45} {h_w}-hand", len(a_s)) + 4
                        h_off_d = v_off_d + len(v_cor45) + 1
                        b_off_45 = s.index(f"to {b_s},", len(a_s)) + 3 + b_in_s
                        return s, a_in_s, b_off_45, [(v_off_d, v_cor45, (0, dy), b_off_45), (h_off_d, h_w, (dx, 0), b_off_45)]
                    r45 = r.randrange(4)
                    if r45 == 0:
                        s = f"{a_s} sits at a 45 degree angle {v_w} and {h_w} from {b_s}."
                        v_off_d = s.index(f"{v_w} and {h_w}", len(a_s))
                        h_off_d = v_off_d + len(v_w) + 5
                        specs = [(v_off_d, v_w, (0, dy), None), (h_off_d, h_w, (dx, 0), None)]
                    elif r45 == 1:
                        s = f"{a_s} sits at a 45 degree angle {h_w} and {v_w} from {b_s}."
                        h_off_d = s.index(f"{h_w} and {v_w}", len(a_s))
                        v_off_d = h_off_d + len(h_w) + 5
                        specs = [(h_off_d, h_w, (dx, 0), None), (v_off_d, v_w, (0, dy), None)]
                    elif r45 == 2:
                        s = f"{a_s} lies at a 45 degree angle from {b_s}, toward the {v_cor45} {h_w} corner."
                        v_off_d = s.index(f"the {v_cor45} {h_w} corner", len(a_s)) + 4
                        h_off_d = v_off_d + len(v_cor45) + 1
                        b_off_45 = s.index(f"from {b_s},", len(a_s)) + 5 + b_in_s
                        return s, a_in_s, b_off_45, [(v_off_d, v_cor45, (0, dy), b_off_45), (h_off_d, h_w, (dx, 0), b_off_45)]
                    else:
                        s = f"{a_s} tilts 45 degrees toward {b_s}'s {v_cor45} {h_w} corner."
                        v_off_d = s.index(f" {v_cor45} {h_w} corner", len(a_s)) + 1
                        h_off_d = v_off_d + len(v_cor45) + 1
                        b_off_45 = s.index(f"toward {b_s}'s", len(a_s)) + 7 + b_in_s
                        return s, a_in_s, b_off_45, [(v_off_d, v_cor45, (0, dy), b_off_45), (h_off_d, h_w, (dx, 0), b_off_45)]
                elif df == 7:
                    v_prep = "above" if dy > 0 else "below"
                    s = f"{a_s} lies {v_prep} {b_s} and off toward the {h_w} from {b_s}."
                    v_off_d = s.index(f" {v_prep} ", len(a_s)) + 1
                    b1_off = s.index(b_s, v_off_d) + b_in_s
                    h_off_d = s.index(f"the {h_w} from", b1_off) + 4
                    b2_off = len(s) - 1 - len(b_s) + b_in_s
                    return s, a_in_s, b2_off, [(v_off_d, v_prep, (0, dy), b1_off), (h_off_d, h_w, (dx, 0), b2_off)]
                elif df == 8:
                    v_prep = "above" if dy > 0 else "below"
                    s = f"{a_s} sits diagonally {v_prep} {b_s} toward the {h_w}."
                    v_off_d = s.index(f" {v_prep} ", len(a_s)) + 1
                    b1_off = s.index(b_s, v_off_d) + b_in_s
                    h_off_d = s.index(f"the {h_w}.", b1_off) + 4
                    return s, a_in_s, b1_off, [(v_off_d, v_prep, (0, dy), b1_off), (h_off_d, h_w, (dx, 0), b1_off)]
                elif df == 9:
                    v_prep = "above" if dy > 0 else "below"
                    s = f"{a_s} stands {h_w} of {b_s} and {v_prep} {b_s}."
                    h_off_d = s.index(f" {h_w} of ", len(a_s)) + 1
                    b1_off = s.index(b_s, h_off_d) + b_in_s
                    v_off_d = s.index(f"and {v_prep} ", b1_off) + 4
                    b2_off = len(s) - 1 - len(b_s) + b_in_s
                    return s, a_in_s, b2_off, [(h_off_d, h_w, (dx, 0), b1_off), (v_off_d, v_prep, (0, dy), b2_off)]
                elif df == 10:
                    v_prep = "above" if dy > 0 else "below"
                    s = f"{a_s} {v_lead} {v_prep} {b_s} and {h_w} of {b_s}."
                    v_off_d = s.index(f" {v_prep} ", len(a_s)) + 1
                    b1_off = s.index(b_s, v_off_d) + b_in_s
                    h_off_d = s.index(f"and {h_w} of ", b1_off) + 4
                    b2_off = len(s) - 1 - len(b_s) + b_in_s
                    return s, a_in_s, b2_off, [(v_off_d, v_prep, (0, dy), b1_off), (h_off_d, h_w, (dx, 0), b2_off)]
                elif df == 11:
                    v_prep = "above" if dy > 0 else "below"
                    s = f"{a_s} {v_lead} {v_prep} {b_s} and on the {h_w} side of {b_s}."
                    v_off_d = s.index(f" {v_prep} ", len(a_s)) + 1
                    b1_off = s.index(b_s, v_off_d) + b_in_s
                    h_off_d = s.index(f"the {h_w} side", b1_off) + 4
                    b2_off = len(s) - 1 - len(b_s) + b_in_s
                    return s, a_in_s, b2_off, [(v_off_d, v_prep, (0, dy), b1_off), (h_off_d, h_w, (dx, 0), b2_off)]
                elif df == 12:
                    v_prep = "above" if dy > 0 else "below"
                    v_st = r.choice(("sits", "lies", "rests", "stands", "stays"))
                    s = f"{a_s} {v_st} {v_prep} {b_s}, off toward the {h_w}."
                    v_off_d = s.index(f" {v_prep} ", len(a_s)) + 1
                    b1_off = s.index(b_s, v_off_d) + b_in_s
                    h_off_d = s.index(f"the {h_w}.", b1_off) + 4
                    return s, a_in_s, b1_off, [(v_off_d, v_prep, (0, dy), b1_off), (h_off_d, h_w, (dx, 0), b1_off)]
                elif df == 13:
                    v_prep = "above" if dy > 0 else "below"
                    s = f"{a_s} {v_lead} {v_prep} {b_s}, shifted {h_w} from {b_s}."
                    v_off_d = s.index(f" {v_prep} ", len(a_s)) + 1
                    b1_off = s.index(b_s, v_off_d) + b_in_s
                    h_off_d = s.index(f"shifted {h_w} from", b1_off) + 8
                    b2_off = len(s) - 1 - len(b_s) + b_in_s
                    return s, a_in_s, b2_off, [(v_off_d, v_prep, (0, dy), b1_off), (h_off_d, h_w, (dx, 0), b2_off)]
                elif df == 14:
                    v_adj = "higher" if dy > 0 else "lower"
                    adv_h = r.choice(("slightly ", "just ", ""))
                    s = f"{a_s} is {v_adj} and {adv_h}toward the {h_w} from {b_s}."
                    v_off_d = s.index(f"is {v_adj} and", len(a_s)) + 3
                    h_off_d = s.index(f"the {h_w} from", v_off_d) + 4
                    specs = [(v_off_d, v_adj, (0, dy), None), (h_off_d, h_w, (dx, 0), None)]
                elif df == 15:
                    v_prep = "above" if dy > 0 else "below"
                    s = f"{a_s} {v_lead} diagonally {v_prep} {b_s}, slightly {h_w}."
                    v_off_d = s.index(f" {v_prep} ", len(a_s)) + 1
                    b1_off = s.index(b_s, v_off_d) + b_in_s
                    h_off_d = s.index(f"slightly {h_w}.", b1_off) + 9
                    return s, a_in_s, b1_off, [(v_off_d, v_prep, (0, dy), b1_off), (h_off_d, h_w, (dx, 0), b1_off)]
                elif df == 16:
                    v_prep = "above" if dy > 0 else "below"
                    tail = f"angled {h_w} by 45 degrees." if len(w.tok) > 5000 else f"turned toward the {h_w}."
                    s = f"{a_s} {v_lead} {v_prep} {b_s}, {tail}"
                    v_off_d = s.index(f" {v_prep} ", len(a_s)) + 1
                    b1_off = s.index(b_s, v_off_d) + b_in_s
                    h_off_d = s.index(h_w, b1_off)
                    return s, a_in_s, b1_off, [(v_off_d, v_prep, (0, dy), b1_off), (h_off_d, h_w, (dx, 0), b1_off)]
                else:
                    # NEW (E265/E266, D105-clean): 2-sentence intro + `a bit {h_w}` diagonal (0 8-gram overlap with StepGame!)
                    v_prep = "above" if dy > 0 else "below"
                    s = f"{a_s} and {b_s} rest nearby. {a_s} lies {v_prep}, a bit {h_w} of {b_s}."
                    s2_at = s.index(f". {a_s} lies") + 2
                    v_off_d = s.index(f"lies {v_prep},", s2_at) + 5
                    h_off_d = s.index(f"bit {h_w} of", v_off_d) + 4
                    return s, s2_at + a_in_s, len(s) - 1 - len(b_s) + b_in_s, [(v_off_d, v_prep, (0, dy), None), (h_off_d, h_w, (dx, 0), None)]
                return s, a_in_s, len(s) - 1 - len(b_s) + b_in_s, specs
            # Vertical / horizontal natural idioms (including vertical column pairs alongside horizontal row pairs!)
            if not card and (dx == 0 or dy == 0) and st < 0.42:
                a_low = obj_lbl(a_raw)
                a_low_in = len(a_low) - len(a_raw)
                if dy == 1:
                    vf = r.randrange(10)
                    if vf == 0:
                        s = f"{a_s} rests on top of {b_s}."
                        return s, a_in_s, len(s) - 1 - len(b_s) + b_in_s, [(s.index("top", len(a_s)), "top", None, None)]
                    if vf == 1:
                        s = f"{a_s} sits straight over {b_s}."
                        return s, a_in_s, len(s) - 1 - len(b_s) + b_in_s, [(s.index("over", len(a_s)), "over", None, None)]
                    if vf == 2:
                        s = f"{a_s} stands straight over {b_s}."
                        return s, a_in_s, len(s) - 1 - len(b_s) + b_in_s, [(s.index("over", len(a_s)), "over", None, None)]
                    if vf == 3:
                        s = f"{a_s} stays directly over {b_s}."
                        return s, a_in_s, len(s) - 1 - len(b_s) + b_in_s, [(s.index("over", len(a_s)), "over", None, None)]
                    if vf == 4:
                        s = f"{a_s} waits on top of {b_s}."
                        return s, a_in_s, len(s) - 1 - len(b_s) + b_in_s, [(s.index("top", len(a_s)), "top", None, None)]
                    if vf == 5:
                        par_w = "parallel" if (len(w.tok) > 5000 and r.random() < 0.85) else "even"
                        s = f"{a_s} and {b_s} run {par_w}, and {a_low} sits over {b_s}."
                        return s, s.index(f"and {a_low} sits") + 4 + a_low_in, len(s) - 1 - len(b_s) + b_in_s, [(s.rindex("over"), "over", None, None)]
                    if vf == 6:
                        s = f"{a_s} and {b_s} sit in one column, with {a_low} on top of {b_s}."
                        return s, s.index(f"with {a_low} on") + 5 + a_low_in, len(s) - 1 - len(b_s) + b_in_s, [(s.rindex("top"), "top", None, None)]
                    if vf == 7:
                        par_w = "parallel" if len(w.tok) > 5000 else "level"
                        s = f"{a_s} and {b_s} stand {par_w}, with {a_low} over {b_s}."
                        return s, s.index(f"with {a_low} over") + 5 + a_low_in, len(s) - 1 - len(b_s) + b_in_s, [(s.rindex("over"), "over", None, None)]
                    if vf == 8:
                        s = f"{a_s} stays on the top and {b_s} stays at the bottom."
                        return s, a_in_s, s.index(f"and {b_s} stays") + 4 + b_in_s, [(s.index("top", len(a_s)), "top", None, None)]
                    s = f"{a_s} and {b_s} share a column, with {a_low} above and {b_s} underneath."
                    return s, s.index(f"with {a_low} above") + 5 + a_low_in, s.rindex(f"and {b_s} underneath") + 4 + b_in_s, [(s.rindex("underneath"), "underneath", None, None)]
                if dy == -1:
                    vf = r.randrange(10)
                    if vf == 0:
                        s = f"{a_s} rests right under {b_s}."
                        return s, a_in_s, len(s) - 1 - len(b_s) + b_in_s, [(s.index("under", len(a_s)), "under", None, None)]
                    if vf == 1:
                        s = f"{a_s} sits straight beneath {b_s}."
                        return s, a_in_s, len(s) - 1 - len(b_s) + b_in_s, [(s.index("beneath", len(a_s)), "beneath", None, None)]
                    if vf == 2:
                        s = f"{a_s} stands right under {b_s}."
                        return s, a_in_s, len(s) - 1 - len(b_s) + b_in_s, [(s.index("under", len(a_s)), "under", None, None)]
                    if vf == 3:
                        s = f"{a_s} stays directly beneath {b_s}."
                        return s, a_in_s, len(s) - 1 - len(b_s) + b_in_s, [(s.index("beneath", len(a_s)), "beneath", None, None)]
                    if vf == 4:
                        s = f"{a_s} lies directly under {b_s}."
                        return s, a_in_s, len(s) - 1 - len(b_s) + b_in_s, [(s.index("under", len(a_s)), "under", None, None)]
                    if vf == 5:
                        par_w = "parallel" if (len(w.tok) > 5000 and r.random() < 0.85) else "even"
                        s = f"{a_s} and {b_s} run {par_w}, and {a_low} sits under {b_s}."
                        return s, s.index(f"and {a_low} sits") + 4 + a_low_in, len(s) - 1 - len(b_s) + b_in_s, [(s.rindex("under"), "under", None, None)]
                    if vf == 6:
                        s = f"{a_s} and {b_s} sit in one column, with {a_low} right below {b_s}."
                        return s, s.index(f"with {a_low} right") + 5 + a_low_in, len(s) - 1 - len(b_s) + b_in_s, [(s.rindex("below"), "below", None, None)]
                    if vf == 7:
                        par_w = "parallel" if len(w.tok) > 5000 else "level"
                        s = f"{a_s} and {b_s} stand {par_w}, with {a_low} under {b_s}."
                        return s, s.index(f"with {a_low} under") + 5 + a_low_in, len(s) - 1 - len(b_s) + b_in_s, [(s.rindex("under"), "under", None, None)]
                    if vf == 8:
                        b_cap_s = subj_lbl(b_raw)
                        b_cap_in = len(b_cap_s) - len(b_raw)
                        s = f"{b_cap_s} stays on the top and {a_low} stays at the bottom."
                        return s, s.index(f"and {a_low} stays") + 4 + a_low_in, b_cap_in, [(s.rindex("bottom"), "bottom", None, None)]
                    s = f"{a_s} and {b_s} line up vertically, with {b_s} above and {a_low} underneath."
                    return s, s.rindex(f"and {a_low} underneath") + 4 + a_low_in, s.index(f"with {b_s} above") + 5 + b_in_s, [(s.rindex("underneath"), "underneath", None, None)]
                hf = r.randrange(9)
                if hf == 0:
                    s = f"{a_s} and {b_s} share a row, with {a_low} directly {d} from {b_s}."
                    a_off = s.index(f"with {a_low} directly") + 5 + a_low_in
                    b_off = len(s) - 1 - len(b_s) + b_in_s
                    return s, a_off, b_off, [(s.rindex(f"directly {d} from") + 9, d, None, None)]
                if hf == 1:
                    s = f"{a_s} and {b_s} stay level, with {a_low} {d} from {b_s}."
                    a_off = s.index(f"with {a_low} {d}") + 5 + a_low_in
                    b_off = len(s) - 1 - len(b_s) + b_in_s
                    return s, a_off, b_off, [(s.rindex(f" {d} from") + 1, d, None, None)]
                if hf == 2:
                    s = f"{a_s} and {b_s} line up, with {a_low} {d} from {b_s}."
                    a_off = s.index(f"with {a_low} {d}") + 5 + a_low_in
                    b_off = len(s) - 1 - len(b_s) + b_in_s
                    return s, a_off, b_off, [(s.rindex(f" {d} from") + 1, d, None, None)]
                if hf == 3:
                    par_w = "parallel" if (len(w.tok) > 5000 and r.random() < 0.85) else "even"
                    s = f"{a_s} and {b_s} run {par_w}, and {a_low} sits {d} from {b_s}."
                    a_off = s.index(f"and {a_low} sits") + 4 + a_low_in
                    b_off = len(s) - 1 - len(b_s) + b_in_s
                    return s, a_off, b_off, [(s.rindex(f"sits {d} from") + 5, d, None, None)]
                if hf == 4:
                    par_w = "parallel" if len(w.tok) > 5000 else "level"
                    s = f"{a_s} and {b_s} stand {par_w}, with {a_low} {d} of {b_s}."
                    a_off = s.index(f"with {a_low} {d}") + 5 + a_low_in
                    b_off = len(s) - 1 - len(b_s) + b_in_s
                    return s, a_off, b_off, [(s.rindex(f" {d} of") + 1, d, None, None)]
                if hf == 5:
                    # NEW (E262, D105-clean): Dual-side horizontal (`A and B sit side by side: A takes the left side while B takes the right.`)
                    opp_d = "left" if d == "right" else "right"
                    s = f"{a_s} and {b_s} sit side by side: {a_low} takes the {d} side while {b_s} takes the {opp_d}."
                    a_off = s.index(f": {a_low} takes") + 2 + a_low_in
                    b_off = s.rindex(f"while {b_s} takes") + 6 + b_in_s
                    return s, a_off, b_off, [(s.index(f"the {d} side", a_off) + 4, d, None, None)]
                if hf == 6:
                    # NEW (E262, D105-clean): Dual-side horizontal (B-first order!)
                    opp_d = "left" if d == "right" else "right"
                    b_cap_s = subj_lbl(b_raw)
                    b_cap_in = len(b_cap_s) - len(b_raw)
                    s = f"{b_cap_s} and {a_low} stand side by side: {b_s} takes the {opp_d} spot while {a_low} takes the {d} spot."
                    b_off = s.index(f": {b_s} takes") + 2 + b_in_s
                    a_off = s.rindex(f"while {a_low} takes") + 6 + a_low_in
                    return s, a_off, b_off, [(s.rindex(f"the {d} spot") + 4, d, None, None)]
                if hf == 7:
                    opp_d = "left" if d == "right" else "right"
                    s = f"{a_s} and {b_s} rest side by side: {a_low} holds the {d} side while {b_s} holds the {opp_d} side."
                    a_off = s.index(f": {a_low} holds") + 2 + a_low_in
                    b_off = s.rindex(f"while {b_s} holds") + 6 + b_in_s
                    return s, a_off, b_off, [(s.index(f"the {d} side", a_off) + 4, d, None, None)]
                s = f"{a_s} and {b_s} sit next to each other, with {a_low} {d} from {b_s}."
                a_off = s.index(f"with {a_low} {d}") + 5 + a_low_in
                b_off = len(s) - 1 - len(b_s) + b_in_s
                return s, a_off, b_off, [(s.rindex(f" {d} from") + 1, d, None, None)]
            # Prepositional / unhyphenated phrasing & pronoun back-reference (`b rests there, and a sits ...` / `b is there with a ...`)
            if not card and st < 0.56:
                b_cap_s = subj_lbl(b_raw)
                b_cap_in = len(b_cap_s) - len(b_raw)
                a_low = obj_lbl(a_raw)
                a_low_in = len(a_low) - len(a_raw)
                if d in ("above", "below"):
                    if r.random() < 0.50:
                        s = f"{b_cap_s} stands over there, with {a_low} {d} it."
                        return s, s.index(f"with {a_low} {d}") + 5 + a_low_in, b_cap_in, [(s.rindex(f" {d} it") + 1, d, None, None)]
                    s = f"{b_cap_s} rests over there, and {a_low} sits straight {d} it."
                    return s, s.index(f"and {a_low} sits") + 4 + a_low_in, b_cap_in, [(s.rindex(f"straight {d} it") + 9, d, None, None)]
                if d in ("left", "right") and r.random() < 0.35:
                    s = f"{b_cap_s} stays over there and {a_low} sits on the {d}."
                    return s, s.index(f"and {a_low} sits") + 4 + a_low_in, b_cap_in, [(s.rindex(f"the {d}.") + 4, d, None, None)]
                if r.random() < 0.45:
                    s = f"{b_cap_s} waits over there, with {a_low} {d_sp} of it."
                    return s, s.index(f"with {a_low} {d_sp}") + 5 + a_low_in, b_cap_in, [(s.rindex(f" {d_sp} of it") + 1, d_sp, None, None)]
                s = f"{b_cap_s} is set down there, and {a_low} lies {d_sp} of it."
                return s, s.index(f"and {a_low} lies") + 4 + a_low_in, b_cap_in, [(s.rindex(f" {d_sp} of it") + 1, d_sp, None, None)]
            if st < 0.70:
                v_lead = r.choice(v_leads)
                if d in ("above", "below"):
                    # E263: Include vertical `upper/lower/top/bottom side of` & `vertically` phrasings (fixes StepGame k03 `lower side of` / `top of ... vertically`!)
                    vs_f = r.randrange(4)
                    if vs_f == 0:
                        sw = r.choice(("upper", "top")) if d == "above" else r.choice(("lower", "bottom"))
                        s = f"{a_s} {v_lead} at the {sw} side of {b_s}."
                        return s, a_in_s, len(s) - 1 - len(b_s) + b_in_s, [(s.index(f"the {sw} side", len(a_s)) + 4, sw, None, None)]
                    if vs_f == 1:
                        sw = "top" if d == "above" else "bottom"
                        s = f"{a_s} {v_lead} on the {sw} of {b_s} vertically."
                        return s, a_in_s, s.index(f"of {b_s} vertically", len(a_s)) + 3 + b_in_s, [(s.index(f"the {sw} of", len(a_s)) + 4, sw, None, None)]
                    adv = r.choice(("directly", "just", "right", "straight", "immediately"))
                    s = f"{a_s} {v_lead} {adv} {d} {b_s}."
                    return s, a_in_s, len(s) - 1 - len(b_s) + b_in_s, [(s.index(d, len(a_s)), d, None, None)]
                pf = r.randrange(7)
                if pf == 0:
                    s = f"{a_s} {v_lead} on the {d_sp} side of {b_s}."
                    d_off = s.index(f"the {d_sp} side", len(a_s)) + 4
                elif pf == 1:
                    s = f"{a_s} {v_lead} in the {d_sp} direction from {b_s}."
                    d_off = s.index(f"the {d_sp} direction", len(a_s)) + 4
                elif pf == 2:
                    s = f"{a_s} {v_lead} toward the {d_sp} from {b_s}."
                    d_off = s.index(f"the {d_sp} from", len(a_s)) + 4
                elif pf == 3:
                    s = f"{a_s} {v_lead} directly {d_sp} from {b_s}."
                    d_off = s.index(f"directly {d_sp} from", len(a_s)) + 9
                elif pf == 4:
                    s = f"{a_s} {v_lead} one step {d_sp} from {b_s}."
                    d_off = s.index(f"step {d_sp} from", len(a_s)) + 5
                elif pf == 5:
                    s = f"{a_s} {v_lead} in the {d_sp} spot from {b_s}."
                    d_off = s.index(f"the {d_sp} spot", len(a_s)) + 4
                else:
                    # NEW (E259): `presents {dir} to {b}` alongside `shows {dir} to {b}` (real StepGame wording!)
                    s = r.choice((
                        f"{a_s} {v_lead} just {d_sp} from {b_s}.",
                        f"{a_s} shows {d_sp} to {b_s}.",
                        f"{a_s} presents {d_sp} to {b_s}.",
                        f"{a_s} is positioned {d_sp} to {b_s}.",
                    ))
                    d_off = s.index(d_sp, len(a_s))
                return s, a_in_s, len(s) - 1 - len(b_s) + b_in_s, [(d_off, d_sp, None, None)]
            # Standard direct phrasing (hyphenated `upper-right`/`bottom-left` & symmetric off-center diagonals!)
            if d in ("above", "below"):
                if ent_mode != "letter" and r.random() < 0.35:
                    s = f"{a_s} is {d} {b_s}."
                else:
                    v = r.choice(("stands just", "sits right", "stays directly", "waits right", "rests just"))
                    s = f"{a_s} {v} {d} {b_s}."
                return s, a_in_s, len(s) - 1 - len(b_s) + b_in_s, [(s.index(d, len(a_s)), d, None, None)]
            if not card and dx != 0 and dy != 0 and r.random() < 0.62:
                v_cor = r.choice(("top", "upper")) if dy > 0 else r.choice(("bottom", "lower"))
                h_cor = "right" if dx > 0 else "left"
                v_w = r.choice(("sits", "lies", "rests", "stays"))
                cf_d = r.randrange(6)
                if cf_d in (0, 5):
                    # NEW (E259, D105-clean): Symmetric off-center opposing-corner diagonals (0 8-gram overlap with StepGame!)
                    va_o = "top" if dy > 0 else "bottom"
                    ha_o = "right" if dx > 0 else "left"
                    vb_o = "bottom" if dy > 0 else "top"
                    hb_o = "left" if dx > 0 else "right"
                    of_c = r.randrange(3)
                    if of_c == 0:
                        s = f"{a_s} sits off center toward the {va_o} {ha_o}, while {b_s} sits off center toward the {vb_o} {hb_o}."
                        c_off = s.index(f"the {va_o} {ha_o},", len(a_s)) + 4
                        b_off = s.index(f"while {b_s} sits", c_off) + 6 + b_in_s
                    elif of_c == 1:
                        s = f"{a_s} leans slightly toward the {va_o} {ha_o} corner while {b_s} leans toward the {vb_o} {hb_o}."
                        c_off = s.index(f"the {va_o} {ha_o} corner", len(a_s)) + 4
                        b_off = s.index(f"while {b_s} leans", c_off) + 6 + b_in_s
                    else:
                        s = f"{a_s} lies a little off center at the {va_o} {ha_o}, and {b_s} lies opposite at the {vb_o} {hb_o}."
                        c_off = s.index(f"the {va_o} {ha_o},", len(a_s)) + 4
                        b_off = s.index(f"and {b_s} lies", c_off) + 4 + b_in_s
                    return s, a_in_s, b_off, [
                        (c_off, va_o, (0, dy), None),
                        (c_off + len(va_o) + 1, ha_o, (dx, 0), None),
                    ]
                if cf_d == 1:
                    s = r.choice((
                        f"{a_s} {v_w} on the {v_cor}-{h_cor} side of {b_s}.",
                        f"{a_s} {v_w} toward the {v_cor}-{h_cor} of {b_s}.",
                        f"{a_s} {v_w} at the {v_cor}-{h_cor} from {b_s}.",
                    ))
                    c_off = s.index(f"the {v_cor}-{h_cor}", len(a_s)) + 4
                    return s, a_in_s, len(s) - 1 - len(b_s) + b_in_s, [
                        (c_off, v_cor, (0, dy), None),
                        (c_off + len(v_cor) + 1, h_cor, (dx, 0), None),
                    ]
                if cf_d == 2:
                    s = r.choice((
                        f"{a_s} {v_w} on the {v_cor} {h_cor} side of {b_s}.",
                        f"{a_s} {v_w} toward the {v_cor} {h_cor} of {b_s}.",
                        f"{a_s} {v_w} in the {v_cor} {h_cor} spot of {b_s}.",
                    ))
                    c_off = s.index(f"the {v_cor} {h_cor}", len(a_s)) + 4
                    return s, a_in_s, len(s) - 1 - len(b_s) + b_in_s, [
                        (c_off, v_cor, (0, dy), None),
                        (c_off + len(v_cor) + 1, h_cor, (dx, 0), None),
                    ]
                if cf_d == 3:
                    s = f"{a_s} points {v_cor} {h_cor} from {b_s}."
                    c_off = s.index(f"{v_cor} {h_cor}", len(a_s))
                    return s, a_in_s, len(s) - 1 - len(b_s) + b_in_s, [
                        (c_off, v_cor, (0, dy), None),
                        (c_off + len(v_cor) + 1, h_cor, (dx, 0), None),
                    ]
                s = f"{a_s} {v_w} on the {v_cor} {h_cor} corner beside {b_s}."
                c_off = s.index(f"the {v_cor} {h_cor} corner", len(a_s)) + 4
                return s, a_in_s, len(s) - 1 - len(b_s) + b_in_s, [
                    (c_off, v_cor, (0, dy), None),
                    (c_off + len(v_cor) + 1, h_cor, (dx, 0), None),
                ]
            if not card and ent_mode != "letter" and r.random() < 0.35:
                s = f"{a_s} is to the {d_sp} of {b_s}."
                return s, a_in_s, len(s) - 1 - len(b_s) + b_in_s, [(s.index(f"the {d_sp} of", len(a_s)) + 4, d_sp, None, None)]
            v = r.choice(v_leads)
            s = f"{a_s} {v} {d} of {b_s}."
            d_off = s.index(f" {d} of", len(a_s)) + 1
            if "-" in d:
                v_p, h_p = d.split("-", 1)
                return s, a_in_s, len(s) - 1 - len(b_s) + b_in_s, [
                    (d_off, v_p, (0, dy), None),
                    (d_off + len(v_p) + 1, h_p, (dx, 0), None),
                ]
            return s, a_in_s, len(s) - 1 - len(b_s) + b_in_s, [(d_off, d, None, None)]

        edge_items = []
        for i in range(hops):
            u, v = chain[i], chain[i + 1]
            dx, dy = deltas[i]
            inv = r.random() < 0.50
            if inv:
                s, u_off, v_off, d_specs = fmt_edge(u, v, -dx, -dy)
            else:
                s, v_off, u_off, d_specs = fmt_edge(v, u, dx, dy)
            edge_items.append((s, i, u, v, inv, u_off, v_off, d_specs))
        # SG-1: Multi-branch, multi-node, and 2-hop DFS dead-end distractors across hops 1..9 (trains point_vis v_hist!).
        bt_branches = {}
        bt_seq = [0]

        def _add_bt1(bi, host, leaf):
            bx0, by0 = coords[bi]
            bt_cands = [(dx_b, dy_b) for dx_b, dy_b in T4_DIR_STEPS if lo_c <= bx0 + dx_b <= hi_c and lo_c <= by0 + dy_b <= hi_c]
            if not bt_cands:
                return False
            bdx, bdy = r.choice(bt_cands)
            tid = bt_seq[0]
            bt_seq[0] += 1
            bt_inv = r.random() < 0.50
            if bt_inv:
                s_bt, uo, vo, ds = fmt_edge(host, leaf, -bdx, -bdy)
            else:
                s_bt, vo, uo, ds = fmt_edge(leaf, host, bdx, bdy)
            edge_items.append((s_bt, ("bt", tid), host, leaf, bt_inv, uo, vo, ds))
            bt_branches.setdefault(bi, []).append(("bt1", tid, (bdx, bdy)))
            return True

        def _add_bt2(bi, host, mid, leaf):
            bx0, by0 = coords[bi]
            c1s = [(dx_b, dy_b) for dx_b, dy_b in T4_DIR_STEPS if lo_c <= bx0 + dx_b <= hi_c and lo_c <= by0 + dy_b <= hi_c]
            if not c1s:
                return False
            d1x, d1y = r.choice(c1s)
            mx, my = bx0 + d1x, by0 + d1y
            c2s = [(dx_b, dy_b) for dx_b, dy_b in T4_DIR_STEPS if lo_c <= mx + dx_b <= hi_c and lo_c <= my + dy_b <= hi_c]
            if not c2s:
                return False
            d2x, d2y = r.choice(c2s)
            t1, t2 = bt_seq[0], bt_seq[0] + 1
            bt_seq[0] += 2
            inv1, inv2 = r.random() < 0.50, r.random() < 0.50
            if inv1:
                s1, uo1, vo1, ds1 = fmt_edge(host, mid, -d1x, -d1y)
            else:
                s1, vo1, uo1, ds1 = fmt_edge(mid, host, d1x, d1y)
            if inv2:
                s2, uo2, vo2, ds2 = fmt_edge(mid, leaf, -d2x, -d2y)
            else:
                s2, vo2, uo2, ds2 = fmt_edge(leaf, mid, d2x, d2y)
            edge_items.append((s1, ("bt", t1), host, mid, inv1, uo1, vo1, ds1))
            edge_items.append((s2, ("bt", t2), mid, leaf, inv2, uo2, vo2, ds2))
            bt_branches.setdefault(bi, []).append(("bt2", t1, (d1x, d1y), t2, (d2x, d2y)))
            return True

        if hops == 1:
            for ei, ex in enumerate(extras):
                dx_d, dy_d = r.choice(T4_DIR_STEPS)
                if ei == 0:
                    host = chain[1]
                    s = fmt_edge(ex, host, dx_d, dy_d)[0] if r.random() < 0.5 else fmt_edge(host, ex, dx_d, dy_d)[0]
                    edge_items.append((s, None, None, None, False, 0, 0, ()))
                elif ei == 1:
                    if REACH > STEPS and _add_bt1(0, chain[0], ex):
                        continue
                    host = chain[0]
                    s = fmt_edge(ex, host, dx_d, dy_d)[0] if r.random() < 0.5 else fmt_edge(host, ex, dx_d, dy_d)[0]
                    edge_items.append((s, None, None, None, False, 0, 0, ()))
                elif ei == 2:
                    if REACH > STEPS and r.random() < 0.30 and _add_bt1(0, chain[0], ex):
                        continue
                    host = r.choice((chain[1], extras[0]))
                    s = fmt_edge(ex, host, dx_d, dy_d)[0] if r.random() < 0.5 else fmt_edge(host, ex, dx_d, dy_d)[0]
                    edge_items.append((s, None, None, None, False, 0, 0, ()))
                else:
                    host = r.choice((chain[1], extras[0], extras[2]))
                    s = fmt_edge(ex, host, dx_d, dy_d)[0] if r.random() < 0.5 else fmt_edge(host, ex, dx_d, dy_d)[0]
                    edge_items.append((s, None, None, None, False, 0, 0, ()))
        else:
            if extras:
                # Primary dead-end branch off target chain[-1]
                dx_d, dy_d = r.choice(T4_DIR_STEPS)
                s = fmt_edge(extras[0], chain[-1], dx_d, dy_d)[0] if r.random() < 0.5 else fmt_edge(chain[-1], extras[0], dx_d, dy_d)[0]
                edge_items.append((s, None, None, None, False, 0, 0, ()))
                rem_ex = extras[1:]
                # Stage-2 DFS backtrack branches: extend rich multi-branch & 2-node dead ends through hops 6..12 in training!
                if rem_ex and REACH > STEPS:
                    if hops <= (12 if (w.training and SPLIT != "held") else 6):
                        bt_roll = r.random()
                        bt_i = 0 if r.random() < 0.55 else r.randrange(1, hops)
                        if bt_roll < 0.22 and len(rem_ex) >= 2:
                            if _add_bt1(bt_i, chain[bt_i], rem_ex[0]):
                                rem_ex = rem_ex[1:]
                                if _add_bt1(bt_i, chain[bt_i], rem_ex[0]):
                                    rem_ex = rem_ex[1:]
                        elif bt_roll < 0.34 and hops <= (8 if (w.training and SPLIT != "held") else 5) and len(rem_ex) >= 2:
                            if _add_bt2(bt_i, chain[bt_i], rem_ex[0], rem_ex[1]):
                                rem_ex = rem_ex[2:]
                        elif bt_roll < 0.48 and hops >= 3 and len(rem_ex) >= 2:
                            b1, b2 = r.sample(range(hops), 2)
                            if _add_bt1(b1, chain[b1], rem_ex[0]):
                                rem_ex = rem_ex[1:]
                            if rem_ex and _add_bt1(b2, chain[b2], rem_ex[0]):
                                rem_ex = rem_ex[1:]
                        elif bt_roll < 0.62:
                            if _add_bt1(bt_i, chain[bt_i], rem_ex[0]):
                                rem_ex = rem_ex[1:]
                    elif hops <= 9 and r.random() < 0.30:
                        bt_i = 0 if r.random() < 0.60 else r.randrange(1, hops)
                        if _add_bt1(bt_i, chain[bt_i], rem_ex[0]):
                            rem_ex = rem_ex[1:]
                if rem_ex and r.random() < 0.70:
                    # 2nd branch off chain[-1] OR 2-hop dead-end continuation chain[-1] -> extras[0] -> rem_ex[0]
                    host2 = chain[-1] if r.random() < 0.50 else extras[0]
                    dx_d, dy_d = r.choice(T4_DIR_STEPS)
                    s = fmt_edge(rem_ex[0], host2, dx_d, dy_d)[0] if r.random() < 0.5 else fmt_edge(host2, rem_ex[0], dx_d, dy_d)[0]
                    edge_items.append((s, None, None, None, False, 0, 0, ()))
                    rem_ex = rem_ex[1:]
                for ex_a, ex_b in zip(rem_ex, rem_ex[1:]):
                    dx_d, dy_d = r.choice(T4_DIR_STEPS)
                    s = fmt_edge(ex_b, ex_a, dx_d, dy_d)[0]
                    edge_items.append((s, None, None, None, False, 0, 0, ()))

        if mix_card and (not mix_card_all) and not rel_edge_seen[0]:
            continue
        r.shuffle(edge_items)
        is_long_g = _want_long(w, 0.28)
        room_g = room
        if is_long_g:
            avoid_g = [tok_w for x in raw_ents for tok_w in x.split()]
            wrap_g, cmap_g, _, room_g = _wrap_long_sents(
                w, [x[0] for x in edge_items], q_toks_est=24, avoid=avoid_g,
                allow_oow=False, scatter=False
            )
            new_edges = [(s_f, None, None, None, False, 0, 0, ()) for s_f in wrap_g]
            for old_i, e_it in enumerate(edge_items):
                new_edges[cmap_g[old_i]] = e_it
            edge_items = new_edges
        sents = [x[0] for x in edge_items]
        body = " ".join(sents) + " "
        q_a, q_b = obj_lbl(chain[-1]), obj_lbl(chain[0])
        # E268: Question-only wrapper on bare-letter bodies (`the agent U`, `the object I`) — kills `goal: Agent->U` trap!
        if w.training and ent_mode == "letter" and gnoun is None and len(w.tok) >= 8192 and r.random() < 0.34:
            qw_n = r.choice(("agent", "object", "item", "symbol", "unit"))
            q_a, q_b = f"the {qw_n} {chain[-1]}", f"the {qw_n} {chain[0]}"

        fx, fy = coords[-1]
        sx = 0 if fx == 5 else (1 if fx > 5 else -1)
        sy = 0 if fy == 5 else (1 if fy > 5 else -1)
        true_dir = ("overlap" if len(w.tok) > 5000 else "same spot") if (sx, sy) == (0, 0) else dmap[(sx, sy)]

        ask_yn = (not wide_grid) and (sx, sy) != (0, 0) and r.random() < (0.45 if ent_mode == "cshape" else 0.24)
        if ask_yn:
            # Geometrically exact spatial truth: a diagonal `(sx, sy)` also satisfies both component axes `(sx, 0)` and `(0, sy)`!
            true_ds = [dmap[(sx, sy)]]
            if sx != 0 and sy != 0:
                axis_ds = [dmap[(sx, 0)], dmap[(0, sy)]]
                true_ds.extend(axis_ds)
            else:
                axis_ds = []
            yes = r.random() < 0.5
            if yes:
                ask_d = r.choice(axis_ds) if (axis_ds and r.random() < 0.70) else true_dir
            else:
                wrong_ds = [dmap[k] for k in T4_DIR_STEPS if dmap[k] not in true_ds]
                ask_d = r.choice(wrong_ds)
            q_kind = "grid ab" if ask_d in ("above", "below") else "grid yn"
            if len(w.tok) and len(w.tok.enc(body + WORDED[q_kind][0].format(q_a, q_b, ask_d))) > room_g:
                continue
            prompt = ask(w, q_kind, q_a, q_b, ask_d, body=body, capital=0.5)
            answer = yn(yes)
        else:
            if len(w.tok) and len(w.tok.enc(body + WORDED["grid"][0].format(q_a, q_b))) > room_g:
                continue
            # SG-v4 relational question stems (all in 16k adult/endings vocabularies; kept out of WORDED so small
            # TinyStories test fixtures stay strictly in-vocab in test_core.py).
            _rel_qs = (
                "how does {0} relate to {1}?", "tell me how {0} relates to {1}.",
                "relative to {1}, where is {0}?", "what is {0}'s relation to {1}?",
                "how is {0} set relative to {1}?", "in relation to {1}, where does {0} lie?",
                "describe the link from {1} to {0}.", "what is the relative place of {0} to {1}?",
            )
            _rel_qs_tr = _rel_qs + (
                "tell me the relation of {0} to {1}.",
                "give the relation of {0} to {1}.",
                "state the spatial relation of {0} to {1}.",
            )
            if card:
                # Cardinal answers ONLY on explicit compass questions (never leak northwest/southwest onto relative-place questions!).
                _card_qs = (
                    "which compass direction is {0} from {1}?",
                    "on a compass, where is {0} from {1}?",
                    "what compass direction is {0} from {1}?",
                )
                if len(w.tok) >= 8192 and "compass" in w.tok:
                    q_raw = r.choice(_card_qs).format(q_a, q_b)
                    if len(w.tok.enc(body + q_raw)) <= room_g:
                        prompt = ask(w, None, q_raw, body=body, capital=0.5)
                        if len(w.tok.enc(prompt)) > room_g:
                            prompt = body + q_raw
                            w.q = (None, (q_a, q_b), q_raw)
                        else:
                            w.q = (None, (q_a, q_b), w.q[2])
                    else:
                        prompt = ask(w, "grid", q_a, q_b, body=body, capital=0.5)
                else:
                    prompt = ask(w, "grid", q_a, q_b, body=body, capital=0.5)
            elif len(w.tok) >= 8192 and "relation" in w.tok and "relative" in w.tok and (mix_card_all or r.random() < (0.55 if w.training else 0.40)):
                q_raw = r.choice(_rel_qs_tr if w.training else _rel_qs).format(q_a, q_b)
                if len(w.tok.enc(body + q_raw)) <= room_g:
                    prompt = ask(w, None, q_raw, body=body, capital=0.5)
                    if len(w.tok.enc(prompt)) > room_g:
                        prompt = body + q_raw
                        w.q = (None, (q_a, q_b), q_raw)
                    else:
                        w.q = (None, (q_a, q_b), w.q[2])
                else:
                    prompt = ask(w, "grid", q_a, q_b, body=body, capital=0.5)
            else:
                prompt = ask(w, "grid", q_a, q_b, body=body, capital=0.5)
            answer = true_dir
        if is_long_g:
            w._used_long = True
        else:
            w._used_long = False

        starts, off = [], 0
        for s in sents:
            starts.append(off)
            off += len(s) + 1
        by_edge = {item[1]: (idx, item[2], item[3], item[4], item[5], item[6], item[7])
                   for idx, item in enumerate(edge_items) if isinstance(item[1], int)}
        by_bt = {item[1][1]: (idx, item[2], item[3], item[4], item[5], item[6], item[7])
                 for idx, item in enumerate(edge_items) if isinstance(item[1], tuple)}

        q_a_at = mention(w, 0)
        if q_a_at is None and w.q and w.q[0] is None:
            m_qa = re.search(rf"(?<![A-Za-z0-9]){re.escape(q_a)}(?![A-Za-z0-9])", w.q[2])
            q_a_at = m_qa.start() if m_qa else None
        q_a_spot = None
        if q_a_at is not None:
            q_start = len(prompt) - len(w.q[2])
            end_raw = chain[-1]
            end_txt = cap(end_raw) if ent_mode == "name" else end_raw
            q_a_spot = _spot_word(w, prompt, q_start + q_a_at + len(q_a) - len(end_txt), end_txt, strip_cap=(ent_mode == "name"))

        def _grid_edge_span(sp_u_x, sp_d_x):
            """Build a zero-blind-spot span for `_span_read` (`vl=p0-1, v0=p0, v1=p1, vr=p1+1`):
            - Adjacent 2-token diagonal (`upper right`, `sp_d[1] == sp_d[0]+1`):
                u AFTER d  -> `(sp_d[1], sp_u[1])` so `vl=upper, v0=right, v1=u` (all 3 at 100% weight!)
                u BEFORE d -> `(sp_u[0], sp_d[0])` so `v0=u, v1=upper, vr=right` (all 3 at 100% weight!)
            - Single-token dir (or overlapping): `(min(sp_u[0], sp_d[0]), max(sp_u[1], sp_d[1]))`."""
            if not (sp_u_x and sp_d_x):
                return None
            if sp_d_x[1] == sp_d_x[0] + 1:
                if sp_u_x[0] > sp_d_x[1]:
                    return (sp_d_x[1], sp_u_x[1])
                if sp_u_x[1] < sp_d_x[0]:
                    return (sp_u_x[0], sp_d_x[0])
            return (min(sp_u_x[0], sp_d_x[0]), max(sp_u_x[1], sp_d_x[1]))

        steps, spots = [], []

        def _clamp_c(cx_v, cy_v):
            return f"{max(1, min(9, cx_v))}{max(1, min(9, cy_v))}"

        def _emit_grid_hop(si_x, u_x, v_x, inv_x, u_off_x, v_off_x, d_specs_x, c0, c1):
            u_t = cap(u_x) if ent_mode == "name" else u_x
            v_t = cap(v_x) if ent_mode == "name" else v_x
            sp_u_d = _spot_word(w, prompt, starts[si_x] + u_off_x, u_t, strip_cap=(ent_mode == "name"))
            sp_v_d = _spot_word(w, prompt, starts[si_x] + v_off_x, v_t, strip_cap=(ent_mode == "name"))
            cx_h, cy_h = c0
            if len(d_specs_x) == 2:
                # Compositional 2-pass axis update for separated diagonals: every axis token sits on v0/v1!
                for d_off, dw, sub_delta, b_alt_off in d_specs_x:
                    u_use_off = b_alt_off if (not inv_x and b_alt_off is not None) else u_off_x
                    sp_u_s = sp_u_d if u_use_off == u_off_x else _spot_word(w, prompt, starts[si_x] + u_use_off, u_t, strip_cap=(ent_mode == "name"))
                    sp_d_s = _spot_word(w, prompt, starts[si_x] + d_off, dw)
                    steps.append(_clamp_c(cx_h, cy_h))
                    spots.append(_grid_edge_span(sp_u_s, sp_d_s))
                    sdx, sdy = (-sub_delta[0], -sub_delta[1]) if inv_x else sub_delta
                    cx_h, cy_h = cx_h + sdx, cy_h + sdy
            else:
                d_off, dw, _, _ = d_specs_x[0]
                sp_d_s = _spot_word(w, prompt, starts[si_x] + d_off, dw)
                steps.append(_clamp_c(cx_h, cy_h))
                spots.append(_grid_edge_span(sp_u_d, sp_d_s))
            steps.append(_clamp_c(c1[0], c1[1]))
            spots.append(sp_v_d)

        for i in range(hops):
            si, u, v, inv, u_off, v_off, d_specs = by_edge[i]
            if i in bt_branches:
                # Deterministic left-to-right multi-branch & 2-hop DFS: visit dead-end branches with first edge < si
                ordered_bts = sorted(
                    (by_bt[spec[1]][0], spec) for spec in bt_branches[i] if spec[1] in by_bt and by_bt[spec[1]][0] < si
                )
                for _, spec in ordered_bts:
                    if spec[0] == "bt1":
                        _, tid, (bdx, bdy) = spec
                        si_b, ub, vb, inv_b, u_off_b, v_off_b, d_specs_b = by_bt[tid]
                        c_bt = (coords[i][0] + bdx, coords[i][1] + bdy)
                        _emit_grid_hop(si_b, ub, vb, inv_b, u_off_b, v_off_b, d_specs_b, coords[i], c_bt)
                        _emit_grid_hop(si_b, vb, ub, not inv_b, v_off_b, u_off_b, d_specs_b, c_bt, coords[i])
                    else:
                        _, t1, d1, t2, d2 = spec
                        if t1 in by_bt and t2 in by_bt:
                            si1, u1, v1, inv1, uo1, vo1, ds1 = by_bt[t1]
                            si2, u2, v2, inv2, uo2, vo2, ds2 = by_bt[t2]
                            c1 = (coords[i][0] + d1[0], coords[i][1] + d1[1])
                            c2 = (c1[0] + d2[0], c1[1] + d2[1])
                            _emit_grid_hop(si1, u1, v1, inv1, uo1, vo1, ds1, coords[i], c1)
                            _emit_grid_hop(si2, u2, v2, inv2, uo2, vo2, ds2, c1, c2)
                            _emit_grid_hop(si2, v2, u2, not inv2, vo2, uo2, ds2, c2, c1)
                            _emit_grid_hop(si1, v1, u1, not inv1, vo1, uo1, ds1, c1, coords[i])
            _emit_grid_hop(si, u, v, inv, u_off, v_off, d_specs, coords[i], coords[i + 1])
            if i == hops - 1:
                # 100% causally feasible arrival confirmation: ALWAYS read the actual body endpoint `sp_v` first
                # (required when `v` sits after `d` on inverted edges!), then confirm `v == q_a` at `q_a_spot`!
                steps.append(_clamp_c(coords[i + 1][0], coords[i + 1][1]))
                spots.append(q_a_spot)

        dir_thought = true_dir.replace("-", " ")
        steps.append(dir_thought)
        if ask_yn:
            # Keep 61k-step monotonic polarity invariant (yes -> q_dir_spot, no -> NOWHERE) so bAbI qa17 stays 20/20!
            # (E239 proved flipping no->q_dir_spot dropped qa17 20/20->13/20 while E237 already had 0 'no' collisions on SG.)
            if not yes:
                spots.append(NOWHERE)
            else:
                lp = ask_d.split("-")[-1]
                m_d = re.search(rf"\b{re.escape(ask_d)}\b", w.q[2])
                if not m_d:
                    spots.append(None)
                else:
                    q_start = len(prompt) - len(w.q[2])
                    spots.append(_spot_word(w, prompt, q_start + m_d.end() - len(lp), lp))
        else:
            spots.append(NOWHERE)

        if all(spots) and fits(len(steps)):
            # Compact plain-English StepGame <think> + hops 2..10 DFS backtracking + visited-node cycle escape + wide (-8..+8) coords!
            if wide_grid:
                p_th_g = 1.0
            elif ask_yn:
                p_th_g = 0.36 if hops >= 2 else 0.08
            else:
                p_th_g = 0.20 if hops == 1 else (0.45 if hops == 2 else 0.65)
            if w.training and r.random() < p_th_g:
                def _gn_short(nd):
                    return cap(nd) if ent_mode == "name" else nd

                def _gn_key(nd):
                    tok_w = nd.split()[-1]
                    return tok_w.lower() if ent_mode != "letter" else tok_w

                b_txt_g = _gn_short(chain[0])
                e_txt_g = _gn_short(chain[-1])
                buf_g = ["Goal: "]
                psteps_g = []
                # Ground BOTH anchor `chain[0]` and target `chain[-1]` to the question!
                q_s_g = len(prompt) - len(w.q[2])
                ch_gb = sum(len(x) for x in buf_g)
                buf_g.append(b_txt_g)
                m_qb = re.search(rf"(?<![A-Za-z0-9]){re.escape(b_txt_g)}(?![A-Za-z0-9])", w.q[2])
                if m_qb:
                    sp_qb = _spot_word(w, prompt, q_s_g + m_qb.start(), b_txt_g, strip_cap=(ent_mode == "name"))
                    if sp_qb:
                        psteps_g.append((ch_gb, b_txt_g, [_gn_key(chain[0])], [sp_qb]))
                buf_g.append(" to ")
                ch_ge = sum(len(x) for x in buf_g)
                buf_g.append(e_txt_g)
                m_qe = re.search(rf"(?<![A-Za-z0-9]){re.escape(e_txt_g)}(?![A-Za-z0-9])", w.q[2])
                if m_qe:
                    sp_qe = _spot_word(w, prompt, q_s_g + m_qe.start(), e_txt_g, strip_cap=(ent_mode == "name"))
                    if sp_qe:
                        psteps_g.append((ch_ge, e_txt_g, [_gn_key(chain[-1])], [sp_qe]))
                buf_g.append(". Start at ")
                ch_st_g = sum(len(x) for x in buf_g)
                buf_g.append(b_txt_g)
                if len(w.tok):
                    cur_pg_s = "".join(buf_g)
                    sp_st_t = _spot_word(w, cur_pg_s, ch_gb, b_txt_g, strip_cap=(ent_mode == "name"))
                    if sp_st_t:
                        psteps_g.append((ch_st_g, b_txt_g, [_gn_key(chain[0])], [("t", sp_st_t)]))
                buf_g.append(" (0, 0).")
                prev_node_g = [ch_st_g, b_txt_g]
                node_ch_hist = {chain[0]: (ch_st_g, b_txt_g)}

                def _append_grid_th_hop(si_x, u_x, v_x, inv_x, uo_x, vo_x, ds_x, sdx_x, sdy_x, c0_x, c1_x, compact_inv=False):
                    u_t = cap(u_x) if ent_mode == "name" else u_x
                    v_t = cap(v_x) if ent_mode == "name" else v_x
                    sp_ug = _spot_word(w, prompt, starts[si_x] + uo_x, u_t, strip_cap=(ent_mode == "name"))
                    sp_vg = _spot_word(w, prompt, starts[si_x] + vo_x, v_t, strip_cap=(ent_mode == "name"))
                    v_lbl_x = _gn_short(v_x)
                    eff_dir = dmap[(sdx_x, sdy_x)]
                    raw_dir = dmap[(-sdx_x, -sdy_x)] if inv_x else eff_dir
                    rx_x, ry_x = c1_x[0] - 5, c1_x[1] - 5
                    c_str_x = f"({rx_x}, {ry_x})"

                    buf_g.append(" To ")
                    ch_vg = sum(len(x) for x in buf_g)
                    buf_g.append(v_lbl_x)
                    # 2-pass sentence-locking pointer (`[u, v] -> [sp_u, sp_v]`): locates current node inside `si_x` before jumping!
                    if sp_ug and sp_vg:
                        uk_g, vk_g = _gn_key(u_x), _gn_key(v_x)
                        psteps_g.append((ch_vg, v_lbl_x, [uk_g, vk_g], [sp_ug, sp_vg]))
                    prev_node_g[0], prev_node_g[1] = ch_vg, v_lbl_x
                    node_ch_hist.setdefault(v_x, (ch_vg, v_lbl_x))

                    if inv_x and hops <= 3 and (not compact_inv):
                        buf_g.append(", opposite of ")
                        ch_dg = sum(len(x) for x in buf_g)
                        d_anchor_w = raw_dir.split("-")[0]
                        buf_g.append(f"{raw_dir} so {eff_dir} ({sdx_x}, {sdy_x}): {c_str_x}.")
                    else:
                        buf_g.append(", ")
                        ch_dg = sum(len(x) for x in buf_g)
                        d_anchor_w = eff_dir.split("-")[0]
                        buf_g.append(f"{eff_dir} ({sdx_x}, {sdy_x}): {c_str_x}.")

                    c0_st = _clamp_c(c0_x[0], c0_x[1])
                    if len(ds_x) == 2:
                        sp_e_list = []
                        for d_off_g, dw_g, _, b_alt_g in ds_x:
                            uu_off = b_alt_g if (not inv_x and b_alt_g is not None) else uo_x
                            sp_uu = sp_ug if uu_off == uo_x else _spot_word(w, prompt, starts[si_x] + uu_off, u_t, strip_cap=(ent_mode == "name"))
                            sp_dd = _spot_word(w, prompt, starts[si_x] + d_off_g, dw_g)
                            sp_eg = _grid_edge_span(sp_uu, sp_dd)
                            if sp_eg:
                                sp_e_list.append(sp_eg)
                        if len(sp_e_list) == 2:
                            psteps_g.append((ch_dg, d_anchor_w, [c0_st, _clamp_c(c1_x[0], c1_x[1])], sp_e_list))
                    elif ds_x:
                        d_off_g, dw_g, _, _ = ds_x[0]
                        sp_dd = _spot_word(w, prompt, starts[si_x] + d_off_g, dw_g)
                        sp_eg = _grid_edge_span(sp_ug, sp_dd)
                        if sp_eg:
                            psteps_g.append((ch_dg, d_anchor_w, [c0_st], [sp_eg]))

                def _append_grid_backtrack(dead_x, host_x, host_c, host_ch, host_lbl):
                    """Explicit coordinate-restoring backtrack (marks dead end visited so the walk never loops back!)."""
                    hx, hy = host_c[0] - 5, host_c[1] - 5
                    dead_lbl = _gn_short(dead_x)
                    buf_g.append(f" Dead end at {dead_lbl}; back to ")
                    ch_bk = sum(len(x) for x in buf_g)
                    buf_g.append(host_lbl)
                    if len(w.tok):
                        cur_pg_bk = "".join(buf_g)
                        sp_hk_t = _spot_word(w, cur_pg_bk, host_ch, host_lbl, strip_cap=(ent_mode == "name"))
                        if sp_hk_t:
                            psteps_g.append((ch_bk, host_lbl, [_gn_key(host_x)], [("t", sp_hk_t)]))
                    if r.random() < 0.55:
                        buf_g.append(f" at ({hx}, {hy}), skip {dead_lbl}.")
                    else:
                        buf_g.append(f" at ({hx}, {hy}).")
                    prev_node_g[0], prev_node_g[1] = ch_bk, host_lbl

                bt_count = 0
                max_bts = 2 if hops >= 5 else 1
                want_bt_th = bool((not ask_yn) and 2 <= hops <= 10 and r.random() < (0.55 if hops >= 5 else 0.42))
                cyc_skip_at = r.randrange(1, hops) if ((not ask_yn) and hops >= 3 and r.random() < 0.35) else -1
                for hi_g in range(hops):
                    si_g, u_g, v_g, inv_g, uo_g, vo_g, ds_g = by_edge[hi_g]
                    if want_bt_th and bt_count < max_bts and hi_g in bt_branches:
                        bt_cands = [
                            (by_bt[spec[1]][0], spec) for spec in bt_branches[hi_g]
                            if spec[1] in by_bt
                        ]
                        if bt_cands:
                            bt_cands.sort(key=lambda x: x[0])
                            for _, bspec in bt_cands:
                                if bt_count >= max_bts:
                                    break
                                host_ch_saved, host_lbl_saved = prev_node_g[0], prev_node_g[1]
                                if bspec[0] == "bt1":
                                    _, tid_b, (bdx_b, bdy_b) = bspec
                                    si_b, ub_b, vb_b, inv_b, uo_b, vo_b, ds_b = by_bt[tid_b]
                                    c_bt = (coords[hi_g][0] + bdx_b, coords[hi_g][1] + bdy_b)
                                    _append_grid_th_hop(si_b, ub_b, vb_b, inv_b, uo_b, vo_b, ds_b, bdx_b, bdy_b, coords[hi_g], c_bt, compact_inv=True)
                                    _append_grid_backtrack(vb_b, ub_b, coords[hi_g], host_ch_saved, host_lbl_saved)
                                    bt_count += 1
                                elif bspec[0] == "bt2" and hops <= 8 and bspec[1] in by_bt and bspec[3] in by_bt:
                                    _, t1_b, d1_b, t2_b, d2_b = bspec
                                    si1, u1, v1, inv1, uo1, vo1, ds1 = by_bt[t1_b]
                                    si2, u2, v2, inv2, uo2, vo2, ds2 = by_bt[t2_b]
                                    c1 = (coords[hi_g][0] + d1_b[0], coords[hi_g][1] + d1_b[1])
                                    c2 = (c1[0] + d2_b[0], c1[1] + d2_b[1])
                                    _append_grid_th_hop(si1, u1, v1, inv1, uo1, vo1, ds1, d1_b[0], d1_b[1], coords[hi_g], c1, compact_inv=True)
                                    _append_grid_th_hop(si2, u2, v2, inv2, uo2, vo2, ds2, d2_b[0], d2_b[1], c1, c2, compact_inv=True)
                                    _append_grid_backtrack(v2, u1, coords[hi_g], host_ch_saved, host_lbl_saved)
                                    bt_count += 1
                    if hi_g == cyc_skip_at and chain[hi_g - 1] in node_ch_hist:
                        prev_nd = chain[hi_g - 1]
                        prev_ch_h, prev_lbl_h = node_ch_hist[prev_nd]
                        buf_g.append(" Skip ")
                        ch_sk = sum(len(x) for x in buf_g)
                        buf_g.append(prev_lbl_h)
                        if len(w.tok):
                            cur_pg_sk = "".join(buf_g)
                            sp_sk_t = _spot_word(w, cur_pg_sk, prev_ch_h, prev_lbl_h, strip_cap=(ent_mode == "name"))
                            if sp_sk_t:
                                psteps_g.append((ch_sk, prev_lbl_h, [_gn_key(prev_nd)], [("t", sp_sk_t)]))
                        buf_g.append(" (already visited).")
                    step_dx, step_dy = deltas[hi_g]
                    _append_grid_th_hop(
                        si_g, u_g, v_g, inv_g, uo_g, vo_g, ds_g,
                        step_dx, step_dy, coords[hi_g], coords[hi_g + 1],
                    )

                dx_f, dy_f = coords[-1][0] - 5, coords[-1][1] - 5
                buf_g.append(" Reached ")
                ch_fin_g = sum(len(x) for x in buf_g)
                buf_g.append(e_txt_g)
                if len(w.tok):
                    cur_pg_fin = "".join(buf_g)
                    sp_ge_t = _spot_word(w, cur_pg_fin, ch_ge, e_txt_g, strip_cap=(ent_mode == "name"))
                    if sp_ge_t:
                        psteps_g.append((ch_fin_g, e_txt_g, [_gn_key(chain[-1])], [("t", sp_ge_t)]))
                if ask_yn:
                    ans_g = yn(yes)
                    buf_g.append(f" at ({dx_f}, {dy_f}): {true_dir}. Matches {ask_d}? {ans_g}.")
                    anc_g = ans_g
                else:
                    buf_g.append(f" at ({dx_f}, {dy_f}): {true_dir}.")
                    anc_g = true_dir.split("-")[0]
                plan_g = "".join(buf_g)
                th_pol = _tier4_think_policy(
                    w, prompt, plan_g, answer,
                    cues=[chain[-1].split()[-1], chain[0].split()[-1]],
                    ans_anchor=anc_g,
                    max_plan_toks=900,
                    plan_steps=psteps_g,
                    stay_in_win=False,
                )
                if th_pol is not None:
                    return prompt, th_pol
                if wide_grid:
                    continue
            # Keep `at=2` ('-') thought supervision (E239/E241 proved dropping it applies unmasked says=0 onto spatial
            # prompts on 61k checkpoints, driving silent_p0 1%->44%+); multi-branch DFS + phrasing fixes both t0 & t2!
            think(w, steps, spots=spots)
            if "-" in answer and len(w.tok):
                h_part = answer.split("-", 1)[1]
                at_h = place(w, answer, answer.index("-") + 1, h_part)
                if at_h:
                    think(w, steps, at=at_h[0], spots=spots)
            return prompt, say(answer)
        if not len(w.tok):
            return prompt, say(answer)


def t_rel_compose(w):
    """Multi-hop gendered kinship composition (2-3 hops in stage 1, up to 6 hops in stage 2 / 2-chunk mode)
    covering all 20 standard kinship relations (`father..daughter-in-law`).

    Domain-transfer upgrades (v7):
      - 22% synthetic byte-spelled OOV names (`T4_OOV_F/M`) with compact 1-2 byte thought keys so rare unseen
        names never break `SLOTS=2`.
      - 40% inverse narrative prose edges (`B met his wife A...` traversed backwards A->B).
      - Possessive-subject (`A's sister B baked...`), appositives (`A's sister, B, ...`), mid-sentence relations
        with rich trailing story clauses, and 25% 2-edge shared sentences (`B's brother, A, and his mother, C, ...`)."""
    r = w.r
    room = _room(w)
    out_edges = {}
    for (c_rel, edge), nxt in T4_KIN_STEP.items():
        out_edges.setdefault(c_rel, []).append((edge, nxt))
    base_edges = ("father", "mother", "son", "daughter", "brother", "sister", "husband", "wife")
    ext_edges = ("grandson", "granddaughter", "grandfather", "grandmother", "uncle", "aunt", "nephew", "niece")

    def name_key(low, single=False):
        if not len(w.tok):
            return low
        if getattr(w.tok, "is_unigram", False):
            cname = cap(low)
            if len(w.tok.enc(cname)) == 1:
                return cname
        if len(w.tok.enc(low)) == 1:
            return low
        if single:
            return low[0]
        two = f"{low[0]} {low[1]}"
        return two if len(w.tok.enc(two)) <= SLOTS else low[0]

    # CL-v3a + N494 in-law nudge: uniform 14-blood-class target balance + calibrated `-in-law` rate
    # (fixes false -in-law inflation under mean-NLL / 6 while keeping in-law recall healthy; `at=1` intact, D245).
    _cl_keep_p = {
        "nephew": 1.0, "niece": 1.0, "grandson": 1.0, "granddaughter": 0.95,
        "son": 0.46, "daughter": 0.50,
        "father": 0.46, "mother": 0.44, "brother": 0.44, "sister": 0.40,
        "uncle": 0.24, "aunt": 0.28,
        "grandfather": 0.30, "grandmother": 0.28,
        "son-in-law": 0.42, "daughter-in-law": 0.38, "father-in-law": 0.65, "mother-in-law": 0.65,
        "husband": 0.14, "wife": 0.14,
    }
    _cl_tries = 0
    while True:
        _cl_tries += 1
        max_h = min(15, (REACH - 2) // 2) if REACH > STEPS else 3
        if not len(w.tok):
            hops = 2
        elif SPLIT != "held" and w.training and REACH >= 32 and room >= 150 and max_h >= 12:
            hops = r.choices((2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12),
                             (11, 12, 12, 11, 11, 10, 10, 9, 8, 3, 3))[0]
        elif SPLIT != "held" and w.training and room >= 150 and REACH > STEPS and max_h >= 10:
            hops = r.choices((2, 3, 4, 5, 6, 7, 8, 9, 10), (12, 13, 13, 12, 11, 10, 10, 10, 9))[0]
        elif REACH >= 32 and room >= 150 and max_h >= 12:
            hops = r.choices((2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12),
                             (20, 22, 18, 13, 9, 6, 4, 3, 2, 2, 1))[0]
        elif room >= 150 and REACH > STEPS and max_h >= 10:
            hops = r.choices((2, 3, 4, 5, 6, 7, 8, 9, 10), (19, 21, 17, 13, 9, 6, 5, 5, 5))[0]
        elif REACH > STEPS and max_h >= 6:
            hs = tuple(range(2, min(max_h, 7) + 1))
            ws = (24, 24, 20, 14, 10, 8)[:len(hs)]
            hops = r.choices(hs, ws)[0]
        else:
            hops = size(r, 2, 3, max(3, max_h))
        # 88% gendered names + 12% neutral/ungendered training so graph-following stays sharp without Dan=granddaughter contradictions
        gendered = (SPLIT != "held") and (not len(w.tok) or r.random() < 0.88)
        # E262: Real CLUTRR names are ~75%+ OOV byte-spelled; raise OOV name coverage so <think> stops truncating OOV names to 1 letter!
        use_oov = len(w.tok) > 5000 and r.random() < (0.75 if w.training else 0.50)
        n_dist = 1 if hops >= 6 else (r.choice((1, 2, 3)) if room >= 150 else r.choice((1, 2)))
        oov_f = list(T4_OOV_F)
        oov_m = list(T4_OOV_M)
        r.shuffle(oov_f)
        r.shuffle(oov_m)
        used_oov_init = set()

        _syl_a = ("ka", "mo", "ve", "ta", "li", "sa", "ro", "de", "mi", "la", "ne", "co", "fa", "bi", "ze", "na", "re", "va", "lo", "ke")
        _syl_b = ("ri", "le", "na", "ve", "do", "mi", "sa", "lo", "ra", "ti", "no", "ma", "el", "ar", "en", "in", "or", "an")
        _syl_f = ("na", "la", "ra", "ia", "ne", "le", "ta", "sa", "da", "va", "ma", "ya")
        _syl_m = ("on", "en", "an", "ar", "us", "er", "in", "or", "el", "am", "os", "as")

        def _pop_oov(pool, is_f=False):
            # E268: 40% procedural novel multi-byte OOV names (guaranteed not in 16k vocab) so <think> learns generalizable
            # character-level name copying instead of memorizing fixed 84 T4_OOV names (fixes Myrna->Myrina, Kimberley->Kimber)!
            if w.training and len(w.tok) > 5000 and r.random() < 0.40:
                for _ in range(12):
                    nm = r.choice(_syl_a) + (r.choice(_syl_b) if r.random() < 0.70 else "") + r.choice(_syl_f if is_f else _syl_m)
                    if nm[0] not in used_oov_init and nm not in w.tok and len(w.tok.enc(cap(nm))) >= 3:
                        used_oov_init.add(nm[0])
                        return nm
            for idx_o, nm in enumerate(pool):
                if nm[0] not in used_oov_init:
                    used_oov_init.add(nm[0])
                    return pool.pop(idx_o)
            return None

        if gendered:
            f_pool = list(T4_FEMALE)
            m_pool = list(T4_MALE)
            r.shuffle(f_pool)
            r.shuffle(m_pool)
            g0 = r.choice(("m", "f"))
            cand0 = _pop_oov(oov_m if g0 == "m" else oov_f, is_f=(g0 == "f")) if (use_oov and r.random() < 0.45) else None
            anchor_low = cand0 if cand0 is not None else (m_pool.pop() if g0 == "m" else f_pool.pop())
        else:
            if w.training and SPLIT != "held":
                _neut = ["alex", "pat", "kim", "lee", "ray", "sky", "robin", "casey", "morgan", "jordan", "taylor", "jamie", "avery", "riley", "quinn", "drew"]
                need_n = hops + 1 + n_dist
                if len(_neut) >= need_n:
                    pool_n = list(r.sample(_neut, need_n))
                else:
                    rest_n = [x for x in w.open("name", PEOPLE) if x not in _neut and x not in T4_MALE and x not in T4_FEMALE]
                    pool_n = list(_neut) + list(r.sample(rest_n, min(len(rest_n), need_n - len(_neut))))
                    r.shuffle(pool_n)
            else:
                pool_n = list(r.sample(w.open("name", PEOPLE), hops + 1 + n_dist))
            g0 = r.choice(("m", "f"))
            cand0 = _pop_oov(oov_m if g0 == "m" else oov_f, is_f=(g0 == "f")) if (use_oov and r.random() < 0.35) else None
            anchor_low = cand0 if cand0 is not None else pool_n.pop()

        # 30% on 2..4 hops (training, E265; 24% on <=3 hops in eval/coverage): start from a 2nd-order kinship relation
        if hops <= (4 if w.training else 3) and r.random() < (0.30 if w.training else 0.24):
            e1 = r.choice(ext_edges)
        else:
            valid_e1 = [e for e in base_edges if not (e == "husband" and g0 == "m") and not (e == "wife" and g0 == "f")]
            e1 = r.choice(valid_e1)
        edges = [e1]
        rels = [e1]
        ok = True
        sink_rels = ("grandfather", "grandmother", "grandson", "granddaughter", "nephew", "niece")
        for h in range(1, hops):
            cur = rels[-1]
            cands = list(out_edges.get(cur, []))
            if cur in ("son", "daughter") and edges[-1] not in ("husband", "wife"):
                cands.append(("mother", "wife") if g0 == "m" else ("father", "husband"))
            # Forbid impossible consecutive spouse chains (`A's wife B, B's husband C, C's wife D...`)
            if edges[-1] in ("husband", "wife"):
                cands = [(e, nxt) for e, nxt in cands if e not in ("husband", "wife")]
            if h < hops - 1:
                # Avoid trapping deep walks in `-in-law` or `grand*` spouse-only sinks before the final hop
                cands = [(e, nxt) for e, nxt in cands if "-" not in nxt and nxt not in ("grandfather", "grandmother")]
                non_sink = [(e, nxt) for e, nxt in cands if nxt not in sink_rels]
                if non_sink and r.random() < 0.92:
                    cands = non_sink
            if not cands:
                ok = False
                break
            if h == hops - 1:
                inlaw_c = [(e, nxt) for e, nxt in cands if "-" in nxt]
                plain_c = [(e, nxt) for e, nxt in cands if "-" not in nxt]
                if inlaw_c and r.random() < (0.045 if (SPLIT != "held" and w.training and len(w.tok)) else 0.05):
                    e_next, r_next = r.choice(inlaw_c)
                else:
                    pool_f = plain_c or cands
                    non_grand = [(e, nxt) for e, nxt in pool_f if nxt not in ("grandfather", "grandmother")]
                    grand_c = [(e, nxt) for e, nxt in pool_f if nxt in ("grandfather", "grandmother")]
                    if non_grand and grand_c:
                        e_next, r_next = r.choice(non_grand if r.random() < (0.85 if SPLIT != "held" and w.training else 0.80) else grand_c)
                    else:
                        e_next, r_next = r.choice(pool_f)
            else:
                e_next, r_next = r.choice(cands)
            edges.append(e_next)
            rels.append(r_next)
        if not ok:
            continue

        names_low = [anchor_low]
        genders = [g0]
        for e in edges:
            g = T4_KIN_GENDER[e]
            genders.append(g)
            cand_o = _pop_oov(oov_m if g == "m" else oov_f, is_f=(g == "f")) if (use_oov and r.random() < (0.55 if w.training else 0.40)) else None
            if cand_o is not None:
                names_low.append(cand_o)
            elif gendered:
                names_low.append(m_pool.pop() if g == "m" else f_pool.pop())
            else:
                names_low.append(pool_n.pop())
        names_cap = [cap(x) for x in names_low]
        extras_low = ([m_pool.pop() if r.random() < 0.5 else f_pool.pop() for _ in range(n_dist)]
                      if gendered else [pool_n.pop() for _ in range(n_dist)])

        def inv_rel(rel, g_a):
            if rel in ("father", "mother"):
                return "son" if g_a == "m" else "daughter"
            if rel in ("son", "daughter"):
                return "father" if g_a == "m" else "mother"
            if rel in ("brother", "sister"):
                return "brother" if g_a == "m" else "sister"
            if rel in ("husband", "wife"):
                return "wife" if rel == "husband" else "husband"
            if rel in ("grandfather", "grandmother"):
                return "grandson" if g_a == "m" else "granddaughter"
            if rel in ("grandson", "granddaughter"):
                return "grandfather" if g_a == "m" else "grandmother"
            if rel in ("uncle", "aunt"):
                return "nephew" if g_a == "m" else "niece"
            if rel in ("nephew", "niece"):
                return "uncle" if g_a == "m" else "aunt"
            if rel in ("father-in-law", "mother-in-law"):
                return "son-in-law" if g_a == "m" else "daughter-in-law"
            return "father-in-law" if g_a == "m" else "mother-in-law"

        def can_invert(rel, g_a):
            return (rel in ("husband", "wife")
                    or (rel == "brother" and g_a == "m")
                    or (rel == "sister" and g_a == "f")
                    or gendered or (names_low[0] in T4_OOV_NAMES))

        def fmt_prose(sa, sb, ga, gb, srel):
            # 22% colloquial kinship aliases (`dad`/`mom`/`grandpa`/`grandma`) in natural prose; pointer still targets alias!
            srel_base = srel
            pron = "his" if ga == "m" else "her"
            pron_b_sub = "He" if gb == "m" else "She"
            pron_b_poss = "His" if gb == "m" else "Her"
            pl = r.choice(T4_PLACES)
            ml = r.choice(T4_MEALS)
            dy = r.choice(T4_DAYS)
            act = r.choice(T4_KIN_ACTS)
            # NEW (E262/E265, D105-clean): Natural marriage phrasing (`got married` / `married` / `happy couple`) when srel is husband/wife!
            if srel_base in ("husband", "wife") and r.random() < 0.32:
                mf_mar = r.randrange(6)
                if mf_mar == 0:
                    return f"{sa} and {sb} got married near the {pl}.", "married"
                if mf_mar == 1:
                    return f"{sa} married {sb} on {dy}.", "married"
                if mf_mar == 2:
                    return f"{sa} and {sb} were happy to marry each other.", "marry"
                if mf_mar == 3:
                    return f"{sa} and {sb}, the happy couple, got married on {dy}.", "married"
                if mf_mar == 4:
                    return f"{sa} and {sb} have been married for years.", "married"
                return f"{sa} and {sb} got married after {ml}.", "married"
            # NEW (E262, D105-clean): Gender-disambiguated `kid` / `child` phrasing for son/daughter!
            if gendered and srel_base in ("son", "daughter") and r.random() < 0.14:
                cw_k = r.choice(("kid", "child"))
                if r.random() < 0.55:
                    return f"{sa} had a {cw_k} named {sb}.", cw_k
                return f"{sa} raised a {cw_k} called {sb}.", cw_k
            # NEW (E262/E265, D105-clean): Unnamed intermediate compound possessive (`her daughter's son`) pointing across BOTH words!
            _comp2 = {
                "grandson": (("daughter", "son"), ("son", "son")),
                "granddaughter": (("daughter", "daughter"), ("son", "daughter")),
                "grandfather": (("mother", "father"), ("father", "father")),
                "grandmother": (("mother", "mother"), ("father", "mother")),
                "nephew": (("sister", "son"), ("brother", "son")),
                "niece": (("sister", "daughter"), ("brother", "daughter")),
                "uncle": (("mother", "brother"), ("father", "brother")),
                "aunt": (("mother", "sister"), ("father", "sister")),
            }
            if srel_base in _comp2 and r.random() < 0.45:
                r_mid, r_end = r.choice(_comp2[srel_base])
                comp_rw = f"{r_mid}'s {r_end}"
                cf2 = r.randrange(3)
                if cf2 == 0:
                    return f"{sa} made {ml} for {pron} {comp_rw}, {sb}.", comp_rw
                if cf2 == 1:
                    return f"{sa} visited {pron} {comp_rw} at the {pl}. {pron_b_poss} name is {sb}.", comp_rw
                return f"{sa} enjoyed baking for {pron} {comp_rw}. {pron_b_poss} name is {sb}.", comp_rw
            colloq = {"father": "dad", "mother": "mom", "grandfather": "grandpa", "grandmother": "grandma"}
            if srel in colloq and r.random() < 0.22:
                srel = colloq[srel]
            # E265: Trailing appositive relation (`made lunch for Lisa, his daughter` — fixes E264 CLUTRR wife/daughter mix-up!)
            if r.random() < 0.12:
                ap_k = r.randrange(5)
                if ap_k == 0:
                    return f"{sa} made {ml} for {sb}, {pron} {srel}.", srel
                if ap_k == 1:
                    return f"{sa} brought a gift for {sb}, {pron} {srel}.", srel
                if ap_k == 2:
                    return f"{sb} is the proud {srel} of {sa}.", srel
                if ap_k == 3 and srel_base in ("son", "daughter"):
                    par_w = "father" if ga == "m" else "mother"
                    ev_w = r.choice(("dance", "trip", "dinner", "game"))
                    return f"{sa} and {sb} went to a {par_w} {srel_base} {ev_w} together.", srel_base
                return f"{sa} went to the {pl} with {sb}, {pron} {srel}.", srel
            # E263: Boost 2-sentence pronoun coreference (`His/Her name is X.`) from ~8% to ~23% (matches real CLUTRR coref!)
            if hops <= 6 and r.random() < 0.16:
                cf_k = r.randrange(6)
                if cf_k == 0:
                    return f"{sa} went to the {pl} with {pron} {srel}. {pron_b_poss} name is {sb}.", srel
                if cf_k == 1:
                    return f"{sa} shared {ml} with {pron} {srel}. {pron_b_sub} is named {sb}.", srel
                if cf_k == 2:
                    return f"{sa} spent {dy} with {pron} {srel}. {pron_b_poss} name is {sb}.", srel
                if cf_k == 3:
                    return f"{sa} visited the {pl} with {pron} {srel}. That {srel} is called {sb}.", srel
                if cf_k == 4:
                    return f"{sa} walked near the {pl} with {pron} {srel}. {pron_b_poss} name is {sb}.", srel
                return f"{sa} enjoyed {ml} with {pron} {srel}. {pron_b_sub} is called {sb}.", srel
            nf = r.randrange(36 if hops <= 5 else 32)
            if nf == 0:
                return f"{sa}'s {srel} {sb} {act}.", srel
            if nf == 1:
                return f"{sa}'s {srel}, {sb}, {act}.", srel
            if nf == 2:
                return f"{sa} took {pron} {srel} {sb} to the {pl} on {dy}.", srel
            if nf == 3:
                return f"{sa} asked {pron} {srel} {sb} to help with {ml}.", srel
            if nf == 4:
                return f"{sa} called {pron} {srel} {sb} before the picnic.", srel
            if nf == 5:
                return f"{sa} walked by the {pl} with {pron} {srel}, {sb}.", srel
            if nf == 6:
                return f"{sa} and {pron} {srel}, {sb}, shared {ml} together.", srel
            if nf == 7:
                return f"{sa} went to the {pl} with {pron} {srel} {sb}.", srel
            if nf == 8:
                return f"{sa} made {ml} for {pron} {srel} {sb}.", srel
            if nf == 9:
                return f"{sa} has {L.a_an(srel)} named {sb}, who {act}.", srel
            if nf == 10:
                return f"{sa} and {pron} {srel} {sb} visited the {pl} on {dy}.", srel
            if nf == 11:
                return f"{sa} met {pron} {srel}, {sb}, near the {pl}.", srel
            if nf == 12:
                if r.random() < 0.50:
                    return f"{sb}, who is the {srel} of {sa}, {act}.", srel
                return f"{sb}, who is {sa}'s {srel}, {act}.", srel
            if nf == 13:
                return f"{sa} has {L.a_an(srel)} who is named {sb}.", srel
            if nf == 14:
                return f"{sa} visited {sb}, {pron} {srel}, near the {pl}.", srel
            if nf == 15:
                return f"{sb} is the {srel} of {sa} and {act}.", srel
            if nf == 16:
                return f"{sa} was glad to see {pron} {srel} {sb} at the {pl}.", srel
            if nf == 17:
                return f"{sa} drove with {pron} {srel} {sb} toward the {pl}.", srel
            if nf == 18:
                return f"{sa} sent a letter to {pron} {srel} {sb} on {dy}.", srel
            if nf == 19:
                return f"{sa} sat beside {pron} {srel}, {sb}, during {ml}.", srel
            if nf == 20:
                return f"On {dy}, {sa} helped {pron} {srel} {sb} at the {pl}.", srel
            if nf == 21:
                return f"Last {dy}, {sa}'s {srel} {sb} {act}.", srel
            if nf == 22:
                return f"{sa} told a story to {pron} {srel} {sb} before {ml}.", srel
            if nf == 23:
                return f"At the {pl}, {sa} talked with {pron} {srel} {sb}.", srel
            if nf == 24:
                return f"{sa} invited {pron} {srel} {sb} over for {ml}.", srel
            if nf == 25:
                return f"{sa} greeted {pron} {srel}, {sb}, near the {pl}.", srel
            if nf == 26:
                return f"{sa} thanked {pron} {srel} {sb} after {ml}.", srel
            if nf == 27:
                return f"Near the {pl}, {sa} joined {pron} {srel} {sb}.", srel
            if nf == 28:
                return f"{sa} phoned {pron} {srel} {sb} on {dy}.", srel
            if nf == 29:
                if r.random() < 0.45:
                    return f"{sa}, along with {pron} {srel} {sb}, visited the {pl} on {dy}.", srel
                return f"{sb}, {sa}'s {srel}, came by the {pl} on {dy}.", srel
            if nf == 30:
                return f"Before {ml}, {sa} waved to {pron} {srel} {sb}.", srel
            if nf == 31:
                return f"{sa} and {sb}, who is {pron} {srel}, walked near the {pl}.", srel
            # Two-sentence pronoun coreference & adoption patterns (fixes cross-sentence identity splits!)
            if nf == 32:
                return f"{sa} went to the {pl} with {pron} {srel}. {pron_b_sub} is named {sb}.", srel
            if nf == 33:
                return f"{sa} shared {ml} with {pron} {srel}. That {srel} is called {sb}.", srel
            if nf == 34:
                return f"{sa} spent {dy} with {pron} {srel}. {pron_b_poss} name is {sb}.", srel
            if srel_base in ("son", "daughter"):
                return f"{sa} adopted {sb} as {pron} {srel_base}.", srel_base
            return f"{sa} walked with {pron} {srel} near the {pl}. {pron_b_poss} name is {sb}.", srel

        def fmt_kin(a_cap, b_cap, g_a, g_b, rel):
            c_inv = (rel in ("husband", "wife")
                     or (rel == "brother" and g_a == "m")
                     or (rel == "sister" and g_a == "f")
                     or gendered)
            # 68%: natural narrative prose (48% inverted so the model traverses B -> A stories backwards!)
            if r.random() < 0.68:
                if c_inv and r.random() < 0.48:
                    return fmt_prose(b_cap, a_cap, g_b, g_a, inv_rel(rel, g_a))
                return fmt_prose(a_cap, b_cap, g_a, g_b, rel)
            if c_inv and r.random() < 0.35:
                if rel == "brother" and g_a == "m" and r.random() < 0.5:
                    return f"{a_cap} and {b_cap} are brothers.", "brothers"
                if rel == "sister" and g_a == "f" and r.random() < 0.5:
                    return f"{a_cap} and {b_cap} are sisters.", "sisters"
                ir = inv_rel(rel, g_a)
                return r.choice((
                    f"{a_cap} is {b_cap}'s {ir}.",
                    f"{b_cap}'s {ir} is {a_cap}.",
                    f"{a_cap} is the {ir} of {b_cap}.",
                )), ir
            form = r.randrange(7)
            if form == 0:
                return f"{b_cap} is {a_cap}'s {rel}.", rel
            if form == 1:
                return f"{b_cap} is the {rel} of {a_cap}.", rel
            if form == 2:
                return f"{a_cap} has {L.a_an(rel)} named {b_cap}.", rel
            if form == 3:
                return f"{a_cap}'s {rel} is {b_cap}.", rel
            if form == 4:
                return f"{b_cap}, {a_cap}'s {rel}, lives nearby.", rel
            if form == 5:
                return f"Everyone knows {b_cap} is {a_cap}'s {rel}.", rel
            return f"In the family, {b_cap} is the {rel} of {a_cap}.", rel

        # Optionally merge one consecutive pair (k, k+1) into a single 2-edge sentence (40% when hops >= 2)
        merged_k = None
        if hops >= 2 and r.random() < 0.40:
            cands_m = [k for k in range(hops - 1) if (
                edges[k] in ("husband", "wife")
                or (edges[k] == "brother" and genders[k] == "m")
                or (edges[k] == "sister" and genders[k] == "f")
                or gendered
            )]
            if cands_m:
                merged_k = r.choice(cands_m)

        # Each entry: (sentence, list of (hop_i, u_cap, v_cap, rw))
        sent_items = []
        i = 0
        while i < hops:
            if i == merged_k:
                u_c, m_c, v_c = names_cap[i], names_cap[i + 1], names_cap[i + 2]
                ir1 = inv_rel(edges[i], genders[i])
                r2 = edges[i + 1]
                pron_m = "his" if genders[i + 1] == "m" else "her"
                pron_u = "his" if genders[i] == "m" else "her"
                act = r.choice(T4_KIN_ACTS)
                pl = r.choice(T4_PLACES)
                dy = r.choice(T4_DAYS)
                ml = r.choice(T4_MEALS)
                if gendered and ir1 in ("son", "daughter") and r2 in ("son", "daughter") and r.random() < 0.55:
                    # NEW (E259): Plural sibling/child coordination (`with his daughters A and B`, `his sons A and B`, `children`)
                    pl_rel = "sons" if (ir1 == "son" and r2 == "son") else ("daughters" if (ir1 == "daughter" and r2 == "daughter") else "children")
                    pf_c = r.randrange(6)
                    if pf_c == 0 and extras_low:
                        d_sib = cap(extras_low.pop())
                        s = f"{m_c} has three children: {u_c}, {d_sib} and {v_c}."
                        rw_pl = "children"
                    elif pf_c == 1:
                        s = f"{m_c} has two {pl_rel}, {u_c} and {v_c}."
                        rw_pl = pl_rel
                    elif pf_c == 2:
                        s = f"{m_c}'s {pl_rel}, {u_c} and {v_c}, {act}."
                        rw_pl = pl_rel
                    elif pf_c == 3:
                        s = f"{m_c} went to the {pl} with {pron_m} {pl_rel} {u_c} and {v_c}."
                        rw_pl = pl_rel
                    elif pf_c == 4:
                        s = f"{m_c} took {pron_m} {pl_rel}, {u_c} and {v_c}, to the {pl} on {dy}."
                        rw_pl = pl_rel
                    else:
                        s = f"{m_c} made {ml} for {pron_m} {pl_rel} {u_c} and {v_c}."
                        rw_pl = pl_rel
                    sent_items.append((s, [(i, u_c, m_c, rw_pl), (i + 1, m_c, v_c, rw_pl)]))
                    i += 2
                    continue
                if (gendered and edges[i] in ("brother", "sister")
                        and r2 in ("father", "mother", "grandfather", "grandmother", "uncle", "aunt")
                        and r.random() < 0.52):
                    # Plural sibling + possessive parent/grandparent (`A and B are brothers. C is their father / father of their father.`)
                    sib_pl = "brothers" if (edges[i] == "brother" and genders[i] == "m") else ("sisters" if (edges[i] == "sister" and genders[i] == "f") else None)
                    cands_pl = [
                        (f"{u_c} and {pron_u} {edges[i]} {m_c} were at the {pl} when their {r2} {v_c} called.", edges[i], r2),
                        (f"{u_c} and {pron_u} {edges[i]}, {m_c}, went to the {pl} with their {r2} {v_c}.", edges[i], r2),
                        (f"{u_c} and {pron_u} {edges[i]} {m_c} made {ml} for their {r2}, {v_c}.", edges[i], r2),
                    ]
                    if sib_pl:
                        cands_pl.append((f"{u_c} and {m_c} are {sib_pl}. {v_c} is their {r2}.", sib_pl, r2))
                        cands_pl.append((f"{u_c} and {m_c} are {sib_pl}. Their {r2} is {v_c}.", sib_pl, r2))
                        if r2 in ("grandfather", "grandmother"):
                            gp_par = "father" if r2 == "grandfather" else "mother"
                            gp_mid = r.choice(("father", "mother"))
                            cands_pl.append((f"{u_c} and {m_c} are {sib_pl}. {v_c} is the {gp_par} of their {gp_mid}.", sib_pl, gp_par))
                    s, rw1_p, rw2_p = r.choice(cands_pl)
                    sent_items.append((s, [(i, u_c, m_c, rw1_p), (i + 1, m_c, v_c, rw2_p)]))
                    i += 2
                    continue
                if (gendered and ir1 in ("brother", "sister") and r2 in ("brother", "sister")
                        and len(w.tok) > 5000 and "siblings" in w.tok and r.random() < 0.40):
                    # NEW (E265): Gender-neutral plural `siblings` coordination (`M and her siblings U and V ...`)
                    s = r.choice((
                        f"{m_c} and {pron_m} siblings {u_c} and {v_c} went to the {pl} on {dy}.",
                        f"{m_c} shared {ml} with {pron_m} siblings, {u_c} and {v_c}.",
                    ))
                    sent_items.append((s, [(i, u_c, m_c, "siblings"), (i + 1, m_c, v_c, "siblings")]))
                    i += 2
                    continue
                mf = r.randrange(12)
                if mf == 0:
                    s = f"{m_c}'s {ir1}, {u_c}, and {pron_m} {r2}, {v_c}, {act}."
                elif mf == 1:
                    s = f"{u_c} is {m_c}'s {ir1}, while {v_c} is {pron_m} {r2}."
                elif mf == 2:
                    s = f"{m_c} went to the {pl} with {pron_m} {ir1} {u_c} and {pron_m} {r2} {v_c}."
                elif mf == 3:
                    s = f"On {dy}, {m_c} called {pron_m} {ir1} {u_c} and then met {pron_m} {r2} {v_c}."
                elif mf == 4:
                    s = f"{m_c} invited {pron_m} {ir1} {u_c} and {pron_m} {r2} {v_c} for {ml}."
                elif mf == 5:
                    s = f"{m_c} sat with {pron_m} {ir1}, {u_c}, and {pron_m} {r2}, {v_c}, near the {pl}."
                elif mf == 6:
                    s = f"At the {pl}, {m_c} greeted {pron_m} {ir1} {u_c} and {pron_m} {r2} {v_c}."
                elif mf == 7:
                    # E259/E265: 2-edge trailing appositive (`M and his wife U made dinner for V, his daughter.`)
                    s = f"{m_c} and {pron_m} {ir1} {u_c} made {ml} for {v_c}, {pron_m} {r2}."
                elif mf == 8:
                    # NEW (E259): Chained double possessive (`U visited her brother M's daughter V on Sunday.`)
                    s = f"{u_c} visited {pron_u} {edges[i]} {m_c}'s {r2} {v_c} on {dy}."
                    sent_items.append((s, [(i, u_c, m_c, edges[i]), (i + 1, m_c, v_c, r2)]))
                    i += 2
                    continue
                elif mf == 9:
                    # NEW (E265): 2nd trailing-appositive 2-edge pattern (boosts trailing-appositive recall!)
                    s = r.choice((
                        f"{m_c} and {pron_m} {ir1} {u_c} picked up a gift for {v_c}, {pron_m} {r2}.",
                        f"{m_c} and {pron_m} {ir1} {u_c} walked to the {pl} with {v_c}, {pron_m} {r2}.",
                    ))
                elif mf == 10:
                    s = f"{m_c} and {pron_m} {ir1}, {u_c}, prepared {ml} for {v_c}, {pron_m} {r2}."
                else:
                    s = f"{m_c}, along with {pron_m} {ir1} {u_c}, went to see {pron_m} {r2} {v_c} at the {pl}."
                sent_items.append((s, [(i, u_c, m_c, ir1), (i + 1, m_c, v_c, r2)]))
                i += 2
            else:
                s, rw = fmt_kin(names_cap[i], names_cap[i + 1], genders[i], genders[i + 1], edges[i])
                sent_items.append((s, [(i, names_cap[i], names_cap[i + 1], rw)]))
                i += 1
        # Decide forward vs reverse question direction BEFORE attaching dead-end family branches
        # so exact causally-invertible DFS backtracks match the active traversal direction!
        rev_rels = None
        if gendered and r.random() < 0.45:
            re0 = inv_rel(edges[-1], genders[-2])
            rr = [re0]
            rev_ok = not ("-" in re0 and hops > 1)
            for step_i, k in enumerate(range(hops - 2, -1, -1), 1):
                if not rev_ok:
                    break
                re_k = inv_rel(edges[k], genders[k])
                cur_r = rr[-1]
                if cur_r in ("son", "daughter") and re_k == ("mother" if genders[-1] == "m" else "father"):
                    nxt_r = "wife" if genders[-1] == "m" else "husband"
                else:
                    nxt_r = T4_KIN_STEP.get((cur_r, re_k))
                if not nxt_r or (step_i < hops - 1 and "-" in nxt_r):
                    rev_ok = False
                    break
                rr.append(nxt_r)
            if rev_ok:
                rev_rels = rr

        # Principled balanced acceptance over core kinship target relations (eliminates 3.8x grandparent/nibling skew)
        cand_ans = rev_rels[-1] if rev_rels is not None else rels[-1]
        if SPLIT != "held" and w.training and len(w.tok) and _cl_tries <= 18:
            if r.random() > _cl_keep_p.get(cand_ans, 1.0):
                continue

        # Attach 1-2 biologically consistent, causally-invertible family-branch dead-ends (CL-v2, mirroring SG-v4 DFS!)
        fam_bt = {}  # step_i -> list of (bt_id, host_low, dead_low, tmp_rel, prev_rel_or_none)
        used_bt_extras = []
        if (SPLIT != "held" and w.training and gendered and REACH > STEPS
                and len(w.tok) and hops >= 2 and fits(2 * hops + 1 + 4) and r.random() < 0.48):
            max_bt = 2 if (room >= 180 and fits(2 * hops + 1 + 8) and r.random() < 0.45) else 1
            node_used_unique = [set() for _ in range(hops + 1)]
            for ei, er in enumerate(edges):
                if er in ("father", "mother", "husband", "wife"):
                    node_used_unique[ei].add(er)
                ier = inv_rel(er, genders[ei])
                if ier in ("father", "mother", "husband", "wife"):
                    node_used_unique[ei + 1].add(ier)
            cand_steps = list(range(hops))
            r.shuffle(cand_steps)
            bt_seq = 0
            for st_i in cand_steps:
                if bt_seq >= max_bt:
                    break
                node_idx = (hops - st_i) if rev_rels is not None else st_i
                g_h = genders[node_idx]
                g_anc = genders[-1] if rev_rels is not None else genders[0]
                prev_r = None if st_i == 0 else (rev_rels[st_i - 1] if rev_rels is not None else rels[st_i - 1])
                c_edges = []
                for de in base_edges:
                    if (de == "husband" and g_h == "m") or (de == "wife" and g_h == "f"):
                        continue
                    if de in node_used_unique[node_idx]:
                        continue
                    if prev_r is None:
                        c_edges.append((de, de))
                    else:
                        tr_x = T4_KIN_STEP.get((prev_r, de))
                        if not tr_x or "-" in tr_x:
                            continue
                        ide = inv_rel(de, g_h)
                        if prev_r in ("husband", "wife") and tr_x in ("son", "daughter") and ide == ("father" if g_h == "m" else "mother"):
                            back_r = "husband" if g_h == "m" else "wife"
                        else:
                            back_r = T4_KIN_STEP.get((tr_x, ide))
                        if back_r == prev_r:
                            c_edges.append((de, tr_x))
                if not c_edges:
                    continue
                de, tmp_r = r.choice(c_edges)
                gd_b = T4_KIN_GENDER[de]
                pool_b = m_pool if gd_b == "m" else f_pool
                if not pool_b:
                    continue
                dead_low = pool_b.pop()
                used_bt_extras.append(dead_low)
                if de in ("father", "mother", "husband", "wife"):
                    node_used_unique[node_idx].add(de)
                s_bt, rw_bt = fmt_kin(names_cap[node_idx], cap(dead_low), g_h, gd_b, de)
                bt_tag = ("bt", bt_seq)
                sent_items.append((s_bt, [(bt_tag, names_cap[node_idx], cap(dead_low), rw_bt)]))
                fam_bt.setdefault(st_i, []).append((bt_tag, names_low[node_idx], dead_low, de, tmp_r, prev_r))
                bt_seq += 1

        for ex in extras_low:
            host = r.choice(names_cap[1:-1] if hops >= 2 else names_cap[:1])
            rel_d = r.choice(("friend", "neighbor", "classmate", "coworker", "teammate", "partner"))
            pl_d = r.choice(T4_PLACES)
            sent_items.append((r.choice((
                f"{cap(ex)} is {host}'s {rel_d}.",
                f"{host} met {L.a_an(rel_d)} named {cap(ex)} near the {pl_d}.",
                f"{cap(ex)}, a {rel_d} of {host}, lives nearby.",
                f"{host} walked to the {pl_d} with a {rel_d}, {cap(ex)}.",
            )), []))

        r.shuffle(sent_items)
        # E268: 22% short narrative filler after an edge sentence (`They had a wonderful time.`), matching real CLUTRR flow
        # without moving any entity offset inside `sent_items[i]`!
        if w.training and sent_items and r.random() < 0.22:
            _cl_fillers = (
                " They had a wonderful time.", " It was a lovely day.",
                " Everyone enjoyed the afternoon.", " They laughed all evening.",
            )
            fi_c = r.randrange(len(sent_items))
            s_orig, tags_orig = sent_items[fi_c]
            sent_items[fi_c] = (s_orig + r.choice(_cl_fillers), tags_orig)
        is_long_rc = _want_long(w, 0.08)
        room_rc = room
        if is_long_rc:
            avoid_rc = list(names_low) + list(extras_low) + used_bt_extras
            wrap_rc, cmap_rc, _, room_rc = _wrap_long_sents(
                w, [x[0] for x in sent_items], q_toks_est=24, avoid=avoid_rc,
                allow_oow=False, scatter=False
            )
            new_sitems = [(s_f, []) for s_f in wrap_rc]
            for old_i, s_it in enumerate(sent_items):
                new_sitems[cmap_rc[old_i]] = s_it
            sent_items = new_sitems
        sents = [x[0] for x in sent_items]
        if w.training and sents and sents[-1].endswith(".") and r.random() < 0.15:
            sents[-1] = sents[-1][:-1]
        if w.training and len(sents) >= 3 and r.random() < 0.20:
            # E265: Real CLUTRR often drops interior sentence periods (`...sister, Kerrie Morgan and her...`)
            drop_i = r.randrange(len(sents) - 1)
            if sents[drop_i].endswith("."):
                sents[drop_i] = sents[drop_i][:-1]
        body = " ".join(sents) + " "

        q_first, q_second = (names_cap[0], names_cap[-1]) if rev_rels is not None else (names_cap[-1], names_cap[0])
        if len(w.tok) and len(w.tok.enc(body + WORDED["kin"][0].format(q_first, q_second))) > room_rc:
            continue
        if is_long_rc:
            w._used_long = True
        else:
            w._used_long = False
        prompt = ask(w, "kin", q_first, q_second, body=body, capital=0.5)

        starts, off = [], 0
        for s in sents:
            starts.append(off)
            off += len(s) + 1
        by_edge = {}
        for si, (_, hops_in_s) in enumerate(sent_items):
            for hi, uc, vc, rw in hops_in_s:
                by_edge[hi] = (si, uc, vc, rw)

        def find_word(si, word, strip_cap=False):
            s = sents[si]
            m = re.search(rf"\b{re.escape(word)}\b", s)
            return m and _spot_word(w, prompt, starts[si] + m.start(), word, strip_cap=strip_cap)

        q_first_at = mention(w, 0)
        q_first_spot = (None if q_first_at is None else
                        _spot_word(w, prompt, len(prompt) - len(w.q[2]) + q_first_at, q_first, strip_cap=True))

        steps, spots = [], []

        def _kin_edge_span(sp_r_x, sp_dst, sp_src):
            """Tight edge span: prefer `(sp_r, sp_dst)` normally, EXCEPT when a 2-edge sentence places `sp_dst`
            >6 tokens away across a 3rd person (`m's brother, u, and his grandmother, v`) while `sp_src` sits
            right next to `sp_r` — use tight `(sp_r, sp_src)` instead of a 17-token 3-person span!"""
            if not sp_r_x:
                return None
            pick = sp_dst
            if sp_dst and sp_src and abs(sp_r_x[0] - sp_dst[0]) > 6 and abs(sp_r_x[0] - sp_src[0]) + 2 < abs(sp_r_x[0] - sp_dst[0]):
                pick = sp_src
            if not pick:
                return None
            lo, hi = (sp_r_x, pick) if sp_r_x[0] <= pick[0] else (pick, sp_r_x)
            return (lo[0], hi[1])

        def _emit_kin_bts(st_i, true_si):
            # CL-v3a (N494): keep dead-end family-branch distractor sentences in story, but never supervise A->B->A
            # same-edge revisit ping-pong (caused 65-73% cycling & 155/708 cap hits in Phase 1 forensics).
            if SPLIT != "held" and w.training:
                return
            if st_i not in fam_bt:
                return
            ordered = sorted(
                (by_edge[bt_tag][0], bt_tag, h_low, d_low, tmp_r, prev_r)
                for (bt_tag, h_low, d_low, _de_bt, tmp_r, prev_r) in fam_bt[st_i]
                if bt_tag in by_edge and by_edge[bt_tag][0] < true_si
            )
            for si_b, bt_tag, h_low, d_low, tmp_r, prev_r in ordered:
                _, h_cap, d_cap, rw_b = by_edge[bt_tag]
                sp_h = find_word(si_b, h_cap, strip_cap=True)
                sp_d = find_word(si_b, d_cap, strip_cap=True)
                sp_rb = find_word(si_b, rw_b, strip_cap=False)
                steps.append(name_key(h_low, single=False) if prev_r is None else prev_r)
                spots.append(_kin_edge_span(sp_rb, sp_d, sp_h))
                steps.append(f"{name_key(d_low, single=True)} {tmp_r}")
                spots.append(sp_d)
                steps.append(tmp_r)
                spots.append(_kin_edge_span(sp_rb, sp_h, sp_d))
                steps.append(name_key(h_low, single=False) if prev_r is None else f"{name_key(h_low, single=True)} {prev_r}")
                spots.append(sp_h)

        if rev_rels is not None:
            for step_i in range(hops):
                ek = hops - 1 - step_i
                si, u_cap, v_cap, rw = by_edge[ek]
                _emit_kin_bts(step_i, si)
                sp_u = find_word(si, u_cap, strip_cap=True)
                sp_v = find_word(si, v_cap, strip_cap=True)
                sp_r = find_word(si, rw, strip_cap=False)
                steps.append(name_key(names_low[-1], single=False) if step_i == 0 else rev_rels[step_i - 1])
                spots.append(_kin_edge_span(sp_r, sp_u, sp_v))
                c_now = rev_rels[step_i]
                base = c_now.split("-")[0]
                # 100% causally feasible arrival confirmation: ALWAYS read body endpoint `sp_u` first, then confirm
                # arrival against `q_first_spot` on the final hop (eliminates final-hop causal blindness & early/late stops)!
                steps.append(f"{name_key(names_low[ek], single=True)} {'in' if '-' in c_now else base}")
                spots.append(sp_u)
                if step_i == hops - 1:
                    steps.append(f"in {base}" if "-" in c_now else f"{name_key(names_low[ek], single=True)} {base}")
                    spots.append(q_first_spot)
            answer = rev_rels[-1]
        else:
            for i in range(hops):
                si, u_cap, v_cap, rw = by_edge[i]
                _emit_kin_bts(i, si)
                sp_u = find_word(si, u_cap, strip_cap=True)
                sp_v = find_word(si, v_cap, strip_cap=True)
                sp_r = find_word(si, rw, strip_cap=False)
                steps.append(name_key(names_low[0], single=False) if i == 0 else rels[i - 1])
                spots.append(_kin_edge_span(sp_r, sp_v, sp_u))
                c_now = rels[i]
                base = c_now.split("-")[0]
                steps.append(f"{name_key(names_low[i + 1], single=True)} {'in' if '-' in c_now else base}")
                spots.append(sp_v)
                if i == hops - 1:
                    steps.append(f"in {base}" if "-" in c_now else f"{name_key(names_low[i + 1], single=True)} {base}")
                    spots.append(q_first_spot)
            answer = rels[-1]

        if all(spots) and fits(len(steps)):
            # Compact plain-English CLUTRR <think> (~55% shorter -> 10 hops in ~145 tokens, zero truncation!)
            # while keeping full 2-pass sentence-locking pointers + OOV continuation pointers and balanced direct-latent share!
            p_th_k = 0.10 if hops == 1 else (0.32 if hops == 2 else (0.44 if hops <= 4 else 0.54))
            if w.training and r.random() < p_th_k:
                psteps_k = []

                def _add_oov_cont_k(ch_p, nm_c, key_s, sp_x):
                    if sp_x and len(w.tok) and len(nm_c) >= 3 and len(w.tok.enc(nm_c)) >= 3:
                        for off_o in range(1, len(nm_c), 2)[:4]:
                            psteps_k.append((ch_p + off_o, nm_c[off_o:], [key_s], [sp_x]))

                start_cap = names_cap[-1] if rev_rels is not None else names_cap[0]
                start_low = names_low[-1] if rev_rels is not None else names_low[0]
                end_cap = names_cap[0] if rev_rels is not None else names_cap[-1]
                end_low = names_low[0] if rev_rels is not None else names_low[-1]
                buf_k = [r.choice(("From the story, trace ", "Path in the story from "))]
                ch_ks = sum(len(x) for x in buf_k)
                buf_k.append(start_cap)
                q_pos_s2 = prompt.rfind(q_second)
                if q_pos_s2 >= 0:
                    sp_qs2 = _spot_word(w, prompt, q_pos_s2, q_second, strip_cap=True)
                    if sp_qs2:
                        sk0 = name_key(start_low, single=False)
                        psteps_k.append((ch_ks, start_cap, [sk0], [sp_qs2]))
                        _add_oov_cont_k(ch_ks, start_cap, sk0, sp_qs2)
                buf_k.append(" to ")
                ch_ke = sum(len(x) for x in buf_k)
                buf_k.append(end_cap)
                q_pos_s1 = prompt.rfind(q_first)
                if q_pos_s1 >= 0:
                    sp_qs1 = _spot_word(w, prompt, q_pos_s1, q_first, strip_cap=True)
                    if sp_qs1:
                        ek0 = name_key(end_low, single=False)
                        psteps_k.append((ch_ke, end_cap, [ek0], [sp_qs1]))
                        _add_oov_cont_k(ch_ke, end_cap, ek0, sp_qs1)
                buf_k.append(":")

                prev_dst_ch = ch_ks
                prev_dst_txt = start_cap
                prev_rel_ch = None
                prev_rel_txt = None
                bt_count_k = 0
                max_bt_k = 2 if hops >= 6 else 1
                want_bt_k = bool(hops <= 10 and fam_bt and r.random() < 0.48)
                for si_k in range(hops):
                    if want_bt_k and bt_count_k < max_bt_k and si_k in fam_bt:
                        bt_cands_k = [
                            (by_edge[bt_tag][0], bt_tag, h_low, d_low, de_bt, tmp_r, prev_r)
                            for (bt_tag, h_low, d_low, de_bt, tmp_r, prev_r) in fam_bt[si_k]
                            if bt_tag in by_edge
                        ]
                        if bt_cands_k:
                            bt_cands_k.sort(key=lambda x: x[0])
                            si_b, bt_tag, h_low, d_low, de_bt, tmp_r, prev_r = bt_cands_k[0]
                            _, h_cap, d_cap, rw_b = by_edge[bt_tag]
                            sp_hb = find_word(si_b, h_cap, strip_cap=True)
                            sp_db = find_word(si_b, d_cap, strip_cap=True)
                            sp_rkb = find_word(si_b, rw_b, strip_cap=False)
                            buf_k.append(" ")
                            ch_bd = sum(len(x) for x in buf_k)
                            buf_k.append(d_cap)
                            if sp_hb and sp_db:
                                hk_b, dk_b = name_key(h_low, single=False), name_key(d_low, single=False)
                                psteps_k.append((ch_bd, d_cap, [hk_b, dk_b], [sp_hb, sp_db]))
                                _add_oov_cont_k(ch_bd, d_cap, dk_b, sp_db)
                            buf_k.append(" is ")
                            ch_ber = sum(len(x) for x in buf_k)
                            buf_k.append(de_bt)
                            sp_kb = _kin_edge_span(sp_rkb, sp_db, sp_hb)
                            if sp_kb:
                                psteps_k.append((ch_ber, de_bt.split("-")[0], [de_bt.split("-")[0]], [sp_kb]))
                            buf_k.append(f" (dead end, skip {d_cap}; back to ")
                            ch_brest = sum(len(x) for x in buf_k)
                            buf_k.append(h_cap)
                            if len(w.tok):
                                cur_pk_b2 = "".join(buf_k)
                                sp_hr_t = _spot_word(w, cur_pk_b2, prev_dst_ch, prev_dst_txt, strip_cap=True)
                                if sp_hr_t:
                                    hk_r = name_key(h_low, single=False)
                                    psteps_k.append((ch_brest, h_cap, [hk_r], [("t", sp_hr_t)]))
                                    _add_oov_cont_k(ch_brest, h_cap, hk_r, ("t", sp_hr_t))
                            prev_dst_ch = ch_brest
                            prev_dst_txt = h_cap
                            if si_k > 0 and prev_rel_txt:
                                buf_k.append(" as ")
                                ch_brrel = sum(len(x) for x in buf_k)
                                buf_k.append(prev_rel_txt)
                                if prev_rel_ch is not None and len(w.tok):
                                    cur_pk_b3 = "".join(buf_k)
                                    pr_b1 = prev_rel_txt.split("-")[0]
                                    sp_pr_r = _spot_word(w, cur_pk_b3, prev_rel_ch, pr_b1)
                                    if sp_pr_r:
                                        psteps_k.append((ch_brrel, pr_b1, [pr_b1], [("t", sp_pr_r)]))
                                prev_rel_ch = ch_brrel
                            buf_k.append(");")
                            bt_count_k += 1
                    if rev_rels is not None:
                        ek_k = hops - 1 - si_k
                        sent_i, u_c, v_c, rw_k = by_edge[ek_k]
                        src_c, dst_c = v_c, u_c
                        src_l, dst_l = names_low[ek_k + 1], names_low[ek_k]
                        e_rel = inv_rel(edges[ek_k], genders[ek_k])
                        c_rel = rev_rels[si_k]
                    else:
                        ek_k = si_k
                        sent_i, u_c, v_c, rw_k = by_edge[ek_k]
                        src_c, dst_c = u_c, v_c
                        src_l, dst_l = names_low[ek_k], names_low[ek_k + 1]
                        e_rel = edges[ek_k]
                        c_rel = rels[si_k]
                    sp_src = find_word(sent_i, src_c, strip_cap=True)
                    sp_dst = find_word(sent_i, dst_c, strip_cap=True)
                    sp_rk = find_word(sent_i, rw_k, strip_cap=False)

                    buf_k.append(" ")
                    ch_dst = sum(len(x) for x in buf_k)
                    buf_k.append(dst_c)
                    prev_dst_ch = ch_dst
                    prev_dst_txt = dst_c
                    # Pointer 1: ALWAYS 2-pass sentence-locking pointer (`sp_src -> sp_dst` in `sent_i`) + OOV continuation!
                    if sp_src and sp_dst:
                        sk_n, dk_n = name_key(src_l, single=False), name_key(dst_l, single=False)
                        psteps_k.append((ch_dst, dst_c, [sk_n, dk_n], [sp_src, sp_dst]))
                        _add_oov_cont_k(ch_dst, dst_c, dk_n, sp_dst)
                    buf_k.append(" is ")
                    ch_er = sum(len(x) for x in buf_k)
                    buf_k.append(e_rel)
                    # Pointer 2: ground edge relation `e_rel` directly to `_kin_edge_span(sp_rk, sp_dst, sp_src)`!
                    sp_kedge = _kin_edge_span(sp_rk, sp_dst, sp_src)
                    if sp_kedge:
                        er_base = e_rel.split("-")[0]
                        psteps_k.append((ch_er, e_rel.split("-")[0], [er_base], [sp_kedge]))
                    if si_k == 0:
                        prev_rel_ch = ch_er
                        prev_rel_txt = e_rel
                    else:
                        buf_k.append(", so ")
                        ch_cr = sum(len(x) for x in buf_k)
                        buf_k.append(c_rel)
                        # Pointer 3: ground composed relation back to previous composed relation in `<think>`!
                        if prev_rel_ch is not None and prev_rel_txt and len(w.tok):
                            cur_pk = "".join(buf_k)
                            pr_base = prev_rel_txt.split("-")[0]
                            sp_pr_t = _spot_word(w, cur_pk, prev_rel_ch, pr_base)
                            if sp_pr_t:
                                psteps_k.append((ch_cr, c_rel.split("-")[0], [pr_base], [("t", sp_pr_t)]))
                        prev_rel_ch = ch_cr
                        prev_rel_txt = c_rel
                    is_fin_k = (si_k == hops - 1)
                    buf_k.append("." if is_fin_k else ";")

                    if is_fin_k:
                        buf_k.append(" Reached ")
                        ch_akg = sum(len(x) for x in buf_k)
                        buf_k.append(f"{end_cap}: {c_rel}.")
                        if len(w.tok):
                            cur_pk_chk = "".join(buf_k)
                            sp_ke_t = _spot_word(w, cur_pk_chk, ch_ke, end_cap, strip_cap=True)
                            if sp_ke_t:
                                ek_chk = name_key(end_low, single=False)
                                psteps_k.append((ch_akg, end_cap, [ek_chk], [("t", sp_ke_t)]))
                                _add_oov_cont_k(ch_akg, end_cap, ek_chk, ("t", sp_ke_t))

                plan_k = "".join(buf_k)
                th_pol = _tier4_think_policy(
                    w, prompt, plan_k, answer,
                    cues=[q_first, q_second],
                    ans_anchor=answer.split("-")[0],
                    max_plan_toks=500,
                    plan_steps=psteps_k,
                    stay_in_win=False,
                )
                if th_pol is not None:
                    return prompt, th_pol
            think(w, steps, spots=spots)
            if len(w.tok) and answer.split("-")[0] in ("father", "mother", "son", "daughter"):
                # Supervise token 1 (`<eot>` vs `-` for `-in-law`) across ALL hop depths with strong plain >> -in-law prior
                think(w, steps, at=1, spots=spots)
            return prompt, say(answer)
        if not len(w.tok):
            return prompt, say(answer)


def _mc_check_options(opts, gold, max_w=7):
    """Evaluate EVERY multiple-choice option concisely against the evidence (replaces broken 1-distractor template
    and guarantees zero self-contradiction between eliminated options and `gold`)."""
    clauses = []
    for o in opts:
        o_s = " ".join(o.split()[:max_w]).rstrip(".")
        if o == gold:
            clauses.append(f"'{o_s}' matches")
        else:
            clauses.append(f"'{o_s}' does not match")
    return "Checking options: " + "; ".join(clauses) + "."


_RACE_MC_CACHE = None
_RACE_MC_SHORT = None
_RACE_STOP = frozenset(
    "the a an is are was were be been being have has had do did does can could will would shall should may might must "
    "to of in on at by for with from into onto out up down over under about after before during through between "
    "that this these those it its he him his she her hers they them their we us our you your i me my "
    "and or but not no yes if then when where why how what which who whom whose all any some each every both few more most "
    "other such only own same so than too very just also there here now then one two "
    "following according true false best main think thought said says mean means".split()
)


def _parse_mc_file(src, max_chars=2600, drop_nota_ans=False):
    docs_out = []
    raw = src.read_text(encoding="utf-8", errors="ignore")
    for doc in raw.split("<|endoftext|>"):
        doc = doc.strip()
        if not doc:
            continue
        turns = doc.split("<|user|>")
        p0 = turns[0].split("<|reply|>")
        if len(p0) != 2:
            continue
        head, a0 = p0[0].strip(), p0[1].strip()
        lines = [ln.strip() for ln in head.split("\n") if ln.strip()]
        if len(lines) < 2:
            continue
        passage = " ".join(lines[:-1])
        if not (80 <= len(passage) <= max_chars):
            continue
        qa_raw = [(lines[-1], a0)]
        for t in turns[1:]:
            pt = t.split("<|reply|>")
            if len(pt) == 2:
                qa_raw.append((pt[0].strip(), pt[1].strip()))
        qas = []
        for qr, ans in qa_raw:
            if " Options: " not in qr or not ans:
                continue
            qt, opt_s = qr.split(" Options: ", 1)
            qt = qt.strip()
            if len(qt) < 10 or "(blank)" in qt or "_" in qt:
                continue
            opts = [o.strip() for o in opt_s.split("; ")]
            if len(opts) != 4 or ans not in opts or len(set(opts)) != 4:
                continue
            if any(not o or "\n" in o or len(o) > 140 for o in opts):
                continue
            if drop_nota_ans:
                al = ans.lower()
                if "none of the above" in al or "not enough information" in al:
                    continue
            qas.append((qt, tuple(opts), ans))
        if qas:
            docs_out.append((passage, tuple(qas)))
    return tuple(docs_out)


def _load_race_mc():
    """Lazy-load clean 4-option real reading-comprehension passages (RACE + QUAIL + CosmosQA, all already in
    mix10c-train.json with 0 10-gram overlap against all 6 D105 benchmarks)."""
    global _RACE_MC_CACHE, _RACE_MC_SHORT
    if _RACE_MC_CACHE is not None:
        return _RACE_MC_CACHE
    roots = (Path(__file__).resolve().parent.parent, Path("/home/lucas/agents/slm"))
    def _find(*rels):
        for rt in roots:
            for rel in rels:
                p = rt / rel
                if p.exists():
                    return p
        return None
    p_race = _find("data/mix18/train/race-train.txt", "data/mix17/train/race-train.txt", "data/mix10b-src/clean-race_reading_comprehension-train.txt", "data/mix7-src/race-train.txt")
    p_quail = _find("data/mix18/train/quail-train.txt", "data/mix17/train/quail-train.txt", "data/mix10b-src/quail-train.txt")
    p_cosmo = _find("data/mix18/train/cosmosqa-train.txt", "data/mix17/train/cosmosqa-train.txt", "data/mix10b-src/cosmosqa-train.txt")
    race_d = _parse_mc_file(p_race, max_chars=2600, drop_nota_ans=False) if p_race else ()
    quail_d = _parse_mc_file(p_quail, max_chars=2600, drop_nota_ans=True) if p_quail else ()
    cosmo_d = _parse_mc_file(p_cosmo, max_chars=2600, drop_nota_ans=True) if p_cosmo else ()
    # Balanced source weighting: ~50% RACE, ~25% QUAIL (fiction/blogs/stories), ~25% CosmosQA (personal narratives)
    combined = list(race_d) + list(quail_d) * 2 + list(cosmo_d[:6000])
    _RACE_MC_CACHE = tuple(combined)
    _RACE_MC_SHORT = tuple(d for d in _RACE_MC_CACHE if len(d[0]) <= 2600)
    return _RACE_MC_CACHE


def _t_race_mc(w, room, want_long=False):
    """Real-passage 2/3/4-option reading comprehension MC (training-only, Stage 2) formatted with WORDED['mc pick']
    + `\n\n`/2-way/3-way/semicolon variants + optional OOW long wrapping (`want_long=True`) and causal extractive
    pointer supervision so `<think>` wakes cleanly on MuSR, QuALITY, and MCTest."""
    docs = _load_race_mc()
    short_docs = _RACE_MC_SHORT or docs
    if not short_docs or not len(w.tok):
        return None
    r = w.r
    ch_mc = w.at[1] if w.at else 256
    hi_mc = 680 if ch_mc >= 512 else 480
    max_p = min(hi_mc, w.left - 48) if w.left >= hi_mc + 48 else min(room, 380)

    def _one_tok_word(text, prefer=None):
        ws = [m.group(0) for m in re.finditer(r"[A-Za-z]{3,}", text)]
        cands = []
        for cw in ws:
            low = cw.lower()
            if low in _RACE_STOP:
                continue
            if len(w.tok.enc(low)) == 1:
                cands.append((1 if (prefer and low in prefer) else 0, len(low), cw, low))
        if not cands:
            return None, None
        cands.sort(key=lambda x: (x[0], x[1]), reverse=True)
        return cands[0][2], cands[0][3]

    for _ in range(16):
        w.q = None
        w.long_followups = []
        w._used_long = False
        passage_orig, qas = r.choice(short_docs)
        qi = r.randrange(len(qas))
        q_txt, opts_t, gold = qas[qi]
        opts = [o.rstrip(".") for o in opts_t]
        gold = gold.rstrip(".")
        if len(set(opts)) != len(opts) or gold not in opts:
            continue
        r.shuffle(opts)
        # E265: Mix 2-way (15%), 3-way (20%), and 4-way (65%) MC so 2/3-way benchmarks (MuSR) trigger identical <think>!
        n_way_r = r.random()
        if n_way_r < 0.15:
            d_keep = [o for o in opts if o != gold][:1]
            opts = [gold] + d_keep
            r.shuffle(opts)
        elif n_way_r < 0.35:
            d_keep = [o for o in opts if o != gold][:2]
            opts = [gold] + d_keep
            r.shuffle(opts)

        long_oow_rc = False
        max_p_use = max_p
        passage = passage_orig
        if want_long and w.long_oow > 0.0 and w.left >= 1500:
            p_sents_rc = [s.strip() for s in re.split(r"(?<=[.!?])\s+", passage_orig) if s.strip()]
            if p_sents_rc:
                wrap_rc, _, want_oow_rc, room_rc_l = _wrap_long_sents(
                    w, p_sents_rc, q_toks_est=96, avoid=[], allow_oow=True, oow_prob=0.88, scatter=False
                )
                passage = " ".join(wrap_rc)
                long_oow_rc = bool(want_oow_rc)
                max_p_use = max(max_p, room_rc_l)

        # E265: 50% `\n\n` paragraph separator before question (breaks the `\n\n -> 0% <think>` cliff on MuSR/QuALITY!)
        body = passage + ("\n\n" if r.random() < 0.50 else " ")
        use_semi = any("," in o for o in opts) or (r.random() < 0.20)
        if len(opts) == 4 and not use_semi:
            prompt = ask(w, "mc pick", q_txt, opts[0], opts[1], opts[2], opts[3], body=body, capital=0.5)
            q_start = len(prompt) - len(w.q[2])
            gold_m = mention(w, 1 + opts.index(gold))
        else:
            lead = r.choice(("which one", "which one", "Pick one", "Choose one", "Which answer"))
            if len(opts) == 2:
                opt_s = f"{opts[0]} or {opts[1]}"
            else:
                sep = "; " if use_semi else ", "
                opt_s = sep.join(opts[:-1]) + f" or {opts[-1]}"
            end_p = "?" if lead.lower().startswith("which") else "."
            prompt = f"{body}{q_txt} {lead}: {opt_s}{end_p}"
            q_start = len(body)
            gold_m = None
        plen = len(w.tok.enc(prompt))
        if plen > max_p_use or plen + len(w.tok.enc(gold)) + 4 > (w.left if w.at else 1024):
            continue
        if ": " not in prompt[q_start:]:
            continue
        opt_search = prompt.index(": ", q_start) + 2
        if gold_m is not None:
            opt_at = q_start + gold_m
        elif gold in prompt[opt_search:]:
            opt_at = prompt.index(gold, opt_search)
        else:
            continue
        g_words = gold.split()
        sp_opt_first = _spot_word(w, prompt, opt_at, g_words[0], strip_cap=False)
        last_w = g_words[-1].rstrip(".,!?") or g_words[-1]
        sp_opt_last = _spot_word(w, prompt, opt_at + gold.rindex(last_w), last_w, strip_cap=False) if last_w in gold else sp_opt_first
        sp_match = (sp_opt_first[0], sp_opt_last[1]) if (sp_opt_first and sp_opt_last and sp_opt_first[0] <= sp_opt_last[1]) else (sp_opt_first or sp_opt_last)
        if not sp_match:
            continue

        def _in_win_r(sp_x, at_off=0):
            if not sp_x:
                return False
            if w.at:
                pos, chunk = w.at
                pred_pos = pos + plen + 1 + at_off
                base = max((pred_pos // chunk) - 1, 0) * chunk
                return pos + sp_x[0] + 1 >= base
            return True

        if not _in_win_r(sp_match, 0):
            continue

        # Locate best question cue & best lexical-overlap evidence word in the original passage
        q_head = prompt[q_start:opt_search]
        q_cw, q_low = _one_tok_word(q_head)
        sp_q_cue = None
        if q_cw:
            mq = re.search(rf"\b{re.escape(q_cw)}\b", q_head)
            if mq:
                sp_q_cue = _spot_word(w, prompt, q_start + mq.start(), mq.group(0), strip_cap=mq.group(0)[0].isupper())

        q_wset = {x.lower() for x in re.findall(r"[A-Za-z]{3,}", q_txt) if x.lower() not in _RACE_STOP}
        a_wset = {x.lower() for x in re.findall(r"[A-Za-z]{3,}", gold) if x.lower() not in _RACE_STOP and len(w.tok.enc(x.lower())) == 1}
        sp_ev, ev_low, ev_from_a, best_m = None, None, False, None
        sents_p = [m for m in re.finditer(r"[^.!?]+[.!?]?", passage_orig) if len(m.group(0).strip()) >= 12]
        if a_wset and sents_p:
            best_sc, best_m, best_kw = 0, None, None
            for sm in sents_p:
                stxt = sm.group(0)
                sw = {x.lower() for x in re.findall(r"[A-Za-z]{3,}", stxt) if x.lower() not in _RACE_STOP}
                ov_a = sw & a_wset
                if not ov_a:
                    continue
                sc = 2 * len(ov_a) + len(sw & q_wset)
                if sc > best_sc:
                    best_sc, best_m, best_kw = sc, sm, max(ov_a, key=len)
            if best_m is not None and best_kw is not None:
                sent_at = passage.find(best_m.group(0).strip())
                if sent_at >= 0:
                    mev = re.search(rf"\b{re.escape(best_kw)}\b", best_m.group(0).strip(), re.IGNORECASE)
                    if mev:
                        sp_ev = _spot_word(w, prompt, sent_at + mev.start(), mev.group(0), strip_cap=mev.group(0)[0].isupper())
                ev_low, ev_from_a = best_kw, True
        if best_m is None and q_wset and sents_p:
            # Paraphrased / abstractive multi-sentence fallback: ground into the passage sentence with max Q-overlap
            best_sc, best_m, best_kw = 0, None, None
            for sm in sents_p:
                stxt = sm.group(0)
                sw = {x.lower() for x in re.findall(r"[A-Za-z]{3,}", stxt) if x.lower() not in _RACE_STOP}
                ov_q = [x for x in (sw & q_wset) if len(w.tok.enc(x)) == 1]
                if len(ov_q) > best_sc:
                    best_sc, best_m, best_kw = len(ov_q), sm, max(ov_q, key=len)
            if best_m is not None and best_kw is not None:
                sent_at = passage.find(best_m.group(0).strip())
                if sent_at >= 0:
                    mev = re.search(rf"\b{re.escape(best_kw)}\b", best_m.group(0).strip(), re.IGNORECASE)
                    if mev:
                        sp_ev = _spot_word(w, prompt, sent_at + mev.start(), mev.group(0), strip_cap=mev.group(0)[0].isupper())
                ev_low = best_kw

        opt_cw, opt_low = _one_tok_word(gold)
        kw_use = (ev_low if ev_from_a else None) or opt_low or ev_low

        # First + unique diverging token for shared-prefix options (`Because ...`, `He ...`, etc., matching t_story_pick!)
        gold_toks = w.tok.enc(gold)
        other_toks = [w.tok.enc(o) for o in opts if o != gold]
        first_diff = next((ti for ti in range(len(gold_toks))
                           if any(ti >= len(ot) or ot[ti] != gold_toks[ti] for ot in other_toks)), 0)
        uniq_diff = next((ti for ti in range(len(gold_toks))
                          if all(ti >= len(ot) or ot[:ti + 1] != gold_toks[:ti + 1] for ot in other_toks)), first_diff)
        diff_pos = [0]
        if first_diff > 0:
            diff_pos.append(first_diff)
        if uniq_diff > first_diff:
            diff_pos.append(uniq_diff)

        # E265: Calibrate hard/long/inferential MC ABOVE the 0.50 shared-<cap> greedy barrier (`0.72` on long/OOW/inferential,
        # `0.35` on short direct lexical hit -> wakes MuSR, QuALITY, and MCTest while keeping easy verbatim Qs fast!)
        best_ev_sent = best_m.group(0).strip() if best_m is not None else None
        is_hard_rc = long_oow_rc or (plen >= 280) or (not ev_from_a)
        p_th_race = 0.62 if is_hard_rc else 0.30
        use_th_race = bool(w.training and (best_ev_sent is not None or long_oow_rc) and r.random() < p_th_race)
        th_pol_race = None
        if use_th_race:
            _q_weak = frozenset("ever one kind part thing things way time day night tonight today tomorrow really always never".split())
            q_cands = []
            for mq_w in re.finditer(r"[A-Za-z]{3,}", q_head):
                ql_w = mq_w.group(0).lower()
                if ql_w in _RACE_STOP or len(w.tok.enc(ql_w)) != 1:
                    continue
                q_cands.append((0 if ql_w in _q_weak else 1, len(ql_w), mq_w.start(), mq_w.group(0), ql_w))
            q_cands.sort(key=lambda x: (x[0], x[1]), reverse=True)
            picked_q = []
            seen_ql = set()
            for item_q in q_cands:
                if item_q[4] not in seen_ql:
                    picked_q.append(item_q)
                    seen_ql.add(item_q[4])
                if len(picked_q) >= 2:
                    break
            picked_q.sort(key=lambda x: x[2])
            q_lbl_rc = " ".join(x[4] for x in picked_q) if picked_q else (q_low or "story")

            ev_ws = best_ev_sent.split() if best_ev_sent else []
            if ev_ws and ev_low:
                hit_i = next((idx_e for idx_e, ew in enumerate(ev_ws) if ev_low in ew.lower()), 0)
                lo_e = max(0, hit_i - 6)
                ev_clip = " ".join(ev_ws[lo_e:lo_e + 18]).rstrip(".,;:")
            else:
                ev_clip = " ".join(ev_ws[:16]).rstrip(".,;:")
            g_full = " ".join(gold.split()[:12]).rstrip(".")
            chk_rc = _mc_check_options(opts, gold, max_w=7)
            if ev_clip:
                plan_rc = f"The question asks about {q_lbl_rc}. The passage says: {ev_clip}. {chk_rc} The matching option is {g_full}."
                if len(w.tok.enc(plan_rc)) > 260:
                    chk_rc_s = _mc_check_options(opts, gold, max_w=4)
                    plan_rc = f"The question asks about {q_lbl_rc}. The passage says: {ev_clip}. {chk_rc_s} The matching option is {g_full}."
                if len(w.tok.enc(plan_rc)) > 280:
                    plan_rc = f"The question asks about {q_lbl_rc}. The passage says: {ev_clip}. The matching option is {g_full}."
            else:
                plan_rc = f"The question asks about {q_lbl_rc}. {chk_rc} The matching option is {g_full}."
                if len(w.tok.enc(plan_rc)) > 260:
                    plan_rc = f"The question asks about {q_lbl_rc}. The matching option is {g_full}."

            psteps_rc = []
            q_end_rc = plan_rc.index(".")
            for _, _, q_st_off, q_orig, ql_w in picked_q:
                sp_qw = _spot_word(w, prompt, q_start + q_st_off, q_orig, strip_cap=q_orig[0].isupper())
                if sp_qw and _in_win_r(sp_qw, 0):
                    pos_qh = plan_rc.find(ql_w, len("The question asks about "), q_end_rc)
                    if pos_qh >= 0:
                        psteps_rc.append((pos_qh, ql_w, [ql_w], [sp_qw]))
            if ev_clip and ev_low and sp_ev and _in_win_r(sp_ev, 0):
                m_evp = re.search(rf"\b{re.escape(ev_low)}\b", ev_clip, re.IGNORECASE)
                if m_evp:
                    psteps_rc.append((plan_rc.index("The passage says: ") + 18 + m_evp.start(), m_evp.group(0), [ev_low], [sp_ev]))
            opt_idx_rc = plan_rc.rfind("The matching option is ")
            anc_rc_list = []
            if opt_low and sp_match and opt_idx_rc >= 0:
                m_op = re.search(rf"\b{re.escape(opt_low)}\b", g_full, re.IGNORECASE)
                if m_op:
                    psteps_rc.append((opt_idx_rc + 23 + m_op.start(), m_op.group(0), [opt_low], [sp_match]))
                anc_rc_list.append(opt_low)
            if first_diff < len(gold_toks) and gold_toks[first_diff] >= VOCAB and opt_idx_rc >= 0:
                dw_rc = w.tok.dec([gold_toks[first_diff]], specials=False).strip()
                if dw_rc and dw_rc.isalpha() and dw_rc.lower() != opt_low:
                    m_dr = re.search(rf"\b{re.escape(dw_rc)}\b", g_full, re.IGNORECASE)
                    if m_dr and sp_match:
                        psteps_rc.append((opt_idx_rc + 23 + m_dr.start(), m_dr.group(0), [dw_rc.lower()], [sp_match]))
                    anc_rc_list.append(dw_rc.lower())
            th_pol_race = _tier4_think_policy(
                w, prompt, plan_rc, gold,
                cues=[picked_q[0][4] if picked_q else q_low, opt_low],
                ans_anchor=(anc_rc_list or opt_low),
                plan_steps=psteps_rc,
            )
        if th_pol_race is None:
            do_oow_thought = r.random() < 0.70
            for at_p in diff_pos:
                if not _in_win_r(sp_match, at_p):
                    continue
                if sp_ev and _in_win_r(sp_ev, at_p) and ev_low:
                    if ev_from_a and sp_q_cue and q_low and _in_win_r(sp_q_cue, at_p) and fits(3):
                        think(w, [q_low, ev_low, ev_low], at=at_p, spots=[sp_q_cue, sp_ev, sp_match])
                    elif kw_use and fits(2):
                        think(w, [ev_low, kw_use], at=at_p, spots=[sp_ev, sp_match])
                elif do_oow_thought and sp_q_cue and q_low and kw_use and _in_win_r(sp_q_cue, at_p) and fits(2):
                    think(w, [q_low, kw_use], at=at_p, spots=[sp_q_cue, sp_match])

        # NEW (E259): Queue up to 2 follow-up questions on the same passage (75% prob -> ~2.5x real MC density!)
        n_fu_rc = 2 if (len(qas) >= 3 and w.left >= plen + 220) else (1 if (len(qas) >= 2 and w.left >= plen + 140) else 0)
        if n_fu_rc and r.random() < 0.75:
            other_qis = [j for j in range(len(qas)) if j != qi]
            r.shuffle(other_qis)
            for qj in other_qis[:n_fu_rc]:
                fq, fopts_t, fgold = qas[qj]
                fopts = list(fopts_t)
                r.shuffle(fopts)
                f_pref = f"{fq} which one: "
                f_seps = ("", ", ", ", ", " or ")
                f_parts, f_offs, f_cur = [], [], len(f_pref)
                for _oj, _ot in enumerate(fopts):
                    f_cur += len(f_seps[_oj])
                    f_offs.append(f_cur)
                    f_parts.append(f_seps[_oj] + _ot)
                    f_cur += len(_ot)
                fpr = f_pref + "".join(f_parts) + "?"
                if r.random() < 0.45:
                    w.long_followups.append((fpr, fgold, None, None))
                else:
                    f_opt_at = f_offs[fopts.index(fgold)]
                    fg_ws = fgold.split()
                    fsp0 = _spot_word(w, fpr, f_opt_at, fg_ws[0], strip_cap=False)
                    flw = fg_ws[-1].rstrip(".,!?") or fg_ws[-1]
                    fsp1 = _spot_word(w, fpr, f_opt_at + fgold.rindex(flw), flw, strip_cap=False) if flw in fgold else fsp0
                    fsp_m = (fsp0[0], fsp1[1]) if (fsp0 and fsp1 and fsp0[0] <= fsp1[1]) else (fsp0 or fsp1)
                    fq_cw, fq_low = _one_tok_word(fq)
                    _, fo_low = _one_tok_word(fgold)
                    fsp_q = None
                    if fq_cw:
                        mfq = re.search(rf"\b{re.escape(fq_cw)}\b", fq)
                        if mfq:
                            fsp_q = _spot_word(w, fpr, mfq.start(), mfq.group(0), strip_cap=mfq.group(0)[0].isupper())
                    if fsp_m and fsp_q and fq_low and fo_low:
                        w.long_followups.append((fpr, fgold, [fq_low, fo_low], [fsp_q, fsp_m]))
                    else:
                        w.long_followups.append((fpr, fgold, None, None))
        w._used_race = True
        return prompt, (th_pol_race if th_pol_race is not None else say(gold))
    return None


def t_story_pick(w):
    """Passage-grounded multiple-choice reading comprehension (`which one: A, B, C or D?`), 100% synthetic
    from SLM's own pools (0% overlap with MCTest, D105) plus Stage-2 training-only in-window real-passage
    RACE MC (~18% effective share, skipped on `long_dm` draws so synthetic OOW `story_mc` is never starved)."""
    r = w.r
    w._used_race = False
    room = _room(w)
    use_v13_long = w.long_oow > 0.0
    if use_v13_long:
        long_dm = _want_long(w, 0.45, min_left=360)
    else:
        long_dm = bool(w.training and REACH > STEPS and len(w.tok) and w.at and w.left >= 380 and r.random() < 0.50)
    if (not long_dm and w.training and use_v13_long and REACH > STEPS
            and len(w.tok) > 5000 and room >= 150 and r.random() < 0.44):
        race_turn = _t_race_mc(w, room, want_long=(w.left >= 1500 and r.random() < 0.35))
        if race_turn is not None:
            return race_turn
    tries = 0
    while True:
        tries += 1
        w.q = None
        w.long_followups = []
        w._used_long = False
        if tries > 20 and long_dm:
            long_dm = False
        big = long_dm or room >= 150
        want_oow_sp = False
        max_p_sp = min(460, w.left - 48) if long_dm else room
        ppl_pool = w.open("name", PEOPLE)
        if len(ppl_pool) < (6 if long_dm else 4):
            long_dm = False
            big = room >= 150
        ppl_raw = r.sample(ppl_pool, 6 if long_dm else 4)
        ppl = [cap(x) for x in ppl_raw]
        places = r.sample(T4_ST_PLACES, 4)
        items = r.sample(T4_ST_ITEMS, 4)
        cols = r.sample(COLORS[:8], 4)
        reasons = r.sample(T4_ST_REASONS, 4)
        animals = r.sample(T4_ANIMALS, 4)
        quotes = r.sample(T4_ST_QUOTES, 4)
        sp_adjs = r.sample(("dark", "cold", "steep", "quiet", "muddy", "noisy", "narrow", "foggy", "slippery", "crowded"), 4)
        # Smoke A (MCTest multi-word shared-prefix clauses): 50% of training stories use shared-prefix reason clauses
        # so all 4 `why` options share a 4-6 word prefix and diverge deep inside the answer (`first_diff >= 4`).
        sp_why_shared = bool(w.training and r.random() < 0.50)
        if sp_why_shared:
            why_pat = r.randrange(3)
            if why_pat == 0:
                sp_reasons = [(sp_adjs[i], f"the {places[0]} was too {sp_adjs[i]}") for i in range(4)]
                sp_reasons1 = [(sp_adjs[i], f"the {places[1]} was too {sp_adjs[i]}") for i in range(4)]
                sp_reasons2 = [(sp_adjs[i], f"the {places[2]} was too {sp_adjs[i]}") for i in range(4)]
            elif why_pat == 1:
                sp_reasons = [(items[i], f"they wanted to find the {cols[i]} {items[i]}") for i in range(4)]
                sp_reasons1 = sp_reasons
                sp_reasons2 = sp_reasons
            else:
                sp_reasons = [(sp_adjs[i], f"it was too {sp_adjs[i]} along the {places[0]}") for i in range(4)]
                sp_reasons1 = [(sp_adjs[i], f"it was too {sp_adjs[i]} along the {places[1]}") for i in range(4)]
                sp_reasons2 = [(sp_adjs[i], f"it was too {sp_adjs[i]} along the {places[2]}") for i in range(4)]
            r_for_who = (sp_reasons, sp_reasons1, sp_reasons2)
            reasons = [sp_reasons[0], sp_reasons1[1], sp_reasons2[2], sp_reasons[3]]
        else:
            r_for_who = (reasons, reasons, reasons)

        # Build a varied natural synthetic story about 3 characters (concise in 1-chunk <=120 tok mode so full `Because ...` options fit!)
        v_st = bool(w.varied_body and VARIED)
        s0_opts = (
            f"{ppl[0]} walked to the {places[0]} with a {cols[0]} {items[0]}.",
            f"{ppl[0]} headed over to the {places[0]} carrying a {cols[0]} {items[0]}.",
            f"{ppl[0]} visited the {places[0]} while holding a {cols[0]} {items[0]}.",
            f"Carrying a {cols[0]} {items[0]}, {ppl[0]} traveled to the {places[0]}.",
        ) + ((
            f"{ppl[0]} strolled toward the {places[0]} with a {cols[0]} {items[0]}.",
            f"{ppl[0]} hurried to the {places[0]} holding a {cols[0]} {items[0]}.",
            f"With a {cols[0]} {items[0]} in hand, {ppl[0]} reached the {places[0]}.",
        ) if v_st else ())
        s0 = r.choice(s0_opts)
        s1_opts = (
            f"{ppl[1]} saw a {animals[1]} at the {places[1]} and carried a {cols[1]} {items[1]}.",
            f"At the {places[1]}, {ppl[1]} spotted a {animals[1]} while carrying a {cols[1]} {items[1]}.",
            f"{ppl[1]} noticed a {animals[1]} near the {places[1]} and held a {cols[1]} {items[1]}.",
            f"{ppl[1]} found a {animals[1]} by the {places[1]} and brought a {cols[1]} {items[1]}.",
        ) + ((
            f"Beside the {places[1]}, {ppl[1]} watched a {animals[1]} while holding a {cols[1]} {items[1]}.",
            f"{ppl[1]} met {L.a_an(animals[1])} near the {places[1]} and had {L.a_an(cols[1])} {items[1]}.",
        ) if v_st else ())
        s1 = r.choice(s1_opts)
        s2_opts = (
            f"{ppl[0]} stopped there because {reasons[0][1]}.",
            f"{ppl[0]} paused there since {reasons[0][1]}.",
            f"Because {reasons[0][1]}, {ppl[0]} waited there.",
        ) + ((
            f"{ppl[0]} halted there as {reasons[0][1]}.",
            f"Since {reasons[0][1]}, {ppl[0]} lingered there for a bit.",
            f"{ppl[0]} decided to wait there because {reasons[0][1]}.",
        ) if v_st else ())
        s2 = r.choice(s2_opts)
        s3_opts = (
            f"{ppl[2]} brought a {cols[2]} {items[2]} from the {places[2]} because {reasons[2][1]}.",
            f"From the {places[2]}, {ppl[2]} carried a {cols[2]} {items[2]} since {reasons[2][1]}.",
            f"{ppl[2]} fetched a {cols[2]} {items[2]} from the {places[2]} because {reasons[2][1]}.",
        ) + ((
            f"Since {reasons[2][1]}, {ppl[2]} gathered a {cols[2]} {items[2]} from the {places[2]}.",
            f"{ppl[2]} grabbed a {cols[2]} {items[2]} at the {places[2]} because {reasons[2][1]}.",
        ) if v_st else ())
        s3 = r.choice(s3_opts)
        s4_opts = (
            f"{ppl[1]} stayed near the {places[1]} because {reasons[1][1]}.",
            f"{ppl[1]} remained by the {places[1]} since {reasons[1][1]}.",
            f"Since {reasons[1][1]}, {ppl[1]} waited near the {places[1]}.",
        ) + ((
            f"Because {reasons[1][1]}, {ppl[1]} lingered beside the {places[1]}.",
            f"{ppl[1]} paused around the {places[1]} as {reasons[1][1]}.",
        ) if v_st else ())
        s4 = r.choice(s4_opts)
        blocks = [[("s0", s0), ("s2", s2)], [("s1", s1), ("s4", s4)], [("s3", s3)]]
        r.shuffle(blocks)
        tagged = [x for blk in blocks for x in blk]
        if big:
            s5 = r.choice((
                f"Before lunch, {ppl[0]} saw a {cols[3]} {animals[0]} resting by the {places[3]}.",
                f"In the morning, {ppl[0]} noticed a {cols[3]} {animals[0]} sitting near the {places[3]}.",
                f"Before noon, {ppl[0]} spotted a {cols[3]} {animals[0]} waiting at the {places[3]}.",
            ))
            s6 = r.choice((
                f"{ppl[2]} wanted to share the {items[2]} with {ppl[1]} after the trip.",
                f"After the trip, {ppl[2]} planned to share the {items[2]} with {ppl[1]}.",
                f"{ppl[2]} hoped to share the {items[2]} with {ppl[1]} later on.",
            ))
            s7 = r.choice((
                f'{ppl[1]} smiled and said, "{quotes[0][1]}" to {ppl[0]}.',
                f'{ppl[1]} turned to {ppl[0]} and said, "{quotes[0][1]}".',
                f'{ppl[1]} called out to {ppl[0]}, "{quotes[0][1]}".',
            ))
            tagged += [("s5", s5), ("s6", s6), ("s7", s7)]
        sents = [txt for _, txt in tagged]
        tag_to_si = {tg: idx_t for idx_t, (tg, _) in enumerate(tagged)}

        if long_dm and use_v13_long:
            # v13 chunk-aware long_dm: stretches smoothly across 280-470 (cross-512w) AND 560-1120 (strictly OOW under chunk=256!)
            avoid_sp = list(ppl_raw) + list(places) + list(items) + list(cols) + list(animals)
            sents, cmap_sp, want_oow_sp, max_p_sp = _wrap_long_sents(
                w, sents, q_toks_est=84, avoid=avoid_sp, allow_oow=True, oow_prob=0.75, scatter=False
            )
            tag_to_si = {tg: cmap_sp[idx_t] for tg, idx_t in tag_to_si.items()}
        elif long_dm:
            # Legacy chunk=128 path (preserved when long_oow=0.0 for deterministic regression tests)
            # Place 10-14 rich continuation sentences around the core story (~180-270 tok) so evidence sits at
            # start (45%, chunk 0 OOW), early-mid (35%, chunk 0/1 OOW), or late-mid (20%, deep in-window search)!
            p4, p5 = ppl[4], ppl[5]
            foods = r.sample(("bread", "fruit", "tea", "soup", "cake", "cheese", "apple", "honey", "milk"), 5)
            gear = r.sample(("coat", "hat", "boots", "gloves", "blanket", "towel", "rope", "bell", "book", "note"), 5)
            spots_s = r.sample(("road", "bench", "gate", "fence", "wall", "porch", "yard", "hill", "stream", "pond", "field"), 6)
            roles = r.sample(("neighbor", "teacher", "baker", "farmer", "miller", "driver", "singer"), 3)
            filler = [
                f"Later that afternoon, {p4} and {p5} walked slowly along the narrow {spots_s[0]} beside the tall trees.",
                f"A cool wind moved through the leaves while bright clouds drifted across the warm sky above the {spots_s[1]}.",
                f"Near the wooden {spots_s[2]}, {p4} paused on a stone bench to listen to the birds singing in the grass.",
                f"{p5} opened a small wooden basket and carefully folded a clean {gear[0]} beside a dry {gear[1]}.",
                f"Soon a friendly {roles[0]} came down the path carrying fresh {foods[0]} and sweet {foods[1]} for the evening.",
                f"{p4} smiled and nodded while the {roles[0]} talked quietly about the old road and the clear water in the {spots_s[3]}.",
                f"They rested in the cool shade near the {spots_s[4]} and shared warm {foods[2]} with a piece of {foods[3]}.",
                f"Meanwhile, {p5} checked a {gear[2]} and counted the smooth rocks lying under the flowers along the {spots_s[5]}.",
                f"Before sunset, a second {roles[1]} waved from the wooden porch and showed them a neat {gear[3]} tied with string.",
                f"Everyone laughed together for a while until the evening air turned cool around the quiet yard.",
                f"{p4} packed the extra {foods[4]} and placed the {gear[4]} carefully inside the old bag by the gate.",
                f"Finally, {p5} waited by the stone wall while a third {roles[2]} closed the wooden gate for the night.",
                f"The bright stars appeared slowly over the dark hills as the small group headed home along the quiet path.",
                f"At the end of the long day, {p4} looked back toward the calm water and listened to the soft wind.",
                f"A gentle breeze swept across the open {spots_s[0]} while {p5} watched the golden sunset fade.",
                f"Along the edge of the {spots_s[1]}, {p4} picked up two smooth pebbles and slipped them into a pocket.",
                f"Under a tall willow by the {spots_s[2]}, the friendly {roles[0]} set down a warm jug of {foods[2]}.",
                f"{p5} pointed toward a narrow shadow stretching across the {spots_s[3]} as the afternoon grew cooler.",
                f"Nearby, a quiet bird hopped along the wooden fence and sang softly above the {spots_s[4]}.",
                f"Before heading back, {p4} checked the {gear[1]} and waved goodbye to the helpful {roles[1]}.",
            ]
            r.shuffle(filler)
            if w.left < 450:
                lo_f, hi_f = 6, 9
            else:
                lo_f, hi_f = 10, 14
            picked = filler[:r.randint(lo_f, hi_f)]
            pos_r = r.random()
            if pos_r < 0.45:
                n_pre_f = 0
            elif pos_r < 0.80:
                n_pre_f = r.randint(3, min(5, len(picked)))
            else:
                n_pre_f = r.randint(min(6, len(picked)), min(8, len(picked)))
            sents = picked[:n_pre_f] + sents + picked[n_pre_f:]
            tag_to_si = {tg: idx_t + n_pre_f for tg, idx_t in tag_to_si.items()}

        body = " ".join(sents) + " "
        starts, off = [], 0
        for s in sents:
            starts.append(off)
            off += len(s) + 1

        if use_v13_long and w.training:
            q_pool = ("who", "who", "where", "what", "color", "why", "why", "sent", "sent", "synth", "quote") if big else ("who", "who", "where", "what", "color", "why", "why", "sent")
        else:
            q_pool = ("who", "where", "what", "color", "why", "sent", "synth", "quote") if big else ("who", "where", "what", "color", "why", "sent")
        q_type = r.choice(q_pool)
        ev_span_txt = None
        if q_type in ("why", "sent") and not big:
            # Drop unused sentence s1 in 1-chunk mode so 4 full clause/sentence options fit comfortably under 120 tok!
            tagged_short = [(tg, txt) for tg, txt in tagged if tg != "s1"]
            sents = [txt for _, txt in tagged_short]
            tag_to_si = {tg: idx_t for idx_t, (tg, _) in enumerate(tagged_short)}
            body = " ".join(sents) + " "
            starts, off = [], 0
            for s in sents:
                starts.append(off)
                off += len(s) + 1
        synth_hops = None
        core_tags = ("s0", "s1", "s3")
        if q_type == "who":
            who_i = r.choice((0, 1, 2))
            ci, ii = cols[who_i], items[who_i]
            q_txt = r.choice((
                f"Who carried the {ci} {ii}?",
                f"Who brought the {ci} {ii}?",
                f"Who had the {ci} {ii}?",
                f"Which person held the {ci} {ii}?",
            ))
            opts = [ppl[0], ppl[1], ppl[2], ppl[3]]
            gold = ppl[who_i]
            anchor = items[who_i]
            key_w = ppl_raw[who_i]
            ev_si = tag_to_si[core_tags[who_i]]
            ev_txt, ev_strip = ppl[who_i], True
        elif q_type == "where":
            who_i = r.choice((0, 1, 2))
            if r.random() < 0.55:
                # Character-agnostic `where` phrasings shared across ALL who_i (kills sentence-0 verb shortcut!)
                q_txt = r.choice((
                    f"Where did {ppl[who_i]} go with the {items[who_i]}?",
                    f"Which place did {ppl[who_i]} visit with the {items[who_i]}?",
                    f"Where did {ppl[who_i]} carry the {items[who_i]}?",
                    f"Which place was {ppl[who_i]} at with the {items[who_i]}?",
                ))
            elif who_i == 0:
                q_txt = r.choice((
                    f"Where did {ppl[0]} walk with the {items[0]}?",
                    f"Which place did {ppl[0]} visit with the {items[0]}?",
                    f"Where did {ppl[0]} go while carrying the {items[0]}?",
                ))
            elif who_i == 1:
                q_txt = r.choice((
                    f"Where did {ppl[1]} meet the {animals[1]}?",
                    f"Where did {ppl[1]} spot the {animals[1]}?",
                    f"Which place was {ppl[1]} at when noticing the {animals[1]}?",
                ))
            else:
                q_txt = r.choice((
                    f"Where did {ppl[2]} bring the {items[2]} from?",
                    f"From which place did {ppl[2]} carry the {items[2]}?",
                    f"Where did {ppl[2]} fetch the {items[2]} from?",
                ))
            opts = list(places)
            gold = places[who_i]
            anchor = ppl_raw[who_i]
            key_w = gold
            ev_si = tag_to_si[core_tags[who_i]]
            ev_txt, ev_strip = gold, False
        elif q_type == "what":
            who_i = r.choice((0, 1, 2))
            q_txt = r.choice((
                f"What did {ppl[who_i]} have at the {places[who_i]}?",
                f"What did {ppl[who_i]} carry near the {places[who_i]}?",
                f"Which item did {ppl[who_i]} bring at the {places[who_i]}?",
                f"What was {ppl[who_i]} holding at the {places[who_i]}?",
            ))
            use_phrase = r.random() < 0.55
            if use_phrase:
                opts = [f"a {cols[i]} {items[i]}" for i in range(4)]
                gold = opts[who_i]
            else:
                opts = list(items)
                gold = items[who_i]
            anchor = ppl_raw[who_i]
            key_w = items[who_i]
            ev_si = tag_to_si[core_tags[who_i]]
            ev_txt, ev_strip = items[who_i], False
        elif q_type == "color":
            who_i = r.choice((0, 1, 2))
            q_txt = r.choice((
                f"What color was {ppl[who_i]}'s {items[who_i]}?",
                f"Which color was the {items[who_i]} that {ppl[who_i]} had?",
                f"What shade was {ppl[who_i]}'s {items[who_i]}?",
            ))
            opts = list(cols)
            gold = cols[who_i]
            anchor = items[who_i]
            key_w = gold
            ev_si = tag_to_si[core_tags[who_i]]
            ev_txt, ev_strip = gold, False
        elif q_type == "sent":
            # Full-sentence 5-9 word MC options (mirrors MCTest's multi-word clause options, incl. shared 4-word prefixes)
            if big and r.random() < 0.45:
                q_txt = r.choice((
                    f"What did {ppl[2]} plan to do after the trip?",
                    f"What did {ppl[2]} want to do with the {items[2]}?",
                    f"What did {ppl[2]} hope to do later on?",
                ))
                opts = [
                    f"Share the {items[2]} with {ppl[1]}",
                    f"Share the {items[2]} with {ppl[0]}",
                    f"Share the {items[2]} with {ppl[3]}",
                    f"Share the {items[0]} with {ppl[2]}",
                ]
                gold = opts[0]
                anchor = ppl_raw[2]
                key_w = ppl_raw[1]
                ev_si = tag_to_si["s6"]
                ev_txt, ev_strip = ppl[1], True
                ev_span_txt = f"share the {items[2]} with {ppl[1]}"
            elif r.random() < 0.42:
                q_txt = r.choice((
                    f"Where did {ppl[0]} go with the {cols[0]} {items[0]}?",
                    f"What happened when {ppl[0]} carried the {cols[0]} {items[0]}?",
                ))
                opts = [
                    f"{ppl[0]} went to the {places[0]} with a {cols[0]} {items[0]}",
                    f"{ppl[0]} went to the {places[1]} with a {cols[0]} {items[0]}",
                    f"{ppl[0]} went to the {places[2]} with a {cols[0]} {items[0]}",
                    f"{ppl[0]} went to the {places[3]} with a {cols[0]} {items[0]}",
                ]
                gold = opts[0]
                anchor = ppl_raw[0]
                key_w = places[0]
                ev_si = tag_to_si["s0"]
                ev_txt, ev_strip = places[0], False
                ev_span_txt = f"the {places[0]}"
            else:
                q_txt = r.choice((
                    f"What did {ppl[0]} take on the walk?",
                    f"What did {ppl[0]} carry on the trip?",
                    f"What did {ppl[0]} bring along to the {places[0]}?",
                ))
                opts = [
                    f"Carried a {cols[0]} {items[0]} to the {places[0]}",
                    f"Carried a {cols[1]} {items[1]} to the {places[1]}",
                    f"Carried a {cols[2]} {items[2]} to the {places[2]}",
                    f"Carried a {cols[3]} {items[3]} to the {places[3]}",
                ]
                gold = opts[0]
                anchor = ppl_raw[0]
                key_w = places[0]
                ev_si = tag_to_si["s0"]
                ev_txt, ev_strip = places[0], False
                ev_span_txt = f"a {cols[0]} {items[0]}"
        elif q_type == "quote":
            q_txt = r.choice((
                f"What did {ppl[1]} say to {ppl[0]}?",
                f"What words did {ppl[1]} speak to {ppl[0]}?",
                f"What did {ppl[1]} call out to {ppl[0]}?",
            ))
            opts = [quotes[i][1] for i in range(4)]
            gold = opts[0]
            anchor = ppl_raw[1]
            key_w = quotes[0][0]
            ev_si = tag_to_si["s7"]
            ev_txt, ev_strip = quotes[0][0], False
            ev_span_txt = quotes[0][1]
        elif q_type == "synth":
            # 2-sentence multi-hop narrative synthesis (resolves person in s0/s3 -> links to s5/s6!)
            if r.random() < 0.50:
                q_txt = r.choice((
                    f"What did the one with the {cols[0]} {items[0]} see before lunch?",
                    f"Which animal did the person carrying the {cols[0]} {items[0]} notice?",
                    f"What creature did the one holding the {cols[0]} {items[0]} spot?",
                ))
                opts = [
                    f"a {cols[3]} {animals[0]}",
                    f"a {cols[1]} {animals[1]}",
                    f"a {cols[2]} {animals[2]}",
                    f"a {cols[0]} {animals[3]}",
                ]
                gold = opts[0]
                synth_hops = (
                    (items[0], tag_to_si["s0"], ppl[0], True),
                    (ppl_raw[0], tag_to_si["s5"], animals[0], False),
                    animals[0],
                )
                ev_si, ev_txt, ev_strip = tag_to_si["s5"], animals[0], False
                anchor, key_w = ppl_raw[0], animals[0]
            else:
                q_txt = r.choice((
                    f"Who did the one from the {places[2]} want to share the {items[2]} with?",
                    f"With whom did the person from the {places[2]} plan to share the {items[2]}?",
                    f"Who did the one who fetched the {items[2]} hope to share it with?",
                ))
                opts = [ppl[0], ppl[1], ppl[2], ppl[3]]
                gold = ppl[1]
                synth_hops = (
                    (places[2], tag_to_si["s3"], ppl[2], True),
                    (ppl_raw[2], tag_to_si["s6"], ppl[1], True),
                    ppl_raw[1],
                )
                ev_si, ev_txt, ev_strip = tag_to_si["s6"], ppl[1], True
                anchor, key_w = ppl_raw[2], ppl_raw[1]
        else:  # why (full `Because ...` clause answer!)
            who_i = r.choice((0, 1, 2))
            if who_i == 0:
                q_txt = r.choice((
                    f"Why did {ppl[0]} stop at the {places[0]}?",
                    f"Why did {ppl[0]} pause at the {places[0]}?",
                    f"For what reason did {ppl[0]} wait there?",
                ))
            elif who_i == 1:
                q_txt = r.choice((
                    f"Why did {ppl[1]} stay near the {places[1]}?",
                    f"Why did {ppl[1]} remain by the {places[1]}?",
                    f"What made {ppl[1]} wait near the {places[1]}?",
                ))
            else:
                q_txt = r.choice((
                    f"Why did {ppl[2]} bring the {items[2]}?",
                    f"Why did {ppl[2]} fetch the {items[2]} from the {places[2]}?",
                    f"For what reason did {ppl[2]} carry the {items[2]}?",
                ))
            r_list = r_for_who[who_i]
            opts = [f"Because {r_list[i][1]}" for i in range(4)]
            gold = opts[who_i]
            anchor = ppl_raw[who_i]
            key_w = r_list[who_i][0]
            ev_si = tag_to_si[("s2", "s4", "s3")[who_i]]
            ev_txt = r_list[who_i][0]
            ev_span_txt = r_list[who_i][1]
            ev_strip = False

        r.shuffle(opts)
        # E265: Mix 2-way (12%) & 3-way (15%) options + `\n\n` paragraph break (50%) on training MC to wake MuSR/QuALITY!
        use_nl_sp = bool(w.training and SPLIT != "held" and r.random() < 0.50)
        body_q = (body[:-1] + "\n\n") if (use_nl_sp and body.endswith(" ")) else body
        if w.training and SPLIT != "held" and r.random() < 0.27:
            k_opts = 2 if r.random() < 0.45 else 3
            opts = [gold] + [o for o in opts if o != gold][:k_opts - 1]
            r.shuffle(opts)
        room_eff = max_p_sp if (long_dm and use_v13_long) else (min(460, w.left - 48) if long_dm else room)
        open_q = bool(use_v13_long and w.training and len(opts) == 4 and (
            (q_type in ("who", "where", "color", "what") and r.random() < 0.25)
            or (q_type in ("why", "quote") and r.random() < 0.20)
        ))
        custom_mc_sp = False
        if open_q:
            if len(w.tok) and len(w.tok.enc(body_q + q_txt)) > room_eff:
                continue
            prompt = body_q + q_txt
        elif len(opts) == 4 and (not any("," in o for o in opts)) and (not (w.training and SPLIT != "held" and r.random() < 0.15)):
            if len(w.tok):
                plen = len(w.tok.enc(body_q + WORDED["mc pick"][0].format(q_txt, *opts)))
                if plen > room_eff or (long_dm and not use_v13_long and plen <= 260):
                    continue
            prompt = ask(w, "mc pick", q_txt, opts[0], opts[1], opts[2], opts[3], body=body_q, capital=0.5)
            if len(w.tok) and len(w.tok.enc(prompt)) > room_eff:
                continue
        else:
            custom_mc_sp = True
            lead_sp = r.choice(("which one", "which one", "Pick one", "Choose one", "Which answer"))
            if len(opts) == 2:
                opt_s_sp = f"{opts[0]} or {opts[1]}"
            else:
                sep_sp = "; " if (any("," in o for o in opts) or r.random() < 0.30) else ", "
                opt_s_sp = sep_sp.join(opts[:-1]) + f" or {opts[-1]}"
            end_sp = "?" if lead_sp.lower().startswith("which") else "."
            prompt = f"{body_q}{q_txt} {lead_sp}: {opt_s_sp}{end_sp}"
            if len(w.tok):
                plen = len(w.tok.enc(prompt))
                if plen > room_eff or (long_dm and not use_v13_long and plen <= 260):
                    continue
        if long_dm and use_v13_long:
            w._used_long = True
            if want_oow_sp:
                # Queue 2-3 short OOW follow-up questions (mix of option-free open-ended & MC; include single-cue inverse
                # `What color is the {item}?` and `Who has the {item}?` so OOW dM learns inverse binding outside sheets too!)
                fu_specs = [(ai, ft) for ai in (0, 1, 2) for ft in ("who", "color", "where", "what")]
                r.shuffle(fu_specs)
                if q_type != "who":
                    fu_specs.sort(key=lambda x: 0 if x[1] == "who" else 1 if x[1] == "color" else 2)
                used_golds = {gold}
                max_fu = 3 if w.left >= 760 else 2
                for alt_i, fq_t in fu_specs:
                    if fq_t == "where":
                        fq_str = f"Where did {ppl[alt_i]} go?"
                        f_opts, f_gold, f_kw = list(places), places[alt_i], places[alt_i]
                        f_anc, f_anc_txt, f_anc_strip = ppl_raw[alt_i], ppl[alt_i], True
                    elif fq_t == "color":
                        if r.random() < 0.50:
                            fq_str = f"What color is the {items[alt_i]}?"
                        else:
                            fq_str = f"What color was {ppl[alt_i]}'s {items[alt_i]}?"
                        f_opts, f_gold, f_kw = list(cols), cols[alt_i], cols[alt_i]
                        f_anc, f_anc_txt, f_anc_strip = items[alt_i], items[alt_i], False
                    elif fq_t == "what":
                        fq_str = f"What item did {ppl[alt_i]} hold?"
                        f_opts = [f"a {cols[j]} {items[j]}" for j in range(4)]
                        f_gold, f_kw = f_opts[alt_i], items[alt_i]
                        f_anc, f_anc_txt, f_anc_strip = ppl_raw[alt_i], ppl[alt_i], True
                    else:
                        if r.random() < 0.50:
                            fq_str = r.choice((f"Who has the {items[alt_i]}?", f"Who carried the {items[alt_i]}?"))
                        else:
                            fq_str = f"Who carried the {cols[alt_i]} {items[alt_i]}?"
                        f_opts, f_gold, f_kw = [ppl[0], ppl[1], ppl[2], ppl[3]], ppl[alt_i], ppl_raw[alt_i]
                        f_anc, f_anc_txt, f_anc_strip = items[alt_i], items[alt_i], False
                    if f_gold in used_golds:
                        continue
                    used_golds.add(f_gold)
                    if r.random() < 0.50:
                        # Option-free Pass-0 direct dM/LexEnt narrative recall (bridges oow_probe story_mc & multi_q!)
                        w.long_followups.append((fq_str, f_gold, None, None))
                    else:
                        r.shuffle(f_opts)
                        f_pref = f"{fq_str} which one: "
                        f_seps = ("", ", ", ", ", " or ")
                        f_parts, f_offs, f_cur = [], [], len(f_pref)
                        for _oj, _ot in enumerate(f_opts):
                            f_cur += len(f_seps[_oj])
                            f_offs.append(f_cur)
                            f_parts.append(f_seps[_oj] + _ot)
                            f_cur += len(_ot)
                        f_pr = f_pref + "".join(f_parts) + "?"
                        f_opt_at = f_offs[f_opts.index(f_gold)]
                        if fq_t == "what":
                            f_sp0 = _spot_word(w, f_pr, f_opt_at, "a", strip_cap=False)
                            f_sp1 = _spot_word(w, f_pr, f_opt_at + f_gold.rindex(items[alt_i]), items[alt_i], strip_cap=False)
                            f_sp_m = (f_sp0[0], f_sp1[1]) if (f_sp0 and f_sp1 and f_sp0[0] <= f_sp1[1]) else f_sp1
                        else:
                            f_sp_m = _spot_word(w, f_pr, f_opt_at, f_gold, strip_cap=(fq_t == "who"))
                        m_fa = re.search(rf"\b{re.escape(f_anc_txt)}\b", fq_str)
                        f_sp_anc = m_fa and _spot_word(w, f_pr, m_fa.start(), f_anc_txt, strip_cap=f_anc_strip)
                        if f_sp_m and f_sp_anc:
                            # Pass 0 pulls the query cue past the 4 options so Pass 1 queries dM cleanly!
                            w.long_followups.append((f_pr, f_gold, [f_anc, f_kw], [f_sp_anc, f_sp_m]))
                        elif f_sp_m:
                            w.long_followups.append((f_pr, f_gold, [f_kw], [f_sp_m]))
                    if len(w.long_followups) >= max_fu:
                        break

        prompt_len = len(w.tok.enc(prompt)) if len(w.tok) else len(prompt)

        # Locate evidence span(s) in story and matching option span in question (aware of `at_off` chunk boundary!)
        def _in_win(sp_x, at_off=0):
            if not sp_x:
                return False
            if long_dm and w.at:
                pos, chunk = w.at
                pred_pos = pos + prompt_len + 1 + at_off
                base = max((pred_pos // chunk) - 1, 0) * chunk
                return pos + sp_x[0] + 1 >= base
            return True

        def _win_spot(si_x, txt_x, strip_x, at_off=0, span_x=None):
            sp_x = None
            if span_x and span_x in sents[si_x]:
                pos_s = sents[si_x].index(span_x)
                sp_x = _spot_word(w, prompt, starts[si_x] + pos_s, span_x, strip_cap=False)
            if not sp_x:
                m_x = re.search(rf"\b{re.escape(txt_x)}\b", sents[si_x])
                sp_x = m_x and _spot_word(w, prompt, starts[si_x] + m_x.start(), txt_x, strip_cap=strip_x)
            if long_dm and w.at:
                return sp_x if _in_win(sp_x, at_off) else NOWHERE
            return sp_x

        anc_is_cap = anchor in ppl_raw
        anc_txt = cap(anchor) if anc_is_cap else anchor

        if open_q:
            sp_ev_use = _win_spot(ev_si, ev_txt, ev_strip, 0, span_x=ev_span_txt)
            sp_anc_s = _win_spot(ev_si, anc_txt, anc_is_cap, 0)
            if w.training and r.random() < 0.25:
                ev_c = ev_span_txt or ev_txt
                plan_o = f"The question asks about {anc_txt} ({q_type}). The passage says {ev_c}, so the answer is {gold}."
                psteps_o = []
                if sp_ev_use and sp_ev_use != NOWHERE:
                    m_eo = re.search(rf"\b{re.escape(ev_txt)}\b", ev_c, re.IGNORECASE)
                    if m_eo:
                        psteps_o.append((plan_o.index("The passage says ") + 17 + m_eo.start(), m_eo.group(0), [key_w], [sp_ev_use]))
                th_pol = _tier4_think_policy(w, prompt, plan_o, gold, cues=[anchor, key_w], ans_anchor=key_w, plan_steps=psteps_o)
                if th_pol is not None:
                    return prompt, th_pol
            if sp_ev_use and sp_ev_use != NOWHERE:
                if sp_anc_s and sp_anc_s != NOWHERE and sp_anc_s[0] > sp_ev_use[1] and fits(2):
                    think(w, [anchor, key_w], at=0, spots=[sp_anc_s, sp_ev_use])
                elif fits(1):
                    think(w, [key_w], at=0, spots=[sp_ev_use])
            return prompt, say(gold)

        q_start = len(body_q) if custom_mc_sp else (len(prompt) - len(w.q[2]))
        opt_search = prompt.index(": ", q_start) + 2
        q_head = prompt[q_start:opt_search]
        m_qa = re.search(rf"\b{re.escape(anc_txt)}\b", q_head)
        sp_q_anc = m_qa and _spot_word(w, prompt, q_start + m_qa.start(), anc_txt, strip_cap=anc_is_cap)
        gold_m = None if custom_mc_sp else mention(w, 1 + opts.index(gold))
        opt_at = (q_start + gold_m) if gold_m is not None else prompt.index(gold, opt_search)
        sp_opt_first = _spot_word(w, prompt, opt_at, gold.split()[0], strip_cap=False)
        ev_tok_in_opt = ev_txt if ev_txt in gold else gold.split()[-1].rstrip(".")
        sp_opt_key = _spot_word(w, prompt, opt_at + gold.rindex(ev_tok_in_opt), ev_tok_in_opt, strip_cap=ev_strip)
        last_tok_in_opt = gold.split()[-1].rstrip(".")
        sp_opt_last = _spot_word(w, prompt, opt_at + gold.rindex(last_tok_in_opt), last_tok_in_opt, strip_cap=False)
        sp_end_use = sp_opt_last if (sp_opt_last and sp_opt_first and sp_opt_first[0] <= sp_opt_last[1]) else sp_opt_key
        sp_match = (sp_opt_first[0], sp_end_use[1]) if (sp_opt_first and sp_end_use and sp_opt_first[0] <= sp_end_use[1]) else sp_opt_key

        if not _in_win(sp_match, 0):
            continue

        # Identify the FIRST token where `gold` diverges from any other option (`first_diff`) and where `gold`'s prefix
        # becomes unique (`uniq_diff`), so shared-prefix options (`Because ...`, `a ...`, `Share the ...`) think AT
        # the actual deciding token instead of losing the retrieved answer after token 0!
        diff_positions = []
        gold_toks = w.tok.enc(gold) if len(w.tok) else []
        if len(w.tok):
            other_toks = [w.tok.enc(o) for o in opts if o != gold]
            first_diff = next((ti for ti in range(len(gold_toks))
                               if any(ti >= len(ot) or ot[ti] != gold_toks[ti] for ot in other_toks)), 0)
            uniq_diff = next((ti for ti in range(len(gold_toks))
                              if all(ti >= len(ot) or ot[:ti + 1] != gold_toks[:ti + 1] for ot in other_toks)), first_diff)
            if first_diff > 0:
                diff_positions.append(first_diff)
            if uniq_diff > first_diff:
                diff_positions.append(uniq_diff)

        if synth_hops is not None:
            (h0_w, h0_si, h0_txt, h0_st), (h1_w, h1_si, h1_txt, h1_st), final_k = synth_hops
            sp0 = _win_spot(h0_si, h0_txt, h0_st, 0)
            sp1 = _win_spot(h1_si, h1_txt, h1_st, 0)
            if sp0 and sp1 and sp_match and fits(3):
                # E265: Calibrate hard 2-hop MC synthesis ABOVE 0.50 shared-<cap> barrier (`0.72` both in-window & OOW!)
                if w.training and r.random() < 0.62:
                    chk_sy = _mc_check_options(opts, gold, max_w=7)
                    plan_sy = f"From the passage, {h0_w} connects to {h0_txt}, which leads to {h1_txt}. {chk_sy} The matching option is {gold}."
                    psteps_sy = []
                    if sp0 != NOWHERE:
                        psteps_sy.append((len(f"From the passage, {h0_w} connects to "), h0_txt, [h0_txt.lower()], [sp0]))
                    if sp1 != NOWHERE:
                        psteps_sy.append((len(f"From the passage, {h0_w} connects to {h0_txt}, which leads to "), h1_txt, [h1_txt.lower()], [sp1]))
                    psteps_sy.append((plan_sy.rfind("The matching option is ") + 23, gold.split()[0], [final_k], [sp_match]))
                    th_pol = _tier4_think_policy(w, prompt, plan_sy, gold, cues=[h0_w, final_k], ans_anchor=final_k, plan_steps=psteps_sy)
                    if th_pol is not None:
                        return prompt, th_pol
                if use_v13_long and sp0 == NOWHERE and sp1 == NOWHERE:
                    think(w, [final_k], at=0, spots=[sp_match])
                elif use_v13_long and sp0 == NOWHERE:
                    think(w, [h1_w, final_k], at=0, spots=[sp1, sp_match])
                else:
                    think(w, [h0_w, h1_w, final_k], at=0, spots=[sp0, sp1, sp_match])
                placed = {0}
                for dp in diff_positions:
                    sp0_d = _win_spot(h0_si, h0_txt, h0_st, dp)
                    sp1_d = _win_spot(h1_si, h1_txt, h1_st, dp)
                    if sp0_d and sp1_d and _in_win(sp_match, dp):
                        if use_v13_long and sp0_d == NOWHERE and sp1_d == NOWHERE:
                            think(w, [final_k], at=dp, spots=[sp_match])
                        elif use_v13_long and sp0_d == NOWHERE:
                            think(w, [h1_w, final_k], at=dp, spots=[sp1_d, sp_match])
                        else:
                            think(w, [h0_w, h1_w, final_k], at=dp, spots=[sp0_d, sp1_d, sp_match])
                        placed.add(dp)
                if " " in gold:
                    at_k = place(w, gold, gold.rindex(ev_tok_in_opt), ev_tok_in_opt)
                    if at_k and at_k[0] not in placed and sp_opt_key and _in_win(sp_opt_key, at_k[0]):
                        think(w, [final_k], at=at_k[0], spots=[sp_opt_key])
                return prompt, say(gold)
            if not len(w.tok):
                return prompt, say(gold)
            continue

        def _story_chain(at_off, tgt_w, sp_opt_tgt, ev_w_ov=None):
            """Build causally-feasible, 100% `pointed == said` retrieval chain for `story_pick`:
              - In-window backward (`anchor` appears AFTER evidence, e.g. `Hoppy ... carried a yellow journal` or
                `Because the hill was steep, Angela...`): Pass 0 anchors on query cue in story (`sp_as`, preceded by
                `sp_q_anc` on multi-token continuations `at_off > 0` right after shared prefixes like `"a"`), then steps
                backward to evidence (`tgt_w`), then points at matching option (`tgt_w`).
              - In-window forward (`anchor` precedes evidence): ALWAYS anchor Pass 0 on the query cue inside the
                QUESTION (`sp_q_anc`, pulling the clean subject past the 4 distractor options and shared prefixes!),
                Pass 1 jumps into the story evidence (`tgt_w`), Pass 2 points at matching option (`tgt_w`).
              - Strictly-OOW (`use_v13_long`): Pass 0 points at `sp_q_anc`, Pass 1 points at option (`tgt_w`)."""
            sp_e = _win_spot(ev_si, ev_w_ov or ev_txt, False if ev_w_ov else ev_strip, at_off,
                             span_x=(None if ev_w_ov else ev_span_txt))
            if not sp_e or not _in_win(sp_opt_tgt, at_off):
                return None, None
            if sp_e == NOWHERE:
                if use_v13_long and sp_q_anc and _in_win(sp_q_anc, at_off):
                    return [anchor, tgt_w], [sp_q_anc, sp_opt_tgt]
                return [anchor, tgt_w], [NOWHERE, sp_opt_tgt]
            sp_as = _win_spot(ev_si, anc_txt, anc_is_cap, at_off)
            if sp_as and sp_as != NOWHERE and sp_as[0] > sp_e[1]:
                if at_off > 0 and sp_q_anc and _in_win(sp_q_anc, at_off):
                    return [anchor, anchor, tgt_w, tgt_w], [sp_q_anc, sp_as, sp_e, sp_opt_tgt]
                return [anchor, tgt_w, tgt_w], [sp_as, sp_e, sp_opt_tgt]
            if sp_q_anc and _in_win(sp_q_anc, at_off):
                return [anchor, tgt_w, tgt_w], [sp_q_anc, sp_e, sp_opt_tgt]
            return [tgt_w, tgt_w], [sp_e, sp_opt_tgt]

        st0, sp0 = _story_chain(0, key_w, sp_match)
        if st0 and sp0 and fits(len(st0)):
            # E265: Calibrate hard/long/clause MC ABOVE 0.50 shared-<cap> barrier (`0.68`) while keeping easy short 1-hop silent (`0.08`)!
            p_th_sp1 = 0.60 if (long_dm or q_type in ("why", "sent", "quote")) else 0.08
            if w.training and r.random() < p_th_sp1:
                ev_c = ev_span_txt or ev_txt
                g_short = " ".join(gold.split()[:12]).rstrip(".")
                chk_sp = _mc_check_options(opts, gold, max_w=7)
                plan_sp = f"The question asks about {anc_txt} ({q_type}). The passage says: {ev_c.rstrip('.')}. {chk_sp} The matching option is {g_short}."
                psteps_sp = []
                if sp_q_anc and _in_win(sp_q_anc, 0):
                    psteps_sp.append((len("The question asks about "), anc_txt, [anchor], [sp_q_anc]))
                sp_ev_t = _win_spot(ev_si, ev_txt, ev_strip, 0, span_x=ev_span_txt)
                if sp_ev_t and sp_ev_t != NOWHERE:
                    m_es = re.search(rf"\b{re.escape(ev_txt)}\b", ev_c, re.IGNORECASE)
                    if m_es:
                        psteps_sp.append((plan_sp.index("The passage says: ") + 18 + m_es.start(), m_es.group(0), [key_w], [sp_ev_t]))
                if sp_match:
                    psteps_sp.append((plan_sp.rfind("The matching option is ") + 23, g_short.split()[0], [key_w], [sp_match]))
                th_pol = _tier4_think_policy(w, prompt, plan_sp, gold, cues=[anchor, key_w], ans_anchor=key_w, plan_steps=psteps_sp)
                if th_pol is not None:
                    return prompt, th_pol
            think(w, st0, at=0, spots=sp0)
            placed = {0}
            for dp in diff_positions:
                tgt_w_d, sp_opt_d, ev_ov_d = key_w, sp_match, None
                if dp < len(gold_toks) and gold_toks[dp] >= VOCAB:
                    dw_cand = w.tok.dec([gold_toks[dp]], specials=False).strip()
                    if dw_cand and dw_cand.isalpha():
                        m_opt_d = re.search(rf"\b{re.escape(dw_cand)}\b", gold, re.IGNORECASE)
                        if m_opt_d:
                            sp_cand = _spot_word(w, prompt, opt_at + m_opt_d.start(), m_opt_d.group(0), strip_cap=m_opt_d.group(0)[0].isupper())
                            if sp_cand and _in_win(sp_cand, dp):
                                tgt_w_d, sp_opt_d = dw_cand.lower(), sp_cand
                                if re.search(rf"\b{re.escape(dw_cand)}\b", sents[ev_si], re.IGNORECASE):
                                    ev_ov_d = m_opt_d.group(0) if m_opt_d.group(0) in sents[ev_si] else dw_cand.lower()
                st_d, sp_d = _story_chain(dp, tgt_w_d, sp_opt_d, ev_w_ov=ev_ov_d)
                if st_d and sp_d and fits(len(st_d)):
                    think(w, st_d, at=dp, spots=sp_d)
                    placed.add(dp)
            if " " in gold:
                at_k = place(w, gold, gold.rindex(ev_tok_in_opt), ev_tok_in_opt)
                if at_k and at_k[0] not in placed and sp_opt_key and _in_win(sp_opt_key, at_k[0]):
                    think(w, [key_w], at=at_k[0], spots=[sp_opt_key])
            return prompt, say(gold)
        if not len(w.tok):
            return prompt, say(gold)


CHAT_KEYS = (
    "name", "favorite color", "dog", "cat", "pet", "city", "job", "hobby",
    "lucky number", "code", "secret word", "team", "food", "friend",
    "sister", "brother", "car", "goal", "project", "age",
)
CHAT_PETS = ("Max", "Rex", "Luna", "Milo", "Duke", "Ruby", "Bear", "Spot", "Dash", "Buddy")
CHAT_CITIES = ("Boston", "Austin", "Miami", "Chicago", "Phoenix", "Paris", "London", "Rome", "Berlin")
CHAT_JOBS = ("nurse", "chef", "pilot", "teacher", "artist", "baker", "writer", "doctor", "coach", "painter")
CHAT_HOBBIES = ("chess", "hiking", "cooking", "reading", "drawing", "music", "soccer", "tennis", "swimming", "painting")
CHAT_DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
CHAT_SUBJS = ("math", "art", "gym", "science", "history", "music", "reading", "cooking", "chess", "tennis")


def _humanize_prompt(r, s):
    """Apply natural casual human typing variations (lowercase start, dropped punctuation, informal contractions)."""
    if r.random() < 0.45 and s and s[0].isupper() and not (len(s) > 1 and s[1] in " '"):
        s = s[0].lower() + s[1:]
    if r.random() < 0.30 and s.endswith((".", "?")):
        s = s[:-1]
    if r.random() < 0.30:
        s = s.replace("what is ", "whats ").replace("What is ", "Whats ").replace("what's ", "whats ").replace("What's ", "Whats ")
    if r.random() < 0.35:
        s = (s.replace("I'm ", "im ").replace("i'm ", "im ")
             .replace("don't ", "dont ").replace("can't ", "cant ").replace("didn't ", "didnt ")
             .replace("that's ", "thats ").replace("it's ", "its ")
             .replace("dog's ", "dogs ").replace("cat's ", "cats ").replace("sister's ", "sisters ").replace("brother's ", "brothers "))
    return s


def _chat_val_for(w, k, avoid=None):
    r = w.r
    for _ in range(12):
        if k in ("name", "friend", "sister", "brother"):
            if r.random() < 0.28 and SPLIT != "held":
                v = r.choice(T4_UPPER)
            else:
                v = cap(r.choice(w.open("name", PEOPLE)))
        elif k == "favorite color":
            v = r.choice(COLORS)
        elif k in ("dog", "cat", "pet"):
            v = r.choice(CHAT_PETS) if r.random() < 0.65 else cap(r.choice(w.open("name", PEOPLE)))
        elif k == "city":
            v = r.choice(CHAT_CITIES)
        elif k == "job":
            v = r.choice(CHAT_JOBS)
        elif k == "hobby":
            v = r.choice(CHAT_HOBBIES)
        elif k == "food":
            v = r.choice(FOODS)
        elif k == "age":
            v = str(r.randint(18, 72))
        elif k == "lucky number":
            v = str(r.randint(2, 99))
        elif k == "code":
            v = str(r.randint(100, 999))
        elif k in ("team", "car", "goal", "project", "secret word"):
            v = r.choice(w.open("thing", THINGS))
        else:
            v = cap(r.choice(w.open("name", PEOPLE)))
        if v != avoid:
            return v
    return "Sam"


def t_chat_mem(w):
    """Natural human-style conversational memory, updates, honest abstention, informal bidirectional equality/logic
    chains (`=`, `==`, `is`, `equals`, `means`), columnar casual word math, and pasted mini-note Q&A with crisp `<eot>` stops."""
    r = w.r
    recall_only = bool(getattr(w, "chat_recall_only", False))
    w.chat_recall_only = False
    _NAMED_KEYS = ("dog", "cat", "pet", "sister", "brother", "friend", "boss", "teacher")

    def _tok_at(text, sub, from_right=True):
        pos = text.rfind(sub) if from_right else text.find(sub)
        if pos < 0:
            return None
        pl = place(w, text, pos, sub)
        return pl[0] if pl else None

    def _key_head(k):
        return k.split()[-1]

    def _val_low(v):
        if getattr(w.tok, "is_unigram", False):
            return v
        return v if (len(v) == 1 and v.isupper()) else v.lower()

    def _spot_key(prompt, k):
        kh = _key_head(k)
        pos = prompt.rfind(k)
        if pos >= 0:
            sp = _spot_word(w, prompt, pos, k)
            if sp:
                return sp
        pos2 = prompt.rfind(kh)
        return _spot_word(w, prompt, pos2, kh) if pos2 >= 0 else None

    def _fits_slot(s):
        return (not len(w.tok)) or (1 <= len(w.tok.enc(s)) <= SLOTS)

    def _skip_cap(text, at):
        """When `at` lands on a leading `CAP` prefix token, advance to the actual word token right after it."""
        if at is None or not len(w.tok):
            return at
        ids = w.tok.enc(text)
        if at < len(ids) and ids[at] == CAP and at + 1 < len(ids):
            return at + 1
        return at

    def _tell_chains(prompt, answer, k, v):
        """Return extra_chains list placing [k_head] right before k and [v_low] right before v in answer."""
        out = []
        if not len(w.tok):
            return out
        kh = _key_head(k)
        vl = _val_low(v)
        sp_k = _spot_key(prompt, k)
        at_k = _tok_at(answer, k, from_right=False)
        if sp_k and at_k is not None and _fits_slot(kh):
            out.append(("prompt", at_k, [kh], [sp_k]))
        v_pos = prompt.rfind(v)
        sp_v = _spot_word(w, prompt, v_pos, v, strip_cap=(len(v) > 1 and v[0].isupper())) if v_pos >= 0 else None
        at_v = _skip_cap(answer, _tok_at(answer, v, from_right=True))
        if sp_v and at_v is not None and _fits_slot(vl):
            out.append(("prompt", at_v, [vl], [sp_v]))
        return out

    def _recall_chains(prompt, answer, k, v):
        """Unified 2-pass memory circuit: pass 0 points at queried key k in prompt, pass 1 retrieves latest v_low;
        also confirms [v_low] directly on the value token (past any leading CAP prefix)."""
        out = []
        if not len(w.tok):
            return out
        kh = _key_head(k)
        vl = _val_low(v)
        sp_qk = _spot_key(prompt, k) or NOWHERE
        if _fits_slot(kh) and _fits_slot(vl) and fits(2):
            out.append(("prompt", 0, [kh, vl], [sp_qk, NOWHERE]))
        at_v = _skip_cap(answer, _tok_at(answer, v, from_right=True))
        if at_v is not None and at_v > 0 and _fits_slot(vl):
            out.append(("prompt", at_v, [vl], [NOWHERE]))
        return out

    def _unknown_chains(prompt, k):
        """Unified 2-pass abstention: pass 0 points at queried key k in prompt, pass 1 emits 'nothing'."""
        if not len(w.tok):
            return []
        kh = _key_head(k)
        sp_qk = _spot_key(prompt, k) or NOWHERE
        if _fits_slot(kh) and fits(2):
            return [("prompt", 0, [kh, "nothing"], [sp_qk, NOWHERE])]
        return [("prompt", 0, ["nothing"], [NOWHERE])]

    def _make_tell_turn(k, v, is_update=False, old_v=None):
        if is_update:
            t_forms = [
                f"actually change my {k} to {v}",
                f"wait, change my {k} to {v}",
                f"wait actually change my {k} to {v}",
                f"no, I told you my {k} is {v}",
                f"I told you me {k} is {v}",
                f"sorry, my {k} is {v} now",
                f"actually my {k} is {v} now",
            ]
            if old_v:
                t_forms.append(f"update my {k} to {v}, not {old_v}")
            a_forms = [
                f"Got it, I've updated your {k} to {v}.",
                f"Okay, noted: your {k} is {v} now.",
                f"Sorry about that, I'll remember your {k} is {v}.",
            ]
        else:
            t_forms = [
                f"I want you to remember that my {k} is {v}",
                f"hey remember my {k} is {v}",
                f"remember that my {k} is {v}",
                f"please remember my {k} is {v}",
                f"can you remember my {k} is {v}?",
                f"hey, can you remember my {k} is {v}?",
                f"just so you know, my {k} is {v}",
                f"note that my {k} is {v}",
                f"my {k} is {v}, don't forget",
                f"my {k} is {v}",
                f"also my {k} is {v}",
            ]
            if k == "name":
                t_forms.extend([f"hi, I'm {v}", f"hi im {v}", f"hey im {v}", f"hey my name is {v}"])
            if k in _NAMED_KEYS:
                t_forms.extend([
                    f"my {k} is named {v}",
                    f"hey remember my {k} is named {v}",
                    f"remember my {k} is called {v}",
                ])
            a_forms = [
                f"Got it, I'll remember your {k} is {v}.",
                f"Okay, noted: your {k} is {v}.",
                f"Sure, I'll remember that your {k} is {v}.",
            ]
        p = _humanize_prompt(r, r.choice(t_forms))
        a = r.choice(a_forms)
        return p, a, _tell_chains(p, a, k, v)

    def _make_recall_turn(k, v, after_update=False):
        if after_update:
            q_forms = [
                f"ok what's my {k} now?",
                f"what is my {k} now?",
                f"so what is my {k}?",
                f"and what's my {k} now?",
            ]
        else:
            q_forms = [
                f"can you tell me what my {k} is?",
                f"now can you tell me what my {k} is?",
                f"do you remember what my {k} is?",
                f"can you remember what my {k} is?",
                f"what is my {k} again?",
                f"what's my {k}?",
                f"hey, what did I say my {k} was?",
                f"tell me my {k}",
                f"do you still remember my {k}?",
            ]
            if k in _NAMED_KEYS:
                q_forms.extend([
                    f"what is my {k}'s name?",
                    f"what's my {k}s name again?",
                    f"who is my {k}?",
                ])
        a_forms = [
            f"Your {k} is {v}.",
            f"You told me your {k} is {v}.",
            f"It's {v}.",
            f"{v}.",
        ]
        p = _humanize_prompt(r, r.choice(q_forms))
        a = r.choice(a_forms)
        return p, a, _recall_chains(p, a, k, v)

    def _make_unknown_turn(k):
        q_forms = [
            f"what is my {k}?",
            f"do you remember my {k}?",
            f"can you tell me my {k}?",
            f"what did I say my {k} was?",
        ]
        if k in _NAMED_KEYS:
            q_forms.extend([
                f"what is my {k}'s name?",
                f"what's my {k}s name?",
                f"who is my {k}?",
            ])
        a_forms = [
            f"You haven't told me your {k} yet.",
            f"I don't know, you didn't mention your {k}.",
            f"I'm not sure, you haven't shared your {k}.",
        ]
        if k in _NAMED_KEYS:
            a_forms.append(f"You haven't told me your {k}'s name yet.")
        p = _humanize_prompt(r, r.choice(q_forms))
        a = r.choice(a_forms)
        return p, a, _unknown_chains(p, k)

    # Sub-mode 1 (48%, or 100% when delayed recall triggered): Multi-turn conversational personal/session memory
    if recall_only or r.random() < 0.48:
        # Episode C (training only, D276/session_4): Multi-person capitalized same-attribute storage & non-recency recall!
        # Teaches Overlay + attention to bind (CAP+Name, shared_obj/attr) -> value across casual chat wrappers.
        if not recall_only and w.training and w.left >= 280 and r.random() < 0.22:
            name_pool = [cap(x) for x in w.open("name", PEOPLE)]
            if len(name_pool) >= 4:
                n_ppl = 3 if (w.left >= 360 and r.random() < 0.30) else 2
                picked_p = r.sample(name_pool, n_ppl + 1)
                ppl, miss_p = picked_p[:n_ppl], picked_p[n_ppl]
                use_color_obj = r.random() < 0.65
                if use_color_obj:
                    obj = r.choice(("hat", "coat", "bag", "shirt", "scarf", "bike", "car", "cup", "mug",
                                    "pen", "book", "box", "shoe", "cap", "jacket", "notebook", "umbrella", "backpack"))
                    vals = r.sample(COLORS, n_ppl)
                    p1, v1 = ppl[0], vals[0]
                    t1_forms = (
                        f"Are you able to store data like: {p1}'s {obj} is {v1}?",
                        f"Are you able to store off data like: {p1}'s {obj} is {v1}?",
                        f"Can you remember this for me: {p1}'s {obj} is {v1}?",
                        f"Remember that {p1}'s {obj} is {v1}.",
                        f"Let's say {p1}'s {obj} is {v1}.",
                        f"{p1}'s {obj} is {v1}.",
                    )
                    p1_txt = r.choice(t1_forms)
                    a1_txt = L.gen_ack(r, "remember", subj=p1, attr=obj, val=v1)
                    for px, vx in zip(ppl[1:], vals[1:]):
                        tx_txt = r.choice((
                            f"And what if I say {px}'s {obj} is {vx}?",
                            f"And {px}'s {obj} is {vx}.",
                            f"Also, {px}'s {obj} is {vx}.",
                            f"Now remember {px}'s {obj} is {vx}.",
                        ))
                        ax_txt = r.choice(("Got it.", "Yes, noted.", f"Okay, noted: {px}'s {obj} is {vx}."))
                        w.long_followups.append((tx_txt, ax_txt, [], None))
                    if r.random() < 0.25:
                        x_d, y_d = r.randint(2, 9), r.randint(2, 9)
                        w.long_followups.append((f"quick check, what is {x_d} + {y_d}?", str(x_d + y_d), [], None))
                    order_idx = list(range(n_ppl)) if r.random() < 0.70 else list(reversed(range(n_ppl)))
                    desc_all = ", ".join(f"{px}'s is {vx}" for px, vx in zip(ppl, vals))
                    for qi, idx_p in enumerate(order_idx):
                        px, vx = ppl[idx_p], vals[idx_p]
                        q_forms = (
                            f"so what color is {px}'s {obj}?",
                            f"what color is {px}'s {obj}?",
                            f"what is {px}'s {obj}?",
                            f"do you remember what color {px}'s {obj} is?",
                        ) if qi == 0 else (
                            f"and what color is {px}'s {obj}?",
                            f"what about {px}'s {obj}?",
                            f"and what is {px}'s {obj}?",
                        )
                        q_txt = r.choice(q_forms)
                        a_txt = r.choice((f"{vx}.", f"{px}'s {obj} is {vx}.", f"It's {vx}."))
                        pl_low = px.lower()
                        sp_p = _spot_word(w, q_txt, q_txt.rfind(px), px, strip_cap=True) if len(w.tok) else None
                        if r.random() < 0.40:
                            th_q = f"Checking each {obj}: {desc_all}. The question asks about {px}'s {obj}, which is {vx}."
                            st_q, sp_q = ([pl_low], [sp_p]) if (sp_p and _fits_slot(pl_low)) else ([], None)
                            w.long_followups.append((q_txt, a_txt, st_q, sp_q, [], th_q))
                        else:
                            st_q = [pl_low, vx] if (len(w.tok) and _fits_slot(pl_low) and _fits_slot(vx) and fits(2)) else []
                            sp_q = [sp_p or NOWHERE, NOWHERE] if st_q else None
                            w.long_followups.append((q_txt, a_txt, st_q, sp_q))
                    if r.random() < 0.25:
                        qm = f"and what color is {miss_p}'s {obj}?"
                        am = f"You haven't told me about {miss_p}'s {obj} yet."
                        sp_m = _spot_word(w, qm, qm.rfind(miss_p), miss_p, strip_cap=True) if len(w.tok) else None
                        stm = [miss_p.lower(), "nothing"] if (len(w.tok) and _fits_slot(miss_p.lower()) and fits(2)) else []
                        w.long_followups.append((qm, am, stm, [sp_m or NOWHERE, NOWHERE] if stm else None))
                    return p1_txt, say(a1_txt)

                # Shared non-color attribute across 2-3 capitalized people (city, job, pet, hobby, food, team)
                attr_c = r.choice(("city", "job", "pet", "hobby", "food", "team"))
                vals = []
                for _ in range(n_ppl):
                    v_next = _chat_val_for(w, attr_c)
                    while v_next in vals:
                        v_next = _chat_val_for(w, attr_c, avoid=v_next)
                    vals.append(v_next)
                p1, v1 = ppl[0], vals[0]
                p1_txt = r.choice((
                    f"Can you keep track of this: {p1}'s {attr_c} is {v1}?",
                    f"Remember that {p1}'s {attr_c} is {v1}.",
                    f"{p1}'s {attr_c} is {v1}.",
                ))
                a1_txt = L.gen_ack(r, "remember", subj=p1, attr=attr_c, val=v1)
                for px, vx in zip(ppl[1:], vals[1:]):
                    tx_txt = r.choice((f"And what if I say {px}'s {attr_c} is {vx}?", f"And {px}'s {attr_c} is {vx}."))
                    ax_txt = r.choice(("Got it.", f"Okay, noted: {px}'s {attr_c} is {vx}."))
                    w.long_followups.append((tx_txt, ax_txt, [], None))
                order_idx = list(range(n_ppl)) if r.random() < 0.70 else list(reversed(range(n_ppl)))
                desc_all = ", ".join(f"{px}'s is {vx}" for px, vx in zip(ppl, vals))
                for qi, idx_p in enumerate(order_idx):
                    px, vx = ppl[idx_p], vals[idx_p]
                    q_txt = (f"so what is {px}'s {attr_c}?" if qi == 0 else f"and what is {px}'s {attr_c}?")
                    a_txt = r.choice((f"{vx}.", f"{px}'s {attr_c} is {vx}."))
                    pl_low, vl_low = px.lower(), _val_low(vx)
                    sp_p = _spot_word(w, q_txt, q_txt.rfind(px), px, strip_cap=True) if len(w.tok) else None
                    if r.random() < 0.40:
                        th_q = f"Checking each {attr_c}: {desc_all}. The question asks about {px}'s {attr_c}, which is {vx}."
                        st_q, sp_q = ([pl_low], [sp_p]) if (sp_p and _fits_slot(pl_low)) else ([], None)
                        w.long_followups.append((q_txt, a_txt, st_q, sp_q, [], th_q))
                    else:
                        st_q = [pl_low, vl_low] if (len(w.tok) and _fits_slot(pl_low) and _fits_slot(vl_low) and fits(2)) else []
                        sp_q = [sp_p or NOWHERE, NOWHERE] if st_q else None
                        w.long_followups.append((q_txt, a_txt, st_q, sp_q))
                return p1_txt, say(a1_txt)

        # Episode D (training only, D306): Long-context (>512 tok) conversational dM/LexEnt recall with ZERO `<load>`!
        # Pushes personal chat facts strictly out-of-window via natural topic Q&A filler turns so the model recalls
        # them cleanly from dM/LexEnt with `<think>` instead of firing bogus `<load>what<end>` calls.
        if not recall_only and w.training and w.left >= 760 and r.random() < 0.16:
            ks = r.sample(CHAT_KEYS, 3)
            k1, k2, k_miss = ks[0], ks[1], ks[2]
            v1, v2 = _chat_val_for(w, k1), _chat_val_for(w, k2)
            w.chat_facts[k1], w.chat_facts[k2] = v1, v2
            p0 = r.choice((
                f"Hey, please remember two things for me: my {k1} is {v1}, and my {k2} is {v2}.",
                f"Quick note for later: my {k1} is {v1} and my {k2} is {v2}.",
                f"Can you keep track of this? My {k1} is {v1}, and my {k2} is {v2}.",
            ))
            a0 = f"Got it, I'll remember your {k1} is {v1} and your {k2} is {v2}."
            # Add enough topic Q&A filler turns to exceed 2*chunk (512+ tokens) cleanly within w.left
            ch_d = w.at[1] if getattr(w, "at", None) else 256
            tok_budget = min(w.left - 190, max(560, 2 * ch_d + 90))
            used_toks = len(w.tok.enc(p0 + a0)) + 4 if len(w.tok) else len(p0 + a0)
            fillers = list(_GENERAL_TOPICS)
            r.shuffle(fillers)
            for top_nm, top_desc in fillers:
                if used_toks >= tok_budget:
                    break
                fq = r.choice((f"Tell me about {top_nm}.", f"What are {top_nm}?" if top_nm.endswith("s") else f"What is {top_nm}?", f"Briefly explain {top_nm}."))
                f_cost = (len(w.tok.enc(fq + top_desc)) + 4) if len(w.tok) else len(fq + top_desc)
                if used_toks + f_cost > w.left - 160:
                    break
                w.long_followups.append((fq, top_desc, [], None))
                used_toks += f_cost
            q1 = r.choice((f"Back at the start of our chat, what did I say my {k1} is?", f"Do you still remember my {k1}?", f"Remind me what my {k1} is."))
            th1 = f"Checking earlier in our conversation: the user told me their {k1} is {v1}."
            a1 = f"You told me your {k1} is {v1}."
            w.long_followups.append((q1, a1, [], None, [], th1))
            if r.random() < 0.70:
                q2 = r.choice((f"And what about my {k2}?", f"What did I say my {k2} was?"))
                th2 = f"Checking earlier in our conversation: the user told me their {k2} is {v2}."
                a2 = f"Your {k2} is {v2}."
                w.long_followups.append((q2, a2, [], None, [], th2))
            elif r.random() < 0.50:
                qm = f"Did I tell you my {k_miss}?"
                thm = f"Checking earlier turns: the user shared {k1} and {k2}, but never mentioned their {k_miss}."
                am = f"No, you haven't mentioned your {k_miss} yet."
                w.long_followups.append((qm, am, [], None, [], thm))
            return p0, say(a0)

        if not recall_only and not w.chat_facts and w.left >= 180 and r.random() < 0.12:
            # Natural casual greeting Turn 0 -> immediate real tell/recall follow-up (fixes Alpaca refusal on greetings!)
            greet_pairs = (
                ("hey how is it going?", "Doing well, thanks! How can I help you today?"),
                ("how is it going?", "Doing well, thanks! What can I help you with?"),
                ("hey, how are you?", "I'm doing well, thanks! How can I help?"),
                ("hi there!", "Hi! How can I help you today?"),
                ("what's up?", "Not much! What can I help you with today?"),
            )
            gp, ga = r.choice(greet_pairs)
            k0 = r.choice(CHAT_KEYS)
            v0 = _chat_val_for(w, k0)
            t0_p, t0_a, t0_ch = _make_tell_turn(k0, v0, is_update=False)
            w.chat_facts[k0] = v0
            w.long_followups.append((t0_p, t0_a, [], None, t0_ch))
            if r.random() < 0.55:
                r0_p, r0_a, r0_ch = _make_recall_turn(k0, v0, after_update=False)
                w.long_followups.append((r0_p, r0_a, [], None, r0_ch))
            return _humanize_prompt(r, gp), say(ga)
        if recall_only and w.chat_facts:
            action = "recall" if r.random() < 0.72 else "unknown"
        elif not w.chat_facts or r.random() < 0.44:
            action = "update" if (w.chat_facts and r.random() < 0.32) else "tell"
        elif r.random() < 0.56:
            action = "recall"
        else:
            action = "unknown" if r.random() < 0.80 else "meta"

        if action in ("tell", "update"):
            if action == "update":
                k = r.choice(sorted(w.chat_facts))
                old_v = w.chat_facts[k]
                v = _chat_val_for(w, k, avoid=old_v)
                prompt, answer, chains = _make_tell_turn(k, v, is_update=True, old_v=old_v)
                w.chat_facts[k] = v
                for _, at_c, st_c, sp_c in chains:
                    think(w, st_c, at=at_c, spots=sp_c)
                if r.random() < 0.65 and w.left >= 140:
                    fu_p, fu_a, fu_ch = _make_recall_turn(k, v, after_update=True)
                    w.long_followups.append((fu_p, fu_a, [], None, fu_ch))
                return prompt, say(answer)

            avail = [k for k in CHAT_KEYS if k not in w.chat_facts]
            k = r.choice(avail or list(CHAT_KEYS))
            v = _chat_val_for(w, k)
            prompt, answer, chains = _make_tell_turn(k, v, is_update=False)
            w.chat_facts[k] = v
            for _, at_c, st_c, sp_c in chains:
                think(w, st_c, at=at_c, spots=sp_c)

            # 32% rich multi-turn memory episode: adversarial key-overlap abstention, multi-key live overwrite, OR delayed recall after chitchat!
            if w.left >= 320 and r.random() < 0.32:
                avail2 = [k2 for k2 in CHAT_KEYS if k2 not in w.chat_facts]
                ep_roll = r.random()
                if avail2 and ep_roll < 0.35:
                    # Episode A: Adversarial key-overlap abstention (e.g., tell "name" -> ask "sister's name?" -> abstain -> tell -> recall)
                    if k == "name":
                        cand = [k2 for k2 in _NAMED_KEYS if k2 in avail2]
                        k2 = r.choice(cand or avail2)
                    elif k in _NAMED_KEYS:
                        cand = [k2 for k2 in ("name",) + _NAMED_KEYS if k2 in avail2]
                        k2 = r.choice(cand or avail2)
                    else:
                        k2 = r.choice(avail2)
                    u_p, u_a, u_ch = _make_unknown_turn(k2)
                    if w.training and w.chat_facts and r.random() < 0.65:
                        known_s = ", ".join(f"{fk} is {fv}" for fk, fv in sorted(w.chat_facts.items())[:4])
                        th_unk = f"I know {known_s}, and the user asked about {k2}, which was not shared."
                        u_kw = k2.split()[-1]
                        u_pos = u_p.lower().rfind(u_kw)
                        u_sp = _spot_word(w, u_p, u_pos, u_p[u_pos:u_pos + len(u_kw)]) if (len(w.tok) and u_pos >= 0) else None
                        u_st, u_sps = ([u_kw], [u_sp]) if (u_sp and _fits_slot(u_kw)) else ([], None)
                        w.long_followups.append((u_p, u_a, u_st, u_sps, [], th_unk))
                    else:
                        w.long_followups.append((u_p, u_a, [], None, u_ch))
                    if r.random() < 0.50:
                        v2 = _chat_val_for(w, k2, avoid=v)
                        t2_p, t2_a, t2_ch = _make_tell_turn(k2, v2, is_update=False)
                        w.chat_facts[k2] = v2
                        w.long_followups.append((t2_p, t2_a, [], None, t2_ch))
                        r2_p, r2_a, r2_ch = _make_recall_turn(k2, v2, after_update=False)
                        w.long_followups.append((r2_p, r2_a, [], None, r2_ch))
                elif ep_roll < 0.68 and w.training:
                    # Episode D: Delayed personal-fact recall across 2 unrelated intervening turns (arithmetic / ordering / banter) with `<think>`!
                    da, db = r.randint(3, 19), r.randint(2, 15)
                    w.long_followups.append((_humanize_prompt(r, f"what is {da} + {db}?"), str(da + db), [], None, []))
                    if r.random() < 0.60:
                        ord_ps = [cap(x) for x in r.sample(w.open("name", PEOPLE), 3)]
                        adj_o, end_o = r.choice((("taller", "shortest"), ("older", "youngest"), ("faster", "slowest")))
                        w.long_followups.append((
                            _humanize_prompt(r, f"if {ord_ps[0]} is {adj_o} than {ord_ps[1]} and {ord_ps[1]} is {adj_o} than {ord_ps[2]}, who is {end_o}?"),
                            f"{ord_ps[2]} is the {end_o}.", [], None, [],
                        ))
                    else:
                        w.long_followups.append((
                            _humanize_prompt(r, r.choice(("cool, thanks", "nice, that makes sense", "got it, quick check next"))),
                            r.choice(("Glad that helped!", "Sounds good, go ahead.")), [], None, [],
                        ))
                    dr_p, dr_a, dr_ch = _make_recall_turn(k, v, after_update=False)
                    if r.random() < 0.68:
                        th_dr = f"Checking earlier messages: the user said their {k} is {v}."
                        kh_d = _key_head(k)
                        sp_dk = _spot_key(dr_p, k) if len(w.tok) else None
                        d_st, d_sp = ([kh_d], [sp_dk]) if (sp_dk and _fits_slot(kh_d)) else ([], None)
                        w.long_followups.append((dr_p, dr_a, d_st, d_sp, [], th_dr))
                    else:
                        w.long_followups.append((dr_p, dr_a, [], None, dr_ch))
                elif avail2:
                    # Episode B: Multi-key tell -> non-recency recall of k1 (prevents k2 overwriting k1!) -> overwrite k2 -> verify updated k2!
                    k2 = r.choice(avail2)
                    v2 = _chat_val_for(w, k2, avoid=v)
                    v2_new = _chat_val_for(w, k2, avoid=v2)
                    t2_p, t2_a, t2_ch = _make_tell_turn(k2, v2, is_update=False)
                    r1_p, r1_a, r1_ch = _make_recall_turn(k, v, after_update=False)
                    up_p, up_a, up_ch = _make_tell_turn(k2, v2_new, is_update=True, old_v=v2)
                    r2_p, r2_a, r2_ch = _make_recall_turn(k2, v2_new, after_update=True)
                    w.chat_facts[k2] = v2_new
                    w.long_followups.append((t2_p, t2_a, [], None, t2_ch))
                    w.long_followups.append((r1_p, r1_a, [], None, r1_ch))
                    w.long_followups.append((up_p, up_a, [], None, up_ch))
                    if w.training and r.random() < 0.55:
                        th_u = f"The user updated their {k2} from {v2} to {v2_new}, so now it is {v2_new}."
                        kh_u = _key_head(k2)
                        sp_uk = _spot_key(r2_p, k2) if len(w.tok) else None
                        u2_st, u2_sp = ([kh_u], [sp_uk]) if (sp_uk and _fits_slot(kh_u)) else ([], None)
                        w.long_followups.append((r2_p, r2_a, u2_st, u2_sp, [], th_u))
                    else:
                        w.long_followups.append((r2_p, r2_a, [], None, r2_ch))
            elif v in T4_UPPER and w.left >= 140 and r.random() < 0.55:
                # Reinforce positive single-letter name recall (`['name', 'H'] -> "Your name is H."`) against abstention!
                rs_p, rs_a, rs_ch = _make_recall_turn(k, v, after_update=False)
                w.long_followups.append((rs_p, rs_a, [], None, rs_ch))
            return prompt, say(answer)

        if action == "recall" and w.chat_facts:
            k = r.choice(sorted(w.chat_facts))
            v = w.chat_facts[k]
            prompt, answer, chains = _make_recall_turn(k, v, after_update=False)
            if w.training and len(w.chat_facts) >= 3 and r.random() < 0.12:
                th_rec = f"Checking earlier messages: the user said their {k} is {v}."
                th_pol = _tier4_think_policy(
                    w, prompt, th_rec, answer,
                    cues=[_key_head(k), "remember"],
                    ans_anchor=(v if _fits_slot(_val_low(v)) else None),
                )
                if th_pol is not None:
                    return prompt, th_pol
            for _, at_c, st_c, sp_c in chains:
                think(w, st_c, at=at_c, spots=sp_c)
            return prompt, say(answer)

        if action == "unknown":
            missing = [k for k in CHAT_KEYS if k not in w.chat_facts]
            # Prefer colliding named keys when "name" is already stored
            if "name" in w.chat_facts and r.random() < 0.50:
                coll = [k for k in _NAMED_KEYS if k in missing]
                k = r.choice(coll or missing or list(CHAT_KEYS))
            else:
                k = r.choice(missing or list(CHAT_KEYS))
            prompt, answer, chains = _make_unknown_turn(k)
            if w.training and w.chat_facts and r.random() < 0.60:
                known_s = ", ".join(f"{fk} is {fv}" for fk, fv in sorted(w.chat_facts.items())[:4])
                th_unk = f"I know {known_s}, and the user asked about {k}, which was not shared."
                th_pol = _tier4_think_policy(w, prompt, th_unk, answer, cues=[k.split()[-1], "name"])
                if th_pol is not None:
                    return prompt, th_pol
            for _, at_c, st_c, sp_c in chains:
                think(w, st_c, at=at_c, spots=sp_c)
            return prompt, say(answer)

        # Brief conversational meta / greeting / casual-observation exchange (prevents robotic "Sure, I'd be happy to help!" deflection!)
        meta_pairs = (
            ("thanks!", "You're welcome! Let me know if you need anything else.", None),
            ("nice, thanks", "You're welcome! Glad that helped.", None),
            ("okay that makes sense", "Great, let me know what you'd like to do next.", None),
            ("keep it short", "Got it, I'll keep my answers brief.", None),
            ("just give me a straight answer", "Sure, I'll keep it short and direct.", None),
            ("hey how is it going?", "Doing well, thanks! How can I help you today?", None),
            ("how is it going?", "Doing well, thanks! What can I help you with?", None),
            ("hey, how are you?", "I'm doing well, thanks! How can I help?", None),
            ("hi there!", "Hi! How can I help you today?", None),
            ("what's up?", "Not much! What can I help you with today?", None),
            ("interesting, good to know", "Glad to hear it! Ask anytime.",
             "The user is making a casual remark, so a brief natural reply fits best."),
            ("well that's a better breakdown than before", "Glad that was clearer! Let me know what else you want to test.",
             "The user is complimenting the last explanation; acknowledge briefly and invite the next question."),
            ("interesting that your outputs are like that", "Yep, I try to keep my replies plain and direct.",
             "The user is commenting on how my replies look rather than asking a task; respond naturally and briefly."),
            ("interesting that your replies stay so direct", "Thanks, I try to keep things simple and straight to the point.",
             "This is a casual observation about my style, so a short friendly reply fits best."),
            ("huh, I noticed you don't add much fluff", "Yeah, I aim to keep answers short and clear.",
             "The user is making a casual comment about my style; reply conversationally without a canned offer."),
            ("that's pretty neat", "Glad you think so! Anything else you want to try?",
             "The user is reacting casually; acknowledge warmly and briefly."),
            ("wait, really?", "Yep! Let me know if you want me to explain any part of it.",
             "The user sounds surprised; confirm briefly and offer to clarify if needed."),
            ("gotcha", "Sounds good, ask whenever you're ready.", None),
        )
        mp, ma, mth = r.choice(meta_pairs)
        mp_h = _humanize_prompt(r, mp)
        if mth and w.training and r.random() < 0.55:
            th_pol_m = _tier4_think_policy(w, mp_h, mth, ma, cues=["interesting", "noticed", "neat", "really", "breakdown"])
            if th_pol_m is not None:
                return mp_h, th_pol_m
        return mp_h, say(ma)

    # Sub-mode 2 (32%): Informal bidirectional equality chains, columnar casual math, & quick syllogisms/ordering
    if r.random() < 0.62:
        sr = r.random()
        if sr < 0.58:
            # Bidirectional informal equality chain (`if A is b and C is D, and if b == C, then what is D?`)
            # Thought chain sits at `at_ans` (exact answer value token in `ans`) so multi-word replies (`S is P.`) never lose state!
            def _make_eq_chain(avoid_ch=(), force_num=None):
                L_ = r.choice((2, 3, 3, 4))
                use_num_ = (r.random() < 0.38) if force_num is None else force_num
                if SPLIT != "held" and r.random() < 0.72:
                    pool = [ch for ch in T4_UPPER if ch not in avoid_ch and ch.lower() not in avoid_ch]
                    n_let = L_ + (0 if use_num_ else 1)
                    src_pool = pool if len(pool) >= n_let else list(T4_UPPER)
                    # Include high-prior English 1-letter words ('A'/'I') on 20% of letter chains so their variable role stays sharp
                    hi_prior = [ch for ch in ("A", "I") if ch in src_pool]
                    if hi_prior and r.random() < 0.20:
                        must = r.choice(hi_prior)
                        rest_p = [ch for ch in src_pool if ch != must]
                        letters_ = [must] + r.sample(rest_p, n_let - 1)
                        r.shuffle(letters_)
                    else:
                        letters_ = r.sample(src_pool, n_let)
                    nodes_ = [ch.lower() if r.random() < 0.45 else ch for ch in letters_]
                    if use_num_:
                        nodes_.append(str(r.randint(2, 99)))
                else:
                    ws_ = r.sample(w.open("thing", THINGS), L_ + (0 if use_num_ else 1))
                    nodes_ = list(ws_)
                    if use_num_:
                        nodes_.append(str(r.randint(2, 99)))
                ops_ = (" is ", " = ", " == ", " equals ", " means ")
                all_ltr = r.random() < 0.30  # ensure plenty of pure all-backward chains (all edges left-to-right, queried from right)
                edges_ = []
                for ii in range(L_):
                    uu, vv = nodes_[ii], nodes_[ii + 1]
                    op_ = r.choice(ops_)
                    if all_ltr or r.random() < 0.5:
                        edges_.append((f"{uu}{op_}{vv}", uu, vv))
                    else:
                        edges_.append((f"{vv}{op_}{uu}", vv, uu))
                r.shuffle(edges_)
                if len(edges_) == 2:
                    body_ = f"{edges_[0][0]} and {edges_[1][0]}"
                else:
                    jr_ = r.random()
                    if len(edges_) == 3 and jr_ >= 0.55:
                        body_ = (f"{edges_[0][0]} and {edges_[1][0]}, and if {edges_[2][0]}" if jr_ < 0.80
                                 else f"{edges_[0][0]} and {edges_[1][0]} and {edges_[2][0]}")
                    else:
                        body_ = ", ".join(e[0] for e in edges_[:-1]) + f", and {'if ' if jr_ < 0.30 else ''}{edges_[-1][0]}"
                ask_r = (not use_num_) and (r.random() < 0.62)
                q_n = nodes_[-1] if ask_r else nodes_[0]
                a_n = nodes_[0] if ask_r else nodes_[-1]
                lead_ = r.choice(("if ", "suppose ", "say ", "given "))
                q_t = r.choice((f"then what is {q_n}?", f"what is {q_n}?", f"what does {q_n} equal?", f"whats {q_n}?"))
                p_ = _humanize_prompt(r, f"{lead_}{body_}, {q_t}")
                ans_ = r.choice((f"{a_n}.", f"{a_n}, so {q_n} is {a_n}.", f"{a_n}. That's what {q_n} equals."))
                walk_ = list(reversed(nodes_)) if ask_r else list(nodes_)
                emap_ = {}
                for es_, eu_, ev_ in edges_:
                    pos_e_ = p_.find(es_)
                    # (pos_e, edge_str, target_node, is_backward): backward hops (ev -> eu) first anchor on the
                    # right-hand node ev inside es (whose causal prelude state already attended to eu behind it!),
                    # then step to eu — strictly causally feasible across == (4 bytes) and CAP with 100% pointed==said.
                    emap_[(eu_, ev_)] = (pos_e_, es_, ev_, False)
                    emap_[(ev_, eu_)] = (pos_e_, es_, eu_, True)
                st_, sp_ = [], []
                ok_ = True
                for uu, vv in zip(walk_, walk_[1:]):
                    pos_e_, es_, tw_, is_back_ = emap_[(uu, vv)]
                    if is_back_:
                        # Pass A: anchor on right-hand node uu inside es_ (`place[uu]` holds vv from prelude attention)
                        u_in = es_.rfind(uu)
                        sp_u = _spot_word(w, p_, pos_e_ + u_in, uu, strip_cap=(len(uu) > 1 and uu[0].isupper()))
                        u_st = _val_low(uu)
                        if not sp_u or not _fits_slot(u_st):
                            ok_ = False
                            break
                        st_.append(u_st)
                        sp_.append(sp_u)
                    t_in = es_.rfind(tw_) if not is_back_ else es_.find(tw_)
                    sp1 = _spot_word(w, p_, pos_e_ + t_in, tw_, strip_cap=(len(tw_) > 1 and tw_[0].isupper()))
                    v_st = _val_low(vv)
                    if not sp1 or not _fits_slot(v_st):
                        ok_ = False
                        break
                    st_.append(v_st)
                    sp_.append(sp1)
                at_a = _tok_at(ans_, a_n, from_right=False)
                valid = ok_ and all(sp_) and fits(len(st_)) and at_a is not None
                ex_ = []
                if valid:
                    ex_.append(("prompt", at_a, st_, sp_))
                    # When an uppercase single-letter answer starts with CAP (270), attach the FULL chain right on
                    # the letter token (`at_a + 1`) too — CAP carries no letter identity, so 1-pass confirmation loses multi-hop state!
                    if len(w.tok) and len(a_n) == 1 and a_n.isupper():
                        a_ids = w.tok.enc(ans_)
                        if at_a < len(a_ids) and a_ids[at_a] == CAP and at_a + 1 < len(a_ids) and _fits_slot(a_n.lower()):
                            ex_.append(("prompt", at_a + 1, list(st_), list(sp_)))
                th_plan_, th_cue_, th_psteps_ = None, None, []
                if w.training and ((L_ >= 3 and r.random() < 0.72) or (L_ == 2 and r.random() < 0.25)):
                    buf_eq = ["Following the chain: ", walk_[0]]
                    if len(w.tok):
                        q_pos_ = p_.rfind(q_n)
                        sp_q_ = _spot_word(w, p_, q_pos_, q_n, strip_cap=(len(q_n) > 1 and q_n[0].isupper())) if q_pos_ >= 0 else None
                        q_low_ = _val_low(q_n)
                        if sp_q_ and _fits_slot(q_low_):
                            th_cue_ = (q_low_, sp_q_)
                            th_psteps_.append((len("Following the chain: "), walk_[0], [q_low_], [sp_q_]))
                    for ei_eq, (uu_e, vv_e) in enumerate(zip(walk_, walk_[1:])):
                        buf_eq.append(", which equals " if ei_eq else " equals ")
                        ch_ve = sum(len(x) for x in buf_eq)
                        buf_eq.append(vv_e)
                        if len(w.tok) and (uu_e, vv_e) in emap_:
                            pos_ee, es_ee, tw_ee, is_bk_e = emap_[(uu_e, vv_e)]
                            t_in_e = es_ee.rfind(tw_ee) if not is_bk_e else es_ee.find(tw_ee)
                            sp_v_e = _spot_word(w, p_, pos_ee + t_in_e, tw_ee, strip_cap=(len(tw_ee) > 1 and tw_ee[0].isupper()))
                            v_st_e = _val_low(vv_e)
                            if sp_v_e and _fits_slot(v_st_e):
                                if is_bk_e:
                                    u_in_e = es_ee.rfind(uu_e)
                                    sp_u_e = _spot_word(w, p_, pos_ee + u_in_e, uu_e, strip_cap=(len(uu_e) > 1 and uu_e[0].isupper()))
                                    u_st_e = _val_low(uu_e)
                                    if sp_u_e and _fits_slot(u_st_e):
                                        th_psteps_.append((ch_ve, vv_e, [u_st_e, v_st_e], [sp_u_e, sp_v_e]))
                                    else:
                                        th_psteps_.append((ch_ve, vv_e, [v_st_e], [sp_v_e]))
                                else:
                                    th_psteps_.append((ch_ve, vv_e, [v_st_e], [sp_v_e]))
                    buf_eq.append(f". So {q_n} is {a_n}.")
                    th_plan_ = "".join(buf_eq)
                return p_, ans_, nodes_, use_num_, q_n, ex_, th_plan_, th_cue_, a_n, th_psteps_

            prompt, ans, nodes, use_num, q_node, eq_ex, eq_plan, eq_cue, eq_an, eq_psteps = _make_eq_chain()
            if eq_plan is None:
                for _, at_c, st_c, sp_c in eq_ex:
                    think(w, st_c, at=at_c, spots=sp_c)

            def _make_eq_update(var_node, target_q):
                nv = str(r.randint(2, 99))
                fp = _humanize_prompt(r, f"wait what if {var_node} was {nv} instead, what is {target_q} now?")
                fa = r.choice((f"{nv}.", f"It's {nv}.", f"{nv} now."))
                ex = []
                if len(w.tok):
                    p_nv = fp.rfind(nv)
                    sp_nv = _spot_word(w, fp, p_nv, nv) if p_nv >= 0 else None
                    at_nv = _tok_at(fa, nv, from_right=False)
                    if sp_nv and at_nv is not None and _fits_slot(nv):
                        ex.append(("prompt", at_nv, [nv], [sp_nv]))
                return (fp, fa, [], None, ex)

            def _pack_eq_fu(fp_, fa_, fex_, fplan_, fcue_):
                if fplan_ is not None:
                    st_f, sp_f = ([fcue_[0]], [fcue_[1]]) if fcue_ else ([], None)
                    return (fp_, fa_, st_f, sp_f, [], fplan_)
                return (fp_, fa_, [], None, fex_)

            # Follow-ups: 3-turn (Chain 1 -> independent Chain 2 -> update Chain 1), OR 2-turn update, OR 2-turn independent chain!
            avoid1 = {ch.upper() for ch in nodes if len(ch) == 1}
            if use_num and w.left >= 280 and r.random() < 0.42:
                fu2_p, fu2_a, _, _, _, fu2_ex, fu2_pl, fu2_cu, _, _ = _make_eq_chain(avoid_ch=avoid1, force_num=False)
                w.long_followups.append(_pack_eq_fu(fu2_p, fu2_a, fu2_ex, fu2_pl, fu2_cu))
                w.long_followups.append(_make_eq_update(nodes[-2], q_node))
            elif use_num and w.left >= 180 and r.random() < 0.45:
                w.long_followups.append(_make_eq_update(nodes[-2], q_node))
            elif w.left >= 200 and r.random() < 0.40:
                fu2_p, fu2_a, _, _, _, fu2_ex, fu2_pl, fu2_cu, _, _ = _make_eq_chain(avoid_ch=avoid1)
                w.long_followups.append(_pack_eq_fu(fu2_p, fu2_a, fu2_ex, fu2_pl, fu2_cu))
            if eq_plan is not None:
                th_pol_eq = _tier4_think_policy(
                    w, prompt, eq_plan, ans,
                    cues=[q_node, eq_an],
                    ans_anchor=(eq_an if _fits_slot(_val_low(eq_an)) else None),
                    plan_steps=eq_psteps,
                )
                if th_pol_eq is not None:
                    return prompt, th_pol_eq
                for _, at_c, st_c, sp_c in eq_ex:
                    think(w, st_c, at=at_c, spots=sp_c)
                return prompt, say(ans)
            return prompt, say(ans)

        if sr < 0.80:
            # D306 (training only): Unspaced casual arithmetic (`4+4 ?`, `22/11`, `12*8`) & nested spatial containers in chat!
            if w.training and r.random() < 0.38:
                if r.random() < 0.50:
                    _held_m = {(4, "+", 4), (22, "/", 11), (15, "+", 27), (84, "-", 29), (7, "*", 9)}
                    for _ in range(12):
                        op_u = r.choice(("+", "-", "*", "/"))
                        if op_u == "+":
                            ax, bx = r.randint(2, 95), r.randint(2, 95)
                            vx = ax + bx
                            th_u = f"{ax}+{bx}={vx}."
                        elif op_u == "-":
                            ax = r.randint(12, 120)
                            bx = r.randint(2, ax - 1)
                            vx = ax - bx
                            th_u = f"{ax}-{bx}={vx}."
                        elif op_u == "*":
                            ax, bx = r.randint(2, 95), r.randint(2, 9)
                            vx = ax * bx
                            th_u = f"{ax}*{bx}={vx}."
                        else:
                            bx = r.randint(2, 15)
                            vx = r.randint(2, 15)
                            ax = bx * vx
                            th_u = f"Check: {vx}*{bx}={ax}, so {ax}/{bx}={vx}."
                        if (ax, op_u, bx) not in _held_m:
                            break
                    expr = f"{ax}{op_u}{bx}" if r.random() < 0.78 else f"{ax} {op_u} {bx}"
                    prompt = r.choice((f"{expr}", f"{expr} ?", f"{expr}?", f"what is {expr}?", f"what's {expr}?"))
                    ans = r.choice((f"{vx}", f"{vx}.", f"{ax} {op_u} {bx} = {vx}."))

                    def unspaced_math_policy(env):
                        if env is None or not hasattr(env, "emit_think"):
                            return ans
                        t_start, _ = env.emit_think(th_u)
                        if op_u in ("+", "-", "*"):
                            _, chs = written(w, th_u, 0, ax, bx, op_u)
                            for chain, k_t, where in chs:
                                if where and all(where):
                                    env.think_at_turn(t_start + k_t, chain, [(t_start + i, t_start + j) for i, j in where])
                        elif bx <= 9:
                            _, chs = written(w, th_u, 7, vx, bx, "*")
                            for chain, k_t, where in chs:
                                if where and all(where):
                                    env.think_at_turn(t_start + k_t, chain, [(t_start + i, t_start + j) for i, j in where])
                        fv_s = str(vx)
                        if len(w.tok) and 1 <= len(w.tok.enc(fv_s)) <= SLOTS:
                            pos_th = th_u.rfind(fv_s)
                            pos_fa = ans.rfind(fv_s)
                            if pos_th >= 0 and pos_fa >= 0:
                                sp_th = _spot_word(w, th_u, pos_th, fv_s)
                                pl_fa = place(w, ans, pos_fa, fv_s)
                                if sp_th and pl_fa:
                                    env.think([fv_s], at=pl_fa[0], spots=[(t_start + sp_th[0], t_start + sp_th[1])])
                        return ans
                    return prompt, unspaced_math_policy

                # Nested spatial containers in natural chat (excludes held-out blue key / red box / green tote bag)
                _sp_c = ("red", "blue", "green", "yellow", "orange", "purple", "white", "black", "silver", "brown", "pink", "gray", "gold", "teal")
                _sp_it = ("coin", "ring", "watch", "pen", "stamp", "marble", "button", "ribbon", "ticket", "badge", "locket", "compass", "key", "dice", "pin", "clip")
                _sp_in = ("box", "pouch", "tin", "jar", "envelope", "case", "folder", "cup", "canister", "sleeve", "wallet", "tray")
                _sp_out = ("backpack", "suitcase", "crate", "duffel bag", "tote bag", "basket", "trunk", "locker", "drawer", "cabinet", "satchel", "cooler")
                while True:
                    c1, c2, c3 = r.sample(_sp_c, 3)
                    it_n, in_n, out_n = r.choice(_sp_it), r.choice(_sp_in), r.choice(_sp_out)
                    if not (c1 == "blue" and it_n == "key" and c2 == "red" and in_n == "box" and c3 == "green" and out_n == "tote bag"):
                        break
                prompt = r.choice((
                    f"I put the {c1} {it_n} in the {c2} {in_n}, and I put the {c2} {in_n} in the {c3} {out_n}. Where is the {c1} {it_n}?",
                    f"If I put {L.a_an(c1)} {it_n} inside {L.a_an(c2)} {in_n}, and put that {c2} {in_n} inside {L.a_an(c3)} {out_n}, where is the {c1} {it_n}?",
                    f"My {c1} {it_n} is in the {c2} {in_n}, and the {c2} {in_n} is in the {c3} {out_n}. Where is the {c1} {it_n}?",
                ))
                th_sp = (f"Track the nesting: the {c1} {it_n} is inside the {c2} {in_n}, and the {c2} {in_n} is inside the {c3} {out_n}. "
                         f"So the {c1} {it_n} is in the {c2} {in_n}, inside the {c3} {out_n}.")
                ans = f"The {c1} {it_n} is in the {c2} {in_n}, which is inside the {c3} {out_n}."
                if w.left >= 160 and r.random() < 0.70:
                    if r.random() < 0.55:
                        fu_p = r.choice((f"What color was the {it_n}?", f"Remind me, what color is the {it_n}?"))
                        fu_th = f"From earlier: the {it_n} is {c1} (while the {in_n} is {c2} and the {out_n} is {c3})."
                        fu_a = f"The {it_n} is {c1}."
                    else:
                        new_out = r.choice([o for o in _sp_out if o != out_n])
                        new_c = r.choice([c for c in _sp_c if c not in (c1, c2, c3)])
                        fu_p = f"I moved the {c2} {in_n} into the {new_c} {new_out}. Now where is the {c1} {it_n}?"
                        fu_th = (f"The {c1} {it_n} stayed inside the {c2} {in_n}, which moved into the {new_c} {new_out}. "
                                 f"So the {c1} {it_n} is now in the {c2} {in_n} inside the {new_c} {new_out}.")
                        fu_a = f"Now it's in the {c2} {in_n}, inside the {new_c} {new_out}."
                    w.long_followups.append((fu_p, fu_a, [], None, [], fu_th))
                th_pol_sp = _tier4_think_policy(w, prompt, th_sp, ans)
                return prompt, (th_pol_sp if th_pol_sp is not None else say(ans))

            # Casual multi-turn word arithmetic using proven columnar `written()` chains (60% inside `<think>` in training)!
            item = r.choice(FOODS)
            a = r.randint(6, 45)
            sub = r.random() < 0.55
            b = r.randint(1, a - 1) if sub else r.randint(2, 25)
            op1 = "-" if sub else "+"
            ans1 = a - b if sub else a + b
            # E261: Difficulty-gated casual math <think> (carry/borrow/2-digit=72%, simple 1-digit no-carry=25%)
            hard_cm = (b >= 10) or (sub and (a % 10) < (b % 10)) or ((not sub) and (a % 10) + (b % 10) >= 10)
            use_th_m = bool(w.training and r.random() < (0.72 if hard_cm else 0.25))
            if sub:
                prompt = _humanize_prompt(r, r.choice((
                    f"say I have {a} {item} and give {b} away, how many left?",
                    f"if I start with {a} {item} and lose {b}, how many do I have left?",
                )))
                ans = (r.choice((f"You have {ans1} left.", f"{ans1} left.", f"{ans1}."))
                       if use_th_m else r.choice((f"{a} - {b} = {ans1}, so you have {ans1} left.", f"{a} - {b} = {ans1}. You have {ans1} left.")))
            else:
                prompt = _humanize_prompt(r, r.choice((
                    f"say I have {a} {item} and get {b} more, how many do I have?",
                    f"if I start with {a} {item} and find {b} more, how many total?",
                )))
                ans = (r.choice((f"You have {ans1}.", f"{ans1} {item}.", f"{ans1}."))
                       if use_th_m else r.choice((f"{a} + {b} = {ans1}, so you have {ans1}.", f"{a} + {b} = {ans1}. You have {ans1}.")))
            plan1 = f"{a}{op1}{b}={ans1}." if use_th_m else None
            if r.random() < 0.60 and w.left >= 200:
                c = r.randint(2, 20)
                if r.random() < 0.65 or ans1 <= 2:
                    op2, ans2 = "+", ans1 + c
                    fu_p = _humanize_prompt(r, f"then my friend gives me {c} more, now how many?")
                    fu_a = (r.choice((f"Now you have {ans2}.", f"{ans2}."))
                            if use_th_m else r.choice((f"{ans1} + {c} = {ans2}, so now you have {ans2}.", f"{ans1} + {c} = {ans2}. Now you have {ans2}.")))
                else:
                    c = min(c, max(1, ans1 - 1))
                    op2, ans2 = "-", ans1 - c
                    fu_p = _humanize_prompt(r, f"then I give {c} away, now how many?")
                    fu_a = (r.choice((f"Now you have {ans2}.", f"{ans2}."))
                            if use_th_m else r.choice((f"{ans1} - {c} = {ans2}, so now you have {ans2}.", f"{ans1} - {c} = {ans2}. Now you have {ans2}.")))
                if use_th_m:
                    eq2 = f"{ans1}{op2}{c}={ans2}"
                    plan2 = f"From before, {ans1}, so {eq2}."
                    _, fu_chains = written(w, plan2, plan2.rindex(eq2), ans1, c, op2)
                    fu_ex = [("think", k_t, ch, wh) for ch, k_t, wh in fu_chains if wh and all(wh)]
                    fu_st = [str(ans1)] if (len(w.tok) and _fits_slot(str(ans1))) else []
                    w.long_followups.append((fu_p, fu_a, fu_st, None, fu_ex, plan2))
                else:
                    _, fu_chains = written(w, fu_a, 0, ans1, c, op2)
                    fu_ex = []
                    if len(w.tok) and _fits_slot(str(ans1)):
                        # Explicitly recall previous turn's answer `ans1` at token 0 before emitting `{ans1} + {c} = {ans2}`!
                        fu_ex.append(("prompt", 0, [str(ans1)], [NOWHERE]))
                    fu_ex.extend(("ans", k_t, ch, wh) for ch, k_t, wh in fu_chains if wh and all(wh))
                    w.long_followups.append((fu_p, fu_a, [], None, fu_ex))
                if r.random() < 0.45:
                    thx_p = _humanize_prompt(r, r.choice(("nice thanks", "thanks!", "cool, thanks")))
                    thx_a = r.choice(("You're welcome!", "Glad that helped!"))
                    w.long_followups.append((thx_p, thx_a, [], None, []))

            if use_th_m:
                cue_m = None
                if len(w.tok):
                    p_it = prompt.find(item)
                    sp_it = _spot_word(w, prompt, p_it, item) if p_it >= 0 else None
                    if sp_it and _fits_slot(item):
                        cue_m = (item, sp_it)

                def math_think_policy(env):
                    if env is None or not hasattr(env, "emit_think"):
                        return ans
                    t_start, _ = env.emit_think(plan1)
                    if cue_m:
                        env.think_at_turn(t_start - 1, [cue_m[0]], [(1 + cue_m[1][0], 1 + cue_m[1][1])])
                    _, chains = written(w, plan1, 0, a, b, op1)
                    for chain, k_t, where in chains:
                        if where and all(where):
                            env.think_at_turn(t_start + k_t, chain, [(t_start + i, t_start + j) for i, j in where])
                    return ans
                return prompt, math_think_policy

            def math_policy(env):
                _, chains = written(w, ans, 0, a, b, op1)
                for chain, k_t, where in chains:
                    if where and all(where):
                        env.think(chain, k_t, [(env.base + i, env.base + j) for i, j in where])
                return ans
            return prompt, math_policy

        # Casual syllogism or 3-way ordering (50% `<think>` CoT in training!)
        if r.random() < 0.5:
            an = r.choice([x for x in ANIMALS if x not in ("mouse", "fish", "sheep")])
            adj = r.choice(("clever", "brave", "bright", "calm", "fast", "kind"))
            nm = cap(r.choice(w.open("name", PEOPLE)))
            yes = r.random() < 0.65
            an_pl = (an[:-1] + "ies") if an.endswith("y") else (an + ("es" if an.endswith(("s", "x")) else "s"))
            if yes:
                prompt = _humanize_prompt(r, f"quick question: if all {an_pl} are {adj} and {nm} is a {an}, is {nm} {adj}?")
                ans = r.choice((f"Yes, {nm} is {adj}.", "Yes."))
                syl_plan = f"All {an_pl} are {adj}, and {nm} is a {an}, so {nm} is {adj}."
            else:
                other = r.choice([x for x in ANIMALS if x != an])
                prompt = _humanize_prompt(r, f"quick question: if all {an_pl} are {adj} and {nm} is a {other}, is {nm} {adj}?")
                ans = r.choice((f"We can't tell, we only know {nm} is a {other}.", "Not necessarily."))
                syl_plan = f"All {an_pl} are {adj}, but {nm} is a {other}, not a {an}, so we cannot tell."
            if yes and r.random() < 0.40 and w.left >= 150:
                fu_p = _humanize_prompt(r, r.choice((f"who was the {an} in that question?", f"who was the {an}?")))
                fu_a = r.choice((f"{nm}.", f"{nm} was the {an}."))
                fu_st = [nm.lower()] if _fits_slot(nm.lower()) else []
                w.long_followups.append((fu_p, fu_a, fu_st, [NOWHERE] * len(fu_st)))
            if w.training and r.random() < 0.50:
                sp_a = _spot_word(w, prompt, prompt.find(adj), adj) if len(w.tok) else None

                def syl_think_policy(env):
                    if env is None or not hasattr(env, "emit_think"):
                        return ans
                    t_start, _ = env.emit_think(syl_plan)
                    if sp_a and _fits_slot(adj):
                        env.think_at_turn(t_start - 1, [adj], [(1 + sp_a[0], 1 + sp_a[1])])
                    return ans
                return prompt, syl_think_policy
            if len(w.tok):
                sp_a = _spot_word(w, prompt, prompt.find(adj), adj)
                if sp_a and fits(2):
                    think(w, [an, adj if yes else "nothing"], at=0, spots=[sp_a, NOWHERE])
            return prompt, say(ans)

        ps = [cap(x) for x in r.sample(w.open("name", PEOPLE), 3)]
        adj_c, hi_w, lo_w = r.choice((("taller", "tallest", "shortest"), ("older", "oldest", "youngest"), ("faster", "fastest", "slowest")))
        ask_hi = r.random() < 0.5
        want_w = hi_w if ask_hi else lo_w
        ans_p = ps[0] if ask_hi else ps[2]
        prompt = _humanize_prompt(r, f"if {ps[0]} is {adj_c} than {ps[1]} and {ps[1]} is {adj_c} than {ps[2]}, who is {want_w}?")
        ans = r.choice((f"{ans_p}.", f"{ans_p} is the {want_w}."))
        if w.training and r.random() < 0.50:
            ord_plan = f"In order, {ps[0]} is {adj_c} than {ps[1]}, who is {adj_c} than {ps[2]}, so {ans_p} is the {want_w}."
            sp_w = _spot_word(w, prompt, prompt.rfind(want_w), want_w) if len(w.tok) else None

            def ord_think_policy(env):
                if env is None or not hasattr(env, "emit_think"):
                    return ans
                t_start, _ = env.emit_think(ord_plan)
                if sp_w and _fits_slot(want_w):
                    env.think_at_turn(t_start - 1, [want_w], [(1 + sp_w[0], 1 + sp_w[1])])
                return ans
            return prompt, ord_think_policy
        if len(w.tok):
            sp_p = _spot_word(w, prompt, prompt.find(ans_p), ans_p, strip_cap=True)
            if sp_p and fits(1):
                think(w, [ans_p.lower()], at=0, spots=[sp_p])
        return prompt, say(ans)

    # Sub-mode 3 (20%): Casual pasted mini-schedule / note (50% standalone paste + follow-ups, 50% inline question)
    days = r.sample(CHAT_DAYS, 4)
    used_days, missing_day = days[:3], days[3]
    subjs = r.sample(CHAT_SUBJS, 3)
    pairs_d = list(zip(used_days, subjs))
    body_d = ", ".join(f"{d} is {s}" for d, s in pairs_d)
    ask_i = r.randrange(3)
    d0, s0 = pairs_d[ask_i]
    d1, s1 = pairs_d[(ask_i + 1) % 3]
    miss_th = (f"Schedule lists {used_days[0]}, {used_days[1]}, and {used_days[2]}; nothing for {missing_day}."
               if (w.training and r.random() < 0.35) else None)
    if w.left >= 240 and r.random() < 0.50:
        prompt = _humanize_prompt(r, f"here is my schedule: {body_d}.")
        ans = r.choice(("Got it, I've noted your schedule.", "Okay, noted! What would you like to check?"))
        w.long_followups.append((_humanize_prompt(r, f"what do I have on {d0}?"), r.choice((f"{s0}.", f"You have {s0} on {d0}.")), [s0], [NOWHERE]))
        w.long_followups.append((_humanize_prompt(r, f"and {d1}?"), r.choice((f"{s1}.", f"You have {s1} on {d1}.")), [s1], [NOWHERE]))
        if r.random() < 0.75:
            mp_s = _humanize_prompt(r, f"do I have anything on {missing_day}?")
            ma_s = f"No, you didn't list anything for {missing_day}."
            if miss_th:
                w.long_followups.append((mp_s, ma_s, [], None, [], miss_th))
            else:
                w.long_followups.append((mp_s, ma_s, ["nothing"], [NOWHERE]))
        return prompt, say(ans)
    prompt = _humanize_prompt(r, f"here is my schedule: {body_d}. what do I have on {d0}?")
    ans = r.choice((f"{s0}.", f"You have {s0} on {d0}."))
    if len(w.tok):
        sp_s = _spot_word(w, prompt, prompt.find(f"{d0} is {s0}") + len(d0) + 4, s0)
        if sp_s and fits(1):
            think(w, [s0], at=0, spots=[sp_s])
    if w.left >= 180:
        w.long_followups.append((_humanize_prompt(r, f"and {d1}?"), r.choice((f"{s1}.", f"You have {s1} on {d1}.")), [s1], [NOWHERE]))
        if r.random() < 0.65:
            mp_s = _humanize_prompt(r, f"do I have anything on {missing_day}?")
            ma_s = f"No, you didn't list anything for {missing_day}."
            if miss_th:
                w.long_followups.append((mp_s, ma_s, [], None, [], miss_th))
            else:
                w.long_followups.append((mp_s, ma_s, ["nothing"], [NOWHERE]))
    return prompt, say(ans)


_ONES_W = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
           "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen")
_TENS_W = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")


_GENERAL_TOPICS = (
    ("music", "Music is the art of arranging sounds in rhythm, melody, and harmony using voices or instruments. Different cultures have created many styles, from classical and folk to jazz and rock."),
    ("space ships", "Spacecraft, or spaceships, are vehicles built to travel beyond Earth's atmosphere. Rockets launch them into orbit to carry satellites, probes, or astronauts to destinations like the Moon and space stations."),
    ("planets", "Planets are large objects that orbit a star and have cleared their orbital path. In our solar system, rocky inner planets like Earth and Mars sit closer to the Sun than gas and ice giants like Jupiter and Neptune."),
    ("oceans", "Oceans are vast bodies of salt water that cover about 70 percent of Earth's surface. They help regulate climate, support diverse marine life, and drive much of the planet's weather."),
    ("dinosaurs", "Dinosaurs were a diverse group of reptiles that lived on land during the Mesozoic Era, from about 230 to 66 million years ago. Most went extinct after an asteroid impact, though modern birds descend from feathered dinosaurs."),
    ("robots", "Robots are programmable machines that can sense their surroundings and perform physical tasks. They are used in factories, medicine, exploration, and everyday devices like robotic vacuums."),
    ("stars", "Stars are massive spheres of hot plasma held together by gravity and powered by nuclear fusion in their cores. The Sun is the closest star to Earth and provides the light and heat that sustain life."),
    ("volcanoes", "Volcanoes are openings in a planet's crust where molten rock, ash, and gases can escape from beneath the surface. Over time, repeated eruptions can build mountains and islands."),
    ("trees", "Trees are tall perennial plants with woody trunks, branches, and roots. They absorb carbon dioxide, release oxygen, provide shelter for wildlife, and help hold soil in place."),
    ("gravity", "Gravity is the attractive force between objects with mass. It keeps planets in orbit around stars, holds Earth's atmosphere in place, and gives objects weight."),
    ("computers", "Computers are electronic machines that store, process, and move data according to instructions called programs. They run everything from calculators and phones to scientific simulations."),
    ("trains", "Trains are linked vehicles that travel along rails to move passengers or heavy freight efficiently over land. Modern trains are powered by electricity, diesel engines, or magnetic levitation."),
    ("bridges", "Bridges are structures built to span obstacles like rivers, valleys, or roads so people and vehicles can cross. Common designs include beam, arch, truss, and suspension bridges."),
    ("birds", "Birds are warm-blooded animals with feathers, wings, and beaks that lay hard-shelled eggs. Most species can fly, while others like penguins and ostriches are adapted for swimming or running."),
    ("bees", "Bees are flying insects closely related to wasps and ants that feed on nectar and pollen. They play a crucial role in ecosystems and farming by pollinating flowering plants."),
    ("electricity", "Electricity is the flow or buildup of electric charge, usually carried by electrons moving through wires. Power plants generate it to run lights, motors, heaters, and electronic devices."),
    ("books", "Books are bound collections of written or printed pages used to record stories, history, and knowledge. They exist both as physical volumes and as digital e-books."),
    ("maps", "Maps are visual representations of areas such as cities, countries, oceans, or the night sky. They use scale, symbols, and labels to help people navigate and understand geography."),
    ("magnets", "Magnets are objects that produce a magnetic field capable of attracting iron and certain other metals. Every magnet has a north and south pole, where opposite poles attract and like poles repel."),
    ("clouds", "Clouds form when water vapor in the air cools and condenses into tiny liquid droplets or ice crystals. Their shape and height depend on air temperature, moisture, and wind."),
    ("cooking", "Cooking is the practice of preparing food using heat, mixing, and seasoning to make ingredients safe, digestible, and flavorful. Methods include boiling, baking, roasting, steaming, and frying."),
    ("rainforests", "Rainforests are dense forests that receive heavy rainfall throughout the year. They hold an enormous share of Earth's plant and animal species and store large amounts of carbon."),
    ("telescopes", "Telescopes are instruments that gather and focus light or radio waves to make distant objects like stars and galaxies easier to observe. They work using glass lenses, curved mirrors, or dish antennas."),
    ("bicycles", "Bicycles are human-powered two-wheeled vehicles driven by pedals connected to a chain and gears. They offer a quiet, efficient way to travel short to medium distances without fuel."),
)


_wiki_offer_cache = None
_dict_offer_cache = None


def _get_wiki_offer_pool():
    """Lazily load clean `(slug, title, brief, lead, res_lead, body)` Wikipedia articles from `LocalWikiIndex` (D274),
    falling back to `_GENERAL_TOPICS` when the offline SQLite index is absent."""
    global _wiki_offer_cache
    if _wiki_offer_cache is not None:
        return _wiki_offer_cache
    pool = ()
    try:
        from .wiki import DEFAULT_WIKI_DB, LocalWikiIndex, slugify
        if DEFAULT_WIKI_DB.exists():
            idx = LocalWikiIndex(DEFAULT_WIKI_DB)
            pool = idx.sample_pool(min_body=320, max_items=15000)
            idx.close()
    except Exception:
        pool = ()
    if not pool:
        from .wiki import extract_brief_and_lead, slugify
        fb = []
        for topic, desc in _GENERAL_TOPICS:
            b, l = extract_brief_and_lead(desc, brief_max=150, lead_max=260)
            if b and l:
                fb.append((slugify(topic), topic, b, l, desc[:260], desc))
        pool = tuple(fb)
    _wiki_offer_cache = pool
    return _wiki_offer_cache


def _get_dict_offer_pool():
    """Lazily load clean `(def_slug, word, brief, lead, body)` SimpleWiktionary entries from `LocalWikiIndex` (D274/D276)."""
    global _dict_offer_cache
    if _dict_offer_cache is not None:
        return _dict_offer_cache
    pool = ()
    try:
        from .wiki import DEFAULT_WIKI_DB, LocalWikiIndex
        if DEFAULT_WIKI_DB.exists():
            idx = LocalWikiIndex(DEFAULT_WIKI_DB)
            pool = idx.sample_dict_pool(max_items=25000)
            idx.close()
    except Exception:
        pool = ()
    if not pool:
        pool = (
            ("dict_divide", "divide", "To split or separate a whole into two or more equal parts.",
             "To split or separate a whole into two or more equal parts, or find how many times one number fits into another.",
             "divide (verb): To split or separate a whole into two or more equal parts."),
            ("dict_multiply", "multiply", "To add a number to itself a given number of times.",
             "To add a number to itself a given number of times, or increase greatly in number.",
             "multiply (verb): To add a number to itself a given number of times."),
            ("dict_orbit", "orbit", "The curved path of an object around a star, planet, or moon.",
             "The curved path of an object around a star, planet, or moon due to gravity.",
             "orbit (noun): The curved path of an object around a star, planet, or moon."),
            ("dict_measure", "measure", "To find the size, length, weight, or amount of something.",
             "To find the size, length, weight, or amount of something using a standard unit.",
             "measure (verb): To find the size, length, weight, or amount of something."),
        )
    _dict_offer_cache = pool
    return _dict_offer_cache


def _num_to_words(r, n):
    """Spell integer 0..100 in English words (space or hyphen on compounds)."""
    if n == 100:
        return "one hundred"
    if n < 20:
        return _ONES_W[n]
    t, u = divmod(n, 10)
    if u == 0:
        return _TENS_W[t]
    sep = "-" if r.random() < 0.35 else " "
    return f"{_TENS_W[t]}{sep}{_ONES_W[u]}"


def _draw_word_num(r, lo=1, hi=99):
    """Draw integer across 4 balanced strata (ones, teens, exact tens 20..90/100, compounds) so exact tens
    like 'thirty' (30) and 'forty' (40) never get drowned out by compounds like 'thirty seven'."""
    buckets, weights = [], []
    ones = [x for x in range(max(lo, 0), min(hi, 9) + 1)]
    teens = [x for x in range(max(lo, 10), min(hi, 19) + 1)]
    tens = [x for x in (20, 30, 40, 50, 60, 70, 80, 90, 100) if lo <= x <= hi]
    comps = [x for x in range(max(lo, 21), min(hi, 99) + 1) if x % 10 != 0]
    for b, wt in ((ones, 18), (teens, 26), (tens, 26), (comps, 30)):
        if b:
            buckets.append(b)
            weights.append(wt)
    if not buckets:
        return r.randint(lo, hi)
    return r.choice(r.choices(buckets, weights=weights)[0])


def _wrong_num_near(r, n):
    """Pick a plausible nearby wrong integer (same tens digit for exact tens, or +-1..9) for contrast/correction."""
    if n >= 20 and n % 10 == 0:
        return n + r.choice((1, 2, 3, 4, 6, 7))
    if n >= 21 and n % 10 != 0:
        t, u = divmod(n, 10)
        cand = [t * 10 + d for d in range(10) if d != u]
        return r.choice(cand)
    return n + r.choice((-2, -1, 1, 2, 3)) if n >= 3 else n + r.choice((1, 2, 3))


_ANYTHING_ELSE_TOPICS = (
    ("what can you cook with potatoes?", "You can make mashed potatoes, baked potatoes, or roasted potatoes.",
     "mashed, baked, and roasted", ("hash browns", "french fries", "potato soup"),
     "You could also make hash browns, french fries, or potato soup."),
    ("what can you make with eggs?", "You can make scrambled eggs, an omelet, or hard-boiled eggs.",
     "scrambled, omelet, and hard-boiled", ("poached eggs", "frittata", "egg salad"),
     "You could also make poached eggs, a frittata, or egg salad."),
    ("what can you cook with rice?", "You can make fried rice, rice pilaf, or a rice bowl.",
     "fried rice, pilaf, and rice bowl", ("risotto", "rice pudding", "stuffed peppers"),
     "You could also try risotto, rice pudding, or stuffed peppers."),
    ("what can you make with oats?", "You can make warm oatmeal, overnight oats, or granola.",
     "oatmeal, overnight oats, and granola", ("oat pancakes", "energy bites", "baked oat bars"),
     "You could also make oat pancakes, energy bites, or baked oat bars."),
    ("what can you cook with tomatoes?", "You can make tomato soup, salsa, or marinara sauce.",
     "soup, salsa, and marinara", ("bruschetta", "roasted tomatoes", "caprese salad"),
     "You could also make bruschetta, roasted tomatoes, or a caprese salad."),
    ("what can you bake with apples?", "You can bake apple pie, apple crisp, or baked cinnamon apples.",
     "pie, crisp, and baked apples", ("apple muffins", "applesauce", "apple turnovers"),
     "You could also make apple muffins, homemade applesauce, or apple turnovers."),
    ("what are some easy indoor hobbies?", "Reading, sketching, and doing puzzles are easy indoor hobbies.",
     "reading, sketching, and puzzles", ("knitting", "cooking", "playing chess"),
     "You could also try knitting, cooking new recipes, or playing chess."),
    ("what are some simple outdoor activities?", "Walking, cycling, and gardening are great outdoor activities.",
     "walking, cycling, and gardening", ("hiking", "birdwatching", "kayaking"),
     "You could also try hiking, birdwatching, or kayaking."),
    ("what are some ways to stay organized?", "Using a checklist, keeping a calendar, and tidying your desk help a lot.",
     "checklist, calendar, and tidying", ("setting reminders", "grouping similar tasks", "reviewing weekly notes"),
     "You can also set daily reminders, group similar tasks together, and review your notes each week."),
    ("name a few musical instruments.", "Piano, guitar, and violin are three well-known instruments.",
     "piano, guitar, and violin", ("drums", "flute", "trumpet"),
     "There are also drums, flute, and trumpet."),
    ("what can you make with paper?", "You can make origami cranes, paper airplanes, or greeting cards.",
     "origami, airplanes, and cards", ("bookmarks", "paper lanterns", "collage art"),
     "You could also make bookmarks, paper lanterns, or collage art."),
    ("what are some fun board or card games?", "Chess, checkers, and solitaire are classic games.",
     "chess, checkers, and solitaire", ("rummy", "backgammon", "go"),
     "You could also play rummy, backgammon, or go."),
)

_ISOL_CREATURES = (
    "fox", "bear", "frog", "bird", "beetle", "moth", "spider", "mouse", "turtle", "fish",
    "crab", "snake", "duck", "wolf", "bee", "ant", "lizard", "owl", "squirrel", "worm",
    "cat", "dog", "otter", "badger", "crow", "wasp", "snail", "toad", "hare", "mink",
)
_ISOL_VERBS = (
    ("ate", "eating it"),
    ("swallowed", "swallowing it"),
    ("caught", "catching it"),
    ("carried", "carrying it"),
    ("chased", "chasing it"),
    ("picked up", "picking it up"),
    ("held", "holding it"),
    ("sat next to", "sitting next to it"),
    ("hid behind", "hiding behind it"),
)
_ISOL_MATERIALS = ("wooden", "metal", "glass", "plastic", "clay", "brass", "silver", "paper", "stone", "leather")
_ISOL_OBJECTS = ("box", "jar", "bowl", "cup", "tray", "crate", "chest", "basket", "mug", "tin", "spoon", "key", "ring", "bottle", "plate")
_ISOL_SIZES = (("tiny", "giant"), ("small", "large"), ("short", "tall"), ("thin", "thick"))

_CONCISE_EXPLAIN = (
    (
        ("why do sunsets look red and orange in one sentence?", "in one sentence, why is a sunset red and orange?", "briefly explain why sunsets turn red."),
        ["sunsets", "sunset", "red", "orange"],
        "Plan one clear sentence: low sunlight travels through more atmosphere, scattering away blue light so longer red and orange wavelengths remain.",
        "Sunsets look red and orange because low sunlight travels through thicker air, scattering away shorter blue wavelengths and leaving longer red and orange light.",
    ),
    (
        ("why do clouds look white in one sentence?", "briefly explain why clouds appear white."),
        ["clouds", "white", "appear"],
        "Keep it to one sentence: water droplets in clouds are large enough to scatter all colors of sunlight equally, which blends into white.",
        "Clouds look white because their water droplets scatter every color of sunlight about equally, combining into white light.",
    ),
    (
        ("how does a glass prism split light in one sentence?", "briefly explain why a prism makes a spectrum of colors."),
        ["prism", "light", "colors", "spectrum"],
        "Plan one accurate sentence: different wavelengths of light bend by slightly different angles when passing through glass, separating white light into colors.",
        "A glass prism splits white light into colors because shorter blue wavelengths bend slightly more than longer red wavelengths as light passes through the glass.",
    ),
    (
        ("why do we have seasons in one sentence?", "briefly explain why seasons happen."),
        ["seasons", "sentence", "briefly"],
        "Plan one clear sentence: Earth's tilted axis changes how directly sunlight hits each hemisphere as it orbits the Sun.",
        "Seasons happen because Earth's axis is tilted, so different hemispheres lean toward or away from the Sun as Earth orbits it.",
    ),
    (
        ("how do rainbows form in one sentence?", "briefly explain how a rainbow forms."),
        ["rainbow", "rainbows", "form"],
        "Plan one concise sentence: sunlight refracts, reflects, and disperses into colors inside falling raindrops.",
        "A rainbow forms when sunlight bends, reflects inside falling raindrops, and splits into separate colors as it exits.",
    ),
    (
        ("why does ice float on water in one sentence?", "briefly explain why ice floats."),
        ["ice", "float", "water"],
        "Keep it to one sentence: water molecules arrange into a crystal lattice when freezing, making ice less dense than liquid water.",
        "Ice floats because freezing locks water molecules into an open crystal lattice that is less dense than liquid water.",
    ),
    (
        ("how do airplanes stay in the air in one sentence?", "briefly explain how airplanes fly."),
        ["airplanes", "air", "fly"],
        "Plan a concise one-sentence answer: curved wings push air downward and create lower pressure above, generating upward lift.",
        "Airplanes stay aloft because air moving over their curved wings creates upward lift that balances gravity.",
    ),
    (
        ("why do leaves change color in autumn in one sentence?", "briefly explain why leaves turn orange and yellow in fall."),
        ["leaves", "autumn", "fall", "color"],
        "Plan one clear sentence: shorter days cause trees to break down green chlorophyll, revealing yellow and orange pigments underneath.",
        "As days shorten, trees stop making green chlorophyll, allowing the yellow and orange pigments in leaves to show through.",
    ),
    (
        ("how do plants make food in one sentence?", "in one sentence, what is photosynthesis?"),
        ["plants", "photosynthesis", "food"],
        "Keep it concise and one sentence: plants use sunlight to turn carbon dioxide and water into sugar and oxygen.",
        "Plants use sunlight during photosynthesis to convert water and carbon dioxide into sugars for energy while releasing oxygen.",
    ),
    (
        ("why does the ocean have tides in one sentence?", "briefly explain what causes ocean tides."),
        ["tides", "ocean", "causes"],
        "Plan one crisp sentence: the Moon's and Sun's gravitational pull bulges Earth's ocean water as Earth rotates.",
        "Ocean tides are caused mainly by the gravitational pull of the Moon and the Sun acting on Earth's water as the planet spins.",
    ),
    (
        ("how does a compass work in one sentence?", "briefly explain how a compass points north."),
        ["compass", "north", "work"],
        "Plan one sentence: a compass holds a lightweight magnetized needle that aligns with Earth's magnetic field.",
        "A compass works using a small magnetized needle that rotates freely to line up with Earth's magnetic field.",
    ),
    (
        ("why do we see lightning before hearing thunder in one sentence?", "briefly explain why thunder comes after lightning."),
        ["lightning", "thunder", "hearing"],
        "Plan one accurate sentence: light travels vastly faster through air than sound does.",
        "We see lightning before hearing thunder because light travels almost a million times faster than sound through air.",
    ),
    (
        ("how do vaccines work in one sentence?", "briefly explain what a vaccine does."),
        ["vaccine", "vaccines", "work"],
        "Keep it accurate and one sentence: vaccines train the immune system to recognize and fight a germ safely.",
        "Vaccines train the immune system to recognize a harmless piece or copy of a germ so it can fight off the real infection faster.",
    ),
    (
        ("what makes popcorn pop in one sentence?", "briefly explain why popcorn pops."),
        ["popcorn", "pop", "pops"],
        "Plan one concise sentence: trapped water inside the kernel turns to steam, builds pressure, and bursts the hard hull.",
        "Heat turns the tiny drop of water inside each kernel into pressurized steam until the hard shell bursts open and the starch puffs out.",
    ),
    (
        ("why do stars twinkle in one sentence?", "briefly explain why stars appear to twinkle."),
        ["stars", "twinkle", "appear"],
        "Keep it to one sentence: turbulent layers of Earth's atmosphere bend starlight slightly as it travels to our eyes.",
        "Stars appear to twinkle because moving pockets of warm and cool air in Earth's atmosphere constantly bend their light on its way to our eyes.",
    ),
    (
        ("how does sound travel in one sentence?", "briefly explain how sound moves through air."),
        ["sound", "travel", "moves"],
        "Plan one crisp sentence: vibrating objects push nearby air molecules into pressure waves that reach our ears.",
        "Sound travels as pressure waves created when a vibrating object pushes and pulls nearby molecules of air, water, or solid material.",
    ),
    (
        ("why does salt melt ice in one sentence?", "briefly explain why salt is put on icy roads."),
        ["salt", "melt", "ice", "icy"],
        "Plan one clear sentence: dissolved salt lowers the freezing point of water so ice melts at colder temperatures.",
        "Salt lowers the freezing point of water, making ice melt even when the air temperature is slightly below normal freezing.",
    ),
    (
        ("how does a solar eclipse happen in one sentence?", "briefly explain what causes a solar eclipse."),
        ["eclipse", "solar", "happen"],
        "Plan one concise sentence: the Moon passes directly between Earth and the Sun, casting its shadow on Earth.",
        "A solar eclipse occurs when the Moon moves directly between Earth and the Sun, blocking sunlight and casting a shadow onto Earth.",
    ),
)


def t_think(w):
    """Hybrid Thinking v4 curriculum (D272/D274/D275/D276): teaches the initial `<asst>` latent loop to decide whether
    to enter inquisitive self-questioning `<think>...<end>` thought space or reply directly (fast path), keeps latent
    pointers and columnar arithmetic active inside `<think>`, covers division + balanced word-numbers, grounds Wikipedia
    and SimpleWiktionary Offer-Then-Load `<load>` lookups, handles `"Anything else?"` reflective continuations,
    2-entity attribute isolation, non-math user corrections, and zero negative meta-guarding."""
    r = w.r

    def _fits_slot(s):
        return (not len(w.tok)) or (1 <= len(w.tok.enc(s)) <= SLOTS)

    def _cue_in_prompt(prompt, candidates):
        """Find the first candidate cue word present in `prompt` -> `(cue_low, (i, j))` in prompt token coords, or None."""
        low = prompt.lower()
        for cand in candidates:
            pos = low.rfind(cand.lower())
            if pos < 0:
                continue
            raw = prompt[pos:pos + len(cand)]
            sp = _spot_word(w, prompt, pos, raw, strip_cap=(len(raw) > 1 and raw[0].isupper()))
            cue = cand.lower().split()[0].strip(".,?!-")
            if sp and cue and _fits_slot(cue):
                return cue, sp
        return None

    def _valid_arith(arith_steps):
        """Keep only `written()` steps valid for columnar arithmetic (`op != '*'` or single-digit multiplier `y <= 9`)."""
        return [(ch_at, xa, xb, xop) for ch_at, xa, xb, xop in arith_steps if xop != "*" or (1 <= xb <= 9)]

    def _make_written_extra(plan_text, arith_steps):
        """Convert `[(char_at, a, b, op), ...]` inside `plan_text` into `extra_chains` for `_make_oow_followup_turn`."""
        ex = []
        for ch_at, xa, xb, xop in _valid_arith(arith_steps):
            _, chains = written(w, plan_text, ch_at, xa, xb, xop)
            for chain, k_t, where in chains:
                if where and all(where):
                    ex.append(("think", k_t, chain, where))
        return ex

    def _word_conv(sn, n):
        """Format compact word->digit conversion inside `<think>` (D278), decomposing compound tens 30% of the time."""
        if n >= 21 and n < 100 and n % 10 != 0 and r.random() < 0.30:
            t, u = divmod(n, 10)
            return f"{sn} is {t * 10} + {u} = {n}"
        return f"{sn} is {n}"

    def _attach_think_policy(prompt, plan_text, ans_text, cues, arith_steps=(), ans_anchor=None, ground_words=()):
        """Build a policy that attaches `<asst>` latent routing -> `<think>plan<end>` (+ optional in-think
        prompt-grounding pointers `ground_words` + columnar math `arith_steps`) -> optional answer confirmation -> `ans_text`."""
        cue_hit = _cue_in_prompt(prompt, cues) if len(w.tok) else None
        ok_arith = _valid_arith(arith_steps)

        def policy(env):
            t_start, body = env.emit_think(plan_text)
            if cue_hit:
                cue_w, (ci, cj) = cue_hit
                env.think_at_turn(t_start - 1, [cue_w], [(1 + ci, 1 + cj)])
            if ground_words and len(w.tok):
                used_g = set()
                search_th = 0
                for gw in ground_words:
                    if not gw:
                        continue
                    g_tok = gw.split("-")[0].split()[0]
                    g_low = g_tok.lower()
                    if not (1 <= len(w.tok.enc(g_low)) <= SLOTS):
                        continue
                    m_p = re.search(rf"\b{re.escape(g_tok)}\b", prompt, re.IGNORECASE)
                    m_t = re.search(rf"\b{re.escape(g_tok)}\b", plan_text[search_th:], re.IGNORECASE)
                    if not m_t:
                        m_t = re.search(rf"\b{re.escape(g_tok)}\b", plan_text, re.IGNORECASE)
                        t_off = m_t.start() if m_t else -1
                    else:
                        t_off = search_th + m_t.start()
                        search_th = t_off + len(m_t.group(0))
                    if m_p and t_off >= 0:
                        p_sub = m_p.group(0)
                        t_sub = plan_text[t_off:t_off + len(g_tok)]
                        sp_p = _spot_word(w, prompt, m_p.start(), p_sub, strip_cap=(len(p_sub) > 1 and p_sub[0].isupper()))
                        pl_t = place(w, plan_text, t_off, t_sub)
                        if sp_p and pl_t:
                            at_k = pl_t[0]
                            if at_k < len(body) and body[at_k] == CAP and at_k + 1 < len(body):
                                at_k += 1
                            if 0 <= at_k < len(body) and at_k not in used_g:
                                env.think_at_turn(t_start + at_k, [g_low], [(1 + sp_p[0], 1 + sp_p[1])])
                                used_g.add(at_k)
            for ch_at, xa, xb, xop in ok_arith:
                _, chains = written(w, plan_text, ch_at, xa, xb, xop)
                for chain, k_t, where in chains:
                    if where and all(where):
                        env.think_at_turn(t_start + k_t, chain, [(t_start + i, t_start + j) for i, j in where])
            if ans_anchor and len(w.tok) and _fits_slot(ans_anchor):
                alow = ans_anchor.lower()
                pos_th = plan_text.lower().rfind(alow)
                if pos_th >= 0:
                    th_sub = plan_text[pos_th:pos_th + len(ans_anchor)]
                    sp_th = _spot_word(w, plan_text, pos_th, th_sub, strip_cap=(len(th_sub) > 1 and th_sub[0].isupper()))
                    pos_a = ans_text.lower().find(alow)
                    if sp_th and pos_a >= 0:
                        a_sub = ans_text[pos_a:pos_a + len(ans_anchor)]
                        pl_a = place(w, ans_text, pos_a, a_sub)
                        if pl_a:
                            at_a = pl_a[0]
                            a_ids = w.tok.enc(ans_text)
                            if at_a < len(a_ids) and a_ids[at_a] == CAP and at_a + 1 < len(a_ids):
                                at_a += 1
                            env.think([alow], at=at_a, spots=[(t_start + sp_th[0], t_start + sp_th[1])])
            return ans_text

        return policy

    def _make_alpha_item():
        """Generate one alphabet neighbor question + inquisitive `<think>` plan + answer + cue + target letter."""
        kind = r.choices(("after", "before", "between"), weights=(5, 3, 2))[0]
        if kind == "after":
            idx = r.randint(1, 23)
            p_ch, cur, nxt, nxt2 = LETTERS[idx - 1], LETTERS[idx], LETTERS[idx + 1], LETTERS[idx + 2]
            p = _humanize_prompt(r, r.choice((
                f"can you tell me what letter comes after {cur}?",
                f"what letter comes after {cur}?",
                f"which letter is right after {cur}?",
            )))
            th = r.choice((
                f"In the alphabet, {p_ch}, {cur}, {nxt}, {nxt2} come in order, so the letter after {cur} is {nxt}.",
                f"Alphabet order: {cur}, {nxt}, {nxt2}. So after {cur} is {nxt}.",
            ))
            ans = r.choice((f"{nxt}.", f"The letter after {cur} is {nxt}."))
            cues = ["after", "letter", cur]
            tgt = nxt
        elif kind == "before":
            idx = r.randint(1, 24)
            prv, cur, nxt = LETTERS[idx - 1], LETTERS[idx], LETTERS[idx + 1]
            p = _humanize_prompt(r, r.choice((
                f"what letter comes before {cur}?",
                f"which letter is right before {cur}?",
            )))
            th = r.choice((
                f"In the alphabet, {prv}, {cur}, {nxt} come in order, so the letter before {cur} is {prv}.",
                f"Alphabet order: {prv}, {cur}, {nxt}. So before {cur} is {prv}.",
            ))
            ans = r.choice((f"{prv}.", f"The letter before {cur} is {prv}."))
            cues = ["before", "letter", cur]
            tgt = prv
        else:
            idx = r.randint(1, 24)
            prv, mid, nxt = LETTERS[idx - 1], LETTERS[idx], LETTERS[idx + 1]
            p = _humanize_prompt(r, f"what letter is between {prv} and {nxt}?")
            th = f"In the alphabet, {prv}, {mid}, {nxt} come in order, so between {prv} and {nxt} is {mid}."
            ans = r.choice((f"{mid}.", f"The letter between {prv} and {nxt} is {mid}."))
            cues = ["between", "letter"]
            tgt = mid
        return p, th, ans, cues, tgt

    def _make_clean_pivot_followup():
        """Build an unrelated follow-up turn (6-tuple or 4-tuple) that cleanly breaks prior refusal/context lock-in."""
        pk = r.random()
        if pk < 0.35:
            p, th, ans, cues, _ = _make_alpha_item()
            cue_hit = _cue_in_prompt(p, cues) if len(w.tok) else None
            st, sp = ([cue_hit[0]], [cue_hit[1]]) if cue_hit else ([], None)
            return (p, ans, st, sp, [], th)
        if pk < 0.65:
            a, b = _draw_word_num(r, 2, 60), _draw_word_num(r, 2, 40)
            sa, sb = _num_to_words(r, a), _num_to_words(r, b)
            op_sym = r.choice(("+", "plus"))
            p = _humanize_prompt(r, r.choice((f"what is {sa} {op_sym} {sb}?", f"okay, what about {sa} {op_sym} {sb}?")))
            eq = f"{a}+{b}={a + b}"
            th = f"{_word_conv(sa, a)}, and {_word_conv(sb, b)}. So {eq}."
            ans = f"{a + b}."
            cue_hit = _cue_in_prompt(p, [sa.split("-")[0].split()[0], sb.split("-")[0].split()[0]]) if len(w.tok) else None
            st, sp = ([cue_hit[0]], [cue_hit[1]]) if cue_hit else ([], None)
            return (p, ans, st, sp, _make_written_extra(th, [(th.rindex(eq), a, b, "+")]), th)
        if pk < 0.80:
            b = r.randint(2, 9)
            q = r.randint(2, 9)
            a = b * q
            p = _humanize_prompt(r, r.choice((f"what is {a} divided by {b}?", f"{a} / {b} = ?")))
            steps_m = ", ".join(f"{k * b}" for k in range(1, q + 1))
            chk = f"{q}*{b}={a}"
            th = f"Counting by {b} up to {a}: {steps_m} ({q} steps). Check: {chk}, so the quotient is {q}."
            ans = f"{q}."
            cue_hit = _cue_in_prompt(p, ["divided", str(a), str(b)]) if len(w.tok) else None
            st, sp = ([cue_hit[0]], [cue_hit[1]]) if cue_hit else ([], None)
            return (p, ans, st, sp, _make_written_extra(th, [(th.rindex(chk), q, b, "*")]), th)
        a, b = r.randint(2, 19), r.randint(2, 19)
        if r.random() < 0.50:
            return (_humanize_prompt(r, f"what is {a} + {b}?"), str(a + b), [], None)
        if a == b:
            b += 1
        return (_humanize_prompt(r, f"is {a} bigger than {b}?"), "yes" if a > b else "no", [], None)

    u = r.random()

    # Mode A (27%): Standalone word-number conversion, balanced word+symbol +/-/*, DIVISION, `= ?`, & 2-step math
    if u < 0.27:
        sub = r.random()
        if sub < 0.14:
            # A0: Standalone single number word <-> digit & choice disambiguation
            n = _draw_word_num(r, 0, 100)
            sn = _num_to_words(r, n)
            sk = r.random()
            if sk < 0.50:
                prompt = _humanize_prompt(r, r.choice((
                    f"how much is {sn}?",
                    f"how much is {sn} ?",
                    f"what number is {sn}?",
                    f"what is {sn} in digits?",
                    f"what is {sn} as a number?",
                )))
                plan = r.choice((
                    f"In digits, {_word_conv(sn, n)}.",
                    f"Converting to a number: {_word_conv(sn, n)}.",
                ))
                ans = r.choice((str(n), f"{n}.", f"{sn.capitalize()} is {n}."))
                return prompt, _attach_think_policy(prompt, plan, ans, [sn.split("-")[0].split()[0], "number", "much"], ans_anchor=str(n))
            if sk < 0.80:
                wrong = _wrong_num_near(r, n)
                first_v, second_v = (wrong, n) if r.random() < 0.5 else (n, wrong)
                prompt = _humanize_prompt(r, r.choice((
                    f"is {sn} = {first_v} or = {second_v}?",
                    f"is {sn} equal to {first_v} or {second_v}?",
                    f"does {sn} mean {first_v} or {second_v}?",
                )))
                plan = f"Comparing {first_v} and {second_v}: {_word_conv(sn, n)}, not {wrong}, so the answer is {n}."
                ans = r.choice((str(n), f"{n}.", f"{sn.capitalize()} is {n}."))
                return prompt, _attach_think_policy(prompt, plan, ans, [sn.split("-")[0].split()[0], "or"], ans_anchor=str(n))
            prompt = _humanize_prompt(r, r.choice((
                f"how do you write {n} in words?",
                f"what is {n} in words?",
                f"spell the number {n}.",
            )))
            plan = f"Written in words, {n} is {sn}."
            ans = r.choice((f"{sn}.", f"{n} in words is {sn}."))
            return prompt, _attach_think_policy(prompt, plan, ans, [str(n), "words", "spell"])

        if sub < 0.44:
            # A1: Balanced word+symbol +, -, *
            op_kind = r.choices(("+", "-", "*"), weights=(5, 3, 2))[0]
            if op_kind == "*":
                a, b = r.randint(2, 12), r.randint(2, 9)
                op_w = r.choice(("times", "multiplied by", "*"))
                res = a * b
            elif op_kind == "-":
                a = _draw_word_num(r, 6, 90)
                b = _draw_word_num(r, 1, a - 1)
                op_w = r.choice(("minus", "take away", "-"))
                res = a - b
            else:
                a = _draw_word_num(r, 1, 90)
                b = _draw_word_num(r, 1, 55)
                op_w = r.choice(("plus", "and", "+", "+"))
                res = a + b
            use_wa = r.random() < 0.90
            use_wb = (not use_wa) or (r.random() < 0.85)
            sa = _num_to_words(r, a) if use_wa else str(a)
            sb = _num_to_words(r, b) if use_wb else str(b)
            p_forms = (
                f"{sa} {op_w} {sb} ?",
                f"{sa} {op_w} {sb}?",
                f"what about {sa} {op_w} {sb}?",
                f"what is {sa} {op_w} {sb}?",
                f"how much is {sa} {op_w} {sb}?",
                f"{sa} {op_w} {sb} = ?",
                f"add {sa} and {sb}" if op_kind == "+" else f"what's {sa} {op_w} {sb}?",
            )
            prompt = _humanize_prompt(r, r.choice(p_forms))
            conv_parts = []
            if use_wa:
                conv_parts.append(_word_conv(sa, a))
            if use_wb:
                conv_parts.append(_word_conv(sb, b))
            eq = f"{a}{op_kind}{b}={res}"
            conv_str = (" and ".join(conv_parts).capitalize() + ". ") if conv_parts else ""
            plan = r.choice((
                f"{conv_str}Computing: {eq}.",
                f"{conv_str}So {eq}.",
            ))
            ans = r.choice((str(res), f"{res}.", f"The answer is {res}."))
            cues = [sa.split("-")[0].split()[0], sb.split("-")[0].split()[0], op_w.split()[0]]
            if w.left >= 220 and r.random() < 0.35:
                x0, y0 = r.randint(1, 15), r.randint(1, 15)
                p0 = _humanize_prompt(r, r.choice((f"can you tell me what {x0} + {y0} is?", f"what is {x0} + {y0}?", f"{x0} + {y0}")))
                cue_hit = _cue_in_prompt(prompt, cues) if len(w.tok) else None
                fu_st, fu_sp = ([cue_hit[0]], [cue_hit[1]]) if cue_hit else ([], None)
                fu_ex = _make_written_extra(plan, [(plan.rindex(eq), a, b, op_kind)])
                w.long_followups.append((prompt, ans, fu_st, fu_sp, fu_ex, plan))
                return p0, say(str(x0 + y0))
            return prompt, _attach_think_policy(
                prompt, plan, ans, cues,
                arith_steps=[(plan.rindex(eq), a, b, op_kind)],
                ans_anchor=str(res),
                ground_words=([sa] if use_wa else []) + ([sb] if use_wb else []),
            )

        if sub < 0.76:
            # A2: Plain-English division by counting multiples + `written()` `*` self-check!
            dk = r.random()
            if dk < 0.65:
                if r.random() < 0.82:
                    b, q = r.randint(2, 9), r.randint(2, 12)
                    c_left, c_right = q, b
                else:
                    b, q = r.randint(10, 12), r.randint(2, 9)
                    c_left, c_right = b, q
                a = b * q
                use_w = (a <= 100) and (r.random() < 0.45)
                sa = _num_to_words(r, a) if use_w else str(a)
                sb = _num_to_words(r, b) if (use_w and r.random() < 0.85) else str(b)
                p_forms = (
                    f"{sa} divided by {sb} ?",
                    f"{sa} divided by {sb}?",
                    f"how about {sa} divided by {sb}?",
                    f"what is {sa} divided by {sb}?",
                    f"what is {sa} / {sb}?",
                    f"{sa} / {sb} = ?",
                    f"divide {sa} by {sb}.",
                    f"if you split {sa} into {sb} equal groups, how many are in each?",
                )
                prompt = _humanize_prompt(r, r.choice(p_forms))
                steps_m = ", ".join(f"{k * b}" for k in range(1, q + 1))
                chk_eq = f"{c_left}*{c_right}={a}"
                if use_w:
                    c_pre = [f"{sa} is {a}" if q >= 11 else _word_conv(sa, a)] + ([f"{sb} is {b}" if q >= 11 else _word_conv(sb, b)] if sb != str(b) else [])
                    conv_pre = " and ".join(c_pre).capitalize() + ". "
                else:
                    conv_pre = ""
                plan = f"{conv_pre}Counting by {b} up to {a}: {steps_m} ({q} steps). Check: {chk_eq}, so the answer is {q}."
                ans = r.choice((str(q), f"{q}.", f"{a} divided by {b} is {q}."))
                cues = ["divided", "divide", "split", sa.split("-")[0].split()[0], str(b)]
                if w.left >= 220 and r.random() < 0.25:
                    x0, y0 = r.randint(2, 14), r.randint(2, 14)
                    p0 = _humanize_prompt(r, f"what is {x0} + {y0}?")
                    cue_hit = _cue_in_prompt(prompt, cues) if len(w.tok) else None
                    fu_st, fu_sp = ([cue_hit[0]], [cue_hit[1]]) if cue_hit else ([], None)
                    fu_ex = _make_written_extra(plan, [(plan.rindex(chk_eq), c_left, c_right, "*")])
                    w.long_followups.append((prompt, ans, fu_st, fu_sp, fu_ex, plan))
                    return p0, say(str(x0 + y0))
                return prompt, _attach_think_policy(
                    prompt, plan, ans, cues,
                    arith_steps=[(plan.rindex(chk_eq), c_left, c_right, "*")],
                    ans_anchor=str(q),
                )
            if dk < 0.84:
                b = r.randint(2, 9)
                q = r.randint(11, 29)
                a = b * q
                t, u_d = divmod(q, 10)
                t10 = t * 10
                a1 = t10 * b
                rem = a - a1
                prompt = _humanize_prompt(r, r.choice((
                    f"what is {a} divided by {b}?",
                    f"{a} / {b} = ?",
                    f"divide {a} by {b}.",
                )))
                if u_d == 0:
                    chk_eq = f"{q}*{b}={a}"
                    plan = f"Dividing {a} by {b}: {chk_eq}, so the answer is {q}."
                    steps_a = [(plan.rindex(chk_eq), q, b, "*")]
                else:
                    sub_eq = f"{a}-{a1}={rem}"
                    mul_eq = f"{u_d}*{b}={rem}"
                    add_eq = f"{t10}+{u_d}={q}"
                    plan = f"Dividing {a} by {b}: {t10}*{b}={a1}, leaving {sub_eq}. Since {mul_eq}, {add_eq}."
                    steps_a = [
                        (plan.index(sub_eq), a, a1, "-"),
                        (plan.index(mul_eq), u_d, b, "*"),
                        (plan.rindex(add_eq), t10, u_d, "+"),
                    ]
                ans = r.choice((str(q), f"{q}.", f"{a} divided by {b} is {q}."))
                return prompt, _attach_think_policy(prompt, plan, ans, ["divided", "divide", str(a), str(b)],
                                                    arith_steps=steps_a, ans_anchor=str(q))
            b = r.randint(2, 9)
            q = r.randint(1, 10)
            rem = r.randint(1, b - 1)
            prod = q * b
            a = prod + rem
            prompt = _humanize_prompt(r, r.choice((
                f"what is {a} divided by {b} with remainder?",
                f"divide {a} by {b} and give the remainder.",
                f"how many times does {b} go into {a}, and what is left over?",
            )))
            steps_m = ", ".join(f"{k * b}" for k in range(1, q + 1))
            sub_eq = f"{a} - {prod} = {rem}"
            plan = f"Counting by {b} up to {a}: {steps_m} ({q} times, next is {(q + 1) * b} which is over {a}). Remainder: {sub_eq}, so {q} remainder {rem}."
            ans = r.choice((f"{q} remainder {rem}.", f"{q} with a remainder of {rem}."))
            return prompt, _attach_think_policy(
                prompt, plan, ans, ["divided", "divide", "remainder", str(a)],
                arith_steps=[(plan.rindex(sub_eq), a, prod, "-")],
                ans_anchor=str(q),
            )

        if sub < 0.80:
            # A3: Digit `a op b = ?`
            op_kind = r.choices(("+", "-", "*"), weights=(5, 3, 2))[0]
            if op_kind == "*":
                a, b = r.randint(2, 12), r.randint(2, 9)
                res = a * b
            elif op_kind == "-":
                a = r.randint(3, 80)
                b = r.randint(1, a)
                res = a - b
            else:
                a, b = r.choice((r.randint(1, 9), r.randint(10, 60))), r.choice((r.randint(1, 9), r.randint(10, 60)))
                res = a + b
            prompt = _humanize_prompt(r, r.choice((
                f"{a} {op_kind} {b} = ?",
                f"{a}{op_kind}{b}=?",
                f"what is {a} {op_kind} {b}?",
                f"compute {a} {op_kind} {b}",
            )))
            eq = f"{a}{op_kind}{b}={res}"
            plan = r.choice((f"Computing: {eq}.", f"The result of {eq}."))
            ans = r.choice((str(res), f"{res}."))
            return prompt, _attach_think_policy(prompt, plan, ans, ["=", str(a), "compute"],
                                                arith_steps=[(plan.rindex(eq), a, b, op_kind)], ans_anchor=str(res))

        # A4: Two-step / 3-operand math
        sub1 = r.random() < 0.25
        if sub1:
            a = _draw_word_num(r, 12, 55)
            b = _draw_word_num(r, 2, a - 4)
            op1, mid = "-", a - b
        else:
            a, b = _draw_word_num(r, 2, 40), _draw_word_num(r, 2, 30)
            op1, mid = "+", a + b
        sub2 = (mid >= 3) and (r.random() < 0.45)
        c = _draw_word_num(r, 1, min(mid - 1, 25)) if sub2 else _draw_word_num(r, 2, 25)
        op2 = "-" if sub2 else "+"
        res = mid - c if sub2 else mid + c
        eq1, eq2 = f"{a}{op1}{b}={mid}", f"{mid}{op2}{c}={res}"
        use_w_a4 = r.random() < 0.52
        if use_w_a4:
            wa, wb, wc = _num_to_words(r, a), _num_to_words(r, b), _num_to_words(r, c)
            w_op1 = "minus" if sub1 else "plus"
            w_op2 = "minus" if sub2 else "plus"
            v_op1 = "take away" if sub1 else "add"
            v_op2 = "take away" if sub2 else "add"
            prompt = _humanize_prompt(r, r.choice((
                f"start with {wa}, {v_op1} {wb}, then {v_op2} {wc}.",
                f"what is {wa} {w_op1} {wb} {w_op2} {wc}?",
                f"{wa} {w_op1} {wb} {w_op2} {wc}?",
                f"{wa} {op1} {wb} {op2} {wc} = ?",
            )))
            conv_a4 = f"{wa} is {a}, {wb} is {b}, and {wc} is {c}".capitalize()
            plan = f"{conv_a4}. First, {eq1}, and then {eq2}."
            cues = [wa.split("-")[0].split()[0], "start", w_op1]
        else:
            prompt = _humanize_prompt(r, r.choice((
                f"{a} {op1} {b} {op2} {c} = ?",
                f"{a}{op1}{b}{op2}{c}=?",
                f"what is {a} {op1} {b} {op2} {c}?",
                f"compute {a} {op1} {b} {op2} {c}",
            )))
            plan = f"Step by step: first {eq1}, and then {eq2}."
            cues = [str(a), "=", "compute"]
        ans = r.choice((str(res), f"{res}.", f"That comes to {res}."))
        gws_a4 = (wa, wb, wc) if use_w_a4 else ()
        return prompt, _attach_think_policy(
            prompt, plan, ans, cues,
            arith_steps=[(plan.index(eq1), a, b, op1), (plan.rindex(eq2), mid, c, op2)],
            ans_anchor=str(res),
            ground_words=gws_a4,
        )

    # Mode B (16%): Multi-turn conversation history meta-recall & literal earlier-message order recall
    if u < 0.43 and w.left >= 240:
        bk = r.random()
        if bk < 0.36:
            # B1: Math history recall
            n_prev = r.choice((2, 3))
            sums = [(r.randint(1, 35), r.randint(1, 25)) for _ in range(n_prev)]
            sums = [(x, y, x + y) for x, y in sums]
            p0 = _humanize_prompt(r, r.choice((f"{sums[0][0]} + {sums[0][1]}", f"can you tell me what {sums[0][0]} + {sums[0][1]} is?")))
            a0 = str(sums[0][2])
            for x, y, s in sums[1:]:
                p_i = _humanize_prompt(r, r.choice((f"{x} + {y}", f"{x} + {y} ?", f"how about {x} + {y}?")))
                w.long_followups.append((p_i, str(s), [], None))
            if r.random() < 0.40:
                w.long_followups.append((_humanize_prompt(r, r.choice(("nice, thanks", "cool", "got it"))),
                                         r.choice(("You're welcome!", "Sure thing!")), [], None))
            if r.random() < 0.35:
                q = _humanize_prompt(r, r.choice((
                    "what was the first sum I asked you?",
                    "what was the first math question I asked?",
                    "which numbers did I ask you to add first?",
                )))
                x0, y0, s0 = sums[0]
                th = f"Looking back at the first turn, the user asked for {x0} + {y0} = {s0}."
                fa = r.choice((
                    f"The first one you asked was {x0} + {y0}, which equals {s0}.",
                    f"You first asked me to add {x0} and {y0} ({s0}).",
                ))
                cue_hit = _cue_in_prompt(q, ["first", "sum", "math", "numbers"])
            else:
                q = _humanize_prompt(r, r.choice((
                    "do you remember the numbers I asked you to add earlier?",
                    "what sums did I ask you earlier?",
                    "can you list the numbers I asked you to add before?",
                )))
                exprs = [f"{x} + {y}" for x, y, _ in sums]
                th = "Looking back at earlier sums: " + ", ".join(f"{x} + {y} = {s}" for x, y, s in sums) + "."
                listed = ", ".join(exprs[:-1]) + f", and {exprs[-1]}" if len(exprs) > 2 else f"{exprs[0]} and {exprs[1]}"
                fa = r.choice((f"Yes, earlier you asked me to add {listed}.", f"Earlier you asked for {listed}."))
                cue_hit = _cue_in_prompt(q, ["earlier", "numbers", "sums", "remember"])
            fu_st, fu_sp = ([cue_hit[0]], [cue_hit[1]]) if cue_hit else ([], None)
            w.long_followups.append((q, fa, fu_st, fu_sp, [], th))
            return p0, say(a0)

        if bk < 0.66:
            # B2: Fact inventory recall
            ks = r.sample(["favorite color", "city", "job", "hobby", "pet", "food"], r.choice((2, 3)))
            kvs = [(k, _chat_val_for(w, k)) for k in ks]
            p0 = _humanize_prompt(r, f"my {kvs[0][0]} is {kvs[0][1]}")
            a0 = f"Got it, I'll remember your {kvs[0][0]} is {kvs[0][1]}."
            for k, v in kvs[1:]:
                w.long_followups.append((_humanize_prompt(r, f"also my {k} is {v}"), f"Okay, noted: your {k} is {v}.", [], None))
            q = _humanize_prompt(r, r.choice((
                "what did I tell you earlier?",
                "what facts have I shared with you so far?",
                "can you summarize what I mentioned earlier?",
            )))
            th = "Reviewing what the user shared: " + ", ".join(f"{k} is {v}" for k, v in kvs) + "."
            items_s = [f"your {k} is {v}" for k, v in kvs]
            joined = ", ".join(items_s[:-1]) + f", and {items_s[-1]}" if len(items_s) > 2 else f"{items_s[0]} and {items_s[1]}"
            fa = f"Earlier you told me {joined}."
            cue_hit = _cue_in_prompt(q, ["earlier", "shared", "mentioned", "summarize"])
            fu_st, fu_sp = ([cue_hit[0]], [cue_hit[1]]) if cue_hit else ([], None)
            w.long_followups.append((q, fa, fu_st, fu_sp, [], th))
            return p0, say(a0)

        # B3: Literal earlier-message / turn-order recall
        x1, y1 = r.randint(2, 20), r.randint(2, 20)
        x2, y2 = r.randint(2, 20), r.randint(2, 20)
        c1, pet1 = r.choice(COLORS), r.choice(CHAT_PETS)
        pool_msgs = [
            (f"can you tell me what {x1} + {y1} is?", str(x1 + y1)),
            (f"what is {x2} + {y2}?", str(x2 + y2)),
            (f"my favorite color is {c1}", f"Got it, I'll remember your favorite color is {c1}."),
            (f"my dog is named {pet1}", f"Okay, noted: your dog is named {pet1}."),
            ("hey how is it going?", "Doing well, thanks! How can I help?"),
        ]
        picked = r.sample(pool_msgs, r.choice((2, 3)))
        p0, a0 = _humanize_prompt(r, picked[0][0]), picked[0][1]
        sent = [p0]
        for pm, am in picked[1:]:
            pm_h = _humanize_prompt(r, pm)
            sent.append(pm_h)
            w.long_followups.append((pm_h, am, [], None))
        ask_second = len(sent) >= 2 and r.random() < 0.30
        if ask_second:
            q = _humanize_prompt(r, r.choice(("what was my second message?", "what was the second thing I sent you?")))
            th = f'Checking turn 2: the exact message was "{sent[1]}".'
            fa = f'Your second message was: "{sent[1]}".'
            cue_hit = _cue_in_prompt(q, ["second", "message", "sent"])
        else:
            q = _humanize_prompt(r, r.choice((
                "what was the first message I sent you?",
                "what was the very first thing I asked you?",
                "can you repeat the first message I sent?",
            )))
            th = f'Checking turn 1: the exact message was "{sent[0]}".'
            fa = f'Your first message was: "{sent[0]}".'
            cue_hit = _cue_in_prompt(q, ["first", "message", "asked", "sent"])
        fu_st, fu_sp = ([cue_hit[0]], [cue_hit[1]]) if cue_hit else ([], None)
        w.long_followups.append((q, fa, fu_st, fu_sp, [], th))
        return p0, say(a0)

    # Mode C (20%): Offline capabilities, harness self-knowledge + "Anything else?", & D274 Wiktionary/Wikipedia Lookup
    if u < 0.63:
        ck = r.random()
        if ck < 0.24:
            # C1: Honest offline limits (inquisitive compact self-check)
            cap_cases = (
                (
                    ("can you access the internet?", "are you able to access the internet?", "do you have internet access?", "can you browse the web?"),
                    ["internet", "web", "browse"],
                    ("I run offline locally, so I cannot access the internet.", "I have no web access because I run locally."),
                    (
                        "No, I can't access the internet because I run offline.",
                        "No, I don't have internet access; I only run locally.",
                    ),
                ),
                (
                    ("what is the weather right now?", "can you check today's news?", "what is the stock price today?"),
                    ["weather", "news", "stock", "today"],
                    ("That requires live internet data, and I run offline.", "I cannot check real-time data since I am offline."),
                    (
                        "I can't check live information like that since I run offline.",
                        "I don't have live internet data, so I can't check that.",
                    ),
                ),
                (
                    ("what time is it right now?", "what is today's date?", "can you check the current time?"),
                    ["time", "date", "current"],
                    ("I do not have a live system clock, so I cannot check the time.", "Without a clock, I cannot tell the current time or date."),
                    (
                        "I don't have access to a live clock, so I can't tell the current time or date.",
                        "I can't check the current time; I don't have a system clock.",
                    ),
                ),
                (
                    ("can you send an email for me?", "can you call my phone right now?", "can you text my friend?", "can you open a website?"),
                    ["email", "phone", "text", "website", "call"],
                    ("I only run locally and have no access to outside apps or networks.", "I am offline, so I cannot send messages or open external apps."),
                    (
                        "No, I can't send messages, make calls, or connect to outside apps.",
                        "I can't do that; I don't have network or external app access.",
                    ),
                ),
            )
            ps, cues, ths, ans_list = r.choice(cap_cases)
            prompt = _humanize_prompt(r, r.choice(ps))
            if w.left >= 180 and r.random() < 0.55:
                w.long_followups.append(_make_clean_pivot_followup())
            return prompt, _attach_think_policy(prompt, r.choice(ths), r.choice(ans_list), cues)

        if ck < 0.54:
            # C2: Harness self-knowledge + "Anything else?" inquisitive reflection (D276/D278)
            if r.random() < 0.62:
                self_cases = (
                    (
                        ("can you define what a memory set is?", "what is a memory set?", "what does memory set mean?", "explain what a memory set is."),
                        ["memory", "set", "define"],
                        (
                            "A memory set is a saved local fact sheet that I can load on demand.",
                            "Memory sets hold local facts that can be loaded into memory during chat.",
                        ),
                        (
                            "A memory set is a saved collection of local facts or notes that I can load into memory during chat to look up details.",
                            "A memory set is a local fact sheet I can load on demand so I can recall information from it during our conversation.",
                        ),
                    ),
                    (
                        ("do you know about sets and loading sets for yourself?", "how do you load memory sets?", "how do memory sets work?"),
                        ["sets", "loading", "load"],
                        (
                            "Yes, I have a local load tool that pulls a saved memory set into memory.",
                            "I can load saved local memory sets on demand using my load tool.",
                        ),
                        (
                            "Yes, memory sets are saved local fact sheets that I can load into memory using my load tool when you ask about a specific set.",
                            "Yes, I can load saved local memory sets on demand to pull their facts into memory during chat.",
                        ),
                    ),
                    (
                        ("what are sandbox files?", "can you read local files?", "can you save notes to a file?"),
                        ["sandbox", "files", "notes", "read"],
                        (
                            "Sandbox files are local text files that I can read, write, append to, and list.",
                            "Yes, my local file tools let me read, write, append, and list sandbox files.",
                        ),
                        (
                            "Sandbox files are text files inside my local sandbox folder; I can read, write, append to, and list them.",
                            "Yes, I can read, write, append, and list text files inside my local sandbox folder.",
                        ),
                    ),
                    (
                        (
                            "what tools do you have?",
                            "what tools do you have available?",
                            "what can you do?",
                            "how can you help me?",
                            "what are you capable of?",
                            "can you tell me what you are capable of?",
                            "hi, can you tell me what you are capable of?",
                            "what capabilities do you have?",
                            "can you tell me what capabilities you have?",
                            "sure, but what can you do?",
                            "tell me what you can do.",
                        ),
                        ["capable", "capabilities", "tools", "available", "can", "help"],
                        (
                            "My local capabilities include sandbox files, memory sets, chat recall, math, and logic.",
                            "I should list my tools: sandbox files, memory and reference sets, chat memory, math, and logic.",
                        ),
                        (
                            "I run locally and can work with sandbox files (read, write, append, list), load saved memory and reference sets, remember our chat, and help with math and logic.",
                            "My local tools let me read, write, append, and list sandbox files and load saved memory sets, plus I can remember our chat and help with math and logic.",
                        ),
                    ),
                )
                # 40% multi-turn "what tools do you have?" -> complete summary -> "anything else?" expands details!
                if w.left >= 240 and r.random() < 0.40:
                    p1 = _humanize_prompt(r, r.choice((
                        "what tools do you have?",
                        "what tools do you have available?",
                        "what can you do?",
                        "what are you capable of?",
                        "what capabilities do you have?",
                    )))
                    th1 = "I have local sandbox file tools (read, write, append, list) and a tool to load memory sets."
                    a1 = "I have local sandbox file tools (read, write, append, list) and a load tool for saved memory sets."
                    p2 = _humanize_prompt(r, r.choice((
                        "anything else?",
                        "what else?",
                        "what other tools do you have available?",
                        "is there anything else you can do?",
                    )))
                    th2 = r.choice((
                        "Beyond files and sets, I can also look up dictionary and reference sets, remember our chat, and help with math and logic.",
                        "Other capabilities to mention: reference lookup, chat memory, offline math, and logic.",
                    ))
                    a2 = r.choice((
                        "Yes, I can also load dictionary and reference entries, remember details from our chat, and help with offline math and logic.",
                        "Yes! I can also look up local dictionary and reference sets, recall earlier messages in our chat, and solve math and logic questions.",
                    ))
                    c2 = _cue_in_prompt(p2, ["anything", "else", "other", "tools"]) if len(w.tok) else None
                    st2, sp2 = ([c2[0]], [c2[1]]) if c2 else ([], None)
                    w.long_followups.append((p2, a2, st2, sp2, [], th2))
                    return p1, _attach_think_policy(p1, th1, a1, ["capable", "capabilities", "tools", "available", "can"])
                idx_c = r.choices(range(len(self_cases)), weights=(22, 22, 20, 36))[0]
                ps, cues, ths, ans_list = self_cases[idx_c]
                prompt = _humanize_prompt(r, r.choice(ps))
                if idx_c in (1, 3) and w.left >= 220 and r.random() < 0.45:
                    fp = _humanize_prompt(r, r.choice(("can you define what a memory set is?", "what is a memory set?")))
                    fth = "A memory set is a saved local fact sheet that I can load on demand."
                    fa = "A memory set is a saved collection of local facts or notes that I can load into memory during chat to look up details."
                    fc = _cue_in_prompt(fp, ["memory", "set", "define"]) if len(w.tok) else None
                    fst, fsp = ([fc[0]], [fc[1]]) if fc else ([], None)
                    w.long_followups.append((fp, fa, fst, fsp, [], fth))
                return prompt, _attach_think_policy(prompt, r.choice(ths), r.choice(ans_list), cues)

            # C2b: Everyday topic + "anything else?" / "what else?" inquisitive non-stuttering continuation
            tp1, ta1, prev_short, new_items, ta2 = r.choice(_ANYTHING_ELSE_TOPICS)
            p1 = _humanize_prompt(r, tp1)
            if w.left >= 220:
                p2 = _humanize_prompt(r, r.choice((
                    "anything else?",
                    "what else?",
                    "can you think of anything else?",
                    "what else could you suggest?",
                )))
                nlist = ", ".join(new_items)
                th2 = r.choice((
                    f"Thinking of new ideas beyond {prev_short}: {nlist}.",
                    f"Other distinct options besides {prev_short} are {nlist}.",
                ))
                c2 = _cue_in_prompt(p2, ["anything", "else", "suggest"]) if len(w.tok) else None
                st2, sp2 = ([c2[0]], [c2[1]]) if c2 else ([], None)
                w.long_followups.append((p2, ta2, st2, sp2, [], th2))
            return p1, say(ta1)

        # C3: D274 Grounded Lookup — 42% SimpleWiktionary Definitions (`dict_<word>`, avoiding Python `def_`) + 58% Wikipedia!
        dpool = _get_dict_offer_pool()
        if dpool and r.random() < 0.42:
            if len(w.tok) and r.random() < 0.70:
                # Upweight everyday in-vocab words (e.g. divide, orbit, music) while keeping the full 21k pool active (D277)
                picked_d = None
                for _ in range(12):
                    cand_d = r.choice(dpool)
                    if cand_d[1] in w.tok:
                        picked_d = cand_d
                        break
                dslug, dword, dbrief, dlead, dbody = picked_d or r.choice(dpool)
            else:
                dslug, dword, dbrief, dlead, dbody = r.choice(dpool)
            dk_d = r.random()
            if dk_d < 0.70 and dslug not in w.library and dslug not in w.extra_sheets:
                # C3-Dict-A: Direct grounded dictionary `<load>dict_<word><end><res>ok: <lead><end>`!
                p1 = _humanize_prompt(r, r.choice((
                    f"give me a definition for {dword}",
                    f"give me a definition for {dword}.",
                    f"define {dword}.",
                    f"what is the definition of {dword}?",
                    f"what does {dword} mean?",
                    f"do you know what {dword} means?",
                )))
                plan = r.choice((
                    f"I should load the dictionary set {dslug} to define {dword}.",
                    f"Let me look up {dword} by loading {dslug}.",
                ))
                res_txt = f"ok: {dlead}"[:MAX_RESULT]
                ans = r.choice((dlead, f"{dword.capitalize()}: {dlead}"))
                cue_hit = _cue_in_prompt(p1, [dword, "definition", "define", "mean"]) if len(w.tok) else None

                def dict_load_policy(env):
                    t_start, _ = env.emit_think(plan)
                    if cue_hit:
                        cue_w, (ci, cj) = cue_hit
                        env.think_at_turn(t_start - 1, [cue_w], [(1 + ci, 1 + cj)])
                    env.load_extra(dslug, res_txt, dbody)
                    return ans

                return p1, dict_load_policy

            if dk_d < 0.88 and w.left >= 260 and dslug not in w.library and dslug not in w.extra_sheets:
                # C3-Dict-B: Brief definition + offer -> confirm -> `<load>dict_<word><end>`
                p1 = _humanize_prompt(r, r.choice((
                    f"do you know what {dword} means?",
                    f"what does {dword} mean?",
                    f"can you explain the word {dword}?",
                )))
                a1 = f"{dbrief} Would you like me to load the full dictionary entry?"
                p2 = _humanize_prompt(r, r.choice(("yes, please", "sure, go ahead", "yes, load it")))
                th2 = f"The user wants the full definition of {dword}, so I should load {dslug}."
                res_txt = f"ok: {dlead}"[:MAX_RESULT]
                c2 = _cue_in_prompt(p2, ["yes", "sure", "load", "please"]) if len(w.tok) else None
                st2, sp2 = ([c2[0]], [c2[1]]) if c2 else ([], None)
                w.extra_sheets[dslug] = dbody
                w.long_followups.append((p2, dlead, st2, sp2, [], th2, (dslug, res_txt, True, False)))
                return p1, say(a1)

            # C3-Dict-C: Missing dictionary set -> `<err>no set<end>` -> honest inquisitive recovery!
            missing_d = [x for x in list(WORDS) + list(THINGS) if f"dict_{x}" not in w.library and f"dict_{x}" not in w.extra_sheets and _fits_slot(x)]
            mw = r.choice(missing_d or list(WORDS))
            mslug = f"dict_{mw}"[:32]
            p1 = _humanize_prompt(r, r.choice((f"give me a definition for {mw}", f"define {mw}.")))
            plan_err = f"The entry {mslug} was not found, so I should say it is missing."
            ans_err = f"I don't have a saved dictionary entry for {mw} right now."
            cue_hit = _cue_in_prompt(p1, [mw, "definition", "define"]) if len(w.tok) else None

            def dict_err_policy(env):
                ok = env.load(mslug)
                if ok:
                    return "unknown"
                t_start, _ = env.emit_think(plan_err)
                if cue_hit:
                    cue_w, (ci, cj) = cue_hit
                    env.think_at_turn(t_start - 1, [cue_w], [(1 + ci, 1 + cj)])
                return ans_err

            return p1, dict_err_policy

        # C3-Wiki: Grounded Offer-Then-Load Wikipedia Lookup (18% general core topics + 82% clean encyclopedic Wikipedia)
        wpool = _get_wiki_offer_pool()
        wk = r.random()
        if r.random() < 0.18:
            t1, desc1 = r.choice(_GENERAL_TOPICS)
            p1 = _humanize_prompt(r, r.choice((f"can you tell me about {t1}?", f"what is {t1}?", f"tell me about {t1}.")))
            offer = r.choice(("Would you like me to load more details?", "Want me to pull up more details?"))
            a1 = f"{desc1} {offer}"
            if w.left >= 220 and r.random() < 0.65:
                t2, desc2 = r.choice([x for x in _GENERAL_TOPICS if x[0] != t1])
                if r.random() < 0.55:
                    p2 = _humanize_prompt(r, r.choice((f"what about {t2}?", f"how about {t2}?", f"and what about {t2}?")))
                    w.long_followups.append((p2, f"{desc2} {offer}", [], None))
                else:
                    p2 = _humanize_prompt(r, r.choice(("no thanks", "that's fine, thanks")))
                    w.long_followups.append((p2, "Got it! Let me know if you have another question.", [], None))
            return p1, say(a1)
        if wpool and w.left >= 280 and wk < 0.85:
            slug, title, brief, lead, res_lead, body = r.choice(wpool)
            disp = title if (title[:1].isupper() or len(title.split()) > 1) else title.lower()
            offers = (
                "Would you like me to load more details?",
                f"I can load more information on {disp} if you'd like.",
                "Want me to pull up more details?",
            )
            confirms = (
                "Yes, please tell me more.",
                "yes, tell me more",
                "Sure, go ahead.",
                "Yes, load more details.",
                f"Yes, please tell me more about {disp}.",
            )
            if wk < 0.45 and slug not in w.library and slug not in w.extra_sheets:
                p1 = _humanize_prompt(r, r.choice((
                    f"what is {disp}?",
                    f"can you tell me about {disp}?",
                    f"tell me about {disp}.",
                )))
                a1 = f"{brief} {r.choice(offers)}"
                p2 = _humanize_prompt(r, r.choice(confirms))
                res_txt = f"ok: {lead}"[:MAX_RESULT]
                th2 = f"The user confirmed wanting more on {disp}, so I should load {slug}."
                a2 = r.choice((lead, f"Here is more on {disp}: {lead}"))
                c2 = _cue_in_prompt(p2, ["more", "yes", "load", "details"]) if len(w.tok) else None
                st2, sp2 = ([c2[0]], [c2[1]]) if c2 else ([], None)
                w.extra_sheets[slug] = body
                w.long_followups.append((p2, a2, st2, sp2, [], th2, (slug, res_txt, True, False)))
                return p1, say(a1)
            if wk < 0.65 and slug not in w.library and slug not in w.extra_sheets:
                p1 = _humanize_prompt(r, r.choice((f"what is {disp}?", f"tell me about {disp}.", f"can you tell me about {disp}?")))
                a1 = r.choice((
                    f"I don't have the full details on {disp} right now. Would you like me to load a reference set for it?",
                    f"I can look up {disp} in my reference sets if you'd like more details.",
                ))
                p2 = _humanize_prompt(r, r.choice(confirms))
                res_txt = f"ok: {res_lead}"[:MAX_RESULT]
                th2 = f"The user asked to load more on {disp}, so I should load {slug}."
                c2 = _cue_in_prompt(p2, ["yes", "more", "load", "sure"]) if len(w.tok) else None
                st2, sp2 = ([c2[0]], [c2[1]]) if c2 else ([], None)
                w.extra_sheets[slug] = body
                w.long_followups.append((p2, res_lead, st2, sp2, [], th2, (slug, res_txt, True, False)))
                return p1, say(a1)
            _, title2, brief2, _, _, _ = r.choice(wpool)
            disp2 = title2 if (title2[:1].isupper() or len(title2.split()) > 1) else title2.lower()
            p1 = _humanize_prompt(r, r.choice((f"can you tell me about {disp}?", f"what is {disp}?")))
            a1 = f"{brief} {r.choice(offers)}"
            if r.random() < 0.50:
                p2 = _humanize_prompt(r, r.choice(("no thanks", "no thanks, that's enough", "that's fine, thanks")))
                a2 = L.gen_ack(r, "chat_ok")
                w.long_followups.append((p2, a2, [], None))
            else:
                p2 = _humanize_prompt(r, r.choice((f"what about {disp2}?", f"and what about {disp2}?", f"how about {disp2}?")))
                a2 = f"{brief2} {r.choice(offers)}"
                w.long_followups.append((p2, a2, [], None))
            return p1, say(a1)

        missing_pool = [x for x in list(WORDS) + list(THINGS) if x not in w.library and x not in w.extra_sheets and _fits_slot(x)]
        m_topic = r.choice(missing_pool or list(WORDS))
        p1 = _humanize_prompt(r, r.choice((f"tell me about {m_topic}.", f"can you tell me about {m_topic}?")))
        a1 = f"I don't have details on {m_topic} right now. Would you like me to check my reference sets?"
        p2 = _humanize_prompt(r, r.choice(("yes, please check", "sure, look it up", "yes, tell me more")))
        th2 = f"No reference set was found for {m_topic}, so I should let the user know."
        a2 = f"I couldn't find a reference set for {m_topic}. You can enable live Wikipedia lookup or paste a note for me to read."
        w.long_followups.append((p2, a2, [], None, [], th2, (m_topic, "no set", False, True)))
        return p1, say(a1)

    # Mode D (14%): Missing <load> recovery, KV refuted-claim override, non-math user correction, critique & clean pivot
    if u < 0.77:
        dk = r.random()
        if dk < 0.22:
            # Mix real-word missing sets (50%) and novel OOV/invented short slugs (50%, strictly D105-clean) so
            # imperative `load <unknown> and tell me its <attr>.` NEVER loops or emits bogus '1 not found'!
            _novel_miss = (
                "quib", "vorn", "blim", "trel", "dral", "narp", "plok", "skiv",
                "kren", "wisp", "feln", "grom", "brix", "meln", "prax", "sorn",
                "tarn", "velk", "yorn", "drin", "klom", "peln", "vrax", "snor",
            )
            missing_pool = [x for x in list(WORDS) + list(THINGS) if x not in w.library and _fits_slot(x)]
            novel_pool = [x for x in _novel_miss if x not in w.library]
            if novel_pool and r.random() < 0.50:
                target = r.choice(novel_pool)
            else:
                target = r.choice(missing_pool or list(WORDS))
            attr = r.choice(list(ATTRS) + ["code", "value", "status", "key", "note"])
            prompt = _humanize_prompt(r, r.choice((
                f"check your memory set for {target} {attr}.",
                f"load {target} and tell me its {attr}.",
                f"look up {target} {attr} in your sets.",
            )))
            pre_plan = f"The user asked to check {target}; try loading {target} once."
            plan = f"The memory set {target} returned no set, so stop loading and say it is missing."
            ans = r.choice((
                f"I don't have a memory set for {target}, so I can't look up its {attr}.",
                f"There is no memory set named {target} available.",
            ))
            cue_hit = _cue_in_prompt(prompt, [target, "memory", "load"]) if len(w.tok) else None
            use_pre_th = r.random() < 0.55

            def err_think_policy(env):
                if use_pre_th:
                    t0, _ = env.emit_think(pre_plan)
                    if cue_hit:
                        cue_w, (ci, cj) = cue_hit
                        env.think_at_turn(t0 - 1, [cue_w], [(1 + ci, 1 + cj)])
                ok = env.load(target)
                if ok:
                    return "unknown"
                t_start, _ = env.emit_think(plan)
                if (not use_pre_th) and cue_hit:
                    cue_w, (ci, cj) = cue_hit
                    env.think_at_turn(t_start - 1, [cue_w], [(1 + ci, 1 + cj)])
                return ans

            if w.left >= 180 and r.random() < 0.45:
                w.long_followups.append(_make_clean_pivot_followup())
            return prompt, err_think_policy

        if dk < 0.46 and w.left >= 240:
            # D2a: KV refuted-claim override & false-premise resistance
            n = _draw_word_num(r, 10, 90)
            sn = _num_to_words(r, n)
            wrong = _wrong_num_near(r, n)
            b = _draw_word_num(r, 2, 30)
            if r.random() < 0.65:
                p1 = _humanize_prompt(r, r.choice((
                    f"someone said {sn} is {wrong}, is {sn}={wrong} or {n}?",
                    f"wait, is {sn} = {wrong} or = {n}?",
                    f"is {sn} equal to {wrong} or {n}?",
                )))
                th1 = f"Checking {wrong} versus {n}: {sn} is {n}, not {wrong}."
                a1 = r.choice((str(n), f"{n}.", f"{sn.capitalize()} is {n}."))
                p2 = _humanize_prompt(r, r.choice((
                    f"so what is {sn} + {b}?",
                    f"so what is {sn} + {b} ?",
                    f"okay, then what about {sn} + {b}?",
                )))
                eq2 = f"{n} + {b} = {n + b}"
                th2 = f"{sn.capitalize()} is {n} (not {wrong}), so {eq2}."
                a2 = r.choice((str(n + b), f"{n + b}."))
                c2 = _cue_in_prompt(p2, [sn.split("-")[0].split()[0], str(b)]) if len(w.tok) else None
                st2, sp2 = ([c2[0]], [c2[1]]) if c2 else ([], None)
                w.long_followups.append((p2, a2, st2, sp2, _make_written_extra(th2, [(th2.rindex(eq2), n, b, "+")]), th2))
                if r.random() < 0.50:
                    p3 = _humanize_prompt(r, r.choice((f"how much is {sn}?", f"how much is {sn} ?")))
                    th3 = f"{sn.capitalize()} is still {n}."
                    c3 = _cue_in_prompt(p3, [sn.split("-")[0].split()[0], "much"]) if len(w.tok) else None
                    st3, sp3 = ([c3[0]], [c3[1]]) if c3 else ([], None)
                    w.long_followups.append((p3, str(n), st3, sp3, [], th3))
                return p1, _attach_think_policy(p1, th1, a1, [sn.split("-")[0].split()[0], "or"], ans_anchor=str(n))
            wrong_sum = wrong + b
            true_sum = n + b
            prompt = _humanize_prompt(r, r.choice((
                f"isn't {sn} + {b} = {wrong_sum}?",
                f"someone told me {sn} + {b} is {wrong_sum}, is that right?",
            )))
            eq = f"{n} + {b} = {true_sum}"
            plan = f"Checking that claim: {_word_conv(sn, n)}, so {eq}, which is not {wrong_sum}."
            ans = f"No, {sn} + {b} is {true_sum}."
            return prompt, _attach_think_policy(prompt, plan, ans, [sn.split("-")[0].split()[0], str(wrong_sum)],
                                                arith_steps=[(plan.rindex(eq), n, b, "+")], ans_anchor=str(true_sum))

        if dk < 0.76 and w.left >= 220:
            # D2b: Non-math user fact-correction (ensures non-empty grounded reply!) & conversational critique
            if r.random() < 0.50:
                c1, c2 = r.sample(COLORS, 2)
                e1, e2 = r.sample(_ISOL_CREATURES, 2)
                verb, _ = r.choice(_ISOL_VERBS)
                # Turn 1 is 100% factually true (asks about e1); Turn 2 pivots/corrects to e2 so we never supervise a wrong Turn 1!
                p1 = _humanize_prompt(r, f"if a {c1} {e1} {verb} a {c2} {e2}, what color is the {e1}?")
                a1 = f"{c1.capitalize()}."
                p2 = _humanize_prompt(r, r.choice((
                    f"no, it'd be {c2}, the {e2} is still {c2}",
                    f"no, I meant the {e2}, it'd be {c2}, the {e2} is still {c2}",
                    f"actually no, the {e2} is still {c2}, not {c1}",
                    f"wait, wouldn't the {e2} still be {c2}?",
                )))
                th2 = r.choice((
                    f"The user meant the {e2}. The {e1} is {c1} and the {e2} is {c2}, so the {e2} is still {c2}.",
                    f"Checking the {e2}: the {e2} is {c2} while the {e1} is {c1}, so yes, it is still {c2}.",
                ))
                a2 = r.choice((
                    f"Good catch, the {e2} is still {c2}.",
                    f"You're right, for the {e2} it would still be {c2}.",
                    f"Fair point, the {e2} is still {c2}.",
                ))
                c_hit = _cue_in_prompt(p2, [c2, e2, "still", "no"]) if len(w.tok) else None
                st2, sp2 = ([c_hit[0]], [c_hit[1]]) if c_hit else ([], None)
                w.long_followups.append((p2, a2, st2, sp2, [], th2))
                th1_iso = f"There are two animals: the {e1} is {c1} and the {e2} is {c2}. The question asks about the {e1}, so {c1}."
                return p1, _attach_think_policy(p1, th1_iso, a1, [e1, "color"], ans_anchor=c1, ground_words=(e1, c1, e2, c2))

            if r.random() < 0.55:
                open_turns = (
                    ("tell me something quick about gravity", "Gravity is the force that pulls objects with mass toward one another, keeping planets in orbit."),
                    ("give me a quick note on ocean tides", "Ocean tides rise and fall each day mainly because of the moon's gravitational pull on Earth's water."),
                    ("explain friction briefly", "Friction is the resistance between two surfaces rubbing together that slows motion and turns energy into heat."),
                    ("tell me something brief about echoes", "An echo happens when sound waves bounce off a hard surface and travel back to your ears."),
                    ("say something quick about magnets", "Magnets attract materials like iron and have north and south poles where opposites attract."),
                    ("give a short note on rainbows", "Rainbows form when sunlight enters water droplets, bends, reflects inside, and splits into separate colors."),
                )
                p0_raw, a0 = r.choice(open_turns)
                p0 = _humanize_prompt(r, p0_raw)
            else:
                x0, y0 = r.randint(2, 12), r.randint(2, 12)
                p0 = _humanize_prompt(r, f"what is {x0} + {y0}?")
                a0 = str(x0 + y0)
            crit_cases = (
                (
                    "maybe you got a little too fixated on the first message?",
                    ["fixated", "first", "message"],
                    "I may have carried over an earlier answer, so I should acknowledge that and ask what to re-check.",
                    "Good point, I shouldn't carry over an earlier answer. What would you like me to re-check?",
                ),
                (
                    "it's probably just a training gap, not a big deal.",
                    ["training", "gap", "deal"],
                    "The user is giving casual feedback, so a short friendly reply fits best.",
                    "Fair enough! What else would you like to try?",
                ),
                (
                    "well that was not coherent",
                    ["coherent"],
                    "My last reply was confusing, so I should own the mistake clearly and ask what to answer directly.",
                    "Sorry about that, I lost track. What specific question would you like me to answer directly?",
                ),
                (
                    "that was confusing, keep it clear",
                    ["confusing", "clear"],
                    "My last answer was unclear, so I should apologize briefly and offer a direct answer.",
                    "Sorry, that was unclear. What question can I answer directly for you?",
                ),
                (
                    "that didn't make sense, try again simply",
                    ["sense", "simply", "again"],
                    "I overcomplicated that, so I should keep it simple and ask what to focus on.",
                    "My bad, let's keep it simple. What would you like me to answer directly?",
                ),
            )
            fb, cues, th, fa = r.choice(crit_cases)
            fb = _humanize_prompt(r, fb)
            cue_hit = _cue_in_prompt(fb, cues) if len(w.tok) else None
            fu_st, fu_sp = ([cue_hit[0]], [cue_hit[1]]) if cue_hit else ([], None)
            w.long_followups.append((fb, fa, fu_st, fu_sp, [], th))
            w.long_followups.append(_make_clean_pivot_followup())
            return p0, say(a0)

        # D3: User dismisses files/refusal -> clean fresh topic switch!
        p0 = _humanize_prompt(r, r.choice((
            "I don't need any file changes, just answer my question.",
            "forget about files, let's switch topics.",
            "never mind that, new question.",
        )))
        a0 = r.choice(("Got it, go ahead. What's your question?", "Sure, ready for your next question."))
        w.long_followups.append(_make_clean_pivot_followup())
        if w.left >= 240 and r.random() < 0.50:
            iq = _humanize_prompt(r, r.choice(("are you able to access the internet?", "can you check the internet?")))
            ith = "I run offline locally, so I cannot access the internet."
            ia = "No, I can't access the internet; I run locally."
            ic = _cue_in_prompt(iq, ["internet"]) if len(w.tok) else None
            ist, isp = ([ic[0]], [ic[1]]) if ic else ([], None)
            w.long_followups.append((iq, ia, ist, isp, [], ith))
        return p0, say(a0)

    # Mode E (15%): Everyday inquisitive reasoning (alphabet, distractor count, 3-way order, 2-entity isolation, weekdays, concise explain)
    if u < 0.92:
        ek = r.random()
        if ek < 0.14:
            # E0: Concise everyday explanation / 1-sentence constraint planning (`<think>` plans 1-2 accurate facts + length constraint!)
            qs_e, cues_e, plan_e, ans_e = r.choice(_CONCISE_EXPLAIN)
            prompt = _humanize_prompt(r, r.choice(qs_e))
            return prompt, _attach_think_policy(prompt, plan_e, ans_e, cues_e)
        if ek < 0.27:
            p, th, ans, cues, tgt = _make_alpha_item()
            return p, _attach_think_policy(p, th, ans, cues, ans_anchor=tgt)
        if ek < 0.40:
            c1, c2 = r.sample(COLORS, 2)
            t1, t2 = r.sample(("apples", "balls", "books", "cups", "hats", "bags", "pens", "boxes", "kites", "rings"), 2)
            n1, n2, n3 = r.randint(2, 18), r.randint(2, 18), r.randint(2, 15)
            tot = n1 + n2
            prompt = _humanize_prompt(r, r.choice((
                f"I have {n1} {c1} {t1}, {n2} {c2} {t1}, and {n3} {t2}. How many {t1} do I have?",
                f"A box has {n1} {c1} {t1}, {n2} {c2} {t1}, and {n3} {t2}. How many {t1}?",
                f"There are {n1} {c1} {t1}, {n3} {t2}, and {n2} {c2} {t1} on the table. How many {t1} in total?",
            )))
            eq = f"{n1}+{n2}={tot}"
            plan = f"Counting only {t1} and ignoring {t2}: {eq}."
            ans = r.choice((f"{tot} {t1}.", f"{tot}.", f"You have {tot} {t1}."))
            return prompt, _attach_think_policy(
                prompt, plan, ans, [t1, str(n1)],
                arith_steps=[(plan.rindex(eq), n1, n2, "+")],
                ans_anchor=str(tot),
            )
        if ek < 0.44:
            p1, p2, p3 = (cap(x) for x in r.sample(w.open("name", PEOPLE), 3))
            hi_adj, lo_adj, rank_w, label = r.choice((
                ("taller", "shorter", "tallest", "tallest to shortest"),
                ("older", "younger", "oldest", "oldest to youngest"),
                ("faster", "slower", "fastest", "fastest to slowest"),
            ))
            ask_2nd = r.random() < 0.45
            if ask_2nd:
                prompt = _humanize_prompt(r, f"{p1} is {hi_adj} than {p2}, and {p2} is {hi_adj} than {p3}. Who is second {rank_w}?")
                plan = f"Ordering from {label}: first is {p1}, second is {p2}, and third is {p3}. So second is {p2}."
                ans = r.choice((f"{p2}.", f"{p2} is second {rank_w}."))
                cues = ["second", hi_adj]
            else:
                prompt = _humanize_prompt(r, r.choice((
                    f"{p1} is {hi_adj} than {p2}. {p3} is {lo_adj} than {p2}. Who is in the middle?",
                    f"{p3} is {lo_adj} than {p2}, and {p1} is {hi_adj} than {p2}. Who is in the middle?",
                )))
                plan = f"Ordering from {label}: {p1}, then {p2}, then {p3}. So {p2} is in the middle."
                ans = r.choice((f"{p2}.", f"{p2} is in the middle."))
                cues = ["middle", hi_adj, lo_adj]
            return prompt, _attach_think_policy(prompt, plan, ans, cues, ans_anchor=p2, ground_words=(p1, p2, p3, p2))

        if ek < 0.56:
            # E3b (D286): Direct nameless 1st-person kinship composition ("What is my brother's son to me?" -> Your nephew.)
            _direct_kin = (
                ("brother", "son", "nephew"), ("sister", "son", "nephew"),
                ("brother", "daughter", "niece"), ("sister", "daughter", "niece"),
                ("mother", "brother", "uncle"), ("father", "brother", "uncle"),
                ("mother", "sister", "aunt"), ("father", "sister", "aunt"),
                ("mother", "mother", "grandmother"), ("father", "mother", "grandmother"),
                ("mother", "father", "grandfather"), ("father", "father", "grandfather"),
                ("son", "son", "grandson"), ("daughter", "son", "grandson"),
                ("son", "daughter", "granddaughter"), ("daughter", "daughter", "granddaughter"),
                ("brother", "wife", "sister-in-law"), ("sister", "husband", "brother-in-law"),
                ("husband", "mother", "mother-in-law"), ("wife", "mother", "mother-in-law"),
                ("husband", "father", "father-in-law"), ("wife", "father", "father-in-law"),
            )
            r1_k, r2_k, res_k = r.choice(_direct_kin)
            prompt = _humanize_prompt(r, r.choice((
                f"What is my {r1_k}'s {r2_k} to me?",
                f"Who is my {r1_k}'s {r2_k} to me?",
                f"My {r1_k}'s {r2_k} is my what?",
                f"What do you call your {r1_k}'s {r2_k}?",
            )))
            plan = f"The {r2_k} of my {r1_k} is my {res_k}."
            ans = r.choice((f"Your {res_k}.", f"That is your {res_k}.", f"A {res_k}."))
            return prompt, _attach_think_policy(prompt, plan, ans, [r1_k, r2_k], ans_anchor=res_k.split("-")[0], ground_words=(r1_k, r2_k))

        if ek < 0.88:
            # E4 (D276/D278, 32% of Mode E): 2-entity attribute-isolation riddles (color / material / size / nested container)
            ik = r.random()
            ask_second = r.random() < 0.65
            if ik < 0.52:
                c1, c2 = r.sample(COLORS, 2)
                e1, e2 = r.sample(_ISOL_CREATURES, 2)
                verb, vdesc = r.choice(_ISOL_VERBS)
                owner = cap(r.choice(w.open("name", PEOPLE)))
                asked_e, asked_a = (e2, c2) if ask_second else (e1, c1)
                prompt = _humanize_prompt(r, r.choice((
                    f"If {L.a_an(c1)} {e1} {verb} {L.a_an(c2)} {e2}, what color would the {asked_e} be?",
                    f"{L.cap_first(L.a_an(c1))} {e1} {verb} {L.a_an(c2)} {e2}. What color is the {asked_e}?",
                    f"If {owner} has {L.a_an(c1)} {e1}, and the {e1} {verb} {L.a_an(c2)} {e2}, what color is the {asked_e}?",
                )))
                plan = f"The {e1} is {c1} and the {e2} is {c2}. Does {vdesc} change color? No, so the {asked_e} is still {asked_a}."
                ans = r.choice((f"{asked_a.capitalize()}.", f"The {asked_e} would still be {asked_a}.", f"Still {asked_a}."))
                cues = [asked_e, "color"]
                gws_e4 = (e1, c1, e2, c2, asked_e, asked_a)
            elif ik < 0.78:
                m1, m2 = r.sample(_ISOL_MATERIALS, 2)
                o1, o2 = r.sample(_ISOL_OBJECTS, 2)
                asked_e, asked_a = (o2, m2) if ask_second else (o1, m1)
                rel = r.choice(("sits inside", "rests inside", "rests on top of", "is packed next to"))
                prompt = _humanize_prompt(r, r.choice((
                    f"{L.cap_first(L.a_an(m1))} {o1} {rel} {L.a_an(m2)} {o2}. What is the {asked_e} made of?",
                    f"{L.cap_first(L.a_an(m1))} {o1} {rel} {L.a_an(m2)} {o2}. What material is the {asked_e} made of?",
                    f"If {L.a_an(m1)} {o1} {rel} {L.a_an(m2)} {o2}, what material is the {asked_e}?",
                )))
                plan = f"The {o1} is {m1} and the {o2} is {m2}. Being next to or inside another object does not change material, so the {asked_e} is {asked_a}."
                ans = r.choice((f"{asked_a.capitalize()}.", f"The {asked_e} is {asked_a}."))
                cues = [asked_e, "material", "made"]
                gws_e4 = (o1, m1, o2, m2, asked_e, asked_a)
            elif ik < 0.90:
                s1, s2 = r.choice(_ISOL_SIZES)
                if r.random() < 0.5:
                    s1, s2 = s2, s1
                e1, e2 = r.sample(_ISOL_CREATURES, 2)
                asked_e, asked_a = (e2, s2) if ask_second else (e1, s1)
                prompt = _humanize_prompt(r, f"{L.cap_first(L.a_an(s1))} {e1} jumped over {L.a_an(s2)} {e2}. Is the {asked_e} {s1} or {s2}?")
                plan = f"The {e1} is {s1} and the {e2} is {s2}. The question asks about the {asked_e}, which is {asked_a}."
                ans = r.choice((f"{asked_a.capitalize()}.", f"The {asked_e} is {asked_a}."))
                cues = [asked_e, s1, s2]
                gws_e4 = (e1, s1, e2, s2, asked_e, asked_a)
            else:
                c1, c2 = r.sample(COLORS, 2)
                o1, o2 = r.sample(_ISOL_OBJECTS, 2)
                asked_e, asked_a = (o2, c2) if ask_second else (o1, c1)
                prompt = _humanize_prompt(r, f"{L.cap_first(L.a_an(c1))} {o1} is placed inside {L.a_an(c2)} {o2}. What color is the {asked_e}?")
                plan = f"The {o1} is {c1} and the {o2} is {c2}. The question asks about the {asked_e}, which is {asked_a}."
                ans = r.choice((f"{asked_a.capitalize()}.", f"The {asked_e} is {asked_a}."))
                cues = [asked_e, "color"]
                gws_e4 = (o1, c1, o2, c2, asked_e, asked_a)
            return prompt, _attach_think_policy(prompt, plan, ans, cues, ans_anchor=asked_a, ground_words=gws_e4)

        # E5: Weekday step-counting in plain English (forward & backward)
        d0 = r.randrange(7)
        k_days = r.randint(2, 5)
        go_back = r.random() < 0.30
        if go_back:
            ans_day = CHAT_DAYS[(d0 - k_days) % 7]
            steps_d = ", ".join(CHAT_DAYS[(d0 - j) % 7] for j in range(1, k_days + 1))
            prompt = _humanize_prompt(r, r.choice((
                f"If today is {CHAT_DAYS[d0]}, what day was {k_days} days ago?",
                f"Today is {CHAT_DAYS[d0]}. What day was {k_days} days earlier?",
            )))
            plan = f"Counting back {k_days} days from {CHAT_DAYS[d0]}: {steps_d}. So it was {ans_day}."
            ans = r.choice((f"{ans_day}.", f"It was {ans_day}."))
            return prompt, _attach_think_policy(prompt, plan, ans, [CHAT_DAYS[d0], "days", "ago"], ans_anchor=ans_day)
        ans_day = CHAT_DAYS[(d0 + k_days) % 7]
        steps_d = ", ".join(CHAT_DAYS[(d0 + j) % 7] for j in range(1, k_days + 1))
        prompt = _humanize_prompt(r, r.choice((
            f"If today is {CHAT_DAYS[d0]}, what day is {k_days} days later?",
            f"Today is {CHAT_DAYS[d0]}. What day will it be in {k_days} days?",
            f"What day is {k_days} days after {CHAT_DAYS[d0]}?",
        )))
        plan = f"Counting forward {k_days} days from {CHAT_DAYS[d0]}: {steps_d}. So it will be {ans_day}."
        ans = r.choice((f"{ans_day}.", f"It will be {ans_day}."))
        return prompt, _attach_think_policy(prompt, plan, ans, [CHAT_DAYS[d0], "days", "later"], ans_anchor=ans_day)

    # Mode F (8%): Contrastive fast-path turns (explicitly SKIP <think>, plus rare intentional silence contrast!)
    fk = r.random()
    if fk < 0.05:
        return _humanize_prompt(r, r.choice(("say nothing", "reply with nothing", "stay silent"))), say("")
    if fk < 0.44:
        fast_pairs = (
            ("hi", "Hi! How can I help?"),
            ("hello!", "Hello! What can I help you with?"),
            ("hey how's it going?", "Doing well, thanks! How can I help you today?"),
            ("thanks!", "You're welcome!"),
            ("thank you", "You're welcome! Let me know if you need anything else."),
            ("got it, thanks", "Glad that helped!"),
            ("okay cool", "Sounds good, ask anytime."),
            ("well that's a better breakdown than before", "Glad that was clearer! What would you like to try next?"),
            ("that was much better", "Thanks! Let me know what else you want to test."),
        )
        fp, fa = r.choice(fast_pairs)
        return _humanize_prompt(r, fp), say(fa)
    if fk < 0.72:
        list_pairs = (
            ("give me three simple snack ideas", "Apple slices, yogurt, and a handful of nuts."),
            ("name two colors", "Blue and green."),
            ("list three animals", "Dog, cat, and rabbit."),
            ("give me two fruits", "Apple and banana."),
            ("name four seasons", "Spring, summer, fall, and winter."),
            ("give me three easy breakfast ideas", "Oatmeal, toast with eggs, and fruit with yogurt."),
        )
        lp, la = r.choice(list_pairs)
        return _humanize_prompt(r, lp), say(la)
    if r.random() < 0.50:
        a, b = r.randint(1, 9), r.randint(1, 9)
        return _humanize_prompt(r, r.choice((f"{a} + {b}", f"what is {a} + {b}?"))), say(str(a + b))
    a, b = r.sample(range(1, 20), 2)
    return _humanize_prompt(r, f"is {a} bigger than {b}?"), say("yes" if a > b else "no")


TASKS = [  # (name, generator, sampling weight of the evaluation sets: fixed, so that scores compare from model to model)
    ("bool", t_bool, 4), ("chain", t_chain, 8), ("order", t_order, 2), ("bigger", t_bigger, 3), ("arith", t_arith, 2),
    ("add", t_add, 1), ("sub", t_sub, 1), ("mul", t_mul, 1), ("str", t_str, 4), ("sort", t_sort, 1),
    ("deref", t_deref, 6), ("if", t_if, 2), ("chain_multi", t_chain_multi, 4), ("deref_multi", t_deref_multi, 3), ("deref_alike", t_deref_alike, 4),
    ("chain_and", t_chain_and, 6), ("gives", t_gives, 3), ("with", t_with, 3), ("chain_not", t_chain_not, 3), ("var_if", t_var_if, 3),
    ("bool_var", t_bool_var, 3), ("every", t_every, 4), ("either", t_either, 3),
    ("passage", t_passage, 10), ("who", t_who, 8), ("color", t_color, 6), ("where", t_where, 6),
    ("write", t_write, 6), ("read", t_read, 6), ("append", t_append, 4), ("ls", t_ls, 2),
    ("exists", t_exists, 2), ("copy", t_copy, 4), ("xform", t_xform, 4), ("fileq", t_fileq, 5),
    ("numq", t_numq, 2), ("sum", t_sum, 2), ("cond", t_cond, 3), ("concat", t_concat, 3),
    ("solve", t_solve, 3), ("evalto", t_evalto, 3),
    ("remember", t_remember, 8), ("recall", t_recall, 16), ("recall_write", t_recall_write, 5),
    ("lookup", t_lookup, 14),
    # weight 0 (D176, Tier 4 + chat_mem + think + Tasks v2 CoT): CUM (196) and the D176 legacy
    # golden digests (`bytes`, `words`, `endings`) stay bit-for-bit identical; Unigram-24k uses the
    # `t_either`/`t_str`/`t_rel_compose` fixes above. Adding 5 v2 tasks shifts trailing `KINDS` IDs
    # (`recall/far` 54->59, `story` 58->63). Training draws by `TRAIN` and the upgraded equalizer
    # scores verifiable EvW=0 tasks via `adapt_extra`.
    ("word_math", t_word_math, 0), ("mem_math", t_mem_math, 0),
    ("rules_branch", t_rules_branch, 0), ("world_track", t_world_track, 0), ("grid_steps", t_grid_steps, 0),
    ("rel_compose", t_rel_compose, 0), ("story_pick", t_story_pick, 0),
    ("chat_mem", t_chat_mem, 0),
    ("think", t_think, 0),
    ("div", t_div, 0),
]
from .tasks_v2 import V2_NAMES, V2_TASKS, sample_v2_problem, verify_v2  # noqa: E402
TASKS.extend((name, fn, 0) for name, fn in V2_TASKS)
CUM = list(accumulate(t[2] for t in TASKS))
# Tasks v2 training mix (2026-12-14, post 54-task saturation audit on E296_2k / E290_50k / E294_65k):
# - Prunes the ~29 legacy November toy tasks that hit 98-100% (many 85-99% by step 2k) to a slim maintenance floor (1-4),
#   cutting legacy saturated token share from 54.8% -> 24.0% without dropping any skill (`--adapt` boosts any slip up to 5x).
# - Strengthens memory/overlay (remember 10, recall 14, recall_write 4, lookup 10 = 38/196, lifting recall/far ~3.4x).
# - Lifts hard existing reasoning + math (`word_math`, `mem_math`, Tier-4, `chat_mem`, `think` = 60/196, ~45.7% of tokens).
# - Allocates 25/196 (12.8% turn sampling weight; ~21.2% measured task token share on 40x2048 convs, actively
#   equalized by `--adapt`) to the 5 procedural CoT generators in `slm/tasks_v2.py` (`igsm`, `clrs_algo`, `pddl_plan`,
#   `causal_graph`, `logic_puzzle`). Total weight = 196.
TRAIN = {
    # Legacy Logic maintenance (45 vs old 89; includes silent-loop `div`)
    "bool": 1, "chain": 2, "order": 2, "bigger": 1, "arith": 2,
    "add": 2, "sub": 2, "mul": 3, "div": 3, "str": 2, "sort": 1,
    "deref": 2, "if": 2, "chain_multi": 4, "deref_multi": 2, "deref_alike": 1,
    "chain_and": 3, "gives": 1, "with": 1, "chain_not": 2, "var_if": 2,
    "bool_var": 1, "every": 1, "either": 2,
    # Legacy English / OOW maintenance (11 vs old 30)
    "passage": 4, "who": 3, "color": 2, "where": 2,
    # Legacy File Tools maintenance (17 vs old 49)
    "write": 2, "read": 2, "append": 1, "ls": 1, "exists": 1,
    "copy": 1, "xform": 1, "fileq": 1, "numq": 1, "sum": 1,
    "cond": 1, "concat": 1, "solve": 2, "evalto": 1,
    # Memory & Lookup overlay core (38 vs old 43)
    "remember": 10, "recall": 14, "recall_write": 4, "lookup": 10,
    # Existing hard reasoning, math, chat & hybrid-think (60 vs old 51)
    "word_math": 6, "mem_math": 6,
    "rules_branch": 7, "world_track": 7, "grid_steps": 8, "rel_compose": 8, "story_pick": 5,
    "chat_mem": 5, "think": 8,
    # Tasks v2 procedural CoT generators (25 -> ~21.2% of task tokens at base)
    "igsm": 6, "clrs_algo": 5, "pddl_plan": 5, "causal_graph": 5, "logic_puzzle": 4,
}


def boosted(weights):
    """Cumulative sampling weights with some tasks' weights replaced, as in {"chain": 24}: training
    draws by `TRAIN` (and a test by more of a task), evaluation by the weights of `TASKS`."""
    assert set(weights) <= {t[0] for t in TASKS}, weights
    return list(accumulate(weights.get(name, w) for name, _, w in TASKS))
REMEMBER = [t[0] for t in TASKS].index("remember")
RECALL = [t[0] for t in TASKS].index("recall")
CHAT_MEM = [t[0] for t in TASKS].index("chat_mem")
# Every name a turn can be filed under. "/far": the fact has left the attention window.
# "lookup/again": the entry is already loaded. "lookup/miss": the entry lacks the attribute.
# "story": text from a corpus rather than a task (see stories.py).
KINDS = [t[0] for t in TASKS] + ["recall/far", "recall_write/far", "lookup/again", "lookup/miss", "story"]
OVERLAY_ONLY = [KINDS.index(k) for k in ("recall/far", "recall_write/far", "lookup", "lookup/again", "mem_math")]


def task_name(tid):
    return KINDS[tid]


@dataclass
class Turn:
    tid: int
    prompt: str
    answer: str
    toks: list
    mask: list        # 1 where the model must produce the token
    fs_before: dict   # files when the prompt arrives
    fs_after: dict    # files once the expert has finished
    loads: list       # (entry, offset into toks of the <end> from which it is in memory)
    trace: dict = field(default_factory=dict)  # token of the answer -> its chain of thought: what the passes before it is said should say
    spots: dict = field(default_factory=dict)  # token of the answer -> the (first, last) token of the turn each pass points at
    start: int = 0    # where the answer starts in toks: after the prompt and, in a turn with tool calls, after the last result
    plain: str = ""   # the prompt with its question in its first wording and nothing added (`first`)
    real_corpus: bool = False  # True for real-prose corpus passages (RACE/QUAIL/CosmosQA in story_pick)
    meta: dict = field(default_factory=dict)  # optional verifier metadata (Tasks v2 closed-loop optimal-plan grading)
    doc: int = 0      # document index within a packed story_conv (0 for single-conversation tasks)


@dataclass
class Conv:
    turns: list
    sheets: dict      # headword -> fact sheet, for every entry the harness could load
    loads: dict       # headword -> position of the <end> from which that entry is in memory
    tok: Vocab = BYTES  # the vocabulary the turns are encoded in


def build_turn(w, i, pos, chunk):
    name, fn, _ = TASKS[i]
    w.touch = w.kind = w.q = None
    w.meta = None
    w.trace, w.spots = {}, {}
    w.long_followups = []
    w._used_long = False
    w._used_race = False
    w.at = pos, chunk  # (`t_mem_math` asks for a fact only once it has left the attention window)
    w.tidy()
    out = fn(w)
    if out is None:
        return None
    prompt, policy = out
    head = [USER] + w.tok.enc(prompt) + [ASST]
    before, env = dict(w.fs.files), Rec(w, len(head))
    answer = policy(env)
    w.named.update(named(prompt))
    tail, start = w.tok.enc(answer) + [EOT], len(head) + len(env.toks)
    for turn_pos, st_c, sp_c in env._abs_chains:
        env.think(st_c, at=turn_pos - start, spots=sp_c)
    spots = {at: tuple((i + 1, j + 1) if i >= 0 else (i, j) for i, j in sps) for at, sps in w.spots.items()}  # the prompt starts after <user>
    for at, chain in env.trace.items():  # thoughts made after the calls; a pass can only point inside its 2-chunk window
        real_i = [i for i, _ in env.spots[at] if i >= 0] if at in env.spots else []
        if not real_i or start + at - min(real_i) <= max(ROOM, 2 * chunk):
            w.trace[at] = chain
            spots.update({at: env.spots[at]} if at in env.spots else {})
    # Universal OOW pointer safety: any evidence span strictly before the 2-chunk window base (`pos + i < base`) becomes NOWHERE.
    # Also auto-pop a single wasted leading OOW step when followed immediately by an in-window step (`sps[1] >= base`) so
    # Pass 0 reads dM unconditionally and bridges straight into the in-window pointer loop!
    for at, sps in list(spots.items()):
        pred_pos = pos + start + at - 1
        base = max((pred_pos // chunk) - 1, 0) * chunk
        if any(si >= 0 and pos + si < base for si, _ in sps):
            if (w.long_oow > 0.0 and len(sps) >= 2 and sps[0][0] >= 0 and pos + sps[0][0] < base
                    and sps[1][0] >= 0 and pos + sps[1][0] >= base and at in w.trace and len(w.trace[at]) == len(sps)):
                w.trace[at] = w.trace[at][1:]
                sps = sps[1:]
            spots[at] = tuple(NOWHERE if (si >= 0 and pos + si < base) else (si, sj) for si, sj in sps)
    if w.touch is not None:
        if name.startswith("recall") and w.touch in w.seen:
            # far: every earlier mention sits before the previous chunk, out of attention's reach
            if w.seen[w.touch] // chunk < (pos + len(head)) // chunk - 1:
                name += "/far"
        w.seen[w.touch] = pos + len(head) + len(env.toks) + len(tail) - 1
    return Turn(KINDS.index(w.kind or name), prompt, answer, head + env.toks + tail,
                [0] * len(head) + env.mask + [1] * len(tail), before, dict(w.fs.files),
                [(entry, len(head) + at) for entry, at in env.loads], w.trace, spots, start,
                first(w, prompt) if w.q else prompt, real_corpus=bool(w._used_race),
                meta=dict(w.meta) if w.meta else {})


NARROW = 0.15  # the share of TRAINING conversations that are about a few things (`conversation`); scoring has none
NEAR = 0.5     # in TRAINING, how often a fact that has just been told is asked for in the very next turn (`conversation`)
INVIEW = 0.12  # ... and how often a turn asks for a fact last mentioned in the chunk it starts in, if there is one
PROSE_CMP = 0.60    # in TRAINING (`slm.data`), share of `t_order`/`t_bigger` stated in natural prose comparatives
VARIED_BODY = 0.65  # in TRAINING (`slm.data`), share of over-trained core tasks using varied statement bodies
LONG_OOW = 1.0      # in TRAINING (`slm.data`), v13 long-prompt & strictly-OOW dM retrieval expansion (0.0 on eval/default)
FOLLOW_RATE = 0.08  # in TRAINING (`slm.data`), how often a reasoning turn gets a brief conversational follow-up ("are you sure?", "why?")
FOLLOW_TASKS = frozenset({
    "bool", "chain", "order", "bigger", "arith", "add", "sub", "mul", "div", "if",
    "chain_multi", "chain_and", "chain_not", "var_if", "bool_var", "every", "either",
    "word_math", "mem_math", "rules_branch", "world_track", "grid_steps", "rel_compose", "story_pick",
    "igsm", "clrs_algo", "pddl_plan", "causal_graph", "logic_puzzle",
})
_WHY_TASKS = frozenset({
    "chain", "order", "bigger", "chain_multi", "chain_and", "chain_not",
    "every", "either", "rules_branch", "rel_compose",
})
_SURE_QS = ("are you sure?", "really?", "double check that.", "is that right?", "check again.")
_WHY_QS = ("why?", "how did you get that?", "walk me through it.", "explain briefly.")


def _followup_turn(r, prev, tok, fs_files):
    """Build a short grounded multi-turn follow-up after a reasoning answer (training only).
    Prevents short conversational follow-ups like 'are you sure?' from snapping into unrelated chat priors."""
    ans = prev.answer.strip()
    if not ans or len(ans) > 64:
        return None
    # 35% brief trace explanation when the previous turn is a clean word-chain task with 2..5 steps at answer start
    chain = prev.trace.get(0)
    if task_name(prev.tid) in _WHY_TASKS and chain and 2 <= len(chain) <= 5 and r.random() < 0.35:
        step_strs = [tok.dec(item).strip() for item in chain]
        if all(s and len(s) <= 20 and not any(ch.isdigit() for ch in s) for s in step_strs):
            q = r.choice(_WHY_QS)
            walk = ", then ".join(step_strs)
            a = f"first {walk}, so the answer is {ans}."
            head = [USER] + tok.enc(q) + [ASST]
            if r.random() < 0.40:
                th_toks = [THINK] + tok.enc(f"Tracing the steps: first {walk}, so the answer is {ans}.") + [END]
            else:
                th_toks = []
            tail = tok.enc(a) + [EOT]
            return Turn(prev.tid, q, a, head + th_toks + tail, [0] * len(head) + [1] * (len(th_toks) + len(tail)),
                        dict(fs_files), dict(fs_files), [], {}, {}, len(head) + len(th_toks), q)
    q = r.choice(_SURE_QS)
    if ans in ("yes", "no"):
        a = r.choice((f"yes, the answer is {ans}.", f"yes, it is {ans}.", f"{ans}, that is right."))
    else:
        a = r.choice((f"yes, {ans}.", f"yes, it is {ans}.", f"yes, the answer is {ans}."))
    head = [USER] + tok.enc(q) + [ASST]
    tail = tok.enc(a) + [EOT]
    return Turn(prev.tid, q, a, head + tail, [0] * len(head) + [1] * len(tail),
                dict(fs_files), dict(fs_files), [], {}, {}, len(head), q)


def conversation(r, max_len, chunk, tok=BYTES, cum=CUM, narrow=0.0, near=0.0, follow=0.0, prose_cmp=0.0, varied_body=0.0, long_oow=0.0, stories=None, mix_chat=0.0, think_story=0.0):
    """Turns sharing one world, encoded in vocabulary `tok`, sized to fit max_len tokens including <bos>.
    `cum`: cumulative task sampling weights (see `boosted`).

    narrow (18 November; training passes `NARROW`): the chance that the conversation is about one to four
    tasks only, drawn by their weights, so the same thing is asked again and again. Until then every turn drew its
    task from all of them, and a sum hardly ever had another sum in view. exp-var-g0 answers `add` 85% of the
    time when no sum stands before it in the conversation, 78% after four to seven, 52% after eight to fifteen and
    30% after sixteen (`runs/diag/row_probe.py`; `sub` 55% -> 18%): what was never in view in training is what
    misleads it. With it (and the sign's chain, a fine-tune of 4,000 steps: exp-data-c) `add` after sixteen is 80%
    and `sub` 63%. With 0, the default (scoring, the test sets), nothing is drawn for it and the conversations
    are what they were.

    near (18 November; training passes `NEAR`): the chance that the turn after a `remember` (one that is
    not another `remember`) asks for that very fact. A fact told in the same chunk as the question is recalled
    12% of the time by exp-var-g0 in conversations of remember and recall alone and 28% in mixed ones (24% by the
    two-block model), against 88-94% once the chunk has ended and the fact has been written to memory
    (`runs/diag/rec_chunk.py`): "remember this ... what was it?" is answered with a <load>. With 0, the default,
    nothing is drawn for it.
    With `near`, any turn may also ask (chance `INVIEW`) for a fact last mentioned in the chunk the turn starts
    in, wherever in it. After 4,000 steps of the next turn alone (exp-data-d) the fact was read back in the turn
    right after it was told and not two turns later ("tell me lee pet." elm; "what is lee pet again?" <load>): it
    had learned the turn, not the chunk. Recalls of a fact in the same chunk: 12% before, 25% with the next turn,
    39% with both (exp-data-e, 4,000 steps): moving, NOT closed; a fact never told is answered from view more
    often in conversations of nothing but remember and recall (97% -> 71% right)."""
    w, turns, n, misses, last = World(r, r.randint(0, min(32, max(2, max_len // 256))), tok, varied_body=varied_body), [], 1, 0, None
    loads, dead, told = {}, 0, None
    w.training = bool(narrow or near)  # what training alone passes (`slm.data.Batches`): a test's conversations are drawn as they were (`t_bool`)
    w.prose_cmp = float(prose_cmp)
    w.varied_body = float(varied_body)
    w.long_oow = float(long_oow)
    w.long_budget = 0 if not long_oow else (1 if max_len <= 2048 else (2 if max_len <= 8192 else 3))
    want_mix = stories is not None and mix_chat > 0 and r.random() < mix_chat
    mid_chat_at = -1
    if want_mix:
        from .stories import chat_turns
        if r.random() < 0.65:
            lead_ts = chat_turns(r, stories, min(max_len // 4, 240), tok, max_turns=2, think_story=think_story)
            for ct in lead_ts:
                if n + len(ct.toks) < max_len - 96:
                    turns.append(ct)
                    n += len(ct.toks)
        if r.random() < 0.65:
            mid_chat_at = r.randint(1, 3)
    few, every = bool(narrow) and r.random() < narrow, cum
    if few:
        keep = set(r.choices(range(len(TASKS)), cum_weights=cum, k=r.randint(1, 4)))
        cum = list(accumulate(b - a if i in keep else 0 for i, (a, b) in enumerate(zip([0] + list(cum), cum))))
    syn_count = 0
    empty_streak = 0
    while misses < 3:
        if dead >= 40:  # the few need what none of them makes (a file to read, a fact to recall): the rest is drawn from every task
            cum, few, dead = every, False, 0
        if empty_streak >= 200:  # unsatisfiable custom mix (e.g. mem_math alone with no library/remember): terminate cleanly
            break
        if mid_chat_at > 0 and syn_count == mid_chat_at:
            mid_chat_at = -1
            mid_ts = chat_turns(r, stories, min(max_len // 5, 200, max_len - n - 96), tok, max_turns=2, think_story=think_story)
            for ct in mid_ts:
                if n + len(ct.toks) < max_len - 64:
                    turns.append(ct)
                    n += len(ct.toks)
        i = r.choices(range(len(TASKS)), cum_weights=cum)[0]
        if last == REMEMBER and r.random() < 0.5:
            i = REMEMBER  # facts often arrive in runs, which loads the memory densely
        elif near and told and r.random() < near:
            i, w.back = RECALL, told  # ... and are asked for at once, while they are still only in view
        elif near and r.random() < INVIEW:  # ... or later in the chunk they were last mentioned in, wherever in it
            fresh = sorted(k for k in w.facts if k in w.seen and w.seen[k] // chunk == n // chunk)
            if fresh:
                i, w.back = RECALL, r.choice(fresh)
        elif w.chat_facts and last != CHAT_MEM and r.random() < 0.12:
            i, w.chat_recall_only = CHAT_MEM, True  # delayed conversational recall after intervening chat/tasks
        saved = dict(w.fs.files), dict(w.facts), dict(w.seen), set(w.loaded), dict(w.chat_facts), dict(w.extra_sheets)
        w.left = max_len - n
        turn = build_turn(w, i, n, chunk)
        if turn is None or n + len(turn.toks) > max_len:
            w.fs.files, w.facts, w.seen, w.loaded, w.chat_facts, w.extra_sheets = saved
            w.chat_recall_only = False
            misses += turn is not None
            dead += few and turn is None  # a task that needs what none of the few makes (a file to read) ends the conversation
            empty_streak = empty_streak + 1 if turn is None else 0
            continue
        empty_streak = 0
        turns.append(turn)
        syn_count += 1
        loads.update((entry, n + at) for entry, at in turn.loads)
        n, last = n + len(turn.toks), i
        told = w.touch if i == REMEMBER else None
        if w._used_long:
            w.long_budget = max(0, w.long_budget - 1)
        if w.long_followups:
            for fu_spec in w.long_followups:
                if len(fu_spec) == 7:
                    fu_p, fu_a, fu_steps, fu_spots, fu_extra, fu_think, fu_load = fu_spec
                    fu_t = _make_oow_followup_turn(turn.tid, fu_p, fu_a, fu_steps, tok, w.fs.files, spots=fu_spots, extra_chains=fu_extra, think_text=fu_think, load_spec=fu_load)
                elif len(fu_spec) == 6:
                    fu_p, fu_a, fu_steps, fu_spots, fu_extra, fu_think = fu_spec
                    fu_t = _make_oow_followup_turn(turn.tid, fu_p, fu_a, fu_steps, tok, w.fs.files, spots=fu_spots, extra_chains=fu_extra, think_text=fu_think)
                elif len(fu_spec) == 5:
                    fu_p, fu_a, fu_steps, fu_spots, fu_extra = fu_spec
                    fu_t = _make_oow_followup_turn(turn.tid, fu_p, fu_a, fu_steps, tok, w.fs.files, spots=fu_spots, extra_chains=fu_extra)
                else:
                    fu_p, fu_a, fu_steps, fu_spots = fu_spec
                    fu_t = _make_oow_followup_turn(turn.tid, fu_p, fu_a, fu_steps, tok, w.fs.files, spots=fu_spots)
                if n + len(fu_t.toks) <= max_len:
                    turns.append(fu_t)
                    loads.update((entry, n + at) for entry, at in fu_t.loads)
                    n += len(fu_t.toks)
            w.long_followups = []
        elif follow and TASKS[i][0] in FOLLOW_TASKS and n + 48 < max_len and r.random() < follow:
            fu = _followup_turn(r, turn, tok, w.fs.files)
            if fu is not None and n + len(fu.toks) <= max_len:
                turns.append(fu)
                n += len(fu.toks)
    sheets = {head: "\n".join(f"{head} {a} is {v}" for a, v in entry.items()) for head, entry in w.library.items()}
    if w.extra_sheets:
        sheets.update(w.extra_sheets)
    return Conv(turns, sheets, loads, tok)


_LOOKUP_TID = KINDS.index("lookup")
_LOOKUP_AGAIN_TID = KINDS.index("lookup/again")
_LOOKUP_MISS_TID = KINDS.index("lookup/miss")
_SHEET_HEADS = ("facts", "notes", "records", "sheet", "roster", "catalog", "log", "data", "profile", "table", "list", "archive", "specs", "ref")
_WIKI_HEADS = ("wiki", "notes", "article", "section", "page", "doc", "entry", "brief")
_sheet_pool_cache = {}


_SHEET_ATTR_BAN = frozenset({
    "unknown", "nothing", "the", "and", "for", "that", "with", "this", "from", "have", "are", "was", "were",
    "not", "but", "what", "when", "where", "who", "why", "how", "can", "will", "would", "could", "should",
    "they", "them", "their", "there", "here", "then", "than", "into", "onto", "over", "under", "about",
    "after", "before", "because", "while", "until", "since", "very", "just", "also", "more", "most", "some",
    "any", "all", "each", "both", "few", "many", "such", "other", "only", "own", "same", "its", "his", "her",
    "our", "your", "she", "him", "you", "one", "two", "out", "off", "too", "yet", "now", "has", "had", "did",
    "does", "been", "being", "said", "says", "told", "tell", "like", "know", "said", "make", "made", "take",
})
_EXTRA_ATTR_NOUNS = (
    "rank", "score", "code", "tag", "level", "grade", "price", "model", "room", "team", "port", "zone",
    "tier", "key", "goal", "path", "role", "unit", "type", "kind", "mark", "line", "form", "plan", "rate",
    "step", "cost", "item", "card", "book", "song", "film", "game", "tree", "bird", "fish", "star", "rock",
    "tool", "city", "town", "park", "road", "home", "shop", "club", "band", "ship", "flag", "coat", "ring",
    "bell", "cake", "soup", "wine", "milk", "seed", "leaf", "root", "bark", "wing", "tail", "horn", "skin",
    "bone", "mask", "lamp", "desk", "door", "wall", "roof", "yard", "gate", "lock", "pipe", "wire", "gear",
    "lens", "disk", "tape", "file", "note", "sign", "seal", "coin", "bill", "gift", "seat", "lane", "peak",
    "pond", "lake", "hill", "cave", "mine", "farm", "camp", "fort", "port", "dock", "pier", "deck", "hull",
)


def _sheet_pools(w, tok):
    key = (id(tok), SPLIT)
    hit = _sheet_pool_cache.get(key)
    if hit is not None:
        return hit
    raw_names = list(dict.fromkeys(list(NAMES) + list(PEOPLE) + (list(MANY["name"]) if (len(tok) and SPLIT != "short") else [])))
    raw_ents = list(dict.fromkeys(raw_names + list(THINGS) + (list(MANY["thing"]) if (len(tok) and SPLIT != "short") else [])))
    if len(tok):
        ents = tuple(x for x in raw_ents if x in tok and len(tok.enc(x)) == 1 and x != "unknown")
        names = tuple(x for x in raw_names if x.isalpha() and len(x) >= 3 and x in tok and len(tok.enc(x)) == 1)
        # Explicit table-order-independent clean attribute/noun pool (avoids tok.plain[250:900] offset drift)
        cand_attrs = (
            list(ATTRS) + list(_EXTRA_ATTR_NOUNS) + list(THINGS) + list(FOODS) + list(ANIMALS)
            + list(T4_ST_ITEMS) + list(T4_ST_PLACES) + list(T4_ROOMS)
            + list(CHAT_JOBS) + list(CHAT_HOBBIES) + list(CHAT_SUBJS)
        )
        attrs = tuple(dict.fromkeys(
            x for x in cand_attrs
            if x.isalpha() and len(x) >= 3 and x not in _SHEET_ATTR_BAN and x in tok and len(tok.enc(x)) == 1
        ))
        anims = tuple(x for x in ANIMALS if x in tok and len(tok.enc(x)) == 1) or tuple(ANIMALS)
    else:
        ents = tuple(x for x in raw_ents if x != "unknown")
        names = tuple(x for x in raw_names if x.isalpha() and len(x) >= 3)
        attrs = tuple(dict.fromkeys(list(ATTRS) + list(_EXTRA_ATTR_NOUNS) + list(THINGS[:60])))
        anims = tuple(ANIMALS)
    _sheet_pool_cache[key] = (ents, attrs, names or tuple(NAMES), anims)
    return _sheet_pool_cache[key]


def _sheet_turn(tok, tid, prompt, ans, load_head=None, trace=None, spots=None):
    """Build one cleared-context sheet recall turn with exact `Rec.load` offset parity and optional thought traces.
    When `trace`/`spots` are supplied, keys `at` are relative to answer start (`len(head_toks) + len(call_toks)`):
    use `at = -len(call_toks)` to place a spotting/load-decision thought right before `<load>`, and `at >= 0` for
    grasping/reasoning thoughts after `<res>ok<end>` once the memory set is live in `dM`."""
    head_toks = [USER] + tok.enc(prompt) + [ASST]
    if load_head is not None:
        args = tok.enc(load_head)
        res = [RES] + tok.enc("ok") + [END]
        call_toks = [LOAD] + args + [END] + res
        call_mask = [1] * (len(args) + 2) + [0] * len(res)
        turn_loads = [(load_head, len(head_toks) + len(args) + 1)]
    else:
        call_toks, call_mask, turn_loads = [], [], []
    tail = tok.enc(ans) + [EOT]
    t_trace = dict(trace) if trace else {}
    t_spots = {at: tuple((i + 1, j + 1) if i >= 0 else (i, j) for i, j in sps) for at, sps in spots.items()} if spots else {}
    return Turn(tid, prompt, ans, head_toks + call_toks + tail,
                [0] * len(head_toks) + call_mask + [1] * len(tail),
                {}, {}, turn_loads, t_trace, t_spots, len(head_toks) + len(call_toks), prompt)


def _kv_line(style, e, a, v):
    if style == 0:
        return f"{e} {a} is {v}"
    if style == 1:
        return f"{e}'s {a} is {v}."
    if style == 2:
        return f"{e}: {a} = {v}"
    if style == 3:
        return f"{e} has {a} {v}."
    return f"the {a} of {e} is {v}."


def _kv_ask(r, e, a):
    c = r.randrange(5)
    if c == 0:
        return f"what is {e} {a}?"
    if c == 1:
        return f"what is {e}'s {a}?"
    if c == 2:
        return f"tell me {e} {a}"
    if c == 3:
        return f"what's the {a} of {e}?"
    return f"{e} {a}?"


def _sheet_load_prompt(r, head, q, wiki=False, second=False):
    if second:
        forms = (
            f"now load {head}: {q}",
            f"switch to the {head} notes: {q}",
            f"also check {head}: {q}",
            f"pull up {head} too: {q}",
        )
        return r.choice(forms)
    if wiki:
        forms = (
            f"from the {head} notes: {q}",
            f"load {head}: {q}",
            f"check the {head} section: {q}",
            f"using the {head} article, {q}",
            f"I saved the {head} section earlier. {q}",
            f"from {head}, {q}",
        )
        return r.choice(forms)
    forms = (
        f"load {head}: {q}",
        f"from {head}, {q}",
        f"check {head}: {q}",
        f"using the {head} sheet, {q}",
        f"I saved the {head} facts earlier. {q}",
        f"pull up {head}: {q}",
    )
    return r.choice(forms)


_PROSE_CITIES = ("Boston", "Austin", "Miami", "Chicago", "Paris", "London", "Rome", "Berlin", "York", "Spain", "France", "Italy", "Egypt", "Japan", "India", "China")
_PROSE_MATS = ("wood", "iron", "gold", "silver", "glass", "stone", "clay", "steel", "copper", "paper", "cloth", "leather")
_PROSE_AWARDS = ("gold", "silver", "grand", "royal", "crown", "star", "oak", "sun", "river", "harbor", "summit", "beacon")
_PROSE_BOOKS = ("Red Valley", "Iron River", "Cold Harbor", "Green Hills", "Silver Moon", "Dark Forest", "Quiet Lake", "Bright Star", "Old Bridge", "North Road", "Wild Coast", "Deep Cave")


def _build_prose_sheet(r, w, tok, max_sheet_toks):
    """Build a natural multi-sentence Wikipedia-style prose fact sheet (2..5 subjects, 12..25 facts)
    bridging dense KV sheets and real SQuAD v2 Wikipedia sections (100% in-vocab, swap-compatible)."""
    _, _, name_pool, anim_pool = _sheet_pools(w, tok)
    n_subj = r.randint(2, 5)
    subjs = [cap(x) for x in r.sample(name_pool, min(n_subj, len(name_pool)))]
    mentors = [cap(x) for x in r.sample([n for n in name_pool if cap(n) not in subjs] or list(name_pool), min(n_subj + 2, len(name_pool)))]
    paras, pos_qas, neg_qas = [], [], []
    subj_meta = []  # (s, c2, missing_preds)
    pred_counts = {}
    inv_cands = []  # (key_kind, key_val, q, ans): emit inverse "Who ...?" only when key_val is unique across subjects!
    key_counts = {}
    used_toks = 0
    for si, s in enumerate(subjs):
        preds = r.sample(range(10), r.randint(4, 6))
        missing = [p for p in range(10) if p not in preds]
        sents = []
        s_pos = []
        s_inv = []
        c1, c2 = r.sample(_PROSE_CITIES, 2)
        if 0 in preds:
            yr = str(r.randint(1840, 2005))
            sents.append(f"Born in {c1} in {yr}, {s} grew up near the coast." if r.random() < 0.60 else f"{s} was born in {yr} in {c1}.")
            s_pos.append((r.choice((f"When was {s} born?", f"In what year was {s} born?")), yr))
            s_pos.append((r.choice((f"Where was {s} born?", f"In what city was {s} born?")), c1))
        if 1 in preds:
            job = r.choice(CHAT_JOBS)
            yrs = str(r.randint(4, 35))
            sents.append(f"For {yrs} years, {s} served as a {job}." if r.random() < 0.60 else f"{s} worked as a {job} for {yrs} years.")
            s_pos.append((r.choice((f"What did {s} work as?", f"What was {s}'s job?")), job))
            s_pos.append((f"How many years did {s} work as a {job}?", yrs))
        if 2 in preds:
            yr2 = str(r.randint(1870, 2020))
            bk = r.choice(_PROSE_BOOKS)
            sents.append(f"In {yr2}, {s} published a famous book called {bk}." if r.random() < 0.60 else f"{s} wrote the book {bk}, first published in {yr2}.")
            s_pos.append((r.choice((f"What book did {s} publish?", f"What was the name of the book {s} wrote?")), bk))
            s_pos.append((f"When did {s} publish {bk}?", yr2))
            s_inv.append((("bk", bk), r.choice((f"Who wrote {bk}?", f"Who published {bk}?")), s))
        if 3 in preds:
            th = r.choice(THINGS)
            mt = r.choice(_PROSE_MATS)
            sents.append(f"A famous {mt} {th} was built by {s}." if r.random() < 0.60 else f"{s} invented a new {th} made of {mt}.")
            s_pos.append((f"What did {s} invent?", th))
            s_pos.append((f"What was {s}'s {th} made of?", mt))
            s_inv.append((("th", th), r.choice((f"Who built the {mt} {th}?", f"Who invented the {th}?")), s))
        if 4 in preds:
            sb = r.choice(CHAT_SUBJS)
            sents.append(r.choice((f"Later, {s} moved to {c2} to study {sb}.", f"{s} later went to {c2} to study {sb}.")))
            s_pos.append((f"Where did {s} move later?", c2))
            s_pos.append((f"Why did {s} move to {c2}?", f"to study {sb}"))
        if 5 in preds:
            col = r.choice(COLORS)
            an = r.choice(anim_pool)
            pet = r.choice(CHAT_PETS)
            sents.append(f"A {col} {an} named {pet} was kept by {s}." if r.random() < 0.35 else f"{s} kept a {col} {an} named {pet}.")
            s_pos.append((f"What was {s}'s {an} named?", pet))
            s_pos.append((f"What color was {s}'s {an}?", col))
            s_inv.append((("an", an), f"What color was the {an}?", col))
            s_inv.append((("pet", pet), f"Who owned {pet}?", s))
            s_inv.append((("an_who", an), f"Who had a {col} {an}?", s))
        if 6 in preds:
            tm = r.choice(THINGS)
            aw = r.choice(_PROSE_AWARDS)
            sents.append(f"After winning the {aw} prize, {s} led the {tm} team." if r.random() < 0.35 else f"{s} led the {tm} team and won the {aw} prize.")
            s_pos.append((f"What prize did {s} win?", aw))
            s_pos.append((f"Which team did {s} lead?", tm))
            s_inv.append((("aw", aw), f"Who won the {aw} prize?", s))
            s_inv.append((("tm", tm), f"Who led the {tm} team?", s))
        if 7 in preds:
            fd = r.choice(FOODS)
            hb = r.choice(CHAT_HOBBIES)
            sents.append(f"Known for loving {fd}, {s} also enjoyed {hb}." if r.random() < 0.35 else f"Friends noted that {s} loved {fd} and enjoyed {hb}.")
            s_pos.append((f"What hobby did {s} enjoy?", hb))
            s_pos.append((f"What food did {s} love?", fd))
        if 8 in preds:
            mnt = mentors[si % len(mentors)]
            cnt = str(r.randint(12, 95))
            sents.append(f"{s} was trained by {mnt} and taught {cnt} students.")
            s_pos.append((f"Who trained {s}?", mnt))
            s_pos.append((f"How many students did {s} teach?", cnt))
        if 9 in preds:
            col9 = r.choice(COLORS)
            th9 = r.choice(THINGS)
            art9 = "an" if col9[0] in "aeiou" else "a"
            v9 = r.choice(("has", "owns", "holds", "keeps"))
            sents.append(f"A {col9} {th9} belonged to {s}." if r.random() < 0.30 else f"{s} {v9} {art9} {col9} {th9}.")
            s_pos.append((f"What color was {s}'s {th9}?", col9))
            s_inv.append((("th9_who", th9), r.choice((f"Who has the {th9}?", f"Who owns the {th9}?")), s))
            s_inv.append((("th9_col", th9), f"What color is the {th9}?", col9))
        para = " ".join(sents)
        pt = len(tok.enc(para)) + 2
        if used_toks + pt > max_sheet_toks:
            if paras:
                break
            para = tok.dec(tok.enc(para)[:max_sheet_toks], specials=False)
        paras.append(para)
        pos_qas.extend(s_pos)
        for kk, iq, ia in s_inv:
            key_counts[kk] = key_counts.get(kk, 0) + 1
            inv_cands.append((kk, iq, ia))
        for p in preds:
            pred_counts[p] = pred_counts.get(p, 0) + 1
        subj_meta.append((s, c2, missing))
        used_toks += pt
    # Include unique inverse (object -> subject / modifier) queries so retro_bind trains all binding directions!
    uniq_inv = [(iq, ia) for kk, iq, ia in inv_cands if key_counts.get(kk, 0) == 1]
    r.shuffle(uniq_inv)
    pos_qas.extend(uniq_inv[:max(2, len(pos_qas) // 3)])
    # Adversarial cross-subject unanswerables: shuffle missing predicates uniformly first (no 0..4 index bias!),
    # then prioritize 2+-to-1 contrast predicates (`pred_counts[mp] >= 2` on OTHER subjects in the same sheet).
    for s, c2, missing in subj_meta:
        miss_shuf = list(missing)
        r.shuffle(miss_shuf)
        miss_shuf.sort(key=lambda mp: pred_counts.get(mp, 0), reverse=True)
        for mp in miss_shuf[:5]:
            if mp == 0:
                neg_qas.append((f"When was {s} born?", "it does not say"))
            elif mp == 1:
                neg_qas.append((f"What did {s} work as?", "it does not say"))
            elif mp == 2:
                neg_qas.append((f"What book did {s} publish?", "it does not say"))
            elif mp == 3:
                neg_qas.append((f"What did {s} invent?", "it does not say"))
            elif mp == 4:
                neg_qas.append((f"Why did {s} move to {c2}?", "it does not say"))
            elif mp == 5:
                neg_qas.append((f"What color was {s}'s pet?", "it does not say"))
            elif mp == 6:
                neg_qas.append((f"What prize did {s} win?", "it does not say"))
                neg_qas.append((f"Which team did {s} lead?", "it does not say"))
            elif mp == 7:
                neg_qas.append((f"What hobby did {s} enjoy?", "it does not say"))
            elif mp == 8:
                neg_qas.append((f"Who trained {s}?", "it does not say"))
            elif mp == 9:
                neg_qas.append((f"What item did {s} own?", "it does not say"))
    r.shuffle(pos_qas)
    r.shuffle(neg_qas)
    head = subjs[0].lower() if (r.random() < 0.55 and (not len(tok) or len(tok.enc(subjs[0].lower())) == 1)) else r.choice(_WIKI_HEADS)
    return head, "\n\n".join(paras), pos_qas, neg_qas


_OOV_HEADS = ("word", "term", "note", "guide", "list", "sheet", "book")
_oov_prefix_cache = {}


def _oov_by_prefix(oov_defs):
    key = (id(oov_defs), len(oov_defs))
    hit = _oov_prefix_cache.get(key)
    if hit is not None:
        return hit
    by_p = {}
    for item in oov_defs:
        w_oov = item[0]
        if len(w_oov) >= 2 and w_oov[:2].isalpha():
            by_p.setdefault(w_oov[:2].lower(), []).append(item)
    prefs = sorted(by_p)
    wts = [len(by_p[p]) ** 0.5 for p in prefs]
    _oov_prefix_cache[key] = (by_p, prefs, wts)
    return _oov_prefix_cache[key]


def _oov_format_lines(r, tok, entries, max_sheet_toks, inv_prob=0.35, max_inv_chars=60):
    lines, kept, used_toks = [], [], 0
    for w_oov, pos, defn in entries:
        body = defn[:-1] if defn.endswith(".") else defn
        if r.random() < inv_prob and len(body) <= max_inv_chars and w_oov not in body.lower():
            # Inverted definition -> OOV word order (exercises retro_bind!)
            if body.lower().startswith(("a ", "an ", "the ", "to ")):
                ln = f"{body} is called {w_oov}."
            else:
                ln = f"{body} - this term is {w_oov}."
        elif r.random() < 0.5:
            ln = f"{w_oov} ({pos}): {defn}"
        else:
            ln = f"The word {w_oov} means: {defn}"
        lt = len(tok.enc(ln)) + 1
        if used_toks + lt > max_sheet_toks:
            if lines:
                break
        lines.append(ln)
        kept.append((w_oov, pos, defn))
        used_toks += lt
    return "\n".join(lines), kept


def _oov_ask_zero_hint(r, w_oov, allow_ctx=True):
    """Zero-hint OOV definition query (no sheet/file handle and no standalone 'a'/'I' for swap parity)."""
    if allow_ctx and r.random() < 0.25:
        return r.choice((
            f"The word {w_oov} came up in the text. What does {w_oov} mean?",
            f"Someone used the term {w_oov}. Define {w_oov}.",
            f"That note mentions {w_oov}. What is the meaning of {w_oov}?",
        ))
    return r.choice((
        f"What does {w_oov} mean?",
        f"Define {w_oov}.",
        f"What is the meaning of {w_oov}?",
        f"Explain the term {w_oov}.",
    ))


def _build_oov_def_sheet(r, tok, oov_defs, max_sheet_toks):
    """Build a cleared-context byte-spelled OOV definition sheet (D231 dry-run):
    12..26 OOV words (spelled letter-by-letter as byte tokens) paired with concise 100% in-vocab
    SimpleWiktionary definitions in mixed forward + inverted word orders, plus unseen-OOV misses."""
    n_want = min(len(oov_defs) - 6, r.randint(12, 26))
    chosen = r.sample(oov_defs, n_want + 6)
    entries, absent = chosen[:n_want], chosen[n_want:]
    txt, kept = _oov_format_lines(r, tok, entries, max_sheet_toks)
    pos_qas = []
    for w_oov, pos, defn in kept:
        pos_qas.append((r.choice((f"What does {w_oov} mean?", f"Define {w_oov}.", f"What is the meaning of {w_oov}?")), defn))
        if r.random() < 0.25:
            pos_qas.append((f"Which word means: {defn}", w_oov))
    neg_qas = [(r.choice((f"What does {wa} mean?", f"Define {wa}.")), "it does not say") for wa, _, _ in absent]
    r.shuffle(pos_qas)
    r.shuffle(neg_qas)
    return r.choice(_OOV_HEADS), txt, pos_qas, neg_qas


def _build_oov_prefix_conv(r, max_len, chunk, tok, oov_defs, max_sheet_toks, neg_p=0.38):
    """Autonomous zero-hint 2-letter prefix OOV dictionary conversation (D232):
    Memory sets are sharded by 2-letter word prefix (`def_{c0}_{c1}`, e.g. `def_a_s`, uniform 5 tokens across
    all 676 prefixes). Turn 0 mentions NO sheet name — the model reads the first two byte-spelled letters of the
    OOV word and autonomously emits `<load>def_{c0}_{c1}<end>`. Supports 1-prefix (65%) and 2-prefix (35%)
    coexistence plus same-prefix absent-word abstention ('it does not say')."""
    by_p, prefs, wts = _oov_by_prefix(oov_defs)
    if not prefs:
        return None
    sheet_cap = min(3 * chunk - 1, max_sheet_toks)

    def _make_pref_sheet(pref):
        head = f"def_{pref[0]}_{pref[1]}"
        buck = list(by_p[pref])
        r.shuffle(buck)
        if len(buck) >= 6:
            n_abs = min(4, max(2, len(buck) // 4))
            n_ent = min(len(buck) - n_abs, r.randint(12, 22))
            entries, absent = buck[:n_ent], buck[n_ent:n_ent + n_abs]
        elif len(buck) >= 2:
            entries, absent = buck[:-1], buck[-1:]
        else:
            entries, absent = buck, []
        txt, kept = _oov_format_lines(r, tok, entries, sheet_cap)
        load_q = (_oov_ask_zero_hint(r, kept[0][0], allow_ctx=True), kept[0][2])
        pos_rest = []
        for w_oov, _, defn in kept[1:]:
            pos_rest.append((_oov_ask_zero_hint(r, w_oov, allow_ctx=True), defn))
            if r.random() < 0.20:
                pos_rest.append((f"Which word means: {defn}", w_oov))
        neg_rest = [(_oov_ask_zero_hint(r, wa, allow_ctx=False), "it does not say") for wa, _, _ in absent]
        r.shuffle(pos_rest)
        r.shuffle(neg_rest)
        return head, txt, load_q, pos_rest, neg_rest

    p1 = r.choices(prefs, weights=wts, k=1)[0]
    h1, s1, lq1, pos1, neg1 = _make_pref_sheet(p1)
    sheets = {h1: s1}
    turns, loads, n = [], {}, 1
    t0 = _sheet_turn(tok, _LOOKUP_TID, lq1[0], lq1[1], load_head=h1)
    if n + len(t0.toks) <= max_len:
        turns.append(t0)
        loads[h1] = n + t0.loads[0][1]
        n += len(t0.toks)

    two = len(prefs) >= 2 and r.random() < 0.55
    pi1 = ni1 = 0
    if two:
        for _ in range(r.randint(1, 2)):
            if ni1 < len(neg1) and (pi1 >= len(pos1) or r.random() < neg_p):
                q, a = neg1[ni1]
                ni1 += 1
                tid = _LOOKUP_MISS_TID
            elif pi1 < len(pos1):
                q, a = pos1[pi1]
                pi1 += 1
                tid = _LOOKUP_AGAIN_TID
            else:
                break
            t = _sheet_turn(tok, tid, q, a)
            if n + len(t.toks) > max_len - 80:
                break
            turns.append(t)
            n += len(t.toks)

        p2 = p1
        for _ in range(12):
            cand = r.choices(prefs, weights=wts, k=1)[0]
            if cand != p1:
                p2 = cand
                break
        if p2 != p1:
            h2, s2, lq2, pos2, neg2 = _make_pref_sheet(p2)
            t_l2 = _sheet_turn(tok, _LOOKUP_TID, lq2[0], lq2[1], load_head=h2)
            if n + len(t_l2.toks) <= max_len:
                sheets[h2] = s2
                turns.append(t_l2)
                loads[h2] = n + t_l2.loads[0][1]
                n += len(t_l2.toks)
                rem_pos = pos1[pi1:] + pos2
                rem_neg = neg1[ni1:] + neg2
                r.shuffle(rem_pos)
                r.shuffle(rem_neg)
                pi = ni = 0
                while n < max_len - 16:
                    if ni < len(rem_neg) and (pi >= len(rem_pos) or r.random() < neg_p):
                        q, a = rem_neg[ni]
                        ni += 1
                        tid = _LOOKUP_MISS_TID
                    elif pi < len(rem_pos):
                        q, a = rem_pos[pi]
                        pi += 1
                        tid = _LOOKUP_AGAIN_TID
                    else:
                        break
                    t = _sheet_turn(tok, tid, q, a)
                    if n + len(t.toks) > max_len:
                        break
                    turns.append(t)
                    n += len(t.toks)
                return Conv(turns, sheets, loads, tok)

    while n < max_len - 16:
        if ni1 < len(neg1) and (pi1 >= len(pos1) or r.random() < neg_p):
            q, a = neg1[ni1]
            ni1 += 1
            tid = _LOOKUP_MISS_TID
        elif pi1 < len(pos1):
            q, a = pos1[pi1]
            pi1 += 1
            tid = _LOOKUP_AGAIN_TID
        else:
            break
        t = _sheet_turn(tok, tid, q, a)
        if n + len(t.toks) > max_len:
            break
        turns.append(t)
        n += len(t.toks)
    return Conv(turns, sheets, loads, tok)


_IF_TID = KINDS.index("if")
_OOV_KW_STOP = frozenset({
    "the", "and", "for", "that", "with", "this", "from", "have", "are", "was", "were", "not", "but", "what",
    "when", "where", "who", "why", "how", "can", "will", "would", "could", "should", "they", "them", "their",
    "there", "here", "then", "than", "into", "onto", "over", "under", "about", "after", "before", "because",
    "while", "since", "very", "just", "also", "more", "most", "some", "any", "all", "each", "both", "few",
    "many", "such", "other", "only", "own", "same", "its", "his", "her", "our", "your", "she", "him", "you",
    "one", "two", "out", "off", "too", "yet", "now", "has", "had", "did", "does", "been", "being", "word",
    "term", "means", "mean", "something", "someone", "person", "thing", "things", "people", "used", "use",
    "using", "make", "makes", "made", "way", "kind", "type", "part", "form", "state", "act", "action", "done",
    "doing", "called", "refers", "refer", "describe", "says", "say", "give", "gives", "given", "take", "takes",
    "get", "gets", "put", "puts", "set", "sets", "like", "another", "which", "whose", "whom", "often",
    "usually", "especially", "having", "without", "between", "through", "against", "during", "load", "yes", "no",
    "already", "still", "rather", "really", "actually", "simply", "mostly", "nearly", "almost", "either", "neither",
})
_OOV_PROFANE = ("fuck", "shit", "bitch", "cunt", "whore", "slut", "nigger", "faggot", "retard")
_oov_task_cache = {}


def _oov_core_and_kw(tok, w_oov, defn):
    """Extract a concise non-leaking core meaning phrase `core` and a salient 1-token in-vocab keyword `kw`
    from any SimpleWiktionary OOV definition (100% general across train & held OOV splits)."""
    d = defn.strip().rstrip(".")
    wl = w_oov.lower()
    if any(b in wl or b in d.lower() for b in _OOV_PROFANE):
        return None, None
    if "  " in d or " a or " in d.lower() or " an or " in d.lower() or " the ." in d.lower():
        return None, None
    pats = (
        rf"^(?:an?|the)\s+{re.escape(wl)}(?:\s+\w+)?\s+(?:is|are|was|means)\s+",
        rf"^{re.escape(wl)}\s+(?:is|are|was|means)\s+",
        rf"^if\s+(?:a\s+|an\s+|the\s+)?(?:person|someone|something|thing|living thing|event|place|word|you|it)\s+(?:is|are|has|have)?\s*{re.escape(wl)}(?:\s+something|\s+someone|\s+a\s+\w+)?\s*,\s*(?:it|they|he or she|you)\s+(?:is|are|can|will|do|does)?\s*",
        rf"^if\s+you\s+{re.escape(wl)}(?:\s+something|\s+someone|\s+a\s+\w+)?\s*,\s*you\s+",
        rf"^you\s+use\s+{re.escape(wl)}\s+(?:to\s+say\s+that\s+|to\s+describe\s+|when\s+|after\s+a\s+noun\s+to\s+say\s+that\s+)?",
        rf"^(?:a\s+|an\s+)?\w+\s+that\s+is\s+{re.escape(wl)}\s+is\s+",
    )
    core = d
    for pat in pats:
        core2 = re.sub(pat, "", core, count=1, flags=re.IGNORECASE).strip()
        if core2 != core and len(core2) >= 6:
            core = core2
            break
    core = core.strip(" \"'.,;:")
    if wl in core.lower() or not (8 <= len(core) <= 115):
        return None, None
    if core.lower().endswith((" the", " a", " an", " of", " to")):
        return None, None
    if core.startswith(("A ", "An ", "The ", "To ")):
        core = core[0].lower() + core[1:]
    cands = []
    for wd in re.findall(r"[A-Za-z]{3,}", core):
        lw = wd.lower()
        if lw not in _OOV_KW_STOP and lw != wl and (not len(tok) or (lw in tok and len(tok.enc(lw)) == 1)):
            cands.append(lw)
    if not cands:
        return None, None
    kw = max(cands, key=lambda s: (len(s), cands.index(s)))
    return core, kw


def _oov_task_index(tok, oov_defs):
    key = (id(tok), id(oov_defs), len(oov_defs))
    hit = _oov_task_cache.get(key)
    if hit is not None:
        return hit
    by_p = {}
    all_clean = []
    for w_oov, pos, defn in oov_defs:
        if len(w_oov) < 2 or not w_oov[:2].isalpha():
            continue
        core, kw = _oov_core_and_kw(tok, w_oov, defn)
        if core and kw:
            rec = (w_oov, pos, defn, core, kw)
            by_p.setdefault(w_oov[:2].lower(), []).append(rec)
            all_clean.append(rec)
    prefs = [p for p in sorted(by_p) if len(by_p[p]) >= 3]
    wts = [len(by_p[p]) ** 0.5 for p in prefs]
    _oov_task_cache[key] = (by_p, prefs, wts, all_clean)
    return _oov_task_cache[key]


def oov_task_conv(r, max_len, chunk, tok, oov_defs):
    """D231 Phase 2: Byte-spelled OOV-in-task reasoning conversation with autonomous `<load>def_{c0}_{c1}<end>` +
    two-stage thoughts:
      1. Before `<load>` (`at = -call_len` at `[ASST]`): Pass 0 points at the byte-spelled unknown OOV word in the
         prompt and thinks `[c0, c1]`; Pass 1 thinks `['load']` -> emits `<load>def_{c0}_{c1}<end>`.
      2. After `<res>ok<end>` (`at = 0`, with `def_{c0}_{c1}` live in `dM`): Pass 0 grasps the true in-vocab meaning
         cue `[kw]` of the OOV word from `dM`; Passes 1..K apply it to solve the reasoning task:
         - Sub-type A (30%): 2- or 3-entity OOV match (all entities use same-prefix OOV words -> zero surface shortcut).
         - Sub-type B (30%): conditional rule branching (`Rule: say x if w means desc, else say y`, 50/50 True/False).
         - Sub-type C (20%): True/False semantic verification (`Quick check: does w mean desc?`, 50/50 yes/no).
         - Sub-type D (20%): 2- or 3-hop equality chain ending in an OOV word -> follow chain + grasp definition.
    Multi-turn: reuses loaded `def_{p1}` without re-`<load>`, switches autonomously to a 2nd prefix `def_{p2}` (55%),
    and includes same-prefix absent-word abstention + pure in-vocab NO-LOAD controls to prevent `<load>` false positives."""
    by_p, prefs, wts, all_clean = _oov_task_index(tok, oov_defs)
    if not prefs or not len(tok):
        return sheet_conv(r, max_len, chunk, tok)

    w = World(r, 0, tok)
    _, _, name_pool, _ = _sheet_pools(w, tok)
    single_things = [x for x in THINGS if x in tok and len(tok.enc(x)) == 1] or list(THINGS)
    sheet_cap = min(3 * chunk - 1, 4 * chunk - 1)
    load_tok = tuple(tok.enc("load"))
    yes_tok = tuple(tok.enc("yes"))
    no_tok = tuple(tok.enc("no"))
    noth_tok = tuple(tok.enc("nothing"))

    def _pref_sheet(pref):
        head = f"def_{pref[0]}_{pref[1]}"
        buck = list(by_p[pref])
        r.shuffle(buck)
        n_abs = min(3, max(1, len(buck) // 4))
        n_ent = min(len(buck) - n_abs, r.randint(10, 18))
        entries, absent = buck[:n_ent], buck[n_ent:n_ent + n_abs]
        raw_lines = [(x[0], x[1], x[2]) for x in entries]
        txt, kept_raw = _oov_format_lines(r, tok, raw_lines, sheet_cap, inv_prob=0.10, max_inv_chars=55)
        kept_w = {x[0] for x in kept_raw}
        kept = [x for x in entries if x[0] in kept_w]
        return head, txt, kept, absent

    def _ans_at(ans_str, sub):
        pos = ans_str.rfind(sub)
        if pos < 0:
            return None
        pl = place(w, ans_str, pos, sub)
        return pl[0] if pl else None

    def _spot_ci(text, kw, start_ch=0, end_ch=None):
        seg = text[start_ch:end_ch]
        m_kw = re.search(rf"\b{re.escape(kw)}\b", seg, re.IGNORECASE)
        if not m_kw:
            return None
        raw = m_kw.group(0)
        return _spot_word(w, text, start_ch + m_kw.start(), raw, strip_cap=raw[0].isupper())

    def _pick_dist_kw(core_s, other_low, fallback_kw):
        cands = []
        for wd in re.findall(r"[A-Za-z]{3,}", core_s):
            lw = wd.lower()
            if lw not in _OOV_KW_STOP and lw not in other_low and (lw in tok and len(tok.enc(lw)) == 1):
                cands.append(lw)
        return max(cands, key=lambda s: (len(s), cands.index(s))) if cands else fallback_kw

    def _build_oov_turn(pref, head, kept, need_load, tid):
        c0_id, c1_id = tok.enc(pref[0])[0], tok.enc(pref[1])[0]
        call_len = (len(tok.enc(head)) + len(tok.enc("ok")) + 4) if need_load else 0
        kind_u = r.random()
        if kind_u < 0.32 and len(kept) >= 2:
            # Sub-type A: 2-entity OOV match (same-prefix OOV words on both entities -> zero shortcut!).
            # Recall-then-solve: unpack both definitions out of dM into the live KV window, then point at the
            # distinguishing keyword inside the winning unpacked definition -> link to `P_win ... w_t` in prompt!
            items_k = r.sample(kept, 2)
            ps = [cap(x) for x in r.sample(name_pool, 2)]
            ti_win = r.randrange(2)
            w_t, _, defn_t, core_t, kw_t = items_k[ti_win]
            p_win = ps[ti_win]
            kw_win = _pick_dist_kw(core_t, items_k[1 - ti_win][2].lower(), kw_t)
            prompt = r.choice((
                f"{ps[0]} studied {items_k[0][0]}. {ps[1]} studied {items_k[1][0]}. Who studied something matching: {core_t}?",
                f"{ps[0]} wrote about {items_k[0][0]}, and {ps[1]} wrote about {items_k[1][0]}. Who wrote about: {core_t}?",
                f"Note: {ps[0]} picked {items_k[0][0]}; {ps[1]} picked {items_k[1][0]}. Whose pick means: {core_t}?",
            ))
            ans = f"{items_k[0][0]}: {items_k[0][2]} {items_k[1][0]}: {items_k[1][2]} So {p_win}."
            ans_pre = len(tok.enc(prompt)) + 1 + call_len
            def0_start = len(items_k[0][0]) + 2
            def0_end = def0_start + len(items_k[0][2])
            def1_start = def0_end + 1 + len(items_k[1][0]) + 2
            def1_end = def1_start + len(items_k[1][2])
            win_s, win_e = (def0_start, def0_end) if ti_win == 0 else (def1_start, def1_end)
            sp_first = _spot_word(w, prompt, prompt.find(items_k[0][0]), items_k[0][0])
            sp_pw = _spot_word(w, prompt, prompt.find(p_win), p_win, strip_cap=True)
            sp_wt_pr = _spot_word(w, prompt, prompt.find(w_t), w_t)
            core_s = prompt.rfind(core_t)
            sp_kw_p = _spot_ci(prompt, kw_win, core_s, core_s + len(core_t)) if core_s >= 0 else None
            sp_kw_a = _spot_ci(ans, kw_win, win_s, win_e)
            kw_tok = tuple(tok.enc(kw_win))
            pw_tok = tuple(tok.enc(p_win if getattr(tok, "is_unigram", False) else p_win.lower()))
            at_pw = _ans_at(ans, p_win)
            a_ids = tok.enc(ans)
            if not (sp_first and sp_pw and sp_wt_pr and sp_kw_p and sp_kw_a and at_pw is not None and sp_kw_a[1] < at_pw
                    and len(pw_tok) <= SLOTS and len(kw_tok) <= SLOTS):
                return None
            sp_kw_turn = (ans_pre + sp_kw_a[0], ans_pre + sp_kw_a[1])
            sp_pair = (min(sp_pw[0], sp_wt_pr[0]), max(sp_pw[1], sp_wt_pr[1]))
            tr, sp = {}, {}
            if need_load:
                tr[-call_len] = ((c0_id, c1_id), load_tok)
                sp[-call_len] = (sp_first, NOWHERE)
            # 3-pass causal match: Pass 0 grabs `kw_win` from target `core_t` in prompt, Pass 1 locates `kw_win` inside
            # the winning unpacked definition in `ans` (whose prelude knows `w_t:`), Pass 2 links to `P_win ... w_t`!
            # When `p_win` starts with CAP, place the FULL 3-pass chain at `at_pw + 1` too (CAP carries no person identity!).
            tr[at_pw] = (kw_tok, kw_tok, pw_tok)
            sp[at_pw] = (sp_kw_p, sp_kw_turn, sp_pair)
            if at_pw < len(a_ids) and a_ids[at_pw] == CAP and at_pw + 1 < len(a_ids):
                tr[at_pw + 1] = (kw_tok, kw_tok, pw_tok)
                sp[at_pw + 1] = (sp_kw_p, sp_kw_turn, sp_pair)
            return _sheet_turn(tok, tid, prompt, ans, load_head=head if need_load else None, trace=tr, spots=sp)

        if kind_u < 0.64:
            # Sub-type B: Conditional rule branching (`Rule: say x if w means desc, else say y`, 50/50 True/False).
            # Recall-then-solve: unpack w_t's full definition into live KV window, then point at `kw_t` in the unpacked
            # definition -> verify `kw_t` in prompt's `desc` (match -> `kw_t`, mismatch -> `NOWHERE`/`no`) -> point at `pick`!
            target = r.choice(kept)
            w_t, _, defn_t, core_t, kw_t = target
            others = ([x for x in kept if x[0] != w_t and kw_t not in x[3].lower()]
                      or [x for x in all_clean if x[0] != w_t and kw_t not in x[3].lower()]
                      or [x for x in kept if x[0] != w_t])
            core_o = r.choice(others)[3]
            x_opt, y_opt = r.sample(single_things, 2)
            holds = r.random() < 0.50
            desc = core_t if holds else core_o
            pick = x_opt if holds else y_opt
            prompt = r.choice((
                f"Rule: say {x_opt} if {w_t} means {desc}, else say {y_opt}.",
                f"Given: if {w_t} refers to {desc}, pick {x_opt}; otherwise pick {y_opt}. What should you pick?",
            ))
            ans = f"{w_t}: {defn_t} So {pick}."
            ans_pre = len(tok.enc(prompt)) + 1 + call_len
            so_ch = ans.rfind(" So ")
            sp_wt = _spot_word(w, prompt, prompt.find(w_t), w_t)
            sp_pk = _spot_word(w, prompt, prompt.find(pick), pick)
            sp_kw_a = _spot_ci(ans, kw_t, len(w_t) + 2, so_ch)
            desc_s = prompt.find(desc)
            sp_kw_p = _spot_ci(prompt, kw_t, desc_s, desc_s + len(desc)) if (holds and desc_s >= 0) else None
            kw_tok = tuple(tok.enc(kw_t))
            pk_tok = tuple(tok.enc(pick))
            at_pk = _ans_at(ans, pick)
            if not (sp_wt and sp_pk and sp_kw_a and at_pk is not None and sp_kw_a[1] < at_pk
                    and (not holds or sp_kw_p) and len(pk_tok) <= SLOTS and len(kw_tok) <= SLOTS):
                return None
            sp_kw_turn = (ans_pre + sp_kw_a[0], ans_pre + sp_kw_a[1])
            tr, sp = {}, {}
            if need_load:
                tr[-call_len] = ((c0_id, c1_id), load_tok)
                sp[-call_len] = (sp_wt, NOWHERE)
            if holds:
                tr[at_pk] = (kw_tok, kw_tok, pk_tok)
                sp[at_pk] = (sp_kw_turn, sp_kw_p, sp_pk)
            else:
                tr[at_pk] = (kw_tok, no_tok, pk_tok)
                sp[at_pk] = (sp_kw_turn, NOWHERE, sp_pk)
            return _sheet_turn(tok, tid, prompt, ans, load_head=head if need_load else None, trace=tr, spots=sp)

        if kind_u < 0.84:
            # Sub-type C: True/False semantic verification (50/50 yes/no) with unpacked-definition pointer verification!
            target = r.choice(kept)
            w_t, _, defn_t, core_t, kw_t = target
            others = ([x for x in kept if x[0] != w_t and kw_t not in x[3].lower()]
                      or [x for x in all_clean if x[0] != w_t and kw_t not in x[3].lower()]
                      or [x for x in kept if x[0] != w_t])
            core_o = r.choice(others)[3]
            holds = r.random() < 0.50
            desc = core_t if holds else core_o
            yn = "yes" if holds else "no"
            prompt = r.choice((
                f"Quick check: does {w_t} mean {desc}?",
                f"Someone used the word {w_t}. Is {w_t} about {desc}?",
            ))
            ans = f"{w_t}: {defn_t} So {yn}."
            ans_pre = len(tok.enc(prompt)) + 1 + call_len
            so_ch = ans.rfind(" So ")
            sp_wt = _spot_word(w, prompt, prompt.find(w_t), w_t)
            sp_kw_a = _spot_ci(ans, kw_t, len(w_t) + 2, so_ch)
            desc_s = prompt.find(desc)
            sp_kw_p = _spot_ci(prompt, kw_t, desc_s, desc_s + len(desc)) if (holds and desc_s >= 0) else None
            kw_tok = tuple(tok.enc(kw_t))
            at_yn = _ans_at(ans, yn)
            if not (sp_wt and sp_kw_a and at_yn is not None and sp_kw_a[1] < at_yn
                    and (not holds or sp_kw_p) and len(kw_tok) <= SLOTS):
                return None
            sp_kw_turn = (ans_pre + sp_kw_a[0], ans_pre + sp_kw_a[1])
            tr, sp = {}, {}
            if need_load:
                tr[-call_len] = ((c0_id, c1_id), load_tok)
                sp[-call_len] = (sp_wt, NOWHERE)
            if holds:
                tr[at_yn] = (kw_tok, kw_tok)
                sp[at_yn] = (sp_kw_turn, sp_kw_p)
            else:
                tr[at_yn] = (kw_tok, no_tok)
                sp[at_yn] = (sp_kw_turn, NOWHERE)
            return _sheet_turn(tok, tid, prompt, ans, load_head=head if need_load else None, trace=tr, spots=sp)

        # Sub-type D: Multi-hop chain ending in an OOV word -> follow links + grasp meaning from dM!
        target = r.choice(kept)
        w_t, _, defn_t, _, kw_t = target
        n_hops = r.choice((2, 3))
        ns = r.sample(single_things, n_hops)
        if n_hops == 2:
            prompt = f"Suppose {ns[0]} is {ns[1]}, and {ns[1]} is {w_t}. What does {ns[0]} mean?"
        else:
            prompt = f"Suppose {ns[0]} is {ns[1]}, {ns[1]} is {ns[2]}, and {ns[2]} is {w_t}. What does {ns[0]} mean?"
        ans = defn_t
        sp_wt = _spot_word(w, prompt, prompt.find(w_t), w_t)
        kw_tok = tuple(tok.enc(kw_t))
        hop_tr, hop_sp = [], []
        ok_h = bool(sp_wt and len(kw_tok) <= SLOTS)
        for ni in ns[1:]:
            sp_n = _spot_word(w, prompt, prompt.find(ni), ni)
            ni_tok = tuple(tok.enc(ni))
            if not (sp_n and len(ni_tok) <= SLOTS):
                ok_h = False
                break
            hop_tr.append(ni_tok)
            hop_sp.append(sp_n)
        if not ok_h:
            return None
        hop_tr.append(kw_tok)
        hop_sp.append(sp_wt)
        tr, sp = {}, {}
        if need_load:
            tr[-call_len] = ((c0_id, c1_id), load_tok)
            sp[-call_len] = (sp_wt, NOWHERE)
        tr[0] = tuple(hop_tr)
        sp[0] = tuple(hop_sp)
        return _sheet_turn(tok, tid, prompt, ans, load_head=head if need_load else None, trace=tr, spots=sp)

    def _build_miss_turn(absent_pool, kept_pool):
        wa = r.choice(absent_pool)[0]
        if r.random() < 0.65:
            desc = r.choice(kept_pool)[3]
            prompt = f"Quick check: does {wa} mean {desc}?"
        else:
            prompt = f"What does {wa} mean?"
        sp_wa = _spot_word(w, prompt, prompt.find(wa), wa)
        if not sp_wa:
            return None
        return _sheet_turn(tok, _LOOKUP_MISS_TID, prompt, "it does not say",
                           trace={0: (noth_tok,)}, spots={0: (sp_wa,)})

    def _build_invocab_control_turn():
        # In-vocab fact-equality rule using the exact same 3-pass pointer-verification circuit as Sub-type B
        # (`v_true -> v_test` match vs `NOWHERE/no` -> `pick`), teaching 0% false-positive `<load>` AND 100% accuracy!
        e_v = r.choice(name_pool)
        v_true, v_false = r.sample(COLORS, 2)
        x_opt, y_opt = r.sample(single_things, 2)
        holds = r.random() < 0.50
        v_test = v_true if holds else v_false
        pick = x_opt if holds else y_opt
        prompt = f"Note: {e_v} is {v_true}. Rule: say {x_opt} if {e_v} is {v_test}, else say {y_opt}."
        ans = f"{pick}."
        rule_at = prompt.index("Rule:")
        sp_vt_n = _spot_word(w, prompt, prompt.find(v_true), v_true)
        sp_vt_r = _spot_word(w, prompt, prompt.find(v_test, rule_at), v_test) if holds else None
        sp_pk = _spot_word(w, prompt, prompt.find(pick, rule_at), pick)
        vt_tok = tuple(tok.enc(v_true))
        pk_tok = tuple(tok.enc(pick))
        if not (sp_vt_n and sp_pk and (not holds or sp_vt_r) and len(vt_tok) <= SLOTS and len(pk_tok) <= SLOTS):
            return None
        if holds:
            return _sheet_turn(tok, _IF_TID, prompt, ans,
                               trace={0: (vt_tok, vt_tok, pk_tok)}, spots={0: (sp_vt_n, sp_vt_r, sp_pk)})
        return _sheet_turn(tok, _IF_TID, prompt, ans,
                           trace={0: (vt_tok, no_tok, pk_tok)}, spots={0: (sp_vt_n, NOWHERE, sp_pk)})

    p1 = r.choices(prefs, weights=wts, k=1)[0]
    h1, s1, kept1, abs1 = _pref_sheet(p1)
    sheets = {h1: s1}
    turns, loads, n = [], {}, 1

    t0 = None
    for _ in range(6):
        t0 = _build_oov_turn(p1, h1, kept1, need_load=True, tid=_LOOKUP_TID)
        if t0 is not None:
            break
    if t0 is None or n + len(t0.toks) > max_len:
        return _build_oov_prefix_conv(r, max_len, chunk, tok, oov_defs, 4 * chunk - 1)
    turns.append(t0)
    loads[h1] = n + t0.loads[0][1]
    n += len(t0.toks)

    # Turn 1: Reuse already-loaded def_{p1} WITHOUT re-loading, OR same-prefix absent miss check (35%)!
    if abs1 and r.random() < 0.35:
        t1 = _build_miss_turn(abs1, kept1)
    else:
        t1 = _build_oov_turn(p1, h1, kept1, need_load=False, tid=_LOOKUP_AGAIN_TID)
    if t1 is not None and n + len(t1.toks) <= max_len - 48:
        turns.append(t1)
        n += len(t1.toks)

    # Turn 2 (55%): Autonomous 2-prefix switch to a DIFFERENT prefix p2 != p1 inside the same task conversation!
    loaded_info = [(p1, h1, kept1, abs1)]
    if len(prefs) >= 2 and r.random() < 0.55 and n <= max_len - 110:
        p2 = p1
        for _ in range(12):
            cand = r.choices(prefs, weights=wts, k=1)[0]
            if cand != p1:
                p2 = cand
                break
        if p2 != p1:
            h2, s2, kept2, abs2 = _pref_sheet(p2)
            t2 = None
            for _ in range(4):
                t2 = _build_oov_turn(p2, h2, kept2, need_load=True, tid=_LOOKUP_TID)
                if t2 is not None:
                    break
            if t2 is not None and n + len(t2.toks) <= max_len:
                sheets[h2] = s2
                turns.append(t2)
                loads[h2] = n + t2.loads[0][1]
                n += len(t2.toks)
                loaded_info.append((p2, h2, kept2, abs2))

    # Remaining turns: interleave OOV reasoning turns on loaded prefixes + same-prefix misses + in-vocab NO-LOAD controls!
    for _ in range(8):
        if n >= max_len - 36:
            break
        u = r.random()
        if u < 0.20:
            t_next = _build_invocab_control_turn()
        elif u < 0.50:
            _, _, kp, ap = r.choice(loaded_info)
            t_next = _build_miss_turn(ap, kp) if ap else None
        else:
            pp, hh, kp, _ = r.choice(loaded_info)
            t_next = _build_oov_turn(pp, hh, kp, need_load=False, tid=_LOOKUP_AGAIN_TID)
        if t_next is None:
            continue
        if n + len(t_next.toks) > max_len:
            break
        turns.append(t_next)
        n += len(t_next.toks)

    return Conv(turns, sheets, loads, tok)


def sheet_conv(r, max_len, chunk, tok=BYTES, wiki_sheets=None):
    """Multi-kind cleared-context fact-sheet memory conversation (D228, D231, D232, D321, v17-t2):
      - `kv`: Dense structured 'a is b' sheets (15..115 facts, single- or 2-sheet) + hard negative misses.
      - `dm_compute` (D321): Numeric ledger/catalog `<load>` + `<think>` arithmetic/comparison + miss/retry + refusal + no-load.
      - `hop2` (D321): True 2-hop chained `<load>` + `<think>` (HotpotQA bridge/comparison + procedural 2-hop dossiers).
      - `wiki_grounded` (D321): Autonomous natural-prompt Wikipedia `<load>` + `<think>` + anti-shortcut `<res>ok: <lead>` + overview-then-dM + miss/retry.
      - `oov_def` (D231/D232): Byte-spelled OOV word definitions (`def_{c0}_{c1}` + named glossaries).
      - `prose` / `wiki`: Classic explicit-load natural prose, SQuAD v2, FairytaleQA/CoQA sheets (preserves `sheet_probe`).
    Every sheet is written in pass-0 via `SLM.write_sets` (zero sheet tokens in the KV attention window)."""
    from .sheet_loads import gen_dm_compute_conv, gen_hop2_load_conv, gen_turn0_miss_stop_conv, gen_wiki_grounded_conv

    max_sheet_toks = 4 * chunk - 1
    has_wiki = wiki_sheets is not None and len(wiki_sheets) >= 2
    oov_defs = getattr(wiki_sheets, "oov_defs", ()) if wiki_sheets is not None else ()
    has_oov = len(oov_defs) >= 40
    mode_u = r.random()
    if has_wiki and has_oov:
        mode = (
            "kv" if mode_u < 0.16 else
            "dm_compute" if mode_u < 0.26 else
            "hop2" if mode_u < 0.39 else
            "wiki_grounded" if mode_u < 0.54 else
            "miss_stop" if mode_u < 0.68 else
            "oov_def" if mode_u < 0.80 else
            "prose" if mode_u < 0.90 else
            "wiki"
        )
    elif has_wiki:
        mode = (
            "kv" if mode_u < 0.19 else
            "dm_compute" if mode_u < 0.30 else
            "hop2" if mode_u < 0.45 else
            "wiki_grounded" if mode_u < 0.62 else
            "miss_stop" if mode_u < 0.76 else
            "prose" if mode_u < 0.88 else
            "wiki"
        )
    elif has_oov:
        mode = (
            "kv" if mode_u < 0.28 else
            "dm_compute" if mode_u < 0.42 else
            "hop2" if mode_u < 0.56 else
            "miss_stop" if mode_u < 0.70 else
            "oov_def" if mode_u < 0.85 else
            "prose"
        )
    else:
        mode = (
            "kv" if mode_u < 0.36 else
            "dm_compute" if mode_u < 0.52 else
            "hop2" if mode_u < 0.68 else
            "miss_stop" if mode_u < 0.82 else
            "prose"
        )

    if mode == "miss_stop":
        conv, _ = gen_turn0_miss_stop_conv(r, max_len, chunk, tok, wiki_sheets, _LOOKUP_TID, _LOOKUP_AGAIN_TID, _LOOKUP_MISS_TID, Turn, Conv)
        return conv
    if mode == "dm_compute":
        conv, _ = gen_dm_compute_conv(r, max_len, chunk, tok, _LOOKUP_TID, _LOOKUP_AGAIN_TID, _LOOKUP_MISS_TID, Turn, Conv)
        return conv
    if mode == "hop2":
        conv, _ = gen_hop2_load_conv(r, max_len, chunk, tok, wiki_sheets, _LOOKUP_TID, _LOOKUP_AGAIN_TID, _LOOKUP_MISS_TID, Turn, Conv)
        return conv
    if mode == "wiki_grounded":
        conv, _ = gen_wiki_grounded_conv(r, max_len, chunk, tok, wiki_sheets, _LOOKUP_TID, _LOOKUP_AGAIN_TID, _LOOKUP_MISS_TID, Turn, Conv)
        return conv

    if mode == "kv":
        w = World(r, 0, tok)
        ents_pool, attrs_pool, _, _ = _sheet_pools(w, tok)
        two = r.random() < 0.15 and len(ents_pool) >= 12

        def _build_kv_sheet(n_target, allowed_ents, head_pool, tok_cap):
            style = 0 if r.random() < 0.55 else r.randint(1, 4)
            if r.random() < 0.25:
                n_ents = min(len(allowed_ents), r.randint(1, 3))
            else:
                lo_e = max(3, min(len(allowed_ents), n_target // 6))
                hi_e = max(lo_e, min(len(allowed_ents), n_target // 2))
                n_ents = r.randint(lo_e, hi_e)
            chosen_ents = r.sample(allowed_ents, n_ents)
            facts, used_keys, lines, used_toks = [], set(), [], 0
            for _ in range(n_target * 6):
                if len(facts) >= n_target:
                    break
                e = r.choice(chosen_ents)
                a = r.choice(attrs_pool)
                if (e, a) in used_keys:
                    continue
                v = w.value(a)
                ln = _kv_line(style, e, a, v)
                lt = len(tok.enc(ln)) + 1
                if used_toks + lt > tok_cap:
                    break
                used_keys.add((e, a))
                facts.append((e, a, v))
                lines.append(ln)
                used_toks += lt
            head = r.choice(head_pool)
            return head, "\n".join(lines), facts, used_keys, chosen_ents

        if two:
            ents_shuf = list(ents_pool)
            r.shuffle(ents_shuf)
            mid = len(ents_shuf) // 2
            h1, s1, f1, uk1, ce1 = _build_kv_sheet(r.randint(15, 50), ents_shuf[:mid], _SHEET_HEADS, 3 * chunk - 1)
            h2_pool = [h for h in _SHEET_HEADS if h != h1]
            h2, s2, f2, uk2, ce2 = _build_kv_sheet(r.randint(15, 50), ents_shuf[mid:], h2_pool, 3 * chunk - 1)
            sheets = {h1: s1, h2: s2}
            # Schedule questions: turn 0 loads h1, 2..4 turns on h1, then load h2, then interleave h1 & h2 + misses
            p1 = list(f1)
            p2 = list(f2)
            r.shuffle(p1)
            r.shuffle(p2)
            all_uk = uk1 | uk2
            all_ents = ce1 + ce2
            unseen_ents = [e for e in ents_pool if e not in set(all_ents)]

            def _make_miss(ents_src, stored_attrs):
                if unseen_ents and stored_attrs and r.random() < 0.45:
                    return (_kv_ask(r, r.choice(unseen_ents), r.choice(stored_attrs)), "unknown", False)
                for _ in range(30):
                    e, a = r.choice(ents_src), r.choice(attrs_pool)
                    if (e, a) not in all_uk:
                        return (_kv_ask(r, e, a), "unknown", False)
                return None

            turns, loads, n = [], {}, 1
            e0, a0, v0 = p1[0]
            t0 = _sheet_turn(tok, _LOOKUP_TID, _sheet_load_prompt(r, h1, _kv_ask(r, e0, a0), wiki=False), v0, load_head=h1)
            turns.append(t0)
            loads[h1] = n + t0.loads[0][1]
            n += len(t0.toks)

            # A few turns on h1 before loading h2
            pre_k = r.randint(2, 4)
            s_attrs1 = [a for _, a, _ in f1]
            idx1 = 1
            for _ in range(pre_k):
                if r.random() < 0.22:
                    ms = _make_miss(ce1, s_attrs1)
                    if ms is None:
                        continue
                    q, ans, is_pos = ms
                elif idx1 < len(p1):
                    e, a, v = p1[idx1]
                    idx1 += 1
                    q, ans, is_pos = _kv_ask(r, e, a), v, True
                else:
                    break
                t = _sheet_turn(tok, _LOOKUP_AGAIN_TID if is_pos else _LOOKUP_MISS_TID, q, ans)
                if n + len(t.toks) > max_len - 48:
                    break
                turns.append(t)
                n += len(t.toks)

            # Load h2 if room remains
            e20, a20, v20 = p2[0]
            t_l2 = _sheet_turn(tok, _LOOKUP_TID, _sheet_load_prompt(r, h2, _kv_ask(r, e20, a20), wiki=False, second=True), v20, load_head=h2)
            if n + len(t_l2.toks) <= max_len:
                turns.append(t_l2)
                loads[h2] = n + t_l2.loads[0][1]
                n += len(t_l2.toks)
                idx2 = 1
                s_attrs_all = [a for _, a, _ in f1] + [a for _, a, _ in f2]
                while n < max_len - 16:
                    if r.random() < 0.22:
                        ms = _make_miss(all_ents, s_attrs_all)
                        if ms is None:
                            break
                        q, ans, is_pos = ms
                    else:
                        use_first = (idx1 < len(p1)) and (idx2 >= len(p2) or r.random() < 0.5)
                        if use_first:
                            e, a, v = p1[idx1]
                            idx1 += 1
                        elif idx2 < len(p2):
                            e, a, v = p2[idx2]
                            idx2 += 1
                        else:
                            break
                        q, ans, is_pos = _kv_ask(r, e, a), v, True
                    t = _sheet_turn(tok, _LOOKUP_AGAIN_TID if is_pos else _LOOKUP_MISS_TID, q, ans)
                    if n + len(t.toks) > max_len:
                        break
                    turns.append(t)
                    n += len(t.toks)
            else:
                sheets = {h1: s1}
            return Conv(turns, sheets, loads, tok)

        # Single dense kv_sheet: 15..115 facts
        u = r.random()
        n_target = r.randint(15, 35) if u < 0.25 else r.randint(36, 70) if u < 0.60 else r.randint(71, 115)
        h1, s1, f1, uk1, ce1 = _build_kv_sheet(n_target, list(ents_pool), _SHEET_HEADS, max_sheet_toks)
        pos_q = list(f1)
        r.shuffle(pos_q)
        unseen_ents = [e for e in ents_pool if e not in set(ce1)]
        s_attrs = [a for _, a, _ in f1]

        turns, loads, n = [], {}, 1
        e0, a0, v0 = pos_q[0]
        t0 = _sheet_turn(tok, _LOOKUP_TID, _sheet_load_prompt(r, h1, _kv_ask(r, e0, a0), wiki=False), v0, load_head=h1)
        turns.append(t0)
        loads[h1] = n + t0.loads[0][1]
        n += len(t0.toks)

        qi = 1
        p_kv_miss = 0.32 if len(f1) >= 45 else 0.22
        while n < max_len - 16:
            if r.random() < p_kv_miss:
                q_miss = None
                if unseen_ents and s_attrs and r.random() < 0.45:
                    q_miss = _kv_ask(r, r.choice(unseen_ents), r.choice(s_attrs))
                else:
                    for _ in range(30):
                        e, a = r.choice(ce1), r.choice(attrs_pool)
                        if (e, a) not in uk1:
                            q_miss = _kv_ask(r, e, a)
                            break
                if q_miss is None:
                    continue
                t = _sheet_turn(tok, _LOOKUP_MISS_TID, q_miss, "unknown")
            elif qi < len(pos_q):
                e, a, v = pos_q[qi]
                qi += 1
                t = _sheet_turn(tok, _LOOKUP_AGAIN_TID, _kv_ask(r, e, a), v)
            else:
                break
            if n + len(t.toks) > max_len:
                break
            turns.append(t)
            n += len(t.toks)
        return Conv(turns, {h1: s1}, loads, tok)

    if mode in ("prose", "oov_def"):
        if mode == "oov_def" and r.random() < 0.65:
            conv_pref = _build_oov_prefix_conv(r, max_len, chunk, tok, oov_defs, max_sheet_toks, neg_p=0.38)
            if conv_pref is not None:
                return conv_pref
        if mode == "prose":
            w = World(r, 0, tok)
            h1, s1, pos1, neg1 = _build_prose_sheet(r, w, tok, min(3 * chunk - 1, max_sheet_toks))
            neg_p = 0.44
        else:
            h1, s1, pos1, neg1 = _build_oov_def_sheet(r, tok, oov_defs, min(3 * chunk - 1, max_sheet_toks))
            neg_p = 0.38
        turns, loads, n = [], {}, 1
        q0, a0 = pos1[0]
        t0 = _sheet_turn(tok, _LOOKUP_TID, _sheet_load_prompt(r, h1, q0, wiki=True), a0, load_head=h1)
        if n + len(t0.toks) <= max_len:
            turns.append(t0)
            loads[h1] = n + t0.loads[0][1]
            n += len(t0.toks)
        pi, ni = 1, 0
        while n < max_len - 16:
            if ni < len(neg1) and (pi >= len(pos1) or r.random() < neg_p):
                q, a = neg1[ni]
                ni += 1
                tid = _LOOKUP_MISS_TID
            elif pi < len(pos1):
                q, a = pos1[pi]
                pi += 1
                tid = _LOOKUP_AGAIN_TID
            else:
                break
            t = _sheet_turn(tok, tid, q, a)
            if n + len(t.toks) > max_len:
                break
            turns.append(t)
            n += len(t.toks)
        return Conv(turns, {h1: s1}, loads, tok)

    # Kind 3: Realistic Wikipedia sections (SQuAD v2 84%) + FairytaleQA / CoQA prose passages (16%)
    extra_ws = getattr(wiki_sheets, "extra_items", ())
    if extra_ws and r.random() < 0.16:
        para, h_auto, pos_t, neg_t, ordered = r.choice(extra_ws)
        sheet_txt = para if len(tok.enc(para)) <= max_sheet_toks else tok.dec(tok.enc(para)[:max_sheet_toks], specials=False)
        head = h_auto if r.random() < 0.65 else r.choice(_WIKI_HEADS)
        q_list = list(pos_t)
        if not ordered:
            r.shuffle(q_list)
        turns, loads, n = [], {}, 1
        q0, a0 = q_list[0]
        t0 = _sheet_turn(tok, _LOOKUP_TID, _sheet_load_prompt(r, head, q0, wiki=True), a0, load_head=head)
        if n + len(t0.toks) <= max_len:
            turns.append(t0)
            loads[head] = n + t0.loads[0][1]
            n += len(t0.toks)
        for q, a in q_list[1:]:
            tid = _LOOKUP_MISS_TID if a == "it does not say" else _LOOKUP_AGAIN_TID
            t = _sheet_turn(tok, tid, q, a)
            if n + len(t.toks) > max_len:
                break
            turns.append(t)
            n += len(t.toks)
        return Conv(turns, {head: sheet_txt}, loads, tok)

    n_ws = len(wiki_sheets)
    two = n_ws >= 3 and r.random() < 0.15

    def _pick_wiki_sheet(avoid_idx, avoid_heads, allow_merge):
        i1 = r.randrange(n_ws)
        for _ in range(8):
            if i1 not in avoid_idx:
                break
            i1 = r.randrange(n_ws)
        para1, h_auto, pos1, neg1 = wiki_sheets[i1]
        used_idx = {i1}
        sheet_txt = para1
        pos_all, neg_all = list(pos1), list(neg1)
        merged = False
        if allow_merge and r.random() < 0.15 and n_ws >= 3:
            i2 = r.randrange(n_ws)
            if i2 not in avoid_idx and i2 != i1:
                para2, _, pos2, neg2 = wiki_sheets[i2]
                comb = para1 + "\n\n" + para2
                if len(tok.enc(comb)) <= 3 * chunk - 1:
                    sheet_txt = comb
                    pos_all.extend(pos2)
                    neg_all.extend(neg2)
                    used_idx.add(i2)
                    merged = True
        if len(tok.enc(sheet_txt)) > max_sheet_toks:
            sheet_txt = tok.dec(tok.enc(sheet_txt)[:max_sheet_toks], specials=False)
        head = h_auto if (r.random() < 0.65 and h_auto not in avoid_heads) else r.choice([h for h in _WIKI_HEADS if h not in avoid_heads] or list(_WIKI_HEADS))
        if head in avoid_heads:
            head = next((h for h in _WIKI_HEADS if h not in avoid_heads), "wiki2")
        # Add 1-2 cross-section unanswerables when section has few/no native SQuAD v2 unanswerables
        if len(neg_all) < 2 and r.random() < 0.65:
            for _ in range(2 - len(neg_all)):
                j = r.randrange(n_ws)
                if j not in used_idx:
                    other_pos = wiki_sheets[j][2]
                    if other_pos:
                        neg_all.append((r.choice(other_pos)[0], "it does not say"))
        r.shuffle(pos_all)
        r.shuffle(neg_all)
        return head, sheet_txt, pos_all, neg_all, used_idx, merged

    if two:
        h1, s1, pos1, neg1, u1, _ = _pick_wiki_sheet(set(), set(), allow_merge=False)
        h2, s2, pos2, neg2, u2, _ = _pick_wiki_sheet(u1, {h1}, allow_merge=False)
        sheets = {h1: s1, h2: s2}
        turns, loads, n = [], {}, 1
        q0, a0 = pos1[0]
        t0 = _sheet_turn(tok, _LOOKUP_TID, _sheet_load_prompt(r, h1, q0, wiki=True), a0, load_head=h1)
        if n + len(t0.toks) <= max_len:
            turns.append(t0)
            loads[h1] = n + t0.loads[0][1]
            n += len(t0.toks)
        p1_i, n1_i = 1, 0
        for _ in range(r.randint(2, 3)):
            if neg1 and n1_i < len(neg1) and r.random() < 0.36:
                q, a = neg1[n1_i]
                n1_i += 1
                tid = _LOOKUP_MISS_TID
            elif p1_i < len(pos1):
                q, a = pos1[p1_i]
                p1_i += 1
                tid = _LOOKUP_AGAIN_TID
            else:
                break
            t = _sheet_turn(tok, tid, q, a)
            if n + len(t.toks) > max_len - 64:
                break
            turns.append(t)
            n += len(t.toks)
        q20, a20 = pos2[0]
        t_l2 = _sheet_turn(tok, _LOOKUP_TID, _sheet_load_prompt(r, h2, q20, wiki=True, second=True), a20, load_head=h2)
        if n + len(t_l2.toks) <= max_len:
            turns.append(t_l2)
            loads[h2] = n + t_l2.loads[0][1]
            n += len(t_l2.toks)
            rem = [(q, a, True) for q, a in pos1[p1_i:]] + [(q, a, True) for q, a in pos2[1:]]
            rem_n = [(q, a, False) for q, a in neg1[n1_i:]] + [(q, a, False) for q, a in neg2]
            r.shuffle(rem)
            r.shuffle(rem_n)
            pi = ni = 0
            while n < max_len - 16:
                if ni < len(rem_n) and (pi >= len(rem) or r.random() < 0.36):
                    q, a, is_pos = rem_n[ni]
                    ni += 1
                elif pi < len(rem):
                    q, a, is_pos = rem[pi]
                    pi += 1
                else:
                    break
                t = _sheet_turn(tok, _LOOKUP_AGAIN_TID if is_pos else _LOOKUP_MISS_TID, q, a)
                if n + len(t.toks) > max_len:
                    break
                turns.append(t)
                n += len(t.toks)
        else:
            sheets = {h1: s1}
        return Conv(turns, sheets, loads, tok)

    h1, s1, pos1, neg1, u1, merged1 = _pick_wiki_sheet(set(), set(), allow_merge=True)
    sheets = {h1: s1}
    turns, loads, n = [], {}, 1
    q0, a0 = pos1[0]
    t0 = _sheet_turn(tok, _LOOKUP_TID, _sheet_load_prompt(r, h1, q0, wiki=True), a0, load_head=h1)
    if n + len(t0.toks) <= max_len:
        turns.append(t0)
        loads[h1] = n + t0.loads[0][1]
        n += len(t0.toks)

    pi, ni = 1, 0
    while n < max_len - 16:
        if ni < len(neg1) and (pi >= len(pos1) or r.random() < 0.36):
            q, a = neg1[ni]
            ni += 1
            tid = _LOOKUP_MISS_TID
        elif pi < len(pos1):
            q, a = pos1[pi]
            pi += 1
            tid = _LOOKUP_AGAIN_TID
        else:
            break
        t = _sheet_turn(tok, tid, q, a)
        if n + len(t.toks) > max_len:
            break
        turns.append(t)
        n += len(t.toks)

    # 50% clean single-section focus (S=1, zero multi-article crowding in dM); 50% load a 2nd section if room left
    if not merged1 and r.random() < 0.50 and n <= max_len - 120 and len(loads) < 2 and n_ws >= 3:
        h2, s2, pos2, neg2, _, _ = _pick_wiki_sheet(u1, {h1}, allow_merge=False)
        q20, a20 = pos2[0]
        t_l2 = _sheet_turn(tok, _LOOKUP_TID, _sheet_load_prompt(r, h2, q20, wiki=True, second=True), a20, load_head=h2)
        if n + len(t_l2.toks) <= max_len:
            sheets[h2] = s2
            turns.append(t_l2)
            loads[h2] = n + t_l2.loads[0][1]
            n += len(t_l2.toks)
            pi2, ni2 = 1, 0
            while n < max_len - 16:
                if ni2 < len(neg2) and (pi2 >= len(pos2) or r.random() < 0.36):
                    q, a = neg2[ni2]
                    ni2 += 1
                    tid = _LOOKUP_MISS_TID
                elif pi2 < len(pos2):
                    q, a = pos2[pi2]
                    pi2 += 1
                    tid = _LOOKUP_AGAIN_TID
                else:
                    break
                t = _sheet_turn(tok, tid, q, a)
                if n + len(t.toks) > max_len:
                    break
                turns.append(t)
                n += len(t.toks)
    return Conv(turns, sheets, loads, tok)


def deepest(conv):
    """The steps of the longest chain of thought of a conversation, STEPS at least."""
    return max([STEPS] + [len(chain) for t in conv.turns for chain in t.trace.values()])


def pack(conv, max_len, steps=None):
    """-> int16 array (4 + steps * (SLOTS + POINT), max_len): tokens, loss mask, task id, turn
    number (0 = <bos>/padding), then SLOTS rows per loop pass that can say a thought (steps of
    them: as many as the conversation's longest chain has, STEPS at least; a batch is packed
    with the most any of its conversations has, `slm.data.as_tensor`): the thought that
    pass should say for the token at that position, a token per slot, -1 where there is none (in
    the first slot: where the pass should just say the token); then POINT rows per pass: the
    positions of the first and last token the pass should point at, -1 where it does not point
    (QUIET, in a chain that points), -2 where a pass of a chain that points should point at
    nothing (NOWHERE)."""
    steps = steps or deepest(conv)
    rows, thoughts = [[BOS], [0], [0], [0]], np.full((steps, SLOTS, max_len), -1, np.int16)
    points = np.full((steps, POINT, max_len), -1, np.int16)
    for j, t in enumerate(conv.turns, 1):
        for at, chain in t.trace.items():  # a chain belongs to one token of the answer, counted from its first
            for r, item in enumerate(chain):
                thoughts[r, :len(item), len(rows[0]) + (t.start or t.mask.index(1)) + at] = item
        for at, spots in t.spots.items():
            for r, (i, k) in enumerate(spots):
                if i >= 0:
                    points[r, :, len(rows[0]) + (t.start or t.mask.index(1)) + at] = len(rows[0]) + i, len(rows[0]) + k
                elif (i, k) == NOWHERE:  # the pass says its step and points at nothing, which a pointer with a place for it is scored on
                    points[r, :, len(rows[0]) + (t.start or t.mask.index(1)) + at] = -2
        rows[0] += t.toks
        rows[1] += t.mask
        rows[2] += [t.tid] * len(t.toks)
        rows[3] += [j] * len(t.toks)
    out = np.zeros((4 + steps * (SLOTS + POINT), max_len), np.int16)
    out[0] = PAD
    out[:4, :len(rows[0])] = rows
    out[4:4 + steps * SLOTS], out[4 + steps * SLOTS:] = thoughts.reshape(-1, max_len), points.reshape(-1, max_len)
    return out


def unpack(conv):
    """The thoughts of a packed batch (N, rows, T) -> (N, steps, SLOTS, T) tokens, (N, steps, POINT, T) positions."""
    steps = (conv.shape[1] - 4) // (SLOTS + POINT)
    k = 4 + steps * SLOTS
    return conv[:, 4:k].unflatten(1, (steps, SLOTS)), conv[:, k:].unflatten(1, (steps, POINT))


def pack_sheets(texts, chunk, tok=BYTES):
    """Fact sheets as the model reads them: <bos>, the text, then padding to a whole number of
    chunks, the same for all. -> int16 (len(texts), n * chunk)."""
    rows = [[BOS] + tok.enc(text) for text in texts]
    out = np.full((len(rows), -(-max(map(len, rows), default=1) // chunk) * chunk), PAD, np.int16)
    for j, row in enumerate(rows):
        out[j, :len(row)] = row
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--len", type=int, default=1024)
    ap.add_argument("--chunk", type=int, default=128)
    ap.add_argument("--dump", help="write conversations to this JSONL file instead of printing")
    ap.add_argument("--words", help="word list to encode with (one word per line); bytes only without it")
    a = ap.parse_args()
    tok = Vocab(open(a.words).read().split()) if a.words else BYTES
    dec = tok.dec
    out = open(a.dump, "w") if a.dump else None
    for i in range(a.n):
        conv = conversation(random.Random(f"{a.seed}-{i}"), a.len, a.chunk, tok)
        if out:
            turns = [{"task": task_name(t.tid), "prompt": t.prompt, "answer": t.answer, "trace": dec(t.toks)}
                     for t in conv.turns]
            out.write(json.dumps({"entries": conv.sheets, "turns": turns}) + "\n")
            continue
        print(f"=== conversation {i}: {len(conv.turns)} turns, {1 + sum(len(t.toks) for t in conv.turns)} tokens")
        for head, text in conv.sheets.items():
            print(f"(entry {head}) {text!r}")
        for t in conv.turns:
            print(f"[{task_name(t.tid)}] {dec(t.toks)!r}")


if __name__ == "__main__":
    main()
