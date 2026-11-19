# Review of the 509 held-out words

Method: every word of `held_words.txt` was read; every substitute named below was checked by `grep -x` against `vocab_not_held.txt` (FREE = in that file; HELD = in held_words.txt; ABSENT = in neither, i.e. not in the 4,096-word vocabulary at all).

Counts: group 1 = 21, group 2 = 24, unsure = 8, group 3 = 456. Total 509.

## Group 1: closed-class grammar words (21)

| word | tags | class | substitute not held out, or NONE | example |
|---|---|---|---|---|
| her | atom | pronoun (object) / possessive | him / his (FREE) for a male referent; their (FREE); or name + "s" (s FREE). The feminine object/possessive form itself has none: she and hers are FREE, her is not | "Sam gave her the cup" -> "Sam gave him the cup" (gender flips); "Kim gave her cup" -> "Kim's cup" |
| on | atom in-a-wording | preposition | NONE (above, over, at, in, top are FREE but each changes the relation; "on top of" contains "on") | "What is on the table?" has no equal; "over/above the table" is a different place |
| for | atom in-a-wording | preposition / conjunction | NONE (to, because, so, of are FREE but cover only some senses) | "What do we need for the party?" has no equal; "to" works only for a recipient ("Give it to Sam") |
| up | atom | particle / adverb / preposition | NONE (high, top, upstairs are FREE; "down" is the opposite) | "Pick up the ball" -> "Take the ball" (changes the action slightly); "Go up the hill" -> no equal |
| them | atom | pronoun (object, plural) | these / those (FREE), or "it" for one thing | "Put them in the box" -> "Put these in the box" |
| from | atom | preposition | NONE (out of, off, away, of are FREE but each covers one sense) | "Where did the cat come from?" has no equal; "Take it out of the box" for the removal sense only |
| never | atom | negation / adverb | "not ... ever" (not, ever FREE) | "Who never ate?" -> "Who did not ever eat?" (stiff but correct) |
| why | atom | question word | "how come" (how, come FREE); colloquial but child speech | "Why did Sam run?" -> "How come Sam ran?" ("what for" would need for, which is held) |
| here | atom | adverb / pro-form of place | "this place" (this, place FREE), e.g. "in this place" | "Is the cat here?" -> "Is the cat in this place?" ("there" FREE but points the other way) |
| across | atom | preposition | over / through (FREE) | "Walk across the field" -> "Walk over the field" |
| onto | atom | preposition | NONE natural (upon is FREE but stiff; on is HELD) | "Jump onto the rock" -> "Jump upon the rock" sounds wrong to a child |
| ours | atom | possessive pronoun | our (FREE) + noun | "The ball is ours" -> "The ball is our ball" |
| yourselves | atom | reflexive pronoun (plural) | yourself (FREE), you (FREE) | "Do it yourselves" -> "Do it yourself" |
| despite | atom | preposition | although (FREE) + clause, or "even with" (even, with FREE) | "Despite the rain, we went" -> "Although it rained, we went" |
| wouldn | atom | modal + negation piece (wouldn't) | "would not" (would, not FREE) | "Wouldn't X go?" -> "Would X not go?" |
| weren | atom | auxiliary + negation piece (weren't) | "were not" (were, not FREE) | "Weren't they home?" -> "Were they not home?" |
| ve | atom | auxiliary piece ('ve = have) | NONE ("have" is HELD; "had" changes tense) | "We've seen it" -> "We saw it" changes tense only |
| t | (no tags) | negation piece (the n't of don't, can't, ...) | "not" (FREE) | "Don't go" -> "Do not go" |
| m | (no tags) | auxiliary piece ('m = am) | "am" (FREE) | "I'm here" -> "I am in this place" |
| lets | atom | verb let's / lets | "let" (FREE) and "us" (FREE) | "Lets go" -> "Let us go" |
| have | atom in-a-wording | auxiliary and main verb | has, had, having are FREE: has covers he/she/it present; had covers past. NONE for I/you/we/they present and for the base after "to", "will", "do", "can" | "Do you have a cat?" has no equal ("Do you own a cat?" with own FREE changes the sense for some uses); "Does Sam have a cat?" -> "Does Sam own a cat?" / "Has Sam a cat?" (the second is not child English) |

Group 1 with NO substitute: on, for, up, from, onto, ve, have (partly: has, had free).
Group 1 with a substitute: her -> him/his, them -> these/those, never -> not ... ever, why -> how come, here -> this place, across -> over, ours -> our, yourselves -> yourself, despite -> although, wouldn -> would not, weren -> were not, t -> not, m -> am, lets -> let us.

## Group 2: words questions and instructions are built from (24)

| word | tags | use | substitute not held out, or NONE | example / forms |
|---|---|---|---|---|
| list | atom in-a-wording | name of a thing the tasks talk about | NONE (line, row, set, group, items are FREE but are different things; "lists" is ABSENT from the vocabulary) | "Which word is in the list?" |
| file | thing atom in-a-wording | name of a thing the tasks talk about | NONE for the singular. Plural "files" is FREE; "book", "page" (page HELD), "paper" are not the same thing | "Open the file" -> "Open one of the files" |
| contain | atom in-a-wording | verb of a question | hold / holds (FREE); or "in" (FREE) | "What does the box contain?" -> "What is in the box?" / "What does the box hold?" |
| last | atom | order word | NONE as a drop-in (final, latest are ABSENT). Paraphrase "at the end" (end FREE); opposite "first" FREE | "the last word" -> "the word at the end" |
| once | atom | time / count word, conjunction | "one time" (one, time FREE); "after" or "when" for the conjunction | "Say it once" -> "Say it one time"; "Once it is done" -> "After it is done" |
| other | atom | determiner / comparison | NONE as an adjective ("different" changes the meaning). "else" (FREE) and "others" (FREE) cover "what else", "the others" | "the other cat" has no equal; "Who else?" works |
| another | atom | determiner / comparison | "one more" (one, more FREE) | "Take another" -> "Take one more" |
| only | atom | focus word | NONE (just, alone are HELD) | "Only Sam ate" has no equal; "Did anyone else eat?" is a different question |
| get | atom | very common verb | by sense: take, receive, become, reach (all FREE). Forms gets, getting, got are FREE; only the base "get" is held | "What does X get?" -> "What does X receive?" |
| ask | atom | verb of asking | NONE (tell, say, speak, talk are FREE but do not ask). "asks" is FREE | "Ask Sam where" has no equal |
| asked | atom | verb of asking, past | after "did", use base: but "ask" is HELD, so NONE | "What did Sam ask?" has no equal |
| think | atom | verb of thinking | believe or guess (FREE). "thought" FREE | "What do you think?" -> "What do you believe?" |
| thinking | atom | verb of thinking | believe (FREE), by rewording | "What is X thinking?" -> "What does X believe?" |
| mean | atom | verb "what does X mean" | NONE ("meaning" is ABSENT; "stand" is FREE but needs "for") | "What does X mean?" |
| means | atom | verb / noun | NONE (same reason) | "What does it mean" |
| happen | atom | verb | "happens" (FREE), "happening" (FREE) cover present; base after do/will/can: NONE | "What happens next?" works; "What will happen?" has no equal |
| happened | atom | verb, past | NONE ("What did X do?" asks something else) | "What happened?" |
| false | rule-word (never drawn) | answer word | wrong or "not true" (FREE: wrong, not, true); yes / no FREE | "Is it true or false?" -> "Is it true or wrong?" (odd) / "Is it true? Say yes or no" |
| order | atom | word about sequence | NONE ("sequence" ABSENT). "sort" (FREE) for the verb; "first", "next" for the idea | "In what order?" -> "Which comes first?" |
| names | atom | plural of a task word | "name" (FREE), by rewording to singular | "What are the names?" -> "What is the name of each?" |
| story | thing atom | name of a thing the tasks talk about | NONE for the singular ("tale" ABSENT; "book" differs). "stories" FREE | "Read the story" -> "Read one of the stories" |
| page | thing atom | name of a thing the tasks talk about | NONE for the singular ("paper" FREE but differs). "pages" FREE | "on the page" -> no equal |
| doing | atom | form of "do" (progressive) | do / does / did / done (FREE) | "What is X doing?" -> "What does X do?" |
| going | atom | form of "go" ("going to") | go / goes / went / gone / will (FREE) | "What is X going to do?" -> "What will X do?" |

Group 2 with NONE: list, file, last, other, only, ask, asked, mean, means, happened, order, story, page (and the base "happen").
Group 2 with a substitute: contain -> hold, once -> one time, another -> one more, get -> take/receive/become (by sense), think -> believe, thinking -> believe, happen -> happens (present only), false -> wrong / not true, names -> name, doing -> do/does, going -> will ... go.

Forms held and free, for the common verbs the brief named:
- have: HELD. has, had, having: FREE. ve: HELD.
- get: HELD. gets, getting, got: FREE.
- say: FREE. said, saying: FREE. says: HELD.
- tell: FREE. tells: FREE. told: HELD.
- give, show, find, need, make, take, see, want, use, come, bring, become, seem, try, let: base FREE. Some past forms are HELD (given: FREE; used, wanted, became, seemed, seen, taken, giving, coming, brings, trying, lets: HELD) but a question can build the past with "did + base", so they do not block a wording.
- go: FREE; goes, went, gone: FREE; going: HELD.
- do: FREE; does, did, done: FREE; doing: HELD.
- ask: HELD; asks: FREE; asked: HELD. answer: FREE; answered: HELD. reply: HELD.
- think: HELD; thought: FREE; thinking: HELD.
- mean, means: HELD.
- name: FREE; names: HELD. file: HELD; files: FREE. story: HELD; stories: FREE. page: HELD; pages: FREE. shape: HELD; shapes: FREE.

## Unsure (8)

| word | why |
|---|---|
| just | focus adverb ("just now", "just like"); no substitute among FREE (only is HELD). Questions rarely need it |
| day | calendar unit; night, morning, today, tomorrow, yesterday, year, days FREE. "one day" has no equal |
| week | calendar unit; weeks FREE; "month" is ABSENT from the vocabulary |
| won | verb "win" (win FREE), but also the piece of "won't" if the tokenizer splits it; substitute "will not" (FREE) |
| wow | interjection; no wording needs it |
| hey | interjection / greeting; hello, hi FREE |
| ow | interjection; no wording needs it |
| thank | politeness; thanks, please FREE |

## Group 3: content words (456)

Names, things, animals, adjectives, ordinary verbs and plurals that another word can stand in for. 456 words. Some group-3 words are still worth knowing about:
- Instruction-style verbs with a FREE stand-in: change (turn, replace), remove (take + away), repeat (say + again), finish (end, stop), move (take, put, go), fix (make), sorted (sort FREE), spread, create(d), include(d), provide, allow and permit (let), able (can), follow, leave (go + away), taken, seen.
- Size / comparison adjectives: long (short, length FREE), tall, full, higher, harder, easier, farther, brighter, smarter.
- Direction: left (right FREE).
- Forms whose base is FREE (so "did + base" works): says, told, wanted, used, became, seemed, taken, seen, giving, coming, brings, trying, helping, sharing, answered, spoke, talked.
- Letters / arbitrary atoms: f, code, id, todo, res, tmp, min, job.
- Time adverbs: forever, someday, evening, winter, future (later, always, soon FREE).
- Animal / sound words: moo, hoot, ribbit, choo, growl, click.

## Notes beyond the brief

1. Contraction pieces: t, ve, m, wouldn, weren, won are held while don, didn, doesn, isn, wasn, couldn, s, d, ll, re are free. If the tokenizer splits "don't" into "don" + "t" (judgment from these entries: not verified), then no wording can contain any n't contraction, and "I'm" and "we've" are out too. Written-out forms ("do not", "I am") work except "have".
2. Held words that a current wording already uses (tag in-a-wording): list, file, contain, on, for, have. All six are group 1 or 2. Two of them (list, file) are also drawn as arbitrary atoms.
3. false is tagged "rule-word (never drawn)": it looks like an answer word of a rule task, held out of training draws. If an answer is ever "false", that is a different matter from wording, but worth checking.
4. Hole in the pronoun set: she, hers, he, him, his, they, their, it, its are FREE; only "her" is held. So the feminine object and possessive have no stand-in.
5. Missing from the vocabulary altogether (ABSENT, not held): whom, nor, several, shall, twice, unless, toward, within, among, month(s), sentence, text, document, delete, erase, correct, incorrect, total, plus, minus, equal(s), final, latest, begin, beginning, meaning, tale, shown, believes. Even if the held list is fixed, wordings cannot use these.
6. The grammar words FREE in the vocabulary cover most classes: all articles, all pronouns but her/them/ours/yourselves, in/at/under/over/by/with/of/to/into/out/off/down/away/through/around/near/behind/beside/between/about/after/before/during/until, and/or/but/so/if/because/than/as/then, all numbers one to ten, yes/no/true/not, is/are/was/were/be/been, do/does/did, has/had, can/could/will/would/should/may/might/must. The not-held list does not lack a class.
7. Suggestion (mine): keep every group 1 and group 2 word out of the held set (45 words) and let the held rule cover only content words. That removes the need for any substitute.

## What was verified and what is judgment

Verified by grep on the two files: every FREE / HELD / ABSENT status above; the six in-a-wording tags; the false tag; that the 53 words of groups 1, 2 and unsure are all in held_words.txt, are not repeated, and leave 456 for group 3 (509 total).
Judgment: which words count as grammar; whether a substitute "sounds right to a child" or "changes the meaning"; the tokenizer behaviour in note 1; the content-word classification of group 3 (not listed one by one).
