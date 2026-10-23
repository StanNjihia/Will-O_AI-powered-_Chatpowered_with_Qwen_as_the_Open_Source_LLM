# How Will-O answers a question

One page: every step a question goes through, in order, and the one file
that owns it. `Session._ask` in `willo/answer.py` runs these steps top to
bottom. The first step that answers ends the question; nothing after it
runs. To see a real question go through them, use
`docs/walkthrough.ipynb`.

The rule behind the order: **the model proposes, code disposes.** Anything
code can answer exactly (crisis, counts, lists, refusals, "not covered")
is answered by code before the model is asked. Anything the model writes is
checked before a reader sees it.

## Before anything reads the question

| Step | What happens | Owner |
|---|---|---|
| Typos | "teh", "waht" fixed silently, the reader's capitals kept | `typos.py` |
| Words | every step below reads words the same way: apostrophes, possessives, accents, hyphens | `words.py` |

## Answered by code, no search

| Step | What happens | Owner |
|---|---|---|
| -1 Crisis | distress, violence or emergency: fixed reply, never overruled, never logged | `crisis.py` |
| 0a Courtesy | "hello", "how are you", "what can you do?", "thanks", "bye": greeting, address and pleasantry in any combination | `smalltalk.py` |
| 0c Archive counts | "How many stories about cancer...": counted from the whole archive | `archive.py` |
| 0d' Willow's sections | "What goes on in Willow's data centre": that section's pieces, newest first, from the sections the site files each piece under | `about_willow.py` |
| 0d Recency | "What's the latest?" the newest pieces; "the latest on Ebola" the newest pieces ON Ebola | `recency.py`, `answer.py` (`_latest_on`) |

## Working out what was asked

| Step | What happens | Owner |
|---|---|---|
| Summary request | which piece: the subject the reader named, else the last piece shown, else the page they are on, else ask | `summary.py` |
| Headline shown | "Tell me about the missed diagnosis" after a list holding it | `answer.py` (`_headline_shown`) |
| 0e Follow-up | "what about Kisumu?" rewritten as a full question. A question naming one of Willow's own tags is a new subject, not a follow-up | `followup.py` |
| 0 Intent | fine-tuned classifier first, then the regex policy floor; medical advice, bulk text, rankings refused | `intent_model.py`, `classifier.py`, `policy.py` |
| Medical refusal | witty line, the clinician line, the latest article | `dodges.py` |

## Search

| Step | What happens | Owner |
|---|---|---|
| 1 Retrieval | keyword search (SQLite FTS5), coverage judged on the reader's words, then reranked by meaning (bge-small) | `retrieve.py`, `embeddings.py` |
| Swahili, Sheng | glossary terms searched in English | `multilingual.py` |
| Willow itself | "What is Willow Health Media?", "How can I contact Willow?": searched in Willow's own pages (Who We Are, Team, Contact Us...) | `about_willow.py` |
| Spelling | "Did you mean", learned corrections | `spelling.py`, `learned_spelling.py`, `normalise.py` |

## Answered by code, from the search

| Step | What happens | Owner |
|---|---|---|
| Definitions | "What is a CHP?": Willow's own definition, quoted, or the pieces that use the term | `definitions.py` |
| Bare topic | "Cholera in Nairobi": the latest pieces, newest first | `topics.py` |
| Not covered | a subject the archive never uses: "Willow hasn't reported on bitcoin" | `not_covered.py` |
| Summary | witty line, finding in the model's own words (checked against that one piece), link, related pieces | `summary.py` |

## Layer 2: the model

| Step | What happens | Owner |
|---|---|---|
| Prompt | the passages, the rules, the house style ("explain, never retell") | `answer.py` (`build_user_turn`), `prompts/` |
| Thinking | on only for figures, comparisons and dashboards | `reasoning.py` |
| Tools | the model may ask for: count, list or latest pieces, a summary, crisis support. Code checks the call (the reader's words ask for it, the subject is theirs, dates are real) and writes the answer | `tools.py` |
| Cache | the same question with the same passages is answered once | `answer_cache.py` |
| Model call | Qwen3-8B on Ollama | `llm.py` |

## Layer 3: the checks on every model draft

| Check | Catches | Owner |
|---|---|---|
| Verbatim | a run of 12+ of the article's own words | `output_checks.py` |
| Length, links | over the word cap; a link not in the passages | `output_checks.py` |
| Figures | a number no passage contains | `output_checks.py` |
| Quote budget | too much of one article quoted across a conversation | `output_checks.py` (`QuoteLedger`) |
| Archive count | "Willow has published 3 stories on..." when the archive says otherwise | `archive.py` |
| Script | letters from another writing system the sources do not use ("不受") | `output_checks.py` |
| Own inputs | "the provided sources", "the closest context", "contact the Ministry" | `output_checks.py` (`check_meta`) |
| Grounding | a claim about cost, eligibility, treatment or a named person the article does not make | `grounding.py` |

Every draft that fails gets one quick rewrite, told why it was held. A
second failure is withheld and the reader gets the code-written fallback
(`fallback.py`), where quoting Willow's sentence is the last resort.

## After the checks

| Step | What happens | Owner |
|---|---|---|
| Tidy | markdown removed, no em or en dashes, emoji rules | `answer.py`, `emoji.py` |
| Spelling note | "Showing results for diarrhoea." | `answer.py` |
| Remember | whatever the reader was just shown becomes "the article" | `answer.py` (`_remember_shown`) |
| Log | anonymous, redacted, 30 days, crisis text never stored | `service/conversations.py` |

## Around the pipeline

| What | Owner |
|---|---|
| The web service, passcode, feedback | `service/app.py` |
| The widget readers see | `widget/willo-widget.js` |
| Nightly and hourly updates | `scripts/update.py`, `scripts/watch.py` |
| Operations dashboard | `dashboard/app.py` |
| Training the classifier; preference pairs | `training/` |
| Checks to run after ANY change | `evals/`; see `docs/RUNBOOK.md` |
