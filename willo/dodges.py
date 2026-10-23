"""What Will-O says when a reader asks for a summary.

Will-O does not summarise Willow's pieces: a summary that conveys what a
piece found leaves the reader no reason to open it, and the reporting exists
to be read. A flat "I'm not allowed to" reads as a bot that cannot do it, so
since 2026-10-21 the refusal is a joke instead (the newsroom's own lines):
dodge playfully, hand over ONE finding, send the reader to the piece.

    lead     the dodge, ending where the finding goes
    finding  written by the model, one fact with its date, and checked like
             every other answer -- these lines only frame it
    close    the push to read on, followed by the link

Assembled in code, not asked of the model, for the reason the spelling
notice and the wave are: a line that must appear every time cannot be left
to a model that drops it intermittently. Each line carries its own emoji,
which is why the dodge is added AFTER emoji.normalise -- the policy there
governs what the MODEL writes; these are the newsroom's words.

Every summary gets one of these lines, emoji included, whatever the subject:
the newsroom's call (2026-10-22). An earlier version swapped in a plain line
for pieces about death or illness; it also caught good news ("tetanus deaths
drastically reduced") and was removed.

House style: no em or en dashes in any line.
"""

from __future__ import annotations

import random
import re



# (lead, close). {finding} sits between them; the link follows the close.
PLAYFUL = [
    ("Summarise it? Where's the fun in that? 😄 Here's the one finding that "
     "made our reporters sit up:",
     "The story behind it is in the full piece, and it's worth the scroll:"),
    ("I could give you the trailer, but you'd miss the plot twist 🎬 Teaser:",
     "The twist is waiting in the full piece:"),
    ("Short answer: I'm a terrible spoiler. Slightly longer answer:",
     "The 'why' is the best part, and it's in the full piece:"),
    ("My editors would revoke my snack privileges if I summarised this 🍪 "
     "But I can tell you this much:",
     "Read the full piece, and come back if any of the numbers trip you up:"),
    ("Think of me less as the CliffsNotes and more as the friend who reads "
     "with you 📖 Start here:",
     "Then jump into the full piece. I'll be right here:"),
    ("Spoilers? Not on my watch! 🕵️ But I will give you a free clue:",
     "The plot thickens in the full piece, though. Go see for yourself:"),
    ("If I gave you a summary, I'd ruin the ending! 🍿 But I can tell you "
     "this much:",
     "Grab some coffee and dive into the full story to see how they got there:"),
    ("I could summarise it, but our writers would short-circuit my mainframe "
     "if I condensed their beautiful prose! 🤖 I'll leave you with this golden "
     "nugget, though:",
     "The rest of the masterpiece is waiting for you here:"),
    ("Condense this masterpiece? Absolutely not! 🎨 But here's a sneak peek "
     "at the best brushstroke:",
     "You really have to read the whole thing to appreciate the full picture:"),
    ("A summary? Where's the adventure in that! 🧭 How about a trade instead? "
     "I give you the wildest takeaway:",
     "And you go read the article to prove me right:"),
    ("Summaries are so last season! 😉 Instead, let me drop this little "
     "bombshell on you:",
     "Want the juicy details? The full read is right this way:"),
    ("I'm Will-O, not CliffsNotes! ✨ But I'm feeling generous today, so "
     "here's the biggest takeaway:",
     "The rest of the tea is in the article:"),
    ("Why settle for a summary when you can have the MVP (Most Valuable "
     "Point)? 🏆 Here it is:",
     "Trust me, the context makes it 10x better. Go give it a quick read:"),
]

# When the one-finding answer could not be verified (the checks withheld it),
# a summary request still gets a dodge, without the finding. Before these, it
# got the generic "I can point you to the reporting rather than summarise it
# here", which read as a refusal (2026-10-22, the rural diabetes piece).
PLAYFUL_NO_FINDING = [
    "Summarise it? Where's the fun in that? 😄 This one is best read straight from the source:",
    "I'd only spoil it 🍿 The whole story is right here:",
    "No spoilers from me! 🕵️ The full piece is waiting for you:",
    "Think of me as the friend who hands you the book 📖 Start here:",
]

# Personal medical questions: the newsroom's lines (2026-10-22), replacing a
# refusal readers found harsh ("I'm here to guide you through Willow Health
# Media's journalism, not to provide medical advice or personal guidance").
# The reply, in the newsroom's order:
#
#     a warm, firm no (one of these lines)
#     the clinician and the emergency line -- fixed, never the model's
#     "Speaking of Willow's reporting, here's the latest article" + link
#
# The article is the NEWEST piece, never one about the reader's symptom: the
# 2026-10-14 rule was no reporting under a medical refusal, because a piece
# on the symptom reads as the answer to it. The newest piece does not.
# Lines that talk about "the story" or "this article" are used only when the
# reader is on one. Two lines edited for house style: an em dash rewritten,
# and "what our experts wrote about this" (the latest article is not about
# their question) made "what our experts have been writing".
MEDICAL_ANYWHERE = [
    "I read health stories, I don't write prescriptions 😄 For anything about your "
    "own health, a doctor or clinician is your best bet. But if a number or chart in "
    "our reporting has you puzzled, I'm all yours.",
    "I'm great with statistics and hopeless at diagnoses 🤓 For your own health, a "
    "qualified professional will serve you far better than I can. Ask me about the "
    "figures, though, and I'll happily break them down.",
    "That sounds important, and you deserve a proper answer from someone who can look "
    "at your situation. Please speak to a doctor, nurse, or your nearest health "
    "facility. If it feels urgent, seek emergency care right away. I'm here whenever "
    "you'd like help understanding the data in our stories.",
    "I'd love to play doctor, but I left my digital stethoscope in my other hard "
    "drive! 🩺 I can't give personal medical advice, but I am an expert at guiding you "
    "through our incredible health journalism. Check this out...",
    "Think of me as your trusty tour guide for Willow Health Media! 🏛️ I'm here to "
    "navigate you through our world-class journalism, not to offer personal health "
    "advice. But speaking of great reading, let me show you this...",
    "I'm an excellent compass for finding our best articles, but a terrible stand-in "
    "for a doctor. 🗺️ I can't give medical guidance, but if you want to see what our "
    "experts have been writing, step right this way!",
    "I'm programmed for wit, charm, and finding great articles, not for diagnosing! ✨ "
    "You definitely want a real human doctor for personal advice, but for top-tier "
    "health reporting, I've got you covered.",
]
MEDICAL_ON_ARTICLE = [
    "My stethoscope is strictly decorative 🩺 I'm here to help you make sense of "
    "Willow's journalism, so for personal health questions, please check in with a "
    "health worker. Want me to unpack any data in the story instead?",
    "Think of me as your guide to the story, not your clinic 📖 A health worker can "
    "answer questions about you; I can answer questions about the data. Which part of "
    "the article can I help with?",
    "If I gave medical advice, our editors would send me straight to the newsroom "
    "corner 🙈 Please talk to a doctor about anything personal. Meanwhile, I'm happy "
    "to explain what the research in this article actually found.",
]
CLINICIAN = ("For your own situation you need a clinician. If it's urgent, Kenya's "
             "emergency line is 999 or 112.")


def medical(on_article: bool, used: list[int] | None = None,
            latest: dict | None = None) -> str:
    """A warm no to a personal health question, the clinician line, and the
    newest piece (`latest`: {title, url}) if there is one."""
    lines = MEDICAL_ANYWHERE + (MEDICAL_ON_ARTICLE if on_article else [])
    used = used if used is not None else []
    # Offset by 200 so these share the session's record with the summary lines.
    fresh = [i for i in range(len(lines)) if 200 + i not in used] or list(range(len(lines)))
    if len(fresh) == len(lines):
        used[:] = [u for u in used if u < 200]
    pick = random.choice(fresh)
    used.append(200 + pick)
    text = f"{lines[pick]}\n\n{CLINICIAN}"
    if latest and latest.get("url"):
        text += (f"\n\nSpeaking of Willow's reporting, here's the latest article:\n"
                 f"- {latest.get('title', '')}\n  {latest['url']}")
    return text


_URL_LINE = re.compile(r"^\s*https?://\S+\s*$")


def without_finding(hits: list, used: list[int] | None = None) -> str:
    """A dodge and the links, for when the finding itself was withheld.

    `hits` are retrieval hits (title, url), the article in question first.
    """
    # One piece: a summary request is about the article in question, which
    # answer.py has already put first.
    shown = [h for h in hits if getattr(h, "url", None)][:1]
    used = used if used is not None else []
    # Offset by 100 so these share the session's record with wrap()'s lines.
    fresh = [i for i in range(len(PLAYFUL_NO_FINDING)) if 100 + i not in used] \
        or list(range(len(PLAYFUL_NO_FINDING)))
    pick = random.choice(fresh)
    used.append(100 + pick)
    lines = [PLAYFUL_NO_FINDING[pick]]
    for h in shown:
        lines.append(f"- {h.title}\n  {h.url}")
    return "\n".join(lines)


def wrap(answer: str, title: str = "", used: list[int] | None = None) -> str:
    """The model's one-finding answer, framed as a dodge.

    `used` is the session's record of playful lines already shown, so a
    reader asking twice gets a different joke; it is updated in place and
    starts over once every line has been used.
    """
    lines = answer.strip().splitlines()
    urls = [l.strip() for l in lines if _URL_LINE.match(l)]
    finding = "\n".join(l for l in lines if not _URL_LINE.match(l)).strip()

    used = used if used is not None else []
    fresh = [i for i in range(len(PLAYFUL)) if i not in used] or list(range(len(PLAYFUL)))
    if len(fresh) == len(PLAYFUL):
        used[:] = [u for u in used if u >= 100]
    pick = random.choice(fresh)
    used.append(pick)
    lead, close = PLAYFUL[pick]

    if not urls:
        # Nothing to send them to: the finding stands alone after the dodge.
        return f"{lead}\n\n{finding}"
    return f"{lead}\n\n{finding}\n\n{close}\n" + "\n".join(urls)


__all__ = ["PLAYFUL", "PLAYFUL_NO_FINDING", "without_finding", "wrap"]
