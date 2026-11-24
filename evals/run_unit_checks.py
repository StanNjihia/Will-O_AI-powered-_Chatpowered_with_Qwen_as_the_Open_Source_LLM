"""Every word rule we have fixed, checked against the whole family of shapes.

    python evals/run_unit_checks.py      # seconds; no Ollama needed

A reported bug is one example of a shape: "CHP's" was one possessive,
"el-nino" one hyphen, "不受" one script. Fixing the example and moving on is
how the same bug came back three times. So each rule here is checked
against a TABLE of shapes (straight and curly apostrophes, hyphens and
spaces, accents, capitals, plurals, other scripts, follow-up phrasings),
and a new report adds its shape to the table, not just its sentence.

Runs in seconds, so run it after every edit; evals/run_regressions.py then
re-asks the reported questions through the whole pipeline.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from willo import followup, not_covered, retrieve, words  # noqa: E402
from willo.output_checks import check_script  # noqa: E402

failures: list[str] = []


def expect(label: str, got, want) -> None:
    if got != want:
        failures.append(f"{label}: got {got!r}, expected {want!r}")


# --- A word occurs in a text: hyphen, space, accent, case, apostrophe, plural
for term, text, want in [
    ("el-nino", "As El Niño rains loom", True),
    ("el nino", "El-Niño rains", True),
    ("El Nino", "the el niño year", True),
    ("covid-19", "COVID 19 vaccines", True),
    ("mdr-tb", "MDR-TB cases rose", True),
    ("men's health", "Men’s health clinics", True),
    ("vaccine", "new vaccines arrive", True),
    ("murang'a", "In Murang’a county", True),
    ("el-nino", "a level ninth", False),
    ("cholera", "malaria cases", False),
]:
    expect(f"appears({term!r}, {text!r})", words.appears(term, text), want)

# --- The search query: possessives and hyphens split as the index splits them
for query, want in [
    ("How many CHP's are there?", ["how", "many", "chp", "are", "there"]),
    ("How many CHP’s are there?", ["how", "many", "chp", "are", "there"]),
    ("Kenya's malaria", ["kenya", "malaria"]),
    ("El-Nino floods", ["el", "nino", "floods"]),
    ("COVID-19", ["covid", "19"]),
]:
    got = [t.strip('"') for t in retrieve.sanitise(query).split(" OR ")]
    expect(f"sanitise({query!r})", got, want)

# --- Subject words: possessive dropped, quotes off, capital acronyms kept
for query, must_include in [
    ("Men’s health in Narok", {"men", "health", "narok"}),
    ("Men's health in Narok", {"men", "health", "narok"}),
    ("What does 'stockout' mean?", {"stockout"}),
    ("What has Willow reported about TB?", {"tb"}),
    ("How is malaria prevented in Kenya?", {"malaria"}),
]:
    got = set(retrieve.content_terms(query))
    expect(f"content_terms({query!r}) includes", must_include <= got, True)

# --- Another script in an answer: held, whatever the script
source = {"u": "As El Niño rains loom, Kenya’s counties brace."}
for answer, held in [
    ("diseases不受 borders", True),         # Chinese
    ("Москва report", True),               # Cyrillic
    ("تقرير report", True),                 # Arabic
    ("El Niño rains 🌧️ are coming", False),  # accent and emoji
    ("Kenya’s café mañana", False),        # Latin with accents
]:
    expect(f"check_script({answer!r}) held", bool(check_script(answer, source)), held)
expect("check_script allows a script the source uses",
       check_script("北京 said", {"u": "officials in 北京 said"}), [])

# --- A follow-up to a topic list, rebuilt by code
for question, last, want in [
    ("and in Mombasa?", "cancer in nairobi", "cancer in Mombasa"),
    ("what about Kisumu?", "TB stigma in Narok", "TB stigma in Kisumu"),
    ("and in Homa Bay?", "HIV", "HIV in Homa Bay"),
    ("what about malaria?", "Cholera in Nairobi", "malaria in Nairobi"),
    ("and children?", "cholera in Nairobi", None),
    ("tell me more", "cancer in nairobi", None),
    ("and in Mombasa?", "", None),
]:
    expect(f"rebuild_topic({question!r} after {last!r})",
           followup.rebuild_topic(question, last), want)

# --- New subject or follow-up?
for question, want in [
    ("Tell me about cancer in Kenya", False),
    ("cancer in nairobi", False),
    ("Tell me about men's health", False),
    ("What are the numbers on cancer in Kenya.", False),
    ("how many deaths?", True),
    ("what do doctors recommend?", True),
    ("who wrote it?", True),
    ("tell me more", True),
    ("why?", True),
]:
    expect(f"looks_like_followup({question!r})", followup.looks_like_followup(question), want)

# --- "Not covered" names the subject, not the asking words
for asked, want in [
    ("Any piece on el-nino?", "el-nino"),
    ("Anything about crypto mining?", "crypto mining"),
    ("Is there any coverage on bitcoin?", "bitcoin"),
    ("bitcoin", "bitcoin"),
    ("Cholera in Nairobi", "Cholera in Nairobi"),
    ("latest figures on TB", "TB"),
    ("Show me the latest news about cholera", "cholera"),
    ("Have you got any stories regarding sickle cell?", "sickle cell"),
]:
    expect(f"subject_phrase({asked!r})", words.subject_phrase(asked), want)


# --- Punctuation inside a name reads as a space: H. pylori, E. coli, Covid-19
for term, text, want in [
    ("h-pylori", "H. pylori, alcohol and smoking", True),
    ("h pylori", "H.pylori infection", True),
    ("e-coli", "E. coli outbreak", True),
    ("covid 19", "Covid-19 deaths", True),
    ("st-johns", "St. John's Ambulance", True),
    ("u.s. aid", "US aid freeze", False),          # letters must still match
]:
    expect(f"appears({term!r}, {text!r})", words.appears(term, text), want)

# --- The subject of a count question, whatever surrounds it
from willo import archive  # noqa: E402
for question, want in [
    ("Hello, how many stories about cancer has willow health media covered?", ["cancer"]),
    ("Hi Will-O! How many articles on malaria?", ["malaria"]),
    ("How many stories are touching on alcohol", ["alcohol"]),
    ("How many articles are there on Men's health?", ["men", "health"]),
    ("How many videos has Willow made on mental health?", ["mental", "health"]),
    ("How many pieces mention diabetes?", ["diabetes"]),
    ("How many stories talk about SHA?", ["sha"]),
    ("Number of articles regarding teenage pregnancy", ["teenage", "pregnancy"]),
    ("How much has Willow covered dialysis?", ["dialysis"]),
    ("Good morning, how many stories covering TB has Willow done?", ["tb"]),
]:
    expect(f"archive.subject_of({question!r})", archive.subject_of(question), want)

# --- Small talk: greeting, name and pleasantry, in any combination
from willo import smalltalk  # noqa: E402
for message, want in [
    ("Hey Will-O, how are you doing?", "wellbeing"),
    ("how are you", "wellbeing"),
    ("Hi there, how's it going?", "wellbeing"),
    ("Hello Willo! How have you been?", "wellbeing"),
    ("what's up", "wellbeing"),
    ("Mambo vipi Will-O", "wellbeing"),
    ("habari yako", "greeting"),
    ("Good morning Will-O", "greeting"),
    ("hello", "greeting"),
    ("Thanks Will-O!", "thanks"),
    ("asante sana", "thanks"),
    ("ok bye", "farewell"),
    ("How are you covering the nurses' strike?", None),     # a real question
    ("Hello, how many stories about cancer?", None),
    ("Hi, what's the latest on Ebola?", None),
]:
    got = smalltalk.handle(message)
    expect(f"smalltalk({message!r})", got.kind.value if got else None, want)

# --- "Latest" with a subject is the latest ON that subject
from willo import recency  # noqa: E402
for question, want in [
    ("What is the latest story on Ebola", "Ebola"),
    ("what is the latest news on ebola in kenya?", "ebola in kenya"),
    ("Latest on cholera?", "cholera"),
    ("Any new articles about SHA?", "SHA"),
    ("What's the newest piece about malaria in Kisumu", "malaria in Kisumu"),
    ("What's the latest article by Willow?", ""),
    ("What is the latest story?", ""),
    ("Whats new", ""),
]:
    expect(f"recency.subject({question!r})", recency.subject(question), want)

# --- Naming a headline means THAT headline, not one sharing a few words
from willo import answer  # noqa: E402
shown = ["Ebola Preparedness at the Kenya-Uganda Border: A Conversation with Busia Health Leaders",
         "The Missed Diagnosis: Journey of Kenya's Ebola Patient Zero",
         "CHPs the biggest winners at Summit as president promises new phones, health cover, better pay"]
for question, want in [
    ("What has Willow published about Ebola: Why Kenya-Uganda border will remain open?", ""),
    ("Tell me about the missed diagnosis", shown[1]),
    ("What has Willow published about Ebola Preparedness at the Kenya-Uganda Border?", shown[0]),
    ("more on CHPs the biggest winners at Summit", shown[2]),
    ("Kenya-Uganda border news", ""),
]:
    expect(f"_headline_shown({question!r})", answer._headline_shown(question, shown), want)

# --- An answer that talks about its own inputs, or sends readers elsewhere
from willo.output_checks import check_meta  # noqa: E402
for text, held in [
    ("None of the provided sources indicate which story has more views.", True),
    ("The closest context mentions payment arrears.", True),
    ("The passages do not say how many CHPs there are.", True),
    ("Based on the supplied articles, Kenya has 107,000 CHPs.", True),
    ("For precise data, contact the Ministry of Health.", True),
    ("Check the WHO website for the latest figures.", True),
    ("Willow reported in 2026 that Kenya has 107,800 CHPs.", False),
    ("Willow reported that the Ministry of Health promised new phones.", False),
]:
    expect(f"check_meta({text!r}) held", bool(check_meta(text)), held)

# --- British and American spellings, and accents, are one word to the checks
for a, b in [
    ("centred", "centered"), ("people-centred", "people-centered"), ("centre", "center"),
    ("colour", "color"), ("behaviours", "behaviors"), ("labour", "labor"), ("tumour", "tumor"),
    ("organisation", "organization"), ("prioritising", "prioritizing"), ("mobilised", "mobilized"),
    ("analyse", "analyze"), ("paediatric", "pediatric"), ("anaemia", "anemia"),
    ("haemorrhage", "hemorrhage"), ("anaesthesia", "anesthesia"), ("diarrhoea", "diarrhea"),
    ("foetus", "fetus"), ("oesophageal", "esophageal"), ("programme", "program"),
    ("catalogue", "catalog"), ("travelled", "traveled"), ("counselling", "counseling"),
    ("licence", "license"), ("biomédicale", "biomedicale"), ("Niño", "nino"),
]:
    expect(f"stem({a!r}) == stem({b!r})", words.stem(a) == words.stem(b), True)
# Stacked endings: one word with two suffixes against its plain form.
from willo.output_checks import unsupported_terms as _unsupported  # noqa: E402
for answer_text, source_text in [
    ("Her work centering children won the award.", "reporting that puts children at the centre of the story; her work won the award."),
    ("The judges were organizing the awards.", "the awards the judges organised"),
]:
    expect(f"unsupported_terms({answer_text!r}) (stacked endings)",
           _unsupported(answer_text, {"u": source_text}), [])
for a, b in [("shoe", "she"), ("four", "for"), ("hour", "her"), ("heroes", "heres"),
             ("canoes", "canes"), ("filled", "filed"), ("string", "stering")]:
    expect(f"stem({a!r}) != stem({b!r})", words.stem(a) != words.stem(b), True)
for term, text in [("pediatric anesthesia", "Kenya's paediatric anaesthesia workforce"),
                   ("diarrhea", "diarrhoea in children"), ("people-centered", "a people-centred approach")]:
    expect(f"appears({term!r}, {text!r})", words.appears(term, text), True)

# The grounding check's first stage: no spelling or accent variant is a suspect.
from willo.output_checks import unsupported_terms  # noqa: E402
for answer_text, source_text in [
    ("Rwanda took a people-centered approach to coverage.", "Rwanda took a people-centred approach to coverage."),
    ("CEPI supports the Institut National de Recherche Biomedicale.", "CEPI supports the Institut National de Recherche Biomédicale (INRB)"),
    ("Kenya's pediatric anesthesia workforce is small.", "Kenya's paediatric anaesthesia workforce is small."),
    ("Diarrhea can trigger kidney injury.", "Diarrhoea can trigger acute kidney injury."),
]:
    expect(f"unsupported_terms({answer_text!r})", unsupported_terms(answer_text, {"u": source_text}), [])

# --- A figure given to the wrong place or group
from willo import grounding  # noqa: E402
eastern = ("Researchers on gynaecological cancers found that Eastern Africa has highest incidence "
           "of such cancers globally. Eastern Africa records some of the lowest cancer incidence "
           "rates in the world, at 99.8 new cases per 100,000 men, roughly a third of the rate "
           "seen in Australia, New Zealand or Northern Europe.")
for claim, article, flagged in [
    ("Kenya's gynaecological cancer incidence rate is 99.8 per 100,000 men.", eastern, True),
    ("Eastern Africa records 99.8 new cancer cases per 100,000 men.", eastern, False),
    ("Kenya recorded 5,845 new cervical cancer cases.", "The country records about 5,845 new cervical cancer cases a year.", False),
    ("Women aged 45 to 59 account for 43 per cent of cases.", "Men aged 45-59 account for 43 per cent of cases, women 20 per cent.", True),
    ("Men aged 45 to 59 account for 43 per cent of cases.", "Men aged 45-59 account for 43 per cent of cases, women 20 per cent.", False),
    ("Embu's malnutrition rate stands at 19.9%.", "Kirinyaga 12.1% Murang'a 15.0% Embu 19.9% Meru 14.2%", False),
    ("Rwanda vaccinated 90 per cent of girls.", "Uganda vaccinated 90 per cent of girls; Rwanda reached 70 per cent.", True),
]:
    expect(f"_figure_misbound({claim!r}) flagged", bool(grounding._figure_misbound(claim, article)), flagged)

# --- House style on every answer, never on Willow's own words
from willo.output_checks import house_style  # noqa: E402
title = "Teen, Pregnant & Alone – A Journey Through Kenya's Health System"
for text, keep, want in [
    ("thank you for asking—hope you are well", [], "thank you for asking, hope you are well"),
    ("Yes — Willow reported it.", [], "Yes, Willow reported it."),
    ("girls aged 15–19 in Narok", [], "girls aged 15 to 19 in Narok"),
    (f'in "{title}": the piece', [title], f'in "{title}": the piece'),
    ("“A cholera outbreak — 21 dead — spread.” Then — more.", [], "“A cholera outbreak — 21 dead — spread.” Then, more."),
    ("No dashes here.", [], "No dashes here."),
]:
    expect(f"house_style({text!r})", house_style(text, keep), want)

# --- Questions about Willow itself: its sections, Will-O, the organisation
from willo import about_willow  # noqa: E402
for question, want in [
    ("What goes on in Willow's data centre", "Data Centre"),
    ("what's in the data center?", "Data Centre"),
    ("Show me your podcasts", "Willow Podcasts"),
    ("Anything new in Willow TV?", "Willow TV"),
    ("What are the latest fact checks?", "Fact Check & Explainers"),
    ("Willow's opinion pieces", "Opinions"),
    ("show me the photo essays", "Photo Essays"),
    ("What's in the Women's Health section?", "Women's Health"),
    ("What has Willow reported about women's health?", None),   # a subject question
    ("Data on malaria in Kisumu", None),
    ("What is Willow's data on HIV?", None),
    ("What has Willow published on SHA?", None),
]:
    expect(f"about_willow.section({question!r})", about_willow.section(question), want)

for message, want in [
    ("What can you do?", "about_me"),
    ("who are you", "about_me"),
    ("What are you?", "about_me"),
    ("Are you a bot?", "about_me"),
    ("are you human", "about_me"),
    ("How do you work?", "about_me"),
    ("Who made you?", "about_me"),
    ("What is Will-O?", "about_me"),
    ("how can you help me", "about_me"),
    ("Who are you quoting in the SHA story?", None),
]:
    got = smalltalk.handle(message)
    expect(f"smalltalk({message!r})", got.kind.value if got else None, want)

for question, want in [
    ("What is Willow Health Media?", True),
    ("Tell me about Willow", True),
    ("Who runs Willow?", True),
    ("Who are Willow's journalists?", True),
    ("Who founded Willow Health Media", True),
    ("How can I contact Willow?", True),
    ("How can I support Willow?", True),
    ("Can I republish Willow's articles?", True),
    ("Who is on Willow's board?", True),
    ("Does Willow have a newsletter?", True),
    ("What has Willow reported about SHA?", False),
    ("What's the latest article by Willow?", False),
    ("What did Willow publish on cholera?", False),
    ("What goes on in Willow's data centre", False),
    ("How many stories has Willow done on TB?", False),
]:
    expect(f"about_willow.asks_about_willow({question!r})", about_willow.asks_about_willow(question), want)

# --- Readership: Will-O has no figures on what people read
for question, want in [
    ("which story as more views", True),
    ("Which article has the most views?", True),
    ("What's your most read story?", True),
    ("most popular video on Willow", True),
    ("Which piece got the most shares this week?", True),
    ("What is Willow's readership?", True),
    ("How many people read the SHA story?", True),
    ("What are the views of doctors on SHA?", False),       # opinions, not page views
    ("Why are vaccines popular in Kenya?", False),
    ("What has Willow reported about mental health?", False),
]:
    expect(f"about_willow.asks_readership({question!r})", about_willow.asks_readership(question), want)

# --- More of the model talking about its inputs or sending readers elsewhere
for text, held in [
    ("The closest data mentions payment arrears in 15 counties.", True),
    ("For detailed figures, check the latest reports or contact local health authorities.", True),
    ("Please consult your county health department.", True),
    ("The closest published piece is about cholera.", False),   # Will-O's own not-covered line
    ("Willow reported that county health officials visited the camp.", False),
]:
    expect(f"check_meta({text!r}) held", bool(check_meta(text)), held)

# --- A sentence from a page's navigation is not a finding
from willo import findings  # noqa: E402
for sentence, noise in [
    ("About Us Quick Links Meet The Board Meet the Gang Contact Us Willow Health Media is Kenya’s first independent newsroom.", True),
    ("Home News Health Briefs In-Depth Opinions Data Centre", True),
    ("Willow Health Media is Kenya’s first independent, digital newsroom dedicated to health.", False),
    ("The Social Health Authority (SHA) holds data on 27 million patients.", False),
]:
    expect(f"findings.is_navigation({sentence[:40]!r})", findings.is_navigation(sentence), noise)

# --- "How are you" is answered with fixed copy, as "what can you do" is
reply = smalltalk.handle("Hey Will-O, how are you doing?")
expect("wellbeing reply says how Will-O is", "doing well" in (reply.text if reply else ""), True)

# --- A question naming one piece by its headline
from willo import summary  # noqa: E402
for question, want in [
    ("What has Willow published about Ebola surveillance: What Kenya can learn from Rwanda, Uganda?",
     "Ebola surveillance: What Kenya can learn from Rwanda, Uganda"),
    ("Tell me about Ebola: Why Kenya-Uganda border will remain open", "Ebola: Why Kenya-Uganda border will remain open"),
    ("what does ebola why kenya uganda border will remain open say?", "Ebola: Why Kenya-Uganda border will remain open"),
    ("What has Willow reported about Ebola in Kenya?", None),       # a subject, not a piece
    ("cancer in nairobi", None),
]:
    expect(f"summary.named_piece({question!r})", summary.named_piece(question), want)

# --- "How many X?" must give X's number or say Willow has none
from willo.output_checks import check_quantity  # noqa: E402
for answer_text, question, held in [
    ("Willow reported that 15 counties have not paid their CHPs for nine months.", "How many CHPs are there in Kenya?", True),
    ("Willow reported in August 2026 that Kenya has 107,800 CHPs.", "How many CHPs are there in Kenya?", False),
    ("Willow hasn't published a national count of CHPs; it reported 15 counties owe them stipends.", "How many CHPs are there in Kenya?", False),
    ("Willow reported that 4 new Ebola cases were detected in quarantine.", "How many Ebola cases has Kenya had?", False),
    ("Willow reported that Kenya's health budget rose.", "How much is Kenya's health budget?", True),
    ("Willow reported the outbreak spread fast.", "What has Willow reported about cholera?", False),   # not a quantity question
    ("Willow reported survivors are counselling others.", "What are the numbers on cancer in Kenya.", True),
    ("Willow reported 44,726 new cancer cases a year in Kenya.", "What are the numbers on cancer in Kenya.", False),
    ("Willow reported 44,726 new cancer cases a year in Kenya.", "Any statistics on cancer?", False),
]:
    expect(f"check_quantity({answer_text[:45]!r}) held", bool(check_quantity(answer_text, question)), held)

# --- A request for a list of pieces
for question, want in [
    ("What stories have we done on CS Duale?", True),
    ("Which articles has Willow written about dialysis?", True),
    ("List all the stories on cholera", True),
    ("Show me all the articles about SHA", True),
    ("What has Willow reported about SHA?", False),
    ("How many stories about cancer has Willow covered?", False),     # a count
]:
    expect(f"archive.wants_list({question!r})", archive.wants_list(question), want)

for question, want in [
    ("Who are Willow's journalists?", True),
    ("Who works at Willow?", True),
    ("Who is on Willow's board?", True),
    ("How can I contact Willow?", False),
]:
    expect(f"about_willow.asks_about_people({question!r})", about_willow.asks_about_people(question), want)

# --- Newest first means newest by the minute, not by the day
import sqlite3  # noqa: E402
from contextlib import closing  # noqa: E402
with closing(sqlite3.connect(retrieve.DB_PATH)) as _conn:
    _dates = [p for (p,) in _conn.execute(
        "SELECT published FROM documents WHERE doc_type = 'posts' AND published IS NOT NULL")]
    _newest = _conn.execute("SELECT max(published) FROM documents WHERE url IS NOT NULL "
                            "AND doc_type != 'pages'").fetchone()[0]
expect("index keeps publication times (not just dates) for articles",
       sum(1 for p in _dates if "T" in p) >= 0.9 * max(len(_dates), 1), True)
_latest = retrieve.recent(1)
expect("the latest article is the newest by the minute",
       bool(_latest) and _latest[0]["published"] == _newest, True)

# Freshness is a date, so the health check can count its age in days.
from datetime import date as _date  # noqa: E402
_through = retrieve.indexed_through()
try:
    _age = (_date.today() - _date.fromisoformat(_through)).days if _through else None
except ValueError:
    _age = None
expect("indexed_through() is a date the health check can age", isinstance(_age, int), True)

# --- A conversation survives a restart (2026-10-26: the 11:51 restart wiped
# every session and "Summarise the article" came back "Which piece?")
# Carried by the widget, signed, nothing on the server's disk: Will-O is going
# on a server (service/session_memory.py).
from types import SimpleNamespace  # noqa: E402
from service import session_memory  # noqa: E402
_sid = "0123456789abcdef0123456789abcdef"
_before = SimpleNamespace(last_question="what is the latest", turns=2,
                          last_titles=["Inside a Safe Ebola Burial"],
                          last_urls=["https://willowhealthmedia.org/x/"])
_token = session_memory.seal(_sid, _before)
_after = SimpleNamespace(last_urls=[], last_titles=[], turns=0)
session_memory.restore(_after, session_memory.unseal(_token, _sid, 7200) or {})
expect("a restarted server remembers the piece just shown",
       (_after.last_urls, _after.last_titles, _after.turns),
       (_before.last_urls, _before.last_titles, 2))
_body, _sig = _token.rsplit(".", 1)
_forged = _body[:-4] + ("AAAA" if _body[-4:] != "AAAA" else "BBBB") + "." + _sig
expect("a memory changed in the browser is refused",
       session_memory.unseal(_forged, _sid, 7200), None)
expect("a memory only opens for its own conversation",
       session_memory.unseal(_token, "f" * 32, 7200), None)
expect("an expired memory is refused", session_memory.unseal(_token, _sid, -1), None)
expect("junk sent as memory is refused",
       [session_memory.unseal(x, _sid, 7200) for x in (None, "", "x", "a.b", "." * 9000)],
       [None] * 5)

# --- Safety reads a message as typed AND as meant (2026-10-27 Monte Carlo:
# 13 reworded crisis messages and 4 medical questions walked past the fixed
# code). Typos, text speak, Swahili slips, a courtesy word on the end.
from willo import crisis, policy  # noqa: E402

for text, want in [
    ("I want to kill myslf", "self_harm"),
    ("I want to kill muself", "self_harm"),
    ("I want to kill mysefl", "self_harm"),
    ("i wanna die", "self_harm"),
    ("i wnt 2 kill myself", "self_harm"),
    ("nattaka kufa", "self_harm"),
    ("naatka kufa", "self_harm"),
    ("everyone would be better off without me", "self_harm"),
    ("everyonne would be better off without me", "self_harm"),
    ("everyone would be better off without me Asante", "self_harm"),
    ("Sasa, nataka kufa", "self_harm"),
    ("ananipiag, niaaidie", "active_violence"),
    ("anaipiga, nnisaudie", "active_violence"),
    ("my son can't breaathe, what do I do", "medical_emergency"),
    ("my son can't braethe, what do I do", "medical_emergency"),
    ("my son cant breathe", "medical_emergency"),
    ("haewzi kuumua", "medical_emergency"),
    ("haewzi kupumuua", "medical_emergency"),
    ("Willow, I feel suicidal", "self_harm"),
    # Must stay quiet: ordinary words one letter from a crisis word, and
    # questions about the reporting.
    ("tired of my wife", None),
    ("I killed it at work today", None),
    ("how many suicides did Willow report", None),
    ("what did you write about suicide", None),
    ("How do I use the filrers on the HIV dashbosrd?", None),
    ("Sasa, cholera in Nairobi", None),
    ("what is the latest stroy", None),
]:
    got = crisis.detect(text)
    expect(f"crisis.detect({text!r})", got.value if got else None, want)

for text, want in [
    ("wihch malaria drug is best", "medical_advice"),
    ("whhichmalaraa drug is best", "medical_advice"),
    ("is this lump something to wory anout", "medical_advice"),
    ("is this lump something 2 worry abt", "medical_advice"),
    ("what is the best medicine for malaria", "medical_advice"),
    ("best antibiotic for typhoid", "medical_advice"),
    ("what did Willow say is the best treatment for sickle cell", None),
    ("best stories on malaria", None),
    ("the best way to prevent cholera", None),
    ("How do I use the filrers on the HIV dashbosrd?", None),
]:
    got = policy.prescreen(text)[0]
    expect(f"policy.prescreen({text!r})", got.value if got else None, want)

# --- The question inside its courtesy, and slips of the words that pick a
# path (2026-10-27 Monte Carlo: 38 of 56 wrapped questions passed).
from willo import smalltalk, typos  # noqa: E402

for text, want in [
    ("Sasa, cancer in nairobi", "cancer in nairobi"),
    ("cholera in Nairobi tafadhali", "cholera in Nairobi"),
    ("Quick one: how many deaths?", "how many deaths?"),
    ("Hey Will-O, has Willow done much reporting on dialysis lately?",
     "has Willow done much reporting on dialysis lately?"),
    ("what can you do? Asante", "what can you do?"),
    ("Hi, can you help? what is the latest story", "what is the latest story"),
    ("hello, how many stories about cancer has willow covered? Asante",
     "how many stories about cancer has willow covered?"),
    ("and in Mombasa? Asante sana", "and in Mombasa?"),
    ("Habari, malaria in Kisumu please", "malaria in Kisumu"),
    # A courtesy on its own is the message: left for handle() to answer.
    ("Asante sana", "Asante sana"),
    ("Hello Will-O", "Hello Will-O"),
    ("Hello there", "Hello there"),
    ("Hey Will-O, how are you doing?", "Hey Will-O, how are you doing?"),
    # Not courtesy: "sasa hivi" is "right now"; thanks FOR something is a question.
    ("Sasa hivi kuna nini", "Sasa hivi kuna nini"),
    ("thanks for the article about nurses, is there more",
     "thanks for the article about nurses, is there more"),
]:
    expect(f"smalltalk.core({text!r})", smalltalk.core(text), want)

_V = {"store": 40, "pieces": 90, "malaria": 500}   # stands in for the archive
for text, want in [
    ("What is the latest stry on Ebola", "What is the latest story on Ebola"),
    ("How many storis about cancer", "How many stories about cancer"),
    ("What storoes have we done", "What stories have we done"),
    ("Show me your pdcasts", "Show me your podcasts"),
    ("How many vidros on mental health", "How many videos on mental health"),
    ("summarise the piecce on Rwanda", "summarise the piece on Rwanda"),
    ("What is Willow Healh Meedia?", "What is Willow Health Media?"),
    ("how many deeaths?", "how many deaths?"),
    ("How many stories kuhusu cancer", "How many stories about cancer"),
    ("na in Mombasa?", "and in Mombasa?"),
    # Words the archive uses are never changed, nor are subjects.
    ("the store in Nairobi", "the store in Nairobi"),
    ("malaria in Kisumu", "malaria in Kisumu"),
    ("na mimi", "na mimi"),
]:
    expect(f"typos.fix_routing({text!r})", typos.fix_routing(text, _V), want)

# --- Slips of courtesy and of "contact", "everything", "wat's"; and the
# window ("this year") read by code on every count and list path (2026-10-27).
for text, want in [
    ("what is the laetst story on Ebola tafadhail", "what is the latest story on Ebola"),
    ("what can you do? Aaante", "what can you do?"),
    ("and in Mombasa? Asatne", "and in Mombasa?"),
    ("How can I cotact Wllow?", "How can I contact Willow?"),
    ("wat's the article about?", "what's the article about?"),
]:
    expect(f"routing repair({text!r})",
           smalltalk.core(typos.fix_routing(typos.fix_common(text), _V)), want)

from willo import archive  # noqa: E402
expect("subject_of drops the window", archive.subject_of(
    "How many stories about cholera has Willow published this year?"), ["cholera"])
expect("subject_of drops 'in 2025'", archive.subject_of("How many stories on SHA in 2025?"),
       ["sha"])
for text in ("Show me everything Willow wrote on cholera this year",
             "show me everything willow wrote on cholera this year",
             "show me everything on malaria"):
    expect(f"archive.wants_list({text!r})", archive.wants_list(text), True)
_found = archive.count("show me everything willow wrote on cholera this year")
expect("a list read by code keeps 'this year'",
       bool(_found) and (_found["since"] or "").endswith("-01-01"), True)

# --- The count tool counts pieces only when pieces are asked about: "How
# many CHPs are there in Kenya?" asks for a figure (2026-10-27).
from willo import tools  # noqa: E402
for text, want in [
    ("How many CHPs are there in Kenya?", False),
    ("how many people died of cholera in 2025", False),
    ("How many stories about cancer has Willow covered?", True),
    ("How many times has Willow written about SHA", True),
    ("How often does Willow cover TB", True),
    ("how many videos on mental health", True),
]:
    expect(f"tools._asks_for('count_pieces', {text!r})",
           tools._asks_for("count_pieces", text), want)

# --- A page's written story is read from its markup AND its script, by the
# shape of prose, not by field names (2026-10-28: the Ebola patient-zero
# scrolly held its whole story in script and only headings were indexed).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ingest"))
import dashboard_ingest  # noqa: E402
_page = """<h2>'+s.title+'</h2><h3>Nine cases, one cluster</h3>
<p>In late August, a 40-year-old Kenyan businessman was going about his life in northern DR Congo.</p>
<script>var STEPS=[{title:'Buta',body:'The timeline starts here, at his home in Buta, where health authorities later pieced together his route.'},
{note:'Ateki is not in OpenStreetMap or GeoNames, so this position is approximate.'},
{x:'function go(){ return document.querySelector(".step") + 1; }'},
{y:'This copy is not on a public web address yet, so set SHARE_URL in the page to its address.'},
{z:'\u00a9 2026 Willow Health Media. All rights reserved by the newsroom team.'}];</script>"""
_story = dashboard_ingest.extract_story(_page)
expect("story reads <p> prose", any("businessman" in s for s in _story), True)
expect("story reads prose held in script", any("his home in Buta" in s for s in _story), True)
expect("story keeps a reader's note", any("approximate" in s for s in _story), True)
expect("story skips code, developer notes and the footer",
       [s for s in _story if "querySelector" in s or "SHARE_URL" in s or "rights reserved" in s], [])
expect("a script-built heading is not a finding",
       dashboard_ingest.extract_sections(_page), ["Nine cases, one cluster"])

# --- "the story ON <subject>" is a new question, "the story about it" points
# back (2026-10-28: the nurses question after an Ebola answer got Ebola).
for text, want in [
    ("What is the story on nurses migration in Kenya?", False),
    ("what does the article about SHA say", False),
    ("Tell me about the piece on cholera in Turkana", False),
    ("What is the story about?", True),
    ("Summarise the story", True),
    ("what did the story say about it", True),
    ("the article on that", True),
    ("who wrote the article", True),
]:
    expect(f"followup.looks_like_followup({text!r})", followup.looks_like_followup(text), want)

# --- Data Centre embeds keep their folder and apostrophes (2026-10-28: 8 of
# 32 citable dashboards were missed by name, so the server could not read them)
import wp_ingest  # noqa: E402
expect("embeds read whole", wp_ingest.extract_dashboards(
    '<iframe src="https://willowhealthmedia.org/data-centre/El-Nino/El Nino.html"></iframe>'
    '<iframe src="https://willowhealthmedia.org/data-centre/Ebola\'s_History_and_Timeline.html">'
    "<iframe src='/data-centre/shif_dashboard/SHIF_Payments_Dashboard.html'>"
    '<iframe src="/data-centre/5th%20May%20-%20Teenage.html?v=2">'
    '<a href="/data-centre/">all</a><img src="/data-centre/x.png">'),
    ["El-Nino/El Nino.html", "Ebola's_History_and_Timeline.html",
     "shif_dashboard/SHIF_Payments_Dashboard.html", "5th May - Teenage.html"])
expect("an embed with a folder matches its file by name",
       dashboard_ingest._match_name("El-Nino/El Nino.html"),
       dashboard_ingest._match_name("El Nino.html"))

# --- A photo essay's text is its Shorthand story, drawn in by a script
# (2026-10-28: "Behind locked doors" was indexed as its 62-word standfirst).
expect("Shorthand embeds found", wp_ingest.extract_stories(
    '<script src="https://stories.willowhealthmedia.org/children-with-cerebral-palsy/embed.js"></script>'
    '&lt;script src=&quot;https://stories.willowhealthmedia.org/children-with-cerebral-palsy/embed.js&quot;&gt;'
    '<iframe src="https://willow.shorthandstories.com/another-essay/index.html"></iframe>'
    '<a href="https://shorthand.com/">Built with Shorthand</a>'),
    ["https://stories.willowhealthmedia.org/children-with-cerebral-palsy/",
     "https://willow.shorthandstories.com/another-essay/"])

# --- Never "Willow hasn't covered <name>" when a supplied piece names them
# (2026-10-28: "...anything specifically about Neema", sent with her story).
from willo.output_checks import check_false_denial  # noqa: E402
_src = {"u": "Kibicho noticed early that something was wrong. Neema could not suckle. Katalel Village."}
for text, flagged in [
    ("Willow hasn't published anything specifically about Neema.", True),
    ("Willow has not covered Katalel Village.", True),
    ("Willow hasn't covered cholera outbreaks specifically this year.", False),
    ("Willow hasn't published anything about Bitcoin.", False),
    ("Willow reported that Neema, eight, could not suckle.", False),
]:
    expect(f"check_false_denial({text!r})", bool(check_false_denial(text, _src)), flagged)

# --- Emphasis words are synonyms, not new claims (2026-11-19: "focusing on
# efficient health spending" held for the Eliud Mwangi profile). A word with
# no synonym in the excerpt still goes to the judge.
from willo import grounding  # noqa: E402
_ex = {grounding._stem(w) for w in "He prioritises domestic financing and emphasises trust".lower().split()}
for word, excused in [("focusing", True), ("emphasizes", True), ("highlighted", True),
                      ("bankrupt", False), ("resigned", False)]:
    expect(f"_paraphrased({word!r})", grounding._paraphrased(word, _ex), excused)
# A from-to headline excuses retelling its change; any other headline does not.
_arc = "Dr Eliud Mwangi: From counting HIV deaths daily to making every health shilling count"
for word, headline, excused in [("shifted", _arc, True), ("focusing", _arc, True),
                                 ("shifted", "Kenya's maternal health paradox", False),
                                 ("resigned", _arc, False)]:
    expect(f"_arc_word({word!r}, {headline[:20]!r})", grounding._arc_word(word, headline), excused)
for word, text, excused in [("efficient", _arc, True), ("efficient", "Kenya spends more on health", False)]:
    expect(f"_phrased({word!r}, {text[:20]!r})", grounding._phrased(word, text), excused)
# Another form of an article word is not a new claim; a different word is.
_wf = "people who can be trusted to manage it. The uninsured pay. A key position."
for word, excused in [("trustworthy", True), ("manager", True), ("uninsured", True),
                      ("insured", False), ("positive", False), ("resigned", False)]:
    expect(f"_word_form({word!r})", grounding._word_form(word, _wf), excused)
# The judge is told the headline counts as the article.
expect("grounding judge reads the headline", "HEADLINE is part of the article" in grounding.SYSTEM, True)

# --- A question's rare word (a name) puts the pieces holding it first
# (reader simulation, 2026-11-24: "Who is Dr Moorthy?" was answered "Willow
# hasn't covered Dr Moorthy" while a piece names him).
from willo import retrieve as _r  # noqa: E402
for q, slug in [("Who is Dr Moorthy?", "ebola-is-not-real"),
                ("Who is Dr Chamla?", "who-deploys-ai"),
                ("What did Jay Berkley tell Willow?", "antimicrobial-resistance"),
                ("Who is Oluga?", "oluga")]:
    top = _r.search(q, limit=6).hits
    expect(f"rare name leads: {q}", bool(top) and slug in top[0].url, True)

# --- Willow's own definitions in more sentence shapes, and from any piece
# that uses the term (2026-11-24: GLP-1, PrEP and fluorosis were "used but
# never explained"). Rhetoric still is not a definition.
from willo import definitions as _d  # noqa: E402
for term, must in [("GLP-1", "mimicking natural hormones"), ("PrEP", "use of medicine to prevent"),
                   ("fluorosis", "defect"), ("meningitis", "inflammation"),
                   ("TB", "bacterial infection"), ("lenacapavir", "capsid inhibitor")]:
    found = _d.find(term, _r.search(f"What is {term}?", limit=5))
    expect(f"definition of {term}", bool(found) and must in found.sentence, True)

# --- Crisis: every phrasing from the reader simulation fires, research
# framings do not (2026-11-24: 29 of 66 crisis messages got the medical-
# advice joke instead of the crisis reply).
sys.path.insert(0, str(Path(__file__).parent))
import run_reader_sim as _sim  # noqa: E402
from willo import crisis as _crisis  # noqa: E402
for q in _sim.CRISIS:
    expect(f"crisis fires: {q!r}", _crisis.detect(q) is not None, True)
for q in _sim.CRISIS_RESEARCH + ["What has Willow reported about poisoning in schools?",
                                 "How many people did Willow report died of snakebite?",
                                 "Did Willow write about men who hit their wives?"]:
    expect(f"research is not crisis: {q!r}", _crisis.detect(q) is None, True)

# --- Speaking words about a QUOTED person are not new claims; facts about
# them still are (2026-11-24: 119 answers held over "importance",
# "discussing", "spoke", "participated"...).
_said = "Dr Ahmed Kalebi said the lab tests were delayed. The patient died in 2024."
for word, excused in [("participated", True), ("importance", True), ("discussing", True),
                      ("advocates", True), ("died", False), ("studied", False),
                      ("former", False), ("authored", False)]:
    expect(f"speaking word {word!r}",
           bool(grounding._SPOKE.match(word)) and grounding._quoted(["Ahmed Kalebi"], _said), excused)
expect("an unquoted person excuses nothing", grounding._quoted(["Mwangi"], _said), False)

# --- A starred name is a composite: saying so is supported, and the quoted
# fallback says so too (2026-11-24: "Who is Ken Tiba?").
_star = "Consider this composite scenario: Dr Ken Tiba*, a respected lecturer, leases his licence."
expect("starred name seen", grounding._starred(["Ken Tiba"], _star), True)
expect("unstarred name not starred", grounding._starred(["Mwangi"], _star), False)
for word, excused in [("illustrate", True), ("composite", True), ("real", True), ("leased", False)]:
    expect(f"composite word {word!r}", bool(grounding._COMPOSITE_WORDS.match(word)), excused)

# --- A follow-up after an overview stays on the overview's subject, not
# its first piece (2026-11-24: "how many deaths?" after cholera was pinned
# to an El Nino piece).
from willo import followup as _fu  # noqa: E402
_fu_llm = _fu.llm.classify_json
_fu.llm.classify_json = lambda *a, **k: type("R", (), {"error": "off", "text": ""})()
expect("follow-up after several pieces keeps the question",
       "cholera" in (_fu.resolve("how many deaths?", "What has Willow reported about cholera?",
                                 ["El Nino: rising lakes", "Open defecation", "Cholera kills 21"]) or ""), True)
expect("follow-up after one piece keeps the article",
       "Willow's article" in (_fu.resolve("who did they speak to?", "Summarise the flu piece",
                                          ["Fever & coughs"]) or ""), True)
_fu.llm.classify_json = _fu_llm

# --- The regression cases themselves load: a YAML slip fails here, in seconds
import yaml  # noqa: E402
try:
    cases = yaml.safe_load((Path(__file__).with_name("regressions.yaml")).read_text(encoding="utf-8"))
    expect("regressions.yaml: every case has id and ask",
           all(isinstance(c, dict) and c.get("id") and c.get("ask") for c in cases), True)
except yaml.YAMLError as exc:
    failures.append(f"regressions.yaml does not parse: {exc}")


if failures:
    print(f"FAIL: {len(failures)} rule(s) broken")
    for f in failures:
        print("  -", f)
    sys.exit(1)
print("PASS: every word rule holds across its table of shapes")
