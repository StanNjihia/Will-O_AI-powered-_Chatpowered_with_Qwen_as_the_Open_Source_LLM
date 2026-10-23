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
]:
    expect(f"not_covered subject of {asked!r}", not_covered._subject_as_typed(asked), want)


if failures:
    print(f"FAIL: {len(failures)} rule(s) broken")
    for f in failures:
        print("  -", f)
    sys.exit(1)
print("PASS: every word rule holds across its table of shapes")
