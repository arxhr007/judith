"""Build a fresh test: seven decision test sets from items posted after a given date, labels from the sources.

Items posted after a model was frozen cannot be in its training data, so this measures what a model does on text it
has never seen. Sources (all public, no keys needed; GitHub search uses the `gh` command line, logged in):
  fresh.arxiv_field          arXiv API, 8 primary categories, up to 50 papers each        choice, 8 options
  fresh.news_section         BBC News and Guardian RSS, 7 sections, up to 60 each          choice, 7 options
                             (stories listed in two sections are dropped)
  fresh.github_issue_type    GitHub issues labelled bug / enhancement / question, no bots, at most 2 per repo,
                             template headings and the label words removed               choice, 3 options
  fresh.qa_topic             Stack Exchange, 8 sites, up to 50 questions each              choice, 8 options
  fresh.answer_match         Stack Exchange: a question with its top answer (yes) or with the top answer of another
                             question from the same site (no)                             yes/no
  fresh.app_review_stars     Apple App Store reviews, up to 80 per star rating             score, 5 levels
  fresh.app_review_positive  Apple App Store reviews, 4-5 stars (yes) or 1-2 stars (no)    yes/no
RSS feeds and review feeds only show recent items, so run this soon after the --since date.
Raw downloads are cached in --raw, so the same files rebuild the same sets.

Usage: python eval/fresh_test.py --since 2026-12-04 --until 2026-12-27 --out fresh_test.jsonl
Each output line: {"suite", "state", "questions": {"q": {...}}, "gold"} (gold = index of the right option).
"""
import argparse
import calendar
import html
import json
import os
import random
import re
import subprocess
import time
import urllib.request
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime

ap = argparse.ArgumentParser()
ap.add_argument("--since", required=True, help="first day items may be posted, YYYY-MM-DD")
ap.add_argument("--until", required=True, help="last day, YYYY-MM-DD (GitHub and Stack Exchange searches)")
ap.add_argument("--out", default="fresh_test.jsonl")
ap.add_argument("--raw", default="fresh_raw", help="cache folder for the downloads")
A = ap.parse_args()
RAW, SINCE, UNTIL = A.raw, A.since, A.until
SINCE_TS = calendar.timegm(time.strptime(SINCE, "%Y-%m-%d"))
UNTIL_TS = calendar.timegm(time.strptime(UNTIL, "%Y-%m-%d")) + 86400
UA = {"User-Agent": "Mozilla/5.0 (decision-model evaluation script)"}
CUT = 3000
os.makedirs(RAW, exist_ok=True)


def fetch(url, name, gz=False):
    path = os.path.join(RAW, name)
    if os.path.exists(path):
        return open(path, encoding="utf8").read()
    req = urllib.request.Request(url, headers={**UA, **({"Accept-Encoding": "gzip"} if gz else {})})
    data = urllib.request.urlopen(req, timeout=60).read()
    if gz and data[:2] == b"\x1f\x8b":
        import gzip
        data = gzip.decompress(data)
    text = data.decode("utf8")
    open(path, "w", encoding="utf8").write(text)
    time.sleep(1.0)
    return text


def clean(t):
    t = html.unescape(re.sub(r"<[^>]+>", " ", str(t)))
    return " ".join(t.split())[:CUT]


def nwords(t):
    return len(str(t).split())


# ------------------------------------------------------------------ arXiv
ARXIV = {"cs.CV": "computer vision", "cs.CL": "natural language processing", "cs.CR": "computer security",
         "math.CO": "combinatorics", "astro-ph.GA": "astrophysics of galaxies", "q-bio.NC": "neuroscience",
         "quant-ph": "quantum physics", "cond-mat.mtrl-sci": "materials science"}


def arxiv_field(rng):
    ns = {"a": "http://www.w3.org/2005/Atom", "x": "http://arxiv.org/schemas/atom"}
    names = list(ARXIV.values())
    cases, gold = [], []
    for cat, label in ARXIV.items():
        xml = fetch(f"https://export.arxiv.org/api/query?search_query=cat:{cat}&sortBy=submittedDate&sortOrder=descending"
                    f"&max_results=200", f"arxiv_{cat}.xml")
        got = []
        for e in ET.fromstring(xml).findall("a:entry", ns):
            prim = e.find("x:primary_category", ns).get("term")
            if prim != cat or e.find("a:published", ns).text[:10] < SINCE:
                continue
            got.append({"title": clean(e.find("a:title", ns).text), "abstract": clean(e.find("a:summary", ns).text)})
        for st in got[:50]:
            cases.append((st, {"q": {"type": "choice", "instructions": "Which research field is this paper from?",
                                     "criteria": {n: "" for n in names}}}))
            gold.append(names.index(label))
    return cases, gold


# ------------------------------------------------------------------ BBC News
BBC = {"world": ("https://feeds.bbci.co.uk/news/world/rss.xml", "world news"),
       "business": ("https://feeds.bbci.co.uk/news/business/rss.xml", "business"),
       "technology": ("https://feeds.bbci.co.uk/news/technology/rss.xml", "technology"),
       "science": ("https://feeds.bbci.co.uk/news/science_and_environment/rss.xml", "science and environment"),
       "health": ("https://feeds.bbci.co.uk/news/health/rss.xml", "health"),
       "entertainment": ("https://feeds.bbci.co.uk/news/entertainment_and_arts/rss.xml", "entertainment and arts"),
       "sport": ("https://feeds.bbci.co.uk/sport/rss.xml", "sport"),
       "g_world": ("https://www.theguardian.com/world/rss", "world news"),
       "g_business": ("https://www.theguardian.com/business/rss", "business"),
       "g_technology": ("https://www.theguardian.com/technology/rss", "technology"),
       "g_science": ("https://www.theguardian.com/science/rss", "science and environment"),
       "g_health": ("https://www.theguardian.com/society/health/rss", "health"),
       "g_culture": ("https://www.theguardian.com/culture/rss", "entertainment and arts"),
       "g_sport": ("https://www.theguardian.com/sport/rss", "sport")}


def news_section(rng):
    names = list(dict.fromkeys(v[1] for v in BBC.values()))
    per, seen = {}, {}
    for key, (url, label) in BBC.items():
        root = ET.fromstring(fetch(url, f"bbc_{key}.xml"))
        for it in root.iter("item"):
            link = (it.findtext("link") or "").split("?")[0].split("#")[0]
            when = parsedate_to_datetime(it.findtext("pubDate")).strftime("%Y-%m-%d")
            if when < SINCE:
                continue
            seen.setdefault(link, set()).add(label)
            per.setdefault(label, []).append((link, {"headline": clean(it.findtext("title")),
                                                     "summary": clean(it.findtext("description") or "")}))
    cases, gold = [], []
    for label, items in per.items():
        n = 0
        for link, st in items:
            if len(seen[link]) > 1 or nwords(st["headline"] + " " + st["summary"]) < 6 or n >= 60:
                continue
            n += 1
            cases.append((st, {"q": {"type": "choice", "instructions": "Which news section does this story belong in?",
                                     "criteria": {x: "" for x in names}}}))
            gold.append(names.index(label))
    return cases, gold


# ------------------------------------------------------------------ GitHub issues
ISSUE = {"bug": "bug report: something is broken or behaves wrongly",
         "enhancement": "feature request: asks for something new or an improvement",
         "question": "question: asks for help or information"}
LEAK = re.compile(r"\b(bug report|feature request|bug|feature|enhancement|question)\b", re.I)


def strip_issue(body):
    keep = []
    for line in str(body or "").splitlines():
        s = line.strip()
        if not s or s.startswith(("#", "<!--", "- [ ]", "- [x]", "|")) or re.fullmatch(r"\*\*[^*]+\*\*:?", s):
            continue
        keep.append(s)
    return clean(LEAK.sub("...", " ".join(keep)))


def github_issue_type(rng):
    keys = list(ISSUE)
    cases, gold = [], []
    for y, lab in enumerate(keys):
        other = " ".join(f"-label:{k}" for k in keys if k != lab)
        items = []
        for page in (1, 2, 3):
            path = os.path.join(RAW, f"gh_{lab}_{page}.json")
            if not os.path.exists(path):
                q = f"is:issue label:{lab} {other} created:{SINCE}..{UNTIL}"
                out = subprocess.run(["gh", "api", "-X", "GET", "search/issues", "-f", f"q={q}", "-f", "per_page=100",
                                      "-f", f"page={page}", "-f", "sort=created"], capture_output=True, text=True,
                                     encoding="utf8")
                open(path, "w", encoding="utf8").write(out.stdout)
                time.sleep(3)
            items += json.load(open(path, encoding="utf8")).get("items", [])
        per_repo, n = {}, 0
        for it in items:
            repo = it["repository_url"].rsplit("/", 2)[-2:]
            repo = "/".join(repo)
            body = strip_issue(it.get("body"))
            if it.get("pull_request") or it["user"]["type"] == "Bot" or nwords(body) < 15 or per_repo.get(repo, 0) >= 2:
                continue
            title = LEAK.sub("...", it["title"])
            if sum(c.isascii() for c in title + body) < 0.95 * len(title + body):
                continue
            per_repo[repo] = per_repo.get(repo, 0) + 1
            cases.append(({"title": clean(title), "body": body},
                          {"q": {"type": "choice", "instructions": "What kind of GitHub issue is this?",
                                 "criteria": dict(ISSUE)}}))
            gold.append(y)
            n += 1
            if n >= 130:
                break
    return cases, gold


# ------------------------------------------------------------------ Stack Exchange
SITES = {"math": "mathematics", "physics": "physics", "electronics": "electronics", "diy": "home improvement",
         "gaming": "video games", "law": "law", "philosophy": "philosophy", "scifi": "science fiction and fantasy"}


def se_questions(site):
    qs = []
    for page in (1, 2, 3):
        t = fetch(f"https://api.stackexchange.com/2.3/questions?site={site}&fromdate={SINCE_TS}&todate={UNTIL_TS}"
                  f"&order=desc&sort=creation&filter=withbody&pagesize=100&page={page}", f"se_{site}_q{page}.json", gz=True)
        d = json.loads(t)
        qs += d.get("items", [])
        if not d.get("has_more"):
            break
    return qs


def se_answers(site, ids):
    out = []
    for i in range(0, len(ids), 100):
        chunk = ";".join(str(x) for x in ids[i:i + 100])
        t = fetch(f"https://api.stackexchange.com/2.3/questions/{chunk}/answers?site={site}&order=desc&sort=votes"
                  f"&filter=withbody&pagesize=100", f"se_{site}_a{i // 100}.json", gz=True)
        out += json.loads(t).get("items", [])
    return out


def qa_suites(rng):
    names = list(SITES.values())
    topic_c, topic_g, match_c, match_g = [], [], [], []
    for site, label in SITES.items():
        qs = [q for q in se_questions(site) if nwords(clean(q["body"])) >= 20]
        rng.shuffle(qs)
        for q in qs[:50]:
            topic_c.append(({"question": clean(q["title"] + ". " + clean(q["body"]))},
                            {"q": {"type": "choice", "instructions": "What is this question about?",
                                   "criteria": {n: "" for n in names}}}))
            topic_g.append(names.index(label))
        rest = qs[50:]
        ans = se_answers(site, [q["question_id"] for q in rest if q.get("answer_count", 0) > 0])
        top = {}
        for a in ans:
            if a["question_id"] not in top or a["score"] > top[a["question_id"]]["score"]:
                top[a["question_id"]] = a
        with_a = [q for q in rest if q["question_id"] in top and nwords(clean(top[q["question_id"]]["body"])) >= 15]
        for i, q in enumerate(with_a[:40]):
            if i % 2 == 0:
                a, y = top[q["question_id"]], 1
            else:
                a, y = top[with_a[(i + 1) % len(with_a)]["question_id"]], 0
                if a["question_id"] == q["question_id"]:
                    continue
            match_c.append(({"question": clean(q["title"] + ". " + clean(q["body"])), "answer": clean(a["body"])},
                            {"q": {"type": "noul", "instructions": "Does `answer` answer `question`?"}}))
            match_g.append(y)
    return (topic_c, topic_g), (match_c, match_g)


# ------------------------------------------------------------------ Apple App Store reviews
APPS = [284882215, 389801252, 310633997, 324684580, 368677368, 363590051, 570060128, 422689480, 544007664,
        297606951, 719972451, 835599320, 546505307, 447188370, 351727428, 401626263, 6448311069, 1094591345]
STARS = ["1 star: very negative", "2 stars: negative", "3 stars: mixed", "4 stars: positive", "5 stars: very positive"]


def app_reviews():
    out, ids = [], set()
    for app in APPS:
        for page in range(1, 11):
            try:
                t = fetch(f"https://itunes.apple.com/us/rss/customerreviews/page={page}/id={app}/sortby=mostrecent/json",
                          f"apple_{app}_{page}.json")
            except Exception:
                break
            ents = json.loads(t)["feed"].get("entry", [])
            if isinstance(ents, dict):
                ents = [ents]
            for e in ents:
                if "im:rating" not in e or e["id"]["label"] in ids or e["updated"]["label"][:10] < SINCE:
                    continue
                ids.add(e["id"]["label"])
                out.append({"stars": int(e["im:rating"]["label"]), "title": clean(e["title"]["label"]),
                            "review": clean(e["content"]["label"])})
    return [r for r in out if nwords(r["review"]) >= 8]


def review_suites(rng):
    revs = app_reviews()
    rng.shuffle(revs)
    by = {s: [r for r in revs if r["stars"] == s] for s in range(1, 6)}
    sc, sg, used = [], [], set()
    for s in range(1, 6):
        for r in by[s][:80]:
            used.add(id(r))
            sc.append(({"title": r["title"], "review": r["review"]},
                       {"q": {"type": "score", "instructions": "How many stars did the reviewer give the app?",
                              "criteria": STARS}}))
            sg.append(s - 1)
    pos = [r for r in revs if r["stars"] >= 4 and id(r) not in used][:200]
    neg = [r for r in revs if r["stars"] <= 2 and id(r) not in used][:200]
    mix = [(r, 1) for r in pos] + [(r, 0) for r in neg]
    rng.shuffle(mix)
    pc = [({"title": r["title"], "review": r["review"]},
           {"q": {"type": "noul", "instructions": "Is this review positive about the app?"}}) for r, _ in mix]
    return (sc, sg), (pc, [y for _, y in mix])


if __name__ == "__main__":
    rng = random.Random(2026)
    suites = {"fresh.arxiv_field": arxiv_field(rng), "fresh.news_section": news_section(rng),
              "fresh.github_issue_type": github_issue_type(rng)}
    topic, match = qa_suites(rng)
    suites["fresh.qa_topic"], suites["fresh.answer_match"] = topic, match
    stars, positive = review_suites(rng)
    suites["fresh.app_review_stars"], suites["fresh.app_review_positive"] = stars, positive
    with open(A.out, "w", encoding="utf8") as f:
        for name, (cases, gold) in suites.items():
            for (state, qs), y in zip(cases, gold):
                f.write(json.dumps({"suite": name, "state": state, "questions": qs, "gold": y}, ensure_ascii=False) + "\n")
            print(f"{name:28s} {len(cases):4d} cases", flush=True)
    print("wrote", A.out)
