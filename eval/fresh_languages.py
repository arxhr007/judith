"""Build a fresh test in other languages: which section a news story is from (public feeds of 13 publishers, one per language) and
what an App Store reviewer thought of the app (16 countries). Items posted since a given date, labels from the sources.

  fresh.<lang>.news_section          sections of the feed with at least 6 new stories, up to 16 stories each     choice
                                     (stories listed in two sections are dropped)
  fresh.<lang>.app_review_stars      up to 15 reviews per star rating                                            score, 5 levels
  fresh.<lang>.app_review_positive   4-5 stars (yes) or 1-2 stars (no), up to 40 each                            yes/no

The question is in English, as an English-speaking developer would write it. Feeds only show recent items: run this soon after
--since. Options, cache folder and output format are those of fresh_test.py.

Usage: python eval/fresh_languages.py --since 2026-12-04 --until 2026-12-31 --out fresh_languages.jsonl
"""
import json
import random
import re
from collections import Counter

import fresh_test as ft      # reads the command line

S, B, T, C, W, H, N = ("sport", "business", "technology", "entertainment and arts", "world news", "health",
                       "science and environment")
NEWS = {
    "de": ("https://www.spiegel.de/{}/index.rss",
           {S: "sport", B: "wirtschaft", N: "wissenschaft", C: "kultur", W: "ausland", T: "netzwelt"}),
    "fr": ("https://www.lemonde.fr/{}/rss_full.xml",
           {S: "sport", B: "economie", N: "sciences", C: "culture", W: "international", T: "pixels", H: "sante"}),
    "es": ("https://feeds.elpais.com/mrss-s/pages/ep/site/elpais.com/section/{}/portada",
           {S: "deportes", B: "economia", N: "ciencia", C: "cultura", W: "internacional", T: "tecnologia"}),
    "nl": ("https://feeds.nos.nl/{}", {S: "nossportalgemeen", B: "nosnieuwseconomie", C: "nosnieuwscultuurenmedia",
                                       W: "nosnieuwsbuitenland", T: "nosnieuwstech"}),
    "ja": ("https://www.nhk.or.jp/rss/news/{}.xml", {S: "cat7", B: "cat5", N: "cat3", C: "cat2", W: "cat6"}),
    "ko": ("https://www.yna.co.kr/rss/{}.xml",
           {S: "sports", B: "economy", C: "culture", W: "international", H: "health"}),
    "tr": ("https://www.trthaber.com/{}_articles.rss",
           {S: "spor", B: "ekonomi", T: "bilim_teknoloji", C: "kultur_sanat", W: "dunya", H: "saglik"}),
    "vi": ("https://vnexpress.net/rss/{}.rss", {S: "the-thao", B: "kinh-doanh", T: "khoa-hoc-cong-nghe", C: "giai-tri",
                                                W: "the-gioi", H: "suc-khoe"}),
    "id": ("https://www.antaranews.com/rss/{}.xml", {S: "olahraga", B: "ekonomi", T: "tekno", C: "hiburan", W: "dunia"}),
    "zh": ("https://www.chinanews.com.cn/rss/{}.xml", {S: "sports", B: "finance", C: "culture", W: "world", H: "jk"}),
    "pl": ("https://www.polsatnews.pl/rss/{}.xml", {S: "sport", B: "biznes", T: "technologie", C: "kultura", W: "swiat"}),
    "ru": ("https://lenta.ru/rss/news/{}", {S: "sport", B: "economics", T: "science", C: "culture", W: "world"}),
    "hi": ("https://www.amarujala.com/rss/{}.xml",
           {S: "sports", B: "business", T: "technology", C: "entertainment", W: "world"}),
}
COUNTRY = {"de": "de", "fr": "fr", "es": "es", "it": "it", "jp": "ja", "br": "pt", "kr": "ko", "tr": "tr", "nl": "nl",
           "sa": "ar", "id": "id", "ru": "ru", "cn": "zh", "pl": "pl", "vn": "vi", "th": "th"}
ENGLISH = (" the ", " and ", " is ", " this ", " it ", " very ", " but ", " not ", " for ", " you ")


def get(url, name):
    try:
        return ft.fetch(url, name)
    except Exception as e:  # noqa: BLE001 - a feed that is down leaves its language out
        print("skip", url, type(e).__name__, flush=True)
        return ""


def news(rng):
    for lang, (url, parts) in NEWS.items():
        story, listed = {}, {}
        for section, part in parts.items():
            for item in re.findall(r"<item[ >].*?</item>", get(url.format(part), f"news_{lang}_{part}.xml"), re.S):
                f = {k: (re.search(rf"<{k}[^>]*>(.*?)</{k}>", item, re.S) or [0, ""])[1] for k in ("title", "description", "pubDate")}
                f = {k: re.sub(r"<!\[CDATA\[|\]\]>", "", v).strip() for k, v in f.items()}      # not all are well-formed XML
                try:
                    day = ft.parsedate_to_datetime(f["pubDate"]).strftime("%Y-%m-%d")
                except (TypeError, ValueError):
                    continue
                title = ft.clean(f["title"])
                if day >= ft.SINCE and len(title) >= (8 if lang in ("ja", "zh", "ko") else 20):
                    listed.setdefault(title, set()).add(section)
                    story[title] = {"headline": title, "summary": ft.clean(f["description"])[:600]}, section
        rows = [v for k, v in story.items() if len(listed[k]) == 1]
        size, n, cases, gold = Counter(s for _, s in rows), Counter(), [], []
        names = [s for s in parts if size[s] >= 6]
        rng.shuffle(rows)
        for state, section in rows:
            if section in names and n[section] < 16:
                n[section] += 1
                cases.append((state, {"q": {"type": "choice", "instructions": "Which news section does this story belong in?",
                                            "criteria": {x: "" for x in names}}}))
                gold.append(names.index(section))
        if len(names) >= 4:
            yield f"fresh.{lang}.news_section", cases, gold


def reviews(rng):
    for country, lang in COUNTRY.items():
        got = {}
        for app in ft.APPS:
            url = f"https://itunes.apple.com/{country}/rss/customerreviews/page=1/id={app}/sortby=mostrecent/json"
            text = get(url, f"apple_{country}_{app}.json")
            entries = json.loads(text)["feed"].get("entry", []) if text else []
            for e in [entries] if isinstance(entries, dict) else entries:
                if "im:rating" in e and e["updated"]["label"][:10] >= ft.SINCE:
                    r = {"title": ft.clean(e["title"]["label"]), "review": ft.clean(e["content"]["label"])}
                    if len(r["review"]) >= 25 and sum(w in f" {r['review'].lower()} " for w in ENGLISH) < 2:
                        got[e["id"]["label"]] = r, int(e["im:rating"]["label"])
        rows = list(got.values())
        rng.shuffle(rows)
        by = {s: [x for x in rows if x[1] == s] for s in range(1, 6)}
        k = min(15, *map(len, by.values()))
        if k >= 5:
            q = {"type": "score", "instructions": "How many stars did the reviewer give the app?", "criteria": ft.STARS}
            part = [x for s in by for x in by[s][:k]]
            yield f"fresh.{lang}.app_review_stars", [(r, {"q": q}) for r, _ in part], [s - 1 for _, s in part]
        rest = [x for s in by for x in by[s][k if k >= 5 else 0:]]
        pos, neg = [x for x in rest if x[1] >= 4], [x for x in rest if x[1] <= 2]
        m = min(40, len(pos), len(neg))
        if m >= 10:
            q = {"type": "noul", "instructions": "Is this review positive about the app?"}
            part = pos[:m] + neg[:m]
            yield f"fresh.{lang}.app_review_positive", [(r, {"q": q}) for r, _ in part], [int(s >= 4) for _, s in part]


if __name__ == "__main__":
    rng = random.Random(2026)
    with open(ft.A.out, "w", encoding="utf8") as f:
        for part in (news, reviews):
            for name, cases, gold in part(rng):
                for (state, qs), y in zip(cases, gold):
                    f.write(json.dumps({"suite": name, "state": state, "questions": qs, "gold": y}, ensure_ascii=False) + "\n")
                print(f"{name:32s} {len(cases):4d} cases", flush=True)
    print("wrote", ft.A.out)
