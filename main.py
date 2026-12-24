"""Predict a high rating given a user/movie pair, using past ratings only."""
import csv
import io
import json
import math
import random
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FEATURES = ["bias", "user", "movie", "genre", "recent", "familiarity"]


def read_table(name):
    with zipfile.ZipFile(ROOT / "ratings.zip") as archive:
        with archive.open("ml-latest-small/" + name + ".csv") as data:
            yield from csv.DictReader(io.TextIOWrapper(data, encoding="utf-8-sig"))


def ratio(counts):
    total, likes = counts
    return (likes + 3) / (total + 6)


def build():
    movies = {int(r["movieId"]): r["genres"].split("|") for r in read_table("movies")}
    events = sorted((int(r["timestamp"]), int(r["userId"]), int(r["movieId"]),
                     int(float(r["rating"]) >= 4)) for r in read_table("ratings"))
    users = defaultdict(Counter)
    films = Counter()
    recent = defaultdict(list)
    profiles = {}
    samples = []
    start = 0
    while start < len(events):
        end = start + 1
        while end < len(events) and events[end][0] == events[start][0]:
            end += 1
        # Score a timestamp as a batch before updating any of its labels.
        for _, uid, mid, label in events[start:end]:
            history = users[uid]
            def stats(key):
                return history[key], history[key, "likes"]
            n = history["all"]
            genres = movies[mid]
            user_rate = ratio(stats("all"))
            movie_rate = ratio((films[mid], films[mid, "likes"]))
            genre_rate = sum(ratio(stats(g)) for g in genres) / len(genres)
            recency = ratio((len(recent[uid]), sum(recent[uid])))
            familiarity = sum(history[g] for g in genres) / (len(genres) * (n + 10))
            x = [1, user_rate - .5, movie_rate - .5, genre_rate - user_rate,
                 recency - user_rate, familiarity]
            samples.append((x, label, n))
        for _, uid, mid, label in events[start:end]:
            for key in ["all"] + movies[mid]:
                users[uid][key] += 1
                users[uid][key, "likes"] += label
            films[mid] += 1
            films[mid, "likes"] += label
            recent[uid] = (recent[uid] + [label])[-20:]
        start = end
    for uid, h in users.items():
        tags = [(g, h[g], round(ratio((h[g], h[g, "likes"])), 3))
                for g in h if isinstance(g, str) and g != "all" and h[g] >= 5]
        profiles[uid] = dict(ratings=h["all"], high=h["all", "likes"],
                             recent_high=sum(recent[uid]), recent_n=len(recent[uid]),
                             top_genres=sorted(tags, key=lambda t: (-t[2], -t[1], t[0]))[:3])
    cuts = [next(i for i, e in enumerate(events) if e[0] >= events[int(len(events)*p)][0])
            for p in (.7, .85)]
    return samples, cuts, profiles


def predict(x, weights):
    score = sum(a*b for a, b in zip(x, weights))
    return 1 / (1 + math.exp(-score))


def train(rows, width, penalty):
    weights = [0.] * width
    rng = random.Random(42)
    for epoch in range(5):
        rng.shuffle(rows)
        for x, y, _ in rows:
            error = predict(x, weights) - y
            for j in range(width):
                reg = penalty * weights[j] if j else 0
                weights[j] -= .06 / (1 + epoch) * (error*x[j] + reg)
    return weights


def evaluate(rows, weights):
    scores = sorted((predict(x, weights), y) for x, y, _ in rows)
    positives = sum(y for _, y in scores)
    negatives = len(scores) - positives
    wins = seen = 0
    from itertools import groupby
    for _, group in groupby(scores, key=lambda pair: pair[0]):
        labels = [y for _, y in group]
        pos = sum(labels)
        neg = len(labels) - pos
        wins += pos * (seen + neg / 2)
        seen += neg
    loss = -sum(math.log(max(1e-12, p if y else 1-p)) for p, y in scores)
    return dict(n=len(rows), auc=round(wins/(positives*negatives), 5)
                if positives and negatives else None,
                logloss=round(loss/len(rows), 5) if rows else None)


if __name__ == "__main__":
    rows, (a, b), profiles = build()
    test = rows[b:]
    report = {"split": [a, b-a, len(test)], "users": len(profiles)}
    for name, width in [("movie_only", 3), ("personalized", 6)]:
        def mask(data):
            return [([1, 0, x[2]], y, n) for x, y, n in data] if width == 3 else data
        candidates = []
        for penalty in (.0001, .001, .01):
            model = train(mask(rows[:a]), width, penalty)
            candidates.append((evaluate(mask(rows[a:b]), model)["logloss"], penalty, model))
        val, penalty, weights = min(candidates)
        data = mask(test)
        report[name] = dict(validation_loss=val, penalty=penalty, test=evaluate(data, weights),
                            weights=dict(zip(FEATURES, weights)),
                            sparse=evaluate([r for r in data if r[2] < 5], weights),
                            established=evaluate([r for r in data if r[2] >= 5], weights))
    for name, obj in [("metrics", report), ("profiles", profiles)]:
        (ROOT / (name + ".json")).write_text(json.dumps(obj, indent=2), encoding="utf8")
    print(json.dumps(report, indent=2))
