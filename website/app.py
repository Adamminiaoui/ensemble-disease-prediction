"""EarlySign website, by Deep Thinkers. Run: python website/app.py then open http://127.0.0.1:8000

The site uses the models already trained in the project (website/models). It never stores an answer.
"""
import threading
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, abort, jsonify, redirect, render_template, request

from questions import CHECKS, FINE

MODELS = Path(__file__).resolve().parent / "models"
MEDIUM, HIGH = .3, .7                                      # signs of the disease: low, medium from 0.3, high from 0.7

app = Flask(__name__)


@app.context_processor
def menu():
    return {"checks": CHECKS}


# ------------------------------------------------------------------ Models and data
def names(slug):
    return CHECKS[slug]["names"]


def fill(patient, fillers):
    """Guesses what was not asked or not known, as in the project: a forest, averaged with the 5 closest patients for numbers."""
    for f in fillers:
        col = f["column"]
        if patient[col].notna().all():
            continue
        others = patient.drop(columns=col)
        inputs = pd.get_dummies(others, columns=f["categorical"], dtype=float).astype(float).reindex(columns=f["inputs"], fill_value=0)
        guess = f["forest"].predict(inputs)[0]
        if "neighbors" in f:
            row = np.column_stack([f["scaler"].transform(inputs), [np.nan]])
            guess = (guess + f["neighbors"].transform(row)[0, -1]) / 2
        patient[col] = [guess]
    return patient


def questions(slug):
    return [question for _, step in CHECKS[slug]["steps"] for question in step]


@lru_cache
def load_check(slug):
    """The model of a check, with its typical patient and the values it has learned from."""
    return joblib.load(MODELS / f"{slug}.joblib")


def read_answers(slug, data):
    """Checks every answer. Returns the values and the errors."""
    values, errors = {}, {}
    for col, _, _, answers in questions(slug):
        value = data.get(col)
        if isinstance(answers, tuple) and "optional" in answers and value in (None, ""):
            values[col] = float("nan")
        elif isinstance(answers, tuple):
            low, high = answers[:2]
            try:
                values[col] = float(str(value).replace(",", "."))
                if not low <= values[col] <= high:
                    young = col.lower() == "age" and low > 1 and 0 < values[col] < low
                    errors[col] = f"This check is for people aged {low} or older." if young else "This doesn’t look right. Check the value and its unit."
            except ValueError:
                errors[col] = "Please enter a number."
        elif value in [v for _, v in answers] and not isinstance(value, bool):
            values[col] = value
        else:
            errors[col] = "Please choose one."
    return values, errors


def shown(answers, value):
    if isinstance(answers, tuple):
        return f"{value:g} {answers[2]}"
    return next(label for label, v in answers if v == value)


def usual_range(col, usual, values):
    """The usual range of a measure, as two numbers. The maximum heart rate follows the age."""
    if col == "max heart rate":
        top = 220 - values["age"]
        return round(.85 * top), round(top)
    return [float(x.replace(",", "")) for x in usual.split(" to ")]


def attention(slug, values, effect):
    """The values out of the usual range and the signs of illness. First, those that raised the result the most."""
    found = []
    for col, label, _, answers in questions(slug):
        value = values[col]
        if col.lower() in ("age", "sex", "gender") or value != value:
            continue
        if isinstance(answers, tuple):
            low, high = usual_range(col, answers[3], values)
            if low <= value <= high or (col == "max heart rate" and value > high):
                continue
            tag, usual = "Above usual" if value > high else "Below usual", f"Usual: {low:,g} to {high:,g}"
        elif value in FINE.get(col, ["no", 0]):
            continue
        else:
            tag, usual = "Worth checking", ""
        found.append((effect[col], {"label": label, "value": shown(answers, value), "usual": usual, "tag": tag}))
    return [item for _, item in sorted(found, key=lambda f: -f[0])]


def predict(slug, values):
    check, match = load_check(slug), "match" in CHECKS[slug]
    given = {col for col, value in values.items() if value == value}                # an empty answer is not equal to itself
    patient = fill(pd.DataFrame([values]).reindex(columns=check["columns"]), check["fillers"])
    main = check["model"].predict_proba(patient)[0]
    answer = int(main.argmax()) if match else int(main[1] >= .5)
    target = answer if match else 1

    # What mattered: replace each answer with a typical one and see how the score moves
    columns = list(given)
    changed = pd.concat([patient] * len(columns), ignore_index=True).astype({c: float for c in patient if patient[c].dtype != object})
    for i, col in enumerate(columns):
        changed.loc[i, col] = check["reference"][answer][col]
    effect = main[target] - check["model"].predict_proba(changed)[:, target]
    effect = dict(zip(columns, effect.astype(float)))
    reasons = [{"label": label, "value": shown(answers, values[col]), "effect": round(100 * effect[col], 1)}
               for col, label, _, answers in questions(slug) if col in given]
    reasons = sorted((r for r in reasons if abs(r["effect"]) >= .5), key=lambda r: -abs(r["effect"]))

    return {
        "answer": answer, "score": round(100 * float(main[target])), "reasons": reasons[:5],
        "level": None if match else int(main[1] >= MEDIUM) + int(main[1] >= HIGH),
        "attention": None if match else attention(slug, values, effect),
        "ranking": [{"name": names(slug)[i], "score": round(100 * float(main[i]))} for i in main.argsort()[::-1]] if match else None,
        "outside": [label for col, label, _, _ in questions(slug) if col in given and col in check["learned"] and not check["learned"][col][0] <= values[col] <= check["learned"][col][1]],
    }


# ------------------------------------------------------------------ Pages
@app.get("/")
def home():
    return render_template("home.html")


@app.get("/check/<slug>")
def check(slug):
    if slug not in CHECKS:
        abort(404)
    return render_template("check.html", slug=slug, check=CHECKS[slug])


@app.get("/liver")
def liver():
    return redirect("/check/liver")


@app.errorhandler(404)
def not_found(_):
    return render_template("404.html"), 404


# ------------------------------------------------------------------ Prediction
@app.post("/api/predict/<slug>")
def api_predict(slug):
    if slug not in CHECKS:
        abort(404)
    values, errors = read_answers(slug, request.get_json(silent=True) or {})
    if errors:
        return jsonify(errors=errors), 400
    return jsonify(predict(slug, values))


threading.Thread(target=lambda: [load_check(slug) for slug in CHECKS], daemon=True).start()    # get the models ready


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8000)
