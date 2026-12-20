"""Deep Thinkers website. Run: python website/app.py then open http://127.0.0.1:8000

The site uses the models already trained in the project (website/models). It never stores an answer.
"""
import threading
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, abort, jsonify, redirect, render_template, request

from questions import CHECKS

MODELS = Path(__file__).resolve().parent / "models"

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
                    errors[col] = "This doesn’t look right. Check the value and its unit."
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
    reasons = [{"label": label, "value": shown(answers, values[col]), "effect": round(100 * float(effect[columns.index(col)]), 1)}
               for col, label, _, answers in questions(slug) if col in given]
    reasons = sorted((r for r in reasons if abs(r["effect"]) >= .5), key=lambda r: -abs(r["effect"]))

    return {
        "answer": answer, "score": round(100 * float(main[target])), "reasons": reasons[:5],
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


if __name__ == "__main__":
    threading.Thread(target=lambda: [load_check(slug) for slug in CHECKS], daemon=True).start()    # get the models ready
    app.run(host="127.0.0.1", port=8000)
