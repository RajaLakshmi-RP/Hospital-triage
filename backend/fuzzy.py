# backend/fuzzy.py
# Minimal fuzzy triage engine (Mamdani-style) with explanations.
# Note: This is triage guidance only and NOT a medical diagnosis.

from typing import Dict, Any, List

def tri(a: float, b: float, c: float):
    def f(x: float) -> float:
        if x <= a or x >= c:
            return 0.0
        return (x - a) / (b - a) if x < b else (c - x) / (c - b)
    return f

def trap(a: float, b: float, c: float, d: float):
    def f(x: float) -> float:
        if x <= a or x >= d:
            return 0.0
        if x < b:
            return (x - a) / (b - a)
        if x > c:
            return (d - x) / (d - c)
        return 1.0
    return f

# Memberships
painMF = {
    "mild":    tri(0, 0, 3.5),
    "moderate":trap(2.5, 4, 6, 7.5),
    "severe":  tri(6, 10, 10),
}
feverMF = {
    "low":      trap(36.5, 36.8, 37.5, 38.0),
    "moderate": tri(38.0, 38.5, 39.0),
    "high":     trap(38.6, 39.2, 41.0, 41.5),
}
durationMF = {
    "acute":     tri(-1, 0, 2),
    "subacute":  tri(1, 7, 14),
    "prolonged": trap(10, 15, 60, 120),
}
fatigueMF = {
    "mild":    tri(0, 0, 3.5),
    "moderate":trap(2.5, 4, 6, 7.5),
    "severe":  tri(6, 10, 10),
}

PRIORITY = ["Routine", "Urgent", "Emergency"]  # index = score - 1

def _bool_deg(b: bool) -> float:
    return 1.0 if b else 0.0

def fuzzy_triage(payload: Dict[str, Any]) -> Dict[str, Any]:
    """
    Input payload (normalized):
    {
      "age": int|None,
      "symptoms": { "chest_pain": bool, "short_breath": bool, "headache": bool,
                    "abdominal_pain": bool, "cough": bool, "rash": bool, ... },
      "severity": { "pain": number(0-10), "fatigue": number(0-10) },
      "fever_c": number|None,
      "duration_days": int
    }
    """
    age = payload.get("age", None)
    sx  = payload.get("symptoms", {}) or {}
    sev = payload.get("severity", {}) or {}
    fever_c = payload.get("fever_c", None)
    duration_days = payload.get("duration_days", 0) or 0

    pain = float(sev.get("pain", 0) or 0)
    fatigue = float(sev.get("fatigue", 0) or 0)
    duration = float(duration_days)

    # Fuzzy degrees
    deg = {
        "pain": {
            "mild":     painMF["mild"](pain),
            "moderate": painMF["moderate"](pain),
            "severe":   painMF["severe"](pain),
        },
        "fever": {"low": 0.0, "moderate": 0.0, "high": 0.0},
        "duration": {
            "acute":     durationMF["acute"](duration),
            "subacute":  durationMF["subacute"](duration),
            "prolonged": durationMF["prolonged"](duration),
        },
        "fatigue": {
            "mild":     fatigueMF["mild"](fatigue),
            "moderate": fatigueMF["moderate"](fatigue),
            "severe":   fatigueMF["severe"](fatigue),
        }
    }
    if fever_c is not None:
        f = float(fever_c)
        deg["fever"] = {
            "low":      feverMF["low"](f),
            "moderate": feverMF["moderate"](f),
            "high":     feverMF["high"](f),
        }

    # Rules (each -> {score:1..3, dept, degree, why})
    rules: List[Dict[str, Any]] = []

    # Emergency
    rules.append({
        "score": 3, "dept": "Cardiology",
        "degree": min(_bool_deg(bool(sx.get("chest_pain"))),
                      _bool_deg(bool(sx.get("short_breath"))),
                      deg["pain"]["severe"]),
        "why": "chest_pain & short_breath & pain=severe",
    })
    rules.append({
        "score": 3, "dept": "Gastroenterology",
        "degree": min(_bool_deg(bool(sx.get("abdominal_pain"))),
                      deg["pain"]["severe"]),
        "why": "abdominal_pain & pain=severe",
    })

    # Urgent
    rules.append({
        "score": 2, "dept": "Pulmonology",
        "degree": min(_bool_deg(bool(sx.get("cough"))),
                      max(deg["fever"]["high"], 0.0),
                      _bool_deg(bool(sx.get("short_breath")))),
        "why": "cough & fever=high & short_breath",
    })
    rules.append({
        "score": 2, "dept": "Neurology",
        "degree": min(_bool_deg(bool(sx.get("headache"))),
                      max(deg["pain"]["severe"], 0.0),
                      deg["duration"]["subacute"]),
        "why": "headache & pain=severe & duration=subacute",
    })
    rules.append({
        "score": 2, "dept": "Gastroenterology",
        "degree": min(_bool_deg(bool(sx.get("abdominal_pain"))),
                      max(deg["pain"]["moderate"], 0.0),
                      deg["duration"]["subacute"]),
        "why": "abdominal_pain & pain=moderate & duration=subacute",
    })
    rules.append({
        "score": 2, "dept": "Dermatology",
        "degree": min(_bool_deg(bool(sx.get("rash"))),
                      max(deg["fever"]["moderate"], 0.0)),
        "why": "rash & fever=moderate",
    })

    # Routine
    rules.append({
        "score": 1, "dept": "Family Medicine",
        "degree": min(_bool_deg(bool(sx.get("cough"))),
                      max(deg["fever"]["low"], 0.0)),
        "why": "cough & fever=low",
    })
    # "no fever" approximation: if any fever membership >0 then considered fever present
    fever_present = (deg["fever"]["low"] + deg["fever"]["moderate"] + deg["fever"]["high"]) > 0.0
    rules.append({
        "score": 1, "dept": "Dermatology",
        "degree": min(_bool_deg(bool(sx.get("rash"))),
                      1.0 if not fever_present else 0.0),
        "why": "rash & no fever",
    })

    # Aggregate
    agg = {1: {"deg": 0.0}, 2: {"deg": 0.0}, 3: {"deg": 0.0}}
    top_rule = None
    for r in rules:
        d = float(r["degree"])
        if d > agg[r["score"]]["deg"]:
            agg[r["score"]]["deg"] = d
        if top_rule is None or d > float(top_rule["degree"]) or (d == float(top_rule["degree"]) and r["score"] > top_rule["score"]):
            top_rule = r

    # Choose class by highest degree, break ties by higher score
    best_score = 1
    if agg[2]["deg"] > agg[best_score]["deg"]:
        best_score = 2
    if agg[3]["deg"] > agg[best_score]["deg"]:
        best_score = 3

    # Escalations
    explanations: List[str] = []
    try:
        age_num = int(age) if age is not None else None
    except Exception:
        age_num = None

    # Age > 70 with chest symptoms => escalate
    if age_num is not None and age_num > 70 and (bool(sx.get("chest_pain")) or bool(sx.get("short_breath"))):
        best_score = min(3, best_score + 1)
        explanations.append("age > 70 with chest symptoms → escalated")

    # Age < 5 with high fever => escalate
    if age_num is not None and age_num < 5 and deg["fever"]["high"] > 0.4:
        best_score = min(3, best_score + 1)
        explanations.append("age < 5 with high fever → escalated")

    triage = PRIORITY[best_score - 1]

    # Department: prefer strongest rule in the chosen class
    department = "Family Medicine"
    if top_rule and PRIORITY[top_rule["score"] - 1] == triage and float(top_rule["degree"]) > 0.0:
        department = top_rule["dept"]

    why_list: List[str] = []
    if top_rule and float(top_rule["degree"]) > 0.0:
        why_list.append(f'{top_rule["why"]} (μ={float(top_rule["degree"]):.2f})')
    why_list.extend(explanations)
    if not why_list:
        why_list.append("no strong rules matched")

    next_steps = (
        "Proceed to Emergency Room immediately."
        if triage == "Emergency"
        else "Book an appointment within 24–48 hours."
        if triage == "Urgent"
        else "Self-care and routine appointment as needed."
    )

    return {
        "triage": triage,
        "department": department,
        "explanations": why_list,
        "next_steps": next_steps,
    }
