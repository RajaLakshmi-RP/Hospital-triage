# backend/main.py
# FastAPI service: LLM-assisted extraction + knowledge base + fuzzy triage
# Run with: uvicorn main:app --reload --port 5001

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pathlib import Path
from typing import Any, Dict, Optional, List
import os, json, re

# -------- OpenAI client (optional) --------
try:
    from openai import OpenAI
except Exception:
    OpenAI = None  # type: ignore

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY") or os.getenv("OPENAI_APIKEY") or os.getenv("OPENAI_KEY")
client = None
if OpenAI and OPENAI_API_KEY:
    client = OpenAI(api_key=OPENAI_API_KEY)
    print("OpenAI client configured for /triage/nlp")
else:
    print("OPENAI_API_KEY missing or openai not installed — /triage/nlp will be disabled.")

# -------- Fuzzy logic engine --------
from fuzzy import fuzzy_triage  # expects: def fuzzy_triage(payload) -> {triage, department, explanations, next_steps}

app = FastAPI(title="Hospital Triage (KB + Fuzzy + LLM)")

# CORS for the React app (http://localhost:3000)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -------- Knowledge Base --------
KB: Dict[str, Any] = {}

def load_kb():
    global KB
    path = Path(__file__).parent / "kb.json"
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            KB = json.load(f)
        print(f"KB loaded: {len(KB.get('categories', []))} categories, {len(KB.get('hard_red_flags', []))} red flags.")
    else:
        KB = {"categories": [], "hard_red_flags": []}
        print("KB file not found; continuing with empty KB.")

@app.on_event("startup")
def _startup():
    load_kb()

# -------- Models --------
class NLPRequest(BaseModel):
    text: str

class FormRequest(BaseModel):
    age: Optional[int] = None
    category: str
    symptom_id: str
    severity: Dict[str, float] = {}
    fever_c: Optional[float] = None
    duration_days: Optional[int] = 0
    other_text: Optional[str] = None

# Map form symptom IDs to boolean flags used by fuzzy engine
SYM_TO_FLAGS = {
    "chest_pain": ["chest_pain"],
    "palpitations": [],
    "syncope": [],
    "leg_swelling": [],
    "short_breath": ["short_breath"],
    "cough": ["cough"],
    "wheeze": [],
    "hemoptysis": [],
    "low_spo2": [],
    "headache": ["headache"],
    "migraine": ["headache"],
    "stroke_signs": ["headache"],  # fuzzy still sees headache; KB rules force Emergency
    "seizure": [],
    "confusion_acute": [],
    "head_injury": [],
    "abdominal_pain": ["abdominal_pain"],
    "vomiting": [],
    "vomiting_blood": ["abdominal_pain"],
    "black_stools": ["abdominal_pain"],
    "diarrhea_bloody": [],
    "constipation_severe": [],
    "jaundice": [],
    "rlq_pain_fever": ["abdominal_pain"],
    "rash": ["rash"],
    "cellulitis": ["rash"],
    "wound_infected": ["rash"],
    "allergic_swelling": ["rash"],
    "burn_minor": ["rash"],
    "burn_severe": [],
    "eye_pain": [],
    "vision_loss": [],
    "flashes_floaters": [],
    "chemical_eye": [],
    "sore_throat": [],
    "ear_pain": [],
    "sinus_pain": [],
    "nosebleed_severe": [],
    "dental_abscess": [],
    "burning_urination": [],
    "flank_pain_fever": [],
    "urinary_retention": [],
    "hematuria": [],
    "pregnancy_bleeding": [],
    "pregnancy_abdominal_pain": [],
    "pelvic_pain_fever": [],
    "back_pain": [],
    "joint_pain_swelling": [],
    "fracture_suspected": [],
    "sprain_strain": [],
    "hyperglycemia": [],
    "hypoglycemia": [],
    "thyroid_swelling": [],
    "fever_unknown": [],
    "fatigue": [],
    "weight_loss_unintentional": [],
    "dehydration": [],
    "heat_stroke": [],
    "hypothermia": [],
    "suicidal_ideation": [],
    "homicidal_ideation": [],
    "psychosis_acute": [],
    "anxiety_panic": [],
    "depression_moderate": [],
    "rtc": [],
    "fall_height": [],
    "penetrating_injury": [],
    "severe_bleeding": [],
    "smoke_inhalation": [],
    "head_injury_loc": [],
    "spinal_injury_suspected": [],
    "overdose_suspected": [],
    "chemical_exposure": [],
    "carbon_monoxide": [],
    "infant_fever_high": [],
    "dehydration_child": [],
    "rash_nonblanching": [],
    "croup": []
}

# -------- Ranking & helpers --------
TRIAGE_RANK = {"Routine": 1, "Urgent": 2, "Emergency": 3}

def or_merge(dst: Dict[str, Any], src: Dict[str, Any]):
    """OR-merge booleans, overwrite scalars, recurse dicts."""
    for k, v in src.items():
        if isinstance(v, dict):
            dst.setdefault(k, {})
            or_merge(dst[k], v)
        elif isinstance(v, bool):
            dst[k] = bool(dst.get(k, False) or v)
        else:
            dst[k] = v

def _parse_age(text: str) -> Optional[int]:
    # crude patterns: "72 year old", "72yo", "72 y/o", "age 72"
    m = re.search(r'\b(?:age\s*)?(\d{1,3})\s*(?:yo|y/o|yr|yrs|years?|year old)\b', text)
    if m:
        try:
            val = int(m.group(1))
            return val if 0 <= val < 130 else None
        except:
            return None
    return None

def _extract_heuristics(text: str) -> Dict[str, Any]:
    """Heuristic extractor used when LLM is absent or to augment it."""
    txt = text.lower()

    def any_in(words: List[str]) -> bool:
        return any(w in txt for w in words)

    out = {
        "age": _parse_age(txt),
        "symptoms": {
            "chest_pain": any_in(["chest pain", "chest pressure", "tight chest", "pressure in chest", "angina", "chest discomfort"]),
            "short_breath": any_in([
                "shortness of breath", "short of breath", "breathless", "difficulty breathing",
                "trouble breathing", "dyspnea", "can't breathe", "cannot breathe", "breathing issues", "breathing problem"
            ]),
            "headache": any_in(["headache", "severe head pain", "migraine"]),
            "abdominal_pain": any_in(["abdominal pain", "stomach pain", "belly pain", "tummy pain", "abd pain"]),
            "cough": "cough" in txt or "coughing" in txt,
            "rash": any_in(["rash", "hives", "urticaria", "skin eruption"])
        },
        "severity": {"pain": 0.0, "fatigue": 0.0},
        "fever_c": None,
        "duration_days": 0
    }

    # pain x/10
    m_pain = re.search(r'(\d{1,2})\s*/\s*10', txt)
    if m_pain:
        out["severity"]["pain"] = float(min(10, int(m_pain.group(1))))

    # temperature (e.g., 38.2C, 100F, temp 38.2 c)
    m_temp = re.search(r'(?:temp(?:erature)?|fever)[^\d]{0,6}(\d+(?:\.\d+)?)\s*°?\s*([cf])?', txt)
    if not m_temp:
        m_temp = re.search(r'(\d+(?:\.\d+)?)\s*°?\s*([cf])\b', txt)
    if m_temp:
        val = float(m_temp.group(1))
        unit = (m_temp.group(2) or "c").lower()
        out["fever_c"] = round((val - 32) * 5/9, 1) if unit == "f" else val

    # duration
    if "since yesterday" in txt or re.search(r'\byesterday\b', txt):
        out["duration_days"] = 1
    m_days = re.search(r'for\s+(\d+)\s*day', txt)
    if m_days:
        out["duration_days"] = int(m_days.group(1))
    m_hours = re.search(r'for\s+(\d+)\s*hour', txt)
    if m_hours and not m_days:
        hrs = int(m_hours.group(1))
        out["duration_days"] = max(1, round(hrs / 24))

    return out

def extract_from_text(text: str) -> Dict[str, Any]:
    """
    Use LLM (if configured) to produce structured data, then OR-augment with heuristics.
    Returns normalized payload for fuzzy_triage.
    """
    text = (text or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="text is required")

    heur = _extract_heuristics(text)
    extracted = None

    if client:
        schema_hint = """
Return ONLY a compact JSON object with these keys:
{
  "age": number|null,
  "symptoms": {
    "chest_pain": boolean,
    "short_breath": boolean,
    "headache": boolean,
    "abdominal_pain": boolean,
    "cough": boolean,
    "rash": boolean
  },
  "severity": { "pain": number, "fatigue": number },
  "fever_c": number|null,
  "duration_days": number|null
}
Only output valid JSON with those keys.
""".strip()

        prompt = f'Patient free-text:\n"""{text}"""\n\n{schema_hint}'
        try:
            r = client.chat.completions.create(
                model="gpt-4o-mini",
                temperature=0,
                messages=[
                    {"role": "system", "content": "You extract clinical cues into a strict JSON schema."},
                    {"role": "user", "content": prompt},
                ],
            )
            raw = (r.choices[0].message.content or "{}").strip()
            try:
                extracted = json.loads(raw)
            except Exception:
                start, end = raw.find("{"), raw.rfind("}")
                extracted = json.loads(raw[start:end+1]) if start >= 0 and end >= 0 else {}
        except Exception:
            extracted = None  # fall back to heuristics

    # normalize & merge
    def _num(x):
        try: return float(x)
        except: return None

    base = {
        "age": heur.get("age"),
        "symptoms": dict(heur.get("symptoms", {})),
        "severity": {"pain": float(heur.get("severity", {}).get("pain", 0) or 0), "fatigue": float(heur.get("severity", {}).get("fatigue", 0) or 0)},
        "fever_c": heur.get("fever_c"),
        "duration_days": int(heur.get("duration_days") or 0),
    }

    if extracted:
        merged = {
            "age": base["age"] if base["age"] is not None else (int(extracted.get("age")) if str(extracted.get("age", "")).isdigit() else None),
            "symptoms": dict(base["symptoms"]),
            "severity": dict(base["severity"]),
            "fever_c": base["fever_c"] if base["fever_c"] is not None else _num(extracted.get("fever_c")),
            "duration_days": base["duration_days"] or int(extracted.get("duration_days") or 0),
        }
        or_merge(merged["symptoms"], extracted.get("symptoms", {}))
        for k in ("pain", "fatigue"):
            merged["severity"][k] = float(max(float(merged["severity"].get(k, 0) or 0), float(extracted.get("severity", {}).get(k, 0) or 0)))
        base = merged

    return base

# ---- KB helpers / policy overlays ----
def kb_baseline_from_flags(symptoms_flags: Dict[str, bool], kb: Dict[str, Any]):
    """
    Inspect TRUE symptoms and return the strongest (dept, baseline_triage).
    """
    best = None  # (rank, dept, level)
    for cat in kb.get("categories", []):
        for s in cat.get("symptoms", []):
            sid = s.get("id")
            if not sid:
                continue
            if symptoms_flags.get(sid):
                level = s.get("default_triage")
                dept  = s.get("dept")
                if not level or not dept:
                    continue
                rank = TRIAGE_RANK.get(level, 1)
                if best is None or rank > best[0]:
                    best = (rank, dept, level)
    if best:
        return best[1], best[2]  # dept, level
    return None, None

def apply_policy_overrides(payload: Dict[str, Any], result: Dict[str, Any]) -> Dict[str, Any]:
    """
    Overlay additional safety policies on top of fuzzy result:
    - Chest pain with pain >=4 ⇒ at least Urgent, Cardiology (unless already Emergency)
    - Apply KB baseline (dept/triage) if stronger than fuzzy
    - Ensure explanations & next_steps are present and ASCII-friendly
    """
    out = dict(result)
    symptoms = payload.get("symptoms", {}) or {}
    severity = payload.get("severity", {}) or {}
    age = payload.get("age")
    pain = float(severity.get("pain") or 0.0)

    # Chest pain safety net: if not Emergency, make at least Urgent Cardiology for pain >=4
    if out.get("triage") != "Emergency" and symptoms.get("chest_pain") and pain >= 4:
        if TRIAGE_RANK.get(out.get("triage"), 1) < TRIAGE_RANK["Urgent"]:
            out["triage"] = "Urgent"
            out["department"] = "Cardiology"
            out["explanations"] = (out.get("explanations") or []) + ["chest pain with moderate/severe pain"]
            out["next_steps"] = "Book an appointment within 24-48 hours."

    # KB baseline bump (based on symptom flags)
    kb_dept, kb_level = kb_baseline_from_flags(symptoms, KB)
    if kb_level:
        if TRIAGE_RANK[kb_level] > TRIAGE_RANK.get(out.get("triage"), 1):
            out["triage"] = kb_level
            out["department"] = kb_dept or out.get("department")
        if out.get("department") == "Family Medicine" and kb_dept:
            out["department"] = kb_dept
        ex = out.get("explanations") or []
        ex.append(f"KB baseline applied: dept={kb_dept}, baseline={kb_level}")
        out["explanations"] = ex

    # Age escalation guard (>=70 with chest symptoms ⇒ Emergency Cardiology)
    try:
        if age is not None and int(age) >= 70 and (symptoms.get("chest_pain") or symptoms.get("short_breath")):
            out["triage"] = "Emergency"
            out["department"] = "Cardiology"
            out["explanations"] = (out.get("explanations") or []) + ["age ≥ 70 with chest symptoms"]
            out["next_steps"] = "Proceed to Emergency Room immediately."
    except:
        pass

    # Normalize next_steps dash
    if out.get("triage") == "Urgent" and out.get("next_steps", "").startswith("Book an appointment within 24"):
        out["next_steps"] = "Book an appointment within 24-48 hours."

    if not out.get("explanations"):
        out["explanations"] = ["no strong rules matched"]

    return out

# -------- Routes --------
@app.get("/health")
def health():
    return {"ok": True}

@app.get("/kb")
def get_kb():
    """Return minimal KB for frontend dropdowns."""
    cats = []
    for c in KB.get("categories", []):
        cats.append({
            "id": c["id"],
            "label": c["label"],
            "symptoms": [{"id": s["id"], "label": s["label"]} for s in c.get("symptoms", [])],
        })
    return {"categories": cats}

@app.post("/triage/nlp")
def triage_nlp(req: NLPRequest):
    payload = extract_from_text(req.text)

    # ----- KB baseline from present symptoms -----
    present_flags = [k for k, v in payload.get("symptoms", {}).items() if v]
    order = {"Routine": 1, "Urgent": 2, "Emergency": 3}

    kb_triage = "Routine"
    kb_dept: Optional[str] = None
    hard_reason: Optional[str] = None

    # Pick the most serious default across all matched KB symptoms
    for c in KB.get("categories", []):
        for s in c.get("symptoms", []):
            if s["id"] in present_flags:
                t = s.get("default_triage", "Routine")
                d = s.get("dept")
                if order[t] > order[kb_triage]:
                    kb_triage = t
                    kb_dept = d

    # Hard red flags
    def _has(flag: str) -> bool:
        return bool(payload.get("symptoms", {}).get(flag, False))

    for rf in KB.get("hard_red_flags", []):
        all_req = rf.get("require", [])
        any_req = rf.get("require_any", [])
        match = (all(_has(f) for f in all_req) if all_req else False) or \
                (any(_has(f) for f in any_req) if any_req else False)
        if match:
            kb_triage = "Emergency"
            kb_dept = rf.get("dept", kb_dept)
            hard_reason = rf.get("why")
            break

    # Age-based escalation for chest symptoms
    age = payload.get("age")
    try:
        if age is not None and int(age) > 70 and (_has("chest_pain") or _has("short_breath")):
            kb_triage = "Emergency"
            kb_dept = kb_dept or "Cardiology"
            hard_reason = hard_reason or "age > 70 with chest symptoms"
    except Exception:
        pass

    # ----- Fuzzy engine -----
    fuzzy_out = fuzzy_triage(payload)

    # ASCII-only step strings to avoid mojibake in some shells
    def steps_for(level: str) -> str:
        return "Proceed to Emergency Room immediately." if level == "Emergency" \
            else "Book an appointment within 24-48 hours." if level == "Urgent" \
            else "Self-care and routine appointment as needed."

    # ----- Choose more serious of (KB vs Fuzzy) -----
    if order[kb_triage] > order[fuzzy_out["triage"]]:
        final = {
            "triage": kb_triage,
            "department": kb_dept or fuzzy_out["department"],
            "explanations": ([hard_reason] if hard_reason else []) + [
                f"KB baseline applied: dept={kb_dept}, baseline={kb_triage}"
            ],
            "next_steps": steps_for(kb_triage),
        }
    else:
        final = dict(fuzzy_out)  # copy
        # prepend any hard reason we detected
        if hard_reason and hard_reason not in final.get("explanations", []):
            final["explanations"] = [hard_reason] + final.get("explanations", [])

    # ----- Ensure explanations are never empty (friendly fallback) -----
    def sev_label(x: float) -> str:
        try:
            x = float(x or 0)
        except Exception:
            x = 0
        return "severe" if x >= 7 else "moderate" if x >= 4 else "mild"

    if not final.get("explanations"):
        fallbacks: List[str] = []
        if _has("chest_pain"):
            fallbacks.append(f"chest pain with {sev_label(payload.get('severity', {}).get('pain', 0))} pain")
        if _has("short_breath"):
            fallbacks.append("shortness of breath present")
        # Note: include useful KB context if it didn’t outrank fuzzy
        if kb_dept and kb_triage:
            fallbacks.append(f"KB baseline applied: dept={kb_dept}, baseline={kb_triage}")
        final["explanations"] = [r for r in fallbacks if r][:3]

    # Optional de-noise: drop generic line if others exist
    if final.get("explanations"):
        final["explanations"] = [
            e for e in final["explanations"]
            if e and e.lower() != "no strong rules matched"
        ]

    return {
        "extracted": payload,
        "triage": final,
        "kb": {"dept": kb_dept, "baseline": kb_triage}
    }


@app.post("/triage/form")
def triage_form(req: FormRequest):
    # 1) Build base payload from dropdown selection
    payload: Dict[str, Any] = {
        "age": req.age,
        "symptoms": {},
        "severity": req.severity or {},
        "fever_c": req.fever_c,
        "duration_days": req.duration_days or 0
    }
    for flag in SYM_TO_FLAGS.get(req.symptom_id, []):
        payload["symptoms"][flag] = True

    # 2) KB defaults for dept/triage
    kb_dept = None
    kb_triage = "Routine"
    for c in KB.get("categories", []):
        if c["id"] == req.category:
            for s in c.get("symptoms", []):
                if s["id"] == req.symptom_id:
                    kb_dept = s.get("dept")
                    kb_triage = s.get("default_triage", "Routine")
                    break

    # 3) If "Other" free text provided, extract and OR-merge
    if (req.other_text or "").strip():
        ext = extract_from_text(req.other_text or "")
        merged = {
            "age": payload["age"] if payload["age"] is not None else ext.get("age"),
            "symptoms": dict(payload["symptoms"]),
            "severity": dict(payload["severity"]),
            "fever_c": payload["fever_c"] if payload["fever_c"] is not None else ext.get("fever_c"),
            "duration_days": payload["duration_days"] or ext.get("duration_days") or 0
        }
        or_merge(merged["symptoms"], ext.get("symptoms", {}))
        for k in ("pain", "fatigue"):
            merged["severity"][k] = float(max(float(merged["severity"].get(k, 0) or 0), float(ext.get("severity", {}).get(k, 0) or 0)))
        payload = merged

    # 4) KB hard red flags (force Emergency if matched)
    def _has(flag: str) -> bool:
        return bool(payload["symptoms"].get(flag, False))

    hard_reason = None
    for rf in KB.get("hard_red_flags", []):
        all_req = rf.get("require", [])
        any_req = rf.get("require_any", [])
        ok = (all(_has(f) for f in all_req) if all_req else False) or (any(_has(f) for f in any_req) if any_req else False)
        if ok:
            kb_triage = "Emergency"
            kb_dept = rf.get("dept", kb_dept)
            hard_reason = rf.get("why")
            break

    # Age escalation for chest symptoms
    try:
        if payload.get("age") is not None and int(payload["age"]) >= 70 and (_has("chest_pain") or _has("short_breath")):
            kb_triage = "Emergency"
            kb_dept = kb_dept or "Cardiology"
            hard_reason = hard_reason or "age ≥ 70 with chest symptoms"
    except:
        pass

    # 5) Fuzzy engine on merged payload
    fuzzy_out = fuzzy_triage(payload)

    # 6) Use stronger of (KB baseline) vs (fuzzy), then apply policy overlays to final
    order = TRIAGE_RANK
    kb_choice = {
        "triage": kb_triage,
        "department": kb_dept or fuzzy_out["department"],
        "explanations": ([hard_reason] if hard_reason else []),
        "next_steps": "Proceed to Emergency Room immediately." if kb_triage == "Emergency"
                      else "Book an appointment within 24-48 hours." if kb_triage == "Urgent"
                      else "Self-care and routine appointment as needed."
    }

    base_final = kb_choice if order.get(kb_choice["triage"], 1) > order.get(fuzzy_out["triage"], 1) else fuzzy_out
    if base_final is kb_choice and kb_dept:
        # add explicit explanation of KB baseline usage
        base_final["explanations"] = (base_final.get("explanations") or []) + [f"KB baseline applied: dept={kb_dept}, baseline={kb_triage}"]

    # 7) Apply general safety overlays (chest pain net, dept fixups, dash normalization)
    final = apply_policy_overrides(payload, base_final)

    return {
        "extracted": payload,
        "triage": final,
        "kb": {"dept": kb_dept, "baseline": kb_triage}
    }
