"""API adapter for Al-Ridwan Arabic Rules app.
Uses the official CAMeL-Lab CamelParser CLI; it does not fabricate results.
"""
from __future__ import annotations
import os, re, subprocess, threading
from pathlib import Path
from typing import Any
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent
PARSER_DIR = Path(os.getenv("CAMEL_PARSER_DIR", ROOT / "camel_parser"))
CLI = PARSER_DIR / "text_to_conll_cli.py"
MODEL = os.getenv("CAMEL_MODEL", "ud")
INPUT_FORMAT = os.getenv("CAMEL_INPUT_FORMAT", "text")
TIMEOUT = int(os.getenv("PARSER_TIMEOUT", "100"))
MAX_CHARS = int(os.getenv("MAX_TEXT_CHARS", "2500"))
RUN_LOCK = threading.Semaphore(max(1, int(os.getenv("PARSER_CONCURRENCY", "1"))))

app = FastAPI(title="Al-Ridwan Arabic Analysis API", version="1.0.0")
origins = [x.strip() for x in os.getenv("ALLOWED_ORIGINS", "*").split(",") if x.strip()]
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_credentials=False,
                   allow_methods=["GET", "POST", "OPTIONS"], allow_headers=["*"])

class AnalyzeRequest(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_CHARS)
    tables: bool = True

REL_AR = {
    "root": "المسند إليه الرئيس في بنية الجملة (رأس الإسناد)",
    "nsubj": "فاعل أو مبتدأ بحسب نوع الجملة والسياق",
    "nsubj:pass": "نائب فاعل",
    "obj": "مفعول به",
    "iobj": "مفعول به غير مباشر / متمم للفعل",
    "ccomp": "جملة متممة في محل نصب أو بحسب العامل",
    "xcomp": "متمم فعلي مرتبط بالعامل",
    "advcl": "جملة أو تركيب ظرفي متعلق بالفعل",
    "acl": "صلة أو جملة وصفية متعلقة بالاسم",
    "amod": "نعت أو صفة تابع للاسم",
    "det": "محدد / أداة تعريف مرتبطة بالاسم",
    "case": "حرف جر أو علامة علاقة إعرابية؛ يراجع فصل اللواصق",
    "obl": "اسم مجرور أو ظرف / متعلق بالفعل بحسب السياق",
    "nmod": "مضاف إليه أو متمم اسمي بحسب السياق",
    "conj": "معطوف يتبع المعطوف عليه في الإعراب",
    "cc": "حرف عطف",
    "mark": "أداة ربط أو نصب/جزم بحسب الأداة",
    "aux": "فعل مساعد أو ناسخ بحسب السياق",
    "cop": "رابط / فعل ناسخ بحسب السياق",
    "neg": "أداة نفي",
    "vocative": "منادى أو أداة نداء بحسب التحليل",
    "appos": "بدل أو عطف بيان بحسب السياق",
    "flat": "مركب اسمي ثابت / تابع في الاسم",
    "compound": "جزء من مركب لغوي",
    "parataxis": "تركيب مجاور يحتاج إلى مراجعة السياق",
    "punct": "علامة ترقيم لا محل لها من الإعراب",
}
POS_AR = {
    "NOUN":"اسم", "PROPN":"اسم علم", "PRON":"ضمير", "VERB":"فعل",
    "AUX":"فعل مساعد/ناسخ", "ADJ":"صفة", "ADV":"ظرف", "ADP":"حرف جر",
    "DET":"أداة تعريف", "CCONJ":"حرف عطف", "SCONJ":"أداة ربط",
    "PART":"حرف", "NUM":"عدد", "INTJ":"اسم فعل/أداة", "PUNCT":"علامة ترقيم",
    "X":"غير محدد صرفيًا"
}
CASE_AR = {"Nom":"الرفع", "Acc":"النصب", "Gen":"الجر", "Voc":"النداء"}
MOOD_AR = {"Ind":"الرفع", "Sub":"النصب", "Jus":"الجزم", "Imp":"الأمر"}

def parse_feats(raw: str) -> dict[str, str]:
    out = {}
    if not raw or raw == "_": return out
    for item in raw.split("|"):
        if "=" in item:
            k, v = item.split("=", 1); out[k] = v
    return out

def decode_conllu(stdout: str) -> list[dict[str, Any]]:
    words = []
    for line in stdout.splitlines():
        line = line.strip()
        if not line or line.startswith("#"): continue
        cols = line.split("\t")
        if len(cols) < 8: continue
        token_id, form, lemma, upos, xpos, feats_raw, head, deprel = cols[:8]
        if not token_id.isdigit(): continue  # skip multiword/empty nodes
        feats = parse_feats(feats_raw)
        rel = deprel.split(":", 1)[0]
        role = REL_AR.get(deprel, REL_AR.get(rel, "علاقة نحوية لم تُحوّل إلى حكم إعرابي قطعي"))
        details = [role]
        case = CASE_AR.get(feats.get("Case"))
        mood = MOOD_AR.get(feats.get("Mood"))
        if case: details.append("علامة/حالة الاسم في التحليل الصرفي: " + case)
        if mood: details.append("حالة الفعل: " + mood)
        if feats.get("Gender"): details.append("الجنس: " + ("مذكر" if feats["Gender"] == "Masc" else "مؤنث" if feats["Gender"] == "Fem" else feats["Gender"]))
        if feats.get("Number"): details.append("العدد: " + {"Sing":"مفرد","Dual":"مثنى","Plur":"جمع"}.get(feats["Number"], feats["Number"]))
        if feats.get("Person"): details.append("الشخص: " + feats["Person"])
        if feats.get("Voice"): details.append("البناء: " + {"Act":"للمعلوم","Pass":"للمجهول"}.get(feats["Voice"], feats["Voice"]))
        pos = POS_AR.get(upos, upos)
        if upos == "PUNCT": details = ["علامة ترقيم"]
        word = {"w": form, "i": int(token_id), "sub": pos, "pos": ("فعل" if upos in ("VERB","AUX") else "حرف" if upos in ("ADP","DET","CCONJ","SCONJ","PART") else "اسم"),
                "i3rab": "؛ ".join(details), "root": "", "wazn": "", "sarf": ("اللمّة: " + lemma if lemma and lemma != "_" else "") + ("؛ السمات: " + feats_raw if feats_raw and feats_raw != "_" else ""),
                "why": "هذه علاقة اعتماد صرفي/نحوي آلية، وليست وحدها حكمًا إعرابيًا مدرسيًا نهائيًا. راجع السياق والتشكيل."}
        words.append(word)
    return words

@app.get("/health")
def health():
    return {"ok": CLI.exists(), "service": "al-ridwan-camelparser", "model": MODEL,
            "parser_ready": CLI.exists(), "message": "parser files found" if CLI.exists() else "CamelParser is not installed"}

@app.post("/api/analyze")
def analyze(req: AnalyzeRequest):
    text = req.text.strip()
    if not text: raise HTTPException(422, "النص فارغ")
    if not CLI.exists(): raise HTTPException(503, "محرك CAMeLParser غير مثبت على الخادم")
    cmd = [os.getenv("PYTHON_BIN", "python"), str(CLI), "-f", INPUT_FORMAT, "-m", MODEL, "-s", text]
    try:
        with RUN_LOCK:
            proc = subprocess.run(cmd, cwd=str(PARSER_DIR), capture_output=True, text=True,
                                  encoding="utf-8", errors="replace", timeout=TIMEOUT, check=False)
    except subprocess.TimeoutExpired:
        raise HTTPException(504, "استغرق التحليل وقتًا أطول من الحد المسموح؛ أعد المحاولة")
    except Exception as exc:
        raise HTTPException(503, "تعذر تشغيل محرك التحليل: " + str(exc)[:220])
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "Parser failed")[-1200:]
        raise HTTPException(502, "فشل محرك التحليل: " + detail)
    words = decode_conllu(proc.stdout)
    if not words:
        raise HTTPException(502, "لم يُرجع المحرك تحليلًا قابلًا للقراءة؛ لم يتم إنشاء نتيجة تخمينية")
    root_word = next((w for w in words if "رأس الإسناد" in w["i3rab"]), words[0])
    kind = "فعلية" if root_word["pos"] == "فعل" else "اسمية/غير محددة"
    notes = ["المصدر: CAMeLParser؛ تحليل صرفي وعلاقات اعتماد آلية.",
             "لا يساوي تحليل الاعتماد وحده الإعراب المدرسي الكامل؛ قد تتعدد الأوجه الإعرابية، ولا سيما في الجمل غير المشكولة.",
             "تم إرجاع السمات التي أنتجها النموذج فقط؛ لم تُخترع حركات إعرابية أو جذور غير متاحة."]
    if any(w["sub"] == "غير محدد صرفيًا" for w in words): notes.append("توجد كلمات لم يحسم النموذج فئتها الصرفية.")
    return {"kind": kind, "words": words, "jumal": [], "notes": notes,
            "engine": "CAMeLParser", "model": MODEL, "format": "dependency-analysis"}
