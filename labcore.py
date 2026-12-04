"""labcore.py — ตรรกะทางตัวเลขของ LabLens (ใช้ร่วมกันทั้งตัวสร้างข้อมูลและตัวระบบ)

ทุกอย่างในไฟล์นี้เป็นโค้ดธรรมดา ไม่เรียก LLM:
- รายการตรวจมาตรฐาน + ชื่อเรียกอื่น (synonyms)
- แปลงหน่วย
- คำนวณ eGFR (CKD-EPI 2021)
- ตัดสิน สูง/ปกติ/ต่ำ จากค่าอ้างอิงในใบ
- ตรวจค่าวิกฤต
- ตัดสินแนวโน้มระหว่างสองปี

หมายเหตุ: ค่าอ้างอิงใน FALLBACK_RANGES เป็นค่าตัวอย่างสำหรับโปรเจกต์สังเคราะห์
ไม่ใช่เกณฑ์ทางการแพทย์ กลุ่มต้องตรวจสอบและใส่แหล่งอ้างอิงก่อนใช้จริง
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Optional

# ---------------------------------------------------------------------------
# รายการตรวจมาตรฐาน
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TestDef:
    code: str
    name_en: str
    name_th: str
    canonical_unit: str
    decimals: int  # จำนวนทศนิยมที่พิมพ์ในหน่วยมาตรฐาน


TESTS: dict[str, TestDef] = {
    t.code: t
    for t in [
        TestDef("GLU", "Fasting Plasma Glucose", "น้ำตาลในเลือด", "mg/dL", 0),
        TestDef("HBA1C", "Hemoglobin A1c", "น้ำตาลสะสม", "%", 1),
        TestDef("CHOL", "Total Cholesterol", "คอเลสเตอรอลรวม", "mg/dL", 0),
        TestDef("HDL", "HDL Cholesterol", "ไขมันดี", "mg/dL", 0),
        TestDef("LDL", "LDL Cholesterol", "ไขมันเลว", "mg/dL", 0),
        TestDef("TG", "Triglyceride", "ไตรกลีเซอไรด์", "mg/dL", 0),
        TestDef("BUN", "Blood Urea Nitrogen", "ยูเรียไนโตรเจน", "mg/dL", 0),
        TestDef("CREA", "Creatinine", "ครีเอตินิน", "mg/dL", 2),
        TestDef("EGFR", "eGFR (CKD-EPI 2021)", "อัตราการกรองของไต", "mL/min/1.73m2", 0),
        TestDef("AST", "AST (SGOT)", "เอนไซม์ตับ AST", "U/L", 0),
        TestDef("ALT", "ALT (SGPT)", "เอนไซม์ตับ ALT", "U/L", 0),
        TestDef("URIC", "Uric Acid", "กรดยูริก", "mg/dL", 1),
        TestDef("NA", "Sodium", "โซเดียม", "mmol/L", 0),
        TestDef("K", "Potassium", "โพแทสเซียม", "mmol/L", 1),
    ]
}

# ชื่อเรียกอื่น → รหัสมาตรฐาน (ตัวพิมพ์เล็ก ไม่มีช่องว่างซ้ำ)
SYNONYMS: dict[str, str] = {
    # glucose
    "fbs": "GLU", "fpg": "GLU", "glucose": "GLU", "fasting blood sugar": "GLU",
    "fasting plasma glucose": "GLU", "glucose (fasting)": "GLU", "น้ำตาลในเลือด": "GLU",
    "น้ำตาลในเลือด (fbs)": "GLU", "ระดับน้ำตาล": "GLU",
    # hba1c
    "hba1c": "HBA1C", "hemoglobin a1c": "HBA1C", "a1c": "HBA1C", "น้ำตาลสะสม": "HBA1C",
    "น้ำตาลสะสม (hba1c)": "HBA1C", "glycated hemoglobin": "HBA1C",
    # lipids
    "chol": "CHOL", "cholesterol": "CHOL", "total cholesterol": "CHOL", "t-chol": "CHOL",
    "คอเลสเตอรอล": "CHOL", "คอเลสเตอรอลรวม": "CHOL", "คอเลสเตอรอลรวม (chol)": "CHOL",
    "hdl": "HDL", "hdl-c": "HDL", "hdl cholesterol": "HDL", "ไขมันดี": "HDL", "ไขมันดี (hdl)": "HDL",
    "ldl": "LDL", "ldl-c": "LDL", "ldl cholesterol": "LDL", "ไขมันเลว": "LDL", "ไขมันเลว (ldl)": "LDL",
    "tg": "TG", "triglyceride": "TG", "triglycerides": "TG", "ไตรกลีเซอไรด์": "TG",
    "ไตรกลีเซอไรด์ (tg)": "TG",
    # kidney
    "bun": "BUN", "blood urea nitrogen": "BUN", "ยูเรียไนโตรเจน": "BUN", "ยูเรียไนโตรเจน (bun)": "BUN",
    "cr": "CREA", "crea": "CREA", "creatinine": "CREA", "ครีเอตินิน": "CREA",
    "ครีเอตินิน (cr)": "CREA", "serum creatinine": "CREA",
    "egfr": "EGFR", "egfr (ckd-epi 2021)": "EGFR", "อัตราการกรองของไต": "EGFR",
    "อัตราการกรองของไต (egfr)": "EGFR",
    # liver
    "ast": "AST", "sgot": "AST", "ast (sgot)": "AST", "เอนไซม์ตับ ast": "AST",
    "alt": "ALT", "sgpt": "ALT", "alt (sgpt)": "ALT", "เอนไซม์ตับ alt": "ALT",
    # uric
    "uric": "URIC", "uric acid": "URIC", "กรดยูริก": "URIC", "กรดยูริก (uric acid)": "URIC",
    # electrolytes
    "na": "NA", "sodium": "NA", "na+": "NA", "โซเดียม": "NA", "โซเดียม (na)": "NA",
    "k": "K", "potassium": "K", "k+": "K", "โพแทสเซียม": "K", "โพแทสเซียม (k)": "K",
}


def normalize_test_name(raw_name: str) -> Optional[str]:
    """จับคู่ชื่อตามที่พิมพ์ในใบกับรหัสมาตรฐาน คืน None ถ้าไม่รู้จัก"""
    key = re.sub(r"\s+", " ", raw_name.strip().lower())
    if key in SYNONYMS:
        return SYNONYMS[key]
    # ลองตัดวงเล็บออก แล้วลองเฉพาะในวงเล็บ
    no_paren = re.sub(r"\s*\(.*?\)\s*", " ", key).strip()
    if no_paren in SYNONYMS:
        return SYNONYMS[no_paren]
    for inner in re.findall(r"\((.*?)\)", key):
        if inner.strip() in SYNONYMS:
            return SYNONYMS[inner.strip()]
    return None


# ---------------------------------------------------------------------------
# แปลงหน่วย (ค่าคงที่มาตรฐานทางเคมีคลินิก — ตรวจกับตำราอีกครั้งก่อนส่งงาน)
# ---------------------------------------------------------------------------

# (code, from_unit, to_unit) -> factor ; ค่าใหม่ = ค่าเดิม × factor
_CONVERSIONS: dict[tuple[str, str, str], float] = {
    ("GLU", "mg/dL", "mmol/L"): 0.0555,
    ("CHOL", "mg/dL", "mmol/L"): 0.02586,
    ("HDL", "mg/dL", "mmol/L"): 0.02586,
    ("LDL", "mg/dL", "mmol/L"): 0.02586,
    ("TG", "mg/dL", "mmol/L"): 0.01129,
    ("CREA", "mg/dL", "umol/L"): 88.4,
}


def _norm_unit(u: str) -> str:
    u = u.strip().replace("µ", "u").replace("μ", "u").replace(" ", "").replace("²", "2")
    return {"mg/dl": "mg/dL", "mmol/l": "mmol/L", "umol/l": "umol/L", "u/l": "U/L", "iu/l": "U/L",
            "ml/min/1.73m2": "mL/min/1.73m2", "%": "%"}.get(u.lower(), u)


def convert_unit(code: str, value: float, from_unit: str, to_unit: str) -> float:
    """แปลงหน่วย ถ้าหน่วยเหมือนกันคืนค่าเดิม ถ้าไม่รู้จักการแปลงจะ raise ValueError"""
    f, t = _norm_unit(from_unit), _norm_unit(to_unit)
    if f == t:
        return value
    if (code, f, t) in _CONVERSIONS:
        return value * _CONVERSIONS[(code, f, t)]
    if (code, t, f) in _CONVERSIONS:
        return value / _CONVERSIONS[(code, t, f)]
    raise ValueError(f"ไม่รู้จักการแปลงหน่วย {code}: {from_unit} -> {to_unit}")


def to_canonical(code: str, value: float, unit: str) -> float:
    return convert_unit(code, value, unit, TESTS[code].canonical_unit)


# ---------------------------------------------------------------------------
# eGFR — CKD-EPI 2021 (Inker et al., NEJM 2021; National Kidney Foundation)
# ---------------------------------------------------------------------------

def compute_egfr(creatinine_mg_dl: float, age: int, sex: str) -> float:
    """sex: 'M' หรือ 'F' ; คืนค่า mL/min/1.73m2"""
    female = sex.upper().startswith("F")
    kappa = 0.7 if female else 0.9
    alpha = -0.241 if female else -0.302
    ratio = creatinine_mg_dl / kappa
    egfr = 142 * (min(ratio, 1) ** alpha) * (max(ratio, 1) ** -1.200) * (0.9938 ** age)
    if female:
        egfr *= 1.012
    return egfr


# ---------------------------------------------------------------------------
# ค่าอ้างอิงและ flag
# ---------------------------------------------------------------------------

# ค่าอ้างอิงสำรอง (หน่วยมาตรฐาน) ใช้เมื่อใบไม่ได้พิมพ์ค่าอ้างอิงมา — ค่าตัวอย่าง ต้องใส่แหล่งอ้างอิงก่อนใช้จริง
# (low, high) ; None = ไม่มีขอบด้านนั้น ; บางค่าต่างกันตามเพศ
FALLBACK_RANGES: dict[str, dict[str, tuple[Optional[float], Optional[float]]]] = {
    "GLU": {"*": (70, 99)},
    "HBA1C": {"*": (4.0, 5.6)},
    "CHOL": {"*": (None, 200)},
    "HDL": {"M": (40, None), "F": (50, None)},
    "LDL": {"*": (None, 130)},
    "TG": {"*": (None, 150)},
    "BUN": {"*": (7, 20)},
    "CREA": {"M": (0.7, 1.3), "F": (0.6, 1.1)},
    "EGFR": {"*": (60, None)},
    "AST": {"*": (None, 40)},
    "ALT": {"*": (None, 40)},
    "URIC": {"M": (3.4, 7.0), "F": (2.4, 5.7)},
    "NA": {"*": (136, 145)},
    "K": {"*": (3.5, 5.1)},
}


def get_fallback_range(code: str, sex: str) -> tuple[Optional[float], Optional[float]]:
    r = FALLBACK_RANGES[code]
    return r.get(sex.upper()[:1], r.get("*", (None, None)))


def flag(value: float, ref_low: Optional[float], ref_high: Optional[float]) -> str:
    """คืน 'H', 'L' หรือ 'N' (ค่าและค่าอ้างอิงต้องอยู่หน่วยเดียวกัน)"""
    if ref_high is not None and value > ref_high:
        return "H"
    if ref_low is not None and value < ref_low:
        return "L"
    return "N"


def parse_ref_text(text: str) -> tuple[Optional[float], Optional[float]]:
    """แปลงข้อความค่าอ้างอิงที่พิมพ์ในใบ เช่น '70-99', '< 200', '> 40', '≥ 60' """
    if text is None:
        return (None, None)
    t = text.replace("–", "-").replace("—", "-").replace(",", "").strip()
    if not t or t in {"-", "N/A"}:
        return (None, None)
    m = re.match(r"^\s*([\d.]+)\s*-\s*([\d.]+)\s*$", t)
    if m:
        return (float(m.group(1)), float(m.group(2)))
    m = re.match(r"^\s*(<|<=|≤)\s*([\d.]+)\s*$", t)
    if m:
        return (None, float(m.group(2)))
    m = re.match(r"^\s*(>|>=|≥)\s*([\d.]+)\s*$", t)
    if m:
        return (float(m.group(2)), None)
    return (None, None)


# ---------------------------------------------------------------------------
# ค่าวิกฤต — University of Chicago Medical Center Laboratories, Critical Value List (ผู้ใหญ่)
# หน่วยมาตรฐาน ; ค่าวิกฤตต่างกันได้ในแต่ละห้องแล็บ (Kost et al., 2024)
# ---------------------------------------------------------------------------

CRITICAL_LIMITS: dict[str, tuple[Optional[float], Optional[float]]] = {
    "GLU": (40, 500),   # mg/dL
    "K": (2.8, 6.2),    # mmol/L
    "NA": (120, 160),   # mmol/L
}


def check_critical(code: str, canonical_value: float) -> bool:
    if code not in CRITICAL_LIMITS:
        return False
    low, high = CRITICAL_LIMITS[code]
    return (low is not None and canonical_value < low) or (high is not None and canonical_value > high)


# ---------------------------------------------------------------------------
# แนวโน้ม
# ---------------------------------------------------------------------------

def _distance_outside(value: float, low: Optional[float], high: Optional[float]) -> float:
    if high is not None and value > high:
        return (value - high) / high
    if low is not None and value < low:
        return (low - value) / low
    return 0.0


def compare_history(code: str, old_value: float, new_value: float, sex: str,
                    stable_pct: float = 5.0) -> dict:
    """เทียบสองค่าในหน่วยมาตรฐาน

    direction: 'เพิ่มขึ้น' / 'ลดลง' / 'คงที่' (เปลี่ยนน้อยกว่า stable_pct %)
    status:    'ดีขึ้น' / 'แย่ลง' / 'คงที่' วัดจากระยะห่างจากช่วงค่าอ้างอิงสำรอง
    """
    change_pct = (new_value - old_value) / old_value * 100 if old_value else math.inf
    if abs(change_pct) < stable_pct:
        direction = "คงที่"
    else:
        direction = "เพิ่มขึ้น" if change_pct > 0 else "ลดลง"
    low, high = get_fallback_range(code, sex)
    d_old, d_new = _distance_outside(old_value, low, high), _distance_outside(new_value, low, high)
    if abs(d_new - d_old) < 0.02 or direction == "คงที่":
        status = "คงที่"
    else:
        status = "ดีขึ้น" if d_new < d_old else "แย่ลง"
    return {"direction": direction, "status": status, "change_pct": round(change_pct, 1)}
