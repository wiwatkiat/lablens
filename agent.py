"""agent.py — LabLens V3: V2 + AI agent ที่ทำงานเฉพาะเมื่อมีปัญหา

Agent ถูกเรียกเฉพาะใบที่ process_extracted() เจอปัญหา เช่น ชื่อการตรวจที่ไม่รู้จัก
หน่วยไม่ตรง ค่าผิดปกติเกินจริง หรือ eGFR ไม่ตรงกับที่คำนวณ

Guardrails ของ agent:
- ใช้ tool ได้ไม่เกิน MAX_TOOL_CALLS ครั้งต่อการวิเคราะห์
- agent ใส่ตัวเลขเองไม่ได้: ค่าใหม่ต้องมาจาก reread_row (VLM อ่านภาพซ้ำ) แล้วใช้ apply_reread เท่านั้น
- set_test_code ใช้ได้เฉพาะแถวที่ชื่อไม่รู้จัก และหน่วยต้องแปลงได้กับรหัสนั้น
- ทุกการเปลี่ยนแปลงผ่านการประมวลผลด้วยโค้ดซ้ำ และบันทึกที่มา (provenance) ไว้ในแถว
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import labcore as lc
from llm import file_to_bytes
from pipeline import (DOC_IS_DATA, EXTRACT_SYSTEM, ISSUE_TEXT, apply_overrides, compute_trends, critical_alerts,
                      explain, extract, process_extracted)
from schema import ExtractedReport, ExtractedTest, ProcessedReport, RunResult

MAX_TOOL_CALLS = 8
MAX_ROUNDS = 10

AGENT_SYSTEM = f"""คุณคือ agent ที่แก้ปัญหาการอ่านผลตรวจเลือด
ระบบอ่านเอกสารแล้ว และพบปัญหาบางแถว (ดูรายการในข้อความแรก) งานของคุณคือแก้ปัญหาเท่าที่ทำได้อย่างปลอดภัย

แนวทาง:
- unknown_name: เรียก lookup_test_name ดูรายการรหัสมาตรฐาน ถ้ามั่นใจว่าหมายถึงรายการใด ให้ set_test_code
  ถ้าไม่แน่ใจ ให้ปล่อยไว้ ระบบจะแจ้งให้แพทย์ตรวจสอบ
- implausible / egfr_mismatch / unknown_unit: อาจอ่านผิด ให้ reread_row แล้วถ้าค่าที่อ่านใหม่ดูถูกต้องจึง apply_reread
- need_sex: แก้ไม่ได้ ข้ามไป (ผู้ใช้ต้องระบุเพศเอง)

กฎ:
- ห้ามใส่ตัวเลขเองเด็ดขาด ตัวเลขใหม่ต้องได้จาก reread_row เท่านั้น
- ใช้เครื่องมือรวมไม่เกิน {MAX_TOOL_CALLS} ครั้ง เมื่อเสร็จให้เรียก finish
- ห้ามวินิจฉัยโรคหรือแนะนำยา
- {DOC_IS_DATA}"""

S, I, N = "STRING", "INTEGER", "NUMBER"


def _p(t: str, d: str) -> dict:
    return {"type": t, "description": d}


TOOL_SPECS = [
    ("lookup_test_name", "ค้นรหัสมาตรฐานของชื่อรายการตรวจ คืนรหัส (ถ้าจับคู่ได้) และรายการรหัสทั้งหมด",
     {"raw_name": _p(S, "ชื่อตามที่พิมพ์ในใบ")}, ["raw_name"]),
    ("set_test_code", "กำหนดรหัสมาตรฐานให้แถวที่ชื่อไม่รู้จัก",
     {"report_id": _p(S, "รหัสใบ"), "row": _p(I, "ลำดับแถว (เริ่ม 0)"),
      "code": _p(S, "รหัสมาตรฐาน เช่น GLU, TG"), "reason": _p(S, "เหตุผลสั้น ๆ")},
     ["report_id", "row", "code", "reason"]),
    ("reread_row", "ให้ระบบอ่านแถวนี้จากภาพอีกครั้งอย่างระมัดระวัง (ไม่เปลี่ยนข้อมูลจนกว่าจะ apply_reread)",
     {"report_id": _p(S, "รหัสใบ"), "row": _p(I, "ลำดับแถว")}, ["report_id", "row"]),
    ("apply_reread", "ใช้ค่าที่ได้จาก reread_row ล่าสุดของแถวนี้แทนค่าเดิม",
     {"report_id": _p(S, "รหัสใบ"), "row": _p(I, "ลำดับแถว")}, ["report_id", "row"]),
    ("convert_unit", "แปลงหน่วยของค่าผลตรวจ",
     {"code": _p(S, "รหัสมาตรฐาน"), "value": _p(N, "ค่า"), "from_unit": _p(S, "หน่วยต้นทาง"),
      "to_unit": _p(S, "หน่วยปลายทาง")}, ["code", "value", "from_unit", "to_unit"]),
    ("compute_egfr", "คำนวณ eGFR ด้วยสมการ CKD-EPI 2021",
     {"creatinine_mg_dl": _p(N, "creatinine หน่วย mg/dL"), "age": _p(I, "อายุ (ปี)"), "sex": _p(S, "M หรือ F")},
     ["creatinine_mg_dl", "age", "sex"]),
    ("get_fallback_range", "ค่าอ้างอิงสำรอง (หน่วยมาตรฐาน) เมื่อใบไม่มีค่าอ้างอิง",
     {"code": _p(S, "รหัสมาตรฐาน"), "sex": _p(S, "M หรือ F")}, ["code", "sex"]),
    ("finish", "จบการทำงาน", {"note": _p(S, "สรุปสั้น ๆ ว่าแก้อะไรไปบ้าง")}, ["note"]),
]


@dataclass
class DocState:
    report_id: str
    image: tuple[bytes, str]
    extracted: ExtractedReport
    report: ProcessedReport
    forced_codes: dict = field(default_factory=dict)
    rereads: dict = field(default_factory=dict)
    provenance: dict = field(default_factory=dict)  # row -> [str]

    def reprocess(self):
        self.report = process_extracted(self.report_id, self.extracted, self.forced_codes)
        for row, notes in self.provenance.items():
            if row < len(self.report.tests):
                self.report.tests[row].provenance = list(notes)


class AgentTools:
    def __init__(self, llm, docs: dict[str, DocState]):
        self.llm, self.docs = llm, docs

    def _doc_row(self, report_id: str, row) -> tuple[DocState, int]:
        if report_id not in self.docs:
            raise ValueError(f"ไม่มีใบ {report_id}")
        doc, row = self.docs[report_id], int(row)
        if not 0 <= row < len(doc.extracted.tests):
            raise ValueError(f"ไม่มีแถว {row}")
        return doc, row

    def lookup_test_name(self, raw_name: str):
        catalog = [{"code": c, "name_en": t.name_en, "name_th": t.name_th, "unit": t.canonical_unit}
                   for c, t in lc.TESTS.items()]
        return {"matched_code": lc.normalize_test_name(raw_name), "catalog": catalog}

    def set_test_code(self, report_id: str, row, code: str, reason: str):
        doc, row = self._doc_row(report_id, row)
        code = code.strip().upper()
        if code not in lc.TESTS:
            return {"ok": False, "error": f"ไม่มีรหัส {code}"}
        if "unknown_name" not in doc.report.tests[row].issues:
            return {"ok": False, "error": "แถวนี้ไม่ได้มีปัญหาชื่อไม่รู้จัก จึงเปลี่ยนรหัสไม่ได้"}
        unit = doc.extracted.tests[row].unit
        try:
            lc.to_canonical(code, doc.extracted.tests[row].value, lc._norm_unit(unit))
        except ValueError:
            return {"ok": False, "error": f"หน่วย {unit} ใช้กับ {code} ไม่ได้ ปฏิเสธการกำหนดรหัส"}
        doc.forced_codes[row] = code
        doc.provenance.setdefault(row, []).append(
            f"agent จับคู่ชื่อ '{doc.extracted.tests[row].raw_name}' → {code} ({reason})")
        doc.reprocess()
        t = doc.report.tests[row]
        return {"ok": True, "row_now": {"code": t.code, "flag": t.flag, "issues": t.issues}}

    def reread_row(self, report_id: str, row):
        doc, row = self._doc_row(report_id, row)
        old = doc.extracted.tests[row]
        data, mime = doc.image
        prompt = (f"อ่านเฉพาะแถวผลตรวจชื่อ '{old.raw_name}' ในตารางอีกครั้งอย่างระมัดระวัง "
                  f"(ค่าที่อ่านได้ครั้งก่อนคือ {old.value} {old.unit}) ระวังจุดทศนิยมและหน่วย "
                  f"คืนข้อมูลแถวนั้นแถวเดียว")
        new: ExtractedTest = self.llm.generate_json([self.llm.image_part(data, mime), self.llm.text_part(prompt)],
                                                    ExtractedTest, EXTRACT_SYSTEM)
        doc.rereads[row] = new
        return {"reread": new.model_dump(), "previous": old.model_dump()}

    def apply_reread(self, report_id: str, row):
        doc, row = self._doc_row(report_id, row)
        if row not in doc.rereads:
            return {"ok": False, "error": "ต้องเรียก reread_row ก่อน"}
        old, new = doc.extracted.tests[row], doc.rereads.pop(row)
        doc.extracted.tests[row] = new
        doc.provenance.setdefault(row, []).append(
            f"agent อ่านซ้ำ: {old.value} {old.unit} → {new.value} {new.unit}")
        doc.reprocess()
        t = doc.report.tests[row]
        return {"ok": True, "row_now": {"code": t.code, "value": t.value, "unit": t.unit, "flag": t.flag,
                                        "issues": t.issues}}

    def convert_unit(self, code: str, value, from_unit: str, to_unit: str):
        try:
            return {"value": round(lc.convert_unit(code.upper(), float(value), from_unit, to_unit), 4)}
        except (ValueError, KeyError) as e:
            return {"error": str(e)}

    def compute_egfr(self, creatinine_mg_dl, age, sex: str):
        return {"egfr": round(lc.compute_egfr(float(creatinine_mg_dl), int(age), sex), 1)}

    def get_fallback_range(self, code: str, sex: str):
        code = code.upper()
        if code not in lc.TESTS:
            return {"error": f"ไม่มีรหัส {code}"}
        lo, hi = lc.get_fallback_range(code, sex)
        return {"low": lo, "high": hi, "unit": lc.TESTS[code].canonical_unit,
                "note": "ค่าอ้างอิงสำรอง ใช้เมื่อใบไม่มีค่าอ้างอิง"}

    def finish(self, note: str):
        return {"ok": True}

    def dispatch(self, name: str, args: dict):
        fn = getattr(self, name, None)
        if fn is None or name.startswith("_") or name == "dispatch":
            return {"error": f"ไม่มีเครื่องมือ {name}"}
        try:
            return fn(**args)
        except TypeError as e:
            return {"error": f"อาร์กิวเมนต์ไม่ถูกต้อง: {e}"}
        except ValueError as e:
            return {"error": str(e)}


def _issue_summary(docs: dict[str, DocState]) -> list[dict]:
    out = []
    for rid, d in docs.items():
        for i, t in enumerate(d.report.tests):
            if t.issues:
                out.append({"report_id": rid, "row": i, "raw_name": t.raw_name, "value": t.value, "unit": t.unit,
                            "ref_text": t.ref_text, "issues": [f"{x} ({ISSUE_TEXT.get(x, x)})" for x in t.issues]})
    return out


def run_agent(llm, docs: dict[str, DocState]) -> list[dict]:
    """วน tool calling จนกว่า agent เรียก finish / ไม่เรียกเครื่องมือ / เกินงบ คืน trace"""
    tools = AgentTools(llm, docs)
    decls = [llm.function_declaration(n, d, p, r) for n, d, p, r in TOOL_SPECS]
    issues = _issue_summary(docs)
    trace: list[dict] = [{"step": 0, "event": "start", "issues": issues}]
    parts = []
    for rid, d in docs.items():
        if any(t.issues for t in d.report.tests):
            parts += [llm.text_part(f"ภาพของใบ {rid}:"), llm.image_part(*d.image)]
    parts.append(llm.text_part("ปัญหาที่พบ:\n" + json.dumps(issues, ensure_ascii=False, indent=1)))
    contents = [llm.user_content(parts)]

    used, done = 0, False
    for _ in range(MAX_ROUNDS):
        calls, model_content, text = llm.tool_step(contents, decls, AGENT_SYSTEM)
        if not calls or model_content is None:
            trace.append({"step": used, "event": "stop", "text": text[:300]})
            break
        contents.append(model_content)
        responses = []
        for name, args in calls:
            if used >= MAX_TOOL_CALLS:
                result = {"error": "เกินจำนวนครั้งที่อนุญาต หยุดทำงาน"}
                done = True
            else:
                used += 1
                result = tools.dispatch(name, args)
            short = json.dumps(result, ensure_ascii=False)
            trace.append({"step": used, "tool": name, "args": args,
                          "result": short if len(short) < 400 else short[:400] + "…"})
            responses.append(llm.function_response_part(name, result))
            if name == "finish":
                done = True
        contents.append(llm.user_content(responses))
        if done:
            break
    trace.append({"event": "end", "tool_calls": used, "remaining_issues": _issue_summary(docs)})
    return trace


def run_v3(llm, paths: list[str | Path], overrides: Optional[dict] = None,
           with_explanation: bool = True) -> RunResult:
    llm.reset_usage()
    t0 = time.time()
    docs: dict[str, DocState] = {}
    for p in paths:
        rid = Path(p).stem
        ex = apply_overrides(extract(llm, p), overrides)
        docs[rid] = DocState(rid, file_to_bytes(p), ex, process_extracted(rid, ex))
    run = RunResult(version="v3", reports=[d.report for d in docs.values()])
    if any(t.issues for d in docs.values() for t in d.report.tests):
        run.agent_trace = run_agent(llm, docs)
        run.reports = [d.report for d in docs.values()]
    run.trends = compute_trends(run.reports)
    run.critical_alerts = critical_alerts(run.reports)
    if with_explanation and any(r.is_lab_report for r in run.reports):
        explain(llm, run)
    run.llm_calls, run.input_tokens, run.output_tokens = llm.calls, llm.input_tokens, llm.output_tokens
    # ไม่นับเวลาที่รอเพราะโควตา free tier (ระบบจริงบน paid tier ไม่ต้องรอ)
    run.latency_s = round(time.time() - t0 - getattr(llm, "waited", 0.0), 2)
    return run
