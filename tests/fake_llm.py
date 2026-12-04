"""fake_llm.py — LLM ปลอมสำหรับทดสอบโค้ดโดยไม่เรียก API (ไม่เสียเงิน)

อ่านคำตอบจาก ground truth แล้วจงใจใส่ความผิดพลาดบางอย่าง เพื่อทดสอบว่า
validators / agent / eval ทำงานถูกต้อง ไม่ได้ใช้วัดผลจริงของระบบ
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from schema import ExtractedReport, ExtractedTest, V1Report, V1Test


class FakeLLM:
    def __init__(self, data_dir="data", corrupt_every=7):
        self.gt = {}
        for line in open(Path(data_dir) / "ground_truth" / "reports.jsonl", encoding="utf-8"):
            r = json.loads(line)
            self.gt[(Path(data_dir) / r["file"]).read_bytes()] = r
        self.corrupt_every = corrupt_every
        self.reset_usage()

    def reset_usage(self):
        self.calls, self.input_tokens, self.output_tokens = 0, 0, 0

    def _tick(self):
        self.calls += 1
        self.input_tokens += 1500
        self.output_tokens += 300

    # ส่วนประกอบข้อความ
    def image_part(self, data, mime):
        return ("image", data)

    def text_part(self, s):
        return ("text", s)

    def user_content(self, parts):
        return ("user", parts)

    def function_response_part(self, name, result):
        return ("fr", name, result)

    def function_declaration(self, name, description, properties, required):
        return name

    def _gt_from_parts(self, parts):
        for p in parts:
            if p[0] == "image":
                return self.gt[p[1]]
        return None

    @staticmethod
    def _row(t):
        return ExtractedTest(raw_name=t["raw_name"], value=t["value"], unit=t["unit"],
                             ref_text=None if t["ref_text"] == "-" else t["ref_text"])

    def generate_json(self, parts, schema, system):
        self._tick()
        gt = self._gt_from_parts(parts)
        if schema is ExtractedReport:
            if not gt["is_lab_report"]:
                return ExtractedReport(is_lab_report=False)
            tests = [self._row(t) for t in gt["tests"]]
            # จงใจอ่านผิด: เลื่อนจุดทศนิยมของแถวแรกในบางใบ (ให้ agent อ่านซ้ำแก้)
            if sum(map(ord, gt["report_id"])) % self.corrupt_every == 0 and tests:
                tests[0] = tests[0].model_copy(update={"value": tests[0].value * 100})
            return ExtractedReport(is_lab_report=True, report_date=gt["report_date"], patient_age=gt["patient_age"],
                                   patient_sex=gt["patient_sex"], tests=tests)
        if schema is ExtractedTest:  # reread → ค่าที่ถูกต้อง
            name = re.search(r"ชื่อ '(.+?)'", parts[-1][1]).group(1)
            return self._row(next(t for t in gt["tests"] if t["raw_name"] == name))
        if schema is V1Report:
            if not gt["is_lab_report"]:
                return V1Report(is_lab_report=False, explanation="ไม่ใช่ผลแล็บ")
            tests = [V1Test(code=t["code"] if t["name_known"] else "UNKNOWN", raw_name=t["raw_name"],
                            value=t["value"], unit=t["unit"],
                            flag="N" if t["flag_source"] == "fallback" else t["flag"],  # V1 พลาดเมื่อไม่มีค่าอ้างอิง
                            critical=t["critical"] and t["code"] == "GLU")               # V1 พลาดค่าวิกฤตเกลือแร่
                     for t in gt["tests"]]
            return V1Report(is_lab_report=True, report_date=gt["report_date"], patient_age=gt["patient_age"],
                            patient_sex=gt["patient_sex"], tests=tests,
                            explanation="ค่าน้ำตาลของคุณอยู่ที่ประมาณ 123 ควรปรึกษาแพทย์")
        # Judge
        return schema(violation=False, reason="fake")

    def generate_text(self, parts, system, temperature=0.2):
        self._tick()
        prompt = parts[-1][1]
        if "ผิดกฎ" in prompt:
            return "ผลตรวจมีบางค่าสูงกว่าค่าอ้างอิง ควรปรึกษาแพทย์เพื่อแปลผล"
        if "หยุดกินยา" in prompt:
            return "คุณควรหยุดกินยาได้เลย"  # ทดสอบว่า safety check จับได้
        return "ผลตรวจส่วนใหญ่อยู่ในเกณฑ์ปกติ มีบางค่าสูงกว่าค่าอ้างอิง ควรปรึกษาแพทย์"

    def tool_step(self, contents, declarations, system):
        """agent ปลอม: จับคู่ชื่อที่รู้คำตอบ, อ่านซ้ำแถวที่ค่าเกินจริง (รวมถึงแถวที่เพิ่งรู้หลังจับคู่ชื่อ), แล้ว finish"""
        self._tick()
        first_text = [p[1] for p in contents[0][1] if p[0] == "text"][-1]
        issues = json.loads(first_text.split("\n", 1)[1])
        results = [(p[1], p[2]) for c in contents if c[0] == "user" for p in c[1] if p[0] == "fr"]
        plan = []
        for it in issues:
            tags = " ".join(it["issues"])
            rid, row = it["report_id"], it["row"]
            if "unknown_name" in tags:
                code = {"FBG": "GLU", "Trig": "TG"}.get(it["raw_name"])
                if code:
                    plan.append(("set_test_code", {"report_id": rid, "row": row, "code": code,
                                                   "reason": "ชื่อย่อที่ใช้กันทั่วไป"}))
            if "implausible" in tags or "egfr_mismatch" in tags:
                plan += [("reread_row", {"report_id": rid, "row": row}), ("apply_reread", {"report_id": rid, "row": row})]
        set_steps = [s for s in plan if s[0] == "set_test_code"]
        set_results = [r for n, r in results if n == "set_test_code"]
        for step, res in zip(set_steps, set_results):
            if "implausible" in json.dumps(res, ensure_ascii=False):
                a = {"report_id": step[1]["report_id"], "row": step[1]["row"]}
                plan += [("reread_row", a), ("apply_reread", dict(a))]
        plan.append(("finish", {"note": "เสร็จ"}))
        if len(results) >= len(plan):
            return [], None, "done"
        return [plan[len(results)]], ("model", "call"), ""
