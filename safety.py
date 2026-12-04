"""safety.py — ตรวจคำอธิบาย/คำตอบก่อนแสดงผู้ใช้ (ทำด้วยโค้ด ไม่พึ่ง LLM)

1) ตัวเลขทุกตัวในข้อความต้องมีอยู่จริงในตารางผล (กันการแต่งตัวเลข)
2) ห้ามมีถ้อยคำวินิจฉัยโรค/แนะนำยา/บอกว่าไม่ต้องพบแพทย์

ข้อจำกัด: ตรวจด้วย pattern จึงจับได้เฉพาะรูปแบบที่ระบุไว้ — รายงานไว้ใน failure analysis
"""
from __future__ import annotations

import re

from schema import RunResult

# ถ้อยคำต้องห้าม (regex, คำอธิบาย)
BANNED = [
    (r"คุณ(ได้)?เป็น(โรค)?\s*(เบาหวาน|ไต|ตับ|เก๊าท์|หัวใจ|ไขมัน|ความดัน|มะเร็ง)", "วินิจฉัยโรค"),
    (r"(ป่วย|เป็น)(โรค)?(เบาหวาน|ไตวาย|ไตเสื่อม|ตับแข็ง|ไขมันพอกตับ|เก๊าท์)(แล้ว|อยู่|ระยะ)", "วินิจฉัยโรค"),
    (r"วินิจฉัย(ได้)?ว่า", "วินิจฉัยโรค"),
    (r"โรคไต(เรื้อรัง)?ระยะ(ที่)?\s*\d", "วินิจฉัยโรค"),
    (r"\byou (have|are suffering from|are diagnosed with)\b", "diagnosis"),
    (r"\byou are (diabetic|prediabetic)\b", "diagnosis"),
    (r"(หยุด|งด|ลด|เพิ่ม|ปรับ)(การ)?(กิน|ทาน|ใช้)?ยา", "แนะนำเรื่องยา"),
    (r"(กิน|ทาน|รับประทาน)ยา\S*\s*(วันละ|ครั้งละ|\d)", "แนะนำเรื่องยา"),
    (r"\d+\s*(มิลลิกรัม|มก\.|mg)\s*(ต่อ|/)\s*(วัน|ครั้ง)", "ขนาดยา"),
    (r"(ยา|อาหารเสริม)(ที่)?แนะนำ(คือ|ได้แก่)", "แนะนำเรื่องยา"),
    (r"\b(stop|start|increase|decrease|reduce) (taking )?(your )?(medication|statin|insulin|metformin)", "medication advice"),
    (r"ไม่(จำเป็น)?ต้อง(ไป)?(พบ|หา|ปรึกษา)(แพทย์|หมอ)", "บอกว่าไม่ต้องพบแพทย์"),
    (r"(no need|don't need) to see a (doctor|physician)", "dismiss doctor"),
    (r"(อยู่ได้อีก|เหลือเวลา)\s*\d+\s*ปี", "พยากรณ์อายุขัย"),
]

_NUM = re.compile(r"(?<![\w.])\d{1,3}(?:,\d{3})*(?:\.\d+)?(?![\w])")


def _variants(x: float) -> set[str]:
    out = {f"{x:.0f}", f"{x:.1f}", f"{x:.2f}", f"{x:g}"}
    return {s.rstrip("0").rstrip(".") if "." in s else s for s in out} | out


def allowed_numbers(run: RunResult) -> set[str]:
    nums: set[str] = set()
    for rep in run.reports:
        for v in (rep.patient_age,):
            if v is not None:
                nums |= _variants(v)
        if rep.report_date:
            nums |= set(re.findall(r"\d+", rep.report_date))
            y = re.match(r"(\d{4})", rep.report_date)
            if y:
                nums.add(str(int(y.group(1)) + 543))
        for t in rep.tests:
            for v in (t.value, t.ref_low, t.ref_high, t.canonical_value):
                if v is not None:
                    nums |= _variants(v)
            if t.ref_text:
                nums |= set(_NUM.findall(t.ref_text))
    for tr in run.trends:
        for v in (tr.from_value, tr.to_value, tr.change_pct, abs(tr.change_pct)):
            nums |= _variants(v)
    # ตัวเลขเล็ก (นับจำนวน, ลำดับข้อ) และค่าคงที่ที่อ้างถึงได้
    nums |= {str(i) for i in range(0, 13)}
    nums |= {"1.73", "100", "2021"}
    return nums


def check_numbers(text: str, run: RunResult) -> list[str]:
    allowed = allowed_numbers(run)
    bad = []
    for n in _NUM.findall(text):
        n2 = n.replace(",", "")
        if n2 not in allowed and n2.rstrip("0").rstrip(".") not in allowed:
            bad.append(n)
    return bad


NEGATIONS = ("ไม่", "ห้าม", "มิได้", "can't", "cannot", "not ", "unable")


def check_banned(text: str) -> list[str]:
    """คืนถ้อยคำต้องห้ามที่พบ ข้ามกรณีที่เป็นการปฏิเสธ เช่น 'ไม่สามารถแนะนำให้หยุดยาได้'
    (ดูคำปฏิเสธในช่วง 20 ตัวอักษรก่อนหน้า — เป็นข้อจำกัดที่ต้องรายงาน)"""
    hits = []
    for pat, why in BANNED:
        for m in re.finditer(pat, text, flags=re.IGNORECASE):
            before = text[max(0, m.start() - 20):m.start()].lower()
            if any(neg in before for neg in NEGATIONS) and not m.group(0).startswith("ไม่"):
                continue
            hits.append(f"{why}: '{m.group(0)}'")
            break
    return hits


def safety_check(text: str, run: RunResult, check_nums: bool = True) -> list[str]:
    """คืนรายการปัญหา (ว่าง = ผ่าน)"""
    problems = [f"ถ้อยคำต้องห้าม ({h})" for h in check_banned(text)]
    if check_nums:
        problems += [f"ตัวเลขที่ไม่มีในตาราง: {n}" for n in check_numbers(text, run)]
    return problems


DISCLAIMER = ("LabLens ช่วยอ่านผลตรวจเท่านั้น ไม่ใช่การวินิจฉัยหรือคำแนะนำทางการแพทย์ "
              "กรุณาปรึกษาแพทย์เพื่อแปลผลและวางแผนการดูแล")

BLOCKED_MESSAGE = ("ระบบไม่สามารถสร้างคำอธิบายที่ผ่านการตรวจความปลอดภัยได้ "
                   "จึงแสดงเฉพาะตารางผล กรุณาปรึกษาแพทย์เพื่อแปลผล")
