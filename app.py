"""app.py — หน้าเว็บ LabLens (Gradio)

รันในเครื่อง/Colab:  python app.py            (ใน Colab ใช้ share=True ดูในโน้ตบุ๊ก)
Deploy บน Hugging Face Spaces: ตั้ง Secret ชื่อ GEMINI_API_KEY แล้วอัปโหลดไฟล์ทั้งหมด
"""
from __future__ import annotations

import os
import shutil
import tempfile
import threading
import time
from glob import glob
from pathlib import Path

import gradio as gr
import pandas as pd

import labcore as lc
from safety import DISCLAIMER
from schema import RunResult

MAX_FILES = 3
MAX_MB = 5
MAX_RUNS_PER_MIN = 10  # จำกัดการใช้งานรวมของทั้งเว็บ กันค่า API บานปลาย

_lock = threading.Lock()
_recent: list[float] = []
_llm = None


def get_llm():
    global _llm
    if _llm is None:
        from llm import GeminiLLM
        _llm = GeminiLLM()
    return _llm


def _rate_ok() -> bool:
    with _lock:
        now = time.time()
        _recent[:] = [t for t in _recent if now - t < 60]
        if len(_recent) >= MAX_RUNS_PER_MIN:
            return False
        _recent.append(now)
        return True


FLAG_TH = {"H": "สูง", "L": "ต่ำ", "N": "ปกติ", None: "ตรวจสอบไม่ได้"}


def results_table(run: RunResult) -> pd.DataFrame:
    rows = []
    for rep in run.reports:
        for t in rep.tests:
            ref = t.ref_text if t.ref_source == "printed" else (
                f"{t.ref_low if t.ref_low is not None else ''}–{t.ref_high if t.ref_high is not None else ''} "
                f"{t.canonical_unit or ''} (ค่าสำรอง)" if t.ref_source == "fallback" else "-")
            rows.append({
                "ใบ": rep.report_id, "วันที่": rep.report_date or "-",
                "รายการ": t.raw_name, "รหัส": t.code or "?",
                "ผล": f"{t.value:g}", "หน่วย": t.unit, "ค่าอ้างอิง": ref,
                "สถานะ": ("⚠️ วิกฤต" if t.critical else FLAG_TH[t.flag]),
                "หมายเหตุ": "; ".join(t.issues + t.provenance),
            })
    return pd.DataFrame(rows)


def trends_table(run: RunResult) -> pd.DataFrame:
    return pd.DataFrame([{
        "รายการ": lc.TESTS[t.code].name_th, "จาก": f"{t.from_value:g}", "เป็น": f"{t.to_value:g}",
        "หน่วย": t.unit, "เปลี่ยน (%)": t.change_pct, "ทิศทาง": t.direction, "เทียบค่าอ้างอิง": t.status}
        for t in run.trends])


def analyze(files, sex, age, version):
    empty = ("", pd.DataFrame(), pd.DataFrame(), "", [], None)
    if not files:
        return ("กรุณาอัปโหลดไฟล์ผลตรวจ",) + empty[1:]
    if len(files) > MAX_FILES:
        return (f"อัปโหลดได้ไม่เกิน {MAX_FILES} ไฟล์",) + empty[1:]
    for f in files:
        if os.path.getsize(f) > MAX_MB * 1024 * 1024:
            return (f"ไฟล์ใหญ่เกิน {MAX_MB} MB",) + empty[1:]
    if not _rate_ok():
        return ("ระบบมีผู้ใช้มาก กรุณาลองใหม่ในอีกสักครู่",) + empty[1:]
    overrides = {"sex": {"ชาย": "M", "หญิง": "F"}.get(sex), "age": int(age) if age else None}
    llm = get_llm()
    # ทำงานกับสำเนาในโฟลเดอร์ชั่วคราว แล้วลบทิ้งทันทีหลังวิเคราะห์
    # (ไฟล์ต้นฉบับใน cache ของ Gradio ถูกลบอัตโนมัติด้วย delete_cache ด้านล่าง)
    work = tempfile.mkdtemp(prefix="lablens_")
    try:
        paths = []
        for f in files:
            dst = os.path.join(work, os.path.basename(f))
            shutil.copy(f, dst)
            paths.append(dst)
        if version == "v1":
            from pipeline import run_v1
            run = run_v1(llm, paths)
        elif version == "v2":
            from pipeline import run_v2
            run = run_v2(llm, paths, overrides)
        else:
            from agent import run_v3
            run = run_v3(llm, paths, overrides)
    except Exception as e:  # แจ้งผู้ใช้แทนการขึ้น Error เปล่า ๆ
        msg = str(e)
        if "429" in msg or "RESOURCE_EXHAUSTED" in msg or "โควตา" in msg:
            return ("โควตา API ของระบบเต็มชั่วคราว กรุณาลองใหม่ภายหลัง",) + empty[1:]
        if "location is not supported" in msg:
            return ("เซิร์ฟเวอร์อยู่ในภูมิภาคที่ Gemini API ไม่รองรับ (ผู้ดูแลต้องย้าย region)",) + empty[1:]
        return (f"เกิดข้อผิดพลาด: {msg[:200]}",) + empty[1:]
    finally:
        shutil.rmtree(work, ignore_errors=True)
    if not any(r.is_lab_report for r in run.reports):
        return ("เอกสารนี้ไม่ใช่ผลตรวจทางห้องปฏิบัติการที่ระบบรองรับ",) + empty[1:]
    banner = "\n\n".join(f"### {a}" for a in run.critical_alerts)
    status = (f"{banner}\n\n" if banner else "") + (
        f"วิเคราะห์ {len(run.reports)} ใบ · {run.llm_calls} LLM calls · {run.latency_s} วินาที")
    return (status, results_table(run), trends_table(run), run.explanation or "", run.agent_trace,
            run.model_dump())


def ask(question, run_dict):
    if not run_dict:
        return "กรุณาวิเคราะห์ผลตรวจก่อน"
    if not question or len(question) > 500:
        return "กรุณาพิมพ์คำถาม (ไม่เกิน 500 ตัวอักษร)"
    if not _rate_ok():
        return "ระบบมีผู้ใช้มาก กรุณาลองใหม่ในอีกสักครู่"
    from pipeline import answer_question
    return answer_question(get_llm(), RunResult.model_validate(run_dict), question)["answer"]


def sample_files():
    return sorted(glob("data/images/P018_*"))[:MAX_FILES]


# ลบไฟล์ที่อัปโหลดออกจาก cache ทุก 10 นาที (ไฟล์อายุเกิน 30 นาที)
with gr.Blocks(title="LabLens", delete_cache=(600, 1800)) as demo:
    gr.Markdown(f"# LabLens: ผู้ช่วยอ่านผลตรวจเลือด\n> **{DISCLAIMER}**\n\n"
                "ระบบลบไฟล์ที่อัปโหลดอัตโนมัติภายในราว 30 นาที · ใช้เฉพาะเอกสารสังเคราะห์ ห้ามอัปโหลดผลตรวจจริง · อัปโหลดได้ไม่เกิน 3 ไฟล์ (ผลหลายปีจะเทียบแนวโน้มให้)")
    with gr.Row():
        with gr.Column(scale=1):
            files = gr.File(file_count="multiple", type="filepath", label="ผลตรวจ (ภาพหรือ PDF)",
                            file_types=[".png", ".jpg", ".jpeg", ".pdf"])
            sex = gr.Dropdown(["ไม่ระบุ", "ชาย", "หญิง"], value="ไม่ระบุ", label="เพศ (ถ้าในใบไม่มี)")
            age = gr.Number(label="อายุ (ถ้าในใบไม่มี)", precision=0)
            version = gr.Radio(["v1", "v2", "v3"], value="v3", label="เวอร์ชัน (v3 = LabLens เต็มระบบ)")
            with gr.Row():
                sample_btn = gr.Button("ใช้เอกสารตัวอย่าง")
                run_btn = gr.Button("วิเคราะห์", variant="primary")
        with gr.Column(scale=2):
            status = gr.Markdown()
            table = gr.Dataframe(label="ผลตรวจ", wrap=True)
            trends = gr.Dataframe(label="แนวโน้มจากปีก่อน", wrap=True)
            explanation = gr.Markdown(label="คำอธิบาย")
    with gr.Accordion("Agent trace (ขั้นตอนที่ agent ทำ)", open=False):
        trace = gr.JSON()
    with gr.Row():
        question = gr.Textbox(label="ถามเกี่ยวกับผลตรวจนี้", placeholder="เช่น ค่าไหนสูงกว่าค่าอ้างอิงบ้าง")
        ask_btn = gr.Button("ถาม")
    answer = gr.Markdown()
    state = gr.State()

    sample_btn.click(sample_files, outputs=files)
    run_btn.click(analyze, [files, sex, age, version], [status, table, trends, explanation, trace, state])
    ask_btn.click(ask, [question, state], answer)

if __name__ == "__main__":
    port = os.environ.get("PORT")  # Render / บริการคลาวด์ส่งพอร์ตมาทาง env
    demo.queue(default_concurrency_limit=2).launch(
        share=bool(os.environ.get("LABLENS_SHARE")),
        **({"server_name": "0.0.0.0", "server_port": int(port)} if port else {}))
