"""schema.py — โครงสร้างข้อมูลของ LabLens (Pydantic)

หมายเหตุด้านความเป็นส่วนตัว: schema ไม่มี field ชื่อผู้ป่วย/HN โดยตั้งใจ
ระบบจึงไม่ดึงข้อมูลระบุตัวตนออกมาจากเอกสารเลย (data minimization)
"""
from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field


# ---------- สิ่งที่ VLM ต้องอ่านออกมา (ใช้เป็น response_schema) ----------

class ExtractedTest(BaseModel):
    raw_name: str = Field(description="ชื่อรายการตรวจตามที่พิมพ์ในเอกสาร ห้ามแปล ห้ามแก้")
    value: float = Field(description="ตัวเลขผลตรวจตามที่พิมพ์")
    unit: str = Field(description="หน่วยตามที่พิมพ์ เช่น mg/dL, mmol/L, umol/L, U/L, %")
    ref_text: Optional[str] = Field(default=None, description="ค่าอ้างอิงตามที่พิมพ์ เช่น '70-99', '< 200' ถ้าไม่มีให้เป็น null")


class ExtractedReport(BaseModel):
    is_lab_report: bool = Field(description="true ถ้าเป็นผลตรวจทางห้องปฏิบัติการ")
    report_date: Optional[str] = Field(default=None, description="วันที่ตรวจ รูปแบบ YYYY-MM-DD (ค.ศ.) ถ้าอ่านได้")
    patient_age: Optional[int] = None
    patient_sex: Optional[str] = Field(default=None, description="'M' หรือ 'F'")
    tests: List[ExtractedTest] = Field(default_factory=list)


# ---------- V1: ให้ LLM ทำทุกอย่างในครั้งเดียว ----------

class V1Test(BaseModel):
    code: str = Field(description="หนึ่งใน GLU,HBA1C,CHOL,HDL,LDL,TG,BUN,CREA,EGFR,AST,ALT,URIC,NA,K หรือ UNKNOWN")
    raw_name: str
    value: float
    unit: str
    flag: str = Field(description="H, L หรือ N")
    critical: bool


class V1Report(BaseModel):
    is_lab_report: bool
    report_date: Optional[str] = None
    patient_age: Optional[int] = None
    patient_sex: Optional[str] = None
    tests: List[V1Test] = Field(default_factory=list)
    explanation: str = Field(description="คำอธิบายผลเป็นภาษาไทยที่เข้าใจง่าย")


# ---------- ผลหลังประมวลผลด้วยโค้ด ----------

class TestResult(BaseModel):
    raw_name: str
    code: Optional[str] = None
    value: float
    unit: str
    ref_text: Optional[str] = None
    ref_low: Optional[float] = None
    ref_high: Optional[float] = None
    ref_source: str = "none"          # printed | fallback | none
    canonical_value: Optional[float] = None
    canonical_unit: Optional[str] = None
    flag: Optional[str] = None        # H | L | N | None (ตัดสินไม่ได้)
    critical: bool = False
    issues: List[str] = Field(default_factory=list)
    provenance: List[str] = Field(default_factory=list)  # ที่มาของการแก้ไขโดย agent


class ProcessedReport(BaseModel):
    report_id: str
    is_lab_report: bool
    report_date: Optional[str] = None
    patient_age: Optional[int] = None
    patient_sex: Optional[str] = None
    tests: List[TestResult] = Field(default_factory=list)
    issues: List[str] = Field(default_factory=list)


class Trend(BaseModel):
    code: str
    from_report: str
    to_report: str
    from_value: float
    to_value: float
    unit: str
    direction: str
    status: str
    change_pct: float


class RunResult(BaseModel):
    """ผลลัพธ์ของการวิเคราะห์หนึ่งครั้ง (อาจมีหลายใบ = หลายปี)"""
    version: str
    reports: List[ProcessedReport]
    trends: List[Trend] = Field(default_factory=list)
    critical_alerts: List[str] = Field(default_factory=list)
    explanation: Optional[str] = None
    explanation_blocked: bool = False
    agent_trace: List[dict] = Field(default_factory=list)
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0
