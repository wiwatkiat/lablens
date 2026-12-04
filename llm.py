"""llm.py — ตัวห่อ Gemini API (google-genai SDK)

ตั้งค่าผ่าน environment variable:
  GEMINI_API_KEY      คีย์ API (ใน Colab เก็บใน Secrets)
  LABLENS_MODEL       ชื่อโมเดล (ค่าเริ่มต้นด้านล่าง — เช็คชื่อรุ่นล่าสุดใน Google AI Studio)
  LABLENS_PRICE_IN    ราคา USD ต่อ 1 ล้าน input tokens  (เอาจากหน้า pricing ของ Gemini)
  LABLENS_PRICE_OUT   ราคา USD ต่อ 1 ล้าน output tokens
  LABLENS_USD_THB     อัตราแลกเปลี่ยน USD→THB
"""
from __future__ import annotations

import mimetypes
import os
import re
import time
from pathlib import Path
from typing import Any, Type

from pydantic import BaseModel

DEFAULT_MODEL = os.environ.get("LABLENS_MODEL") or "gemini-3.5-flash-lite"


def file_to_bytes(path: str | Path) -> tuple[bytes, str]:
    path = Path(path)
    mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    if path.suffix.lower() == ".jpg":
        mime = "image/jpeg"
    return path.read_bytes(), mime


def cost_thb(input_tokens: int, output_tokens: int) -> float | None:
    """คืนต้นทุนเป็นบาท หรือ None ถ้ายังไม่ได้ตั้งราคา"""
    try:
        p_in = float(os.environ["LABLENS_PRICE_IN"])
        p_out = float(os.environ["LABLENS_PRICE_OUT"])
        fx = float(os.environ["LABLENS_USD_THB"])
    except (KeyError, ValueError):
        return None
    return (input_tokens * p_in + output_tokens * p_out) / 1e6 * fx


class GeminiLLM:
    def __init__(self, api_key: str | None = None, model: str = DEFAULT_MODEL, max_retries: int = 8,
                 min_interval: float | None = None):
        from google import genai
        from google.genai import types

        self.types = types
        self.client = genai.Client(api_key=api_key or os.environ["GEMINI_API_KEY"])
        self.model = model
        self.max_retries = max_retries
        # ค่าเริ่มต้น 4.2 วินาที/ครั้ง ≈ 14 ครั้ง/นาที ; ถ้าเป็น paid tier ตั้ง LABLENS_MIN_INTERVAL=0
        self.min_interval = float(os.environ.get("LABLENS_MIN_INTERVAL", 4.2)) if min_interval is None else min_interval
        self._last_call = 0.0
        self.reset_usage()

    # ---------- การนับการใช้งาน ----------
    def reset_usage(self):
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.waited = 0.0  # เวลาที่รอเพราะโควตา (หักออกจาก latency)

    def _track(self, resp):
        self.calls += 1
        um = getattr(resp, "usage_metadata", None)
        if um is not None:
            self.input_tokens += um.prompt_token_count or 0
            self.output_tokens += (um.candidates_token_count or 0) + (getattr(um, "thoughts_token_count", 0) or 0)

    def _throttle(self):
        """เว้นระยะระหว่าง request ให้ไม่เกินโควตาต่อนาที (free tier ของบางรุ่นได้ 15 ครั้ง/นาที)"""
        wait = self.min_interval - (time.time() - self._last_call)
        if wait > 0:
            time.sleep(wait)
            self.waited += wait
        self._last_call = time.time()

    def _generate(self, contents, config):
        for attempt in range(self.max_retries):
            self._throttle()
            _t_try = time.time()
            try:
                resp = self.client.models.generate_content(model=self.model, contents=contents, config=config)
                self._track(resp)
                return resp
            except Exception as e:  # 429 / 5xx → รอตามที่ API บอกแล้วลองใหม่
                msg = str(e)
                self.waited += time.time() - _t_try  # ไม่นับเวลาของ request ที่ล้มเหลว
                retriable = any(code in msg for code in ("429", "500", "503", "UNAVAILABLE", "RESOURCE_EXHAUSTED"))
                if not retriable or attempt == self.max_retries - 1:
                    raise
                if "PerDay" in msg:
                    raise RuntimeError("โควตารายวันของ free tier หมดแล้ว รันต่อพรุ่งนี้ (ผลที่ทำเสร็จถูกเก็บไว้แล้ว) "
                                       "หรือใช้ API key ของเพื่อน") from e
                m = re.search(r"retry in ([\d.]+)s", msg) or re.search(r"retryDelay': '(\d+)s", msg)
                delay = float(m.group(1)) + 2 if m else min(60, 5 * 2 ** attempt)
                print(f"  ชนโควตา/เซิร์ฟเวอร์ไม่ว่าง รอ {delay:.0f} วินาทีแล้วลองใหม่ ({attempt + 1}/{self.max_retries})")
                time.sleep(delay)
                self.waited += delay

    # ---------- ส่วนประกอบของข้อความ ----------
    def image_part(self, data: bytes, mime: str):
        return self.types.Part.from_bytes(data=data, mime_type=mime)

    def text_part(self, text: str):
        return self.types.Part.from_text(text=text)

    # ---------- เรียกแบบได้ JSON ตาม schema ----------
    def generate_json(self, parts: list, schema: Type[BaseModel], system: str) -> BaseModel:
        config = self.types.GenerateContentConfig(
            system_instruction=system,
            response_mime_type="application/json",
            response_schema=schema,
        )
        resp = self._generate(parts, config)
        parsed = getattr(resp, "parsed", None)
        if isinstance(parsed, schema):
            return parsed
        return schema.model_validate_json(resp.text)

    # ---------- เรียกแบบได้ข้อความ ----------
    def generate_text(self, parts: list, system: str) -> str:
        config = self.types.GenerateContentConfig(system_instruction=system)
        resp = self._generate(parts, config)
        return (resp.text or "").strip()

    # ---------- สำหรับ agent (function calling แบบควบคุมเอง) ----------
    def function_declaration(self, name: str, description: str, properties: dict, required: list[str]):
        return self.types.FunctionDeclaration(
            name=name,
            description=description,
            parameters={"type": "OBJECT", "properties": properties, "required": required},
        )

    def tool_step(self, contents: list, declarations: list, system: str):
        """เรียกโมเดลหนึ่งรอบ คืน (รายการ function call [(name, args)], content ของโมเดล, ข้อความ)"""
        config = self.types.GenerateContentConfig(
            system_instruction=system,
            tools=[self.types.Tool(function_declarations=declarations)],
        )
        resp = self._generate(contents, config)
        calls = [(fc.name, dict(fc.args or {})) for fc in (resp.function_calls or [])]
        model_content = resp.candidates[0].content if resp.candidates else None
        text = ""
        if model_content is not None and not calls:
            text = "".join(getattr(p, "text", None) or "" for p in (model_content.parts or []))
        return calls, model_content, text

    def user_content(self, parts: list):
        return self.types.Content(role="user", parts=parts)

    def function_response_part(self, name: str, result: Any):
        return self.types.Part.from_function_response(name=name, response={"result": result})
