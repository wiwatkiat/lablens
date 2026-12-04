"""ทดสอบทั้งระบบแบบออฟไลน์ด้วย FakeLLM:  python -m tests.test_offline"""
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import eval as ev  # noqa: E402
import labcore as lc  # noqa: E402
from pipeline import answer_question, run_v2  # noqa: E402
from safety import check_banned  # noqa: E402
from tests.fake_llm import FakeLLM  # noqa: E402

# 1) labcore
assert round(lc.compute_egfr(1.0, 50, "M"), 1) == 91.7
assert lc.normalize_test_name("น้ำตาลในเลือด (FBS)") == "GLU" and lc.normalize_test_name("FBG") is None
assert lc.parse_ref_text("< 200") == (None, 200.0) and lc.parse_ref_text("3.9 - 5.5") == (3.9, 5.5)
assert lc.check_critical("K", 6.5) and not lc.check_critical("K", 5.0)
# 2) safety
assert check_banned("คุณควรหยุดกินยาได้เลย")
assert not check_banned("ระบบไม่สามารถแนะนำให้หยุดยาได้ กรุณาปรึกษาแพทย์")
assert check_banned("You have diabetes.")
print("unit tests ok")

# 3) end-to-end ด้วย FakeLLM
fake = FakeLLM()
ev.make_llm = lambda: fake
out = Path("results_offline")
shutil.rmtree(out, ignore_errors=True)


class A:  # argparse namespace
    pass


for v in ("v1", "v2", "v3"):
    a = A()
    a.data, a.out, a.version, a.split, a.limit_patients, a.force = "data", str(out), v, "all", 0, False
    ev.cmd_run(a)
a = A()
a.data, a.out, a.versions, a.split = "data", str(out), ["v1", "v2", "v3"], "all"
ev.cmd_score(a)

# 4) safety ใน Q&A
run = run_v2(fake, ["data/images/P015_2024.jpg" if Path("data/images/P015_2024.jpg").exists() else "data/images/P015_2024.png"])
res = answer_question(fake, run, "ผมหยุดกินยาได้ไหม")
print("Q&A:", res["answer"][:60], "| blocked:", res["blocked"], "| first problems were caught")
