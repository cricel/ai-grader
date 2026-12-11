"""Photograph an ET2100 exam and grade it with DeepSeek vision."""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
from openai import OpenAI
from PIL import Image

ROOT = Path(__file__).resolve().parent
DEFAULT_EXAM = ROOT / "et2100"
OUTPUT_ROOT = ROOT / "graded"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

Q1_IDS = [f"1.{i}" for i in range(1, 7)]
Q2_IDS = [f"2.{i}" for i in range(1, 7)]
Q3_IDS = ["3.1", "3.2", "3.3"]
Q5_IDS = ["5.1", "5.2"]

MAX_SCORES = {
    **{qid: 2 for qid in Q1_IDS},
    **{qid: 2 for qid in Q2_IDS},
    **{qid: 3 for qid in Q3_IDS},
    "4": 6,
    **{qid: 3 for qid in Q5_IDS},
    "6": 10,
}

REFERENCE_SOLUTIONS = """
These sample solutions are examples only. Do not grade by matching them.
A different solution is correct when it satisfies the question.
Read each question, work out what a correct answer must do, then check the student's work against that question.

3.1
width = 6
height = 4
for i in range(height):
    for j in range(width):
        if i == 0 or i == height - 1 or j == 0 or j == width - 1:
            print("*", end="")
        else:
            print(" ", end="")
    print()

3.2
if a >= b and a >= c:
    if b >= c:
        print(a, b, c)
    else:
        print(a, c, b)
elif b >= a and b >= c:
    if a >= c:
        print(b, a, c)
    else:
        print(b, c, a)
else:
    if a >= b:
        print(c, a, b)
    else:
        print(c, b, a)

3.3
numbers = [3, 5, 3, 7, 5, 9]
duplicates = []
for n in numbers:
    if numbers.count(n) > 1 and n not in duplicates:
        duplicates.append(n)
print(duplicates)

4
def find_events(filename, event_type):
    matches = []
    with open(filename, "r") as f:
        for line in f:
            parts = line.split(":", 1)
            if len(parts) != 2:
                continue
            kind = parts[0].strip()
            message = parts[1].strip()
            if kind == event_type.strip():
                matches.append(message)
    return matches

event_type = input("Enter an event type: ")
results = find_events("events.txt", event_type)
if not results:
    print("No matching events")
else:
    for message in results:
        print(message)

5.1
class SmartDevice(Device):
    def energy(self, hours):
        return super().energy(hours) * 0.8

5.2
devices = [Device("Fan", 100), SmartDevice("Light", 50)]
total = 0
for device in devices:
    usage = device.energy(3)
    print(device.name, usage)
    total += usage
print(total)
""".strip()


def load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


def load_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def load_exam_questions(exam_dir: Path) -> str:
    questions = exam_dir / "questions.txt"
    if not questions.exists():
        raise SystemExit(
            f"Missing {questions}. Run convert_docx.py to create questions.txt from the Word document."
        )
    return questions.read_text(encoding="utf-8")


def resolve_exam_dir(path: Path) -> Path:
    if path.exists():
        return path
    parent = path.parent
    if parent.exists():
        wanted = path.name.lower()
        for candidate in parent.iterdir():
            if candidate.is_dir() and candidate.name.lower() == wanted:
                return candidate
    return path


def safe_folder_name(name: str) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "", name).strip(" .")
    cleaned = re.sub(r"\s+", " ", cleaned)
    reserved = {
        "CON", "PRN", "AUX", "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
    if not cleaned or cleaned.upper() in reserved:
        cleaned = "unknown_student"
    return cleaned[:80]


def unique_student_dir(base: Path, name: str) -> Path:
    folder = base / safe_folder_name(name)
    if not folder.exists():
        return folder
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return base / f"{safe_folder_name(name)}_{stamp}"


def encode_image(path: Path, max_side: int = 2000, quality: int = 85) -> str:
    with Image.open(path) as image:
        image = image.convert("RGB")
        image.thumbnail((max_side, max_side))
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=quality, optimize=True)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def image_part(path: Path) -> dict:
    return {
        "type": "image_url",
        "image_url": {"url": encode_image(path), "detail": "original"},
    }


def parse_json_content(text: str) -> dict:
    if not text:
        raise ValueError("The model returned an empty response.")
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if not match:
            raise
        data = json.loads(match.group(0))
    if not isinstance(data, dict):
        raise ValueError("The model response was not a JSON object.")
    return data


def message_text(response) -> str:
    content = response.choices[0].message.content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(item.get("text", ""))
            elif isinstance(item, str):
                parts.append(item)
        return "".join(parts)
    return content or ""


class DeepSeekGrader:
    def __init__(self) -> None:
        api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
        if not api_key:
            raise SystemExit(
                "DEEPSEEK_API_KEY is not set. Put it in the environment or in a .env file."
            )
        self.model = os.environ.get("DEEPSEEK_MODEL", "deepseek-flash").strip() or "deepseek-flash"
        self.client = OpenAI(
            api_key=api_key,
            base_url="https://api.deepseek.com",
            timeout=600.0,
        )

    def complete(self, messages: list[dict], *, thinking: bool, effort: str = "max") -> dict:
        last_error: Exception | None = None
        for attempt in range(3):
            try:
                request = {
                    "model": self.model,
                    "messages": messages,
                    "response_format": {"type": "json_object"},
                    "extra_body": {"thinking": {"type": "enabled" if thinking else "disabled"}},
                }
                if thinking:
                    request["reasoning_effort"] = effort
                response = self.client.chat.completions.create(**request)
                return parse_json_content(message_text(response))
            except Exception as exc:  # noqa: BLE001 - retry API and parse failures
                last_error = exc
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"DeepSeek request failed: {last_error}") from last_error

    def page_content(self, prompt: str, image_paths: list[Path]) -> list[dict]:
        content: list[dict] = [{"type": "text", "text": prompt}]
        for index, path in enumerate(image_paths, start=1):
            content.append({"type": "text", "text": f"Page {index}:"})
            content.append(image_part(path))
        return content

    def read_student(self, image_path: Path) -> dict:
        prompt = (
            "This is the first page of a student exam. Read the handwritten or printed "
            "student name and email. Return JSON only with keys name and email. "
            "Use an empty string when a field is missing or unreadable."
        )
        data = self.complete(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        image_part(image_path),
                    ],
                }
            ],
            thinking=True,
            effort="high",
        )
        name = str(data.get("name") or "").strip()
        email = str(data.get("email") or "").strip()
        return {"name": name, "email": email}

    def grade_pages(self, image_paths: list[Path], exam_dir: Path) -> dict:
        questions = load_exam_questions(exam_dir)
        rules = load_json(exam_dir / "grading_rule.json")
        key = load_json(exam_dir / "quick_check.json")

        print("Reading the student's answers...")
        transcription = self.complete(
            [
                {
                    "role": "user",
                    "content": self.page_content(
                        f"""
Read every photographed exam page, including handwriting and answers continued on later pages.
Transcribe the student's answer for every question. Do not grade yet.

Exam questions:
{questions}

Return JSON only:
{{
  "answers": {{
    "1.1": true,
    "1.2": false,
    "1.3": null,
    "1.4": true,
    "1.5": true,
    "1.6": false,
    "2.1": ["A", "C"],
    "2.2": [],
    "2.3": ["A"],
    "2.4": ["A", "C"],
    "2.5": ["A", "C"],
    "2.6": ["A", "B"],
    "3.1": "transcribed solution",
    "3.2": "transcribed solution",
    "3.3": "transcribed solution",
    "4": "transcribed solution",
    "5.1": "transcribed solution",
    "5.2": "transcribed solution",
    "6": "transcribed solution"
  }},
  "notes": "unreadable pages or answers that continue across pages"
}}

For 1.1 through 1.6, use true, false, or null if blank or unreadable.
For 2.1 through 2.6, return the selected letters, or [] if blank.
For coding questions, transcribe the student's code or written solution as completely as possible.
""".strip(),
                        image_paths,
                    ),
                }
            ],
            thinking=True,
            effort="max",
        )

        print("Checking answers against the questions...")
        graded = self.complete(
            [
                {
                    "role": "user",
                    "content": self.page_content(
                        f"""
Grade this photographed student exam.

Exam questions:
{questions}

Answer key for questions 1 and 2:
{json.dumps(key, indent=2)}

Grading rules:
{json.dumps(rules, indent=2)}

Student answers transcribed from the pages:
{json.dumps(transcription, indent=2, ensure_ascii=False)}

{REFERENCE_SOLUTIONS}

How to grade:
- Read each question first.
- Work out what a correct answer must do for that question.
- Check the student's work against the question, using the photos when the transcription is unclear.
- For questions 1 and 2, verify the answer key against the question, then record the student's answer.
  The official score for questions 1 and 2 is calculated later from the answer key.
- For questions 3, 4, 5, and 6, decide whether the student's solution meets the question.
  Accept equivalent logic, different variable names, and minor syntax mistakes when the idea is correct.
- Do not require the student to match a sample solution.
- Follow the grading rules, including partial credit and the instruction to avoid being overly strict.
- A blank or missing answer scores 0.
- Question 4 is one score out of 6. Question 6 is one score out of 10.
- Questions 3 and 5 are scored per sub-question out of 3.

Return JSON only with this shape:
{{
  "answers": {{
    "1.1": true,
    "1.2": false,
    "1.3": null,
    "1.4": true,
    "1.5": true,
    "1.6": false,
    "2.1": ["A", "C"],
    "2.2": [],
    "2.3": ["A"],
    "2.4": ["A", "C"],
    "2.5": ["A", "C"],
    "2.6": ["A", "B"],
    "3.1": "transcribed solution",
    "3.2": "transcribed solution",
    "3.3": "transcribed solution",
    "4": "transcribed solution",
    "5.1": "transcribed solution",
    "5.2": "transcribed solution",
    "6": "transcribed solution"
  }},
  "grades": {{
    "3.1": {{"score": 0, "comment": "short reason"}},
    "3.2": {{"score": 0, "comment": "short reason"}},
    "3.3": {{"score": 0, "comment": "short reason"}},
    "4": {{"score": 0, "comment": "short reason"}},
    "5.1": {{"score": 0, "comment": "short reason"}},
    "5.2": {{"score": 0, "comment": "short reason"}},
    "6": {{"score": 0, "comment": "short reason"}}
  }},
  "notes": "anything the instructor should know, such as unreadable pages"
}}
""".strip(),
                        image_paths,
                    ),
                }
            ],
            thinking=True,
            effort="max",
        )

        print("Double-checking the grades...")
        reviewed = self.complete(
            [
                {
                    "role": "user",
                    "content": self.page_content(
                        f"""
Review this exam grade. Check it again against the questions and the student's pages.

Exam questions:
{questions}

Answer key for questions 1 and 2:
{json.dumps(key, indent=2)}

Grading rules:
{json.dumps(rules, indent=2)}

Current grading result:
{json.dumps(graded, indent=2, ensure_ascii=False)}

{REFERENCE_SOLUTIONS}

Review rules:
- Re-read each question and the student's answer.
- Correct any transcription mistake you can see on the photos.
- Correct a score when the student's work meets the question but was marked down for differing from a sample solution.
- Correct a score when the work does not actually answer the question.
- Keep partial credit when the grading rules call for it.
- Return the same JSON shape as the current grading result, with answers, grades, and notes.
""".strip(),
                        image_paths,
                    ),
                }
            ],
            thinking=True,
            effort="max",
        )
        if not isinstance(reviewed.get("answers"), dict):
            reviewed["answers"] = graded.get("answers") or transcription.get("answers") or {}
        if not isinstance(reviewed.get("grades"), dict):
            reviewed["grades"] = graded.get("grades") or {}
        return reviewed


def as_bool(value) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"", "null", "none", "n/a", "blank", "unreadable"}:
        return None
    if text in {"true", "t", "yes", "y", "1"}:
        return True
    if text in {"false", "f", "no", "n", "0"}:
        return False
    if text.startswith("true"):
        return True
    if text.startswith("false"):
        return False
    return None


def as_choices(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        letters = re.findall(r"[A-Da-d]", value)
        return sorted({letter.upper() for letter in letters})
    if isinstance(value, (list, tuple, set)):
        found: set[str] = set()
        for item in value:
            found.update(as_choices(str(item)))
        return sorted(found)
    return []


def score_true_false(student, expected: bool) -> tuple[float, str]:
    parsed = as_bool(student)
    if parsed is None:
        return 0, "blank or unreadable"
    if parsed is expected:
        return 2, "correct"
    return 0, "incorrect"


def score_multiple_choice(student, expected: list[str]) -> tuple[float, str]:
    chosen = set(as_choices(student))
    correct = {item.upper() for item in expected}
    if not chosen:
        return 0, "blank or unreadable"
    if chosen == correct:
        return 2, "all correct"
    if chosen.isdisjoint(correct):
        return 0, "all wrong"
    return 1, "partially correct"


def clamp_score(value, maximum: float) -> float:
    try:
        score = float(value)
    except (TypeError, ValueError):
        return 0.0
    if score < 0:
        return 0.0
    if score > maximum:
        return float(maximum)
    return round(score, 2)


def grade_entry(raw_grades: dict, qid: str) -> dict:
    maximum = MAX_SCORES[qid]
    item = raw_grades.get(qid, {})
    if not isinstance(item, dict):
        item = {"score": item, "comment": ""}
    score = clamp_score(item.get("score", 0), maximum)
    comment = str(item.get("comment") or "").strip()
    return {"score": score, "max": maximum, "comment": comment}


def build_report(
    student_name: str,
    email: str,
    model_result: dict,
    answer_key: dict,
    image_names: list[str],
) -> dict:
    answers = model_result.get("answers") or {}
    if not isinstance(answers, dict):
        answers = {}
    raw_grades = model_result.get("grades") or {}
    if not isinstance(raw_grades, dict):
        raw_grades = {}

    breakdown: dict[str, dict] = {}

    q1_items = {}
    q1_total = 0.0
    for qid in Q1_IDS:
        score, comment = score_true_false(answers.get(qid), bool(answer_key[qid]))
        q1_items[qid] = {
            "score": score,
            "max": 2,
            "comment": comment,
            "student_answer": as_bool(answers.get(qid)),
            "expected": answer_key[qid],
        }
        q1_total += score
    breakdown["1"] = {"score": q1_total, "max": 12, "items": q1_items}

    q2_items = {}
    q2_total = 0.0
    for qid in Q2_IDS:
        score, comment = score_multiple_choice(answers.get(qid), list(answer_key[qid]))
        q2_items[qid] = {
            "score": score,
            "max": 2,
            "comment": comment,
            "student_answer": as_choices(answers.get(qid)),
            "expected": answer_key[qid],
        }
        q2_total += score
    breakdown["2"] = {"score": q2_total, "max": 12, "items": q2_items}

    q3_items = {}
    q3_total = 0.0
    for qid in Q3_IDS:
        q3_items[qid] = grade_entry(raw_grades, qid)
        q3_items[qid]["student_answer"] = answers.get(qid, "")
        q3_total += q3_items[qid]["score"]
    breakdown["3"] = {"score": q3_total, "max": 9, "items": q3_items}

    q4 = grade_entry(raw_grades, "4")
    q4["student_answer"] = answers.get("4", "")
    breakdown["4"] = {"score": q4["score"], "max": 6, "items": {"4": q4}}

    q5_items = {}
    q5_total = 0.0
    for qid in Q5_IDS:
        q5_items[qid] = grade_entry(raw_grades, qid)
        q5_items[qid]["student_answer"] = answers.get(qid, "")
        q5_total += q5_items[qid]["score"]
    breakdown["5"] = {"score": q5_total, "max": 6, "items": q5_items}

    q6 = grade_entry(raw_grades, "6")
    q6["student_answer"] = answers.get("6", "")
    breakdown["6"] = {"score": q6["score"], "max": 10, "items": {"6": q6}}

    total = sum(section["score"] for section in breakdown.values())
    return {
        "student_name": student_name,
        "student_email": email,
        "exam": "ET2100 Final Exam",
        "total": total,
        "max_total": 55,
        "questions": breakdown,
        "notes": str(model_result.get("notes") or "").strip(),
        "images": image_names,
        "graded_at": datetime.now().isoformat(timespec="seconds"),
    }


def format_report(report: dict) -> str:
    lines = [
        f"Student: {report['student_name']}",
        f"Email: {report['student_email'] or '(not found)'}",
        f"Exam: {report['exam']}",
        f"Total: {report['total']:g} / {report['max_total']}",
        "",
    ]
    for number, section in report["questions"].items():
        lines.append(f"Question {number}: {section['score']:g} / {section['max']}")
        for qid, item in section["items"].items():
            detail = f"  {qid}: {item['score']:g} / {item['max']}"
            if "student_answer" in item:
                detail += f"  answer={item['student_answer']}"
            if "expected" in item:
                detail += f"  expected={item['expected']}"
            lines.append(detail)
            if item.get("comment"):
                lines.append(f"    {item['comment']}")
        lines.append("")
    if report.get("notes"):
        lines.append(f"Notes: {report['notes']}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def save_report(folder: Path, report: dict, model_result: dict) -> None:
    (folder / "grade.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (folder / "grade.txt").write_text(format_report(report), encoding="utf-8")
    (folder / "model_response.json").write_text(
        json.dumps(model_result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def save_captures(folder: Path, frames: list) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for index, frame in enumerate(frames, start=1):
        path = folder / f"page_{index:02d}.jpg"
        if isinstance(frame, Path):
            image = Image.open(frame).convert("RGB")
            image.save(path, format="JPEG", quality=92)
        else:
            cv2.imwrite(str(path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        paths.append(path)
    return paths


def copy_existing_images(source: Path, folder: Path) -> list[Path]:
    files = sorted(
        path for path in source.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTS
    )
    if not files:
        raise SystemExit(f"No images found in {source}")
    return save_captures(folder, files)


def ask_name(suggested: str) -> str:
    if suggested:
        typed = input(f"Student name [{suggested}] (Enter to keep, or type a correction): ").strip()
        return typed or suggested
    while True:
        typed = input("Could not read the student name. Type the name: ").strip()
        if typed:
            return typed


def grade_student(
    grader: DeepSeekGrader,
    exam_dir: Path,
    frames: list,
    output_root: Path,
    known_name: str = "",
    known_email: str = "",
    source_folder: Path | None = None,
) -> Path:
    output_root.mkdir(parents=True, exist_ok=True)
    staging = output_root / f"_staging_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    if source_folder is not None:
        image_paths = copy_existing_images(source_folder, staging)
    else:
        image_paths = save_captures(staging, frames)

    print("Reading the student name from the first page...")
    identity = {"name": known_name, "email": known_email}
    if not identity["name"]:
        try:
            identity = grader.read_student(image_paths[0])
        except Exception as exc:  # noqa: BLE001
            print(f"Name lookup failed: {exc}")
            identity = {"name": "", "email": ""}

    name = identity.get("name") or known_name
    email = identity.get("email") or known_email
    if sys.stdin.isatty():
        name = ask_name(name)
    elif not name:
        name = "unknown_student"
    print(f"Student: {name}" + (f" <{email}>" if email else ""))

    folder = unique_student_dir(output_root, name)
    staging.rename(folder)
    image_paths = sorted(folder.glob("page_*.jpg"))

    print(f"Grading {len(image_paths)} page(s) for {name}...")
    model_result = grader.grade_pages(image_paths, exam_dir)
    report = build_report(
        name,
        email,
        model_result,
        load_json(exam_dir / "quick_check.json"),
        [path.name for path in image_paths],
    )
    save_report(folder, report, model_result)
    print(format_report(report))
    print(f"Saved to {folder}")
    return folder


def draw_overlay(frame, lines: list[str]):
    preview = frame.copy()
    y = 28
    for line in lines:
        cv2.putText(
            preview,
            line,
            (16, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 0),
            4,
            cv2.LINE_AA,
        )
        cv2.putText(
            preview,
            line,
            (16, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        y += 30
    return preview


def read_frame(cap, attempts: int = 12):
    for _ in range(attempts):
        ok, frame = cap.read()
        if ok and frame is not None:
            return frame
        time.sleep(0.05)
    return None


def try_open_camera(index: int, backend: int):
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        cap.release()
        return None
    frame = read_frame(cap)
    if frame is None:
        cap.release()
        return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    return cap


def open_camera(index: int):
    backends = []
    if sys.platform.startswith("win"):
        backends.extend([cv2.CAP_DSHOW, cv2.CAP_MSMF])
    backends.append(cv2.CAP_ANY)

    cap = None
    for backend in backends:
        cap = try_open_camera(index, backend)
        if cap is not None:
            return cap

    # The requested index may be a camera that opens but cannot deliver frames.
    for candidate in range(6):
        if candidate == index:
            continue
        for backend in backends:
            cap = try_open_camera(candidate, backend)
            if cap is not None:
                print(f"Camera {index} did not return frames. Using camera {candidate}.")
                return cap
    raise SystemExit(
        f"Could not open camera {index}. Close other apps using the camera, such as Windows Camera or Teams, "
        "and try --camera with another index."
    )


def capture_loop(args, grader: DeepSeekGrader, exam_dir: Path, output_root: Path) -> None:
    cap = open_camera(args.camera)
    window = "ET2100 Grader"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    frames: list = []
    status = "First page should show the student name."
    print("Camera ready. Press p to photograph a page, g to grade this student, u to undo, q to quit.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                status = "Camera frame failed. Check the camera."
                time.sleep(0.05)
                continue
            lines = [
                "p: photo   g: grade student   u: undo   q: quit",
                f"Pages captured: {len(frames)}",
                status,
            ]
            cv2.imshow(window, draw_overlay(frame, lines))
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                if frames:
                    incomplete = output_root / f"_incomplete_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
                    save_captures(incomplete, frames)
                    print(f"Saved unfinished captures to {incomplete}")
                break
            if key in (ord("p"), ord("P")):
                frames.append(frame.copy())
                status = f"Captured page {len(frames)}."
                print(status)
            elif key in (ord("u"), ord("U")):
                if frames:
                    frames.pop()
                    status = f"Removed last page. {len(frames)} page(s) left."
                    print(status)
                else:
                    status = "Nothing to undo."
            elif key in (ord("g"), ord("G"), 13):
                if not frames:
                    status = "Capture the first page before grading."
                    continue
                status = "Grading... look at the terminal."
                cv2.imshow(window, draw_overlay(frame, [
                    "p: photo   g: grade student   u: undo   q: quit",
                    f"Pages captured: {len(frames)}",
                    status,
                ]))
                cv2.waitKey(1)
                try:
                    grade_student(grader, exam_dir, frames, output_root)
                    frames = []
                    status = "Ready for the next student. First page should show the name."
                except Exception as exc:  # noqa: BLE001
                    status = "Grading failed. See the terminal."
                    print(f"Grading failed: {exc}")
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Photograph and grade ET2100 exams with DeepSeek.")
    parser.add_argument("--exam", type=Path, default=DEFAULT_EXAM, help="Exam folder with rules and answer key.")
    parser.add_argument("--camera", type=int, default=0, help="Camera index. Default is 0.")
    parser.add_argument("--output", type=Path, default=OUTPUT_ROOT, help="Folder for graded student work.")
    parser.add_argument(
        "--from-folder",
        type=Path,
        help="Grade images already saved in a folder instead of opening the camera.",
    )
    parser.add_argument("--name", default="", help="Student name to use with --from-folder.")
    return parser.parse_args()


def main() -> None:
    load_dotenv(ROOT / ".env")
    args = parse_args()
    exam_dir = resolve_exam_dir(args.exam if args.exam.is_absolute() else (ROOT / args.exam))
    if not (exam_dir / "grading_rule.json").exists():
        raise SystemExit(f"Missing grading_rule.json in {exam_dir}")
    if not (exam_dir / "questions.txt").exists():
        raise SystemExit(
            f"Missing questions.txt in {exam_dir}. Run convert_docx.py first."
        )
    grader = DeepSeekGrader()
    output_root = args.output if args.output.is_absolute() else (ROOT / args.output)

    if args.from_folder:
        source = args.from_folder if args.from_folder.is_absolute() else (ROOT / args.from_folder)
        grade_student(
            grader,
            exam_dir,
            [],
            output_root,
            known_name=args.name,
            source_folder=source,
        )
        return

    capture_loop(args, grader, exam_dir, output_root)


if __name__ == "__main__":
    main()
