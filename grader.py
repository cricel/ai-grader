"""Photograph an exam and grade it with DeepSeek or local Ollama vision."""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import shutil
import sys
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

import cv2
from openai import OpenAI
from PIL import Image

ROOT = Path(__file__).resolve().parent
COURSES_ROOT = ROOT / "courses"
DEFAULT_EXAM = COURSES_ROOT / "et2100"
OUTPUT_ROOT = ROOT / "graded"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
CAPTURE_WIDTH = 1920
CAPTURE_HEIGHT = 1080
PREVIEW_WIDTH = 480
PREVIEW_HEIGHT = 270

DEFAULT_NAME_PROMPT = (
    "This is the first page of a student exam. Read the handwritten or printed "
    "student name and email. Return JSON only with keys name and email. "
    "Use an empty string when a field is missing or unreadable."
)

DEFAULT_GRADE_PROMPT = """
Grade this photographed student exam. Read every page carefully, including handwriting and answers continued on later pages.

Exam questions:
{questions}

Answer key:
{answer_key}

Grading rules:
{grading_rules}

{reference_solutions}

Read each question, check the student's work against that question, and follow the grading rules.
Return JSON only with keys answers, grades, and notes.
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


def fill_prompt(template: str, values: dict[str, str]) -> str:
    filled = template
    for key, value in values.items():
        filled = filled.replace("{" + key + "}", value)
    return filled


def load_optional_text(path: Path, default: str = "") -> str:
    if path.exists():
        return path.read_text(encoding="utf-8").strip()
    return default


def load_exam_config(exam_dir: Path) -> dict:
    path = exam_dir / "exam.json"
    if path.exists():
        config = load_json(path)
    else:
        config = {}
    config.setdefault("name", exam_dir.name)
    config.setdefault("window_title", f"{exam_dir.name} Grader")
    config.setdefault("true_false_points", 2)
    config.setdefault("multiple_choice_points", 2)
    config.setdefault("multiple_choice_partial", 1)
    config.setdefault("max_scores", {})
    return config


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


def next_student_number(base: Path) -> int:
    highest = 0
    if base.exists():
        for path in base.iterdir():
            match = re.match(r"^(\d+)_", path.name)
            if path.is_dir() and match:
                highest = max(highest, int(match.group(1)))
    return highest + 1


def numbered_student_dir(base: Path, name: str, number: int | None = None) -> tuple[Path, int]:
    base.mkdir(parents=True, exist_ok=True)
    assigned = next_student_number(base) if number is None else number
    while True:
        folder = base / f"{assigned:02d}_{safe_folder_name(name)}"
        if not folder.exists():
            return folder, assigned
        assigned += 1


def unique_student_dir(base: Path, name: str) -> Path:
    folder, _number = numbered_student_dir(base, name)
    return folder


def encode_image_b64(path: Path, max_side: int = 2000, quality: int = 85) -> str:
    with Image.open(path) as image:
        image = image.convert("RGB")
        image.thumbnail((max_side, max_side))
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=quality, optimize=True)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def encode_image(path: Path, max_side: int = 2000, quality: int = 85) -> str:
    return f"data:image/jpeg;base64,{encode_image_b64(path, max_side, quality)}"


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


class VisionGrader:
    def page_content(self, prompt: str, image_paths: list[Path]) -> list[dict]:
        content: list[dict] = [{"type": "text", "text": prompt}]
        for index, path in enumerate(image_paths, start=1):
            content.append({"type": "text", "text": f"Page {index}:"})
            content.append(image_part(path))
        return content

    def read_student(self, image_path: Path, exam_dir: Path | None = None) -> dict:
        prompt = DEFAULT_NAME_PROMPT
        if exam_dir is not None:
            prompt = load_optional_text(exam_dir / "name_prompt.txt", DEFAULT_NAME_PROMPT)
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
            thinking=False,
        )
        name = str(data.get("name") or "").strip()
        email = str(data.get("email") or "").strip()
        return {"name": name, "email": email}

    def grade_pages(self, image_paths: list[Path], exam_dir: Path) -> dict:
        questions = load_exam_questions(exam_dir)
        rules = load_json(exam_dir / "grading_rule.json")
        key_path = exam_dir / "quick_check.json"
        key = load_json(key_path) if key_path.exists() else {}
        template = load_optional_text(exam_dir / "grade_prompt.txt", DEFAULT_GRADE_PROMPT)
        prompt = fill_prompt(template, {
            "questions": questions,
            "answer_key": json.dumps(key, indent=2),
            "grading_rules": json.dumps(rules, indent=2),
            "reference_solutions": load_optional_text(exam_dir / "reference_solutions.txt"),
        })
        result = self.complete(
            [{"role": "user", "content": self.page_content(prompt, image_paths)}],
            thinking=True,
            effort="max",
        )
        if not isinstance(result.get("answers"), dict):
            result["answers"] = {}
        if not isinstance(result.get("grades"), dict):
            result["grades"] = {}
        return result


class DeepSeekGrader(VisionGrader):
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


def ollama_messages(messages: list[dict]) -> list[dict]:
    converted = []
    for message in messages:
        content = message.get("content", "")
        if isinstance(content, str):
            converted.append({"role": message.get("role", "user"), "content": content})
            continue
        texts = []
        images = []
        for part in content:
            if part.get("type") == "text":
                texts.append(part.get("text", ""))
            elif part.get("type") == "image_url":
                url = part.get("image_url", {}).get("url", "")
                if "," in url:
                    images.append(url.split(",", 1)[1])
                elif url:
                    images.append(url)
        item = {"role": message.get("role", "user"), "content": "\n".join(texts)}
        if images:
            item["images"] = images
        converted.append(item)
    return converted


class OllamaGrader(VisionGrader):
    def __init__(self) -> None:
        host = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").strip().rstrip("/")
        if not host.startswith("http://") and not host.startswith("https://"):
            host = "http://" + host
        self.host = host
        self.model = os.environ.get("OLLAMA_MODEL", "qwen3.8:27b").strip() or "qwen3.8:27b"
        try:
            with urllib.request.urlopen(self.host + "/api/tags", timeout=5) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except Exception as exc:  # noqa: BLE001
            raise SystemExit(
                f"Could not reach Ollama at {self.host}. Start Ollama in WSL and try again. {exc}"
            ) from exc
        names = {item.get("name") for item in payload.get("models", [])}
        if self.model not in names and f"{self.model}:latest" not in names:
            raise SystemExit(f"Ollama model {self.model} is not installed.")

    def complete(self, messages: list[dict], *, thinking: bool, effort: str = "max") -> dict:
        last_error: Exception | None = None
        body = {
            "model": self.model,
            "messages": ollama_messages(messages),
            "stream": False,
            "format": "json",
            "think": thinking,
            "options": {
                "num_ctx": int(os.environ.get("OLLAMA_NUM_CTX", "32768")),
            },
        }
        encoded = json.dumps(body).encode("utf-8")
        for attempt in range(3):
            try:
                request = urllib.request.Request(
                    self.host + "/api/chat",
                    data=encoded,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(request, timeout=1800) as response:
                    payload = json.loads(response.read().decode("utf-8"))
                content = (payload.get("message") or {}).get("content") or ""
                return parse_json_content(content)
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace").strip()
                last_error = RuntimeError(f"HTTP {exc.code}: {detail or exc.reason}")
                time.sleep(1.5 * (attempt + 1))
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"Ollama request failed: {last_error}") from last_error


def build_grader(backend: str) -> VisionGrader:
    chosen = (backend or os.environ.get("GRADER_BACKEND", "ollama")).strip().lower()
    if chosen == "deepseek":
        return DeepSeekGrader()
    if chosen == "ollama":
        return OllamaGrader()
    raise SystemExit("Backend must be ollama or deepseek.")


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


def score_true_false(student, expected: bool, points: float) -> tuple[float, str]:
    parsed = as_bool(student)
    if parsed is None:
        return 0, "blank or unreadable"
    if parsed is bool(expected):
        return points, "correct"
    return 0, "incorrect"


def score_multiple_choice(
    student,
    expected: list[str],
    points: float,
    partial: float,
) -> tuple[float, str]:
    chosen = set(as_choices(student))
    correct = {str(item).upper() for item in expected}
    if not chosen:
        return 0, "blank or unreadable"
    if chosen == correct:
        return points, "all correct"
    if chosen.isdisjoint(correct):
        return 0, "all wrong"
    return partial, "partially correct"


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


def grade_entry(raw_grades: dict, qid: str, maximum: float) -> dict:
    item = raw_grades.get(qid, {})
    if not isinstance(item, dict):
        item = {"score": item, "comment": ""}
    score = clamp_score(item.get("score", 0), maximum)
    comment = str(item.get("comment") or "").strip()
    return {"score": score, "max": maximum, "comment": comment}


def question_group(qid: str) -> str:
    return qid.split(".", 1)[0]


def add_item(breakdown: dict, qid: str, item: dict) -> None:
    group = question_group(qid)
    section = breakdown.setdefault(group, {"score": 0.0, "max": 0.0, "items": {}})
    section["items"][qid] = item
    section["score"] += item["score"]
    section["max"] += item["max"]


def build_report(
    student_name: str,
    email: str,
    model_result: dict,
    answer_key: dict,
    image_names: list[str],
    exam_config: dict,
) -> dict:
    answers = model_result.get("answers") or {}
    if not isinstance(answers, dict):
        answers = {}
    raw_grades = model_result.get("grades") or {}
    if not isinstance(raw_grades, dict):
        raw_grades = {}

    breakdown: dict[str, dict] = {}
    true_false_points = float(exam_config.get("true_false_points", 2))
    choice_points = float(exam_config.get("multiple_choice_points", 2))
    choice_partial = float(exam_config.get("multiple_choice_partial", 1))

    for qid, expected in answer_key.items():
        if isinstance(expected, bool):
            score, comment = score_true_false(answers.get(qid), expected, true_false_points)
            add_item(breakdown, qid, {
                "score": score,
                "max": true_false_points,
                "comment": comment,
                "student_answer": as_bool(answers.get(qid)),
                "expected": expected,
            })
        elif isinstance(expected, list):
            score, comment = score_multiple_choice(
                answers.get(qid),
                expected,
                choice_points,
                choice_partial,
            )
            add_item(breakdown, qid, {
                "score": score,
                "max": choice_points,
                "comment": comment,
                "student_answer": as_choices(answers.get(qid)),
                "expected": expected,
            })

    max_scores = exam_config.get("max_scores") or {}
    for qid, maximum in max_scores.items():
        if qid in answer_key:
            continue
        item = grade_entry(raw_grades, str(qid), float(maximum))
        item["student_answer"] = answers.get(qid, answers.get(str(qid), ""))
        add_item(breakdown, str(qid), item)

    total = sum(section["score"] for section in breakdown.values())
    max_total = sum(section["max"] for section in breakdown.values())
    return {
        "student_name": student_name,
        "student_email": email,
        "exam": exam_config.get("name", "Exam"),
        "total": total,
        "max_total": max_total,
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


def save_page(folder: Path, index: int, frame) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"page_{index:02d}.jpg"
    cv2.imwrite(str(path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    return path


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


def read_name_from_frame(grader: VisionGrader, frame, output_root: Path, exam_dir: Path) -> dict:
    output_root.mkdir(parents=True, exist_ok=True)
    path = output_root / f"_name_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.jpg"
    cv2.imwrite(str(path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    try:
        return grader.read_student(path, exam_dir)
    except Exception as exc:  # noqa: BLE001
        return {"name": "", "email": "", "error": str(exc)}
    finally:
        path.unlink(missing_ok=True)


def grade_saved_student(
    grader: VisionGrader,
    exam_dir: Path,
    folder: Path,
    name: str,
    email: str,
    label: str = "",
    active: list[str] | None = None,
    lock: threading.Lock | None = None,
) -> None:
    display = label or name
    if active is not None and lock is not None:
        with lock:
            active.append(display)
    print(f"Grading {display}")
    image_paths = sorted(folder.glob("page_*.jpg"))
    try:
        model_result = grader.grade_pages(image_paths, exam_dir)
        key_path = exam_dir / "quick_check.json"
        report = build_report(
            name,
            email,
            model_result,
            load_json(key_path) if key_path.exists() else {},
            [path.name for path in image_paths],
            load_exam_config(exam_dir),
        )
        save_report(folder, report, model_result)
        (folder / "grade_error.txt").unlink(missing_ok=True)
        print(f"Finished {display}")
    except Exception as exc:  # noqa: BLE001
        (folder / "grade_error.txt").write_text(str(exc) + "\n", encoding="utf-8")
        print(f"Failed {display}")
    finally:
        if active is not None and lock is not None:
            with lock:
                if display in active:
                    active.remove(display)


def save_student_pages(
    output_root: Path,
    frames: list,
    name: str,
) -> Path:
    output_root.mkdir(parents=True, exist_ok=True)
    folder = unique_student_dir(output_root, name or "unknown_student")
    save_captures(folder, frames)
    return folder


def start_grading_thread(
    grader: VisionGrader,
    exam_dir: Path,
    folder: Path,
    name: str,
    email: str,
    workers: list[threading.Thread],
    label: str = "",
    active: list[str] | None = None,
    lock: threading.Lock | None = None,
) -> None:
    worker = threading.Thread(
        target=grade_saved_student,
        args=(grader, exam_dir, folder, name, email, label, active, lock),
        daemon=False,
    )
    worker.start()
    workers.append(worker)


def grade_student(
    grader: VisionGrader,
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

    identity = {"name": known_name, "email": known_email}
    if not identity["name"]:
        try:
            identity = grader.read_student(image_paths[0], exam_dir)
        except Exception:
            identity = {"name": "", "email": ""}

    name = identity.get("name") or known_name or "unknown_student"
    email = identity.get("email") or known_email
    folder = unique_student_dir(output_root, name)
    staging.rename(folder)
    grade_saved_student(grader, exam_dir, folder, name, email)
    return folder


def capture_frame(frame):
    if frame.shape[1] == CAPTURE_WIDTH and frame.shape[0] == CAPTURE_HEIGHT:
        return frame
    return cv2.resize(frame, (CAPTURE_WIDTH, CAPTURE_HEIGHT), interpolation=cv2.INTER_AREA)


def draw_overlay(frame, lines: list[str]):
    preview = cv2.resize(frame, (PREVIEW_WIDTH, PREVIEW_HEIGHT), interpolation=cv2.INTER_AREA)
    y = 18
    for line in lines:
        cv2.putText(
            preview,
            line,
            (8, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (0, 0, 0),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            preview,
            line,
            (8, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        y += 18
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
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAPTURE_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAPTURE_HEIGHT)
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
        f"Could not open camera {index}. The camera opened but returned no frames. "
        "Close the Windows Camera app, Teams, or any other app using the camera, then run the grader again."
    )


def capture_loop(args, grader: VisionGrader, exam_dir: Path, output_root: Path) -> None:
    cap = open_camera(args.camera)
    window = str(load_exam_config(exam_dir).get("window_title") or "Exam Grader")
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, PREVIEW_WIDTH, PREVIEW_HEIGHT)
    frames: list = []
    sized_preview = False
    student_name = ""
    student_email = ""
    student_number = 0
    student_folder: Path | None = None
    workers: list[threading.Thread] = []
    grading_now: list[str] = []
    grading_lock = threading.Lock()
    status = "First page should show the student name."
    print("Camera ready. Press p to photograph a page, g to grade this student, u to undo, q to quit.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                status = "Camera frame failed. Check the camera."
                time.sleep(0.05)
                continue
            frame = capture_frame(frame)
            with grading_lock:
                grading_text = ", ".join(grading_now) if grading_now else "none"
            current_text = (
                f"{student_number:02d} {student_name}"
                if student_name
                else "waiting for first page"
            )
            lines = [
                "p: photo   g: grade student   u: undo   q: quit",
                f"Current: {current_text}",
                f"Pages: {len(frames)}",
                f"Grading: {grading_text}",
                status,
            ]
            cv2.imshow(window, draw_overlay(frame, lines))
            if not sized_preview:
                cv2.resizeWindow(window, PREVIEW_WIDTH, PREVIEW_HEIGHT)
                sized_preview = True
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key in (ord("p"), ord("P")):
                if not frames:
                    status = "Reading student name..."
                    cv2.imshow(window, draw_overlay(frame, [
                        "p: photo   g: grade student   u: undo   q: quit",
                        "Current: waiting for first page",
                        "Pages: 1",
                        status,
                    ]))
                    cv2.resizeWindow(window, PREVIEW_WIDTH, PREVIEW_HEIGHT)
                    cv2.waitKey(1)
                    identity = read_name_from_frame(grader, frame, output_root, exam_dir)
                    student_name = identity.get("name") or "unknown_student"
                    student_email = identity.get("email") or ""
                    student_folder, student_number = numbered_student_dir(output_root, student_name)
                    student_folder.mkdir(parents=True, exist_ok=True)
                    frames.append(frame.copy())
                    save_page(student_folder, 1, frames[0])
                    status = f"Captured page 1."
                    print(f"Student {student_number:02d}: {student_name}")
                    print(f"Saved pages to {student_folder}")
                else:
                    frames.append(frame.copy())
                    if student_folder is not None:
                        save_page(student_folder, len(frames), frames[-1])
                    status = f"Captured page {len(frames)}."
            elif key in (ord("u"), ord("U")):
                if frames:
                    frames.pop()
                    if student_folder is not None:
                        last_page = student_folder / f"page_{len(frames) + 1:02d}.jpg"
                        last_page.unlink(missing_ok=True)
                    if not frames:
                        if student_folder is not None and student_folder.exists():
                            shutil.rmtree(student_folder)
                        student_name = ""
                        student_email = ""
                        student_number = 0
                        student_folder = None
                    status = f"Removed last page. {len(frames)} page(s) left."
                else:
                    status = "Nothing to undo."
            elif key in (ord("g"), ord("G"), 13):
                if not frames or student_folder is None:
                    status = "Capture the first page before grading."
                    continue
                label = f"{student_number:02d} {student_name or 'unknown_student'}"
                start_grading_thread(
                    grader,
                    exam_dir,
                    student_folder,
                    student_name or "unknown_student",
                    student_email,
                    workers,
                    label,
                    grading_now,
                    grading_lock,
                )
                print(f"Queued grading for {label}")
                frames = []
                student_name = ""
                student_email = ""
                student_number = 0
                student_folder = None
                status = "Ready for the next student. First page should show the name."
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        for worker in workers:
            worker.join()
        cap.release()
        cv2.destroyAllWindows()


def resolve_course_dir(course: str | Path) -> Path:
    path = Path(course)
    if path.is_absolute():
        return resolve_exam_dir(path)
    under_courses = resolve_exam_dir(COURSES_ROOT / path)
    if under_courses.exists():
        return under_courses
    return resolve_exam_dir(ROOT / path)


def available_exam_folders() -> list[str]:
    names = []
    if not COURSES_ROOT.exists():
        return names
    for path in sorted(COURSES_ROOT.iterdir(), key=lambda item: item.name.lower()):
        if not path.is_dir() or path.name.startswith("."):
            continue
        if (path / "grading_rule.json").exists() and (path / "questions.txt").exists():
            names.append(path.name)
        elif path.is_dir():
            names.append(path.name)
    return names


def choose_settings(
    *,
    default_backend: str = "",
    default_exam: str = "",
) -> tuple[str, Path]:
    import tkinter as tk
    from tkinter import messagebox, ttk

    exams = available_exam_folders()
    if not exams:
        raise SystemExit(f"No course folders found in {COURSES_ROOT}")
    default_course = default_exam if default_exam in exams else (
        DEFAULT_EXAM.name if DEFAULT_EXAM.name in exams else exams[0]
    )
    default_backend = (default_backend or os.environ.get("GRADER_BACKEND", "ollama")).strip().lower()
    if default_backend not in {"ollama", "deepseek"}:
        default_backend = "ollama"

    selection: dict[str, str | Path | None] = {"backend": None, "exam": None}

    root = tk.Tk()
    root.title("AI Exam Grader")
    root.resizable(False, False)
    root.attributes("-topmost", True)

    frame = ttk.Frame(root, padding=16)
    frame.grid(row=0, column=0, sticky="nsew")

    ttk.Label(frame, text="Backend").grid(row=0, column=0, sticky="w", pady=(0, 4))
    backend_var = tk.StringVar(value=default_backend)
    backend_box = ttk.Combobox(
        frame,
        textvariable=backend_var,
        values=["ollama", "deepseek"],
        state="readonly",
        width=28,
    )
    backend_box.grid(row=1, column=0, sticky="ew", pady=(0, 12))

    ttk.Label(frame, text="Course").grid(row=2, column=0, sticky="w", pady=(0, 4))
    course_var = tk.StringVar(value=default_course)
    course_box = ttk.Combobox(
        frame,
        textvariable=course_var,
        values=exams,
        state="readonly",
        width=28,
    )
    course_box.grid(row=3, column=0, sticky="ew", pady=(0, 4))
    ttk.Label(
        frame,
        text=f"Courses are loaded from the {COURSES_ROOT.name} folder.",
        foreground="#555555",
    ).grid(row=4, column=0, sticky="w", pady=(0, 12))

    status = ttk.Label(frame, text="")
    status.grid(row=5, column=0, sticky="w", pady=(0, 8))

    def start() -> None:
        backend = backend_var.get().strip().lower()
        course = course_var.get().strip()
        if backend not in {"ollama", "deepseek"}:
            messagebox.showerror("AI Exam Grader", "Choose ollama or deepseek.")
            return
        if course not in exams:
            messagebox.showerror("AI Exam Grader", "Choose a course from the list.")
            return
        exam_dir = resolve_course_dir(course)
        if not exam_dir.exists() or not exam_dir.is_dir():
            messagebox.showerror("AI Exam Grader", f"Course folder not found: {course}")
            return
        if not (exam_dir / "grading_rule.json").exists():
            messagebox.showerror("AI Exam Grader", f"Missing grading_rule.json in {exam_dir.name}")
            return
        if not (exam_dir / "questions.txt").exists():
            messagebox.showerror(
                "AI Exam Grader",
                f"Missing questions.txt in {exam_dir.name}. Run convert_docx.py first.",
            )
            return
        selection["backend"] = backend
        selection["exam"] = exam_dir
        root.destroy()

    def cancel() -> None:
        root.destroy()

    buttons = ttk.Frame(frame)
    buttons.grid(row=6, column=0, sticky="e")
    ttk.Button(buttons, text="Cancel", command=cancel).grid(row=0, column=0, padx=(0, 8))
    ttk.Button(buttons, text="Start", command=start).grid(row=0, column=1)

    root.bind("<Return>", lambda _event: start())
    root.bind("<Escape>", lambda _event: cancel())
    root.update_idletasks()
    width = root.winfo_width()
    height = root.winfo_height()
    x = (root.winfo_screenwidth() - width) // 2
    y = (root.winfo_screenheight() - height) // 3
    root.geometry(f"+{x}+{y}")
    root.mainloop()

    if selection["backend"] is None or selection["exam"] is None:
        raise SystemExit(0)
    return str(selection["backend"]), Path(selection["exam"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Photograph and grade exams.")
    parser.add_argument(
        "--backend",
        choices=["ollama", "deepseek"],
        default="",
        help="Optional. Prefer the startup dropdown unless scripting.",
    )
    parser.add_argument(
        "--exam",
        type=Path,
        default=None,
        help="Optional. Prefer the startup course box unless scripting.",
    )
    parser.add_argument("--camera", type=int, default=0, help="Camera index. Default is 0.")
    parser.add_argument("--output", type=Path, default=None, help="Folder for graded student work.")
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

    if args.from_folder is not None:
        if args.exam is None:
            raise SystemExit("When using --from-folder, also pass --exam <course folder>.")
        exam_dir = resolve_course_dir(args.exam)
        backend = args.backend
    else:
        default_exam = ""
        if args.exam is not None:
            default_exam = args.exam.name if isinstance(args.exam, Path) else str(args.exam)
        backend, exam_dir = choose_settings(
            default_backend=args.backend,
            default_exam=default_exam,
        )

    if not (exam_dir / "grading_rule.json").exists():
        raise SystemExit(f"Missing grading_rule.json in {exam_dir}")
    if not (exam_dir / "questions.txt").exists():
        raise SystemExit(
            f"Missing questions.txt in {exam_dir}. Run convert_docx.py first."
        )
    grader = build_grader(backend)
    print(f"Using {backend or os.environ.get('GRADER_BACKEND', 'ollama')} backend")
    print(f"Course folder: {exam_dir.name}")
    if args.output is None:
        output_root = OUTPUT_ROOT / exam_dir.name
    elif args.output.is_absolute():
        output_root = args.output
    else:
        output_root = ROOT / args.output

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
