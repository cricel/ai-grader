"""Photograph exams and grade them with Ollama, DeepSeek, or ChatGPT vision."""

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
COURSES = ROOT / "courses"
OUTPUT = ROOT / "graded"
CAPTURE = (1920, 1080)
PREVIEW = (480, 270)
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
BACKENDS = ("ollama", "deepseek", "chatgpt")

NAME_PROMPT = (
    "This is the first page of a student exam. Read the handwritten or printed "
    "student name and email. Return JSON only with keys name and email. "
    "Use an empty string when a field is missing or unreadable."
)
GRADE_PROMPT = """
Grade this photographed student exam. Read every page carefully, including handwriting.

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
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def read_text(path: Path, default: str = "") -> str:
    return path.read_text(encoding="utf-8").strip() if path.exists() else default


def fill(template: str, values: dict[str, str]) -> str:
    for key, value in values.items():
        template = template.replace("{" + key + "}", value)
    return template


def exam_config(exam_dir: Path) -> dict:
    cfg = read_json(exam_dir / "exam.json")
    cfg.setdefault("name", exam_dir.name)
    cfg.setdefault("window_title", f"{exam_dir.name} Grader")
    cfg.setdefault("true_false_points", 2)
    cfg.setdefault("multiple_choice_points", 2)
    cfg.setdefault("multiple_choice_partial", 1)
    cfg.setdefault("max_scores", {})
    return cfg


def require_exam(exam_dir: Path) -> None:
    if not (exam_dir / "grading_rule.json").exists():
        raise SystemExit(f"Missing grading_rule.json in {exam_dir}")
    if not (exam_dir / "questions.txt").exists():
        raise SystemExit(f"Missing questions.txt in {exam_dir}. Run convert_docx.py first.")


def resolve_course(name: str | Path) -> Path:
    path = Path(name)
    if not path.is_absolute():
        path = COURSES / path
    if path.exists():
        return path
    parent, wanted = path.parent, path.name.lower()
    if parent.exists():
        for item in parent.iterdir():
            if item.is_dir() and item.name.lower() == wanted:
                return item
    return path


def course_names() -> list[str]:
    if not COURSES.exists():
        return []
    return sorted(
        p.name for p in COURSES.iterdir()
        if p.is_dir() and not p.name.startswith(".")
    )


def safe_name(name: str) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "", name).strip(" .")
    cleaned = re.sub(r"\s+", " ", cleaned) or "unknown_student"
    return cleaned[:80]


def next_folder(base: Path, name: str) -> tuple[Path, int]:
    base.mkdir(parents=True, exist_ok=True)
    number = 1
    for path in base.iterdir():
        match = re.match(r"^(\d+)_", path.name)
        if path.is_dir() and match:
            number = max(number, int(match.group(1)) + 1)
    while True:
        folder = base / f"{number:02d}_{safe_name(name)}"
        if not folder.exists():
            return folder, number
        number += 1


def image_b64(path: Path) -> str:
    with Image.open(path) as image:
        image = image.convert("RGB")
        image.thumbnail((2000, 2000))
        buf = io.BytesIO()
        image.save(buf, format="JPEG", quality=85, optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def image_part(path: Path) -> dict:
    # "high" is correct for OpenAI OCR; DeepSeek treats it like original resolution.
    return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64(path)}", "detail": "high"}}


def parse_json(text: str) -> dict:
    cleaned = (text or "").strip()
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
        raise ValueError("Model response was not a JSON object.")
    return data


def retry(fn, tries: int = 3):
    err = None
    for attempt in range(tries):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001
            err = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(err) from err


class VisionGrader:
    def pages(self, prompt: str, paths: list[Path]) -> list[dict]:
        content: list[dict] = [{"type": "text", "text": prompt}]
        for i, path in enumerate(paths, 1):
            content += [{"type": "text", "text": f"Page {i}:"}, image_part(path)]
        return content

    def read_student(self, image: Path, exam_dir: Path) -> dict:
        prompt = read_text(exam_dir / "name_prompt.txt", NAME_PROMPT)
        data = self.complete(
            [{"role": "user", "content": [{"type": "text", "text": prompt}, image_part(image)]}],
            thinking=False,
        )
        return {"name": str(data.get("name") or "").strip(), "email": str(data.get("email") or "").strip()}

    def grade_pages(self, paths: list[Path], exam_dir: Path) -> dict:
        prompt = fill(read_text(exam_dir / "grade_prompt.txt", GRADE_PROMPT), {
            "questions": read_text(exam_dir / "questions.txt"),
            "answer_key": json.dumps(read_json(exam_dir / "quick_check.json"), indent=2),
            "grading_rules": json.dumps(read_json(exam_dir / "grading_rule.json"), indent=2),
            "reference_solutions": read_text(exam_dir / "reference_solutions.txt"),
        })
        result = self.complete([{"role": "user", "content": self.pages(prompt, paths)}], thinking=True)
        result.setdefault("answers", {})
        result.setdefault("grades", {})
        if not isinstance(result["answers"], dict):
            result["answers"] = {}
        if not isinstance(result["grades"], dict):
            result["grades"] = {}
        return result


class DeepSeekGrader(VisionGrader):
    def __init__(self) -> None:
        key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
        if not key:
            raise SystemExit("DEEPSEEK_API_KEY is not set.")
        self.model = os.environ.get("DEEPSEEK_MODEL", "deepseek-flash").strip() or "deepseek-flash"
        self.client = OpenAI(api_key=key, base_url="https://api.deepseek.com", timeout=600.0)

    def complete(self, messages: list[dict], *, thinking: bool, effort: str = "max") -> dict:
        def call():
            kwargs = {
                "model": self.model,
                "messages": messages,
                "response_format": {"type": "json_object"},
                "extra_body": {"thinking": {"type": "enabled" if thinking else "disabled"}},
            }
            if thinking:
                kwargs["reasoning_effort"] = effort
            content = self.client.chat.completions.create(**kwargs).choices[0].message.content
            return parse_json(content if isinstance(content, str) else "")

        return retry(call)


class ChatGPTGrader(VisionGrader):
    def __init__(self) -> None:
        key = os.environ.get("OPENAI_API_KEY", "").strip()
        if not key:
            raise SystemExit("OPENAI_API_KEY is not set.")
        self.model = os.environ.get("OPENAI_MODEL", "gpt-4.1").strip() or "gpt-4.1"
        self.client = OpenAI(api_key=key, timeout=600.0)

    def complete(self, messages: list[dict], *, thinking: bool, effort: str = "max") -> dict:
        def call():
            kwargs = {
                "model": self.model,
                "messages": messages,
                "response_format": {"type": "json_object"},
            }
            if thinking and re.match(r"^o\d", self.model):
                kwargs["reasoning_effort"] = "high" if effort == "max" else effort
            content = self.client.chat.completions.create(**kwargs).choices[0].message.content
            return parse_json(content if isinstance(content, str) else "")

        return retry(call)


class OllamaGrader(VisionGrader):
    def __init__(self) -> None:
        host = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").strip().rstrip("/")
        if not host.startswith(("http://", "https://")):
            host = "http://" + host
        self.host = host
        self.model = os.environ.get("OLLAMA_MODEL", "qwen3.8:27b").strip() or "qwen3.8:27b"
        try:
            with urllib.request.urlopen(self.host + "/api/tags", timeout=5) as resp:
                names = {m.get("name") for m in json.loads(resp.read().decode()).get("models", [])}
        except Exception as exc:  # noqa: BLE001
            raise SystemExit(f"Could not reach Ollama at {self.host}. {exc}") from exc
        if self.model not in names and f"{self.model}:latest" not in names:
            raise SystemExit(f"Ollama model {self.model} is not installed.")

    def complete(self, messages: list[dict], *, thinking: bool, effort: str = "max") -> dict:
        converted = []
        for msg in messages:
            content = msg.get("content", "")
            if isinstance(content, str):
                converted.append({"role": msg.get("role", "user"), "content": content})
                continue
            texts, images = [], []
            for part in content:
                if part.get("type") == "text":
                    texts.append(part.get("text", ""))
                elif part.get("type") == "image_url":
                    url = part.get("image_url", {}).get("url", "")
                    images.append(url.split(",", 1)[1] if "," in url else url)
            item = {"role": msg.get("role", "user"), "content": "\n".join(texts)}
            if images:
                item["images"] = images
            converted.append(item)

        body = json.dumps({
            "model": self.model,
            "messages": converted,
            "stream": False,
            "format": "json",
            "think": thinking,
            "options": {"num_ctx": int(os.environ.get("OLLAMA_NUM_CTX", "32768"))},
        }).encode()

        def call():
            req = urllib.request.Request(
                self.host + "/api/chat",
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=1800) as resp:
                    payload = json.loads(resp.read().decode())
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace").strip()
                raise RuntimeError(f"HTTP {exc.code}: {detail or exc.reason}") from exc
            return parse_json((payload.get("message") or {}).get("content") or "")

        return retry(call)


def build_grader(backend: str) -> VisionGrader:
    chosen = (backend or os.environ.get("GRADER_BACKEND", "ollama")).strip().lower()
    if chosen == "ollama":
        return OllamaGrader()
    if chosen == "deepseek":
        return DeepSeekGrader()
    if chosen in {"chatgpt", "openai"}:
        return ChatGPTGrader()
    raise SystemExit(f"Backend must be one of: {', '.join(BACKENDS)}.")


def as_bool(value) -> bool | None:
    if isinstance(value, bool):
        return value
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in {"", "null", "none", "n/a", "blank", "unreadable"}:
        return None
    if text in {"true", "t", "yes", "y", "1"} or text.startswith("true"):
        return True
    if text in {"false", "f", "no", "n", "0"} or text.startswith("false"):
        return False
    return None


def as_choices(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return sorted({c.upper() for c in re.findall(r"[A-Da-d]", value)})
    if isinstance(value, (list, tuple, set)):
        found: set[str] = set()
        for item in value:
            found.update(as_choices(str(item)))
        return sorted(found)
    return []


def clamp(value, maximum: float) -> float:
    try:
        score = float(value)
    except (TypeError, ValueError):
        return 0.0
    return round(min(max(score, 0.0), float(maximum)), 2)


def add_item(breakdown: dict, qid: str, item: dict) -> None:
    group = qid.split(".", 1)[0]
    section = breakdown.setdefault(group, {"score": 0.0, "max": 0.0, "items": {}})
    section["items"][qid] = item
    section["score"] += item["score"]
    section["max"] += item["max"]


def build_report(name: str, email: str, model: dict, key: dict, images: list[str], cfg: dict) -> dict:
    answers = model.get("answers") if isinstance(model.get("answers"), dict) else {}
    grades = model.get("grades") if isinstance(model.get("grades"), dict) else {}
    breakdown: dict[str, dict] = {}
    tf = float(cfg.get("true_false_points", 2))
    mc = float(cfg.get("multiple_choice_points", 2))
    partial = float(cfg.get("multiple_choice_partial", 1))

    for qid, expected in key.items():
        if isinstance(expected, bool):
            parsed = as_bool(answers.get(qid))
            if parsed is None:
                score, comment = 0.0, "blank or unreadable"
            elif parsed is expected:
                score, comment = tf, "correct"
            else:
                score, comment = 0.0, "incorrect"
            add_item(breakdown, qid, {
                "score": score, "max": tf, "comment": comment,
                "student_answer": parsed, "expected": expected,
            })
        elif isinstance(expected, list):
            chosen = set(as_choices(answers.get(qid)))
            correct = {str(x).upper() for x in expected}
            if not chosen:
                score, comment = 0.0, "blank or unreadable"
            elif chosen == correct:
                score, comment = mc, "all correct"
            elif chosen.isdisjoint(correct):
                score, comment = 0.0, "all wrong"
            else:
                score, comment = partial, "partially correct"
            add_item(breakdown, qid, {
                "score": score, "max": mc, "comment": comment,
                "student_answer": sorted(chosen), "expected": expected,
            })

    for qid, maximum in (cfg.get("max_scores") or {}).items():
        if qid in key:
            continue
        raw = grades.get(qid, {})
        if not isinstance(raw, dict):
            raw = {"score": raw, "comment": ""}
        item = {
            "score": clamp(raw.get("score", 0), float(maximum)),
            "max": float(maximum),
            "comment": str(raw.get("comment") or "").strip(),
            "student_answer": answers.get(qid, ""),
        }
        add_item(breakdown, str(qid), item)

    return {
        "student_name": name,
        "student_email": email,
        "exam": cfg.get("name", "Exam"),
        "total": sum(s["score"] for s in breakdown.values()),
        "max_total": sum(s["max"] for s in breakdown.values()),
        "questions": breakdown,
        "notes": str(model.get("notes") or "").strip(),
        "images": images,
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
        lines.extend([f"Notes: {report['notes']}", ""])
    return "\n".join(lines).rstrip() + "\n"


def save_report(folder: Path, report: dict, model: dict) -> None:
    (folder / "grade.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (folder / "grade.txt").write_text(format_report(report), encoding="utf-8")
    (folder / "model_response.json").write_text(json.dumps(model, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def save_page(folder: Path, index: int, frame) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"page_{index:02d}.jpg"
    cv2.imwrite(str(path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    return path


def save_images(folder: Path, frames: list) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, frame in enumerate(frames, 1):
        path = folder / f"page_{i:02d}.jpg"
        if isinstance(frame, Path):
            Image.open(frame).convert("RGB").save(path, format="JPEG", quality=92)
        else:
            cv2.imwrite(str(path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        paths.append(path)
    return paths


def grade_folder(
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
    try:
        paths = sorted(folder.glob("page_*.jpg"))
        model = grader.grade_pages(paths, exam_dir)
        report = build_report(
            name, email, model, read_json(exam_dir / "quick_check.json"),
            [p.name for p in paths], exam_config(exam_dir),
        )
        save_report(folder, report, model)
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


def grade_from_disk(grader: VisionGrader, exam_dir: Path, source: Path, output: Path, name: str = "") -> Path:
    files = sorted(p for p in source.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if not files:
        raise SystemExit(f"No images found in {source}")
    staging = output / f"_staging_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    paths = save_images(staging, files)
    identity = {"name": name, "email": ""}
    if not identity["name"]:
        try:
            identity = grader.read_student(paths[0], exam_dir)
        except Exception:
            identity = {"name": "", "email": ""}
    student = identity.get("name") or name or "unknown_student"
    folder, _ = next_folder(output, student)
    staging.rename(folder)
    grade_folder(grader, exam_dir, folder, student, identity.get("email") or "")
    return folder


def capture_frame(frame):
    if frame.shape[1] == CAPTURE[0] and frame.shape[0] == CAPTURE[1]:
        return frame
    return cv2.resize(frame, CAPTURE, interpolation=cv2.INTER_AREA)


def overlay(frame, lines: list[str]):
    preview = cv2.resize(frame, PREVIEW, interpolation=cv2.INTER_AREA)
    y = 18
    for line in lines:
        for color, thickness in (((0, 0, 0), 3), ((255, 255, 255), 1)):
            cv2.putText(preview, line, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, thickness, cv2.LINE_AA)
        y += 18
    return preview


def open_camera(index: int = 0):
    backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY] if sys.platform.startswith("win") else [cv2.CAP_ANY]
    candidates = [index] + [i for i in range(6) if i != index]
    for candidate in candidates:
        for backend in backends:
            cap = cv2.VideoCapture(candidate, backend)
            if not cap.isOpened():
                cap.release()
                continue
            for _ in range(12):
                ok, frame = cap.read()
                if ok and frame is not None:
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAPTURE[0])
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAPTURE[1])
                    if candidate != index:
                        print(f"Camera {index} unavailable. Using camera {candidate}.")
                    return cap
                time.sleep(0.05)
            cap.release()
    raise SystemExit(
        f"Could not open camera {index}. Close Windows Camera/Teams and try again."
    )


def capture_loop(camera: int, grader: VisionGrader, exam_dir: Path, output: Path) -> None:
    cap = open_camera(camera)
    window = str(exam_config(exam_dir).get("window_title") or "Exam Grader")
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, *PREVIEW)

    frames: list = []
    name = email = ""
    number = 0
    folder: Path | None = None
    workers: list[threading.Thread] = []
    active: list[str] = []
    lock = threading.Lock()
    status = "First page should show the student name."
    print("Camera ready. Press p to photograph, g to grade, u to undo, q to quit.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                status = "Camera frame failed."
                time.sleep(0.05)
                continue
            frame = capture_frame(frame)
            with lock:
                grading = ", ".join(active) if active else "none"
            current = f"{number:02d} {name}" if name else "waiting for first page"
            lines = [
                "p: photo   g: grade student   u: undo   q: quit",
                f"Current: {current}",
                f"Pages: {len(frames)}",
                f"Grading: {grading}",
                status,
            ]
            cv2.imshow(window, overlay(frame, lines))
            cv2.resizeWindow(window, *PREVIEW)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break

            if key in (ord("p"), ord("P")):
                if not frames:
                    status = "Reading student name..."
                    cv2.imshow(window, overlay(frame, lines[:-1] + [status]))
                    cv2.waitKey(1)
                    tmp = output / f"_name_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.jpg"
                    output.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(tmp), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                    try:
                        identity = grader.read_student(tmp, exam_dir)
                    except Exception as exc:  # noqa: BLE001
                        identity = {"name": "", "email": "", "error": str(exc)}
                    finally:
                        tmp.unlink(missing_ok=True)
                    name = identity.get("name") or "unknown_student"
                    email = identity.get("email") or ""
                    folder, number = next_folder(output, name)
                    frames = [frame.copy()]
                    save_page(folder, 1, frames[0])
                    status = "Captured page 1."
                    print(f"Student {number:02d}: {name}")
                    print(f"Saved pages to {folder}")
                else:
                    frames.append(frame.copy())
                    if folder is not None:
                        save_page(folder, len(frames), frames[-1])
                    status = f"Captured page {len(frames)}."

            elif key in (ord("u"), ord("U")):
                if not frames:
                    status = "Nothing to undo."
                    continue
                frames.pop()
                if folder is not None:
                    (folder / f"page_{len(frames) + 1:02d}.jpg").unlink(missing_ok=True)
                if not frames:
                    if folder and folder.exists():
                        shutil.rmtree(folder)
                    name = email = ""
                    number = 0
                    folder = None
                status = f"Removed last page. {len(frames)} page(s) left."

            elif key in (ord("g"), ord("G"), 13):
                if not frames or folder is None:
                    status = "Capture the first page before grading."
                    continue
                label = f"{number:02d} {name or 'unknown_student'}"
                worker = threading.Thread(
                    target=grade_folder,
                    args=(grader, exam_dir, folder, name or "unknown_student", email, label, active, lock),
                    daemon=False,
                )
                worker.start()
                workers.append(worker)
                print(f"Queued grading for {label}")
                frames, name, email, number, folder = [], "", "", 0, None
                status = "Ready for the next student."
    finally:
        for worker in workers:
            worker.join()
        cap.release()
        cv2.destroyAllWindows()


def choose_settings(default_backend: str = "", default_exam: str = "") -> tuple[str, Path]:
    import tkinter as tk
    from tkinter import messagebox, ttk

    exams = course_names()
    if not exams:
        raise SystemExit(f"No course folders found in {COURSES}")
    backend = (default_backend or os.environ.get("GRADER_BACKEND", "ollama")).strip().lower()
    if backend == "openai":
        backend = "chatgpt"
    if backend not in BACKENDS:
        backend = "ollama"
    course = default_exam if default_exam in exams else ("et2100" if "et2100" in exams else exams[0])
    chosen: dict[str, str | Path | None] = {"backend": None, "exam": None}

    root = tk.Tk()
    root.title("AI Exam Grader")
    root.resizable(False, False)
    root.attributes("-topmost", True)
    frame = ttk.Frame(root, padding=16)
    frame.grid()

    ttk.Label(frame, text="Backend").grid(sticky="w")
    backend_var = tk.StringVar(value=backend)
    ttk.Combobox(frame, textvariable=backend_var, values=list(BACKENDS), state="readonly", width=28).grid(pady=(0, 12))

    ttk.Label(frame, text="Course").grid(sticky="w")
    course_var = tk.StringVar(value=course)
    ttk.Combobox(frame, textvariable=course_var, values=exams, state="readonly", width=28).grid(pady=(0, 4))
    ttk.Label(frame, text=f"Courses are loaded from the {COURSES.name} folder.", foreground="#555555").grid(sticky="w", pady=(0, 12))

    def start() -> None:
        b, c = backend_var.get().strip().lower(), course_var.get().strip()
        if b not in BACKENDS or c not in exams:
            messagebox.showerror("AI Exam Grader", "Choose a backend and course.")
            return
        exam_dir = resolve_course(c)
        try:
            require_exam(exam_dir)
        except SystemExit as exc:
            messagebox.showerror("AI Exam Grader", str(exc))
            return
        chosen["backend"], chosen["exam"] = b, exam_dir
        root.destroy()

    buttons = ttk.Frame(frame)
    buttons.grid(sticky="e")
    ttk.Button(buttons, text="Cancel", command=root.destroy).grid(row=0, column=0, padx=(0, 8))
    ttk.Button(buttons, text="Start", command=start).grid(row=0, column=1)
    root.bind("<Return>", lambda _e: start())
    root.bind("<Escape>", lambda _e: root.destroy())
    root.update_idletasks()
    root.geometry(f"+{(root.winfo_screenwidth() - root.winfo_width()) // 2}+{(root.winfo_screenheight() - root.winfo_height()) // 3}")
    root.mainloop()
    if chosen["backend"] is None or chosen["exam"] is None:
        raise SystemExit(0)
    return str(chosen["backend"]), Path(chosen["exam"])


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Photograph and grade exams.")
    p.add_argument("--backend", choices=[*BACKENDS, "openai"], default="")
    p.add_argument("--exam", type=Path, default=None)
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--from-folder", type=Path)
    p.add_argument("--name", default="")
    return p.parse_args()


def main() -> None:
    load_dotenv(ROOT / ".env")
    args = parse_args()

    if args.from_folder is not None:
        if args.exam is None:
            raise SystemExit("When using --from-folder, also pass --exam <course>.")
        backend, exam_dir = args.backend, resolve_course(args.exam)
    else:
        default_exam = args.exam.name if isinstance(args.exam, Path) else (str(args.exam) if args.exam else "")
        backend, exam_dir = choose_settings(args.backend, default_exam)

    require_exam(exam_dir)
    grader = build_grader(backend)
    print(f"Using {backend or os.environ.get('GRADER_BACKEND', 'ollama')} backend")
    print(f"Course folder: {exam_dir.name}")
    output = args.output or (OUTPUT / exam_dir.name)
    output = output if output.is_absolute() else (ROOT / output)

    if args.from_folder:
        source = args.from_folder if args.from_folder.is_absolute() else (ROOT / args.from_folder)
        grade_from_disk(grader, exam_dir, source, output, args.name)
        return
    capture_loop(args.camera, grader, exam_dir, output)


if __name__ == "__main__":
    main()
