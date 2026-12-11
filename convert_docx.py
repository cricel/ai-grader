"""Convert an exam .docx file into questions.txt for later grading."""

from __future__ import annotations

import argparse
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
ROOT = Path(__file__).resolve().parent


def paragraph_text(paragraph: ET.Element) -> str:
    parts: list[str] = []
    for node in paragraph.iter():
        if node.tag == f"{W}t" and node.text:
            parts.append(node.text)
        elif node.tag == f"{W}tab":
            parts.append("    ")
        elif node.tag == f"{W}br":
            parts.append("\n")
    return "".join(parts).rstrip()


def load_numbering(archive: zipfile.ZipFile) -> dict[str, dict[str, dict[str, str]]]:
    if "word/numbering.xml" not in archive.namelist():
        return {}
    root = ET.fromstring(archive.read("word/numbering.xml"))
    abstracts: dict[str, dict[str, dict[str, str]]] = {}
    for abstract in root.findall(f"{W}abstractNum"):
        abstract_id = abstract.get(f"{W}abstractNumId", "")
        levels: dict[str, dict[str, str]] = {}
        for level in abstract.findall(f"{W}lvl"):
            ilvl = level.get(f"{W}ilvl", "0")
            start = level.find(f"{W}start")
            fmt = level.find(f"{W}numFmt")
            text = level.find(f"{W}lvlText")
            levels[ilvl] = {
                "start": start.get(f"{W}val", "1") if start is not None else "1",
                "fmt": fmt.get(f"{W}val", "decimal") if fmt is not None else "decimal",
                "text": text.get(f"{W}val", "%1.") if text is not None else "%1.",
            }
        abstracts[abstract_id] = levels

    numbering: dict[str, dict[str, dict[str, str]]] = {}
    for num in root.findall(f"{W}num"):
        num_id = num.get(f"{W}numId", "")
        abstract_id = num.find(f"{W}abstractNumId")
        if abstract_id is None:
            continue
        numbering[num_id] = abstracts.get(abstract_id.get(f"{W}val", ""), {})
    return numbering


def format_number(levels: dict[str, dict[str, str]], counters: dict[str, list[int]], num_id: str, ilvl: str) -> str:
    level = levels.get(ilvl, {"fmt": "decimal", "text": "%1.", "start": "1"})
    if level["fmt"] == "bullet":
        return f"{level['text']} "

    values = counters.setdefault(num_id, [0] * 9)
    index = int(ilvl)
    if values[index] == 0:
        values[index] = int(level.get("start", "1"))
    else:
        values[index] += 1
    for deeper in range(index + 1, 9):
        values[deeper] = 0

    label = level["text"]
    for position in range(1, 10):
        label = label.replace(f"%{position}", str(values[position - 1] or 1))
    return f"{label} "


def docx_to_text(path: Path) -> str:
    with zipfile.ZipFile(path) as archive:
        numbering = load_numbering(archive)
        root = ET.fromstring(archive.read("word/document.xml"))

    counters: dict[str, list[int]] = {}
    lines: list[str] = []
    for paragraph in root.iter(f"{W}p"):
        text = paragraph_text(paragraph)
        prefix = ""
        num_pr = paragraph.find(f"{W}pPr/{W}numPr")
        if num_pr is not None:
            num_id_node = num_pr.find(f"{W}numId")
            ilvl_node = num_pr.find(f"{W}ilvl")
            num_id = num_id_node.get(f"{W}val", "") if num_id_node is not None else ""
            ilvl = ilvl_node.get(f"{W}val", "0") if ilvl_node is not None else "0"
            prefix = format_number(numbering.get(num_id, {}), counters, num_id, ilvl)
        line = f"{prefix}{text}".rstrip()
        lines.append(line)

    while lines and not lines[0]:
        lines.pop(0)
    while lines and not lines[-1]:
        lines.pop()
    return "\n".join(lines) + "\n"


def convert_folder(exam_dir: Path) -> Path:
    documents = sorted(path for path in exam_dir.glob("*.docx") if not path.name.startswith("~$"))
    if not documents:
        raise SystemExit(f"No .docx file found in {exam_dir}")
    if len(documents) == 1:
        output = exam_dir / "questions.txt"
        output.write_text(docx_to_text(documents[0]), encoding="utf-8")
        print(f"Wrote {output} from {documents[0].name}")
        return output

    written = exam_dir / "questions.txt"
    for document in documents:
        output = document.with_suffix(".txt")
        output.write_text(docx_to_text(document), encoding="utf-8")
        print(f"Wrote {output}")
    return written


def convert_file(document: Path, output: Path | None) -> Path:
    target = output or document.with_name("questions.txt")
    target.write_text(docx_to_text(document), encoding="utf-8")
    print(f"Wrote {target} from {document.name}")
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert an exam Word document to questions.txt.")
    parser.add_argument(
        "source",
        nargs="?",
        default=str(ROOT / "courses" / "et2100"),
        help="Exam folder or .docx file. Defaults to courses/et2100.",
    )
    parser.add_argument("-o", "--output", type=Path, help="Output text file when source is a .docx file.")
    args = parser.parse_args()
    source = Path(args.source)
    if not source.is_absolute():
        source = (Path.cwd() / source).resolve()
    if source.is_dir():
        convert_folder(source)
        return
    if source.suffix.lower() != ".docx":
        raise SystemExit(f"Expected a folder or .docx file, got {source}")
    convert_file(source, args.output)


if __name__ == "__main__":
    main()
