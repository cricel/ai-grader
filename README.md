# AI Exam Grader

Photograph an ET2100 final exam and grade it with DeepSeek vision.

## Setup

```powershell
uv sync
```

When the exam Word document changes, convert it to text once:

```powershell
.\.venv\Scripts\python.exe convert_docx.py et2100
```

That writes `et2100/questions.txt`. Grading reads that text file.

Copy `.env.example` to `.env` and set `DEEPSEEK_API_KEY`.

## Grade with the camera

```powershell
.\.venv\Scripts\python.exe grader.py
```

- `p` captures the current page.
- The first photo should be the cover with the student name. The script reads that name and saves the pages in `graded/<student name>/`.
- `u` removes the last photo.
- `g` grades the current student, writes `grade.json` and `grade.txt`, then waits for the next student.
- `q` quits. Unfinished photos are saved under `graded/_incomplete_<timestamp>/`.

Question text is loaded from `et2100/questions.txt`. The grader reads each question, checks the student's work against that question, and then reviews the grades again. Questions 1 and 2 are scored from `et2100/quick_check.json`. Questions 3 through 6 use `et2100/grading_rule.json`. Sample solutions are examples only. Answer checking uses DeepSeek thinking mode.

## Grade photos already on disk

Put one student's pages in a folder, cover first, then run:

```powershell
.\.venv\Scripts\python.exe grader.py --from-folder path\to\pages
```

Use `--camera 1` if the default camera is not the one you want.
