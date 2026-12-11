# AI Exam Grader

Photograph an exam and grade it with local Ollama vision or optional DeepSeek.

## Setup

```powershell
uv sync
```

When the exam Word document changes, convert it to text once:

```powershell
.\.venv\Scripts\python.exe convert_docx.py et2100
```

That writes `et2100/questions.txt`. Grading reads that text file.

The default backend is Ollama in WSL, using `qwen3.8:27b` at `http://127.0.0.1:11434`.

To use DeepSeek instead, set `DEEPSEEK_API_KEY` in `.env` and pass `--backend deepseek`.

## Grade with the camera

```powershell
.\.venv\Scripts\python.exe grader.py --exam et2100
.\.venv\Scripts\python.exe grader.py --exam et2100 --backend deepseek
```

Class-specific files live in the exam folder. For `et2100`, that includes `questions.txt`, `grading_rule.json`, `quick_check.json`, `exam.json`, `grade_prompt.txt`, `name_prompt.txt`, and `reference_solutions.txt`. Use `--exam` with another class folder that contains the same files.

- `p` captures the current page.
- The first photo should be the cover with the student name. That photo is sent to the model immediately, and the script waits for the name.
- After the name is detected, the script creates `graded/<exam>/<number>_<student name>/` and saves each photo there as it is taken. The number increases for each student.
- `u` removes the last photo.
- `g` grades that student in the background, so the next student can be photographed right away. The preview and terminal show which student is being graded.
- `q` quits. Grades are written to `grade.json` and `grade.txt` in the student folder.

Question text is loaded from the exam folder. Answers listed in `quick_check.json` are scored by comparison. Other questions use the model grades and the max scores in `exam.json`. The grading prompt and sample solutions come from that same exam folder. Answer checking uses thinking mode. Name lookup does not.

## Grade photos already on disk

Put one student's pages in a folder, cover first, then run:

```powershell
.\.venv\Scripts\python.exe grader.py --from-folder path\to\pages
```

Use `--camera 1` if the default camera is not the one you want.

Close the Windows Camera app before starting. If that app is already using the camera, the preview cannot read frames.
