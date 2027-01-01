# Automated Test Evaluation System

Machine Learning course project, Department of Data Science, PUCIT.

Group members: Abdullah Ayub (bsdsf24m029), Ahad Ali (bsdsf24m031), Sufyan Ahmad (bsdsf24m018)

Live app: add the Streamlit link here

## What it does

A teacher uploads photos of students' bubble sheets and handwritten short answers. The system returns marks for both parts and a combined report.

1. **Bubble sheets**: OpenCV finds the page, finds every bubble and reads the roll number and answers. It uses no fixed template, so different layouts work with the same code.
2. **Handwriting**: each page is split into text lines and read by TrOCR (small handwritten model).
3. **Short answers**: sentence embeddings (MiniLM) and a Ridge regression compare the answer with the teacher's model answer and return marks. Answers that look unrelated to the question are flagged for the teacher.
4. **App**: a Streamlit web app with three tabs and a CSV report.

## Main results

| Part | Result |
|---|---|
| Bubble sheet reader (108 generated sheets, 3 layouts, light and heavy phone noise) | 100% of answers, roll numbers and total scores correct |
| Handwriting reader (175 handwritten pages) | 5.1% character error, 11.8% word error (Tesseract: 31.3% and 73.7%) |
| Short answer grader (Mohler, questions never seen in training) | correlation 0.556 with teacher scores, error 0.911 on a 0 to 5 scale (predicting the average: 1.098) |
| Grader on another subject (SciEntsBank, trained on Mohler only) | AUC about 0.75 for separating correct answers from the rest |
| Effect of handwriting mistakes on marks (175 pages) | marks change by 0.21 out of 5 on average, never by 2 or more |

The full tables are in `results/results.md`.

## Project structure

```
app/            Streamlit app (App.py), its logic (Pipeline.py) and tests
src/omr/        bubble sheet generator, simulator, noise, reader, evaluation
src/ocr/        line splitter, OCR engines, evaluation
src/grader/     features, training, the grader, checks
scripts/        dataset download, handwritten index, results summary
models/         trained grader (grader.joblib)
results/        results summary
data/           datasets and generated files (not on GitHub)
```

## Setup (Windows PowerShell, from the project folder)

```
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Install Tesseract OCR for Windows (the UB Mannheim installer, default folder).

Datasets:

```
python scripts/download_mohler.py
python scripts/download_scientsbank.py
```

Download the handwritten set (Handwritten ASAP-SAS, Gold and Zesch 2020) from https://zenodo.org/records/8088866 and extract it so that the folders `prompt-3`, `prompt-4` and `information` sit directly inside `data/raw/handwritten_asap/`. Then:

```
python scripts/build_handwritten_index.py
```

Generated bubble sheets for testing:

```
python src/omr/Generate_sheet.py
python src/omr/Simulate_students.py
python src/omr/Augment.py
```

## Run the app

```
streamlit run app/App.py
```

The first run downloads the TrOCR and MiniLM models, which needs an internet connection.

## Reproduce the results

```
python src/omr/Test_omr.py
python src/ocr/Evaluate_ocr.py --engine tesseract
python src/ocr/Evaluate_ocr.py --engine trocr
python src/grader/Train_grader.py --embedder minilm
python src/grader/Ocr_impact.py --ocr data/processed/ocr_trocr-small-handwritten.csv
python scripts/Make_results.py
```

`Train_grader.py` overwrites `models/grader.joblib`. Add `--no-save` for a test run that keeps the saved grader.

Tests:

```
python app/Test_pipeline.py
python app/Test_app.py
```

Read one photo of a real bubble sheet:

```
python src/omr/Read_photo.py photo.jpg --questions 30 --options 4 --key answer_key.csv --debug
```

## Data and credits

- Mohler et al. (2011), short answer grading data for computer science.
- SciEntsBank, SemEval-2013 Task 7.
- Handwritten ASAP-SAS: non-commercial research use only. Gold, C. and Zesch, T. (2020), Exploring the Impact of Handwriting Recognition on the Automated Scoring of Handwritten Student Answers, ICFHR 2020.
- TrOCR (Microsoft) and all-MiniLM-L6-v2 (Sentence-Transformers).

## Limits

No real academy data was available. The handwriting data is English answers to one reading question, and the grader was trained on computer science answers. The grader was not checked against teacher marks on the handwritten pages. See the report for details.