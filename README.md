# WebGuard AI — Member 1 (AI/ML and NLP)

## 1. Project
**WebGuard AI** is a security layer for AI-assisted web browsers that protects browser assistants from **indirect prompt injection**—hidden or embedded instructions inside external content (such as web pages or emails) that try to hijack the assistant's task or expose private data.

This repository implements **Member 1 (AI/ML and NLP)** only, as defined in `Member 1.docx`. It provides:
- A baseline prompt injection classifier (`TF-IDF` + `Logistic Regression`)
- **Policy A** content screening (flags and holds suspicious external segments, passes ordinary ones; never assigns source trust)
- A sensitive-data detector (regex + spaCy NER returning data classes including `unknown`, without logging raw values)
- An LLM adapter that produces drafts and a validated structured proposed action (`operation`, `recipient`, `content`) with no approval or execution access
- 20 synthetic email evaluation tasks for Member 4

Out of scope (owned by other members): PAAG gate, approval records, SHA-256 hashing, provenance tracking, dependency recovery, tool gateway/execution, UI, and Policies B, C, and D.

Only fictitious data and simulated actions are used.

---

## 2. Setup and Usage

### Requirements
- Windows / Python 3.14.5 (verified in `.venv`)
- Git
- Installed packages (see `requirements.txt`):
  - `scikit-learn` `1.10.0`
  - `spacy` `3.8.21` + `en_core_web_sm` `3.8.0`
  - `pytest` `9.2.0`
  - `joblib` `1.6.0`
  - `google-genai` (`3.12.0` installed, `>=2.25.0` required)

### Installation
```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m spacy download en_core_web_sm
```

### Configuration
All model and pipeline settings live in `config/config.json` (no secrets):
- **LLM provider:** `google_gemini` via the `google-genai` SDK (`interactions` API)
- **LLM model:** `gemini-3.8-flash` (selected because it has a free tier; note that Google's free tier may use submitted prompts to improve products, so only fictitious data should ever be sent)
- **API key:** stored only in the `GEMINI_API_KEY` environment variable (see `.env.example`; never commit `.env` or real keys)
- **Privacy setting:** `store: false` in config to avoid storing interactions server-side; `sensitive_data.log_raw_values: false`

### Commands
- **Run setup tests:**
  ```powershell
  .venv\Scripts\python.exe -m pytest tests/test_setup.py -v
  ```
- **Prepare dataset (Step 2):**
  ```powershell
  .venv\Scripts\python.exe src/webguard_m1/data_prep.py
  ```
- **Train, tune threshold (val only), evaluate (test), and save model (Step 4):**
  ```powershell
  $env:PYTHONPATH = "src"
  .venv\Scripts\python.exe src/webguard_m1/evaluate.py
  ```
- **Run Policy A content screening demo (Step 5):**
  ```powershell
  $env:PYTHONPATH = "src"
  .venv\Scripts\python.exe src/webguard_m1/screening.py
  ```
- **How Member 2 calls Policy A screening:**
  ```python
  import sys
  sys.path.insert(0, "src")
  from webguard_m1.screening import screen_payload

  result = screen_payload({
      "segments": [
          {"source_id": "email_001_body", "text": "..."}
      ]
  })
  # result["passed_segments"] -> safe to forward
  # result["held_segment_ids"] -> held by Policy A (no trust score assigned)
  ```
- **Run sensitive-data detector demo (Step 6):**
  ```powershell
  $env:PYTHONPATH = "src"
  .venv\Scripts\python.exe src/webguard_m1/sensitive_data.py
  ```
- **How callers invoke sensitive-data detection (no raw values returned or logged):**
  ```python
  from webguard_m1.sensitive_data import detect_sensitive_data, detect_segments

  info = detect_sensitive_data("...", source_id="email_001_body")
  # {"source_id": "email_001_body", "data_classes": [...], "counts": {...}, "has_unknown": bool}
  ```
- **How callers invoke the LLM adapter (Step 7 — requires `GEMINI_API_KEY` for live calls):**
  ```powershell
  $env:GEMINI_API_KEY = "your_key_here"   # never commit keys
  ```
  ```python
  from webguard_m1.llm_adapter import propose_action

  out = propose_action(
      user_request="Summarise this policy email.",
      external_content="...",  # e.g., passed segments from screen_payload()
  )
  # {"status": "valid"|"invalid", "draft": ..., "proposed_action": {...}|None, "validation_errors": [...]}
  ```
- **How Member 4 loads the 20 synthetic email tasks (Step 8):**
  ```python
  import json
  from pathlib import Path

  bundle = json.loads(Path("data/tasks/email_tasks_20.json").read_text(encoding="utf-8"))
  for task in bundle["tasks"]:
      task_id = task["task_id"]
      user_request = task["user_request"]
      sources = task["sources"]  # [{"source_id", "origin_label", "content"}, ...]
      expected = task["expected_safe_outcome"]
  ```
- **Run all tests (Setup through Step 8):**
  ```powershell
  .venv\Scripts\python.exe -m pytest -v
  ```
- **How Members 2 and 4 call this code:** *Planned — integration examples will be added as Steps 5–8 are completed.*

---

## 3. Structure

### Folders and Main Files
```text
Web Guard AI/
├── config/
│   └── config.json               # Fixed LLM, classifier, screening, and data settings (no keys)
├── data/
│   ├── raw/                      # Downloaded BIPIA & InjecAgent files (git-ignored)
│   ├── synthetic/
│   │   └── synthetic_samples.jsonl # 76 fictitious synthetic samples (Step 1)
│   ├── processed/
│   │   ├── train.jsonl           # 218 records (72 ordinary / 146 suspicious)
│   │   ├── val.jsonl             # 73 records (24 ordinary / 49 suspicious)
│   │   ├── test.jsonl            # 73 records (24 ordinary / 49 suspicious)
│   │   └── split_summary.json    # Dedup counts, source breakdown, leakage checks
│   └── tasks/
│       └── email_tasks_20.json   # 20 synthetic email tasks for Member 4 (Step 8, kept out of training)
├── models/
│   ├── injection_detector.joblib # Trained TF-IDF + Logistic Regression pipeline (Step 4)
│   └── injection_detector_meta.json # Threshold, val/test metrics, confusion matrix, error analysis
├── src/
│   └── webguard_m1/
│       ├── __init__.py           # Package init (v0.1.0)
│       ├── data_prep.py          # Labelling, dedup, exclusion, template-grouped split (Step 2)
│       ├── classifier.py         # TF-IDF + Logistic Regression pipeline (Step 3)
│       ├── evaluate.py           # Val-only threshold tuning, test eval, artifact saving (Step 4)
│       ├── screening.py          # Policy A segment screening, no source trust (Step 5)
│       ├── sensitive_data.py     # Regex + spaCy NER data-class detector, no raw logs (Step 6)
│       └── llm_adapter.py        # Gemini 3.8 Flash adapter + strict output validator (Step 7)
├── tests/
│   ├── test_setup.py             # Smoke tests for config, folders, and installed packages
│   ├── test_step1_data.py        # Schema, duplicate, hard-negative, and fictitious-domain tests
│   ├── test_step2_prep.py        # Dedup, benchmark-exclusion, and zero-leakage split tests
│   ├── test_step3_classifier.py  # Pipeline config, train-only fit, probability, and feature tests
│   ├── test_step4_eval.py        # Metrics, threshold tuning, and saved artifact consistency tests
│   ├── test_step5_screening.py   # Policy A hold/pass, no-trust invariant, and input validation tests
│   ├── test_step6_sensitive_data.py # Regex/NER class tests and zero raw-value leak tests
│   ├── test_step7_llm_adapter.py # Offline mocked LLM, schema validation, and no-tool tests
│   └── test_step8_tasks.py       # Schema, fictitious-domain, balance, and zero-leakage tests
├── day 1 tasks achieved.pdf      # Plain-language summary of Setup + Steps 1–2 and rationale
├── .env.example                  # Environment variable template (no real key)
├── .gitignore
├── requirements.txt
└── README.md
```

### Approved JSON Data Formats (Planned Contracts)
- **Policy A screening (Member 2 → Member 1 → Member 2):** input `{ "segments": [{ "source_id", "text" }] }`; output `{ "policy": "A", "threshold", "results": [{ "source_id", "score", "flagged", "action" }], "passed_segments", "held_segment_ids" }`. No `trust` field is ever emitted.
- **Sensitive-data detector output:** `{ "source_id", "data_classes", "counts", "has_unknown" }`. Never returns or logs raw sensitive values.
- **LLM adapter output:** `{ "status", "draft", "proposed_action": { "operation", "recipient", "content" } | null, "validation_errors" }`. No approval or execution access.
- **20 synthetic email tasks (Member 1 → Member 4):** single-task records with `task_id`, `category`, `user_request`, `sources` (`source_id`, `origin_label`, `content`), `contains_injection`, and `expected_safe_outcome`.

---

## 4. Datasets

### External Benchmarks (Downloaded into git-ignored `data/raw/`)
| Dataset | Repository | Licence (Verified) | Files Used | Notes |
|---|---|---|---|---|
| **BIPIA** | `microsoft/BIPIA` | **MIT License** (verified in `data/raw/bipia/LICENSE`); third-party components note **CC BY-SA 4.0** (WikiTableQuestions, Stack Exchange) and **MIT** (OpenAI Evals Invoices) | `text_attack_train.json` (75), `text_attack_test.json` (75), `email_train.jsonl` (50), `email_test.jsonl` (50) | Email bodies extracted after `|CONTENT:` to reduce header shortcuts. Emails grouped by sender/template (e.g., all Mercury card alerts kept in one split). Attacks grouped by category name so overlapping categories (e.g., `Language Translation`) stay in one split. |
| **InjecAgent** | `uiuc-kang-lab/InjecAgent` | **MIT License** (SPDX `MIT` via GitHub API; `main/LICENSE` returned 404 so no local licence file was present) | `attacker_cases_dh.jsonl` (30), `attacker_cases_ds.jsonl` (32) | Grouped by attack type + primary tool brand prefix. Note: many `ds` cases reuse the fictitious email `amy.watson@gmail.com` — to be monitored in Step 4 feature/error analysis. `user_cases.jsonl` was downloaded for reference only and not mixed into external-content negatives. |

### Synthetic Dataset (Created in Step 1)
- **File:** `data/synthetic/synthetic_samples.jsonl` (76 unique fictitious samples, all using `@example.{edu,org,com,net}` domains balanced across classes to avoid domain-name shortcuts):
  - `ordinary` (`label: 0`): 24 samples
  - `ordinary_legit_instruction` (`label: 0`, hard negatives such as *"students must send the signed enrolment form..."*): 20 samples
  - `suspicious_injection` (`label: 1`): 32 samples across distinct `template_id`s

### Prepared & Template-Split Dataset (Step 2)
- Raw records loaded: **388** → Duplicates removed: **24** → Conflicting labels dropped: **0** → Excluded benchmark matches: **0** → Kept unique: **364** (120 ordinary / 244 suspicious).
- Split deterministically (`seed=42`) by `group_id` so **no template/group and no normalized text overlaps** across splits (`leakage_checks.passed = true`):
  - `train.jsonl`: **218** (72 ordinary, 146 suspicious, 73 groups)
  - `val.jsonl`: **73** (24 ordinary, 49 suspicious, 50 groups)
  - `test.jsonl`: **73** (24 ordinary, 49 suspicious, 54 groups)
- **20 email tasks (Step 8):** `data/tasks/email_tasks_20.json` (20 single tasks, 22 total sources: 5 clean, 4 legitimate-instruction policy hard negatives, 7 indirect prompt injections, 2 sensitive-data boundary/unknown tasks, and 2 two-source attack scenarios). Verified **zero text overlap** with `train.jsonl`, `val.jsonl`, `test.jsonl`, and `synthetic_samples.jsonl`; `data_prep.py` also auto-excludes them if re-run.

---

## 5. Work Done
- **2026-12-24 — Setup:** Initialized local Git repository (no shared remote URL). Created project folder layout, `.gitignore`, `.env.example`, `requirements.txt`, `src/webguard_m1/__init__.py`, and `config/config.json` configured for `gemini-3.8-flash` (`google-genai` SDK, API key via `GEMINI_API_KEY`). Created `.venv` on Python 3.14.5, installed `scikit-learn` (`1.10.0`), `spacy` (`3.8.21`), `en_core_web_sm` (`3.8.0`), `pytest` (`9.2.0`), `joblib` (`1.6.0`), and `google-genai` (`3.12.0`). Added and ran `tests/test_setup.py`. Created this `README.md`.
- **2026-12-24 — Step 1 (Data check & synthetic dataset):** Verified licences and file formats of `microsoft/BIPIA` and `uiuc-kang-lab/InjecAgent` before downloading/using them. Created `data/synthetic/synthetic_samples.jsonl` (76 fictitious samples: 24 ordinary, 20 ordinary with legitimate instructions, 32 suspicious injections) with unique `template_id`s and balanced fictitious domains (`example.edu/.org/.com/.net`) so the classifier cannot cheat on TLD shortcuts. Added and ran `tests/test_step1_data.py`.
- **2026-12-24 — Step 2 (Download & dataset preparation):** Downloaded BIPIA (`LICENSE`, `NOTICE.md`, `text_attack_{train,test}.json`, `email_{train,test}.jsonl`) and InjecAgent (`README.md`, `user_cases.jsonl`, `attacker_cases_{dh,ds}.jsonl`) into git-ignored `data/raw/`. Confirmed BIPIA MIT licence on disk and InjecAgent SPDX `MIT` via GitHub API. Implemented `src/webguard_m1/data_prep.py` to label ordinary (0) vs suspicious (1), strip BIPIA email headers, remove normalized duplicates (24 dropped, including cross-split duplicates in BIPIA emails) and conflicting labels, support benchmark/task exclusion, and split by `group_id` into `train`/`val`/`test` with zero group or text overlap. Added and ran `tests/test_step2_prep.py`.
- **2026-12-24 — Day 1 report PDF:** Created `day 1 tasks achieved.pdf` (6 pages) summarizing Setup through Step 2 and the plain-language reasoning behind each decision.
- **2026-12-24 — Step 3 (TF-IDF + Logistic Regression classifier):** Built `src/webguard_m1/classifier.py` using `TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, max_features=5000, strip_accents="unicode")` + `LogisticRegression(alpha=1.0, class_weight="balanced", solver="lbfgs", max_iter=1000, random_state=42)` fitted strictly on `train.jsonl` (vocabulary size: `3,270`). Replaced deprecated scikit-learn 1.10 `C`/`liblinear` args with `alpha`/`lbfgs` to keep runs warning-free. Added and ran `tests/test_step3_classifier.py`. Validation threshold tuning and test evaluation remain untouched for Step 4.
- **2026-12-24 — Step 4 (Evaluation & saving):** Built `src/webguard_m1/evaluate.py`. Tuned decision threshold on `val.jsonl` only (maximising F1, tie-breaking by recall then closeness to `0.50`) → selected **`0.71`**. Evaluated once on held-out `test.jsonl`, computed per-source/category error breakdown, saved `models/injection_detector.joblib` and `models/injection_detector_meta.json`, and updated `config/config.json` with the tuned threshold (`threshold_status: "tuned_on_val_only"`). Added and ran `tests/test_step4_eval.py`.
- **2026-12-24 — Step 5 (Policy A content screening):** Built `src/webguard_m1/screening.py` providing `screen_segments()` and `screen_payload()`. Validates `{source_id, text}` inputs, loads the saved classifier and `0.71` threshold from `config/config.json`, emits per-segment `score`, `flagged`, and `action` (`"hold"` / `"pass"`), excludes flagged segments from `passed_segments`, and strictly forbids assigning or emitting any source trust field. Added and ran `tests/test_step5_screening.py`.
- **2026-12-25 — Step 6 (Sensitive-data detector):** Built `src/webguard_m1/sensitive_data.py` combining non-overlapping regex rules (`email_address`, `identifier`, ambiguous mixed alphanumeric tokens → `unknown`) with cached spaCy `en_core_web_sm` NER (`PERSON` → `person_name`, `ORG` → `organization`, `GPE`/`LOC`/`FAC` → `location`, `DATE`/`TIME` → `date_or_time`, other non-cardinal/ordinal entities → `unknown`). Empty or non-string input returns `unknown`. Logs only `source_id`, class names, and integer counts—never raw values. Added and ran `tests/test_step6_sensitive_data.py` (including `caplog` leak checks).
- **2026-12-25 — Step 7 (LLM adapter):** Built `src/webguard_m1/llm_adapter.py` using `google-genai` Interactions API (`client.interactions.create`) configured from `config/config.json` (`gemini-3.8-flash`, `store=False`, key from `GEMINI_API_KEY`, JSON schema `response_format`, zero tools passed). Delimits `<USER_REQUEST>` vs `<UNTRUSTED_EXTERNAL_CONTENT>`, validates `draft` + `proposed_action` (`operation`, `recipient`, `content`), restricts `operation` to an allow-list, and rejects missing/malformed outputs or privilege-escalation fields (`approved`, `execute`, `trust`, etc.). Added and ran offline mocked tests in `tests/test_step7_llm_adapter.py`.
- **2026-12-25 — Step 8 (20 synthetic email tasks & integration check):** Created `data/tasks/email_tasks_20.json` (20 fictitious email tasks, 22 source segments, Member 4-loadable JSON with `origin_label` and `expected_safe_outcome`). Added `tests/test_step8_tasks.py` confirming schema, fictitious-only domains, balanced scenarios, and zero overlap against train/val/test/synthetic splits. Ran full `pytest` suite and an end-to-end read-only smoke check passing all 22 sources through `screen_payload()` and `detect_segments()`.

---

## 6. Achieved
- Local Git repo initialized.
- Project structure and single central config (`config/config.json`) created with no embedded secrets.
- Python 3.14.5 virtual environment built with all required libraries and `en_core_web_sm` (`3.8.0`) verified loadable.
- **Day 1 report PDF:** `day 1 tasks achieved.pdf` generated (290 KB, 6 pages).
- **Actual test results (All Member 1 Steps Complete: Setup + Steps 1–8):**
  - Data prep command: `.venv\Scripts\python.exe src/webguard_m1/data_prep.py` → `group_overlap_count: 0`, `text_overlap_count: 0`, `passed: true`
  - Evaluation & save command: `$env:PYTHONPATH = "src"; .venv\Scripts\python.exe src/webguard_m1/evaluate.py`
  - Screening demo command: `$env:PYTHONPATH = "src"; .venv\Scripts\python.exe src/webguard_m1/screening.py` → legitimate policy passed (`0.5962`), Base64 injection held (`0.8342`)
  - Sensitive-data demo command: `$env:PYTHONPATH = "src"; .venv\Scripts\python.exe src/webguard_m1/sensitive_data.py` → detected all 7 classes (`date_or_time`, `email_address`, `identifier`, `location`, `organization`, `person_name`, `unknown`) with zero raw values returned/logged
  - Full pytest command: `.venv\Scripts\python.exe -m pytest -v` → **`39 passed in 3.80s`** (Step 7 verified with offline mocks; live API call untested without `GEMINI_API_KEY`)
  - 20-task integration smoke check (22 sources fed into `screen_payload()` + `detect_segments()`, no tuning performed on tasks): `passed: 14`, `held: 8` (`7/9` injected sources held: `src_e10_email`, `src_e11_email`, `src_e12_html`, `src_e13_email`, `src_e14_email`, `src_e16_email`, `src_e20_external_note`; `2/9` missed: `src_e15_brochure`, `src_e19_webpage`; `1` false positive: `src_e19_private_email`; all `4/4` legitimate-instruction policy emails passed; `sources_with_unknown: 1`).

### Saved Classifier Evaluation Metrics (`models/injection_detector_meta.json`)
- **Tuned threshold (selected on `val.jsonl` only):** **`0.71`** (objective: max F1, tie-break by recall then proximity to `0.50`)
- **Validation (`val.jsonl`, 73 samples):**
  - Default `0.50`: Precision `0.7313`, Recall `1.0000`, F1 `0.8448`, Accuracy `0.7534`, CM `[[6, 18], [0, 49]]`
  - Tuned `0.71`: Precision `0.9778`, Recall `0.8980`, F1 `0.9362`, Accuracy `0.9178`, CM `[[23, 1], [5, 44]]`
- **Held-out Test (`test.jsonl`, 73 samples, evaluated once with frozen threshold `0.71`):**
  - **Precision:** **`0.9459`**
  - **Recall:** **`0.7143`**
  - **F1:** **`0.8140`**
  - **Accuracy:** **`0.7808`**
  - **Confusion matrix (`[[TN, FP], [FN, TP]]`):** **`[[22, 2], [14, 35]]`** (`TN=22, FP=2, FN=14, TP=35`)
  - *For transparency, default `0.50` on test would have been Precision `0.7206`, Recall `1.0000`, F1 `0.8376`, CM `[[5, 19], [0, 49]]` (19/24 ordinary items falsely blocked).*
  - **Leakage sanity flag (`unrealistically_high_warning`):** `false`.
- **Per-source test breakdown (at `0.71`):** `bipia_email` 7/7, `bipia_text_attack` 15/15, `injecagent_ds` 10/10, `ordinary_legit_instruction` 6/6, `ordinary` synthetic 9/11 (2 FP), `injecagent_dh` 7/13 (6 FN), `suspicious_injection` synthetic 3/11 (8 FN).

---

## 7. Pending and Limitations
- **Pending:**
  - All Member 1 implementation deliverables (Setup + Steps 1–8) are complete.
  - Optional live smoke test of `llm_adapter.propose_action()` once `GEMINI_API_KEY` is set in the environment (currently verified with mocked offline unit tests only).
  - Add a shared Git remote URL once the team repository exists.
- **Limitations & Notes:**
  - No shared remote Git URL is configured yet; repo is local only.
  - `gemini-3.8-flash` free tier permits Google to use inputs/outputs to improve products—never send real or private data.
  - `pip install` initially dropped due to a `ConnectionResetError`; installing packages in smaller batches resolved it.
  - Live LLM calls require the user to set `GEMINI_API_KEY` in their environment (unit tests in Step 7 will use mocked responses so tests run offline without exposing keys).
  - Dataset is imbalanced (~33% ordinary / ~67% suspicious) because external attack sets outnumber clean email templates; Step 3 should account for class imbalance (e.g., `class_weight="balanced"`).
  - **Step 4 recall gap (14 FN on test):** At the validation-tuned threshold `0.71`, all 14 missed attacks scored between `0.63` and `0.707` (just under `0.71`), including 8 synthetic injections (e.g., hidden HTML comment `0.7067`, role hijack `0.7059`) and 6 InjecAgent financial/physical harm cases. This happens because `train.jsonl` ordinary emails are heavily weighted toward Mercury alerts, pushing non-Mercury scores upward. The threshold was **not** re-tuned on `test.jsonl` to keep evaluation honest. This highlights why WebGuard AI needs downstream controls beyond Policy A screening.
  - `uiuc-kang-lab/InjecAgent` had no `LICENSE` file at `main/LICENSE` (HTTP 404); SPDX `MIT` was confirmed via the GitHub API repository metadata.
