# Gemini CLI — Double-Certified Difficulty Pipeline

> A proof-of-concept for GSoC 2026: Long-Context & Complex Reasoning Coding Evaluation Dataset
> Mentor: @akh64bit | Project: google-gemini/gemini-cli

---

## The Problem

Current benchmarks like SWE-bench are becoming too easy for modern LLMs. Most PR-based evaluation datasets use **file count as a proxy for difficulty** — a variable renamed across 15 files touches 15 files but requires zero reasoning.

This pipeline solves that by **proving** every task is genuinely hard before it enters the dataset.

---

## The Solution: Double-Certified Difficulty

Every task must pass **two independent filters** before entering the dataset — static proof AND dynamic proof.

```
GitHub Merged PRs
       ↓
Stage 1 — Static Pre-Filter (AST + Dependency Analysis)
       ↓  Traces real import/dependency chains
       ↓  Removes mechanical changes, renames, doc-only PRs
       ↓  Requires cross-component deps + API boundary crossing
       ↓
Stage 2 — Dynamic LLM Validation
       ↓  Gives LLM only the "symptom file"
       ↓  Runs 3× with different partial context combinations
       ↓  Fails 2/3 → genuinely needs full context → KEEP
       ↓  Passes easily → too simple → DISCARD
       ↓
Stage 3 — Full Context Confirmation
       ↓  Give LLM all changed files
       ↓  Compare against actual merged PR diff (human ground truth)
       ↓  Must PASS → CERTIFIED HARD TASK
       ↓
Stage 4 — Save with Proof Certificate
       ↓
   tasks.json (double-certified dataset)
```

---

## Why This Is Different

| | Everyone Else | This Pipeline |
|---|---|---|
| How tasks are selected | File count heuristic | Double certified |
| Static analysis | Some have AST | ✅ AST + dependency chains |
| Dynamic validation | Nobody built it | ✅ 3-run majority vote |
| Both combined | Nobody | ✅ Only this pipeline |
| Ground truth | Sometimes gold patch | ✅ Always human merged PR diff |
| Validation reliability | Single check | ✅ 3 runs, 3 different partial views |
| Cost | High API usage | ✅ Stage 1 filters first, minimal API calls |
| Proof attached | No | ✅ Every task has a certificate |

**Static analysis alone** (AST import paths) cannot prove Gemini *actually* needs full context — the model might still solve it from a descriptive error message.

**Dynamic validation alone** is probabilistic — the model might fail because the prompt was bad, not because context was missing.

**Both together are airtight:**
- AST proves the dependency chain **exists** structurally
- LLM failing proves the dependency chain **matters** in practice

---

## Live Demo Results (pallets/flask)

```
PRs analyzed:            15
Passed static filter:     3   (12 mechanical changes correctly rejected)
Passed dynamic validation: 1  (2 too easy, 1 CERTIFIED HARD)
Fully certified:          1

Results saved to: tasks.json
```

**Stage 1 output** — correctly filtered mechanical changes:
- PR #5945: add zizmor to scan workflows → ❌ filtered out
- PR #5962: remove unicode host test → ❌ filtered out
- PR #5924: release version 3.1.3 → ❌ filtered out
- PR #5818: pass context through dispatch methods → ✅ PASSED

**Stage 2 output** — dynamic validation:
- PR #5928: LLM solved it 3/3 times → ❌ DISCARDED (too easy)
- PR #5917: LLM solved it 3/3 times → ❌ DISCARDED (too easy)
- PR #5818: LLM failed 3/3 times → ✅ CERTIFIED HARD

**Stage 3 output:**
- PR #5818: PASS — Task confirmed solvable with full context ✅

---

## Output Schema

Every certified task includes a full proof certificate:

```json
{
  "repo": "pallets/flask",
  "pr_number": 5818,
  "task": "pass context through dispatch methods",

  "static_proof": {
    "dependency_chain": [
      "src/flask/app.py → src/flask/ctx.py",
      "src/flask/app.py → src/flask/templating.py",
      "src/flask/ctx.py → src/flask/app.py"
    ],
    "components_crossed": 3,
    "mechanical_change": false
  },

  "dynamic_proof": {
    "limited_context_runs": 3,
    "failed_runs": 3,
    "full_context_result": "PASS"
  },

  "gold_patch": "...actual merged PR diff...",
  "ground_truth_source": "human_merged_pr",
  "difficulty": "hard",
  "token_pressure_pct": 4.45,
  "failure_mode": "cross_component"
}
```

---

## Setup

### Requirements

- Python 3.10+
- GitHub Token (for PR fetching)
- OpenAI API Key (for LLM validation)

### Install

```bash
git clone https://github.com/vinisha1014/gemini-cli-long-context-eval-poc
cd gemini-cli-long-context-eval-poc
pip install -r requirements.txt
```

### Environment Variables

```bash
export GITHUB_TOKEN=your_github_token
export OPENAI_API_KEY=your_openai_api_key
```

### Run

```bash
python curate.py --repo pallets/flask --max-prs 10
```

---

## Key Design Decisions

**Why use an independent LLM as validator?**
Using a different model (GPT-4o-mini) to validate tasks for Gemini CLI eliminates circular bias. The validator is fully independent from the subject being tested.

**Why human merged PRs as ground truth?**
Merged PR diffs were reviewed and approved by real engineers. This is stronger than any model-generated ground truth — no hallucinations, no guessing.

**Why 3 runs with different partial contexts?**
A single run is unreliable. Running with 3 different partial context combinations (symptom file only, symptom + tests, symptom + one dependency) and requiring 2/3 failures gives a statistically defensible result.

**Why static filter first?**
AST analysis is cheap and fast — no API calls. Running Stage 1 first means only strong candidates ever hit the LLM, keeping costs minimal at scale.

---

## GSoC 2026 Context

This PoC was built as part of my application for:

**Project:** Long-Context & Complex Reasoning Coding Evaluation Dataset
**Org:** Google Gemini CLI
**Mentor:** @akh64bit

The full dataset produced by this pipeline is designed to plug directly into the existing `evals/` pipeline in gemini-cli — giving the team a permanent benchmark for long-context reasoning quality across releases.

---

## Author

**Vinisha K Bhagwani**
GSoC 2026 Applicant — google-gemini/gemini-cli
