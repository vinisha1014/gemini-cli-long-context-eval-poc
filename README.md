# Gemini CLI POC - Double-Certified Difficulty Pipeline

A proof-of-concept for curating long-context coding evaluation datasets.

## Requirements

```
PyGithub>=2.1.0
google-generativeai>=0.3.0
```

## Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Set environment variables:
   ```bash
   export GITHUB_TOKEN=your_github_token
   export GEMINI_API_KEY=your_gemini_api_key
   ```

## Usage

```bash
python curate.py --repo pallets/flask --max-prs 10
```

## Pipeline Stages

1. **Stage 1 - Static Pre-Filter**: AST + dependency analysis
2. **Stage 2 - Dynamic Validation**: Gemini proves difficulty
3. **Stage 3 - Full Context Confirmation**: Verify with complete files
4. **Stage 4 - Save**: Output certified tasks to tasks.json
