#!/usr/bin/env python3
"""
Double-Certified Difficulty Pipeline for Long-Context Coding Evaluation Dataset Curation.

This script implements a 4-stage pipeline to identify genuinely difficult coding tasks
from GitHub PRs that require full context to solve.

Usage:
    python curate.py --repo pallets/flask --max-prs 10
"""

import argparse
import ast
import json
import os
import re
import sys
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

import google.generativeai as genai
from github import Github, GithubException


# =============================================================================
# Configuration & Data Classes
# =============================================================================

@dataclass
class StaticProof:
    """Static analysis proof of task difficulty."""
    dependency_chain: list[str] = field(default_factory=list)
    components_crossed: int = 0
    mechanical_change: bool = False


@dataclass
class DynamicProof:
    """Dynamic validation proof using Gemini."""
    limited_context_runs: int = 3
    failed_runs: int = 0
    full_context_result: str = "NOT_RUN"


@dataclass
class CertifiedTask:
    """A certified hard task for the evaluation dataset."""
    repo: str
    pr_number: int
    task: str
    static_proof: StaticProof
    dynamic_proof: DynamicProof
    gold_patch: str
    ground_truth_source: str = "human_merged_pr"
    difficulty: str = "hard"
    token_pressure_pct: float = 0.0
    failure_mode: str = "cross_component"

    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return {
            "repo": self.repo,
            "pr_number": self.pr_number,
            "task": self.task,
            "static_proof": asdict(self.static_proof),
            "dynamic_proof": asdict(self.dynamic_proof),
            "gold_patch": self.gold_patch,
            "ground_truth_source": self.ground_truth_source,
            "difficulty": self.difficulty,
            "token_pressure_pct": self.token_pressure_pct,
            "failure_mode": self.failure_mode,
        }


@dataclass
class CandidatePR:
    """A PR candidate that passed static filtering."""
    pr_number: int
    title: str
    body: str
    files_changed: list[str]
    directories: set[str]
    test_files: list[str]
    diff: str
    static_proof: StaticProof
    symptom_file: str = ""
    symptom_content: str = ""


# =============================================================================
# Stage 1: Static Pre-Filter (AST + Dependency Analysis)
# =============================================================================

class StaticFilter:
    """Implements Stage 1: Static Pre-Filter using AST and dependency analysis."""

    # Patterns indicating mechanical/automated changes
    MECHANICAL_PATTERNS = [
        r"bump version",
        r"update.*dependencies",
        r"auto-?generated",
        r"merge (branch|pull request)",
        r"rename.*globally",
        r"fix typo",
        r"update copyright",
        r"formatting",
        r"lint",
        r"style:",
        r"chore:",
        r"docs:",
        r"ci:",
    ]

    def __init__(self, github_client: Github, repo_name: str):
        self.github = github_client
        self.repo_name = repo_name
        self.repo = github_client.get_repo(repo_name)

    def is_test_file(self, filepath: str) -> bool:
        """Check if a file is a test file."""
        path_lower = filepath.lower()
        return (
            "test" in path_lower
            or "spec" in path_lower
            or filepath.startswith("tests/")
            or filepath.startswith("test/")
            or "_test.py" in filepath
            or "test_" in Path(filepath).name
        )

    def is_mechanical_change(self, pr_title: str, pr_body: str) -> bool:
        """Check if PR is a mechanical/automated change."""
        text = f"{pr_title} {pr_body or ''}".lower()
        for pattern in self.MECHANICAL_PATTERNS:
            if re.search(pattern, text, re.IGNORECASE):
                return True
        return False

    def is_doc_only_pr(self, files: list[str]) -> bool:
        """Check if PR only changes documentation."""
        doc_extensions = {".md", ".rst", ".txt", ".adoc"}
        doc_dirs = {"docs/", "doc/", "documentation/"}

        for f in files:
            ext = Path(f).suffix.lower()
            if ext not in doc_extensions:
                # Check if file is in a doc directory
                if not any(f.startswith(d) for d in doc_dirs):
                    return False
        return True

    def extract_directories(self, files: list[str]) -> set[str]:
        """Extract unique directory paths from file list."""
        directories = set()
        for f in files:
            parts = Path(f).parts
            if len(parts) > 1:
                directories.add(parts[0])
            else:
                directories.add(".")  # Root directory
        return directories

    def build_dependency_chain(self, files: list[str]) -> list[str]:
        """Build a basic import/dependency chain from Python files."""
        dependencies = []
        python_files = [f for f in files if f.endswith(".py")]

        # Create a simple dependency representation
        file_modules = {}
        for f in python_files:
            module_name = Path(f).stem
            file_modules[module_name] = f

        # Try to fetch and parse files for imports
        for filepath in python_files:
            try:
                content = self.repo.get_contents(filepath, ref="HEAD")
                if content.encoding == "base64":
                    source = content.decoded_content.decode("utf-8")
                else:
                    source = content.content

                imports = self._extract_imports(source)

                # Find connections to other changed files
                for imp in imports:
                    imp_name = imp.split(".")[-1]
                    if imp_name in file_modules and file_modules[imp_name] != filepath:
                        dependencies.append(f"{filepath} → {file_modules[imp_name]}")
            except Exception:
                # Can't fetch/parse file, skip
                continue

        return dependencies if dependencies else [f"{f} (standalone)" for f in python_files[:3]]

    def _extract_imports(self, source: str) -> list[str]:
        """Extract import statements from Python source."""
        imports = []
        try:
            tree = ast.parse(source)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        imports.append(alias.name)
                elif isinstance(node, ast.ImportFrom):
                    if node.module:
                        imports.append(node.module)
        except SyntaxError:
            pass
        return imports

    def fetch_merged_prs(self, max_prs: int = 10) -> list:
        """Fetch recent merged PRs from the repository."""
        print(f"\n📥 Fetching up to {max_prs} recent merged PRs from {self.repo_name}...")

        prs = []
        try:
            pulls = self.repo.get_pulls(state="closed", sort="updated", direction="desc")
            count = 0
            for pr in pulls:
                if pr.merged and count < max_prs * 3:  # Fetch more to have candidates
                    prs.append(pr)
                    count += 1
                if count >= max_prs * 3:
                    break
        except GithubException as e:
            print(f"❌ GitHub API error: {e}")
            return []

        print(f"   Found {len(prs)} merged PRs to analyze")
        return prs

    def filter_pr(self, pr) -> Optional[CandidatePR]:
        """Apply static filters to a single PR."""
        try:
            # Get files changed
            files = [f.filename for f in pr.get_files()]

            # Filter 1: At least 4 files changed
            if len(files) < 4:
                return None

            # Filter 2: Changes across 2+ directories
            directories = self.extract_directories(files)
            if len(directories) < 2:
                return None

            # Filter 3: At least one test file modified
            test_files = [f for f in files if self.is_test_file(f)]
            if not test_files:
                return None

            # Filter 4: Not a mechanical change
            if self.is_mechanical_change(pr.title, pr.body or ""):
                return None

            # Filter 5: Not doc-only
            if self.is_doc_only_pr(files):
                return None

            # Build dependency chain
            dependency_chain = self.build_dependency_chain(files)

            # Get the full diff
            diff = ""
            try:
                # Fetch diff via commits comparison
                comparison = self.repo.compare(pr.base.sha, pr.head.sha)
                diff = comparison.diff_url
                # Get actual diff content
                for file in pr.get_files():
                    if file.patch:
                        diff += f"\n--- {file.filename} ---\n{file.patch}\n"
            except Exception:
                diff = f"[Diff for PR #{pr.number}]"

            static_proof = StaticProof(
                dependency_chain=dependency_chain,
                components_crossed=len(directories),
                mechanical_change=False,
            )

            return CandidatePR(
                pr_number=pr.number,
                title=pr.title,
                body=pr.body or "",
                files_changed=files,
                directories=directories,
                test_files=test_files,
                diff=diff,
                static_proof=static_proof,
            )

        except GithubException as e:
            print(f"   ⚠️ Error processing PR #{pr.number}: {e}")
            return None

    def run(self, max_prs: int = 10) -> list[CandidatePR]:
        """Run the static filter stage."""
        print("\n" + "=" * 70)
        print("🔬 STAGE 1: Static Pre-Filter (AST + Dependency Analysis)")
        print("=" * 70)

        prs = self.fetch_merged_prs(max_prs)
        candidates = []

        print("\n🔍 Applying static filters...")
        for i, pr in enumerate(prs):
            print(f"   [{i + 1}/{len(prs)}] PR #{pr.number}: {pr.title[:50]}...", end=" ")
            candidate = self.filter_pr(pr)
            if candidate:
                print("✅ PASSED")
                candidates.append(candidate)
                if len(candidates) >= max_prs:
                    break
            else:
                print("❌ filtered out")

        print(f"\n📊 Stage 1 Results: {len(candidates)} candidates passed static filter")
        return candidates


# =============================================================================
# Stage 2: Dynamic Validation (Gemini Proves It)
# =============================================================================

class DynamicValidator:
    """Implements Stage 2: Dynamic Validation using Gemini."""

    def __init__(self, github_client: Github, repo_name: str):
        self.github = github_client
        self.repo_name = repo_name
        self.repo = github_client.get_repo(repo_name)

        # Configure Gemini
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY environment variable not set")
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel("gemini-2.0-flash-lite")

    def extract_symptom_file(self, candidate: CandidatePR) -> tuple[str, str]:
        """Extract the symptom file (first mentioned file or test file)."""
        # Try to find file mentioned in PR body
        if candidate.body:
            for file in candidate.files_changed:
                if file in candidate.body:
                    try:
                        content = self.repo.get_contents(file, ref="HEAD")
                        return file, content.decoded_content.decode("utf-8")
                    except Exception:
                        continue

        # Fall back to first test file
        for test_file in candidate.test_files:
            try:
                content = self.repo.get_contents(test_file, ref="HEAD")
                return test_file, content.decoded_content.decode("utf-8")
            except Exception:
                continue

        # Last resort: first Python file
        for file in candidate.files_changed:
            if file.endswith(".py"):
                try:
                    content = self.repo.get_contents(file, ref="HEAD")
                    return file, content.decoded_content.decode("utf-8")
                except Exception:
                    continue

        return "", ""

    def run_gemini_limited_context(self, candidate: CandidatePR, symptom_file: str, symptom_content: str) -> bool:
        """
        Run Gemini with limited context (symptom file only).
        Returns True if Gemini successfully solves the task.
        """
        prompt = f"""You are tasked with understanding and solving a coding issue.

CONTEXT: You are working on the repository '{self.repo_name}'.

PR TITLE: {candidate.title}

PR DESCRIPTION:
{candidate.body[:2000] if candidate.body else "No description provided."}

You are given ONLY the following file as context:

FILE: {symptom_file}
```
{symptom_content[:8000]}
```

TASK: Based on this limited information, can you determine what changes need to be made 
to fix/implement what this PR is about? 

If you can determine the exact changes needed with HIGH CONFIDENCE, respond with:
SOLUTION_FOUND: [brief description of changes]

If you CANNOT determine the solution without seeing more files, respond with:
INSUFFICIENT_CONTEXT: [what additional files/information you need]

Your response:"""

        try:
            response = self.model.generate_content(prompt)
            response_text = response.text.upper()
            return "SOLUTION_FOUND" in response_text
        except Exception as e:
            print(f"      ⚠️ Gemini API error: {e}")
            return False

    def validate_candidate(self, candidate: CandidatePR) -> tuple[bool, int]:
        """
        Validate a candidate by running Gemini 3 times with limited context.
        Returns (is_genuinely_hard, failed_runs_count).
        """
        symptom_file, symptom_content = self.extract_symptom_file(candidate)

        if not symptom_content:
            print("      ⚠️ Could not extract symptom file, skipping")
            return False, 0

        candidate.symptom_file = symptom_file
        candidate.symptom_content = symptom_content

        print(f"      Symptom file: {symptom_file}")

        failed_runs = 0
        for run in range(3):
            print(f"      Run {run + 1}/3...", end=" ")
            time.sleep(1)  # Rate limiting

            success = self.run_gemini_limited_context(candidate, symptom_file, symptom_content)
            if success:
                print("✅ Gemini solved it")
            else:
                print("❌ Gemini failed (needs more context)")
                failed_runs += 1

        # Task is genuinely hard if Gemini fails 2/3 times
        is_hard = failed_runs >= 2
        return is_hard, failed_runs

    def run(self, candidates: list[CandidatePR]) -> list[tuple[CandidatePR, int]]:
        """Run dynamic validation on all candidates."""
        print("\n" + "=" * 70)
        print("🧪 STAGE 2: Dynamic Validation (Gemini Proves It)")
        print("=" * 70)

        validated = []

        for i, candidate in enumerate(candidates):
            print(f"\n   [{i + 1}/{len(candidates)}] PR #{candidate.pr_number}: {candidate.title[:40]}...")

            is_hard, failed_runs = self.validate_candidate(candidate)

            if is_hard:
                print(f"      ✅ CERTIFIED HARD (failed {failed_runs}/3 runs)")
                validated.append((candidate, failed_runs))
            else:
                print(f"      ❌ Too easy (failed only {failed_runs}/3 runs) - DISCARDED")

        print(f"\n📊 Stage 2 Results: {len(validated)} candidates certified as genuinely hard")
        return validated


# =============================================================================
# Stage 3: Full Context Confirmation
# =============================================================================

class FullContextConfirmer:
    """Implements Stage 3: Full Context Confirmation."""

    def __init__(self, github_client: Github, repo_name: str):
        self.github = github_client
        self.repo_name = repo_name
        self.repo = github_client.get_repo(repo_name)

        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY environment variable not set")
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel("gemini-2.0-flash-lite")

    def get_full_context(self, candidate: CandidatePR) -> str:
        """Fetch full content of all changed files."""
        context_parts = []

        for filepath in candidate.files_changed[:10]:  # Limit to 10 files
            try:
                content = self.repo.get_contents(filepath, ref="HEAD")
                file_content = content.decoded_content.decode("utf-8")
                context_parts.append(f"FILE: {filepath}\n```\n{file_content[:5000]}\n```\n")
            except Exception:
                continue

        return "\n".join(context_parts)

    def confirm_with_full_context(self, candidate: CandidatePR) -> tuple[bool, str]:
        """
        Confirm task difficulty by giving Gemini full context.
        Returns (passed, result_description).
        """
        full_context = self.get_full_context(candidate)

        prompt = f"""You are tasked with implementing a code change for the repository '{self.repo_name}'.

PR TITLE: {candidate.title}

PR DESCRIPTION:
{candidate.body[:2000] if candidate.body else "No description provided."}

Here are ALL the relevant files:

{full_context[:30000]}

TASK: Based on this complete context, describe the exact changes that need to be made.
Provide a detailed description of what files need to be modified and how.

Your response should be structured as:
CHANGES_IDENTIFIED:
1. [File]: [Description of change]
2. [File]: [Description of change]
...

CONFIDENCE: HIGH/MEDIUM/LOW

Your response:"""

        try:
            response = self.model.generate_content(prompt)
            response_text = response.text

            # Check if Gemini could identify changes with high/medium confidence
            if "CONFIDENCE: HIGH" in response_text.upper() or "CONFIDENCE: MEDIUM" in response_text.upper():
                return True, "PASS"
            elif "CHANGES_IDENTIFIED" in response_text.upper():
                return True, "PASS"
            else:
                return False, "FAIL"
        except Exception as e:
            print(f"      ⚠️ Gemini API error: {e}")
            return False, "ERROR"

    def run(self, validated_candidates: list[tuple[CandidatePR, int]]) -> list[tuple[CandidatePR, int, str]]:
        """Run full context confirmation."""
        print("\n" + "=" * 70)
        print("🎯 STAGE 3: Full Context Confirmation")
        print("=" * 70)

        confirmed = []

        for i, (candidate, failed_runs) in enumerate(validated_candidates):
            print(f"\n   [{i + 1}/{len(validated_candidates)}] PR #{candidate.pr_number}: {candidate.title[:40]}...")
            print("      Testing with full context...", end=" ")

            time.sleep(1)  # Rate limiting
            passed, result = self.confirm_with_full_context(candidate)

            if passed:
                print(f"✅ {result} - Task confirmed solvable with full context")
                confirmed.append((candidate, failed_runs, result))
            else:
                print(f"❌ {result} - Could not confirm")

        print(f"\n📊 Stage 3 Results: {len(confirmed)} tasks fully certified")
        return confirmed


# =============================================================================
# Stage 4: Save Certified Tasks
# =============================================================================

class TaskSaver:
    """Implements Stage 4: Save certified tasks to JSON."""

    GEMINI_CONTEXT_WINDOW = 1_000_000  # 1M tokens for Gemini 1.5/2.0

    def __init__(self, output_file: str = "tasks.json"):
        self.output_file = output_file

    def calculate_token_pressure(self, diff: str) -> float:
        """Estimate token pressure percentage."""
        # Rough estimate: 1 token ≈ 4 characters
        estimated_tokens = len(diff) / 4
        return round((estimated_tokens / self.GEMINI_CONTEXT_WINDOW) * 100, 2)

    def determine_failure_mode(self, candidate: CandidatePR) -> str:
        """Determine the failure mode of the task."""
        if len(candidate.directories) >= 3:
            return "cross_component"
        elif len(candidate.test_files) > 1:
            return "test_integration"
        elif len(candidate.files_changed) >= 6:
            return "high_file_count"
        else:
            return "context_dependency"

    def create_certified_task(
        self,
        repo_name: str,
        candidate: CandidatePR,
        failed_runs: int,
        full_context_result: str,
    ) -> CertifiedTask:
        """Create a CertifiedTask from a confirmed candidate."""

        task_description = candidate.title
        if candidate.body:
            # Add first paragraph of body
            first_para = candidate.body.split("\n\n")[0][:200]
            task_description = f"{candidate.title}\n{first_para}"

        dynamic_proof = DynamicProof(
            limited_context_runs=3,
            failed_runs=failed_runs,
            full_context_result=full_context_result,
        )

        return CertifiedTask(
            repo=repo_name,
            pr_number=candidate.pr_number,
            task=task_description,
            static_proof=candidate.static_proof,
            dynamic_proof=dynamic_proof,
            gold_patch=candidate.diff[:10000],  # Truncate if too long
            token_pressure_pct=self.calculate_token_pressure(candidate.diff),
            failure_mode=self.determine_failure_mode(candidate),
        )

    def save(self, repo_name: str, confirmed_tasks: list[tuple[CandidatePR, int, str]]) -> list[CertifiedTask]:
        """Save all certified tasks to JSON."""
        print("\n" + "=" * 70)
        print("💾 STAGE 4: Saving Certified Tasks")
        print("=" * 70)

        certified_tasks = []

        for candidate, failed_runs, result in confirmed_tasks:
            task = self.create_certified_task(repo_name, candidate, failed_runs, result)
            certified_tasks.append(task)
            print(f"   ✅ PR #{task.pr_number}: {task.task[:50]}...")

        # Load existing tasks if file exists
        existing_tasks = []
        if os.path.exists(self.output_file):
            try:
                with open(self.output_file, "r") as f:
                    existing_tasks = json.load(f)
            except json.JSONDecodeError:
                existing_tasks = []

        # Add new tasks
        all_tasks = existing_tasks + [t.to_dict() for t in certified_tasks]

        # Save to file
        with open(self.output_file, "w") as f:
            json.dump(all_tasks, f, indent=2, default=str)

        print(f"\n💾 Saved {len(certified_tasks)} new tasks to {self.output_file}")
        print(f"   Total tasks in file: {len(all_tasks)}")

        return certified_tasks


# =============================================================================
# Main Pipeline
# =============================================================================

def run_pipeline(repo_name: str, max_prs: int = 10):
    """Run the complete Double-Certified Difficulty pipeline."""

    print("\n" + "=" * 70)
    print("🚀 Double-Certified Difficulty Pipeline")
    print(f"   Repository: {repo_name}")
    print(f"   Max PRs to analyze: {max_prs}")
    print("=" * 70)

    # Check environment variables
    if not os.environ.get("GITHUB_TOKEN"):
        print("❌ Error: GITHUB_TOKEN environment variable not set")
        sys.exit(1)

    if not os.environ.get("GEMINI_API_KEY"):
        print("❌ Error: GEMINI_API_KEY environment variable not set")
        sys.exit(1)

    # Initialize GitHub client
    github_client = Github(os.environ["GITHUB_TOKEN"])

    try:
        # Stage 1: Static Pre-Filter
        static_filter = StaticFilter(github_client, repo_name)
        candidates = static_filter.run(max_prs)

        if not candidates:
            print("\n❌ No candidates passed static filter. Try a different repository.")
            return

        # Stage 2: Dynamic Validation
        validator = DynamicValidator(github_client, repo_name)
        validated = validator.run(candidates)

        if not validated:
            print("\n❌ No candidates passed dynamic validation.")
            return

        # Stage 3: Full Context Confirmation
        confirmer = FullContextConfirmer(github_client, repo_name)
        confirmed = confirmer.run(validated)

        if not confirmed:
            print("\n❌ No tasks confirmed with full context.")
            return

        # Stage 4: Save Certified Tasks
        saver = TaskSaver()
        certified = saver.save(repo_name, confirmed)

        # Final Summary
        print("\n" + "=" * 70)
        print("🎉 PIPELINE COMPLETE")
        print("=" * 70)
        print(f"   PRs analyzed: {max_prs}")
        print(f"   Passed static filter: {len(candidates)}")
        print(f"   Passed dynamic validation: {len(validated)}")
        print(f"   Fully certified: {len(certified)}")
        print(f"\n   Results saved to: tasks.json")

    except GithubException as e:
        print(f"\n❌ GitHub API error: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Double-Certified Difficulty Pipeline for Long-Context Eval Dataset Curation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python curate.py --repo pallets/flask --max-prs 10
  python curate.py --repo psf/requests --max-prs 5

Environment Variables Required:
  GITHUB_TOKEN    - GitHub Personal Access Token
  GEMINI_API_KEY  - Google Gemini API Key
        """,
    )

    parser.add_argument(
        "--repo",
        type=str,
        required=True,
        help="GitHub repository in 'owner/repo' format (e.g., pallets/flask)",
    )

    parser.add_argument(
        "--max-prs",
        type=int,
        default=10,
        help="Maximum number of PRs to analyze (default: 10)",
    )

    args = parser.parse_args()

    # Validate repo format
    if "/" not in args.repo:
        print("❌ Error: Repository must be in 'owner/repo' format")
        sys.exit(1)

    run_pipeline(args.repo, args.max_prs)


if __name__ == "__main__":
    main()
