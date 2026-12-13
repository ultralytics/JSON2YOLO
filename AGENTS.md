# AGENTS.md

## Core Principles (CRITICAL)

**Less is more. The simplest solution is the best solution.** The action hierarchy for every change: **Delete > Replace > Add**.

1. **Solve at the owner**: Put behavior in the code path that owns or observes it. For fixes, never guard a symptom with a staleness check, initialization flag, skip-first-call branch, or `try/except` around broken logic; relocate the trigger and delete the wrong path. For features, extend the existing owner rather than creating a parallel abstraction.
2. **Search and reuse first**: Search the whole repository before creating a feature, component, helper, workflow, or utility. Reuse or adapt what exists, consolidate in-scope duplication in the shared owner, and delete duplicate paths. Three similar lines beat a helper nobody else calls.
3. **Delete and modify existing code before creating new code**: Bugfixes are net-negative by default unless deletion and relocation are demonstrably impossible. A new file must first prove it cannot fit cleanly in an existing owner.
4. **Keep scope minimal**: Implement only the simplest complete solution. Avoid impossible-state handling, speculative flags, compatibility shims, policy scaffolding, and unrelated cleanup. Tests are out of scope by default — rely on existing coverage and focused validation; only an uncovered, high-risk regression path justifies minimal new test code.
5. **Ship zero-regression, production-ready changes**: Understand what you remove instead of retaining broken code as insurance. Remove unused imports, functions, types, files, and comments; run relevant cleanup checks; and thoroughly debug and validate the changed owner. Do not break existing features or workflows unless the PR intentionally removes them with evidence.

**Review gate:** for every addition, the reviewer decides whether deleting or changing existing code would have fixed the problem instead — if it would, that is a blocking finding. A missing or thin PR description is never itself a finding.

NEVER push to `main`. NEVER force push. Always start work in a new git worktree (`git worktree add`) on a feature branch and open a PR — never edit the primary checkout directly, it may hold in-flight work.

## PR Workflow

After opening a PR:

1. Wait for the automated PR review and auto-format commit from Ultralytics Actions (`format.yml`), then pull and address every finding.
2. Review the full diff in-session against the Core Principles, performance, and the review gate above, then batch the fixes into one commit and push. After each round of bot or human commits, pull and resume the same reviewer on `<last-reviewed-sha>..HEAD` plus anything that delta could have invalidated. Repeat until the local head matches the live head.
3. Hand off or merge only on a clean final pass: one cold full-diff review returning LGTM with no findings, on a head that is still live at merge time.
4. Never fight other commits: Ultralytics Actions pushes auto-format and header commits, and multiple users may work on the same PR. `git pull --rebase` before pushing; never reset or revert commits you did not author.
5. After the PR merges, clean up: remove local worktrees and branches for it, then `git checkout main && git pull`.

## Commands

```bash
uv pip install -r requirements.txt pytest # CI also installs `ultralytics`; tests don't need it
python -m compileall -q .                 # CI's first gate
pytest -q                                 # whole suite, offline
pytest tests/test_converters.py::test_coco_conversion_writes_keypoints -v
```

- CI (`ci.yml`): one job, `ubuntu-latest`, Python 3.11, plus a daily schedule. The README promises Python 3.8+, and the bot's Ruff runs with `--target-version py38` and `D` rules (every test function needs a docstring).
- No `pyproject.toml`, `setup.py`, or in-repo Ruff config: this is a script collection, not a package. No `__version__`, no releases.

## Where to look

- CLI and COCO/LabelMe/INFOLKS/VoTT/ATH converters → `general_json2yolo.py` (`parse_args()`, `--source` dispatch in `__main__`, one `convert_*_json` per source).
- Labelbox → `labelbox_json2yolo.py` (no CLI; `__main__` calls `convert()` on a hardcoded export filename).
- Shared helpers (`make_dirs`, `exif_size`, split helpers, `coco91_to_coco80_class`) → `utils.py`, imported by both scripts.
- Tests → `tests/test_converters.py`: synthetic `tmp_path` JSON, exact label-string asserts, no network.

## Conventions

- Google-style docstrings. Ultralytics Actions adds the `# Ultralytics 🚀 AGPL-3.0 License` header to new files and pushes Ruff/docformatter/Prettier/codespell fixes to PRs; don't add headers by hand.

## Pitfalls

- `make_dirs` deletes and recreates `--save-dir` on every run; the README documents this.
- COCO writes `labels/<json-stem minus instances_>/…` plus one `<json-stem>.yaml` per input file; LabelMe writes `data.yaml` and copies images; INFOLKS/VoTT/ATH write Darknet-style `.names`/split `.txt` files (INFOLKS and ATH also a `.data` file).
- The repo is superseded by `ultralytics.data.converter.convert_coco()` (README banner) and is no longer actively extended.
