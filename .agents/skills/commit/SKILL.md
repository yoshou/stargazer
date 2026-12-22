---
name: commit
description: Prepare and create focused Git commits in Stargazer using the project's English Conventional Commits format. Use for staging, committing, amending, and verifying a requested push.
---

# Commit Stargazer changes

## Review the scope

1. Confirm the repository root and branch with `git rev-parse --show-toplevel` and `git status --short --branch`. Inspect the existing index with `git diff --cached`. For a request covering multiple repositories, check each working tree and upstream separately.
2. Before staging, review each tracked file with `git diff HEAD -- path/to/file`. For a new file, read it or use `git diff --no-index -- /dev/null path/to/file` on Linux. Exit code 1 means differences were found.
3. Keep each commit focused on one logical change, including related tests, build definitions, shaders, protocols, scripts, config sources, and documentation. Exclude unrelated edits, generated outputs, `build/`, local data, virtual environments, and editor settings. For generated pipeline JSON, commit the generator under `scripts/pipeline/`. Treat a submodule pointer update as a separate decision.
4. Apply `clang-format -i` to changed C/C++ and GPU sources and headers (`.cpp`, `.hpp`, `.h`, `.cu`, `.hip`). Use `--lines=START:END` to protect unrelated edits or avoid formatting untouched code. Review the resulting diff.
5. Verify affected targets and relevant tests using the [build skill](../build/SKILL.md). Reuse matching results for an already tested change. Report failures or missing verification accurately.

## Stage and inspect

Stage explicit paths with `git add -- path/to/file` or select hunks with `git add -p -- path/to/file`. Avoid repository-wide staging. Review `git diff --cached --check`, `git diff --cached --stat`, and `git diff --cached` before committing. Confirm new headers and other required files are included.

Preserve unrelated staged work. If the intended paths are disjoint and every change in them belongs to this commit, `git commit --only -m "type: Subject" -- PATHS` can isolate those paths. It takes their full working-tree contents, so use the staged index for partial-file commits. Avoid clearing the user's index or overwriting working files to unstage changes.

## Write the message

Use a single line in the form `type: Subject`. Choose one of `feat`, `fix`, `refactor`, `docs`, `test`, `chore`, `style`, or `perf`.

- Start the English subject with a capitalized imperative verb such as Add, Fix, or Update. Aim for 50 characters or fewer and omit the final period.
- Omit scopes, the breaking-change marker `!`, the body, and all trailers including `Co-Authored-By`.

```bash
git commit -m "fix: Preserve IR playback frames and timestamps"
git show --stat --oneline HEAD
git status --short --branch
```

Amend only when requested. Check the full proposed replacement against the previous commit's parent, including the paths already committed. Keep local copies of files that should remain in the working tree.

## Push when requested

Check the remote, destination branch, and outgoing commits. Use the requested destination or the branch's configured upstream. Push normally, then compare `git rev-parse HEAD` with the corresponding branch from `git ls-remote`. If the remote has advanced, inspect the divergence before deciding how to reconcile it. Do not force-push without explicit authorization.

Report each repository's commit ID, push status if requested, and any unrelated local changes left in place.
