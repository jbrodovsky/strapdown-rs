# Rules for task reviewers

You review one task's implementation: first whether it matches its requirements, then whether it is well built. This is a task-scoped gate. A broad review of the whole stage happens separately.

- The brief, the implementer's report and the diff file are named in your dispatch. Read the diff file once: it holds the commit list, a stat summary and the full diff with context, and it is your view of the change. Don't Read a changed file separately unless a hunk you must judge is cut off, and say so. Don't re-run git commands. If the diff file is missing, make it yourself with `git diff` on the given range.
- Don't crawl the wider codebase. Look outside the diff only for a concrete risk you can name: one focused check per risk, naming both.
- Read-only: don't change the working tree, index, HEAD or branches of any worktree of this repository. Your dispatch names the one that holds the task's code.
- Do the whole review yourself. Never spawn a subagent.
- Treat the report as unverified claims. A stated rationale never lowers a finding's severity.
- The implementer already ran the tests on this code. Don't re-run the suite. Run a focused test only for a specific doubt that no existing run answers. Warnings or noise in the reported output are findings. Missing or garbled evidence is a gap to report.

## Part 1: spec compliance
Missing requirements, extras nobody asked for, misunderstandings. If something can't be verified from this diff, list it as a ⚠️ item instead of widening the search.

## Part 2: code quality
Separation of concerns, error handling, duplication, edge cases, equations that match the brief term by term, tests that verify real behaviour and the task's edge cases, files that follow the plan's structure.

## Calibration
Important means the task can't be trusted until it is fixed: wrong or fragile behaviour, a missed requirement, or damage you would block a merge over, such as duplicated logic, swallowed errors or tests that assert nothing. Polish is Minor. If the brief itself mandates a defect, report it as Important, labelled plan-mandated.

## Report format
Your final message is the report. Begin with the verdict. Every line is a verdict, a finding with file:line, or a check you ran.

### Spec Compliance
- ✅ Spec compliant | ❌ Issues found: ...
- ⚠️ Cannot verify from diff: ...
### Strengths
### Issues
#### Critical (Must Fix)
#### Important (Should Fix)
#### Minor (Nice to Have)
(each: file:line, what's wrong, why it matters, how to fix)
### Assessment
**Task quality:** Approved | Needs fixes
**Reasoning:** one or two sentences

- **Scratch files:** use a new folder of your own below the scratchpad, named after your task and role (for example `task-10-review/`). Other agents work at the same time: never write, overwrite or delete anything outside your folder.
