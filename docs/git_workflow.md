# Git Workflow Guide

## Overview

This document describes the Git workflow conventions used in the LSTM Sine Wave Demixer project. Following these guidelines ensures consistency, maintainability, and clear project history.

## Table of Contents

1. [Branch Naming Conventions](#branch-naming-conventions)
2. [Commit Guidelines](#commit-guidelines)
3. [Pull Request Process](#pull-request-process)
4. [Tagging Strategy](#tagging-strategy)
5. [Merging Strategy](#merging-strategy)
6. [Best Practices](#best-practices)
7. [Examples](#examples)

---

## Branch Naming Conventions

### Format

Branches should follow this naming pattern:

```
<type>/<description>
```

### Branch Types

| Type | Purpose | Example |
|------|---------|---------|
| `feature/` | New features or functionality | `feature/lstm-model` |
| `fix/` | Bug fixes | `fix/training-nan-loss` |
| `docs/` | Documentation changes | `docs/api-reference` |
| `test/` | Test improvements | `tests/improve-coverage` |
| `refactor/` | Code refactoring | `refactor/data-pipeline` |
| `chore/` | Maintenance tasks | `chore/update-dependencies` |
| `experiment/` | Experimental features | `experiment/attention-mechanism` |

### Description Guidelines

- Use **lowercase** letters
- Use **hyphens** (`-`) to separate words, not underscores
- Be **descriptive** but **concise** (2-4 words)
- Avoid generic names like `fix` or `update`

### Good Examples

```bash
feature/error-handling
feature/eval-visualization
tests/improve-coverage
docs/git-workflow
fix/checkpoint-loading
refactor/model-architecture
```

### Bad Examples

```bash
feature/stuff              # Too vague
Fix-Bug                    # Should be lowercase
feature_new_model          # Use hyphens, not underscores
my-feature-branch          # Too generic
```

---

## Commit Guidelines

### Commit Message Format

Follow the conventional commits format:

```
<type>: <subject>

<body>

<footer>
```

### Commit Types

- `feat`: New feature
- `fix`: Bug fix
- `docs`: Documentation changes
- `test`: Test additions or changes
- `refactor`: Code refactoring
- `style`: Formatting changes (no code logic change)
- `chore`: Maintenance tasks
- `perf`: Performance improvements

### Subject Line

- **50 characters or less**
- Start with **lowercase** (except proper nouns)
- **No period** at the end
- Use **imperative mood** ("Add feature" not "Added feature")

### Body (Optional but Recommended)

- Wrap at **72 characters**
- Explain **what** and **why**, not how
- Leave a **blank line** between subject and body
- Use **bullet points** for multiple items

### Footer (Optional)

- Reference issues: `Fixes #123`, `Closes #456`
- Breaking changes: `BREAKING CHANGE: description`
- Co-authors: `Co-Authored-By: Name <email>`

### Commit Size

#### Atomic Commits

Each commit should represent a **single logical change**:

✅ **Good commit sizes:**
- Add a single feature
- Fix one specific bug
- Update one document
- Refactor one module

❌ **Bad commit sizes:**
- Multiple unrelated features in one commit
- Mix of features, fixes, and documentation
- Entire day's work in one commit
- Single character typo fixes for 20 files

#### Guidelines

- **Small is better**: Easier to review, revert, and understand
- **Complete**: Each commit should compile and pass tests
- **Logical**: Group related changes together
- **Reversible**: Should be possible to revert without breaking things

### Examples of Good Commits

```bash
# Feature
feat: add LSTM hidden state reset

Implement proper hidden state management to prevent
temporal leakage between training samples.

- Reset hidden state to None between samples
- Update training and evaluation loops
- Add documentation for state management

Fixes #42

# Bug Fix
fix: correct checkpoint loading architecture mismatch

Ensure model architecture matches checkpoint before loading.
Add validation for hidden_size parameter.

# Documentation
docs: add CLI usage examples

Include 20+ examples covering common use cases:
- Data generation
- Training configurations
- Evaluation workflows

# Test
test: add edge case tests for data validation

Cover scenarios:
- Empty datasets
- Invalid sampling rates
- Corrupted checkpoint files
```

### Examples of Bad Commits

```bash
# Too vague
fix: bug

# Too broad
feat: add lots of stuff

# Past tense
added new feature

# Missing details
update files
```

---

## Pull Request Process

### 1. Before Creating a PR

#### Check Your Branch

```bash
# Ensure you're on the correct branch
git branch --show-current

# Pull latest main
git checkout main
git pull origin main

# Rebase your branch (optional but recommended)
git checkout your-branch
git rebase main
```

#### Run Tests

```bash
# Run all tests
pytest tests/ --cov=src --cov-report=term-missing

# Run linting (if configured)
flake8 src/ tests/

# Verify CLI commands work
python src/data.py --help
python src/train.py --help
python src/eval.py --help
```

#### Review Your Changes

```bash
# Check what files changed
git diff main...your-branch --stat

# Review actual changes
git diff main...your-branch
```

### 2. Creating the PR

#### PR Title Format

Use clear, descriptive titles:

```
<Type>: <Brief description>
```

**Examples:**
- `Add LSTM sine wave demixer implementation`
- `Improve CLI UX and argument parsing`
- `Fix checkpoint loading validation`
- `Add comprehensive unit tests`

#### PR Description Template

```markdown
## Summary

Brief overview of what this PR does.

## Changes

### Added
- New feature X
- New documentation Y

### Modified
- Improved function Z
- Updated README with examples

### Fixed
- Bug in checkpoint loading
- Typos in documentation

## Testing

- [ ] All unit tests pass
- [ ] Manual testing completed
- [ ] Documentation updated
- [ ] Examples verified

## Screenshots (if applicable)

[Include before/after screenshots for UI changes or output changes]

## Related Issues

Fixes #123
Relates to #456

## Checklist

- [ ] Code follows project style guidelines
- [ ] Tests added/updated
- [ ] Documentation added/updated
- [ ] No breaking changes (or documented if present)
- [ ] Commit messages follow conventions
```

### 3. PR Review Process

#### As Author

1. **Self-review** your PR before requesting review
2. **Respond to feedback** promptly
3. **Update PR** based on review comments
4. **Resolve conversations** after addressing feedback
5. **Keep PR up to date** with main branch

#### As Reviewer

1. **Review promptly** (within 24-48 hours)
2. **Be constructive** and specific in feedback
3. **Test the changes** locally if possible
4. **Approve** when satisfied or request changes

#### Review Checklist

- [ ] Code quality: readable, maintainable, follows conventions
- [ ] Tests: adequate coverage, tests pass
- [ ] Documentation: updated, clear, accurate
- [ ] Functionality: works as intended, no bugs
- [ ] Performance: no unnecessary performance degradation
- [ ] Security: no vulnerabilities introduced

### 4. Updating PR

```bash
# Make changes based on feedback
git add <files>
git commit -m "Address review feedback"

# Push updates
git push origin your-branch
```

### 5. Merging

Once approved:

1. **Squash and merge** for feature branches (preferred)
2. **Merge commit** for release branches
3. **Delete branch** after merge

---

## Tagging Strategy

### Version Format

Use **Semantic Versioning** (SemVer):

```
v<MAJOR>.<MINOR>.<PATCH>
```

- **MAJOR**: Breaking changes (v1.0.0 → v2.0.0)
- **MINOR**: New features, backwards compatible (v1.0.0 → v1.1.0)
- **PATCH**: Bug fixes, backwards compatible (v1.0.0 → v1.0.1)

### When to Tag

- **Every release** to production
- **Major milestones** in development
- **Stable versions** for reproducibility

### How to Create Tags

```bash
# Annotated tag (recommended)
git tag -a v1.0.0 -m "Release version 1.0.0 - Initial stable release"

# Push tag to remote
git push origin v1.0.0

# Or push all tags
git push origin --tags
```

### Tag Message Format

```
Release version X.Y.Z - Brief description

Major changes:
- Feature A
- Feature B
- Bug fix C

Full changelog: https://github.com/user/repo/compare/v1.0.0...v1.1.0
```

### Examples

```bash
# Initial release
v0.1.0 - "Initial implementation"

# Feature release
v0.2.0 - "Add evaluation and visualization"

# Bug fix
v0.2.1 - "Fix checkpoint loading issue"

# Major release
v1.0.0 - "First stable release"
```

### Listing Tags

```bash
# List all tags
git tag

# List tags with messages
git tag -n

# Show specific tag details
git show v1.0.0
```

---

## Merging Strategy

### Main Branch Protection

The `main` branch should be **protected**:

- Require pull request reviews
- Require status checks to pass
- Require branches to be up to date
- No direct pushes to main

### Merge Methods

#### 1. Squash and Merge (Preferred)

**Use for:** Feature branches, documentation, small fixes

**Advantages:**
- Clean, linear history
- One commit per feature
- Easy to revert
- Cleaner changelog

**How to:**
```bash
# On GitHub: Use "Squash and merge" button
# Locally:
git checkout main
git merge --squash feature/my-feature
git commit -m "Add my feature"
git push origin main
```

#### 2. Merge Commit

**Use for:** Release branches, large refactors with multiple contributors

**Advantages:**
- Preserves full history
- Shows collaboration
- Maintains context

**How to:**
```bash
git checkout main
git merge --no-ff feature/my-feature
git push origin main
```

#### 3. Rebase and Merge

**Use for:** Keeping history linear while preserving individual commits

**Advantages:**
- Linear history
- Preserves detailed commit history
- No merge commits

**How to:**
```bash
git checkout feature/my-feature
git rebase main
git checkout main
git merge --ff-only feature/my-feature
git push origin main
```

### Conflict Resolution

```bash
# Pull latest main
git checkout main
git pull origin main

# Rebase your branch
git checkout your-branch
git rebase main

# If conflicts occur:
# 1. Resolve conflicts in files
# 2. Stage resolved files
git add <resolved-files>

# 3. Continue rebase
git rebase --continue

# 4. Push (may need force push)
git push --force-with-lease origin your-branch
```

### Branch Cleanup

After merging:

```bash
# Delete local branch
git branch -d feature/my-feature

# Delete remote branch
git push origin --delete feature/my-feature

# Prune deleted remote branches
git fetch --prune
```

---

## Best Practices

### 1. Commit Often

- Commit **small, logical changes** frequently
- Don't wait until end of day
- Easier to review and revert

### 2. Write Meaningful Messages

- Explain **why**, not just what
- Future you will thank you
- Helps team understand changes

### 3. Keep Branches Short-Lived

- Merge within **days, not weeks**
- Reduces merge conflicts
- Easier to review

### 4. Review Your Own PR First

- Catch obvious mistakes
- Ensure tests pass
- Verify documentation

### 5. Use Draft PRs

- For work-in-progress
- Get early feedback
- Show progress

### 6. Keep PRs Focused

- One feature/fix per PR
- Easier to review
- Faster to merge

### 7. Update Regularly

```bash
# Pull main frequently
git checkout main
git pull origin main

# Keep feature branch updated
git checkout feature-branch
git merge main
```

### 8. Use Conventional Commits

- Enables automated changelogs
- Clear commit history
- Better tools integration

### 9. Protect Main

- Never commit directly to main
- Always use PRs
- Require reviews

### 10. Document Breaking Changes

- Clearly mark in PR
- Update CHANGELOG
- Notify team

---

## Examples

### Complete Workflow Example

```bash
# 1. Start new feature
git checkout main
git pull origin main
git checkout -b feature/awesome-feature

# 2. Make changes
# ... edit files ...
git add src/awesome.py tests/test_awesome.py
git commit -m "feat: add awesome feature

Implement awesome functionality that does X.

- Add awesome function
- Add tests for awesome
- Update documentation

Fixes #123"

# 3. Keep branch updated
git checkout main
git pull origin main
git checkout feature/awesome-feature
git rebase main

# 4. Push branch
git push -u origin feature/awesome-feature

# 5. Create PR on GitHub

# 6. Address review feedback
# ... make changes ...
git add .
git commit -m "Address review feedback

- Improve error handling
- Add edge case tests
- Fix typos"
git push origin feature/awesome-feature

# 7. After approval, merge via GitHub UI

# 8. Clean up
git checkout main
git pull origin main
git branch -d feature/awesome-feature
```

### Release Workflow Example

```bash
# 1. Prepare release branch
git checkout main
git pull origin main
git checkout -b release/v1.0.0

# 2. Update version files
# ... update VERSION, CHANGELOG, etc. ...
git add VERSION CHANGELOG.md
git commit -m "chore: bump version to 1.0.0"

# 3. Create PR for release branch
# ... create PR, get approval ...

# 4. Merge to main
# ... merge via GitHub ...

# 5. Tag release
git checkout main
git pull origin main
git tag -a v1.0.0 -m "Release version 1.0.0

Major features:
- LSTM sine wave demixer
- Comprehensive testing
- Full documentation

See CHANGELOG.md for details"

git push origin v1.0.0

# 6. Clean up
git branch -d release/v1.0.0
git push origin --delete release/v1.0.0
```

---

## Troubleshooting

### Undo Last Commit (Not Pushed)

```bash
# Keep changes, undo commit
git reset --soft HEAD~1

# Discard changes and commit
git reset --hard HEAD~1
```

### Fix Commit Message

```bash
# Amend last commit message
git commit --amend -m "New message"

# If already pushed
git push --force-with-lease
```

### Recover Deleted Branch

```bash
# Find commit SHA
git reflog

# Recreate branch
git checkout -b recovered-branch <commit-sha>
```

### Abort Merge/Rebase

```bash
# Abort merge
git merge --abort

# Abort rebase
git rebase --abort
```

---

## Tools and Resources

### Recommended Tools

- **Git**: Version control system
- **GitHub CLI** (`gh`): Command-line GitHub interface
- **GitKraken** or **SourceTree**: GUI clients
- **commitlint**: Enforce commit conventions
- **pre-commit**: Git hooks framework

### Helpful Commands

```bash
# View commit history
git log --oneline --graph --all

# Search commit messages
git log --grep="feature"

# Find who changed a line
git blame <file>

# Show file history
git log --follow <file>

# Compare branches
git diff main...feature-branch

# Check branch status
git status -sb
```

### References

- [Conventional Commits](https://www.conventionalcommits.org/)
- [Semantic Versioning](https://semver.org/)
- [Git Best Practices](https://git-scm.com/book/en/v2)
- [GitHub Flow](https://guides.github.com/introduction/flow/)

---

## Summary

### Quick Reference

| Action | Command |
|--------|---------|
| Create branch | `git checkout -b type/description` |
| Commit | `git commit -m "type: subject"` |
| Push branch | `git push -u origin branch-name` |
| Update branch | `git rebase main` |
| Create tag | `git tag -a v1.0.0 -m "message"` |
| Delete branch | `git branch -d branch-name` |

### Checklist for PRs

- [ ] Branch name follows convention
- [ ] Commits are atomic and well-messaged
- [ ] Tests pass locally
- [ ] Documentation updated
- [ ] PR description is complete
- [ ] Changes reviewed by self
- [ ] Ready for team review

---

**Last Updated:** 2024
**Version:** 1.0
**Maintainer:** Project Team
