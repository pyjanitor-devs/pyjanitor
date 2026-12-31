# How to Get Started Developing pyjanitor

This guide walks you through setting up a development environment
for `pyjanitor` and making your first contribution.

## Prerequisites

Before you begin, ensure you have:

- Git installed and configured
- A GitHub account
- [Pixi](https://pixi.sh) installed for dependency management

## Step 1: Fork and Clone the Repository

Fork the [`pyjanitor` repository][repo] on GitHub, then clone your fork locally:

[repo]: https://github.com/pyjanitor-devs/pyjanitor

```bash
git clone git@github.com:<your_github_username>/pyjanitor.git
cd pyjanitor
```

The `upstream` remote is set up in
[Keeping your branch current](#keeping-your-branch-current),
together with the recipes for keeping your branches up to date.

## Step 2: Set Up the Development Environment

Install the pixi environment and set up the project:

```bash
# Install pixi environment (this installs all dependencies)
pixi install

# Install pyjanitor in development mode and set up pre-commit hooks
pixi run start
```

The `start` command installs `pyjanitor` in editable mode
and configures pre-commit hooks
that will automatically check your code before commits.

## Step 3: Verify Your Setup

Run the test suite to ensure everything is working:

```bash
# Run all tests
pixi run test

# Or run only fast tests (excludes slow "turtle" tests)
pixi run pytest -m "not turtle"
```

If all tests pass, your environment is ready for development.

!!! note "Optional Dependencies"

    When you run tests locally,
    tests in `chemistry.py`, `biology.py`, and `spark.py`
    are automatically skipped if you don't have
    the optional dependencies (e.g., `rdkit`, `pyspark`) installed.
    These will still run in CI where all dependencies are available.

## Step 4: Plan Your Contribution

Before writing code, discuss your planned changes on the [GitHub issue tracker][issuetracker].
This helps:

- Ensure your idea aligns with the project's direction
- Avoid duplicate work
- Get feedback early
- Track who is working on what

[issuetracker]: https://github.com/pyjanitor-devs/pyjanitor

## Step 5: Create a Feature Branch

Create a new branch from an up-to-date `upstream/dev`.
See [Keeping your branch current](#keeping-your-branch-current)
for the recipes that keep your branches up to date.
The first command adds the `upstream` remote if this clone has none yet.
`--no-track` leaves the branch untracked,
so later pushes name your fork (`origin`) explicitly.

```bash
git remote get-url upstream >/dev/null 2>&1 || \
  git remote add upstream https://github.com/pyjanitor-devs/pyjanitor.git
git fetch upstream
git checkout --no-track -b <name-of-your-bugfix-or-feature> upstream/dev
```

Use a descriptive branch name that indicates what you're working on
(e.g., `fix-clean-names-underscore`, `add-new-function`).

## Step 6: Make Your Changes

As you write code, keep these guidelines in mind:

### Code Standards

- Follow existing code patterns and style
- Write clear, readable code
- Add docstrings following the
  [Google style](https://sphinxcontrib-napoleon.readthedocs.io/en/latest/example_google.html)
- Use the docstring sections:
  **Examples**, **Args**, **Raises**, **Returns**, **Yields**
  (in that order when applicable)

### Commit Practices

- **Commit early and often**: Make frequent, smaller commits with clear messages
- **Stay updated**: Rebase your branch onto `upstream/dev` before you push.
  See [Keeping your branch current](#keeping-your-branch-current).

### Write Tests

Every feature or bugfix needs tests. Tests should:

- Run quickly (ideally under 2 seconds)
- Use `@settings(max_examples=10, timeout=None)` when using Hypothesis
- Be placed in the `tests/` directory mirroring the source structure

### Working with Marimo Notebooks

Notebooks are in Marimo format (`.py` files). To edit them:

```bash
# Navigate to the notebooks directory
cd examples/notebooks

# Edit a notebook (replace notebook_name.py with the actual filename)
uvx marimo edit --watch notebook_name.py
```

You must be in the `examples/notebooks` directory
when running the `marimo edit` command.

## Step 7: Check Your Code

Before committing, verify your code passes all checks:

```bash
# Run tests
pixi run test

# Or run fast tests only
pixi run pytest -m "not turtle"

# Check code style and formatting
pixi run lint
```

Pre-commit hooks will automatically run when you commit,
but you can also run them manually:

```bash
pixi run lint
```

!!! info "Pre-commit Hooks"

    Pre-commit hooks check code style automatically before commits.
    They do **not** run your tests locally.
    All tests are run in CI on GitHub Actions before your pull request is accepted.

## Step 8: Commit and Push Your Changes

Once your code is ready, commit and push:

```bash
git add .
git commit -m "Your detailed description of your changes"
git push origin <name-of-your-bugfix-or-feature>
```

If pre-commit hooks fail, fix the issues they report before committing.

## Step 9: Submit a Pull Request

1. Go to the [pyjanitor repository][repo] on GitHub
2. Click "New Pull Request"
3. Select your branch and set the target branch to **`dev`** (not `main` or `master`)
4. Fill out the pull request template with details about your changes
5. Submit the pull request
6. Add a line to `CHANGELOG.md` under `## [Unreleased]`, in the form
   `-   [TAG] Description. - PR #123 @your-username`, once you know the PR
   number. Every pull request needs an entry, including documentation-only
   changes, and reviewers check for it.

## Step 10: Address Review Feedback

GitHub Actions will automatically run:

- Code style checks
- Docstring coverage
- Test coverage
- Documentation discovery
- All tests across Python 3.11, 3.12, and 3.13

If any checks fail, review the logs and fix the issues.
Maintainers may also request changes during code review.
Update your branch and push new commits to address feedback.
If the feedback builds on changes that have landed on `dev` since
you branched off, rebase first — see
[Keeping your branch current](#keeping-your-branch-current).

## Keeping your branch current

Keep your branches based on the latest `upstream/dev` while you work.

`origin` is your fork.
`upstream` is the pyjanitor repository.
The default branch is `dev`.
Keep local `dev` as a fast-forward of `upstream/dev`.
Pull requests are typically squash-merged into `dev`.

If this clone has no `upstream` remote yet, add it once.
The guard makes this safe on both new and older clones:

```bash
git remote get-url upstream >/dev/null 2>&1 || \
  git remote add upstream https://github.com/pyjanitor-devs/pyjanitor.git
```

Fast-forward `dev` to `upstream/dev`.
Commit or stash uncommitted work before `git checkout dev`.
A checkout from a dirty feature branch stops when those changes
would be overwritten.

```bash
git checkout dev
git fetch upstream
git merge --ff-only upstream/dev
git push origin dev
```

If `git merge --ff-only upstream/dev` fails,
local `dev` has commits that are not on `upstream/dev`.
Commit or stash uncommitted work first.
`git reset --hard` then discards that uncommitted work
and the commits that exist only on local `dev`:

```bash
git checkout dev &&
  git fetch upstream &&
  git reset --hard upstream/dev &&
  git push origin dev
```

If `git push origin dev` is rejected,
`origin/dev` has commits that are not on `upstream/dev`.
Local `dev` should already match `upstream/dev`.
Update the fork with:

```bash
git push --force-with-lease origin dev
```

Rebase a feature branch onto `upstream/dev`, then force-push it with lease:

```bash
git checkout <name-of-your-bugfix-or-feature>
git fetch upstream
git rebase upstream/dev
git push --force-with-lease origin <name-of-your-bugfix-or-feature>
```

The first push, before that branch exists on your fork, is in Step 8.

If the rebase stops on a conflict,
fix the marked files, stage them with `git add`,
and run `git rebase --continue`.
`git rebase --abort` restores the branch.
GitHub's [guide to syncing a fork][syncing-a-fork] covers this workflow.

[syncing-a-fork]: https://docs.github.com/en/pull-requests/collaborating-with-pull-requests/proposing-changes-to-your-work-with-pull-requests/syncing-a-fork

`git push --force-with-lease` compares against your local
`origin/<branch>` remote-tracking ref.
An IDE or a background fetch can refresh that ref without you noticing,
which silently defeats the lease:
the push then overwrites work on the fork you meant to protect.
Run `git fetch origin` yourself and push right after.
The explicit form
`git push --force-with-lease=<branch>:<sha> origin <branch>`
checks the SHA you intend, so a background fetch cannot refresh it first.

GitHub's **Sync fork** button updates the fork's `dev` branch on GitHub
from `upstream/dev`.
Then run `git fetch origin` and `git rebase origin/dev`.
If the two branches differ, `upstream/dev` is the source of truth:
use the button's discard option, or the reset recipe above.

## Common Development Tasks

All development tasks are available as pixi commands:

- `pixi run start` - Set up development environment
  (install package and pre-commit hooks)
- `pixi run test` - Run the test suite
- `pixi run lint` - Run linting checks
- `pixi run format` - Format code
- `pixi run docs` - Build documentation
- `pixi run serve-docs` - Serve documentation locally
- `pixi run check` - Run all checks (tests, docs, linting, formatting)

## Tips

### Running Specific Tests

Run a subset of tests:

```bash
# Run tests for a specific module
pixi run pytest tests/functions/test_clean_names.py

# Run a specific test
pixi run pytest tests/functions/test_clean_names.py::test_clean_names_basic
```

### Viewing Documentation Locally

Preview documentation while developing:

```bash
pixi run serve-docs
```

This starts a local server (usually at `http://127.0.0.1:8000`)
where you can view the documentation.

## Code Compatibility

`pyjanitor` supports Python 3.11, 3.12, and 3.13.
All contributed code must maintain compatibility with these versions.
Tests run automatically across all supported Python versions in CI.

## Troubleshooting

### TLS Certificate Errors Behind a Firewall

If you're behind a corporate firewall or proxy that performs TLS inspection,
you may encounter certificate errors like:

```text
Error:   × failed to solve requirements of environment 'tests' for platform 'linux-64'
  ├─▶ Request failed after 3 retries
  ├─▶ error sending request for url (https://prefix.dev/...)
  ├─▶ client error (Connect)
  ╰─▶ invalid peer certificate: UnknownIssuer
```

To work around this, use the `--tls-no-verify` flag when adding packages:

```bash
pixi add --pypi <package-name> --tls-no-verify
```

Alternatively, you can configure pixi globally to skip TLS verification
by setting the environment variable:

```bash
export PIXI_TLS_NO_VERIFY=true
pixi install
```

**Note:** Disabling TLS verification reduces security.
Only use this workaround in trusted network environments
where you understand the implications.

## Getting Help

If you encounter issues or have questions:

- Check existing [GitHub issues](https://github.com/pyjanitor-devs/pyjanitor/issues)
- Ask questions in your pull request
- Reach out to maintainers on GitHub

We're here to help make your contribution experience smooth and educational!

## Contributor Recognition

pyjanitor uses the [all-contributors][ac] specification to recognize everyone
who contributes, not just those who write code. The contributors table in
[`README.md`][readme] is generated from
[`.all-contributorsrc`][rc].

[readme]: https://github.com/pyjanitor-devs/pyjanitor/blob/dev/README.md
[rc]: https://github.com/pyjanitor-devs/pyjanitor/blob/dev/.all-contributorsrc
[ac]: https://github.com/all-contributors/all-contributors

### For contributors

You do **not** need to add yourself anywhere. Commit authors are recognized
automatically by the `update-contributors` GitHub Actions workflow, which
runs weekly and on demand. Your first merged pull request will add you to
the contributors table on the next run.

### For maintainers

To credit a contribution that the workflow does not detect automatically
(for example: reviews, design, ideas, answering questions, or filing bug
reports), edit `.all-contributorsrc` and regenerate the table:

```bash
# Add the contributor's login and contribution type(s) to .all-contributorsrc,
# then regenerate the README table:
npx all-contributors-cli@latest generate
```

The list of contribution types and their emoji is defined by the
[all-contributors specification][ac-key]
(for example: `code`, `doc`, `bug`, `review`, `ideas`, `question`).

[ac-key]: https://github.com/all-contributors/all-contributors/blob/master/README.md#emoji-key

You can also trigger the workflow manually from the
**Actions → Update contributors → Run workflow** page to pick up new commit
authors immediately. To additionally credit issue authors with the `bug`
type, set `INCLUDE_ISSUES` to `1` in the workflow file before running.
