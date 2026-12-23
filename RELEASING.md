# Releasing

`agent-harness-adk` on [PyPI](https://pypi.org/project/agent-harness-adk/) and on
[crates.io](https://crates.io/crates/agent-harness-adk), imported as
`agent_harness` in both. They always carry the same version.

A release is a version bump that reaches `main`. The pipeline tests, scans,
audits and builds both packages, then publishes whichever registry does not
have the version yet, and cuts the tag and the GitHub Release. A merge that does
not change the version publishes nothing.

---

## One-time setup

### 1. Check Actions permissions

**Settings → Actions → General → Workflow permissions** must allow
`GITHUB_TOKEN` to write contents, or the GitHub Release step cannot create the
release. "Read and write permissions" is the simple setting; the workflow itself
only requests `contents: write` on that one job.

### 2. The two environments

- `pypi` uses Trusted Publishing (no token) and asks a reviewer to approve.
- `rust` holds the secret `CARGO_REGISTRY_TOKEN`: a crates.io token that may
  publish new crates and updates. The crate goes out after PyPI, so approving
  `pypi` releases both.

---

## Cutting a release

1. **Update the version** in `pyproject.toml`, `src/agent_harness/__init__.py`,
   `src/agent_harness_rs/Cargo.toml` and `CITATION.cff`. The pipeline fails if the
   first three differ.

2. **Add the section to `CHANGELOG.md`** under a `## [0.1.0] — YYYY-MM-DD`
   heading. The workflow lifts exactly that section into the GitHub Release
   notes, so write it for the reader.

3. **Refresh the lockfile and check it locally**:

   ```bash
   uv lock
   uv run python scripts/build_llms_txt.py
   (cd src/agent_harness_rs && cargo test && cargo package --allow-dirty)
   uv sync --extra dev
   uv run pytest -q
   uv run ruff check src tests examples
   uv build && uvx twine check --strict dist/*
   ```

4. **Merge it into `main`.** This is the step that publishes.

5. **Watch it**: <https://github.com/MuhammadHusnainAli/agent-harness-adk/actions>.
   Approve the `pypi` environment when it asks. If a publish job fails, re-run
   the failed jobs: a registry that already has the version is skipped.

6. **Verify** the published package installs from a clean environment:

   ```bash
   uv run --isolated --no-project --with agent-harness-adk python -c \
     "import agent_harness; print(agent_harness.__version__)"
   ```

---

## Publishing by hand

If you would rather not use Trusted Publishing, or need to push a release from
your machine:

```bash
uv build
uvx twine check --strict dist/*

# Test it on TestPyPI first (a separate account and token):
uv publish --publish-url https://test.pypi.org/legacy/ --token pypi-<test-token>

# Then the real thing:
uv publish --token pypi-<token>
```

Create the token at <https://pypi.org/manage/account/token/>. Scope it to this
project once the project exists; the first upload needs an account-wide token.

To use a token from CI instead of OIDC, replace the `publish` job's publish step
with:

```yaml
      - uses: pypa/gh-action-pypi-publish@release/v1
        with:
          password: ${{ secrets.PYPI_API_TOKEN }}
```

and drop the `permissions: id-token: write` block.

---

## If something goes wrong

**A version number on PyPI can never be reused**, even after deleting the
release. If a bad `0.1.0` is published, yank it
(**Manage project → Releases → Yank**) and ship `0.1.1`. Yanking hides it from
new installs while leaving existing pins working.

crates.io is the same: a version is there for good, and `cargo yank` hides it.
