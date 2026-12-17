# Contributing

## Setup

```bash
uv venv --python 3.12
uv pip install -e ".[dev]"
```

## Workflow

```bash
make test    # pytest with branch coverage (gate: 95%)
make lint    # ruff check + format check + mypy (strict)
make fix     # auto-fix and format
```

All three must pass before a PR merges. CI runs the suite on Python 3.12 twice:
once against the newest Ray, and once (`test-ray-floor`) against the oldest Ray
`pyproject.toml` allows. Code that only works on a newer Ray has to either keep
the floor passing or raise the floor on purpose, with the reason in the
comment beside it.

## Testing against both backends

Most read/write tests use the `backend` fixture, which is parametrized over the local
backend and a fake LanceDB Cloud/Enterprise backend. The fake (`tests/_fakes.py`) wraps a
real local database but narrows it to the remote API surface, including its restrictions
(`to_arrow`/`to_lance` raise, `optimize` is a no-op). Every query genuinely executes, so
the sharding and batching logic is tested against real results.

The fake is installed on Ray workers too, via `runtime_env.worker_process_setup_hook`, so
`db://` tests exercise real distributed execution rather than driver-only code paths.

When you add a code path that differs between backends, add the test to the parametrized
suite rather than writing two versions of it.

## Object storage tests

`tests/test_object_storage.py` runs against S3. A session fixture
(`tests/_floci.py`) starts the [Floci](https://floci.io/) emulator
with testcontainers, at the image tag pinned in `FLOCI_IMAGE`, creates a bucket,
and gives each test its own prefix.

```bash
make test-s3    # only these, and fail rather than skip without a container runtime
```

`make test` includes them, and they skip when no Docker daemon is reachable.
`LANCEDB_RAY_REQUIRE_S3=1` turns that skip into a failure; `make test-s3` and the
`test-object-storage` CI job set it, so a broken runtime cannot pass as green.
The other CI jobs run `-m "not object_storage"`, so the container starts in one
job only.

Podman works through its Docker-compatible socket. On macOS, `podman machine`
with `podman-mac-helper` installed links it at `/var/run/docker.sock`; otherwise
point testcontainers at it:

```bash
export DOCKER_HOST="unix://$(podman machine inspect --format '{{.ConnectionInfo.PodmanSocket.Path}}')"
```

Under rootless Podman, testcontainers' Ryuk cleanup container may fail to start;
`TESTCONTAINERS_RYUK_DISABLED=true` skips it, and the fixture stops the emulator
itself at the end of the session.

## Live Enterprise tests

`tests/test_enterprise_live.py` mirrors the fake-backed assertions against a real service,
which is how the fake gets validated. They skip unless credentials are present:

```bash
LANCEDB_URI=db://your-db LANCEDB_API_KEY=... pytest -m enterprise
```

These create uniquely-named tables and drop them afterwards.

## Commit messages

Commits on `main` drive the version number, so they follow
[Conventional Commits](https://www.conventionalcommits.org/):

```
fix: match HTTP status codes as whole numbers
feat: expose a batch_size knob on the local read path
feat!: drop the deprecated positional uri argument
```

`fix:` produces a patch release, `feat:` a minor one, and a `!` or a
`BREAKING CHANGE:` footer marks a breaking change. `test:`, `style:`, `ci:`,
`build:` and `chore:` are kept out of the changelog and never cut a release on
their own. Choose the type by what ships: a scope does not soften it, so
`feat(examples):` still cuts a minor release of the library — use `docs:` for
examples and `chore:`/`test:` for benchmarks and tooling. PRs are squash-merged,
so it is the **PR title** that has to be conventional.

Do not edit `version` in `pyproject.toml` or `CHANGELOG.md`; release-please owns
both. [RELEASING.md](RELEASING.md) has the full process.

## Guidelines

- New public arguments need a docstring entry and a test.
- Prefer adding to `_plan.py` for anything that can be expressed as pure arithmetic —
  it is far cheaper to test exhaustively there than through Ray.
- Keep secrets out of `LanceDBConnectionSpec` reprs and log lines.
