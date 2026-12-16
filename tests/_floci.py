"""A Floci S3 emulator for the object storage tests.

Object storage is not a filesystem: writes go over HTTP, large files become
multipart uploads, a "directory" is a key prefix, and the commit that makes a
write visible has to cross a network. A local test passing says little about
any of that, so ``tests/test_object_storage.py`` runs against a real S3 wire
protocol instead. Floci speaks it, accepts any credentials, and Lance's
``object_store`` backend talks to it exactly as it would to AWS.

The container is started by testcontainers, so the tests need nothing running
beforehand -- only a reachable Docker (or Podman) daemon. Without one they
skip, unless ``LANCEDB_RAY_REQUIRE_S3=1`` is set: CI sets it, so a runner that
lost its daemon fails the job instead of quietly passing with nothing tested.
"""

from __future__ import annotations

import contextlib
import os
import urllib.error
import urllib.request
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import pytest

#: Pinned so a Floci release cannot change what the suite tests against
#: between two runs of the same commit. examples/object_storage pins the same.
FLOCI_IMAGE = "floci/floci:2.7.0"

#: One bucket per session; every test writes under its own prefix inside it.
BUCKET = "lancedb-ray-test"

#: Set to 1 to turn "no Docker daemon" from a skip into a failure.
REQUIRE_ENV = "LANCEDB_RAY_REQUIRE_S3"

#: Floci accepts any non-empty credentials; these are its documented defaults.
_ACCESS_KEY = "test"
_SECRET_KEY = "test"
_REGION = "us-east-1"


@dataclass(frozen=True)
class S3Location:
    """Where one test's database lives, and the options needed to reach it."""

    uri: str
    storage_options: dict[str, str]


def storage_options(endpoint: str) -> dict[str, str]:
    """Options for Lance's object_store backend against the emulator.

    ``allow_http`` because the emulator speaks plain HTTP. Path-style
    addressing because virtual-hosted style would need ``<bucket>.localhost``
    to resolve. The same set ``examples/object_storage/verify_s3.py`` uses.
    """
    return {
        "aws_access_key_id": _ACCESS_KEY,
        "aws_secret_access_key": _SECRET_KEY,
        "aws_region": _REGION,
        "aws_endpoint": endpoint,
        "allow_http": "true",
        "aws_virtual_hosted_style_request": "false",
    }


def ensure_bucket(endpoint: str, bucket: str) -> None:
    """Create ``bucket`` unless it exists.

    Lance's object store never creates a bucket, and writing into a missing one
    fails deep in the S3 client with ``NoSuchBucket``. The emulator accepts
    unsigned requests, so a plain PUT does it without pulling in boto3.
    """
    url = f"{endpoint.rstrip('/')}/{bucket}"
    try:
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD")):
            return
    except urllib.error.HTTPError as error:
        if error.code != 404:
            raise
    with urllib.request.urlopen(urllib.request.Request(url, method="PUT")):
        return


@contextmanager
def floci_endpoint() -> Iterator[str]:
    """Start the emulator for the duration of the block and yield its endpoint.

    Skips the calling test when no container runtime is reachable, unless
    :data:`REQUIRE_ENV` says the run must not skip.
    """
    from floci import FlociContainer

    container: Any = None
    try:
        # Constructing the container already connects to the daemon, so it
        # belongs inside the try as much as starting it does.
        container = FlociContainer(image=FLOCI_IMAGE)
        container.start()
    except Exception as error:  # noqa: BLE001 - docker-py raises a dozen types
        if container is not None:
            # start() can fail after the container exists (a readiness wait
            # timing out). Nothing else reaps it when Ryuk is disabled, as
            # CONTRIBUTING.md suggests for rootless Podman.
            with contextlib.suppress(Exception):
                container.stop()
        message = (
            f"could not start {FLOCI_IMAGE} ({type(error).__name__}: {error}). "
            "The object storage tests need a running Docker or Podman daemon."
        )
        if os.environ.get(REQUIRE_ENV) == "1":
            pytest.fail(f"{message} {REQUIRE_ENV}=1, so this is a failure.")
        pytest.skip(message)

    try:
        endpoint = container.get_endpoint()
        ensure_bucket(endpoint, BUCKET)
        yield endpoint
    finally:
        container.stop()


def new_location(endpoint: str) -> S3Location:
    """A fresh, empty database under a unique prefix in the shared bucket."""
    return S3Location(
        uri=f"s3://{BUCKET}/{uuid.uuid4().hex[:12]}",
        storage_options=storage_options(endpoint),
    )
