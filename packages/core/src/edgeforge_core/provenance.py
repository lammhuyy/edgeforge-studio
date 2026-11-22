"""Provenance models, toolchain lock loading, and stage manifest utilities."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

SAFE_ID_PATTERN = r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$"
SHA256_PATTERN = r"^[a-f0-9]{64}$"
SEMVER_PATTERN = r"^[0-9]+\.[0-9]+\.[0-9]+$"
GIT_SHA_PATTERN = r"^[a-f0-9]{7,40}$"

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TOOLCHAIN_LOCK_PATH = PACKAGE_ROOT / "toolchain.lock"

StageName = Literal[
    "source_to_onnx",
    "onnx_to_tflite_fp32",
    "convert",
    "quantize",
    "evaluate",
    "profile",
    "export",
    "pipeline",
    "bench_import",
    "report",
]


class EnvironmentLockSpec(BaseModel):
    """Pinned runtime specification for an isolated Python environment."""

    model_config = ConfigDict(extra="forbid")

    python_version: str = Field(min_length=1)
    packages: dict[str, str] = Field(min_length=1)


class ToolchainLock(BaseModel):
    """Pinned versions across core, torch-export, and tf-convert environments."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = Field(pattern=SEMVER_PATTERN)
    environments: dict[Literal["core", "torch-export", "tf-convert"], EnvironmentLockSpec]

    @model_validator(mode="after")
    def _require_all_three_envs(self) -> ToolchainLock:
        required = {"core", "torch-export", "tf-convert"}
        missing = sorted(required - set(self.environments.keys()))
        if missing:
            raise ValueError(f"toolchain.lock missing required environments: {', '.join(missing)}")
        return self


class ArtifactDigest(BaseModel):
    """Content digest metadata for a stage input or output artifact."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    path_rel: str = Field(min_length=1)
    sha256: str = Field(pattern=SHA256_PATTERN)
    size_bytes: int = Field(ge=0)


class GitProvenance(BaseModel):
    """Git repository state captured for a stage run."""

    model_config = ConfigDict(extra="forbid")

    commit_sha: str = Field(pattern=GIT_SHA_PATTERN)
    dirty: bool


class RerunComparison(BaseModel):
    """Comparison of output artifact SHA-256 digests against a prior run."""

    model_config = ConfigDict(extra="forbid")

    reference_run_id: str = Field(pattern=SAFE_ID_PATTERN)
    output_hashes_matched: bool
    mismatched_files: list[str]

    @model_validator(mode="after")
    def _validate_mismatch_consistency(self) -> RerunComparison:
        for item in self.mismatched_files:
            if not item:
                raise ValueError("mismatched_files entries must be non-empty strings")
        if self.output_hashes_matched and self.mismatched_files:
            raise ValueError("mismatched_files must be empty when output_hashes_matched is True")
        if not self.output_hashes_matched and not self.mismatched_files:
            raise ValueError(
                "mismatched_files must be non-empty when output_hashes_matched is False"
            )
        return self


class ParityReport(BaseModel):
    """16-sample numerical parity verification record across a conversion boundary."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = Field(default="1.0.0", pattern=SEMVER_PATTERN)
    boundary: Literal["source_vs_onnx", "onnx_vs_tflite_fp32"]
    seed: int = Field(ge=0)
    sample_count: int = Field(default=16, ge=16, le=16)
    layout_compared: Literal["NHWC", "NCHW", "LOGITS"]
    max_abs_diff: float = Field(ge=0.0, allow_inf_nan=False)
    mean_abs_diff: float = Field(ge=0.0, allow_inf_nan=False)
    threshold_atol: float = Field(gt=0.0, allow_inf_nan=False)
    all_finite: bool
    passed: bool
    failing_sample_indices: list[int]

    @model_validator(mode="after")
    def _validate_parity_invariants(self) -> ParityReport:
        if len(set(self.failing_sample_indices)) != len(self.failing_sample_indices):
            raise ValueError("failing_sample_indices entries must be unique")
        for idx in self.failing_sample_indices:
            if idx < 0 or idx >= self.sample_count:
                raise ValueError(
                    f"failing_sample_indices entry {idx} must be in 0..{self.sample_count - 1}"
                )
        expected_passed = (
            self.all_finite
            and self.max_abs_diff <= self.threshold_atol
            and len(self.failing_sample_indices) == 0
        )
        if self.passed != expected_passed:
            raise ValueError(
                f"ParityReport.passed ({self.passed}) is inconsistent with parity metrics "
                f"(expected {expected_passed})"
            )
        return self


class RunStageManifest(BaseModel):
    """Stage provenance manifest conforming to contracts/run-record/schemas/manifest.schema.json."""

    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    schema_version: str = Field(default="1.1.0", pattern=SEMVER_PATTERN)
    model_id: str = Field(pattern=SAFE_ID_PATTERN)
    run_id: str = Field(pattern=SAFE_ID_PATTERN)
    stage: StageName
    inputs: list[ArtifactDigest] = Field(min_length=1)
    outputs: list[ArtifactDigest]
    tool_versions: dict[str, str] = Field(min_length=1)
    parameters: dict[str, Any]
    seed: int = Field(ge=0)
    git: GitProvenance
    timestamp_utc: str = Field(min_length=1)
    duration_sec: float = Field(ge=0.0)
    rerun_comparison: RerunComparison | None = None


def utc_now_iso() -> str:
    """Return current UTC timestamp formatted as RFC 3339 / ISO-8601 Z."""
    return datetime.now(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")


def generate_run_id() -> str:
    """Generate a unique safe run identifier."""
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    suffix = uuid.uuid4().hex[:6]
    return f"run_{stamp}_{suffix}"


def load_toolchain_lock(path: Path | None = None) -> ToolchainLock:
    """Load and validate toolchain.lock."""
    lock_path = path or DEFAULT_TOOLCHAIN_LOCK_PATH
    payload = json.loads(lock_path.read_text(encoding="utf-8"))
    return ToolchainLock.model_validate(payload)


def _find_git_root(start: Path) -> Path | None:
    cur = start.resolve()
    while True:
        if (cur / ".git").exists():
            return cur
        if cur.parent == cur:
            return None
        cur = cur.parent


def detect_git_provenance(cwd: Path | None = None) -> GitProvenance:
    """Detect current git commit SHA and dirty state, falling back cleanly if unavailable."""
    search_dir = (cwd or PACKAGE_ROOT).resolve()
    git_root = _find_git_root(search_dir) or search_dir
    env = dict(os.environ)
    env["GIT_DISCOVERY_ACROSS_FILESYSTEM"] = "1"
    git_exe = shutil.which("git")
    if git_exe:
        try:
            sha_res = subprocess.run(  # noqa: S603 - explicit git executable + arg list
                [git_exe, "-C", str(git_root), "rev-parse", "HEAD"],
                shell=False,
                capture_output=True,
                text=True,
                env=env,
                check=False,
            )
            if sha_res.returncode == 0:
                commit_sha = sha_res.stdout.strip().lower()
                if len(commit_sha) >= 7:
                    status_res = subprocess.run(  # noqa: S603 - explicit git executable + arg list
                        [git_exe, "-C", str(git_root), "status", "--porcelain"],
                        shell=False,
                        capture_output=True,
                        text=True,
                        env=env,
                        check=False,
                    )
                    dirty = bool(status_res.stdout.strip()) if status_res.returncode == 0 else True
                    return GitProvenance(commit_sha=commit_sha, dirty=dirty)
        except OSError:
            pass
    fallback_sha = hashlib.sha256(str(search_dir).encode("utf-8")).hexdigest()[:40]
    return GitProvenance(commit_sha=fallback_sha, dirty=True)


def compute_rerun_comparison(
    current_outputs: list[ArtifactDigest],
    prior_manifest_path: Path | None,
) -> RerunComparison | None:
    """Compare current stage outputs against a prior run's stage manifest."""
    if prior_manifest_path is None or not prior_manifest_path.is_file():
        return None
    prior_data = json.loads(prior_manifest_path.read_text(encoding="utf-8"))
    prior = RunStageManifest.model_validate(prior_data)
    prior_by_name = {item.name: item.sha256 for item in prior.outputs}
    current_by_name = {item.name: item.sha256 for item in current_outputs}

    mismatched: list[str] = []
    for name in sorted(set(prior_by_name) | set(current_by_name)):
        if prior_by_name.get(name) != current_by_name.get(name):
            mismatched.append(name)

    return RerunComparison(
        reference_run_id=prior.run_id,
        output_hashes_matched=len(mismatched) == 0,
        mismatched_files=mismatched,
    )
