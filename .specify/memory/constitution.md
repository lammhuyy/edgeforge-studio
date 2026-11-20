<!--
Sync Impact Report (temporary review note; remove before committing)
- Version change: unratified template -> 1.0.0 (initial ratification)
- Modified principles:
  - [PRINCIPLE_1_NAME] -> I. Contract-First Interfaces
  - [PRINCIPLE_2_NAME] -> II. Honesty & Claim Discipline
  - [PRINCIPLE_3_NAME] -> III. Core Independence
  - [PRINCIPLE_4_NAME] -> IV. Reproducibility & Provenance
  - [PRINCIPLE_5_NAME] -> V. File & Schema Boundaries Only
  - [PRINCIPLE_6_NAME] -> VI. Deliberate Licensing & Repository Hygiene
  - [PRINCIPLE_7_NAME] -> VII. Mandatory Testing, Conventional Commits & CI Discipline
  - [PRINCIPLE_8_NAME] -> VIII. Scope Discipline & Protected Core
  - [PRINCIPLE_9_NAME] -> IX. Security Baseline
- Added sections:
  - System Scope & Topology (populated from [SECTION_2_NAME])
  - Verification & Review Gates (populated from [SECTION_3_NAME])
- Removed sections: None
- Follow-up TODOs: None (all placeholders resolved)
-->

# EdgeForge Studio Constitution

## Core Principles

### I. Contract-First Interfaces

- No component MUST change any cross-component interface without first modifying `contracts/` in its own dedicated commit before implementation changes land.
- Every contract in `contracts/` MUST declare exactly one owning component and an explicit `schema_version`.
- All changes within the same major version of `schema_version` MUST be strictly additive and backward-compatible; breaking changes MUST increment the major version.
- **Rationale**: Single-owner, versioned schemas decouple Python, TypeScript, and edge runtimes and prevent silent interface drift.
- **Verification**: PR review verifies standalone `contracts/` commits precede implementation commits; CI runs schema linting and backward-compatibility checks on `contracts/` alongside producer and consumer contract tests.

### II. Honesty & Claim Discipline

- Every analytical or static approximation (including MCU Flash, peak SRAM/tensor arena, and latency projections) MUST be explicitly labeled `"estimate"`.
- No benchmark or accuracy number MUST appear in documentation (`README.md`, reports, or UI fixtures) without citing both the exact script and the raw JSON artifact that produced it.
- Any metric produced from a fallback or synthetic dataset MUST be explicitly labeled as fallback-derived wherever reported or rendered.
- All MCU memory and operator-compatibility claims MUST state that they are static-analysis-only, because no physical MCU board exists in the project topology.
- Documentation, CLI output, and UI MUST NOT claim GPU acceleration for TFLite evaluation (TFLite evaluation runs on CPU).
- Documentation, naming, and outputs MUST NOT claim affiliation with, endorsement by, or feature parity with any MCU vendor product.
- **Rationale**: Portfolio credibility rests on auditable measurements and transparent limitations rather than inflated claims.
- **Verification**: CI checks static profiler outputs for `"estimate"` tags and schema-backed provenance fields; PR/doc reviews verify script + raw JSON references, fallback dataset labels, and absence of prohibited hardware or vendor claims.

### III. Core Independence

- The entire host pipeline—loading a curated zoo model, converting `Source → ONNX → TFLite`, quantizing (`FP32`, `FP16`, `INT8` dynamic, `INT8` full-integer), evaluating accuracy loss, statically profiling MCU Flash/peak SRAM and TFLite Micro/CMSIS-NN operator compatibility, and exporting firmware artifacts (`.tflite`, C array header, metadata JSON)—MUST run end-to-end from the `edgeforge_core` CLI with no running server (`edgeforge_api` or `web`).
- A reviewer MUST be able to execute the core pipeline from a single documented command and obtain reproducible artifacts locally.
- **Rationale**: Decoupling core execution from web and API servers guarantees headless reproducibility, clean testing, and frictionless reviewer evaluation.
- **Verification**: CI executes an end-to-end headless CLI pipeline run with no API or web process running and asserts that all expected report and firmware artifacts are emitted.

### IV. Reproducibility & Provenance

- Every pipeline and benchmark run MUST emit a provenance record containing: SHA-256 hashes of all inputs, tool and runtime versions, run parameters, RNG seed, git commit SHA (and dirty flag), UTC ISO-8601 timestamp, and wall-clock duration.
- Identical inputs and RNG seed on the same toolchain MUST produce identical evaluation metrics.
- Bit-identical `.tflite` binary output is NOT required across runs, but every run record MUST capture output artifact SHA-256 hashes and explicitly state whether file hashes matched when compared against a reference run.
- **Rationale**: Complete provenance makes every reported metric auditable, repeatable, and traceable to exact inputs and code.
- **Verification**: Contract/schema tests assert every required provenance field is populated on every run, and a repeatability test runs the same input and seed twice to verify identical metrics and recorded hash-match status.

### V. File & Schema Boundaries Only

- Cross-component boundaries across `edgeforge_core`, `edgeforge_api`, `web`, and `edgeforge_edge` MUST exchange only documented files and `contracts/` schemas.
- Components MUST NOT import another component's internal modules; `edgeforge_api` MAY call only the documented public interface of `edgeforge_core`, and `edgeforge_edge` MUST NEVER import `edgeforge_core`.
- **Rationale**: Enforcing schema-and-file boundaries keeps the Raspberry Pi 5 package lightweight and prevents hidden cross-package coupling.
- **Verification**: CI runs static import-boundary checks rejecting forbidden cross-component imports, and tests `edgeforge_edge` in an isolated environment where `edgeforge_core` is not installed.

### VI. Deliberate Licensing & Repository Hygiene

- Ultralytics YOLOv8 is licensed under `AGPL-3.0`: this MUST be stated prominently in `README.md`, its licensing implications MUST be documented in `LIMITATIONS.md`, and YOLOv8 weights MUST NEVER be committed to the repository.
- Datasets, model weights, calibration corpora, and secrets (tokens, credentials, private keys) MUST NEVER be committed to git.
- **Rationale**: Explicit license boundaries and strict artifact exclusion protect downstream users from unintended copyleft obligations and leaked secrets.
- **Verification**: CI runs secret scanning and repository-hygiene checks blocking committed weights/datasets (e.g., `.pt`, `.onnx`, `.tflite`, archive dumps) and verifies `README.md` and `LIMITATIONS.md` include the YOLOv8 `AGPL-3.0` notice.

### VII. Mandatory Testing, Conventional Commits & CI Discipline

- Every feature and bug fix MUST include automated tests, including contract tests on both the producer and consumer sides of every contract it touches.
- Every commit message MUST follow the Conventional Commits specification (e.g., `feat:`, `fix:`, `docs:`, `test:`, `refactor:`, `chore:`).
- CI MUST execute the fast test, lint, and contract suites on every push and pull request.
- Slow, GPU-dependent, and physical hardware tests MUST be explicitly marked (e.g., `slow`, `gpu`, `hardware`) and excluded from default CI runs.
- **Rationale**: Fast, deterministic CI with two-sided contract tests prevents regressions without blocking development on scarce hardware.
- **Verification**: CI enforces Conventional Commit message validation, executes the fast suite excluding marked `slow`/`gpu`/`hardware` tests on every push, and fails if producer or consumer contract tests fail.

### VIII. Scope Discipline & Protected Core

- If delivery falls behind schedule, scope MUST be cut strictly in the following order (first to last):
  1. **Tier 1 (cut first)**: Gesture model, Quantization-Aware Training (QAT), per-layer sensitivity analysis, Playwright E2E suite, ONNX Runtime on Raspberry Pi 5.
  2. **Tier 2**: Calibration-size sweep, runtime variant switching in demo, CSV/PNG export.
  3. **Tier 3**: Graph memory-curve UI (MUST keep the tabular memory breakdown).
  4. **Tier 4 (cut last)**: Pi agent mode (MUST keep manual benchmark mode plus JSON result import).
- The following core deliverables MUST NEVER be cut: CLI independence, `INT8` full-integer pipeline, static MCU profiler with pass/fail verdicts, C-header firmware export with an automated compile test, at least one real Raspberry Pi 5 benchmark table backed by raw JSON, automated tests, and `README.md` honesty disclosures.
- **Rationale**: A pre-committed cut order protects core portfolio value and prevents rushed compromises on testing or honesty.
- **Verification**: Milestone reviews audit open scope against the four cut tiers and confirm all seven protected deliverables pass automated checks before tagging any release.

### IX. Security Baseline

- Networked services (`edgeforge_api`, `web`, and optional Pi agent mode) MUST target LAN-only deployment and MUST NOT assume hardened public-internet exposure.
- Bearer authentication tokens MUST be supplied exclusively via environment variables and MUST NEVER be hardcoded in source code, defaults, or committed configuration.
- All `subprocess` calls MUST use explicit argument lists (`shell=False`) and MUST NEVER invoke shell command strings.
- All container images MUST execute as a non-root user.
- Upload endpoints MUST enforce explicit file-size ceilings and strict file-type validation before accepting or parsing payloads.
- **Rationale**: Baseline defense-in-depth eliminates command injection, privilege escalation, and resource exhaustion even on a trusted LAN.
- **Verification**: CI runs static security linters (forbidding `shell=True`, hardcoded tokens, and root container `USER` configs) alongside API unit tests asserting missing/invalid bearer token rejection and upload size/type enforcement.

## System Scope & Topology

- **Purpose**: EdgeForge Studio is a portfolio-grade, host-side Edge AI toolchain designed so a reviewer can run one command, execute the full pipeline from the CLI, inspect reproducible metrics, and read honest engineering limitations.
- **Curated Model Zoo**: `YOLOv8n` (object detection), `MobileNetV2` (image classification), and `DS-CNN` (keyword spotting).
- **End-to-End Pipeline**: `Source → ONNX → TFLite` conversion; quantization (`FP32`, `FP16`, `INT8` dynamic, `INT8` full-integer); accuracy-loss measurement; static MCU profiling of Flash, peak SRAM (tensor arena), and TFLite Micro/CMSIS-NN operator compatibility with verdicts; firmware export (`.tflite`, C array header, metadata JSON); and hardware benchmarking on Raspberry Pi 5.
- **Components**:
  - `edgeforge_core`: Host Python library and standalone CLI.
  - `edgeforge_api`: FastAPI host service.
  - `web`: Next.js + TypeScript web interface.
  - `edgeforge_edge`: Standalone Raspberry Pi 5 benchmarking package.
- **Machine Topology**: Exactly two machines—a Linux Host workstation and a Raspberry Pi 5 Edge Target. No physical microcontroller board exists in this topology.

## Verification & Review Gates

- **Contract Change Gate**: Changes to any shared interface MUST land in `contracts/` in a dedicated commit prior to producer or consumer implementation PRs, with updated producer and consumer contract tests.
- **Continuous Integration Gate**: Every push runs formatting/linting, Conventional Commit validation, static import-boundary and security checks, fast unit tests, both-side contract tests, headless CLI smoke tests, and C-header compile verification. Tests requiring GPU, long runtime, or physical Raspberry Pi 5 hardware MUST carry explicit markers and remain runnable on demand outside default CI.
- **Reviewer Reproducibility Gate**: Before any milestone or portfolio release, the documented one-command CLI workflow and raw-JSON provenance links in `README.md` and `LIMITATIONS.md` MUST be verified end-to-end on a clean checkout.

## Governance

- **Supremacy & Component Constitutions**: This root constitution supersedes all other repository guidelines, plans, and specifications. Component-level constitutions (for `edgeforge_core`, `edgeforge_api`, `web`, and `edgeforge_edge`) MAY add stricter or component-specific rules, but MUST NEVER weaken, contradict, or waive any principle in this document.
- **Amendment Procedure**:
  1. Every amendment MUST be made in its own dedicated commit limited to governance changes, with a clear rationale recorded in the commit message or PR description.
  2. Every amendment MUST bump `Version` using semantic versioning (`MAJOR` for backward-incompatible removals or weakenings of principles/governance, `MINOR` for new principles or materially expanded requirements, `PATCH` for clarifications or editorial fixes) and update `Last Amended` to the ISO `YYYY-MM-DD` adoption date.
  3. Amendments that alter CI gates, contract rules, or scope boundaries MUST identify and track any required follow-up updates to component constitutions or workflows.
- **Compliance Review**: Every specification, implementation plan, and pull request MUST verify alignment with all nine principles. Undocumented exceptions are prohibited; temporary or permanent relaxations require a formal constitution amendment first.

**Version**: 1.0.0 | **Ratified**: 2026-11-20 | **Last Amended**: 2026-11-20
