# Feature Specification: EdgeForge Studio Contracts Baseline

**Feature Branch**: `001-contracts-baseline`

**Created**: 2026-11-20

**Status**: Draft

**Input**: User description: "Feature: contracts baseline for EdgeForge Studio. Why: core, api, web and edge are independent Spec Kit projects. The agreements between them must exist, be versioned and be testable before any component is implemented. For each contract below create contracts/<name>/ with a machine-readable schema (JSON Schema 2020-12, or OpenAPI for HTTP), a short CONTRACT.md (purpose, owner, consumers, versioning rule, invariants, error semantics), and fixtures (at least one valid, one invalid). Every JSON document carries schema_version. [8 contracts: run-record, bench-report, golden-vectors, model-metadata, zoo-manifest, core-facade, api-openapi, pi-agent]. Acceptance: a script validates every fixture against its schema; invalid fixtures fail with a clear message; each CONTRACT.md names its owner and version; the CI target is `make contracts-check`. Out of scope: any component implementation code."

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Establish Uniform Contract Governance and Automated Validation Gate (Priority: P1)

As a maintainer or contributor across `core`, `api`, `web`, and `edge`, I want every cross-component agreement to live in a standardized `contracts/<name>/` directory with machine-readable schemas, a concise `CONTRACT.md` governance document, valid and invalid test fixtures, and a single verification command (`make contracts-check`) so that interface agreements are explicit, versioned, and automatically verified before any component code is written.

**Why this priority**: All four downstream components depend on a single, trustworthy, CI-enforced source of truth for cross-component boundaries. Without uniform structure, ownership, versioning, and automated fixture validation, individual contracts can drift or ship broken schemas.

**Independent Test**: Run `make contracts-check` on the repository with all 8 contracts present. Verify that all valid fixtures pass schema validation, all invalid fixtures fail validation with clear diagnostic messages citing the violating field/rule, and every `CONTRACT.md` passes metadata checks for single owner, consumers, and explicit version.

**Acceptance Scenarios**:

1. **Given** the repository contains all 8 contract directories under `contracts/<name>/`, **When** a contributor or CI runs `make contracts-check`, **Then** every schema parses cleanly, every valid fixture validates against its schema, every invalid fixture is rejected with an actionable error message, and the command exits with a passing status.
2. **Given** a valid fixture is modified to violate a required field, enum constraint, or invariant (or an invalid fixture is inadvertently made valid), **When** `make contracts-check` is executed, **Then** the check fails with a clear diagnostic naming the contract, fixture file, and schema validation failure.
3. **Given** any contract's `CONTRACT.md` is inspected by a reviewer or automated check, **When** checking governance metadata, **Then** it explicitly declares purpose, exactly one owning component, all consuming components, the semantic versioning rule (additive within a major version, major bump for breaking changes), key invariants, and error semantics.
4. **Given** any JSON or YAML contract document or fixture, **When** validated against its schema, **Then** a top-level `schema_version` field is required and enforced so consumers can detect incompatible major versions.

---

### User Story 2 - Define Core Pipeline, Model Zoo, and Firmware Export Contracts (Priority: P1)

As an engineer building or reviewing the host ML pipeline (`core`), host service (`api`), web interface (`web`), or firmware outputs, I want formal contracts for `run-record`, `zoo-manifest`, and `model-metadata` so that pipeline inputs, stage provenance, accuracy/conversion metrics, static MCU memory/compatibility estimates, and firmware bundle descriptors are unambiguous, reproducible, and honest about estimation limits.

**Why this priority**: The host pipeline (`Source → ONNX → TFLite`, quantization, evaluation, static MCU profiling, and firmware export) is the protected core of EdgeForge Studio. Its input manifests and output artifacts must be locked down before core or downstream consumers implement against them.

**Independent Test**: Validate valid and invalid fixtures for `run-record` (`manifest.json`, `evaluation.json`, `profile.json`), `zoo-manifest` (model manifest YAML and MCU target profile), and `model-metadata` (`model_metadata.json`) against their respective schemas, confirming that missing provenance fields, unlabeled estimates, folded Flash/SRAM numbers, or invalid MCU readiness states are rejected.

**Acceptance Scenarios**:

1. **Given** a `run-record` stage `manifest.json` fixture, **When** validated, **Then** it requires complete provenance (input SHA-256 hashes, tool versions, parameters, seed, git commit and dirty state, UTC ISO-8601 timestamp, wall-clock duration, output artifact hashes, and re-run hash-match indicator) and documents the canonical artifact path layout `artifacts/<model_id>/<run_id>/<stage>/...`.
2. **Given** a `run-record` `evaluation.json` fixture across variants (`fp32`, `fp16`, `int8_dynamic`, `int8_full`), **When** validated, **Then** it reports conversion loss (source-framework FP32 vs TFLite FP32) separately from quantization loss, captures task-appropriate accuracy metrics (`top1`/`top5`, `mAP@50`, or audio `top1`), absolute percentage-point drop, relative drop vs FP32, file size, compression ratio, evaluation wall time, fallback-dataset provenance flag, and an `mcu_deployable` flag with reason.
3. **Given** a `run-record` `profile.json` fixture for a variant, **When** validated, **Then** it records execution-ordered operators, tensor details (shape, dtype, scale, zero-point, per-channel flag), buffer sizes, model file size, parameter count, TWO separately labeled arena estimates (`lower_bound` and `planned_estimate` using greedy-by-size with 16-byte alignment), Flash reported separately and never folded into arena, explicit static-analysis-only and scratch/interpreter-overhead caveats, per-operator breakdown (output size, live-set size, MACs), op classifications (`OPTIMIZED | REFERENCE | UNSUPPORTED | UNKNOWN`) with remediation hints and TFLM ops-list version, and per-target verdicts (`FITS | FITS WITH MARGIN <X% | DOES NOT FIT`) naming the limiting resource (`Flash` or `SRAM`).
4. **Given** a `zoo-manifest` model YAML fixture and an MCU target profile fixture, **When** validated, **Then** the model manifest enforces canonical NHWC input shape, a single-source-of-truth preprocessing specification, explicit non-committed weights location/license, disjoint calibration and evaluation dataset definitions, quantization modes/IO types, and export targets; and the MCU target profile defines core (`M4`/`M7`/`M33`), total Flash, total SRAM, reserved SRAM percentage, and CMSIS-NN/DSP availability.
5. **Given** a `model-metadata` (`model_metadata.json`) fixture for a firmware bundle, **When** validated, **Then** it contains input/output tensor specs, preprocessing description, labels, op list, labeled arena and Flash estimates, per-target verdicts, operator resolver snippet, and an `mcu_ready` boolean with reasons enforcing that any `UNSUPPORTED` op marks the bundle not MCU-ready while still permitting export.

---

### User Story 3 - Define Edge Benchmarking and Host-Edge Numerical Parity Contracts (Priority: P1)

As an engineer developing `edge` (Raspberry Pi 5 runner) independently of `core` (without importing `core`), I want formal contracts for `bench-report` and `golden-vectors` so that hardware benchmark outputs are trustworthy, throttling-aware, and hash-verified on import, and both `core` and `edge` produce numerically identical preprocessing, YOLO decoding, and quantization results.

**Why this priority**: Real Raspberry Pi 5 benchmark data backed by raw JSON is a protected core deliverable, and `edge` is constitutionally forbidden from importing `core`. Shared numerical golden vectors and a strict benchmark report schema prevent silent divergence and invalid performance claims.

**Independent Test**: Validate valid and invalid fixtures for `bench-report` (including a throttled run marked `INVALID` and an invalid fixture attempting to mark a throttled run `VALID`) and `golden-vectors` (image preprocessing with tolerances, raw YOLO NMS decoding, and float-to-int8 quantization) against their schemas.

**Acceptance Scenarios**:

1. **Given** a `bench-report` fixture from a Raspberry Pi 5 run, **When** validated, **Then** it captures device info, OS/kernel, runtime versions, model SHA-256, variant, thread count, delegate state (e.g., XNNPACK on/off), CPU governor, warm-up and measured iteration counts, pure `invoke()` latency distribution (`mean`, `median`, `p95`, `p99`, `min`, `max`, `std` in ms), separate preprocess and postprocess times, inference-only and end-to-end FPS, peak RSS (MB) and model-load RSS delta, SoC temperature before/after, throttle flags, provenance fields, timestamp, and validity status (`VALID` or `INVALID`).
2. **Given** a `bench-report` where any throttle flag indicates throttling occurred, **When** validated against the contract schema and invariants, **Then** a status of `VALID` is rejected; throttled runs MUST carry validity `INVALID`, and import rules require matching by model SHA-256 (rejecting hash mismatches) and flagging—never hiding—invalid or throttled reports.
3. **Given** `golden-vectors` fixtures owned by `contracts`, **When** validated against their schema, **Then** they provide deterministic test vectors covering (a) fixed input image data with expected preprocessed tensors and numerical tolerance, (b) fixed raw YOLO model outputs with expected post-NMS decoded bounding boxes, and (c) fixed float inputs with expected quantized `int8` outputs for a given scale and zero-point, usable independently by both `core` and `edge`.

---

### User Story 4 - Define Service Facade, Host API, and Pi Agent Interface Contracts (Priority: P2)

As an engineer building `core`, `api`, `web`, or `edge` (agent mode), I want formal contracts for `core-facade`, `api-openapi`, and `pi-agent` so that `api` interacts with `core` only through a stable documented surface, `web` can generate a strongly typed client for `/api/v1`, and `api` can orchestrate optional LAN-only Pi benchmarks while preserving the manual benchmark fallback.

**Why this priority**: Locking down service boundaries enables parallel implementation of `api`, `web`, and optional `pi-agent` without coupling to internal code, while preserving constitutional security (bearer tokens, ID-only APIs, upload limits, LAN-only scope) and concurrency invariants.

**Independent Test**: Validate `core-facade` schemas and fixtures (CLI `--json` payloads, Python surface documentation, and structured error objects), validate `api-openapi` OpenAPI specification plus valid/invalid request/response/WebSocket fixtures, and validate `pi-agent` OpenAPI specification plus valid/invalid payload fixtures.

**Acceptance Scenarios**:

1. **Given** the `core-facade` contract, **When** inspected and validated, **Then** it defines the small stable Python entry-point surface (`run stage`, `get evaluation`, `get profile`, `list models`, `doctor`), JSON schemas and fixtures for CLI `--json` outputs across `zoo list`, `zoo show`, `convert`, `quantize`, `evaluate`, `profile`, `export`, `pipeline`, `bench import`, `report`, and `doctor`, and a structured error schema `{stage, op_name_if_known, message, log_excerpt, remediation}` for actionable failure reporting.
2. **Given** the `api-openapi` specification, **When** validated, **Then** all HTTP endpoints reside under `/api/v1`, require bearer token authentication, exchange JSON using resource IDs (never raw filesystem paths), cover all specified models/jobs/runs/devices/benchmarks/health/doctor routes, specify upload size/type constraints, define the WebSocket event schema `{ts, level, stage, message, progress}`, enumerate job states (`queued`, `running`, `succeeded`, `failed`, `cancelled`, `interrupted`), and document single-conversion-job concurrency with queueing and restart interruption semantics.
3. **Given** the `pi-agent` specification, **When** validated, **Then** it defines `GET /info`, `POST /models` (upload with SHA-256 hash and size/type validation), `POST /bench`, `GET /bench/{id}`, `POST /demo/start`, and `POST /demo/stop`, requires bearer token auth for LAN-only use, enforces single-benchmark concurrency by rejecting concurrent benchmark requests (e.g., `409 Conflict`), returns benchmark results conforming to `bench-report`, and documents that manual CLI benchmarking + JSON copy-back remains fully valid via `bench-report`.

---

### Edge Cases

- What happens when a `bench-report` fixture has non-empty/active throttle flags AND sets `validity: "VALID"`? Schema validation MUST reject it as invalid.
- What happens when a `profile.json` fixture reports an `UNSUPPORTED` operator in `model-metadata` while setting `mcu_ready: true`? Schema/invariant validation MUST reject it; `mcu_ready` MUST be `false` with an explicit reason, even though firmware bundle export remains permitted.
- What happens when a `run-record` `profile.json` attempts to omit one of the two arena estimates (`lower_bound` or `planned_estimate`), omits the `"estimate"` label, or omits the separate Flash measurement? Validation MUST fail clearly.
- What happens when a `zoo-manifest` fixture declares overlapping or identical calibration and evaluation dataset configurations? Contract invariants and validation MUST flag the disjointness violation.
- What happens when a `zoo-manifest` fixture omits `license` or specifies a path that violates repository hygiene rules (e.g., implying committed weights)? Contract documentation and schema constraints MUST clearly distinguish external/local non-committed weight references and require license metadata.
- What happens when an API client sends a filesystem path instead of an identifier (e.g., `../../etc/passwd` or `/tmp/model.tflite`) in `api-openapi` ID parameters? Schema patterns on ID fields MUST restrict identifiers to safe ID tokens rather than arbitrary filesystem paths.
- What happens when an invalid fixture inside `contracts/<name>/fixtures/` accidentally passes schema validation? `make contracts-check` MUST treat an invalid fixture that unexpectedly passes validation as a test failure.
- What happens when a contract directory is missing `CONTRACT.md`, missing a schema, missing either a valid or invalid fixture, or has a `CONTRACT.md` missing its single owner or version? `make contracts-check` MUST fail with a clear diagnostic naming the missing requirement.
- What happens when a WebSocket job stream event has `progress` outside the `0`–`100` percentage range or an unrecognized job state? Validation MUST reject out-of-range progress and unrecognized states.
- What happens when a `pi-agent` receives a `POST /bench` while another benchmark is already active? The contract MUST define an explicit conflict error response rejecting the concurrent run rather than queuing or interleaving measurements.

## Requirements *(mandatory)*

### Functional Requirements

#### Cross-Cutting Contract Governance & Validation

- **FR-001**: The repository MUST contain exactly eight contract directories under `contracts/`: `run-record`, `bench-report`, `golden-vectors`, `model-metadata`, `zoo-manifest`, `core-facade`, `api-openapi`, and `pi-agent`.
- **FR-002**: Every contract directory `contracts/<name>/` MUST contain: (a) one or more machine-readable schemas (JSON Schema Draft 2020-12 for data/YAML/CLI contracts, or OpenAPI specification for HTTP service contracts), (b) a concise `CONTRACT.md`, and (c) a `fixtures/` set containing at least one valid fixture and at least one invalid fixture per schema (or per documented payload group).
- **FR-003**: Every `CONTRACT.md` MUST explicitly document six required sections: **Purpose**, **Owner** (exactly one owning component), **Consumers**, **Versioning Rule** (semantic versioning where changes within the same major version are strictly additive/backward-compatible and breaking changes increment the major version), **Invariants**, and **Error Semantics**, and MUST declare the contract's current `schema_version`.
- **FR-004**: Every JSON document schema (and YAML document validated by JSON Schema) across all contracts MUST require a top-level `schema_version` string formatted as semantic version `MAJOR.MINOR.PATCH` (initial baseline `"1.0.0"`).
- **FR-005**: The repository MUST provide an automated validation script and a Makefile target `make contracts-check` that:
  - validates all JSON Schemas (Draft 2020-12) and OpenAPI specifications for structural validity;
  - validates every valid fixture against its target schema and fails if any valid fixture does not conform;
  - validates every invalid fixture against its target schema and fails if any invalid fixture unexpectedly conforms, while printing a clear diagnostic message explaining why each invalid fixture failed;
  - verifies that every contract directory has a `CONTRACT.md` declaring exactly one owner and a valid version matching its schemas.
- **FR-006**: No component implementation code for `core`, `api`, `web`, or `edge` MUST be introduced by this feature; all deliverables are strictly scoped to `contracts/`, contract validation tooling, and the `make contracts-check` target.

#### Contract 1: `run-record` (Owner: `core`; Consumers: `api`, `web`)

- **FR-007**: `contracts/run-record/CONTRACT.md` MUST define the canonical artifact store directory layout `artifacts/<model_id>/<run_id>/<stage>/...` and declare `core` as owner and `api`, `web` as consumers.
- **FR-008**: The `run-record` stage `manifest.json` schema MUST require: `schema_version`, stage name, SHA-256 hashes of all inputs, tool/runtime versions, stage parameters, RNG seed, git commit SHA and dirty boolean flag, UTC ISO-8601 timestamp, wall-clock duration, SHA-256 hashes of output files, and a re-run comparison record indicating whether output file hashes matched a reference run (nullable/optional on first run, explicit boolean + reference run ID on re-run).
- **FR-009**: The `run-record` `evaluation.json` schema MUST represent per-variant metrics for `fp32`, `fp16`, `int8_dynamic`, and `int8_full` variants, requiring: task metric (`top1`/`top5`, `mAP@50`, or audio `top1`), absolute drop in percentage points, relative drop vs FP32, model file size, compression ratio, evaluation wall time, explicit dataset provenance indicator labeling whether a fallback/synthetic dataset was used, and an `mcu_deployable` boolean with human-readable reason (e.g., `"contains float ops"`).
- **FR-010**: The `run-record` `evaluation.json` schema MUST report **conversion loss** (source-framework FP32 vs TFLite FP32) as a distinct structure separate from **quantization loss** (TFLite FP32 vs quantized variants), and MUST NOT claim GPU acceleration for TFLite CPU evaluation.
- **FR-011**: The `run-record` `profile.json` schema MUST capture per-variant static analysis results including:
  - explicit `"estimate"` and static-analysis-only disclosures, plus an explicit caveat note stating that kernel scratch buffers and interpreter overhead are not fully captured;
  - operators in execution order (builtin code, version, custom-op name if applicable);
  - tensors (name/index, shape, dtype, quantization scale, zero-point, per-channel boolean flag);
  - buffer sizes, model file size, and parameter count;
  - tensor arena as TWO distinctly labeled estimates: `lower_bound` (max sum of simultaneously live activation tensors) and `planned_estimate` (greedy-by-size memory planner with 16-byte alignment), both explicitly tagged as `"estimate"`;
  - Flash footprint reported separately and NEVER folded into SRAM/arena estimates;
  - per-operator breakdown table (operator index/name, output size, live-set size, MACs);
  - operator compatibility classification (`OPTIMIZED | REFERENCE | UNSUPPORTED | UNKNOWN`) with remediation hints and the TFLite Micro (TFLM) ops-list version used;
  - per-target MCU verdicts (`FITS | FITS WITH MARGIN | DOES NOT FIT`, with margin percentage `<X%` recorded when applicable) explicitly naming the limiting resource (`Flash` or `SRAM`).

#### Contract 2: `bench-report` (Owner: `edge`; Consumers: `core`, `api`, `web`)

- **FR-012**: The `bench-report` schema MUST require: `schema_version`, device info, OS/kernel version, runtime versions, model SHA-256, variant, thread count, delegate configuration (e.g., XNNPACK on/off), CPU governor, warm-up iteration count, measured iteration count, pure `invoke()` latency metrics in milliseconds (`mean`, `median`, `p95`, `p99`, `min`, `max`, `std`), separate `preprocess_ms` and `postprocess_ms` timings, `fps_inference_only` and `fps_end_to_end`, `peak_rss_mb` and `model_load_rss_delta_mb`, SoC temperature before and after the run, throttle flags (capturing under-voltage, frequency capping, throttling, and soft temperature limit indicators), UTC ISO-8601 timestamp, provenance metadata (input hashes, git commit and dirty flag, wall-clock duration), and `validity` (`VALID | INVALID`).
- **FR-013**: The `bench-report` schema MUST enforce at the schema level that whenever any throttle flag indicates throttling occurred, `validity` MUST be `"INVALID"` (a throttled run with `validity: "VALID"` MUST fail validation).
- **FR-014**: `contracts/bench-report/CONTRACT.md` MUST specify import invariants: benchmark import matches strictly by model SHA-256, hash mismatches MUST be rejected with an error, and `INVALID`/throttled reports MUST be persisted and visibly flagged rather than silently hidden or dropped.

#### Contract 3: `golden-vectors` (Owner: `contracts`; Consumers: `core`, `edge`)

- **FR-015**: The `golden-vectors` schema and fixtures MUST declare `contracts` as single owner and both `core` and `edge` as consumers (explicitly enforcing that `edge` never imports `core`).
- **FR-016**: The `golden-vectors` contract MUST cover three deterministic numerical parity vector categories, each carrying `schema_version` and explicit numerical tolerance rules:
  - fixed small input image arrays with preprocessing parameters and expected preprocessed output tensors (within specified absolute/relative tolerance);
  - fixed raw YOLO output tensors with confidence/IoU thresholds and expected post-NMS decoded bounding boxes (`xyxy` or labeled box format, class ID, score);
  - fixed float32 input arrays with quantization `scale` and `zero_point` and expected quantized `int8` output arrays.
- **FR-017**: Golden vector fixtures MUST use compact, self-contained synthetic or deterministic numeric test arrays and MUST NOT commit real datasets or model weights.

#### Contract 4: `model-metadata` (Owner: `core`; Consumers: `edge`, firmware users)

- **FR-018**: The `model-metadata` schema for `model_metadata.json` inside firmware bundles MUST require: `schema_version`, input and output tensor descriptors (name, shape, dtype, scale, zero-point), preprocessing description, class labels, operator list, estimated arena (explicitly labeled `"estimate"`) and estimated Flash (reported separately, static-analysis-only), per-target MCU verdicts, an operator resolver snippet (for TFLite Micro registration), and an `mcu_ready` boolean accompanied by a list of `mcu_ready_reasons`.
- **FR-019**: The `model-metadata` schema and invariants MUST enforce that if any operator is classified `UNSUPPORTED`, `mcu_ready` MUST be `false` with a non-empty reason list, while documenting that firmware bundle export is still allowed when `mcu_ready` is `false`.

#### Contract 5: `zoo-manifest` (Owner: `core`; Consumers: `api`)

- **FR-020**: The `zoo-manifest` model manifest JSON Schema (validating YAML manifests) MUST require: `schema_version`, `id`, `display_name`, `task` (`classification | detection | audio_classification`), `source` (`framework`: `pytorch | keras | onnx`, `entrypoint`, `weights` local path or download URL with explicit non-committed rule, `license`), `input` (`shape` in canonical NHWC order, `dtype`, `layout_source`), `preprocess` (`resize_mode`, `keep_aspect`, `color_order`, `mean`, `std`, `scale` — documented as the single source of truth across calibration, evaluation, host checks, and Pi runner), `output` (`kind`: `logits | probabilities | yolo_raw`, `num_classes`, `labels`), `datasets` (`calibration`: `{path, count, seed}` and `evaluation`: `{path, count, seed}`), `metrics`, `quantization` (`default_modes`, `io_type`: `int8 | uint8 | float32`), and `export` (`opset`, `mcu_targets`).
- **FR-021**: `contracts/zoo-manifest/CONTRACT.md` and schema/validation checks MUST enforce that calibration and evaluation datasets are disjoint (never identical split/path+seed overlap without explicit disjoint partitioning) and that model weights and datasets are never committed to version control.
- **FR-022**: The `zoo-manifest` contract MUST also include an MCU target profile JSON Schema requiring: `schema_version`, `name`, `core` (`M4 | M7 | M33`), `total_flash_bytes`, `total_sram_bytes`, `reserved_sram_pct` (for stack/heap/application overhead), and `cmsis_nn_available` / `dsp_available` capability flags.

#### Contract 6: `core-facade` (Owner: `core`; Consumer: `api`)

- **FR-023**: `contracts/core-facade/CONTRACT.md` MUST specify the small, stable Python facade surface that `api` is allowed to invoke (`run_stage`, `get_evaluation`, `get_profile`, `list_models`, `doctor`) and explicitly prohibit `api` from importing any internal `core` modules.
- **FR-024**: The `core-facade` contract MUST define JSON Schemas (and valid/invalid fixtures) for the CLI `--json` output envelopes of: `zoo list`, `zoo show`, `convert`, `quantize`, `evaluate`, `profile`, `export`, `pipeline`, `bench import`, `report`, and `doctor`.
- **FR-025**: The `core-facade` contract MUST define a reusable structured error schema requiring `{schema_version, stage, op_name_if_known, message, log_excerpt, remediation}` (with `op_name_if_known` nullable when not operator-specific) so pipeline and conversion failures are actionable rather than raw stack traces.

#### Contract 7: `api-openapi` (Owner: `api`; Consumer: `web`)

- **FR-026**: `contracts/api-openapi/` MUST provide a valid OpenAPI specification covering all endpoints under `/api/v1` with JSON media types, HTTP bearer token authentication (sourced via environment variables, never hardcoded), and strict ID-based parameters (forbidding raw filesystem paths):
  - `GET /api/v1/models`, `GET /api/v1/models/{id}`
  - `POST /api/v1/jobs` with body `{model_id, modes[], targets[], stages[]}`
  - `GET /api/v1/jobs`, `GET /api/v1/jobs/{id}`, `POST /api/v1/jobs/{id}/cancel`, `GET /api/v1/jobs/{id}/logs`
  - `GET /api/v1/runs/{id}/report`, `GET /api/v1/runs/{id}/profile`, `GET /api/v1/runs/{id}/export` (query params `mode`, `target`)
  - `GET /api/v1/devices`, `POST /api/v1/devices`, `POST /api/v1/devices/{id}/benchmark`
  - `POST /api/v1/benchmarks/import` (enforcing explicit upload size ceiling and JSON/content-type validation)
  - `GET /api/v1/health`, `GET /api/v1/doctor`
- **FR-027**: The `api-openapi` contract MUST define the WebSocket streaming endpoint `WS /api/v1/jobs/{id}/stream` and a JSON Schema for its event payload `{schema_version, ts, level, stage, message, progress}` where `progress` is a bounded percentage in `[0, 100]` (nullable when indeterminate).
- **FR-028**: The `api-openapi` contract MUST enumerate job lifecycle states `queued`, `running`, `succeeded`, `failed`, `cancelled`, and `interrupted`, and document the invariants that: (a) a job interrupted by an API process restart is transitioned to `interrupted` and never left `running`, and (b) default concurrency executes one conversion job at a time while subsequent jobs queue.
- **FR-029**: The `api-openapi` specification MUST be structured cleanly enough for `web` to generate a typed TypeScript client without manual schema patching (explicit operation IDs, named component schemas, typed error responses).

#### Contract 8: `pi-agent` (Owner: `edge`; Consumer: `api`)

- **FR-030**: `contracts/pi-agent/` MUST provide a valid OpenAPI specification defining LAN-only, bearer-token-authenticated endpoints:
  - `GET /info`
  - `POST /models` (binary `.tflite` upload accompanied by expected SHA-256 hash, enforcing explicit file-size ceiling and `.tflite` file-type validation)
  - `POST /bench` (start a benchmark run)
  - `GET /bench/{id}` (poll status and retrieve `bench-report` result)
  - `POST /demo/start` and `POST /demo/stop`
- **FR-031**: The `pi-agent` contract MUST enforce single-benchmark exclusivity: concurrent `POST /bench` requests while a benchmark is running MUST be rejected (e.g., HTTP `409 Conflict` with structured error details) because concurrent execution invalidates latency and thermal measurements.
- **FR-032**: `contracts/pi-agent/CONTRACT.md` MUST explicitly state that `pi-agent` is optional (LAN-only) and that the manual workflow (copying `.tflite` to the Raspberry Pi 5, executing the standalone edge CLI, and copying the resulting `bench-report` JSON back for import) remains a first-class supported path through the identical `bench-report` contract.

### Key Entities *(include if feature involves data)*

- **Contract Package (`contracts/<name>/`)**: A versioned cross-component agreement unit containing schemas, a `CONTRACT.md` governance document, and valid/invalid fixtures, owned by exactly one component.
- **Stage Manifest (`manifest.json`)**: Per-stage provenance record capturing input/output SHA-256 hashes, toolchain versions, parameters, seed, git revision, timestamp, wall-clock duration, and re-run hash-match status.
- **Evaluation Report (`evaluation.json`)**: Variant-level accuracy and size comparison separating framework conversion loss from quantization loss and recording fallback dataset and MCU deployability flags.
- **Static Profile Report (`profile.json`)**: Variant-level static analysis of operators, tensors, dual labeled tensor arena estimates, separate Flash estimate, TFLM/CMSIS-NN op classifications, and per-target pass/margin/fail verdicts.
- **Benchmark Report (`bench-report`)**: Hardware measurement record from Raspberry Pi 5 containing pure `invoke()` latency percentiles, pre/postprocess timings, RSS memory, thermal and throttling telemetry, model SHA-256, and `VALID`/`INVALID` status.
- **Golden Vector Set (`golden-vectors`)**: Shared deterministic numerical fixtures for image preprocessing, YOLO NMS box decoding, and float-to-int8 quantization verified independently by `core` and `edge`.
- **Firmware Model Metadata (`model_metadata.json`)**: Self-contained descriptor bundled with exported firmware artifacts describing tensors, preprocessing, labels, memory estimates, verdicts, operator resolver snippet, and `mcu_ready` status.
- **Zoo Manifest & MCU Target Profile (`zoo-manifest`)**: Declarative YAML specification for curated models (including canonical NHWC input and single-source-of-truth preprocessing) and declarative MCU hardware profiles (`M4`/`M7`/`M33` Flash/SRAM/reserved overhead/CMSIS-NN).
- **Core Facade Envelope & Structured Error (`core-facade`)**: Stable CLI `--json` response shapes, Python entry-point signatures, and structured actionable failure objects replacing raw tracebacks.
- **Job & Stream Event (`api-openapi`)**: Asynchronous pipeline execution record with 6 lifecycle states (`queued`, `running`, `succeeded`, `failed`, `cancelled`, `interrupted`) and real-time WebSocket progress events.
- **Pi Agent Benchmark Session (`pi-agent`)**: Exclusive single-slot benchmark session on the Raspberry Pi 5 exposed over LAN-only authenticated HTTP endpoints.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: 100% of the 8 required contracts exist under `contracts/<name>/` with complete machine-readable schemas, a `CONTRACT.md` containing all 6 governance sections plus owner and version, and at least one valid and one invalid fixture per schema/payload group.
- **SC-002**: Running `make contracts-check` validates 100% of schemas, fixtures, and `CONTRACT.md` governance headers in under 15 seconds on a standard developer workstation or CI runner with zero network access required.
- **SC-003**: 100% of invalid fixtures fail validation with a human-readable error message identifying the failing fixture path and the violated schema field or rule, and zero invalid fixtures silently pass.
- **SC-004**: 100% of contract schemas satisfy constitutional honesty, provenance, boundary, and security invariants—specifically: required `schema_version` on all JSON/YAML documents, explicit `"estimate"` and static-analysis labels on MCU profiler outputs, `VALID` rejected when throttle flags are active in `bench-report`, `mcu_ready: true` rejected when `UNSUPPORTED` ops exist in `model-metadata`, and ID-only bearer-authenticated API specifications.
- **SC-005**: The `api-openapi` specification passes OpenAPI structural validation and contains complete operation IDs and named schemas sufficient for automated typed client generation without manual edits.
- **SC-006**: Zero component implementation source files (`core`, `api`, `web`, or `edge` runtime logic) and zero binary model weights, datasets, or secrets are added to the repository.

## Assumptions

- **Initial Schema Version**: All 8 contracts start at `schema_version: "1.0.0"`, following SemVer rules defined in Constitution Principle I (additive within `1.x.x`, breaking changes bump to `2.0.0`).
- **OpenAPI Specification Version**: HTTP service contracts (`api-openapi` and `pi-agent`) will target OpenAPI 3.1.0 so that embedded payload schemas align directly with JSON Schema Draft 2020-12 (or OpenAPI 3.0.3 if needed for strict TypeScript client generator compatibility—to be finalized during `/speckit-plan`).
- **Margin Verdict Threshold**: For `FITS WITH MARGIN <X%`, the schema records both the verdict enum (`FITS`, `FITS_WITH_MARGIN`, `DOES_NOT_FIT`) and the numeric margin percentage (e.g., headroom percentage below a default warning threshold such as 20%) plus the limiting resource (`Flash` or `SRAM`), so thresholds remain transparent and auditable.
- **WebSocket Specification**: Because OpenAPI focuses on HTTP operations, the `WS /api/v1/jobs/{id}/stream` handshake/path will be documented in `api-openapi` alongside a dedicated JSON Schema 2020-12 file for the WebSocket event payload `{schema_version, ts, level, stage, message, progress}` validated by `make contracts-check`.
- **Upload Ceilings**: Concrete default upload ceilings (e.g., 5 MB for JSON benchmark report imports on `api-openapi`, 256 MB for `.tflite` model uploads on `pi-agent`) will be documented in the respective HTTP contracts as baseline defaults configurable via environment variables.
- **Validation Scope for Cross-Field Invariants**: Invariants expressible directly in JSON Schema 2020-12 (such as `if/then` for throttled `bench-report` validity and `UNSUPPORTED` op `mcu_ready` enforcement) will be enforced in the schema itself; invariants requiring semantic or runtime comparison (such as dataset file disjointness across filesystem paths or runtime hash matching during import) will be enforced by schema structure where possible and explicitly documented in `CONTRACT.md` invariants for producer/consumer contract tests.
- **Curated Zoo Alignment**: Valid fixtures for `zoo-manifest`, `run-record`, `model-metadata`, and `bench-report` will use realistic, synthetic example metadata aligned with the three curated models (`YOLOv8n`, `MobileNetV2`, `DS-CNN`) and vendor-neutral Cortex-M reference MCU target profiles (`M4`, `M7`, `M33`) without containing real weights, claiming vendor affiliation, or asserting real hardware measurements.
