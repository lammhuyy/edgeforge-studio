# Vendored TFLite v3 FlatBuffer Schema Bindings

- **Upstream Schema Source**: `tensorflow/compiler/mlir/lite/schema/schema.fbs` (originally `tensorflow/lite/schema/schema.fbs`)
- **Upstream TensorFlow Reference Release**: `v2.18.0` (`tensorflow==2.18.0`, `tensorflow/lite/python/schema_py_generated.py`)
- **Schema Version**: `3` (FlatBuffer file identifier: `"TFL3"`)
- **License / Attribution**: Apache License 2.0 (The TensorFlow Authors / Google Inc.)
- **FlatBuffers Python Runtime Pin**: `flatbuffers==25.12.19` (`pyproject.toml`: `flatbuffers>=24.3,<26`)

## Included Schema Definitions

These bindings vendor the subset of TFLite v3 enums and FlatBuffer tables needed for static model parsing, synthetic test `.tflite` construction, quantization verification, and static peak tensor arena analysis with **zero** TensorFlow imports at runtime or test time:

- **Enums & Option Unions**: `BuiltinOperator` (`0..208`), `TensorType` (`0..18`), `BuiltinOptions` (`0..126`), `ActivationFunctionType`, `Padding`.
- **Core Model Tables**: `Model`, `SubGraph`, `OperatorCode`, `Operator`, `Tensor`, `QuantizationParameters`, `Buffer`.
- **Operator Option Tables**: `Conv2DOptions`, `DepthwiseConv2DOptions`, `Pool2DOptions`, `FullyConnectedOptions`, `TransposeConvOptions`, `ConcatenationOptions`, `ReshapeOptions`, `BatchMatMulOptions`.

## Strict Typing & Lint Adaptations

Generated code was split per table/enum and annotated cleanly for Python 3.11 without changing any wire offset or default value:

1. Added `from __future__ import annotations` and explicit parameter/return type annotations on every method and builder helper to satisfy `mypy --strict` and `tests/unit/test_import_boundaries.py::test_strict_type_annotations_across_src_and_tests`.
2. Wrapped untyped `flatbuffers` runtime calls with explicit `int(...)`, `float(...)`, `bool(...)`, and `bytes(...)` conversions so `--strict` (`warn_return_any = True`) passes cleanly.
3. Formatted to `line-length <= 100` (`ruff check` / `ruff format`).
