"""TFLite v3 FlatBuffer enum: TensorType (0..18)."""

from __future__ import annotations


class TensorType:
    """Tensor element data type identifiers from schema v3."""

    FLOAT32 = 0
    FLOAT16 = 1
    INT32 = 2
    UINT8 = 3
    INT64 = 4
    STRING = 5
    BOOL = 6
    INT16 = 7
    COMPLEX64 = 8
    INT8 = 9
    FLOAT64 = 10
    COMPLEX128 = 11
    UINT64 = 12
    RESOURCE = 13
    VARIANT = 14
    UINT32 = 15
    UINT16 = 16
    INT4 = 17
    BFLOAT16 = 18


TENSOR_TYPE_CC_TO_NAME: dict[int, str] = {
    value: name
    for name, value in vars(TensorType).items()
    if isinstance(value, int) and not name.startswith("_")
}

TENSOR_TYPE_NAME_TO_CC: dict[str, int] = {
    name: value for value, name in TENSOR_TYPE_CC_TO_NAME.items()
}


def tensor_type_name(type_code: int) -> str:
    """Return canonical TFLite TensorType name for a numeric type code."""
    return TENSOR_TYPE_CC_TO_NAME.get(type_code, f"UNKNOWN_{type_code}")
