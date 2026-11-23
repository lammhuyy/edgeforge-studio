"""TFLite v3 FlatBuffer table: Tensor."""

from __future__ import annotations

from typing import Any

import flatbuffers
from flatbuffers import encode, number_types, packer, table, util

from edgeforge_core._tflite_schema.QuantizationParameters import QuantizationParameters


class Tensor:
    """FlatBuffer reader view for a TFLite Tensor table."""

    __slots__ = ("_tab",)
    _tab: table.Table

    @classmethod
    def GetRootAs(cls, buf: bytes | bytearray, offset: int = 0) -> Tensor:
        n = int(encode.Get(packer.uoffset, buf, offset))
        x = Tensor()
        x.Init(buf, n + offset)
        return x

    @classmethod
    def TensorBufferHasIdentifier(
        cls,
        buf: bytes | bytearray,
        offset: int,
        size_prefixed: bool = False,
    ) -> bool:
        return bool(
            util.BufferHasIdentifier(
                buf,
                offset,
                b"\x54\x46\x4C\x33",
                size_prefixed=size_prefixed,
            )
        )

    def Init(self, buf: bytes | bytearray, pos: int) -> None:
        self._tab = table.Table(buf, pos)

    def Shape(self, j: int) -> int:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(4)))
        if o != 0:
            a = int(self._tab.Vector(o))
            elem_off = a + int(number_types.UOffsetTFlags.py_type(j * 4))
            return int(self._tab.Get(number_types.Int32Flags, elem_off))
        return 0

    def ShapeAsNumpy(self) -> Any:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(4)))
        if o != 0:
            return self._tab.GetVectorAsNumpy(number_types.Int32Flags, o)
        return 0

    def ShapeLength(self) -> int:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(4)))
        if o != 0:
            return int(self._tab.VectorLen(o))
        return 0

    def ShapeIsNone(self) -> bool:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(4)))
        return o == 0

    def Type(self) -> int:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(6)))
        if o != 0:
            return int(self._tab.Get(number_types.Int8Flags, o + int(self._tab.Pos)))
        return 0

    def Buffer(self) -> int:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(8)))
        if o != 0:
            return int(self._tab.Get(number_types.Uint32Flags, o + int(self._tab.Pos)))
        return 0

    def Name(self) -> bytes | None:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(10)))
        if o != 0:
            return bytes(self._tab.String(o + int(self._tab.Pos)))
        return None

    def Quantization(self) -> QuantizationParameters | None:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(12)))
        if o != 0:
            x = int(self._tab.Indirect(o + int(self._tab.Pos)))
            obj = QuantizationParameters()
            obj.Init(self._tab.Bytes, x)
            return obj
        return None

    def IsVariable(self) -> bool:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(14)))
        if o != 0:
            return bool(self._tab.Get(number_types.BoolFlags, o + int(self._tab.Pos)))
        return False

    def Sparsity(self) -> table.Table | None:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(16)))
        if o != 0:
            x = int(self._tab.Indirect(o + int(self._tab.Pos)))
            return table.Table(self._tab.Bytes, x)
        return None

    def ShapeSignature(self, j: int) -> int:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(18)))
        if o != 0:
            a = int(self._tab.Vector(o))
            elem_off = a + int(number_types.UOffsetTFlags.py_type(j * 4))
            return int(self._tab.Get(number_types.Int32Flags, elem_off))
        return 0

    def ShapeSignatureAsNumpy(self) -> Any:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(18)))
        if o != 0:
            return self._tab.GetVectorAsNumpy(number_types.Int32Flags, o)
        return 0

    def ShapeSignatureLength(self) -> int:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(18)))
        if o != 0:
            return int(self._tab.VectorLen(o))
        return 0

    def ShapeSignatureIsNone(self) -> bool:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(18)))
        return o == 0

    def HasRank(self) -> bool:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(20)))
        if o != 0:
            return bool(self._tab.Get(number_types.BoolFlags, o + int(self._tab.Pos)))
        return False

    def VariantTensorsLength(self) -> int:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(22)))
        if o != 0:
            return int(self._tab.VectorLen(o))
        return 0

    def VariantTensorsIsNone(self) -> bool:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(22)))
        return o == 0


def TensorStart(builder: flatbuffers.Builder) -> None:
    builder.StartObject(10)


def TensorAddShape(builder: flatbuffers.Builder, shape: int) -> None:
    builder.PrependUOffsetTRelativeSlot(
        0,
        number_types.UOffsetTFlags.py_type(shape),
        0,
    )


def TensorStartShapeVector(builder: flatbuffers.Builder, num_elems: int) -> int:
    return int(builder.StartVector(4, num_elems, 4))


def TensorAddType(builder: flatbuffers.Builder, tensor_type: int) -> None:
    builder.PrependInt8Slot(1, tensor_type, 0)


def TensorAddBuffer(builder: flatbuffers.Builder, buffer: int) -> None:
    builder.PrependUint32Slot(2, buffer, 0)


def TensorAddName(builder: flatbuffers.Builder, name: int) -> None:
    builder.PrependUOffsetTRelativeSlot(
        3,
        number_types.UOffsetTFlags.py_type(name),
        0,
    )


def TensorAddQuantization(builder: flatbuffers.Builder, quantization: int) -> None:
    builder.PrependUOffsetTRelativeSlot(
        4,
        number_types.UOffsetTFlags.py_type(quantization),
        0,
    )


def TensorAddIsVariable(builder: flatbuffers.Builder, is_variable: bool) -> None:
    builder.PrependBoolSlot(5, is_variable, 0)


def TensorAddSparsity(builder: flatbuffers.Builder, sparsity: int) -> None:
    builder.PrependUOffsetTRelativeSlot(
        6,
        number_types.UOffsetTFlags.py_type(sparsity),
        0,
    )


def TensorAddShapeSignature(builder: flatbuffers.Builder, shape_signature: int) -> None:
    builder.PrependUOffsetTRelativeSlot(
        7,
        number_types.UOffsetTFlags.py_type(shape_signature),
        0,
    )


def TensorStartShapeSignatureVector(builder: flatbuffers.Builder, num_elems: int) -> int:
    return int(builder.StartVector(4, num_elems, 4))


def TensorAddHasRank(builder: flatbuffers.Builder, has_rank: bool) -> None:
    builder.PrependBoolSlot(8, has_rank, 0)


def TensorEnd(builder: flatbuffers.Builder) -> int:
    return int(builder.EndObject())
