"""TFLite v3 FlatBuffer table: QuantizationParameters."""

from __future__ import annotations

from typing import Any

import flatbuffers
from flatbuffers import encode, number_types, packer, table, util


class QuantizationParameters:
    """FlatBuffer reader view for TFLite QuantizationParameters."""

    __slots__ = ("_tab",)
    _tab: table.Table

    @classmethod
    def GetRootAs(cls, buf: bytes | bytearray, offset: int = 0) -> QuantizationParameters:
        n = int(encode.Get(packer.uoffset, buf, offset))
        x = QuantizationParameters()
        x.Init(buf, n + offset)
        return x

    @classmethod
    def QuantizationParametersBufferHasIdentifier(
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

    def Min(self, j: int) -> float:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(4)))
        if o != 0:
            a = int(self._tab.Vector(o))
            elem_off = a + int(number_types.UOffsetTFlags.py_type(j * 4))
            return float(self._tab.Get(number_types.Float32Flags, elem_off))
        return 0.0

    def MinAsNumpy(self) -> Any:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(4)))
        if o != 0:
            return self._tab.GetVectorAsNumpy(number_types.Float32Flags, o)
        return 0

    def MinLength(self) -> int:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(4)))
        if o != 0:
            return int(self._tab.VectorLen(o))
        return 0

    def MinIsNone(self) -> bool:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(4)))
        return o == 0

    def Max(self, j: int) -> float:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(6)))
        if o != 0:
            a = int(self._tab.Vector(o))
            elem_off = a + int(number_types.UOffsetTFlags.py_type(j * 4))
            return float(self._tab.Get(number_types.Float32Flags, elem_off))
        return 0.0

    def MaxAsNumpy(self) -> Any:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(6)))
        if o != 0:
            return self._tab.GetVectorAsNumpy(number_types.Float32Flags, o)
        return 0

    def MaxLength(self) -> int:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(6)))
        if o != 0:
            return int(self._tab.VectorLen(o))
        return 0

    def MaxIsNone(self) -> bool:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(6)))
        return o == 0

    def Scale(self, j: int) -> float:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(8)))
        if o != 0:
            a = int(self._tab.Vector(o))
            elem_off = a + int(number_types.UOffsetTFlags.py_type(j * 4))
            return float(self._tab.Get(number_types.Float32Flags, elem_off))
        return 0.0

    def ScaleAsNumpy(self) -> Any:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(8)))
        if o != 0:
            return self._tab.GetVectorAsNumpy(number_types.Float32Flags, o)
        return 0

    def ScaleLength(self) -> int:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(8)))
        if o != 0:
            return int(self._tab.VectorLen(o))
        return 0

    def ScaleIsNone(self) -> bool:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(8)))
        return o == 0

    def ZeroPoint(self, j: int) -> int:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(10)))
        if o != 0:
            a = int(self._tab.Vector(o))
            elem_off = a + int(number_types.UOffsetTFlags.py_type(j * 8))
            return int(self._tab.Get(number_types.Int64Flags, elem_off))
        return 0

    def ZeroPointAsNumpy(self) -> Any:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(10)))
        if o != 0:
            return self._tab.GetVectorAsNumpy(number_types.Int64Flags, o)
        return 0

    def ZeroPointLength(self) -> int:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(10)))
        if o != 0:
            return int(self._tab.VectorLen(o))
        return 0

    def ZeroPointIsNone(self) -> bool:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(10)))
        return o == 0

    def DetailsType(self) -> int:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(12)))
        if o != 0:
            return int(self._tab.Get(number_types.Uint8Flags, o + int(self._tab.Pos)))
        return 0

    def Details(self) -> table.Table | None:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(14)))
        if o != 0:
            obj = table.Table(bytearray(), 0)
            self._tab.Union(obj, o)
            return obj
        return None

    def QuantizedDimension(self) -> int:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(16)))
        if o != 0:
            return int(self._tab.Get(number_types.Int32Flags, o + int(self._tab.Pos)))
        return 0


def QuantizationParametersStart(builder: flatbuffers.Builder) -> None:
    builder.StartObject(7)


def QuantizationParametersAddMin(builder: flatbuffers.Builder, min_off: int) -> None:
    builder.PrependUOffsetTRelativeSlot(
        0,
        number_types.UOffsetTFlags.py_type(min_off),
        0,
    )


def QuantizationParametersStartMinVector(builder: flatbuffers.Builder, num_elems: int) -> int:
    return int(builder.StartVector(4, num_elems, 4))


def QuantizationParametersAddMax(builder: flatbuffers.Builder, max_off: int) -> None:
    builder.PrependUOffsetTRelativeSlot(
        1,
        number_types.UOffsetTFlags.py_type(max_off),
        0,
    )


def QuantizationParametersStartMaxVector(builder: flatbuffers.Builder, num_elems: int) -> int:
    return int(builder.StartVector(4, num_elems, 4))


def QuantizationParametersAddScale(builder: flatbuffers.Builder, scale: int) -> None:
    builder.PrependUOffsetTRelativeSlot(
        2,
        number_types.UOffsetTFlags.py_type(scale),
        0,
    )


def QuantizationParametersStartScaleVector(builder: flatbuffers.Builder, num_elems: int) -> int:
    return int(builder.StartVector(4, num_elems, 4))


def QuantizationParametersAddZeroPoint(builder: flatbuffers.Builder, zero_point: int) -> None:
    builder.PrependUOffsetTRelativeSlot(
        3,
        number_types.UOffsetTFlags.py_type(zero_point),
        0,
    )


def QuantizationParametersStartZeroPointVector(
    builder: flatbuffers.Builder,
    num_elems: int,
) -> int:
    return int(builder.StartVector(8, num_elems, 8))


def QuantizationParametersAddDetailsType(
    builder: flatbuffers.Builder,
    details_type: int,
) -> None:
    builder.PrependUint8Slot(4, details_type, 0)


def QuantizationParametersAddDetails(builder: flatbuffers.Builder, details: int) -> None:
    builder.PrependUOffsetTRelativeSlot(
        5,
        number_types.UOffsetTFlags.py_type(details),
        0,
    )


def QuantizationParametersAddQuantizedDimension(
    builder: flatbuffers.Builder,
    quantized_dimension: int,
) -> None:
    builder.PrependInt32Slot(6, quantized_dimension, 0)


def QuantizationParametersEnd(builder: flatbuffers.Builder) -> int:
    return int(builder.EndObject())
