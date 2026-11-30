"""TFLite v3 FlatBuffer table: TransposeConvOptions."""

from __future__ import annotations

import flatbuffers
from flatbuffers import encode, number_types, packer, table, util


class TransposeConvOptions:
    """FlatBuffer reader view for TransposeConvOptions."""

    __slots__ = ("_tab",)
    _tab: table.Table

    @classmethod
    def GetRootAs(cls, buf: bytes | bytearray, offset: int = 0) -> TransposeConvOptions:
        n = int(encode.Get(packer.uoffset, buf, offset))
        x = TransposeConvOptions()
        x.Init(buf, n + offset)
        return x

    @classmethod
    def TransposeConvOptionsBufferHasIdentifier(
        cls,
        buf: bytes | bytearray,
        offset: int,
        size_prefixed: bool = False,
    ) -> bool:
        return bool(
            util.BufferHasIdentifier(
                buf,
                offset,
                b"\x54\x46\x4c\x33",
                size_prefixed=size_prefixed,
            )
        )

    def Init(self, buf: bytes | bytearray, pos: int) -> None:
        self._tab = table.Table(buf, pos)

    def Padding(self) -> int:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(4)))
        if o != 0:
            return int(self._tab.Get(number_types.Int8Flags, o + int(self._tab.Pos)))
        return 0

    def StrideW(self) -> int:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(6)))
        if o != 0:
            return int(self._tab.Get(number_types.Int32Flags, o + int(self._tab.Pos)))
        return 0

    def StrideH(self) -> int:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(8)))
        if o != 0:
            return int(self._tab.Get(number_types.Int32Flags, o + int(self._tab.Pos)))
        return 0

    def FusedActivationFunction(self) -> int:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(10)))
        if o != 0:
            return int(self._tab.Get(number_types.Int8Flags, o + int(self._tab.Pos)))
        return 0

    def QuantizedBiasType(self) -> int:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(12)))
        if o != 0:
            return int(self._tab.Get(number_types.Int8Flags, o + int(self._tab.Pos)))
        return 0


def TransposeConvOptionsStart(builder: flatbuffers.Builder) -> None:
    builder.StartObject(5)


def TransposeConvOptionsAddPadding(builder: flatbuffers.Builder, padding: int) -> None:
    builder.PrependInt8Slot(0, padding, 0)


def TransposeConvOptionsAddStrideW(builder: flatbuffers.Builder, stride_w: int) -> None:
    builder.PrependInt32Slot(1, stride_w, 0)


def TransposeConvOptionsAddStrideH(builder: flatbuffers.Builder, stride_h: int) -> None:
    builder.PrependInt32Slot(2, stride_h, 0)


def TransposeConvOptionsAddFusedActivationFunction(
    builder: flatbuffers.Builder,
    fused_activation_function: int,
) -> None:
    builder.PrependInt8Slot(3, fused_activation_function, 0)


def TransposeConvOptionsAddQuantizedBiasType(
    builder: flatbuffers.Builder,
    quantized_bias_type: int,
) -> None:
    builder.PrependInt8Slot(4, quantized_bias_type, 0)


def TransposeConvOptionsEnd(builder: flatbuffers.Builder) -> int:
    return int(builder.EndObject())
