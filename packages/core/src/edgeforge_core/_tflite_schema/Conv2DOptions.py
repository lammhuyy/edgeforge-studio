"""TFLite v3 FlatBuffer table: Conv2DOptions."""

from __future__ import annotations

import flatbuffers
from flatbuffers import encode, number_types, packer, table, util


class Conv2DOptions:
    """FlatBuffer reader view for Conv2DOptions."""

    __slots__ = ("_tab",)
    _tab: table.Table

    @classmethod
    def GetRootAs(cls, buf: bytes | bytearray, offset: int = 0) -> Conv2DOptions:
        n = int(encode.Get(packer.uoffset, buf, offset))
        x = Conv2DOptions()
        x.Init(buf, n + offset)
        return x

    @classmethod
    def Conv2DOptionsBufferHasIdentifier(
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

    def DilationWFactor(self) -> int:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(12)))
        if o != 0:
            return int(self._tab.Get(number_types.Int32Flags, o + int(self._tab.Pos)))
        return 1

    def DilationHFactor(self) -> int:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(14)))
        if o != 0:
            return int(self._tab.Get(number_types.Int32Flags, o + int(self._tab.Pos)))
        return 1

    def QuantizedBiasType(self) -> int:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(16)))
        if o != 0:
            return int(self._tab.Get(number_types.Int8Flags, o + int(self._tab.Pos)))
        return 0


def Conv2DOptionsStart(builder: flatbuffers.Builder) -> None:
    builder.StartObject(7)


def Conv2DOptionsAddPadding(builder: flatbuffers.Builder, padding: int) -> None:
    builder.PrependInt8Slot(0, padding, 0)


def Conv2DOptionsAddStrideW(builder: flatbuffers.Builder, stride_w: int) -> None:
    builder.PrependInt32Slot(1, stride_w, 0)


def Conv2DOptionsAddStrideH(builder: flatbuffers.Builder, stride_h: int) -> None:
    builder.PrependInt32Slot(2, stride_h, 0)


def Conv2DOptionsAddFusedActivationFunction(
    builder: flatbuffers.Builder,
    fused_activation_function: int,
) -> None:
    builder.PrependInt8Slot(3, fused_activation_function, 0)


def Conv2DOptionsAddDilationWFactor(
    builder: flatbuffers.Builder,
    dilation_w_factor: int,
) -> None:
    builder.PrependInt32Slot(4, dilation_w_factor, 1)


def Conv2DOptionsAddDilationHFactor(
    builder: flatbuffers.Builder,
    dilation_h_factor: int,
) -> None:
    builder.PrependInt32Slot(5, dilation_h_factor, 1)


def Conv2DOptionsAddQuantizedBiasType(
    builder: flatbuffers.Builder,
    quantized_bias_type: int,
) -> None:
    builder.PrependInt8Slot(6, quantized_bias_type, 0)


def Conv2DOptionsEnd(builder: flatbuffers.Builder) -> int:
    return int(builder.EndObject())
