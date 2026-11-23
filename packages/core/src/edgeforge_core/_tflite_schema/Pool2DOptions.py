"""TFLite v3 FlatBuffer table: Pool2DOptions."""

from __future__ import annotations

import flatbuffers
from flatbuffers import encode, number_types, packer, table, util


class Pool2DOptions:
    """FlatBuffer reader view for Pool2DOptions."""

    __slots__ = ("_tab",)
    _tab: table.Table

    @classmethod
    def GetRootAs(cls, buf: bytes | bytearray, offset: int = 0) -> Pool2DOptions:
        n = int(encode.Get(packer.uoffset, buf, offset))
        x = Pool2DOptions()
        x.Init(buf, n + offset)
        return x

    @classmethod
    def Pool2DOptionsBufferHasIdentifier(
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

    def FilterWidth(self) -> int:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(10)))
        if o != 0:
            return int(self._tab.Get(number_types.Int32Flags, o + int(self._tab.Pos)))
        return 0

    def FilterHeight(self) -> int:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(12)))
        if o != 0:
            return int(self._tab.Get(number_types.Int32Flags, o + int(self._tab.Pos)))
        return 0

    def FusedActivationFunction(self) -> int:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(14)))
        if o != 0:
            return int(self._tab.Get(number_types.Int8Flags, o + int(self._tab.Pos)))
        return 0


def Pool2DOptionsStart(builder: flatbuffers.Builder) -> None:
    builder.StartObject(6)


def Pool2DOptionsAddPadding(builder: flatbuffers.Builder, padding: int) -> None:
    builder.PrependInt8Slot(0, padding, 0)


def Pool2DOptionsAddStrideW(builder: flatbuffers.Builder, stride_w: int) -> None:
    builder.PrependInt32Slot(1, stride_w, 0)


def Pool2DOptionsAddStrideH(builder: flatbuffers.Builder, stride_h: int) -> None:
    builder.PrependInt32Slot(2, stride_h, 0)


def Pool2DOptionsAddFilterWidth(builder: flatbuffers.Builder, filter_width: int) -> None:
    builder.PrependInt32Slot(3, filter_width, 0)


def Pool2DOptionsAddFilterHeight(builder: flatbuffers.Builder, filter_height: int) -> None:
    builder.PrependInt32Slot(4, filter_height, 0)


def Pool2DOptionsAddFusedActivationFunction(
    builder: flatbuffers.Builder,
    fused_activation_function: int,
) -> None:
    builder.PrependInt8Slot(5, fused_activation_function, 0)


def Pool2DOptionsEnd(builder: flatbuffers.Builder) -> int:
    return int(builder.EndObject())
