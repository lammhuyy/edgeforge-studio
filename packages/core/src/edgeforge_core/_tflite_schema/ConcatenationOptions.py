"""TFLite v3 FlatBuffer table: ConcatenationOptions."""

from __future__ import annotations

import flatbuffers
from flatbuffers import encode, number_types, packer, table, util


class ConcatenationOptions:
    """FlatBuffer reader view for ConcatenationOptions."""

    __slots__ = ("_tab",)
    _tab: table.Table

    @classmethod
    def GetRootAs(cls, buf: bytes | bytearray, offset: int = 0) -> ConcatenationOptions:
        n = int(encode.Get(packer.uoffset, buf, offset))
        x = ConcatenationOptions()
        x.Init(buf, n + offset)
        return x

    @classmethod
    def ConcatenationOptionsBufferHasIdentifier(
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

    def Axis(self) -> int:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(4)))
        if o != 0:
            return int(self._tab.Get(number_types.Int32Flags, o + int(self._tab.Pos)))
        return 0

    def FusedActivationFunction(self) -> int:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(6)))
        if o != 0:
            return int(self._tab.Get(number_types.Int8Flags, o + int(self._tab.Pos)))
        return 0


def ConcatenationOptionsStart(builder: flatbuffers.Builder) -> None:
    builder.StartObject(2)


def ConcatenationOptionsAddAxis(builder: flatbuffers.Builder, axis: int) -> None:
    builder.PrependInt32Slot(0, axis, 0)


def ConcatenationOptionsAddFusedActivationFunction(
    builder: flatbuffers.Builder,
    fused_activation_function: int,
) -> None:
    builder.PrependInt8Slot(1, fused_activation_function, 0)


def ConcatenationOptionsEnd(builder: flatbuffers.Builder) -> int:
    return int(builder.EndObject())
