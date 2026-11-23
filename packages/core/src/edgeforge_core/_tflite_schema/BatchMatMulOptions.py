"""TFLite v3 FlatBuffer table: BatchMatMulOptions."""

from __future__ import annotations

import flatbuffers
from flatbuffers import encode, number_types, packer, table, util


class BatchMatMulOptions:
    """FlatBuffer reader view for BatchMatMulOptions."""

    __slots__ = ("_tab",)
    _tab: table.Table

    @classmethod
    def GetRootAs(cls, buf: bytes | bytearray, offset: int = 0) -> BatchMatMulOptions:
        n = int(encode.Get(packer.uoffset, buf, offset))
        x = BatchMatMulOptions()
        x.Init(buf, n + offset)
        return x

    @classmethod
    def BatchMatMulOptionsBufferHasIdentifier(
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

    def AdjX(self) -> bool:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(4)))
        if o != 0:
            return bool(self._tab.Get(number_types.BoolFlags, o + int(self._tab.Pos)))
        return False

    def AdjY(self) -> bool:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(6)))
        if o != 0:
            return bool(self._tab.Get(number_types.BoolFlags, o + int(self._tab.Pos)))
        return False

    def AsymmetricQuantizeInputs(self) -> bool:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(8)))
        if o != 0:
            return bool(self._tab.Get(number_types.BoolFlags, o + int(self._tab.Pos)))
        return False


def BatchMatMulOptionsStart(builder: flatbuffers.Builder) -> None:
    builder.StartObject(3)


def BatchMatMulOptionsAddAdjX(builder: flatbuffers.Builder, adj_x: bool) -> None:
    builder.PrependBoolSlot(0, adj_x, 0)


def BatchMatMulOptionsAddAdjY(builder: flatbuffers.Builder, adj_y: bool) -> None:
    builder.PrependBoolSlot(1, adj_y, 0)


def BatchMatMulOptionsAddAsymmetricQuantizeInputs(
    builder: flatbuffers.Builder,
    asymmetric_quantize_inputs: bool,
) -> None:
    builder.PrependBoolSlot(2, asymmetric_quantize_inputs, 0)


def BatchMatMulOptionsEnd(builder: flatbuffers.Builder) -> int:
    return int(builder.EndObject())
