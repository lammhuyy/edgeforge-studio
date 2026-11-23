"""TFLite v3 FlatBuffer table: Buffer."""

from __future__ import annotations

from typing import Any

import flatbuffers
from flatbuffers import encode, number_types, packer, table, util


class Buffer:
    """FlatBuffer reader view for a TFLite Buffer table."""

    __slots__ = ("_tab",)
    _tab: table.Table

    @classmethod
    def GetRootAs(cls, buf: bytes | bytearray, offset: int = 0) -> Buffer:
        n = int(encode.Get(packer.uoffset, buf, offset))
        x = Buffer()
        x.Init(buf, n + offset)
        return x

    @classmethod
    def BufferBufferHasIdentifier(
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

    def Data(self, j: int) -> int:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(4)))
        if o != 0:
            a = int(self._tab.Vector(o))
            elem_off = a + int(number_types.UOffsetTFlags.py_type(j * 1))
            return int(self._tab.Get(number_types.Uint8Flags, elem_off))
        return 0

    def DataAsNumpy(self) -> Any:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(4)))
        if o != 0:
            return self._tab.GetVectorAsNumpy(number_types.Uint8Flags, o)
        return 0

    def DataLength(self) -> int:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(4)))
        if o != 0:
            return int(self._tab.VectorLen(o))
        return 0

    def DataIsNone(self) -> bool:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(4)))
        return o == 0

    def Offset(self) -> int:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(6)))
        if o != 0:
            return int(self._tab.Get(number_types.Uint64Flags, o + int(self._tab.Pos)))
        return 0

    def Size(self) -> int:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(8)))
        if o != 0:
            return int(self._tab.Get(number_types.Uint64Flags, o + int(self._tab.Pos)))
        return 0


def BufferStart(builder: flatbuffers.Builder) -> None:
    builder.StartObject(3)


def BufferAddData(builder: flatbuffers.Builder, data: int) -> None:
    builder.PrependUOffsetTRelativeSlot(
        0,
        number_types.UOffsetTFlags.py_type(data),
        0,
    )


def BufferStartDataVector(builder: flatbuffers.Builder, num_elems: int) -> int:
    return int(builder.StartVector(1, num_elems, 1))


def BufferAddOffset(builder: flatbuffers.Builder, offset: int) -> None:
    builder.PrependUint64Slot(1, offset, 0)


def BufferAddSize(builder: flatbuffers.Builder, size: int) -> None:
    builder.PrependUint64Slot(2, size, 0)


def BufferEnd(builder: flatbuffers.Builder) -> int:
    return int(builder.EndObject())
