"""TFLite v3 FlatBuffer table: ReshapeOptions."""

from __future__ import annotations

from typing import Any

import flatbuffers
from flatbuffers import encode, number_types, packer, table, util


class ReshapeOptions:
    """FlatBuffer reader view for ReshapeOptions."""

    __slots__ = ("_tab",)
    _tab: table.Table

    @classmethod
    def GetRootAs(cls, buf: bytes | bytearray, offset: int = 0) -> ReshapeOptions:
        n = int(encode.Get(packer.uoffset, buf, offset))
        x = ReshapeOptions()
        x.Init(buf, n + offset)
        return x

    @classmethod
    def ReshapeOptionsBufferHasIdentifier(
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

    def NewShape(self, j: int) -> int:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(4)))
        if o != 0:
            a = int(self._tab.Vector(o))
            elem_off = a + int(number_types.UOffsetTFlags.py_type(j * 4))
            return int(self._tab.Get(number_types.Int32Flags, elem_off))
        return 0

    def NewShapeAsNumpy(self) -> Any:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(4)))
        if o != 0:
            return self._tab.GetVectorAsNumpy(number_types.Int32Flags, o)
        return 0

    def NewShapeLength(self) -> int:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(4)))
        if o != 0:
            return int(self._tab.VectorLen(o))
        return 0

    def NewShapeIsNone(self) -> bool:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(4)))
        return o == 0


def ReshapeOptionsStart(builder: flatbuffers.Builder) -> None:
    builder.StartObject(1)


def ReshapeOptionsAddNewShape(builder: flatbuffers.Builder, new_shape: int) -> None:
    builder.PrependUOffsetTRelativeSlot(
        0,
        number_types.UOffsetTFlags.py_type(new_shape),
        0,
    )


def ReshapeOptionsStartNewShapeVector(builder: flatbuffers.Builder, num_elems: int) -> int:
    return int(builder.StartVector(4, num_elems, 4))


def ReshapeOptionsEnd(builder: flatbuffers.Builder) -> int:
    return int(builder.EndObject())
