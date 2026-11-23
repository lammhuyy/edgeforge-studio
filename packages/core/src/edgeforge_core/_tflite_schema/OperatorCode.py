"""TFLite v3 FlatBuffer table: OperatorCode."""

from __future__ import annotations

import flatbuffers
from flatbuffers import encode, number_types, packer, table, util


class OperatorCode:
    """FlatBuffer reader view for a TFLite OperatorCode table."""

    __slots__ = ("_tab",)
    _tab: table.Table

    @classmethod
    def GetRootAs(cls, buf: bytes | bytearray, offset: int = 0) -> OperatorCode:
        n = int(encode.Get(packer.uoffset, buf, offset))
        x = OperatorCode()
        x.Init(buf, n + offset)
        return x

    @classmethod
    def OperatorCodeBufferHasIdentifier(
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

    def DeprecatedBuiltinCode(self) -> int:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(4)))
        if o != 0:
            return int(self._tab.Get(number_types.Int8Flags, o + int(self._tab.Pos)))
        return 0

    def CustomCode(self) -> bytes | None:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(6)))
        if o != 0:
            return bytes(self._tab.String(o + int(self._tab.Pos)))
        return None

    def Version(self) -> int:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(8)))
        if o != 0:
            return int(self._tab.Get(number_types.Int32Flags, o + int(self._tab.Pos)))
        return 1

    def BuiltinCode(self) -> int:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(10)))
        if o != 0:
            return int(self._tab.Get(number_types.Int32Flags, o + int(self._tab.Pos)))
        return 0


def OperatorCodeStart(builder: flatbuffers.Builder) -> None:
    builder.StartObject(4)


def OperatorCodeAddDeprecatedBuiltinCode(
    builder: flatbuffers.Builder,
    deprecated_builtin_code: int,
) -> None:
    builder.PrependInt8Slot(0, deprecated_builtin_code, 0)


def OperatorCodeAddCustomCode(builder: flatbuffers.Builder, custom_code: int) -> None:
    builder.PrependUOffsetTRelativeSlot(
        1,
        number_types.UOffsetTFlags.py_type(custom_code),
        0,
    )


def OperatorCodeAddVersion(builder: flatbuffers.Builder, version: int) -> None:
    builder.PrependInt32Slot(2, version, 1)


def OperatorCodeAddBuiltinCode(builder: flatbuffers.Builder, builtin_code: int) -> None:
    builder.PrependInt32Slot(3, builtin_code, 0)


def OperatorCodeEnd(builder: flatbuffers.Builder) -> int:
    return int(builder.EndObject())
