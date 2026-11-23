"""TFLite v3 FlatBuffer root table: Model."""

from __future__ import annotations

from typing import Any

import flatbuffers
from flatbuffers import encode, number_types, packer, table, util

from edgeforge_core._tflite_schema.Buffer import Buffer
from edgeforge_core._tflite_schema.OperatorCode import OperatorCode
from edgeforge_core._tflite_schema.SubGraph import SubGraph

TFLITE_FILE_IDENTIFIER = b"TFL3"


class Model:
    """FlatBuffer reader view for the root TFLite Model table."""

    __slots__ = ("_tab",)
    _tab: table.Table

    @classmethod
    def GetRootAs(cls, buf: bytes | bytearray, offset: int = 0) -> Model:
        n = int(encode.Get(packer.uoffset, buf, offset))
        x = Model()
        x.Init(buf, n + offset)
        return x

    @classmethod
    def ModelBufferHasIdentifier(
        cls,
        buf: bytes | bytearray,
        offset: int = 0,
        size_prefixed: bool = False,
    ) -> bool:
        return bool(
            util.BufferHasIdentifier(
                buf,
                offset,
                TFLITE_FILE_IDENTIFIER,
                size_prefixed=size_prefixed,
            )
        )

    def Init(self, buf: bytes | bytearray, pos: int) -> None:
        self._tab = table.Table(buf, pos)

    def Version(self) -> int:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(4)))
        if o != 0:
            return int(self._tab.Get(number_types.Uint32Flags, o + int(self._tab.Pos)))
        return 0

    def OperatorCodes(self, j: int) -> OperatorCode | None:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(6)))
        if o != 0:
            x = int(self._tab.Vector(o))
            x += int(number_types.UOffsetTFlags.py_type(j)) * 4
            x = int(self._tab.Indirect(x))
            obj = OperatorCode()
            obj.Init(self._tab.Bytes, x)
            return obj
        return None

    def OperatorCodesLength(self) -> int:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(6)))
        if o != 0:
            return int(self._tab.VectorLen(o))
        return 0

    def OperatorCodesIsNone(self) -> bool:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(6)))
        return o == 0

    def Subgraphs(self, j: int) -> SubGraph | None:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(8)))
        if o != 0:
            x = int(self._tab.Vector(o))
            x += int(number_types.UOffsetTFlags.py_type(j)) * 4
            x = int(self._tab.Indirect(x))
            obj = SubGraph()
            obj.Init(self._tab.Bytes, x)
            return obj
        return None

    def SubgraphsLength(self) -> int:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(8)))
        if o != 0:
            return int(self._tab.VectorLen(o))
        return 0

    def SubgraphsIsNone(self) -> bool:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(8)))
        return o == 0

    def Description(self) -> bytes | None:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(10)))
        if o != 0:
            return bytes(self._tab.String(o + int(self._tab.Pos)))
        return None

    def Buffers(self, j: int) -> Buffer | None:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(12)))
        if o != 0:
            x = int(self._tab.Vector(o))
            x += int(number_types.UOffsetTFlags.py_type(j)) * 4
            x = int(self._tab.Indirect(x))
            obj = Buffer()
            obj.Init(self._tab.Bytes, x)
            return obj
        return None

    def BuffersLength(self) -> int:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(12)))
        if o != 0:
            return int(self._tab.VectorLen(o))
        return 0

    def BuffersIsNone(self) -> bool:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(12)))
        return o == 0

    def MetadataBuffer(self, j: int) -> int:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(14)))
        if o != 0:
            a = int(self._tab.Vector(o))
            elem_off = a + int(number_types.UOffsetTFlags.py_type(j * 4))
            return int(self._tab.Get(number_types.Int32Flags, elem_off))
        return 0

    def MetadataBufferAsNumpy(self) -> Any:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(14)))
        if o != 0:
            return self._tab.GetVectorAsNumpy(number_types.Int32Flags, o)
        return 0

    def MetadataBufferLength(self) -> int:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(14)))
        if o != 0:
            return int(self._tab.VectorLen(o))
        return 0

    def MetadataBufferIsNone(self) -> bool:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(14)))
        return o == 0

    def MetadataLength(self) -> int:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(16)))
        if o != 0:
            return int(self._tab.VectorLen(o))
        return 0

    def MetadataIsNone(self) -> bool:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(16)))
        return o == 0

    def SignatureDefsLength(self) -> int:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(18)))
        if o != 0:
            return int(self._tab.VectorLen(o))
        return 0

    def SignatureDefsIsNone(self) -> bool:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(18)))
        return o == 0


def ModelStart(builder: flatbuffers.Builder) -> None:
    builder.StartObject(8)


def ModelAddVersion(builder: flatbuffers.Builder, version: int) -> None:
    builder.PrependUint32Slot(0, version, 0)


def ModelAddOperatorCodes(builder: flatbuffers.Builder, operator_codes: int) -> None:
    builder.PrependUOffsetTRelativeSlot(
        1,
        number_types.UOffsetTFlags.py_type(operator_codes),
        0,
    )


def ModelStartOperatorCodesVector(builder: flatbuffers.Builder, num_elems: int) -> int:
    return int(builder.StartVector(4, num_elems, 4))


def ModelAddSubgraphs(builder: flatbuffers.Builder, subgraphs: int) -> None:
    builder.PrependUOffsetTRelativeSlot(
        2,
        number_types.UOffsetTFlags.py_type(subgraphs),
        0,
    )


def ModelStartSubgraphsVector(builder: flatbuffers.Builder, num_elems: int) -> int:
    return int(builder.StartVector(4, num_elems, 4))


def ModelAddDescription(builder: flatbuffers.Builder, description: int) -> None:
    builder.PrependUOffsetTRelativeSlot(
        3,
        number_types.UOffsetTFlags.py_type(description),
        0,
    )


def ModelAddBuffers(builder: flatbuffers.Builder, buffers: int) -> None:
    builder.PrependUOffsetTRelativeSlot(
        4,
        number_types.UOffsetTFlags.py_type(buffers),
        0,
    )


def ModelStartBuffersVector(builder: flatbuffers.Builder, num_elems: int) -> int:
    return int(builder.StartVector(4, num_elems, 4))


def ModelAddMetadataBuffer(builder: flatbuffers.Builder, metadata_buffer: int) -> None:
    builder.PrependUOffsetTRelativeSlot(
        5,
        number_types.UOffsetTFlags.py_type(metadata_buffer),
        0,
    )


def ModelStartMetadataBufferVector(builder: flatbuffers.Builder, num_elems: int) -> int:
    return int(builder.StartVector(4, num_elems, 4))


def ModelEnd(builder: flatbuffers.Builder) -> int:
    return int(builder.EndObject())


def FinishModelBuffer(builder: flatbuffers.Builder, root_table: int) -> None:
    """Finalize a TFLite v3 Model buffer with the 'TFL3' file identifier."""
    builder.Finish(root_table, file_identifier=TFLITE_FILE_IDENTIFIER)
