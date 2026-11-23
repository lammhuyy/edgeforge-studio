"""TFLite v3 FlatBuffer table: SubGraph."""

from __future__ import annotations

from typing import Any

import flatbuffers
from flatbuffers import encode, number_types, packer, table, util

from edgeforge_core._tflite_schema.Operator import Operator
from edgeforge_core._tflite_schema.Tensor import Tensor


class SubGraph:
    """FlatBuffer reader view for a TFLite SubGraph table."""

    __slots__ = ("_tab",)
    _tab: table.Table

    @classmethod
    def GetRootAs(cls, buf: bytes | bytearray, offset: int = 0) -> SubGraph:
        n = int(encode.Get(packer.uoffset, buf, offset))
        x = SubGraph()
        x.Init(buf, n + offset)
        return x

    @classmethod
    def SubGraphBufferHasIdentifier(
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

    def Tensors(self, j: int) -> Tensor | None:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(4)))
        if o != 0:
            x = int(self._tab.Vector(o))
            x += int(number_types.UOffsetTFlags.py_type(j)) * 4
            x = int(self._tab.Indirect(x))
            obj = Tensor()
            obj.Init(self._tab.Bytes, x)
            return obj
        return None

    def TensorsLength(self) -> int:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(4)))
        if o != 0:
            return int(self._tab.VectorLen(o))
        return 0

    def TensorsIsNone(self) -> bool:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(4)))
        return o == 0

    def Inputs(self, j: int) -> int:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(6)))
        if o != 0:
            a = int(self._tab.Vector(o))
            elem_off = a + int(number_types.UOffsetTFlags.py_type(j * 4))
            return int(self._tab.Get(number_types.Int32Flags, elem_off))
        return 0

    def InputsAsNumpy(self) -> Any:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(6)))
        if o != 0:
            return self._tab.GetVectorAsNumpy(number_types.Int32Flags, o)
        return 0

    def InputsLength(self) -> int:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(6)))
        if o != 0:
            return int(self._tab.VectorLen(o))
        return 0

    def InputsIsNone(self) -> bool:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(6)))
        return o == 0

    def Outputs(self, j: int) -> int:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(8)))
        if o != 0:
            a = int(self._tab.Vector(o))
            elem_off = a + int(number_types.UOffsetTFlags.py_type(j * 4))
            return int(self._tab.Get(number_types.Int32Flags, elem_off))
        return 0

    def OutputsAsNumpy(self) -> Any:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(8)))
        if o != 0:
            return self._tab.GetVectorAsNumpy(number_types.Int32Flags, o)
        return 0

    def OutputsLength(self) -> int:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(8)))
        if o != 0:
            return int(self._tab.VectorLen(o))
        return 0

    def OutputsIsNone(self) -> bool:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(8)))
        return o == 0

    def Operators(self, j: int) -> Operator | None:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(10)))
        if o != 0:
            x = int(self._tab.Vector(o))
            x += int(number_types.UOffsetTFlags.py_type(j)) * 4
            x = int(self._tab.Indirect(x))
            obj = Operator()
            obj.Init(self._tab.Bytes, x)
            return obj
        return None

    def OperatorsLength(self) -> int:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(10)))
        if o != 0:
            return int(self._tab.VectorLen(o))
        return 0

    def OperatorsIsNone(self) -> bool:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(10)))
        return o == 0

    def Name(self) -> bytes | None:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(12)))
        if o != 0:
            return bytes(self._tab.String(o + int(self._tab.Pos)))
        return None

    def DebugMetadataIndex(self) -> int:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(14)))
        if o != 0:
            return int(self._tab.Get(number_types.Int32Flags, o + int(self._tab.Pos)))
        return -1


def SubGraphStart(builder: flatbuffers.Builder) -> None:
    builder.StartObject(6)


def SubGraphAddTensors(builder: flatbuffers.Builder, tensors: int) -> None:
    builder.PrependUOffsetTRelativeSlot(
        0,
        number_types.UOffsetTFlags.py_type(tensors),
        0,
    )


def SubGraphStartTensorsVector(builder: flatbuffers.Builder, num_elems: int) -> int:
    return int(builder.StartVector(4, num_elems, 4))


def SubGraphAddInputs(builder: flatbuffers.Builder, inputs: int) -> None:
    builder.PrependUOffsetTRelativeSlot(
        1,
        number_types.UOffsetTFlags.py_type(inputs),
        0,
    )


def SubGraphStartInputsVector(builder: flatbuffers.Builder, num_elems: int) -> int:
    return int(builder.StartVector(4, num_elems, 4))


def SubGraphAddOutputs(builder: flatbuffers.Builder, outputs: int) -> None:
    builder.PrependUOffsetTRelativeSlot(
        2,
        number_types.UOffsetTFlags.py_type(outputs),
        0,
    )


def SubGraphStartOutputsVector(builder: flatbuffers.Builder, num_elems: int) -> int:
    return int(builder.StartVector(4, num_elems, 4))


def SubGraphAddOperators(builder: flatbuffers.Builder, operators: int) -> None:
    builder.PrependUOffsetTRelativeSlot(
        3,
        number_types.UOffsetTFlags.py_type(operators),
        0,
    )


def SubGraphStartOperatorsVector(builder: flatbuffers.Builder, num_elems: int) -> int:
    return int(builder.StartVector(4, num_elems, 4))


def SubGraphAddName(builder: flatbuffers.Builder, name: int) -> None:
    builder.PrependUOffsetTRelativeSlot(
        4,
        number_types.UOffsetTFlags.py_type(name),
        0,
    )


def SubGraphAddDebugMetadataIndex(
    builder: flatbuffers.Builder,
    debug_metadata_index: int,
) -> None:
    builder.PrependInt32Slot(5, debug_metadata_index, -1)


def SubGraphEnd(builder: flatbuffers.Builder) -> int:
    return int(builder.EndObject())
