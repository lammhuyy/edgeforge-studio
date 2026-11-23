"""TFLite v3 FlatBuffer table: Operator."""

from __future__ import annotations

from typing import Any

import flatbuffers
from flatbuffers import encode, number_types, packer, table, util


class Operator:
    """FlatBuffer reader view for a TFLite Operator table."""

    __slots__ = ("_tab",)
    _tab: table.Table

    @classmethod
    def GetRootAs(cls, buf: bytes | bytearray, offset: int = 0) -> Operator:
        n = int(encode.Get(packer.uoffset, buf, offset))
        x = Operator()
        x.Init(buf, n + offset)
        return x

    @classmethod
    def OperatorBufferHasIdentifier(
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

    def OpcodeIndex(self) -> int:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(4)))
        if o != 0:
            return int(self._tab.Get(number_types.Uint32Flags, o + int(self._tab.Pos)))
        return 0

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

    def BuiltinOptionsType(self) -> int:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(10)))
        if o != 0:
            return int(self._tab.Get(number_types.Uint8Flags, o + int(self._tab.Pos)))
        return 0

    def BuiltinOptions(self) -> table.Table | None:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(12)))
        if o != 0:
            obj = table.Table(bytearray(), 0)
            self._tab.Union(obj, o)
            return obj
        return None

    def CustomOptions(self, j: int) -> int:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(14)))
        if o != 0:
            a = int(self._tab.Vector(o))
            elem_off = a + int(number_types.UOffsetTFlags.py_type(j * 1))
            return int(self._tab.Get(number_types.Uint8Flags, elem_off))
        return 0

    def CustomOptionsAsNumpy(self) -> Any:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(14)))
        if o != 0:
            return self._tab.GetVectorAsNumpy(number_types.Uint8Flags, o)
        return 0

    def CustomOptionsLength(self) -> int:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(14)))
        if o != 0:
            return int(self._tab.VectorLen(o))
        return 0

    def CustomOptionsIsNone(self) -> bool:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(14)))
        return o == 0

    def CustomOptionsFormat(self) -> int:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(16)))
        if o != 0:
            return int(self._tab.Get(number_types.Int8Flags, o + int(self._tab.Pos)))
        return 0

    def MutatingVariableInputs(self, j: int) -> bool:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(18)))
        if o != 0:
            a = int(self._tab.Vector(o))
            elem_off = a + int(number_types.UOffsetTFlags.py_type(j * 1))
            return bool(self._tab.Get(number_types.BoolFlags, elem_off))
        return False

    def MutatingVariableInputsAsNumpy(self) -> Any:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(18)))
        if o != 0:
            return self._tab.GetVectorAsNumpy(number_types.BoolFlags, o)
        return 0

    def MutatingVariableInputsLength(self) -> int:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(18)))
        if o != 0:
            return int(self._tab.VectorLen(o))
        return 0

    def MutatingVariableInputsIsNone(self) -> bool:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(18)))
        return o == 0

    def Intermediates(self, j: int) -> int:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(20)))
        if o != 0:
            a = int(self._tab.Vector(o))
            elem_off = a + int(number_types.UOffsetTFlags.py_type(j * 4))
            return int(self._tab.Get(number_types.Int32Flags, elem_off))
        return 0

    def IntermediatesAsNumpy(self) -> Any:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(20)))
        if o != 0:
            return self._tab.GetVectorAsNumpy(number_types.Int32Flags, o)
        return 0

    def IntermediatesLength(self) -> int:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(20)))
        if o != 0:
            return int(self._tab.VectorLen(o))
        return 0

    def IntermediatesIsNone(self) -> bool:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(20)))
        return o == 0

    def LargeCustomOptionsOffset(self) -> int:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(22)))
        if o != 0:
            return int(self._tab.Get(number_types.Uint64Flags, o + int(self._tab.Pos)))
        return 0

    def LargeCustomOptionsSize(self) -> int:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(24)))
        if o != 0:
            return int(self._tab.Get(number_types.Uint64Flags, o + int(self._tab.Pos)))
        return 0

    def BuiltinOptions2Type(self) -> int:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(26)))
        if o != 0:
            return int(self._tab.Get(number_types.Uint8Flags, o + int(self._tab.Pos)))
        return 0

    def BuiltinOptions2(self) -> table.Table | None:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(28)))
        if o != 0:
            obj = table.Table(bytearray(), 0)
            self._tab.Union(obj, o)
            return obj
        return None

    def DebugMetadataIndex(self) -> int:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(30)))
        if o != 0:
            return int(self._tab.Get(number_types.Int32Flags, o + int(self._tab.Pos)))
        return -1


def OperatorStart(builder: flatbuffers.Builder) -> None:
    builder.StartObject(14)


def OperatorAddOpcodeIndex(builder: flatbuffers.Builder, opcode_index: int) -> None:
    builder.PrependUint32Slot(0, opcode_index, 0)


def OperatorAddInputs(builder: flatbuffers.Builder, inputs: int) -> None:
    builder.PrependUOffsetTRelativeSlot(
        1,
        number_types.UOffsetTFlags.py_type(inputs),
        0,
    )


def OperatorStartInputsVector(builder: flatbuffers.Builder, num_elems: int) -> int:
    return int(builder.StartVector(4, num_elems, 4))


def OperatorAddOutputs(builder: flatbuffers.Builder, outputs: int) -> None:
    builder.PrependUOffsetTRelativeSlot(
        2,
        number_types.UOffsetTFlags.py_type(outputs),
        0,
    )


def OperatorStartOutputsVector(builder: flatbuffers.Builder, num_elems: int) -> int:
    return int(builder.StartVector(4, num_elems, 4))


def OperatorAddBuiltinOptionsType(
    builder: flatbuffers.Builder,
    builtin_options_type: int,
) -> None:
    builder.PrependUint8Slot(3, builtin_options_type, 0)


def OperatorAddBuiltinOptions(builder: flatbuffers.Builder, builtin_options: int) -> None:
    builder.PrependUOffsetTRelativeSlot(
        4,
        number_types.UOffsetTFlags.py_type(builtin_options),
        0,
    )


def OperatorAddCustomOptions(builder: flatbuffers.Builder, custom_options: int) -> None:
    builder.PrependUOffsetTRelativeSlot(
        5,
        number_types.UOffsetTFlags.py_type(custom_options),
        0,
    )


def OperatorStartCustomOptionsVector(builder: flatbuffers.Builder, num_elems: int) -> int:
    return int(builder.StartVector(1, num_elems, 1))


def OperatorAddCustomOptionsFormat(
    builder: flatbuffers.Builder,
    custom_options_format: int,
) -> None:
    builder.PrependInt8Slot(6, custom_options_format, 0)


def OperatorAddMutatingVariableInputs(
    builder: flatbuffers.Builder,
    mutating_variable_inputs: int,
) -> None:
    builder.PrependUOffsetTRelativeSlot(
        7,
        number_types.UOffsetTFlags.py_type(mutating_variable_inputs),
        0,
    )


def OperatorStartMutatingVariableInputsVector(
    builder: flatbuffers.Builder,
    num_elems: int,
) -> int:
    return int(builder.StartVector(1, num_elems, 1))


def OperatorAddIntermediates(builder: flatbuffers.Builder, intermediates: int) -> None:
    builder.PrependUOffsetTRelativeSlot(
        8,
        number_types.UOffsetTFlags.py_type(intermediates),
        0,
    )


def OperatorStartIntermediatesVector(builder: flatbuffers.Builder, num_elems: int) -> int:
    return int(builder.StartVector(4, num_elems, 4))


def OperatorEnd(builder: flatbuffers.Builder) -> int:
    return int(builder.EndObject())
