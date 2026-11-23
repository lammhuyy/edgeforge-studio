"""TFLite v3 FlatBuffer table: FullyConnectedOptions."""

from __future__ import annotations

import flatbuffers
from flatbuffers import encode, number_types, packer, table, util


class FullyConnectedOptions:
    """FlatBuffer reader view for FullyConnectedOptions."""

    __slots__ = ("_tab",)
    _tab: table.Table

    @classmethod
    def GetRootAs(cls, buf: bytes | bytearray, offset: int = 0) -> FullyConnectedOptions:
        n = int(encode.Get(packer.uoffset, buf, offset))
        x = FullyConnectedOptions()
        x.Init(buf, n + offset)
        return x

    @classmethod
    def FullyConnectedOptionsBufferHasIdentifier(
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

    def FusedActivationFunction(self) -> int:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(4)))
        if o != 0:
            return int(self._tab.Get(number_types.Int8Flags, o + int(self._tab.Pos)))
        return 0

    def WeightsFormat(self) -> int:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(6)))
        if o != 0:
            return int(self._tab.Get(number_types.Int8Flags, o + int(self._tab.Pos)))
        return 0

    def KeepNumDims(self) -> bool:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(8)))
        if o != 0:
            return bool(self._tab.Get(number_types.BoolFlags, o + int(self._tab.Pos)))
        return False

    def AsymmetricQuantizeInputs(self) -> bool:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(10)))
        if o != 0:
            return bool(self._tab.Get(number_types.BoolFlags, o + int(self._tab.Pos)))
        return False

    def QuantizedBiasType(self) -> int:
        o = int(number_types.UOffsetTFlags.py_type(self._tab.Offset(12)))
        if o != 0:
            return int(self._tab.Get(number_types.Int8Flags, o + int(self._tab.Pos)))
        return 0


def FullyConnectedOptionsStart(builder: flatbuffers.Builder) -> None:
    builder.StartObject(5)


def FullyConnectedOptionsAddFusedActivationFunction(
    builder: flatbuffers.Builder,
    fused_activation_function: int,
) -> None:
    builder.PrependInt8Slot(0, fused_activation_function, 0)


def FullyConnectedOptionsAddWeightsFormat(
    builder: flatbuffers.Builder,
    weights_format: int,
) -> None:
    builder.PrependInt8Slot(1, weights_format, 0)


def FullyConnectedOptionsAddKeepNumDims(
    builder: flatbuffers.Builder,
    keep_num_dims: bool,
) -> None:
    builder.PrependBoolSlot(2, keep_num_dims, 0)


def FullyConnectedOptionsAddAsymmetricQuantizeInputs(
    builder: flatbuffers.Builder,
    asymmetric_quantize_inputs: bool,
) -> None:
    builder.PrependBoolSlot(3, asymmetric_quantize_inputs, 0)


def FullyConnectedOptionsAddQuantizedBiasType(
    builder: flatbuffers.Builder,
    quantized_bias_type: int,
) -> None:
    builder.PrependInt8Slot(4, quantized_bias_type, 0)


def FullyConnectedOptionsEnd(builder: flatbuffers.Builder) -> int:
    return int(builder.EndObject())
