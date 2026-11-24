namespace tflite {
TfLiteStatus QuantizeEval() {
  if (type == kTfLiteFloat32 || type == kTfLiteInt8 || type == kTfLiteInt16 ||
      type == kTfLiteUInt8) {
    return kTfLiteOk;
  }
  return kTfLiteError;
}
TFLMRegistration Register_QUANTIZE() {
  return tflite::micro::RegisterOp(nullptr, nullptr, QuantizeEval);
}
}  // namespace tflite
