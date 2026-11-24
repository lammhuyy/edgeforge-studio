namespace tflite {
TfLiteStatus DequantizeEval() {
  if (type == kTfLiteFloat32 || type == kTfLiteInt8 || type == kTfLiteInt16 ||
      type == kTfLiteUInt8) {
    return kTfLiteOk;
  }
  return kTfLiteError;
}
TFLMRegistration Register_DEQUANTIZE() {
  return tflite::micro::RegisterOp(nullptr, nullptr, DequantizeEval);
}
}  // namespace tflite
