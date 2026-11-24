namespace tflite {
TfLiteStatus ConcatenationEval() {
  if (type == kTfLiteFloat32 || type == kTfLiteInt8 || type == kTfLiteInt16 ||
      type == kTfLiteInt32) {
    return kTfLiteOk;
  }
  return kTfLiteError;
}
TFLMRegistration Register_CONCATENATION() {
  return tflite::micro::RegisterOp(nullptr, nullptr, ConcatenationEval);
}
}  // namespace tflite
