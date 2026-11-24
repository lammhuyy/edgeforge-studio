namespace tflite {
TfLiteStatus MulEval() {
  if (type == kTfLiteFloat32 || type == kTfLiteInt8 || type == kTfLiteInt16 ||
      type == kTfLiteInt32) {
    return kTfLiteOk;
  }
  return kTfLiteError;
}
TFLMRegistration Register_MUL() { return tflite::micro::RegisterOp(nullptr, nullptr, MulEval); }
}  // namespace tflite
