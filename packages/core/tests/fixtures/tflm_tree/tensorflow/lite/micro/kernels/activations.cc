namespace tflite {
TfLiteStatus ReluEval() {
  if (type == kTfLiteFloat32 || type == kTfLiteInt8 || type == kTfLiteInt16) {
    return kTfLiteOk;
  }
  return kTfLiteError;
}
TFLMRegistration Register_RELU() {
  return tflite::micro::RegisterOp(nullptr, nullptr, ReluEval);
}
}  // namespace tflite
