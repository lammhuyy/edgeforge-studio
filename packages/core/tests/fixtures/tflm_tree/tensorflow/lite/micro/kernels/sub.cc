namespace tflite {
TfLiteStatus SubEval() {
  if (type == kTfLiteFloat32 || type == kTfLiteInt8 || type == kTfLiteInt16 ||
      type == kTfLiteInt32) {
    return kTfLiteOk;
  }
  return kTfLiteError;
}
TFLMRegistration Register_SUB() {
  return tflite::micro::RegisterOp(nullptr, nullptr, SubEval);
}
}  // namespace tflite
