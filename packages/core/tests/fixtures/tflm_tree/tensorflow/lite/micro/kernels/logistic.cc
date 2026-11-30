namespace tflite {
TfLiteStatus LogisticEval() {
  if (type == kTfLiteFloat32 || type == kTfLiteInt8 || type == kTfLiteInt16) {
    return kTfLiteOk;
  }
  return kTfLiteError;
}
TFLMRegistration Register_LOGISTIC() {
  return tflite::micro::RegisterOp(nullptr, nullptr, LogisticEval);
}
}  // namespace tflite
