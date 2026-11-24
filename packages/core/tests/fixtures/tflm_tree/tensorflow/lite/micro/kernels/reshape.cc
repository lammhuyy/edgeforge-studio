namespace tflite {
TfLiteStatus ReshapeEval() { return kTfLiteOk; }
TFLMRegistration Register_RESHAPE() {
  return tflite::micro::RegisterOp(nullptr, nullptr, ReshapeEval);
}
}  // namespace tflite
