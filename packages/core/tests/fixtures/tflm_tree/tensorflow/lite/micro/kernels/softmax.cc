namespace tflite {
TfLiteStatus SoftmaxEval() {
  if (type == kTfLiteFloat32 || type == kTfLiteInt8 || type == kTfLiteInt16) {
    return kTfLiteOk;
  }
  return kTfLiteError;
}
TFLMRegistration Register_SOFTMAX() {
  return tflite::micro::RegisterOp(nullptr, nullptr, SoftmaxEval);
}
}  // namespace tflite
