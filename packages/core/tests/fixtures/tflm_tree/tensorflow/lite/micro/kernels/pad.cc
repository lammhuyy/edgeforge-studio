namespace tflite {
TfLiteStatus PadEval() {
  if (type == kTfLiteFloat32 || type == kTfLiteInt8 || type == kTfLiteInt16 ||
      type == kTfLiteInt32) {
    return kTfLiteOk;
  }
  return kTfLiteError;
}
TFLMRegistration Register_PAD() {
  return tflite::micro::RegisterOp(nullptr, nullptr, PadEval);
}
}  // namespace tflite
