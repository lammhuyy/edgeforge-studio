namespace tflite {
TfLiteStatus CastEval() {
  if (type == kTfLiteFloat32 || type == kTfLiteInt8 || type == kTfLiteInt16 ||
      type == kTfLiteInt32 || type == kTfLiteUInt8 || type == kTfLiteBool) {
    return kTfLiteOk;
  }
  return kTfLiteError;
}
TFLMRegistration Register_CAST() {
  return tflite::micro::RegisterOp(nullptr, nullptr, CastEval);
}
}  // namespace tflite
