namespace tflite {
TfLiteStatus ConvCommonCheck(TfLiteType input_type, TfLiteType filter_type) {
  if (input_type == kTfLiteFloat32 || input_type == kTfLiteInt8 ||
      input_type == kTfLiteInt16) {
    return kTfLiteOk;
  }
  return kTfLiteError;
}
}  // namespace tflite
