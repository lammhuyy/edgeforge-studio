namespace tflite {
TfLiteStatus AddEval() {
  switch (input->type) {
    case kTfLiteFloat32:
    case kTfLiteInt8:
    case kTfLiteInt16:
    case kTfLiteInt32:
      return kTfLiteOk;
    default:
      return kTfLiteError;
  }
}
TFLMRegistration Register_ADD() { return tflite::micro::RegisterOp(nullptr, nullptr, AddEval); }
}  // namespace tflite
