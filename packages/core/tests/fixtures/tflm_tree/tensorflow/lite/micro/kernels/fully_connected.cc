namespace tflite {
TfLiteStatus FullyConnectedEval(TfLiteContext* context, TfLiteNode* node) {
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

TFLMRegistration Register_FULLY_CONNECTED() {
  return tflite::micro::RegisterOp(nullptr, nullptr, FullyConnectedEval);
}
}  // namespace tflite
