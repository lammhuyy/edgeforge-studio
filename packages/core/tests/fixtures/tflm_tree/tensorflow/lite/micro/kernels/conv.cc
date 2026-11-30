namespace tflite {
TfLiteStatus ConvEval(TfLiteContext* context, TfLiteNode* node) {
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

TFLMRegistration Register_CONV_2D() {
  return tflite::micro::RegisterOp(nullptr, nullptr, ConvEval);
}
}  // namespace tflite
