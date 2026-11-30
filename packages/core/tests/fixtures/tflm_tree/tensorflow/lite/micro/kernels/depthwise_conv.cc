namespace tflite {
TfLiteStatus DepthwiseConvEval(TfLiteContext* context, TfLiteNode* node) {
  if (input->type == kTfLiteFloat32 || input->type == kTfLiteInt8 ||
      input->type == kTfLiteInt16 || bias->type == kTfLiteInt32) {
    return kTfLiteOk;
  }
  return kTfLiteError;
}

TFLMRegistration Register_DEPTHWISE_CONV_2D() {
  return tflite::micro::RegisterOp(nullptr, nullptr, DepthwiseConvEval);
}
}  // namespace tflite
