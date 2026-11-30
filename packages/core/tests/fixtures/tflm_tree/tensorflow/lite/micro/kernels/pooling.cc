namespace tflite {
TfLiteStatus PoolingEval(TfLiteContext* context, TfLiteNode* node) {
  switch (input->type) {
    case kTfLiteFloat32:
    case kTfLiteInt8:
    case kTfLiteInt16:
      return kTfLiteOk;
    default:
      return kTfLiteError;
  }
}

TFLMRegistration Register_AVERAGE_POOL_2D() {
  return tflite::micro::RegisterOp(nullptr, nullptr, PoolingEval);
}

TFLMRegistration Register_MAX_POOL_2D() {
  return tflite::micro::RegisterOp(nullptr, nullptr, PoolingEval);
}
}  // namespace tflite
