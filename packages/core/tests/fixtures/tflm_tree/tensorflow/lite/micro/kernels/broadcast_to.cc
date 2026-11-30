#include "tensorflow/lite/micro/kernels/kernel_util.h"
namespace tflite {
namespace micro {
TfLiteStatus BroadcastToPrepare(TfLiteContext* context, TfLiteNode* node) {
  TF_LITE_ENSURE(context, shape->type == kTfLiteInt32 || shape->type == kTfLiteInt64);
  TF_LITE_ENSURE_EQ(context, input->type, output->type);
  TF_LITE_ENSURE(context, input->type != kTfLiteString);
  return kTfLiteOk;
}
TfLiteStatus BroadcastToEval(TfLiteContext* context, TfLiteNode* node) {
  reference_ops::BroadcastTo(input->data.raw, output->data.raw, input->type);
  return kTfLiteOk;
}
TFLMRegistration Register_BROADCAST_TO() {
  return tflite::micro::RegisterOp(nullptr, BroadcastToPrepare, BroadcastToEval);
}
}  // namespace micro
}  // namespace tflite
