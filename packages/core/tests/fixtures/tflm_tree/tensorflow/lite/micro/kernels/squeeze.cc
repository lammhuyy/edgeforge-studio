#include "tensorflow/lite/micro/kernels/kernel_util.h"
namespace tflite {
namespace micro {
TfLiteStatus SqueezePrepare(TfLiteContext* context, TfLiteNode* node) {
  return kTfLiteOk;
}
TfLiteStatus SqueezeEval(TfLiteContext* context, TfLiteNode* node) {
  const TfLiteEvalTensor* input = tflite::micro::GetEvalInput(context, node, 0);
  if (input->type == kTfLiteString) {
    return kTfLiteError;
  }
  TfLiteEvalTensor* output = tflite::micro::GetEvalOutput(context, node, 0);
  memcpy(output->data.raw, input->data.raw, 4);
  return kTfLiteOk;
}
TFLMRegistration Register_SQUEEZE() {
  return tflite::micro::RegisterOp(nullptr, SqueezePrepare, SqueezeEval);
}
}  // namespace micro
}  // namespace tflite
