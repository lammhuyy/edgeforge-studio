#include "Include/arm_nnfunctions.h"

namespace tflite {
// Symmetric weights (zero_point == 0), ARM_MATH_DSP SIMD accelerated.
TfLiteStatus FullyConnectedEvalCmsisNn(TfLiteContext* context, TfLiteNode* node) {
  const TfLiteTensor* weights = GetInput(context, node, 1);
  const TfLiteTensor* bias = GetOptionalInputTensor(context, node, 2);
  TF_LITE_ENSURE_EQ(context, weights->params.zero_point, 0);
  if (input->type == kTfLiteInt8 && (weights->type == kTfLiteInt8 || weights->type == kTfLiteInt4)) {
    // bias->type == kTfLiteInt32
    arm_fully_connected_wrapper_s8(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                   nullptr, nullptr);
  } else if (input->type == kTfLiteInt16 && weights->type == kTfLiteInt8) {
    // bias->type == kTfLiteInt64 or kTfLiteInt32
    arm_fully_connected_wrapper_s16(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                    nullptr, nullptr);
  }
  return kTfLiteOk;
}

TFLMRegistration Register_FULLY_CONNECTED() {
  return tflite::micro::RegisterOp(nullptr, nullptr, FullyConnectedEvalCmsisNn);
}
}  // namespace tflite
