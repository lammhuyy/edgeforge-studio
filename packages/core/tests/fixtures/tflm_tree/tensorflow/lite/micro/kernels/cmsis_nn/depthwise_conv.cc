#include "Include/arm_nnfunctions.h"

namespace tflite {
// Symmetric weights (zero_point == 0), per-channel quantization, ARM_MATH_DSP accelerated.
TfLiteStatus DepthwiseConvEvalCmsisNn(TfLiteContext* context, TfLiteNode* node) {
  const TfLiteTensor* filter = GetInput(context, node, 1);
  const TfLiteTensor* bias = GetOptionalInputTensor(context, node, 2);
  TF_LITE_ENSURE_EQ(context, filter->params.zero_point, 0);
  if (input->type == kTfLiteInt8 && filter->type == kTfLiteInt8) {
    // bias->type == kTfLiteInt32
    arm_depthwise_conv_wrapper_s8(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                      nullptr, nullptr, nullptr, nullptr);
  } else if (input->type == kTfLiteInt16 && filter->type == kTfLiteInt8) {
    // bias->type == kTfLiteInt64 or kTfLiteInt32
    arm_depthwise_conv_wrapper_s16(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                       nullptr, nullptr, nullptr, nullptr);
  }
  return kTfLiteOk;
}

TFLMRegistration Register_DEPTHWISE_CONV_2D() {
  return tflite::micro::RegisterOp(nullptr, nullptr, DepthwiseConvEvalCmsisNn);
}
}  // namespace tflite
