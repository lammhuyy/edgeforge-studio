#include "Include/arm_nnfunctions.h"

namespace tflite {
// Requires symmetric weights (filter zero_point == 0) and per-channel quantization;
// uses ARM_MATH_DSP SIMD optimizations when available.
TfLiteStatus ConvEvalCmsisNn(TfLiteContext* context, TfLiteNode* node) {
  const TfLiteTensor* filter = GetInput(context, node, 1);
  const TfLiteTensor* bias = GetOptionalInputTensor(context, node, 2);
  TF_LITE_ENSURE_EQ(context, filter->params.zero_point, 0);
  if (input->type == kTfLiteInt8 && (filter->type == kTfLiteInt8 || filter->type == kTfLiteInt4)) {
    // bias->type == kTfLiteInt32
    arm_convolve_wrapper_s8(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                            nullptr, nullptr);
  } else if (input->type == kTfLiteInt16 && filter->type == kTfLiteInt8) {
    // bias->type == kTfLiteInt64 or kTfLiteInt32
    arm_convolve_wrapper_s16(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                             nullptr, nullptr);
  }
  return kTfLiteOk;
}

TFLMRegistration Register_CONV_2D() {
  return tflite::micro::RegisterOp(nullptr, nullptr, ConvEvalCmsisNn);
}
}  // namespace tflite
