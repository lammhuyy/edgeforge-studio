#include "Include/arm_nnfunctions.h"

namespace tflite {
// ARM_MATH_DSP accelerated integer pooling.
TfLiteStatus AvgPoolEvalCmsisNn(TfLiteContext* context, TfLiteNode* node) {
  if (input->type == kTfLiteInt8) {
    arm_avgpool_s8(nullptr, nullptr, nullptr, nullptr);
  } else if (input->type == kTfLiteInt16) {
    arm_avgpool_s16(nullptr, nullptr, nullptr, nullptr);
  }
  return kTfLiteOk;
}

TfLiteStatus MaxPoolEvalCmsisNn(TfLiteContext* context, TfLiteNode* node) {
  if (input->type == kTfLiteInt8) {
    arm_max_pool_s8(nullptr, nullptr, nullptr, nullptr);
  } else if (input->type == kTfLiteInt16) {
    arm_max_pool_s16(nullptr, nullptr, nullptr, nullptr);
  }
  return kTfLiteOk;
}

TFLMRegistration Register_AVERAGE_POOL_2D() {
  return tflite::micro::RegisterOp(nullptr, nullptr, AvgPoolEvalCmsisNn);
}

TFLMRegistration Register_MAX_POOL_2D() {
  return tflite::micro::RegisterOp(nullptr, nullptr, MaxPoolEvalCmsisNn);
}
}  // namespace tflite
