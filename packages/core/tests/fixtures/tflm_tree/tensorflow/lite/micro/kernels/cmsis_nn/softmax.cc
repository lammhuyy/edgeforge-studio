#include "Include/arm_nnfunctions.h"

namespace tflite {
// ARM_MATH_DSP accelerated integer softmax.
TfLiteStatus SoftmaxEvalCmsisNn() {
  if (input->type == kTfLiteInt8) {
    arm_softmax_s8(nullptr);
  } else if (input->type == kTfLiteInt16) {
    arm_softmax_s16(nullptr);
  }
  return kTfLiteOk;
}
TFLMRegistration Register_SOFTMAX() {
  return tflite::micro::RegisterOp(nullptr, nullptr, SoftmaxEvalCmsisNn);
}
}  // namespace tflite
