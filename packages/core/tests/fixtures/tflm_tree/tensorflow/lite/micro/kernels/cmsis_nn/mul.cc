#include "Include/arm_nnfunctions.h"

namespace tflite {
// ARM_MATH_DSP accelerated INT8 / INT16 elementwise mul.
TfLiteStatus MulEvalCmsisNn() {
  if (input->type == kTfLiteInt8) {
    arm_elementwise_mul_s8(nullptr);
  } else if (input->type == kTfLiteInt16) {
    arm_elementwise_mul_s16(nullptr);
  }
  return kTfLiteOk;
}
TFLMRegistration Register_MUL() { return tflite::micro::RegisterOp(nullptr, nullptr, MulEvalCmsisNn); }
}  // namespace tflite
