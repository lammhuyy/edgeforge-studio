#include "Include/arm_nnfunctions.h"

namespace tflite {
// ARM_MATH_DSP accelerated INT8 / INT16 elementwise add.
TfLiteStatus AddEvalCmsisNn() {
  if (input->type == kTfLiteInt8) {
    arm_elementwise_add_s8(nullptr);
  } else if (input->type == kTfLiteInt16) {
    arm_elementwise_add_s16(nullptr);
  }
  return kTfLiteOk;
}
TFLMRegistration Register_ADD() { return tflite::micro::RegisterOp(nullptr, nullptr, AddEvalCmsisNn); }
}  // namespace tflite
