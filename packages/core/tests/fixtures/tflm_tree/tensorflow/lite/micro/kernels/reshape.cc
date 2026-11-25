#include "tensorflow/lite/micro/kernels/kernel_util.h"
namespace tflite {
TfLiteStatus ReshapeEval() {
  memcpy(output->data.raw, input->data.raw, 4);
  return kTfLiteOk;
}
TFLMRegistration Register_RESHAPE() {
  return tflite::micro::RegisterOp(nullptr, nullptr, ReshapeEval);
}
}  // namespace tflite
