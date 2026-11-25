#include "tensorflow/lite/micro/kernels/kernel_util.h"
namespace tflite {
namespace micro {
bool HaveSameShapes(const void* a, const void* b) { return a == b; }
void EvalTensorTypeHelper(int t) {
  if (t == kTfLiteFloat32 || t == kTfLiteInt16 || t == kTfLiteInt4 ||
      t == kTfLiteInt8 || t == kTfLiteUInt8) {
    return;
  }
}
}  // namespace micro
}  // namespace tflite
