#ifndef TENSORFLOW_LITE_MICRO_KERNELS_KERNEL_UTIL_H_
#define TENSORFLOW_LITE_MICRO_KERNELS_KERNEL_UTIL_H_
namespace tflite {
namespace micro {
bool HaveSameShapes(const void* a, const void* b);
}  // namespace micro
}  // namespace tflite
#endif
