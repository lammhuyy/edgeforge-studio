#include "tensorflow/lite/micro/kernels/kernel_util.h"
namespace tflite {
namespace micro {
void ExtractShape(const TfLiteEvalTensor* input, int32_t* output_data) {
  for (int i = 0; i < input->dims->size; ++i) {
    output_data[i] = input->dims->data[i];
  }
}
TfLiteStatus ShapeEval(TfLiteContext* context, TfLiteNode* node) {
  const TfLiteEvalTensor* input = tflite::micro::GetEvalInput(context, node, 0);
  TfLiteEvalTensor* output = tflite::micro::GetEvalOutput(context, node, 0);
  if (output->type != kTfLiteInt32) {
    return kTfLiteError;
  } else {
    ExtractShape(input, tflite::micro::GetTensorData<int32_t>(output));
  }
  return kTfLiteOk;
}
TFLMRegistration Register_SHAPE() {
  return tflite::micro::RegisterOp(nullptr, nullptr, ShapeEval);
}
}  // namespace micro
}  // namespace tflite
