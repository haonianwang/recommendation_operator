#pragma once
#if defined(HELIOS_WITH_TENSORFLOW) && HELIOS_WITH_TENSORFLOW
#pragma once
//#include <immintrin.h>
#include "tensorflow/core/framework/op_kernel.h"
#include "tensorflow/core/framework/register_types.h"
#include "tensorflow/core/framework/shape_inference.h"
#include "tensorflow/core/util/work_sharder.h"
#if defined(USE_TF220)
#include "Eigen/Core"
#else
#include "third_party/eigen3/Eigen/Core"
#endif

namespace tensorflow {
namespace functor {

template <typename Device>
void Compute(OpKernelContext* context,
             const std::vector<const float*>& input_ptrs,
             const std::vector<int>& input_lens,
             const std::vector<float*>& output_ptrs, float global_norm,
             float clip_norm, bool inplace);

}  // namespace functor

template <typename Device>
class ClipByGlobalNorm : public OpKernel {
 public:
  explicit ClipByGlobalNorm(OpKernelConstruction* context) : OpKernel(context) {
    OP_REQUIRES_OK(context, context->GetAttr("inplace", &inplace_));
  }

  void Compute(OpKernelContext* context) override {
    VLOG(1) << "In ClipByGlobalNorm Computation";

    auto num_inputs = context->num_inputs() - 2;
    std::vector<const float*> input_ptrs(num_inputs);
    std::vector<int> input_lens(num_inputs);
    std::vector<float*> output_ptrs(num_inputs);
    for (int i = 0; i < num_inputs; ++i) {
      input_ptrs[i] = context->input(i).flat<float>().data();
      input_lens[i] = context->input(i).NumElements();
      Tensor* temp;
      if (inplace_) {
        Tensor* output = nullptr;
        CHECK(context
                  ->forward_input_or_allocate_output(
                      {i}, i, context->input(i).shape(), &output)
                  .ok());
        output_ptrs[i] = output->flat<float>().data();
        // is this legal? disable for safety issue
        // context->set_output(i, context->input(i));
        // Tensor output = context->input(i);
        // output_ptrs[i] = output.flat<float>().data();
      } else {
        OP_REQUIRES_OK(context, context->allocate_output(
                                    i, context->input(i).shape(), &temp));
        output_ptrs[i] = temp->flat<float>().data();
      }
    }
    float global_norm = context->input(num_inputs).flat<float>().data()[0];
    float clip_norm = context->input(num_inputs + 1).scalar<float>()();
    // LOG(INFO) << "using global norm " << global_norm << " clip_norm " <<
    // clip_norm; if global_norm > clip_norm
    functor::Compute<Device>(context, input_ptrs, input_lens, output_ptrs,
                             global_norm, clip_norm, inplace_);
  }

 private:
  bool inplace_ = false;
};

}  // namespace tensorflow

#endif
