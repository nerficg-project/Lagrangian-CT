#include <torch/extension.h>
#include "rendering_api.h"
#include "adam.h"
#include "voxelization_api.h"
#include "calibration.h"

namespace rendering_api = lagrangian_ct::rendering;
namespace adam_api = lagrangian_ct::adam;
namespace voxelization_api = lagrangian_ct::voxelization;
namespace calibration_api = lagrangian_ct::calibration;

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &rendering_api::forward_wrapper);
    m.def("backward", &rendering_api::backward_wrapper);
    m.def("adam_step", &adam_api::adam_step_wrapper);
    m.def("voxelize_forward", &voxelization_api::forward_wrapper);
    m.def("voxelize_backward", &voxelization_api::backward_wrapper);
    m.def("geometric_calibration_forward", &calibration_api::geometric_calibration_forward_wrapper);
    m.def("geometric_calibration_backward", &calibration_api::geometric_calibration_backward_wrapper);
    m.def("ct_ppisp_forward", &calibration_api::ct_ppisp_forward_wrapper);
    m.def("ct_ppisp_backward", &calibration_api::ct_ppisp_backward_wrapper);
}
