from pathlib import Path

import Framework

extension_dir = Path(__file__).parent
__extension_name__ = extension_dir.name
__install_command__ = [
    'pip', 'install',
    str(extension_dir),
    '--no-build-isolation',  # to build the extension using the current environment instead of creating a new one
]

try:
    from .LagrangianCTCudaBackend.torch_bindings.rendering import diff_render, render, RendererSettings, DensityFalloff
    from .LagrangianCTCudaBackend.torch_bindings.adam import FusedAdam
    from .LagrangianCTCudaBackend.torch_bindings.voxelization import diff_voxelize, VoxelizationSettings
    from .LagrangianCTCudaBackend.torch_bindings.calibration import apply_geometric_calibration, apply_ct_ppisp
    __all__ = [
        'diff_render', 'render', 'RendererSettings', 'DensityFalloff',
        'FusedAdam',
        'diff_voxelize', 'VoxelizationSettings',
        'apply_geometric_calibration', 'apply_ct_ppisp',
    ]
except ImportError as e:
    raise Framework.ExtensionError(name=__extension_name__, install_command=__install_command__)
