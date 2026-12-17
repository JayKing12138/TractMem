# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from inspect import signature

from hydra import initialize_config_module
from hydra.core.global_hydra import GlobalHydra

if not GlobalHydra.instance().is_initialized():
    # Hydra <1.2 has no version_base keyword. Keep the explicit SAM2 config
    # module on both APIs and preserve the existing 1.2 defaults when supported.
    init_kwargs = {}
    if "version_base" in signature(initialize_config_module).parameters:
        init_kwargs["version_base"] = "1.2"
    initialize_config_module("sam2", **init_kwargs)
