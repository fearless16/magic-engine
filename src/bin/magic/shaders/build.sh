#!/bin/bash
# Rebuild the .spv files after editing a shader (needs glslc from the Vulkan
# SDK).  The .spv files are committed, so building the engine does not need it.
cd "$(dirname "$0")" && for f in *.comp; do glslc --target-env=vulkan1.3 -O "$f" -o "${f%.comp}.spv" || exit 1; done
