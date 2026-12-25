#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-2-Clause-Patent
"""Compile objc/NativeAdrenoMetalV2/NativeMetalXR10.metal into NativeMetalXR10Kernels.h beside it (on a Mac with the Metal toolchain)."""
import os
import subprocess
import tempfile

here = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'objc', 'NativeAdrenoMetalV2')
with tempfile.TemporaryDirectory() as tmp:
    out = os.path.join(tmp, 'xr10.metallib')
    subprocess.run(['xcrun', '--sdk', 'iphoneos', 'metal', '-std=ios-metal2.3', '-target', 'air64-apple-ios17.0', '-Os', '-Wall', '-Werror',
                    '-o', out, os.path.join(here, 'NativeMetalXR10.metal')], check=True)
    data = open(out, 'rb').read()
rows = '\n'.join('    ' + ''.join('0x%02x,' % b for b in data[i:i + 26]) for i in range(0, len(data), 26))
with open(os.path.join(here, 'NativeMetalXR10Kernels.h'), 'w') as f:
    f.write('// SPDX-License-Identifier: BSD-2-Clause-Patent\n// NativeMetalXR10.metal compiled by tools/xr10_kernels.py: do not edit.\n'
            '#pragma once\nstatic const unsigned char kNMXR10Kernels[] = {\n' + rows + '\n};\n')
print(len(data), 'bytes')
