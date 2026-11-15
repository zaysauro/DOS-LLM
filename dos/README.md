# DOS runtime (planned)

This directory is reserved for the native inference runtime.

## Target decision

The first real DOS target is 386+ with DPMI/32-bit memory support. A classic 16-bit .COM executable cannot hold a several-hundred-kilobyte model in its single 64 KiB segment. Do not label a DOSBox Windows-host executable as a native DOS build.

## Implementation gates

1. Prove the selected OpenWatcom/DOS extender toolchain with a tiny C program under DOSBox or QEMU.
2. Implement and test a versioned binary model reader with bounds checks and checksums.
3. Port the numerical kernels and compare against Python reference vectors.
4. Measure memory and generation speed in the emulator.
5. Package executable, model, metadata, and license; verify the complete image fits the chosen media target.

No DOS executable is shipped yet. This is deliberate: the host-side model and quantized export format must be stabilized before writing a runtime that could silently misread model tensors.
