#pragma once
#include <cstddef>
// NVIDIA DLSS Super Resolution, DLAA and Ray Reconstruction for the CUDA
// renderer. Kernels write the inputs straight into GPU memory that Direct3D
// shares. No picture ever passes through the CPU.
struct Neural;
struct NeuralIO {
    // colour, depth, motion, normal + roughness, diffuse, specular, hit distance
    void* in[7]{};
    std::size_t pitch[7]{};
    const void* out=nullptr;
    std::size_t outPitch=0;
};
struct NeuralCamera {
    float eye[3]{},right[3]{},up[3]{},fwd[3]{};
    float focus=0;            // in output pixels
    float jx=0,jy=0,ms=16;    // image shift in input pixels, milliseconds
    bool reset=false;
};
Neural* neuralCreate();       // uses the current CUDA device
void neuralDestroy(Neural*) noexcept;
// mode: 1 quality, 2 balanced, 3 performance, 4 DLAA. Returns the size to draw.
void neuralConfigure(Neural*,int mode,bool rr,int outW,int outH,int& w,int& h);
NeuralIO neuralIO(const Neural*);
void neuralRun(Neural*,const NeuralCamera&);
std::size_t neuralBytes(const Neural*) noexcept;
