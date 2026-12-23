#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include <string>
#include <vector>
// Models straight from Blender's .glb files, in sea units (25 cm).
constexpr float MeshScale=4.f;
struct MeshTri {float3 a,e1,e2;unsigned mat;};
struct MeshCorner {unsigned n[3];float uv[6];unsigned char open[4];};   // packed normals, texture coordinates, share of open sky
struct MeshNode {float lo[3];int left;float hi[3];int count;};   // count > 0: leaf, left = first triangle
struct MeshMaterial {float color[3];float rough,metal,glow;int image;};   // image: index of a texture set or -1
struct MeshImage {int size=0,levels=0;std::vector<uchar4> paint,relief;}; // colour + roughness, normal xy + metal, all mips
struct MeshModel {
    std::vector<MeshTri> tris;std::vector<MeshCorner> corners;std::vector<MeshNode> nodes;
    std::vector<MeshMaterial> mats;std::vector<MeshImage> images;
    std::vector<MeshModel> parts;                     // moving pieces: meshes named Oar_..., about their own origin
    std::vector<float3> solid;                        // triangles of meshes named ...Physics
    struct Spot {std::string name;float3 p;};std::vector<Spot> spots;
    const float3* spot(const char* name)const{for(auto& s:spots)if(s.name==name)return &s.p;return nullptr;}
};
struct Picture {int w=0,h=0;std::vector<uint8_t> rgba;};
// The caller supplies the JPEG and PNG decoder. maxSize shrinks larger textures.
typedef bool(*DecodeImage)(const uint8_t* data,size_t bytes,Picture& out);
MeshModel meshLoad(const std::wstring& path,DecodeImage decode,int maxSize);
// Signed distance on a regular grid to the solid, with its open top filled in.
struct HullShape {int nx=0,ny=0,nz=0;float step=0;float3 lo{};std::vector<float> d;float volume=0;};
HullShape meshHull(const std::vector<float3>& solid,float step);
