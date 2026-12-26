#pragma once
#include "sea.h"
#include <string>
#include <vector>

struct SeaCamera { float eye[3]{},right[3]{},up[3]{},fwd[3]{}; float focus=1; };
struct SeaQuality {
    bool path=false;          // ReSTIR path tracing
    int spp=1,bounces=4;
    int dlss=0;               // 0 off, 1 quality, 2 balanced, 3 performance, 4 DLAA
    bool rr=false;            // Ray Reconstruction, needs path tracing and DLSS
    float clarity=1.f;        // how far you can see into the water
    int clouds=0;             // volumetric clouds: 0 off, 1 a layer of them, 2 towers on the horizon, real air and lightning
    int mist=0;               // sea fog: 0 off, 1 light, 2 thick
    int moon=0;               // 0 off, 1 moon, 2 a big one. Rises at dusk
    int sun=0;                // where sun and moon stand: 0 behind the lighthouse, 1 off to the side, over its front
    int rain=0;               // 0 off, 1 light, 2 downpour
    int surf=0;               // waves at the island: 0 pass through it, 1 cheap surf, 2 to 4 real water, finer and finer
    bool plain=false;         // tests only: no path sharing
    int friends=0;            // tests only: neighbours to share paths with, 0 picks
    bool raw=false;           // tests only: skip the noise filter
    float hurry=1.f;          // tests only: clouds this many times faster
};
struct SeaStatus {int w=0,h=0;bool neural=false;std::string problem;};
struct MeshModel;struct SeaModels;         // models that live on the graphics card
struct SeaLine {float3 a{},b{};float length=0;};      // a rope between two places
struct SeaPose {bool on=false;float3 o{},ax{1,0,0},ay{0,1,0},az{0,0,1};};   // local to world
struct SeaFrame {
    int w=0,h=0;
    SeaCamera cam,prev;
    float time=0,storm=1,hour=0;   // hour: 0 gray day, 1 dusk, 2 night
    float swing=0;            // follows look.sun: 0 behind the lighthouse, 1 at the side
    bool reset=true;          // no usable history
    unsigned index=0;
    SeaQuality look;
    float delta=1.f/60;       // seconds of water since the last picture
    SeaModels* models=nullptr;
    SeaPose boat,boat0,land;  // boat0: in the last picture
    SeaPose oar[2],oar0[2];
    const Sea* zone=nullptr;  // fine water around the boat
    const Sea* patch=nullptr; // real surf at the island
    const float* keeper=nullptr;   // the old man's bones, see keeper.h
    SeaPose man,man0;         // what his bones belong to when it is not the boat: the island. man0: in the last picture
    float stands=0;           // 0 his coat as he sits, 1 as he stands
    float3 lamp{};            // where the light is, if there is land
    int lines=0;SeaLine line[2];   // how many ropes hold the boat, 0 or 2
    int still=0;              // pictures since anything last moved
};
struct SeaLook {              // small height maps read back for the camera
    int n=0; float texel=0,peak=0;
    std::vector<float> level,top;
    float height(float x,float z)const;       // smooth water level
    float highest(float x,float z,float r)const;
};
// What the renderer knows about the weather and the shore, for the ears.
struct SeaAir {
    float3 wind{};            // m/s, gusts and all
    int bolts=0;float3 bolt{};float force=0;   // lightning so far. The last one: which way (level), how far in metres, how strong
    float4 shore[16]{};       // cheap surf hitting the rock, by direction seen from the island: how hard, times where (x, z)
};
struct SeaView {
    SeaAir air;bool listen=false;
    SeaLook look; SeaStatus status;
    bool tuned=false;         // Optimization on. Set before viewSurface and viewDraw
    int upset=0;              // how often the surf had to start again because its numbers went wrong
    float swell=0;            // how far the surf lifts the water at most right now
    float blend=0;            // how much of the real water at the island shows, 0 to 1
    SeaLook shoal;            // height maps of that water, from the corner of its patch
    void* impl=nullptr;
};
// Boat, lighthouse and rock. Any may be null.
SeaModels* modelsCreate(const MeshModel* const model[4]);   // boat, lighthouse, rock and, if he is there, the old man
void modelsDestroy(SeaModels*) noexcept;
std::size_t modelsBytes(const SeaModels*);
void viewCreate(SeaView& v,int R);
void viewSize(SeaView& v,int w,int h);
void viewSurface(SeaView& v,const Sea& s,const Sea* zone=nullptr);
// Moves the surf at the island on by dt seconds. Needs land, storm and look of the frame. Call it after viewSurface.
// patch: real water around the island, or null. keep: false fades it out. Go on until blend is zero.
void viewShore(SeaView& v,const SeaFrame& f,float dt,Sea* patch=nullptr,bool keep=true);
SeaVolume viewShoal(const SeaView& v);         // the drawn water at the island, for the fine zone in there
size_t viewPatchBytes(int R);     // what drawing that water takes
SeaVolume viewVolume(const SeaView& v);        // what the fine zone is filled from
// Colour goes to a device buffer of w*h RGBA8 pixels, top row first.
const uchar4* viewDraw(SeaView& v,const Sea& s,const SeaFrame& f);
std::size_t viewBytes(const SeaView& v);
void viewDestroy(SeaView& v) noexcept;
