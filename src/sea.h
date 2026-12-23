#pragma once
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include "hull.h"

// An endless sea. X and Z wrap around, so there are no side walls. One tile is
// SeaL x SeaL units and SeaH tall. One unit is a quarter of a metre at world scale.
#ifndef SEA_TILE
#define SEA_TILE 160.f
#endif
constexpr float SeaL=SEA_TILE,SeaH=36.f,SeaDepth=12.f;
// The fine zone around the boat. It must divide the tile evenly.
constexpr float ZoneL=32.f,ZoneH=32.f;
constexpr int SeaWaves=16;
// The solver keeps the Dam Break units (gravity 375). One wall second advances
// TimeScale solver seconds, which makes a unit look like 25 cm.
constexpr float SeaGravity=375.f,TimeScale=.32333f;

struct SeaWave { float kx,kz,k,omega,amp,phase; };
struct SeaState { float time=0,storm=0; SeaWave w[SeaWaves]; };
// An oar blade in the water. The impulse is what it gives to the water this step.
struct OarBlade {float3 at{},impulse{};float reach=0,stir=0,drip=0;float3 along{},speed{};};
// The water surface as the renderer last built it.
struct SeaVolume {const ushort2* data=nullptr;int vr=0,nx=0,ny=0,nz=0;};
struct Sea {
    int R=0,count=0,cap=0,frame=0;
    float4 *pos=nullptr,*vel=nullptr,*foamPos=nullptr,*foamVel=nullptr;
    SeaState waves{};
    // Face velocities of the last step: .x moved the markers, .y came after.
    const float2* faces=nullptr;
    int row=0,plane=0,cells=0;
    float cell=0;
    float L=0;                   // repeat length: SeaL, or ZoneL for the fine zone
    const float4* base=nullptr;const float* pressure=nullptr;
    float3 centre{};             // fine zone only: its middle, tile coordinates
    bool fresh=false;            // fine zone only: fill it from the sea first
    OarBlade blade[2]{};         // set before a step
    float felt[10]{};            // per blade: water velocity around it, share under water, spare
    Hull hull{};                 // as the last step saw it
    float push[8]{};             // impulse, turning impulse and wet area of the hull
    void* impl=nullptr;
};
struct SeaHealth { unsigned invalid=0,outside=0,spray=0,spare=0; double px=0,py=0,pz=0,y=0,e=0; float peak=0; };
// R is the number of markers per unit length: 1, 2, 3 or 4.
void seaCreate(Sea& s,int R,float storm);
void seaReset(Sea& s,float storm);
// zone feeds the fine motion around the boat back into the sea. May be null.
void seaStep(Sea& s,float wallSeconds,const Sea* zone=nullptr);
void seaBlades(Sea& s,const OarBlade* two);
void zoneCreate(Sea& s,int R);
void zoneStep(Sea& s,const Sea& sea,const SeaVolume& surface,float3 centre,float wallSeconds);
// Places the hull for the next step. distance is only read the first time.
void seaHull(Sea& s,const Hull& h,const float* distance);
void seaStorm(Sea& s,float storm);   // new target, the sea takes a while to follow
SeaHealth seaHealth(const Sea& s);
std::size_t seaBytes(const Sea& s);
void seaDestroy(Sea& s) noexcept;
// Predicted surface height of the forcing waves, relative to SeaDepth.
float seaSwell(const SeaState& s,float x,float z);
