#pragma once
#include <cuda_runtime.h>
#include <cstddef>
#include <vector>
#include <cstdint>
#include "hull.h"

// An endless sea. X and Z wrap around, so there are no side walls. One tile is
// SeaL x SeaL units and SeaH tall. One unit is a quarter of a metre at world scale.
#ifndef SEA_TILE
#define SEA_TILE 160.f
#endif
constexpr float SeaL=SEA_TILE,SeaH=36.f,SeaDepth=12.f;
constexpr float IslandHigh=19.6f;                         // the lawn of the island above calm water
// The fine zone around the boat. It must divide the tile evenly.
constexpr float ZoneL=32.f,ZoneH=32.f;
// The patch of real water around the island. It stands still around it, along the axes of the sea.
constexpr float PatchL=208.f,PatchH=32.f,PatchFloor=4.f;
constexpr int SeaWaves=16;
// The solver keeps the Dam Break units (gravity 375). One wall second advances
// TimeScale solver seconds, which makes a unit look like 25 cm.
constexpr float SeaGravity=375.f,TimeScale=.32333f;

struct SeaWave { float kx,kz,k,omega,amp,phase; };
struct SeaState { float time=0,storm=0; SeaWave w[SeaWaves]; };
// An oar blade in the water. The impulse is what it gives to the water this step.
struct OarBlade {float3 at{},impulse{};float reach=0,stir=0,drip=0;float3 along{},speed{};};
// Optimization: the fine zone only needs its own water near the surface. This is
// the height, above every spot of the tile, where that water ends and the sea
// takes over. It follows the waves and dips under the boat.
struct SeaFloor {
    const float* map=nullptr;int n=0;float texel=4.f;     // heights on the card, none: down to the seabed
    float x=0,z=0,cap=1e9f,high=-1e9f;                    // stay below cap around x,z. high: no point is higher
    float ox=0,oz=0;                                      // from the tile to the map, zero if the map is the tile
};
#if defined(__CUDACC__) || defined(SEA_CPU)
__device__ inline float floorAt(const SeaFloor& f,float x,float z){
    if(!f.map)return -1000.f;
    float dx=x-f.x,dz=z-f.z;
    dx-=SeaL*rintf(dx*(1.f/SeaL));dz-=SeaL*rintf(dz*(1.f/SeaL));
    const float cap=f.cap+.8f*fmaxf(0.f,sqrtf(dx*dx+dz*dz)-9.f);
    x=(x+f.ox)*(1.f/f.texel)-.5f;z=(z+f.oz)*(1.f/f.texel)-.5f;
    float fx=floorf(x),fz=floorf(z);
    int i=int(fx)%f.n,j=int(fz)%f.n;if(i<0)i+=f.n;if(j<0)j+=f.n;
    const int i1=i+1==f.n?0:i+1,j1=j+1==f.n?0:j+1;
    fx=x-fx;fz=z-fz;
    const float a=(f.map[i+f.n*j]*(1.f-fx)+f.map[i1+f.n*j]*fx)*(1.f-fz)+(f.map[i+f.n*j1]*(1.f-fx)+f.map[i1+f.n*j1]*fx)*fz;
    return fmaxf(1.f,fminf(a,cap));
}
#endif
constexpr float FloorSteep=1.5f;                          // the lower rim is thinner than the sides
// The water surface as the renderer last built it.
struct SeaVolume {const ushort2* data=nullptr;int vr=0,nx=0,ny=0,nz=0;float peak=0;SeaFloor floor{};};
// Distance to the rock on a regular grid, below zero inside, and where the patch lies.
struct RockField {const float* d=nullptr;int n=0,ny=0;float inv=2.f;};
struct Patch {float3 o{},ax{1,0,0},az{0,0,1};float x=0,z=0;float3 drift{};};   // island, its axes, middle of the patch in them, how fast it slides over the sea
#if defined(__CUDACC__) || defined(SEA_CPU)
__device__ inline float rockAt(const RockField& r,float x,float y,float z){
    x=fminf(fmaxf(x*r.inv-.5f,0.f),r.n-1.001f);y=fminf(fmaxf(y*r.inv-.5f,0.f),r.ny-1.001f);z=fminf(fmaxf(z*r.inv-.5f,0.f),r.n-1.001f);
    const int i=int(x),j=int(y),k=int(z);x-=i;y-=j;z-=k;
    const float* q=r.d+i+size_t(r.n)*(k+size_t(r.n)*j);const size_t l=size_t(r.n)*r.n;
    auto flat=[&](const float* a){return (a[0]*(1.f-x)+a[1]*x)*(1.f-z)+(a[r.n]*(1.f-x)+a[r.n+1]*x)*z;};
    return flat(q)*(1.f-y)+flat(q+l)*y;
}
#endif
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
    bool tuned=false;            // Optimization on: same water, less waste
    float top=0;                 // set before a step: highest drawn water, 0 unknown
    float keel=1e9f;             // fine zone only: the floor stays below this near the boat
    SeaFloor floor{};            // fine zone only: as the last step used it
    RockField rock{};            // patch at the island, and the fine zone while it is in there
    bool ashore=false;           // fine zone only: its water comes from the patch at the island
    float3 world{},shift{};      // fine zone only: its middle in the world, and from the tile to the patch
    Patch patch{};
    bool listen=false;           // somebody wants to hear it. Set before a step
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
// host: the sea, or the patch at the island. shift: from the tile to coordinates of the host.
void zoneStep(Sea& s,const Sea& host,const SeaVolume& surface,float3 centre,float wallSeconds,float3 shift=float3{0,0,0});
// The patch of real surf at the island. rock: PatchL wide, PatchH high, see rock.h.
struct RockGrid;
void patchCreate(Sea& s,int R,const RockGrid& rock);
// zone: the fine water around the boat, if it is in here. May be null.
void patchStep(Sea& s,const Sea& sea,const SeaVolume& surface,const Patch& where,float wallSeconds,const Sea* zone=nullptr);
// Places the hull for the next step. distance is only read the first time.
void seaHull(Sea& s,const Hull& h,const float* distance);
void seaStorm(Sea& s,float storm);   // new target, the sea takes a while to follow
SeaHealth seaHealth(const Sea& s);
// What the surface has thrown up since the last call, over squares of HearCell units, row
// by row along X: x is how much water, y how much energy. Counted per volume of water, so
// that it does not depend on R. False if there is nothing new.
constexpr int HearCell=8;
bool seaHear(Sea& s,std::vector<float2>& squares);
std::size_t seaBytes(const Sea& s);
void seaDestroy(Sea& s) noexcept;
// Predicted surface height of the forcing waves, relative to SeaDepth.
float seaSwell(const SeaState& s,float x,float z);
