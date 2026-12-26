// Ocean renderer. Water becomes a density volume whose texture wraps in X and
// Z, so one simulated tile continues to the horizon at no extra memory.
#include "view.h"
#include "mesh.h"
#include "surf.h"
#include "timing.h"
#ifndef SEA_CPU
#include <cuda_fp16.h>
#include "dlss.h"
#endif
#include <algorithm>
#include <atomic>
#include <cmath>
#include <chrono>
#include <cstring>
#include <future>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace {
constexpr int NT=256,MaxMips=8;
constexpr float Iso=.46f,Far=2400.f;
constexpr int RN=512,RipLevels=9,RipMaps=2;
// Two repeating wind-ripple maps. Their sizes share no common multiple with
// each other or the sea tile. Together they cover 2.5 m down to 1.3 cm.
constexpr float RipWide=61.3f,RipFine=13.7f;
inline int blocks(int n){return (n+NT-1)/NT;}
inline void check(cudaError_t e,const char* label){
    if(e!=cudaSuccess)throw std::runtime_error(std::string("CUDA view: ")+label+" ("+cudaGetErrorString(e)+")");
}
#define DEV __device__ __forceinline__
__host__ __device__ inline float3 operator+(float3 a,float3 b){return make_float3(a.x+b.x,a.y+b.y,a.z+b.z);}
DEV float3 operator-(float3 a,float3 b){return make_float3(a.x-b.x,a.y-b.y,a.z-b.z);}
DEV float3 operator*(float3 a,float3 b){return make_float3(a.x*b.x,a.y*b.y,a.z*b.z);}
DEV float3 operator*(float3 a,float b){return make_float3(a.x*b,a.y*b,a.z*b);}
DEV float dot3(float3 a,float3 b){return a.x*b.x+a.y*b.y+a.z*b.z;}
DEV float3 unit(float3 a){return a*rsqrtf(fmaxf(1e-12f,dot3(a,a)));}
DEV float3 mix(float3 a,float3 b,float t){return a+(b-a)*t;}
DEV float mixf(float a,float b,float t){return a+(b-a)*t;}
DEV float ramp(float a,float b,float x){x=__saturatef((x-a)/(b-a));return x*x*(3.f-2.f*x);}
DEV int wrap(int i,int n){i%=n;return i<0?i+n:i;}

// The surf around the island, seen from above in the axes of the island.
struct ShoreMap {
    const float4* map;                  // rise of the water, foam, level. Null: no surf
    const float2* wet;                  // how high the rock is wet, and the film that runs down it
    const float* rise;                  // highest rise around each block
    float3 o,ax,az;float x,z;           // where the island is, and the corner of the map
    // Real surf: a patch of water of its own, drawn in place of the sea it covers.
    int real,vr,nn,nh;float cx,cz;      // on, voxels per unit, voxels across and up, corner of the patch in the world
    float mix;                          // fades it in
    const float *level,*tall;           // its height, and the highest water in and around each block
#ifdef SEA_CPU
    const ushort2* water;
#else
    cudaTextureObject_t water;
#endif
};
constexpr int PatchBlocks=26;           // 8 units each
// Heights of blocks twice, four and eight times as wide follow those of the smallest, so a
// ray can take large steps over calm water next to a splash.
constexpr int RiseLevels=3,TallLevels=4;
constexpr int blocksAt(int n,int level){for(;level>0;level--)n=(n+1)/2;return n;}
constexpr int blocksBefore(int n,int level){int a=0;for(int k=0;k<level;k++){a+=n*n;n=(n+1)/2;}return a;}
struct Field {
    int vr,nx,ny,nz,plane,mips;
    int offset[MaxMips],size[MaxMips];
    int tall;                           // rows that can hold water, the rest is air
    float texel,peak;
    const float *level,*top;
    const float4* ripples;
    int ripOffset[RipLevels],ripStride;
#ifdef SEA_CPU
    const ushort2* volume;
#else
    cudaTextureObject_t volume;
#endif
    // The fine zone around the boat, drawn in place of the sea it covers.
    int near,nvr,nn,nh;                 // on, voxels per unit, voxels across and up
    float3 mid,real;                    // its middle in the tile, and at the actual boat
    int ashore;                         // it belongs to the patch at the island, so no copies of it
#ifdef SEA_CPU
    const ushort2* fine;
#else
    cudaTextureObject_t fine;
#endif
    SeaFloor floor;                     // where the fine water ends below
    float crest;                        // highest water anywhere, with the surf
    ShoreMap surf;
};
// The same sea with nothing going on at the island. Ray programs built for it carry no
// surf at all, which makes them faster.
struct CalmField:Field{CalmField(const Field& f):Field(f){}};
template<class Waters> constexpr bool Rolling=true;
template<> constexpr bool Rolling<CalmField> =false;
// How much of the picture here comes from the fine zone, seen from above.
DEV float across(const Field& f,float3 p){
    if(!f.near)return 0.f;
    float x=p.x-f.mid.x,z=p.z-f.mid.z;
    if(f.ashore){x=p.x-f.real.x;z=p.z-f.real.z;}
    else{x-=SeaL*rintf(x*(1.f/SeaL));z-=SeaL*rintf(z*(1.f/SeaL));}
    return ramp(1.2f,3.4f,.5f*ZoneL-fmaxf(fabsf(x),fabsf(z)));
}
// And with its floor. Deeper water is drawn from the sea.
DEV float fineness(const Field& f,float3 p){
    const float b=across(f,p);
    if(b<=0.f||!f.floor.map||p.y>=f.floor.high)return b;
    if(f.ashore){p.x+=f.mid.x-f.real.x;p.z+=f.mid.z-f.real.z;}
    return b*ramp(1.6f,3.6f,(p.y-floorAt(f.floor,p.x,p.z))*FloorSteep);
}
// x = water fraction, y = foam fraction times water fraction
DEV float2 seaWater(const Field& f,float3 p){
#ifdef SEA_CPU
    float x=p.x*f.vr-.5f,y=fminf(fmaxf(p.y*f.vr-.5f,0.f),f.ny-1.001f),z=p.z*f.vr-.5f;
    int ix=int(floorf(x)),iy=int(y),iz=int(floorf(z));
    float a=x-ix,b=y-iy,c=z-iz;float2 r=make_float2(0,0);
    int X[2]={wrap(ix,f.nx),wrap(ix+1,f.nx)},Z[2]={wrap(iz,f.nz),wrap(iz+1,f.nz)};
    for(int k=0;k<8;k++){
        float w=((k&1)?a:1-a)*((k&2)?b:1-b)*((k&4)?c:1-c);
        ushort2 q=f.volume[X[k&1]+f.nx*(iy+(k>>1&1))+f.plane*Z[k>>2]];
        r.x+=w*q.x;r.y+=w*q.y;
    }
    return make_float2(r.x*(2.f/65535.f),r.y*(1.f/65535.f));
#else
    float2 a=tex3D<float2>(f.volume,p.x*(1.f/SeaL),p.y*(1.f/SeaH),p.z*(1.f/SeaL));
    return make_float2(a.x*2.f,a.y);
#endif
}
DEV float2 fineWater(const Field& f,float3 p){
#ifdef SEA_CPU
    float x=p.x*f.nvr-.5f,y=fminf(fmaxf(p.y*f.nvr-.5f,0.f),f.nh-1.001f),z=p.z*f.nvr-.5f;
    int ix=int(floorf(x)),iy=int(y),iz=int(floorf(z));
    float a=x-ix,b=y-iy,c=z-iz;float2 r=make_float2(0,0);
    int X[2]={wrap(ix,f.nn),wrap(ix+1,f.nn)},Z[2]={wrap(iz,f.nn),wrap(iz+1,f.nn)};
    for(int k=0;k<8;k++){
        float w=((k&1)?a:1-a)*((k&2)?b:1-b)*((k&4)?c:1-c);
        ushort2 q=f.fine[X[k&1]+f.nn*(iy+(k>>1&1))+f.nn*f.nh*Z[k>>2]];
        r.x+=w*q.x;r.y+=w*q.y;
    }
    return make_float2(r.x*(2.f/65535.f),r.y*(1.f/65535.f));
#else
    float2 a=tex3D<float2>(f.fine,p.x*(1.f/ZoneL),p.y*(1.f/ZoneH),p.z*(1.f/ZoneL));
    return make_float2(a.x*2.f,a.y);
#endif
}
// Place on the surf map, in cells. False outside.
DEV bool ashore(const ShoreMap& m,float x,float z,float& u,float& v,float room=1.f){
    x-=m.o.x;z-=m.o.z;
    u=(x*m.ax.x+z*m.ax.z-m.x)*(1.f/ShoreCell)-.5f;v=(x*m.az.x+z*m.az.z-m.z)*(1.f/ShoreCell)-.5f;
    return u>=room&&v>=room&&u<ShoreN-1-room&&v<ShoreN-1-room;
}
DEV float4 surfAt(const ShoreMap& m,float u,float v){
    const int i=int(u),j=int(v);u-=i;v-=j;
    const float4 *q=m.map+i+ShoreN*j,a=q[0],b=q[1],c=q[ShoreN],d=q[ShoreN+1];
    const float w0=(1.f-u)*(1.f-v),w1=u*(1.f-v),w2=(1.f-u)*v,w3=u*v;
    return make_float4(a.x*w0+b.x*w1+c.x*w2+d.x*w3,a.y*w0+b.y*w1+c.y*w2+d.y*w3,a.z*w0+b.z*w1+c.z*w2+d.z*w3,0.f);
}
// How much of the picture here comes from the patch at the island. x, z: place in it.
DEV float patchHere(const ShoreMap& m,float px,float pz,float& x,float& z){
    x=px-m.cx;z=pz-m.cz;
    return m.mix*ramp(3.4f,10.5f,fminf(fminf(x,PatchL-x),fminf(z,PatchL-z)));
}
DEV float2 patchWater(const ShoreMap& m,float x,float y,float z){
#ifdef SEA_CPU
    x=fminf(fmaxf(x*m.vr-.5f,0.f),m.nn-1.001f);y=fminf(fmaxf(y*m.vr-.5f,0.f),m.nh-1.001f);z=fminf(fmaxf(z*m.vr-.5f,0.f),m.nn-1.001f);
    const int i=int(x),j=int(y),k=int(z);x-=i;y-=j;z-=k;float2 r=make_float2(0,0);
    for(int q=0;q<8;q++){
        const float w=((q&1)?x:1-x)*((q&2)?y:1-y)*((q&4)?z:1-z);const ushort2 a=m.water[i+(q&1)+size_t(m.nn)*(j+(q>>1&1)+size_t(m.nh)*(k+(q>>2)))];
        r.x+=w*a.x;r.y+=w*a.y;
    }
    return make_float2(r.x*(2.f/65535.f),r.y*(1.f/65535.f));
#else
    const float2 a=tex3D<float2>(m.water,x*(1.f/PatchL),y*(1.f/PatchH),z*(1.f/PatchL));
    return make_float2(a.x*2.f,a.y);
#endif
}
DEV float patchLevel(const ShoreMap& m,float x,float z){
    x=fminf(fmaxf(x*m.vr-.5f,0.f),m.nn-1.001f);z=fminf(fmaxf(z*m.vr-.5f,0.f),m.nn-1.001f);
    const int i=int(x),k=int(z);x-=i;z-=k;const float* q=m.level+i+m.nn*k;
    return mixf(mixf(q[0],q[1],x),mixf(q[m.nn],q[m.nn+1],x),z);
}
// The sea and what goes on at the island, without the fine water around the boat.
template<class Waters> DEV float2 broadWater(const Waters& f,float3 p){
    if constexpr(Rolling<Waters>){
        if(f.surf.real){
            float x,z;const float b=patchHere(f.surf,p.x,p.z,x,z);
            if(b>0.f){
                const float2 a=patchWater(f.surf,x,p.y,z);
                if(b>=1.f)return a;
                const float2 c=seaWater(f,p);
                return make_float2(mixf(c.x,a.x,b),mixf(c.y,a.y,b));
            }
        }else if(f.surf.map){
            float u,v;
            if(ashore(f.surf,p.x,p.z,u,v)){
                const float4 a=surfAt(f.surf,u,v);
                float2 w=seaWater(f,make_float3(p.x,p.y-a.x,p.z));
                w.y=fminf(w.x,w.y+w.x*a.y*ramp(2.6f,.2f,a.z-p.y));
                return w;
            }
        }
    }
    return seaWater(f,p);
}
template<class Waters> DEV float2 water(const Waters& f,float3 p){
    const float b=fineness(f,p);
    if(b<=0.f)return broadWater(f,p);
    float2 a=fineWater(f,p);
    // Distant copies of the tile keep the waves but not the white wake.
    if(fabsf(p.x-f.real.x)>.5f*SeaL||fabsf(p.z-f.real.z)>.5f*SeaL)a.y=0.f;
    if(b>=1.f)return a;
    const float2 c=broadWater(f,p);
    return make_float2(mixf(c.x,a.x,b),mixf(c.y,a.y,b));
}
DEV float texel(const Field& f,const float* a,int m,int x,int z){
    return a[f.offset[m]+wrap(x,f.size[m])+f.size[m]*wrap(z,f.size[m])];
}
DEV float bilinear(const Field& f,int m,float x,float z){
    float s=1.f/(f.texel*(1<<m));
    x=x*s-.5f;z=z*s-.5f;
    int i=int(floorf(x)),j=int(floorf(z));
    x-=i;z-=j;
    return mixf(mixf(texel(f,f.level,m,i,j),texel(f,f.level,m,i+1,j),x),
                mixf(texel(f,f.level,m,i,j+1),texel(f,f.level,m,i+1,j+1),x),z);
}
DEV float4 lerp4(float4 a,float4 b,float t){return make_float4(mixf(a.x,b.x,t),mixf(a.y,b.y,t),mixf(a.z,b.z,t),mixf(a.w,b.w,t));}
DEV float ripSize(int c){return c==0?RipWide:RipFine;}
// Mean slopes in x,y and mean squared slopes in z,w over a footprint.
DEV float4 ripTexel(const Field& f,int c,int m,float x,float z){
    int n=RN>>m;
    float s=n/ripSize(c);
    x=x*s-.5f;z=z*s-.5f;
    int i=int(floorf(x)),j=int(floorf(z));
    x-=i;z-=j;
    const float4* a=f.ripples+c*f.ripStride+f.ripOffset[m];
    int i0=i&(n-1),i1=(i+1)&(n-1),j0=(j&(n-1))*n,j1=((j+1)&(n-1))*n;
    return lerp4(lerp4(a[i0+j0],a[i1+j0],x),lerp4(a[i0+j1],a[i1+j1],x),z);
}
DEV float4 ripSample(const Field& f,int c,float x,float z,float width){
    float m=fminf(fmaxf(log2f(fmaxf(width,1e-5f)*RN/ripSize(c)),0.f),RipLevels-1.001f);
    int i=int(m);
    return lerp4(ripTexel(f,c,i,x,z),ripTexel(f,c,i+1,x,z),m-i);
}
DEV float tideLevel(const Field& f,float x,float z,float width){
    float m=fminf(fmaxf(log2f(fmaxf(width,1e-3f)/f.texel),0.f),f.mips-1.001f);
    int i=int(m);
    return mixf(bilinear(f,i,x,z),bilinear(f,i+1,x,z),m-i);
}
template<class Waters> DEV float seaLevel(const Waters& f,float x,float z,float width){
    if constexpr(!Rolling<Waters>)return tideLevel(f,x,z,width);
    else{
    float u,v;
    if(f.surf.real){
        const float b=patchHere(f.surf,x,z,u,v);
        if(b>0.f){
            const float e=.35f*width,a=width<1.f?patchLevel(f.surf,u,v):.25f*(patchLevel(f.surf,u-e,v-e)+patchLevel(f.surf,u+e,v-e)+patchLevel(f.surf,u-e,v+e)+patchLevel(f.surf,u+e,v+e));
            return b>=1.f?a:mixf(tideLevel(f,x,z,width),a,b);
        }
    }
    float a=tideLevel(f,x,z,width);
    if(!f.surf.real&&f.surf.map&&ashore(f.surf,x,z,u,v))a+=surfAt(f.surf,u,v).x;
    return a;
    }
}

// Surface reconstruction. Water and foam share a 32-bit fixed-point cell.
__global__ void depositSea(Field f,const float4* pos,int count,unsigned* mass,float amount){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count)return;
    float4 p=pos[i];
    if(p.w<0.f)return;
    float x=p.x*f.vr-.5f,y=fminf(fmaxf(p.y*f.vr-.5f,0.f),f.ny-1.001f),z=p.z*f.vr-.5f;
    int ix=int(floorf(x)),iy=int(y),iz=int(floorf(z));
    x-=ix;y-=iy;z-=iz;
    int X[2]={ix<0?f.nx-1:ix,ix+1>=f.nx?0:ix+1},Z[2]={iz<0?f.nz-1:iz,iz+1>=f.nz?0:iz+1};
    #pragma unroll
    for(int k=0;k<8;k++){
        float w=amount*((k&1)?x:1-x)*((k&2)?y:1-y)*((k&4)?z:1-z);
        atomicAdd(mass+X[k&1]+f.nx*(iy+(k>>1&1))+f.plane*Z[k>>2],
                  __float2uint_rn(w)|(__float2uint_rn(w*.5f*p.w)<<16));
    }
}
DEV float2 five(float2 a,float2 b,float2 c,float2 d,float2 e){
    return make_float2(.36f*c.x+.24f*(b.x+d.x)+.08f*(a.x+e.x),.24f*c.y+.21f*(b.y+d.y)+.17f*(a.y+e.y));
}
DEV float2 unpack(unsigned a){return make_float2((a&65535u)*(1.f/1024.f),(a>>16)*(1.f/512.f));}
__global__ void blurX(Field f,const unsigned* mass,float2* out){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=f.nx*f.tall*f.nz)return;
    int x=j%f.nx,i=j+j/(f.nx*f.tall)*f.nx*(f.ny-f.tall),r=i-x;
    out[i]=five(unpack(mass[r+wrap(x-2,f.nx)]),unpack(mass[r+wrap(x-1,f.nx)]),unpack(mass[i]),
                unpack(mass[r+wrap(x+1,f.nx)]),unpack(mass[r+wrap(x+2,f.nx)]));
}
__global__ void blurY(Field f,const float2* in,float2* out){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=f.nx*f.tall*f.nz)return;
    int y=j/f.nx%f.tall,i=j+j/(f.nx*f.tall)*f.nx*(f.ny-f.tall),r=i-y*f.nx;
    // Mirror the floor so that the deepest layer stays full.
    auto at=[&](int q){q=q<0?-1-q:q;return q>=f.tall?make_float2(0.f,0.f):in[r+q*f.nx];};
    out[i]=five(at(y-2),at(y-1),in[i],at(y+1),at(y+2));
}
__global__ void blurZ(Field f,const float2* in,ushort2* out){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=f.nx*f.tall*f.nz)return;
    int z=j/(f.nx*f.tall),i=j+z*f.nx*(f.ny-f.tall),r=i-z*f.plane;
    float2 a=five(in[r+wrap(z-2,f.nz)*f.plane],in[r+wrap(z-1,f.nz)*f.plane],in[i],
                  in[r+wrap(z+1,f.nz)*f.plane],in[r+wrap(z+2,f.nz)*f.plane]);
    out[i]=make_ushort2(__float2uint_rn(__saturatef(a.x*.5f)*65535.f),__float2uint_rn(__saturatef(a.y)*65535.f));
}
// Carry the water surface on through the hull. Rays near the real boat ignore
// it, but the copies of this tile farther out would otherwise show the hole.
__global__ void closeHull(Field f,Hull h,int n,ushort2* volume){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n*n*n)return;
    int x=i%n,y=i/n%n,z=i/(n*n);
    const float s=1.f/f.vr;
    int X=int(floorf((h.c.x-h.radius)*f.vr))+x,Y=int(floorf((h.c.y-h.radius)*f.vr))+y,Z=int(floorf((h.c.z-h.radius)*f.vr))+z;
    if(Y<0||Y>=f.ny)return;
    float3 r=make_float3((X+.5f)*s-h.c.x,(Y+.5f)*s-h.c.y,(Z+.5f)*s-h.c.z);
    if(hullmath::at(h,r)>=.40f)return;
    float3 a=make_float3(h.az.x,0.f,h.az.z);
    if(dot3(a,a)<.35f)a=make_float3(-h.ax.z,0.f,h.ax.x);
    a=unit(a);
    float reach[2];
    #pragma unroll
    for(int k=0;k<2;k++){
        float t=0.f,g=k?-1.f:1.f;
        for(int j=0;j<40;j++){float d=hullmath::at(h,r+a*(g*t));if(d>=.75f)break;t+=fmaxf(.15f,.5f-d*.8f);}
        reach[k]=t;
    }
    float w=reach[0]/(reach[0]+reach[1]),sum=0.f,foam=0.f;
    #pragma unroll
    for(int k=0;k<2;k++){
        float3 q=r+a*(k?-reach[1]:reach[0]);
        ushort2 v=volume[wrap(int(floorf((q.x+h.c.x)*f.vr)),f.nx)+f.nx*Y+f.plane*wrap(int(floorf((q.z+h.c.z)*f.vr)),f.nz)];
        float m=k?w:1.f-w;sum+=m*v.x;foam+=m*v.y;
    }
    volume[wrap(X,f.nx)+f.nx*Y+f.plane*wrap(Z,f.nz)]=make_ushort2(__float2uint_rn(sum),__float2uint_rn(foam*.6f));
}
__global__ void columns(Field f,const ushort2* volume,float* level,float* top,bool fine){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=f.nx*f.nz)return;
    int x=i%f.nx,z=i/f.nx;
    float sum=0.f,high=0.f;
    int y=0;
    if(fine&&f.floor.map){
        // The zone holds nothing below its floor, but there is water all the same.
        float dx=(x+.5f)/f.vr-f.mid.x,dz=(z+.5f)/f.vr-f.mid.z;
        dx-=ZoneL*rintf(dx/ZoneL);dz-=ZoneL*rintf(dz/ZoneL);
        y=max(0,int((floorAt(f.floor,f.mid.x+dx,f.mid.z+dz)+1.1f)*f.vr));sum=y;
    }
    for(;y<f.tall;y++){
        float a=volume[x+f.nx*y+f.plane*z].x*(2.f/65535.f);
        sum+=fminf(a,1.f);
        if(a>Iso*.9f)high=y+1.6f;
    }
    level[i]=sum/f.vr;top[i]=high/f.vr;
}
// Let the fine zone's crests and heights into the sea's own maps.
__global__ void raiseMaps(Field f,const float* fineLevel,const float* fineTop,float* level,float* top){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=f.nx*f.nz)return;
    int x=i%f.nx,z=i/f.nx;
    float3 p=make_float3((x+.5f)*f.texel,0.f,(z+.5f)*f.texel);
    float b=across(f,p);
    if(b<=0.f)return;
    const int n=int(ceilf(f.texel*f.nvr));
    int X=int(floorf(x*f.texel*f.nvr)),Z=int(floorf(z*f.texel*f.nvr));
    float high=0.f,sum=0.f;
    for(int k=-1;k<=n;k++)for(int j=-1;j<=n;j++){
        int q=wrap(X+j,f.nn)+f.nn*wrap(Z+k,f.nn);
        high=fmaxf(high,fineTop[q]);
        if(j>=0&&k>=0&&j<n&&k<n)sum+=fineLevel[q];
    }
    top[i]=b>=1.f?high:fmaxf(top[i],high);
    level[i]=mixf(level[i],sum/(n*n),b);
}
// Level zero of the bounds also covers its neighbours, because the trilinear
// surface in one texel depends on the eight around it.
__global__ void mipMax(Field f,const float* in,float* out,int m){
    int i=blockIdx.x*blockDim.x+threadIdx.x,n=f.size[m];
    if(i>=n*n)return;
    int x=i%n,z=i/n;
    float a=0.f;
    if(m==0){for(int k=0;k<9;k++)a=fmaxf(a,in[wrap(x+k%3-1,n)+n*wrap(z+k/3-1,n)]);}
    else{const float* q=out+f.offset[m-1];int s=2*n;for(int k=0;k<4;k++)a=fmaxf(a,q[2*x+(k&1)+s*(2*z+(k>>1))]);}
    out[f.offset[m]+i]=a;
}
__global__ void mipMean(Field f,float* a,int m){
    int i=blockIdx.x*blockDim.x+threadIdx.x,n=f.size[m];
    if(i>=n*n)return;
    const float* q=a+f.offset[m-1];int x=i%n,z=i/n,s=2*n;
    a[f.offset[m]+i]=.25f*(q[2*x+s*2*z]+q[2*x+1+s*2*z]+q[2*x+s*(2*z+1)]+q[2*x+1+s*(2*z+1)]);
}

DEV unsigned hashi(unsigned x){x^=x>>16;x*=0x7feb352du;x^=x>>15;x*=0x846ca68bu;return x^(x>>16);}
struct Mood {                 // everything that changes between day and night
    float3 top,low,cloud,lamp;
    float cloudy,fog,grain,drops,swing;
};
#include "clouds.cuh"
#include "towers.h"
#include "towers.cuh"
#include "extreme.h"
#include "rain.cuh"
struct Shot {
    int w,h;
    float3 eye,right,up,fwd,eye0,right0,up0,fwd0;
    float focus,focus0,jx,jy,time,storm;
    bool reset;
    unsigned index;
    Mood m;
    float3 lampAt;
    float beam;
    float clear;                  // how far light travels in the water, 1 is the default
    float jx0,jy0,delta;          // previous jitter, solver seconds since the last picture
    int still,spp,bounces;
    int friends;                  // neighbouring pixels whose light paths are tried as well
    bool plain;                   // tests only: no path sharing
    float sharp;
    Air air;                      // clouds and sea fog
    Fall rain;
    float3 moon,moonDir;          // its light, and the way to it
    float moonWide,moonFull;      // radius as an angle, brightness of the disc
    bool sunny;                   // extreme clouds only: it is the sun, whose disc and glow are in the sky map already
    float3 veiled;                // where a light would sit behind the overcast
    bool surf;                    // there is spray at the island
};
DEV float hash2(int x,int y){return float(hashi(unsigned(x)*73856093u^unsigned(y)*19349663u)>>8)*(1.f/16777216.f);}
DEV float noise(float x,float y){
    int i=int(floorf(x)),j=int(floorf(y));
    x-=i;y-=j;x=x*x*(3.f-2.f*x);y=y*y*(3.f-2.f*y);
    return mixf(mixf(hash2(i,j),hash2(i+1,j),x),mixf(hash2(i,j+1),hash2(i+1,j+1),x),y);
}
DEV float fbm(float x,float y,int octaves){
    float a=.5f,s=0.f,n=0.f;
    for(int k=0;k<octaves;k++){
        s+=a*noise(x,y);n+=a;a*=.52f;
        float t=1.63f*x-1.21f*y+11.3f;y=1.21f*x+1.63f*y+5.7f;x=t;
    }
    return s/n;
}
DEV float3 ambient(const Shot& s){return s.air.clouds?domeMean(s.air):mix(s.m.low,s.m.top,.62f);}
// What far things fade into.
DEV float3 haze(const Shot& s,float3 d){
    const float3 c=s.air.clouds?hazeAt(s.air,d):s.m.low;
    // Rain far away is a little darker and bluer than plain haze.
    return s.air.rain>0.f?c*mix(make_float3(1.f,1.f,1.f),make_float3(.74f,.80f,.86f),fminf(1.f,.5f*s.air.rain)):c;
}
// Share of light that crosses the air over a distance.
DEV float airClear(const Shot& s,float y,float up,float t){
    const float a=expf(-t/s.m.fog);
    return s.air.veil?a*mistClear(s.air,y,up,t):a;
}
DEV float3 sky(const Shot& s,float3 d,int octaves){
    if(s.air.clouds)return domeAt(s.air,d);
    float y=fmaxf(d.y,0.f);
    float3 c=mix(s.m.low,s.m.top,ramp(-.04f,.50f,y));
    if(s.m.cloudy>0.f){
        float q=1.f/(y+.22f),x=d.x*q*.9f-s.time*.006f,z=d.z*q*1.25f;
        float bend=fbm(x*.6f+3.1f,z*.6f+1.7f,2);
        float a=fbm(x+1.3f*bend,z+.9f*bend+s.time*.002f,octaves),b=noise(x*.42f+9.f,z*.42f+2.f);
        // Mostly closed cloud with a few thinner places.
        c=c*(1.f+s.m.cloudy*.55f*(a-.52f)*ramp(.02f,.2f,y));
        c=c+s.m.cloud*(s.m.cloudy*ramp(.50f,.80f,a)*ramp(.50f,.85f,b)*ramp(.05f,.25f,y));
    }
    float g=__saturatef(dot3(d,s.veiled));
    return c*(1.f+.07f*powf(g,3.f));
}
// The sky as seen from the water, through any fog above it.
DEV float3 misted(const Shot& s,float3 d,float3 c){return s.air.veil?mix(haze(s,d),c,mistClear(s.air,SeaDepth,fmaxf(.004f,d.y),4000.f)):c;}
DEV float3 softSky(const Shot& s,float3 d){
    return misted(s,d,s.air.clouds?softDomeAt(s.air,d):mix(s.m.low,s.m.top,ramp(-.04f,.50f,fmaxf(d.y,0.f)))+s.m.cloud*(.10f*s.m.cloudy*__saturatef(d.y*2.f)));
}
#include "moon.cuh"
// Fog in front of the first thing a pixel shows, with its banks and gaps.
DEV float3 throughMist(const Shot& s,float3 d,float t,float3 c,unsigned seed){
    if(!s.air.veil)return c;
    // Nothing left above the layer.
    const float top=SeaDepth+mistHigh(s.air)*5.f;
    if(s.air.rain>0.f)t=fminf(t,s.air.mist>0.f?2600.f:RainDeep*(1.f-.45f*__saturatef(d.y*1.6f)));
    else if(d.y>1e-4f)t=fminf(t,fmaxf(0.f,(top-s.eye.y)/d.y));
    t=fminf(t,2600.f);
    const int steps=26;
    const float jitter=float(hashi(seed)>>8)*(1.f/16777216.f);
    float depth=0.f,from=0.f;
    for(int i=0;i<steps;i++){
        const float q=(i+1.f)/steps,to=t*q*q*q*.55f+t*q*q*.45f,at=mixf(from,to,jitter);
        depth+=mistAt(s.air,s.eye+d*at,at)*(to-from);from=to;
    }
    float3 far=haze(s,d);
    if(s.moon.x>0.f)far=far+moonLight(s)*fminf(.10f,.0021f/(1.022f-dot3(d,s.moonDir)));     // moonlit fog
    return mix(far,c,expf(-depth));
}
// Fogged glow of the lamp. Angles are measured from its centre.
DEV float3 lampGlow(const Shot& s,float3 d,float t,bool direct=true){
    if(s.m.lamp.x<=0.f)return make_float3(0.f,0.f,0.f);
    float3 to=s.lampAt-s.eye;
    float dist=sqrtf(dot3(to,to));
    float3 l=to*(1.f/dist);
    float along=dot3(d,l);
    if(along<=0.f)return make_float3(0.f,0.f,0.f);
    float up=d.y-l.y,r2=fmaxf(0.f,2.f-2.f*along),r=sqrtf(r2),side=sqrtf(fmaxf(0.f,r2-up*up));
    const bool past=t>dist-3.2f;                     // the lantern itself does not hide its light
    float seen=past?1.f:__saturatef(t/dist)*.55f;
    float core=direct&&past?expf(-powf(r/.0068f,3.f))*5.f:0.f;
    float halo=.75f*expf(-r/.0125f)+.085f*expf(-r/.060f)+.016f*expf(-r/.30f);
    float bar=.050f*expf(-fabsf(up)/.013f)*expf(-side/.26f);
    // Two slow beams. Find where each passes closest to this view ray.
    float beam=0.f;
    for(int k=0;k<2&&direct;k++){
        float a=s.beam+3.14159f*k;
        float3 b=make_float3(cosf(a),-.035f,sinf(a));
        float bd=dot3(b,d),q=1.f-bd*bd;
        if(q<1e-4f)continue;
        float u=(dot3(d,to)*bd-dot3(b,to))/q;            // along the beam
        if(u<0.f)continue;
        float v=dot3(d,to)+u*bd;
        if(v<0.f||v>t)continue;
        float3 gap=to+b*u-d*v;
        float w=2.2f+u*.045f;
        float one=expf(-dot3(gap,gap)/(w*w))*expf(-u/260.f)/(w*.45f)*sqrtf(q)/fmaxf(.30f,q);
        // Fog is what makes a beam visible. It shows its banks.
        if(s.air.veil)one*=1.f+(3.f*fminf(1.f,s.air.mist+.7f*s.air.rain)+3600.f*mistAt(s.air,s.eye+d*v))*mistClear(s.air,s.eye.y,d.y,v);
        beam+=one;
    }
    if(s.air.veil){
        const float through=mistClear(s.air,s.eye.y,l.y,dist);
        core*=.25f+.75f*through;
        const float damp=s.air.mist+.5f*s.air.rain;
        halo=halo*(1.f+1.2f*damp)+.050f*damp*expf(-r/.16f);
    }
    return s.m.lamp*(core+(halo+bar)*seen+.030f*beam);
}
template<class Waters> DEV float boundAt(const Waters& f,int m,int x,int z){
    float a=texel(f,f.top,m,x,z);
    if constexpr(Rolling<Waters>){
    if(f.surf.real){
        const float s=f.texel*(1<<m),wide=PatchL/PatchBlocks,r=.71f*s+1.f;float u,v;
        patchHere(f.surf,(x+.5f)*s,(z+.5f)*s,u,v);
        if(u>-r&&v>-r&&u<PatchL+r&&v<PatchL+r){
            int k=0,n=PatchBlocks,from=0;float w=wide;
            while(k<TallLevels&&s>.8f*w){from+=n*n;n=(n+1)/2;w*=2.f;k++;}
            a=fmaxf(a,k==TallLevels?f.crest:f.surf.tall[from+min(n-1,max(0,int(u/w)))+n*min(n-1,max(0,int(v/w)))]);
        }
    }else if(f.surf.map){
        // Cells up to the size of a block look the rise up. Larger ones take the most there is.
        const float s=f.texel*(1<<m);float u,v;
        const bool in=ashore(f.surf,(x+.5f)*s,(z+.5f)*s,u,v,-(.71f*s/ShoreCell+2.f));
        if(in){
            int k=0,n=ShoreRise,from=0,w=ShoreBlock;
            while(k<RiseLevels&&s>.6f*w*ShoreCell){from+=n*n;n=(n+1)/2;w*=2;k++;}
            a+=k==RiseLevels?f.crest-f.peak:f.surf.rise[from+min(n-1,max(0,int(u)/w))+n*min(n-1,max(0,int(v)/w))];
        }
    }
    }
    return a;
}
// Walk the hierarchy of highest points. Returns a distance or -1.
template<class Waters> DEV float traceWater(const Waters& f,float3 o,float3 d,float t,float far,int steps){
    if(o.y+d.y*t>f.crest){
        if(d.y>=0.f)return -1.f;
        t=fmaxf(t,(f.crest-o.y)/d.y);
    }
    int m=min(3,f.mips-1);
    // Treat nearly axis-aligned rays as parallel, rounding would stall them.
    const bool alongX=fabsf(d.x)<2e-4f,alongZ=fabsf(d.z)<2e-4f;
    const float ix=alongX?0.f:1.f/d.x,iz=alongZ?0.f:1.f/d.z;
    for(int i=0;i<steps;i++){
        if(t>far)return -1.f;
        float y=o.y+d.y*t;
        if(y>f.crest&&d.y>0.f)return -1.f;
        if(y<0.f)return t;
        float s=f.texel*(1<<m),e=t+1e-4f*(1.f+t);
        float cx=floorf((o.x+d.x*e)/s),cz=floorf((o.z+d.z*e)/s);
        float tx=((cx+(d.x>0.f?1.f:0.f))*s-o.x)*ix,tz=((cz+(d.z>0.f?1.f:0.f))*s-o.z)*iz;
        if(alongX||tx<=t)tx=t+s;
        if(alongZ||tz<=t)tz=t+s;
        float out=fmaxf(fminf(tx,tz),e);
        float bound=boundAt(f,m,int(cx),int(cz));
        if(fminf(y,o.y+d.y*out)>bound){t=out;if(m<f.mips-1)m++;continue;}
        int fine=t>520.f?2:t>240.f?1:0;
        if(m>fine){m--;continue;}
        // Steep rays may cross only part of the texel below its bound.
        if(y>bound&&d.y<0.f)t=fmaxf(t,(bound-o.y)/d.y);
        out=fminf(out,t+2.f*s);
        float last=t;
        const int parts=f.near&&fineness(f,o+d*t)>0.f?7:3;
        for(int k=1;k<=parts;k++){
            float q=t+(out-t)*(k*1.0001f/parts);
            if(water(f,o+d*q).x>Iso){
                float a=last,b=q;
                #pragma unroll
                for(int j=0;j<8;j++){float c=.5f*(a+b);if(water(f,o+d*c).x>Iso)b=c;else a=c;}
                return b;
            }
            last=q;
        }
        t=out;
    }
    // Out of steps close to the horizon still counts as water, but not above the waves.
    if constexpr(Rolling<Waters>)if(o.y+d.y*t>f.peak)return -1.f;
    return steps<200?-1.f:t;
}
DEV float3 rayOf(const Shot& s,float px,float py){
    float x=(px-.5f*s.w)/s.focus,y=(.5f*s.h-py)/s.focus;
    return unit(s.fwd+s.right*x+s.up*y);
}
#include "surface.cuh"
#include "scene.cuh"
#include "shade.cuh"
template<class S,class Waters>
__global__ void findFirst(Waters f,Shot s,S c,Hit* hits){
    int px=blockIdx.x*blockDim.x+threadIdx.x,py=blockIdx.y*blockDim.y+threadIdx.y;
    if(px>=s.w||py>=s.h)return;
    float3 d=rayOf(s,px+.5f+s.jx,py+.5f+s.jy);
    float t=seaHit(f,c,s.eye,d,.05f,Far,(Rolling<Waters>)?320:220);
    Hit h=noHit(t<0.f?Far:t);
    traceScene<false>(c,s.eye,d,.05f,h);
    if(!h.id)h.t=t;                              // negative: open sky
    hits[px+py*s.w]=h;
}
template<class S,class Waters>
__global__ void traceSea(Waters f,Shot s,S scene,const Hit* hits,float4* out){
    int px=blockIdx.x*blockDim.x+threadIdx.x,py=blockIdx.y*blockDim.y+threadIdx.y;
    if(px>=s.w||py>=s.h)return;
    int id=px+py*s.w;
    float3 d=rayOf(s,px+.5f+s.jx,py+.5f+s.jy);
    const Hit h=hits[id];
    float t=h.t;
    float3 c;
    if(t<0.f){c=sky(s,d,5)+beyondClouds(s,d);t=Far;}
    else{
        float3 p=s.eye+d*t;
        unsigned seed=hashi(id*7u+s.index*971u);
        c=h.id?shadeSolid(s,skinSolid(f,s,scene,h,p,d,t/s.focus,true),d):shadeWater(f,s,scene,p,d,t,seed);
        c=mix(haze(s,d),c,expf(-t/s.m.fog));
    }
    if(!s.air.veil)c=c+lampGlow(s,d,t);          // or later, with the fog
    out[id]=make_float4(c.x,c.y,c.z,t);
}
// The fog in front, and the lamp shining through it. Only runs when there is fog.
__global__ void addMist(Shot s,float4* image){
    int px=blockIdx.x*blockDim.x+threadIdx.x,py=blockIdx.y*blockDim.y+threadIdx.y;
    if(px>=s.w||py>=s.h)return;
    const int id=px+py*s.w;
    const float4 v=image[id];
    const float3 d=rayOf(s,px+.5f+s.jx,py+.5f+s.jy),c=throughMist(s,d,v.w,make_float3(v.x,v.y,v.z),hashi(id*13u+s.index*7919u))+lampGlow(s,d,v.w);
    image[id]=make_float4(c.x,c.y,c.z,v.w);
}
DEV float3 rgb(float4 a){return make_float3(a.x,a.y,a.z);}
DEV float3 tone(float3 c){return make_float3(c.x/(1.f+c.x),c.y/(1.f+c.y),c.z/(1.f+c.z));}
DEV float3 untone(float3 c){return make_float3(c.x/fmaxf(.02f,1.f-c.x),c.y/fmaxf(.02f,1.f-c.y),c.z/fmaxf(.02f,1.f-c.z));}
#include "surf.cuh"
#include "path.cuh"
#include "drops.cuh"
// Spray of the surf stands far away, in the same haze as the rock behind it, and most of it is
// in the shade of its own cloud.
DEV float3 farSpray(const Shot& s,float3 d,float t,float3 white){
    const float3 there=ambient(s)*.72f+s.m.lamp*.004f+(s.moon.x>0.f?moonLight(s)*.0125f:make_float3(0.f,0.f,0.f));
    return mix(white,mix(haze(s,d),there,expf(-fminf(t,320.f)/s.m.fog)),ramp(110.f,190.f,t));
}
// Spray is drawn as soft points, repeated for the nearest copies of the tile.
// mid.y > 0: spray of the fine zone, drawn once, streaked by its own speed.
// mid: middle of the fine zone in its tile, y is zero for the open sea. at: the same in the world
// while the island's water carries the boat, where nothing repeats, else y is zero.
__global__ void splatSpray(Shot s,ShoreMap shore,float3 mid,float3 at,const float4* pos,const float4* vel,int count,const float4* image,unsigned* sum){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count)return;
    float4 v=vel[i];
    if(v.w<=0.f)return;
    float4 p=pos[i];
    const bool close=mid.y>0.f;
    float size=close?.006f+.026f*p.w*p.w*p.w*p.w*p.w*p.w:.011f+.030f*p.w*p.w*p.w,fade=__saturatef(v.w*3.f);
    float bx=p.x-s.eye.x,bz=p.z-s.eye.z;
    if(close){
        bx=p.x-mid.x;bz=p.z-mid.z;bx-=ZoneL*rintf(bx/ZoneL);bz-=ZoneL*rintf(bz/ZoneL);
        fade*=ramp(.8f,3.f,.5f*ZoneL-fmaxf(fabsf(bx),fabsf(bz)));
        const float3 m=at.y>0.f?at:mid;bx+=m.x-s.eye.x;bz+=m.z-s.eye.z;
    }
    if(at.y<=0.f){bx-=SeaL*rintf(bx/SeaL);bz-=SeaL*rintf(bz/SeaL);}
    for(int k=0;k<9;k++){
        const float back=close?(k-4)*.0004f:0.f;           // half a shutter to either side
        float3 a=close?make_float3(bx+v.x*back,p.y+v.y*back-s.eye.y,bz+v.z*back):make_float3(bx+SeaL*(k%3-1),p.y-s.eye.y,bz+SeaL*(k/3-1));
        float z=dot3(a,s.fwd);
        if(z<.6f||z>230.f)continue;
        // The sea below the island's own water does not throw any.
        if(!close&&shore.real){float u,v;if(patchHere(shore,s.eye.x+a.x,s.eye.z+a.z,u,v)>.5f)continue;}
        float q=s.focus/z,x=.5f*s.w+dot3(a,s.right)*q,y=.5f*s.h-dot3(a,s.up)*q,r=size*q;
        if(x<-6||y<-6||x>s.w+6||y>s.h+6)continue;
        float dist=sqrtf(dot3(a,a)),alpha=fade*(close?.15f:1.f)*airClear(s,s.eye.y,a.y/dist,dist)*__saturatef((z-.6f)*.7f);
        const float thin=close?.6f:.8f;
        if(r<thin){alpha*=fminf(1.f,1.7f*r*r/(thin*thin));r=thin;}
        else if(r>5.f){alpha*=5.f/r;r=5.f;}
        int x0=int(floorf(x-r)),x1=int(floorf(x+r)),y0=int(floorf(y-r)),y1=int(floorf(y+r));
        for(int Y=max(0,y0);Y<=min(s.h-1,y1);Y++)for(int X=max(0,x0);X<=min(s.w-1,x1);X++){
            if(image[X+Y*s.w].w<dist-.25f)continue;
            float dx=X+.5f-x,dy=Y+.5f-y,w=__saturatef(1.f-(dx*dx+dy*dy)/(r*r+.35f));
            unsigned u=__float2uint_rn(alpha*w*620.f);
            if(u)atomicAdd(sum+X+Y*s.w,u);
        }
    }
}
#ifndef SEA_CPU
DEV unsigned short half1(float x){return __half_as_ushort(__float2half_rn(fminf(65000.f,fmaxf(-65000.f,isfinite(x)?x:0.f))));}
DEV ushort4 half4(float a,float b,float c,float d){return make_ushort4(half1(a),half1(b),half1(c),half1(d));}
template<class T> DEV T& cellAt(const NeuralIO& n,int k,int x,int y){return *reinterpret_cast<T*>(static_cast<char*>(n.in[k])+size_t(y)*n.pitch[k]+x*sizeof(T));}
// Everything DLSS wants to know about each pixel besides its colour.
__global__ void neuralGuides(Field f,Shot s,Scene scene,Flow flow,NeuralIO io,const Hit* hits,const float4* image,const unsigned* spray,bool rr){
    int px=blockIdx.x*blockDim.x+threadIdx.x,py=blockIdx.y*blockDim.y+threadIdx.y;
    if(px>=s.w||py>=s.h)return;
    int id=px+py*s.w;
    float4 c=image[id];
    float cover=.9f*(1.f-expf(-float(spray[id])*(1.f/900.f)));
    float3 white=ambient(s)*.80f+s.m.lamp*.008f+(s.moon.x>0.f?moonLight(s)*.035f:make_float3(0.f,0.f,0.f));
    if(s.surf)white=farSpray(s,rayOf(s,px+.5f,py+.5f),c.w,white);
    float3 d=rayOf(s,px+.5f+s.jx,py+.5f+s.jy),n=d*-1.f,kd=make_float3(0.f,0.f,0.f),move=make_float3(0.f,0.f,0.f);
    const float3 lit=mix(make_float3(c.x,c.y,c.z),white,cover);
    float t=c.w,ks=0.f,rough=1.f,hit=0.f,z=65000.f;
    if(t<Far){
        float3 p=s.eye+d*t;
        const Hit h=hits[id];
        Skin k=h.id?skinSolid(f,s,scene,h,p,d,t/s.focus,true):skinAt<true>(f,s,p,d,t);
        n=k.solid?k.n:facingNormal(k.n,d,.05f);
        float sigma=sqrtf(.5f*(k.varX+k.varZ)),F=seaFresnel(fmaxf(.02f,-dot3(n,d)),sigma),foam=fmaxf(k.foam,cover);
        kd=mix(make_float3(.070f,.130f,.110f)*(1.f-F),make_float3(.86f,.90f,.91f),foam);
        ks=F*(1.f-foam);rough=mixf(fminf(.45f,.03f+1.1f*sigma),.9f,foam);
        if(k.solid){
            float e=schlick(-dot3(n,d),k.rough);
            kd=mix(k.paint*((1.f-k.metal)*(1.f-e)),make_float3(.86f,.90f,.91f),cover);
            if(k.glow>0.f)kd=make_float3(1.f,1.f,1.f);
            ks=(e*(1.f-k.metal)+k.metal*luma(k.paint))*(1.f-cover);rough=k.rough;
            move=p-wasAt(scene,h,p);
        }else move=waterSpeed(f,flow,p,k.broad)*s.delta;
        z=fmaxf(.1f,t*dot3(d,s.fwd));
        if(rr){
            float3 v=unit(d-n*(2.f*dot3(n,d)));v.y=fabsf(v.y);
            hit=v.y<.5f?seaHit(f,scene,p+k.broad*.4f+v*.2f,v,.2f,200.f,60):-1.f;
            Hit o=noHit(hit<0.f?700.f:hit);if(traceScene<false>(scene,p+k.broad*.1f,v,.05f,o))hit=o.t;
            if(hit<0.f)hit=65000.f;
        }
    }
    float mx=0.f,my=0.f;
    if(!s.reset){
        float x,y,dist;
        // The sky only turns with the camera, it has no parallax.
        float3 at=t<Far?s.eye+d*t-move:s.eye0+d*Far;
        if(project(s,at,x,y,dist)){mx=x-(px+.5f+s.jx);my=y-(py+.5f+s.jy);}
        mx=fminf(float(s.w),fmaxf(-float(s.w),mx));my=fminf(float(s.h),fmaxf(-float(s.h),my));
    }
    cellAt<ushort4>(io,0,px,py)=half4(lit.x,lit.y,lit.z,1.f);
    cellAt<float>(io,1,px,py)=rr?z:__saturatef((1.f-.1f/z)/(1.f-.1f/65000.f));
    ushort2 mv;mv.x=half1(mx);mv.y=half1(my);cellAt<ushort2>(io,2,px,py)=mv;
    cellAt<ushort4>(io,3,px,py)=half4(n.x,n.y,n.z,rough);
    cellAt<ushort4>(io,4,px,py)=half4(kd.x,kd.y,kd.z,1.f);
    cellAt<ushort4>(io,5,px,py)=half4(ks,ks,ks,1.f);
    cellAt<float>(io,6,px,py)=hit;
}
__global__ void takeNeural(Shot s,NeuralIO io,float4* out){
    int px=blockIdx.x*blockDim.x+threadIdx.x,py=blockIdx.y*blockDim.y+threadIdx.y;
    if(px>=s.w||py>=s.h)return;
    ushort4 v=*reinterpret_cast<const ushort4*>(static_cast<const char*>(io.out)+size_t(py)*io.outPitch+px*sizeof(ushort4));
    float3 c=make_float3(__half2float(__ushort_as_half(v.x)),__half2float(__ushort_as_half(v.y)),__half2float(__ushort_as_half(v.z)));
    if(!isfinite(c.x+c.y+c.z))c=s.m.low;
    c=tone(make_float3(fmaxf(0.f,c.x),fmaxf(0.f,c.y),fmaxf(0.f,c.z)));
    out[px+py*s.w]=make_float4(c.x,c.y,c.z,0.f);
}
#endif
// Blend with the previous frame where it still shows the same water.
__global__ void resolveSea(Shot s,Scene scene,const Hit* hits,const float4* image,const unsigned* spray,const float4* old,float4* out){
    int px=blockIdx.x*blockDim.x+threadIdx.x,py=blockIdx.y*blockDim.y+threadIdx.y;
    if(px>=s.w||py>=s.h)return;
    float3 white=ambient(s)*.80f+s.m.lamp*.008f+(s.moon.x>0.f?moonLight(s)*.035f:make_float3(0.f,0.f,0.f));
    if(s.surf)white=farSpray(s,rayOf(s,px+.5f,py+.5f),image[px+py*s.w].w,white);
    float3 now,lo=make_float3(9,9,9),hi=make_float3(0,0,0);
    for(int k=0;k<9;k++){
        int x=min(s.w-1,max(0,px+k%3-1)),y=min(s.h-1,max(0,py+k/3-1)),i=x+y*s.w;
        float a=1.f-expf(-float(spray[i])*(1.f/900.f));
        float3 c=tone(mix(rgb(image[i]),white,a*.9f));
        if(k==4)now=c;
        lo=make_float3(fminf(lo.x,c.x),fminf(lo.y,c.y),fminf(lo.z,c.z));
        hi=make_float3(fmaxf(hi.x,c.x),fmaxf(hi.y,c.y),fmaxf(hi.z,c.z));
    }
    int id=px+py*s.w;
    float t=image[id].w;
    if(!s.reset){
        float3 a=s.eye+rayOf(s,px+.5f,py+.5f)*t;
        a=wasAt(scene,hits[id],a);
        a=a-s.eye0;
        float z=dot3(a,s.fwd0);
        if(z>.01f){
            float x=.5f*s.w+dot3(a,s.right0)/z*s.focus0-.5f,y=.5f*s.h-dot3(a,s.up0)/z*s.focus0-.5f;
            if(x>-.75f&&y>-.75f&&x<s.w-.25f&&y<s.h-.25f){
                x=fminf(fmaxf(x,0.f),s.w-1.001f);y=fminf(fmaxf(y,0.f),s.h-1.001f);
                int i=int(x),j=int(y);
                x-=i;y-=j;
                float3 h=mix(mix(rgb(old[i+j*s.w]),rgb(old[i+1+j*s.w]),x),mix(rgb(old[i+(j+1)*s.w]),rgb(old[i+1+(j+1)*s.w]),x),y);
                if(s.still==0)h=make_float3(fminf(hi.x,fmaxf(lo.x,h.x)),fminf(hi.y,fmaxf(lo.y,h.y)),fminf(hi.z,fmaxf(lo.z,h.z)));
                now=s.still>0?tone(mix(untone(rgb(old[id])),untone(now),1.f/(s.still+1.f))):mix(h,now,s.spp>0?.11f:.24f);
            }
        }
    }
    out[id]=make_float4(now.x,now.y,now.z,t);
}
DEV float film(float x){                        // straight, with a soft shoulder like the reference
    x=fmaxf(0.f,x);
    if(x>.62f)x=.62f+.38f*(1.f-expf((.62f-x)/.38f));
    return x<.0031308f?12.92f*x:1.055f*powf(x,.41667f)-.055f;
}
__global__ void present(Shot s,const float4* image,Veil veil,uchar4* out){
    int px=blockIdx.x*blockDim.x+threadIdx.x,py=blockIdx.y*blockDim.y+threadIdx.y;
    if(px>=s.w||py>=s.h)return;
    int id=px+py*s.w;
    float3 c=rgb(image[id]);
    // Light sharpening gives back what the temporal filter softens.
    int xl=px>0?-1:0,xr=px+1<s.w?1:0,yu=py>0?-s.w:0,yd=py+1<s.h?s.w:0;
    float3 around=(rgb(image[id+xl])+rgb(image[id+xr])+rgb(image[id+yu])+rgb(image[id+yd]))*.25f;
    float3 sharp=c+(c-around)*s.sharp;
    c=untone(make_float3(fminf(.96f,fmaxf(0.f,sharp.x)),fminf(.96f,fmaxf(0.f,sharp.y)),fminf(.96f,fmaxf(0.f,sharp.z))));
    if(s.rain.amount>0.f)c=throughLens(s,image,px,py,rained(s,veil,px,py,c));
    float x=(px+.5f)/s.w-.5f,y=((py+.5f)-.5f*s.h)/s.w;
    // Drops on the lens hold a tiny upside-down picture: sea above, sky below.
    for(int k=0;k<9&&s.m.drops>0.f;k++){
        float cx=hash2(k,5)-.5f,cy=(hash2(k,9)-.5f)*.56f,r=.009f+.013f*hash2(k,13);
        float dx=(x-cx)/r,dy=(y-cy)/(r*1.08f),q=dx*dx+dy*dy;
        if(q<4.f){
            float3 held=mix(ambient(s)*.30f,s.m.top*1.02f,ramp(-.7f,.6f,dy));
            c=mix(c,held,s.m.drops*(.12f+.20f*hash2(k,17))*expf(-1.6f*q));
        }
    }
    c=c*(1.f-.42f*(x*x+2.2f*y*y));
    float n=hash2(px+int(s.index%64u)*131,py+int(s.index%64u)*57)-.5f,g=1.f+s.m.grain*n;
    float dither=(hash2(px+s.index*17,py+7)-.5f)*(1.f/255.f);
    out[id]=make_uchar4(int(__saturatef(film(c.x*g)+dither)*255.f+.5f),int(__saturatef(film(c.y*g)+dither)*255.f+.5f),
                        int(__saturatef(film(c.z*g)+dither)*255.f+.5f),255);
}
// Wind ripples from an ocean spectrum. Every octave carries the same share of
// slope, which is what a developed sea shows between metres and centimetres.
DEV float2 rippleSeed(int c,int i,int j,float& omega){
    float k=6.2831853f/ripSize(c),kx=k*i,kz=k*j,len=sqrtf(kx*kx+kz*kz),index=sqrtf(float(i*i+j*j));
    omega=sqrtf(39.2f*len+.0047f*len*len*len);
    float lo=c==0?ramp(3.f,9.f,index):ramp(26.f,34.f,index),hi=c==0?1.f-ramp(118.f,150.f,index):1.f-ramp(170.f,250.f,index);
    float band=lo*hi;
    if(band<=0.f)return make_float2(0.f,0.f);
    // Long crests at metre scale, more scattered as the waves get shorter.
    float along=kx/len,cm=628.3185f/len*.25f,wide=ramp(80.f,6.f,cm);
    float ahead=__saturatef(along),narrow=5.2f*ahead*ahead*ahead*ahead*ahead*ahead,broad=.22f+2.1f*ahead*ahead;
    float spread=mixf(narrow+.04f,broad,wide);
    float level=mixf(.0100f,.0062f,ramp(45.f,4.f,cm));       // slope variance per octave
    float share=level/(4.355f*index*index)*band*spread/(2.f*len*len);
    unsigned h=hashi(unsigned(i+4096)*9781u^unsigned(j+4096)*6271u^unsigned(c)*77003u);
    float a=(float(h>>8)+.5f)*(1.f/16777216.f),b=float(hashi(h+77u)>>8)*(6.2831853f/16777216.f);
    float m=sqrtf(-logf(a)*share);
    return make_float2(m*cosf(b),m*sinf(b));
}
__global__ void ripplePhase(int c,float time,float2* out){
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=RN*RN)return;
    int i=id%RN,j=id/RN;
    i=i<RN/2?i:i-RN;j=j<RN/2?j:j-RN;
    if((i==0&&j==0)||i==-RN/2||j==-RN/2){out[id]=make_float2(0.f,0.f);return;}
    float w;
    float2 a=rippleSeed(c,i,j,w),b=rippleSeed(c,-i,-j,w);
    float cs=cosf(w*time),sn=sinf(w*time);
    float2 h=make_float2(a.x*cs+a.y*sn+b.x*cs+b.y*sn, a.y*cs-a.x*sn-(b.y*cs-b.x*sn));
    // Pack both slopes in one transform: i*kx*h + i*(i*kz*h).
    float k=6.2831853f/ripSize(c),kx=k*i,kz=k*j;
    out[id]=make_float2(-kx*h.y-kz*h.x,kx*h.x-kz*h.y);
}
// One 512-point inverse transform per block, along a row or a column.
__global__ void fftLine(float2* a,bool column){
    __shared__ float2 x[RN],y[RN];
    int line=blockIdx.x,t=threadIdx.x;
    for(int u=t;u<RN;u+=NT)x[u]=column?a[line+u*RN]:a[line*RN+u];
    __syncthreads();
    float2 *p=x,*q=y;
    for(int s=1;s<RN;s*=2){
        int m=t%s,to=(t/s)*s*2+m;
        float w=3.14159265f*m/s,c=cosf(w),d=sinf(w);
        float2 u=p[t],v=p[t+RN/2];
        v=make_float2(v.x*c-v.y*d,v.x*d+v.y*c);
        q[to]=make_float2(u.x+v.x,u.y+v.y);q[to+s]=make_float2(u.x-v.x,u.y-v.y);
        __syncthreads();
        float2* z=p;p=q;q=z;
    }
    for(int u=t;u<RN;u+=NT){if(column)a[line+u*RN]=p[u];else a[line*RN+u]=p[u];}
}
__global__ void packRipple(const float2* in,float4* out){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<RN*RN)out[i]=make_float4(in[i].x,in[i].y,in[i].x*in[i].x,in[i].y*in[i].y);
}
__global__ void mipRipple(const float4* in,float4* out,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n*n)return;
    const float4* q=in+2*(i%n)+4*n*(i/n);
    float4 a=lerp4(lerp4(q[0],q[1],.5f),lerp4(q[2*n],q[2*n+1],.5f),.5f);
    out[i]=a;
}
// Rock pushes the water back, so the drawn water would end a hand before the stone.
// Carry it on into the rock. Only reads places that this leaves alone.
struct InPatch {float mx,mz,ox,oz;int fine;};      // fine zone: its middle in the tile, and from there to the patch
__global__ void soakRock(Field f,RockField rock,InPatch w,ushort2* volume){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=f.nx*f.tall*f.nz)return;
    const int x=i%f.nx,y=i/f.nx%f.tall,z=i/(f.nx*f.tall);
    const float s=f.texel,Y=(y+.5f)*s,out=1.35f*s+.12f;
    float X=(x+.5f)*s,Z=(z+.5f)*s;
    const float X0=X,Z0=Z;
    if(w.fine){X=w.mx+w.ox+(X-w.mx-ZoneL*rintf((X-w.mx)*(1.f/ZoneL)));Z=w.mz+w.oz+(Z-w.mz-ZoneL*rintf((Z-w.mz)*(1.f/ZoneL)));}
    const float d=rockAt(rock,X,Y,Z);
    if(d>=out)return;
    if(Y<PatchFloor+.6f){volume[x+f.nx*y+f.plane*z]=make_ushort2(32768u,0u);return;}       // the bottom
    if(d<-2.2f)return;
    const float e=.6f;
    float3 n=make_float3(rockAt(rock,X+e,Y,Z)-rockAt(rock,X-e,Y,Z),.35f*(rockAt(rock,X,Y+e,Z)-rockAt(rock,X,Y-e,Z)),rockAt(rock,X,Y,Z+e)-rockAt(rock,X,Y,Z-e));
    n=unit(n);
    const float go=out-d+.02f;
    int a=int(floorf((X0+n.x*go)*f.vr)),c=int(floorf((Z0+n.z*go)*f.vr));const int b=min(f.tall-1,max(0,int((Y+n.y*go)*f.vr)));
    if(rockAt(rock,X+(a+.5f)*s-X0,(b+.5f)*s,Z+(c+.5f)*s-Z0)<out)return;
    if(w.fine){a=wrap(a,f.nx);c=wrap(c,f.nz);}else{a=min(f.nx-1,max(0,a));c=min(f.nz-1,max(0,c));}
    const ushort2 q=volume[a+f.nx*b+f.plane*c];
    volume[x+f.nx*y+f.plane*z]=q;
}
// The fine zone's crests and heights for the maps of the patch.
__global__ void raisePatch(Field p,InPatch w,int nvr,int nn,const float* fineLevel,const float* fineTop,float* level,float* top){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=p.nx*p.nz)return;
    const float X=(i%p.nx+.5f)*p.texel-w.ox,Z=(i/p.nx+.5f)*p.texel-w.oz;
    const float b=ramp(1.2f,3.4f,.5f*ZoneL-fmaxf(fabsf(X-w.mx),fabsf(Z-w.mz)));
    if(b<=0.f)return;
    const int n=max(1,int(ceilf(p.texel*nvr))),A=int(floorf((X-.5f*p.texel)*nvr)),B=int(floorf((Z-.5f*p.texel)*nvr));
    float high=0.f,sum=0.f;
    for(int k=-1;k<=n;k++)for(int j=-1;j<=n;j++){
        const int q=wrap(A+j,nn)+nn*wrap(B+k,nn);
        high=fmaxf(high,fineTop[q]);
        if(j>=0&&k>=0&&j<n&&k<n)sum+=fineLevel[q];
    }
    top[i]=b>=1.f?high:fmaxf(top[i],high);
    level[i]=mixf(level[i],sum/(n*n),b);
}
// A small height map of the patch for the camera, the oars and the floor of the fine
// water: mean level and highest crest of squares of 4 units. Rock does not count.
constexpr int PatchLook=int(PatchL)/4;
__global__ void lookDown(Field f,RockField rock,const float* level,const float* top,float2* out){
    const int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=PatchLook*PatchLook)return;
    const int w=4*f.vr,x=id%PatchLook*w,z=id/PatchLook*w;
    float sum=0.f,n=0.f,most=0.f;
    for(int j=z;j<z+w;j++)for(int i=x;i<x+w;i++){
        const float a=level[i+f.nx*j];
        most=fmaxf(most,top[i+f.nx*j]);
        if(rockAt(rock,(i+.5f)*f.texel,SeaDepth-1.f,(j+.5f)*f.texel)<.3f)continue;
        sum+=a;n+=1.f;
    }
    out[id]=make_float2(n>0.f?sum/n:-1.f,most);
}
// Highest water in each block of the patch and around it.
__global__ void patchTall(Field f,const float* top,float* tall){
    const int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=PatchBlocks*PatchBlocks)return;
    const int w=f.nx/PatchBlocks,x=id%PatchBlocks*w,z=id/PatchBlocks*w;
    float most=0.f;
    for(int j=max(0,z-w/2-2);j<min(f.nz,z+w+w/2+2);j++)for(int i=max(0,x-w/2-2);i<min(f.nx,x+w+w/2+2);i++)most=fmaxf(most,top[i+f.nx*j]);
    tall[id]=most+.6f;
}
#undef DEV

struct State {
    Field f{};
    Field pf{};int ptall=0;size_t patchBytes=0;                      // the patch at the island as a field of its own
    unsigned* pmass=nullptr;float2 *pa=nullptr,*pb=nullptr;ushort2* pvolume=nullptr;float *plevel=nullptr,*ptop=nullptr,*pblocks=nullptr;
    float2* plook=nullptr;float *pground[2]{};int pstanding=0;SeaFloor pnext{};bool pmoved=false;     // small maps of it, and the floor of the fine water in it
    float4* shoreHeard=nullptr;InPatch inside{};float ppeak=0;bool shored=false;SeaLine line[Ropes];bool tied=false;
#ifndef SEA_CPU
    cudaArray_t parray=nullptr;cudaTextureObject_t ptexture=0;
#endif
    int w=0,h=0;
    size_t fixed=0,screen=0;
    bool built=false;
    int tall=0,ztall=0;                          // rows of each volume that were filled last
    float* ground[2]={};int standing=0;bool moved=false;SeaFloor next{};   // floor of the fine water, now and next
    unsigned* mass=nullptr;
    float2 *a=nullptr,*b=nullptr;
    ushort2* volume=nullptr;
    float *level=nullptr,*top=nullptr,*raw=nullptr;
    Field zf{};                                  // the fine zone as a field of its own
    unsigned* zmass=nullptr;float2 *za=nullptr,*zb=nullptr;ushort2* zvolume=nullptr;float *zlevel=nullptr,*ztop=nullptr;
#ifndef SEA_CPU
    cudaArray_t zarray=nullptr;cudaTextureObject_t ztexture=0;
#endif
    float2* waves=nullptr;float4* ripples=nullptr;
    float4 *dome=nullptr,*soft=nullptr;               // the sky map of the clouds
    unsigned char *shape=nullptr,*detail=nullptr;     // noise they are carved from
    Noise3 shapes{},details{};
#ifndef SEA_CPU
    cudaArray_t shapeArray=nullptr,detailArray=nullptr;
#endif
    bool painted=false;float mist=0.f;
    Extreme extreme;                                  // the extreme clouds, empty until first used
    float moonSize=0.f;
    float moon=0.f;int moonWas=0;                     // how much of the moon is up
    float rain=0.f,wet=0.f,pool=0.f,past=0.f;bool dry=true;       // what falls now, how soaked things are, the water in hollows, seconds of rain. dry: never drawn
    Shore shore{};float4* shoreMap=nullptr;float2* shoreWet=nullptr;float* shoreRises=nullptr;   // the surf at the island
    int shoreNow=0;unsigned shoreSteps=0;
    float lean=0.f,gale=0.f;
    double blownX=0,blownZ=0;                         // how far the wind has carried the rain
    unsigned *cover=nullptr,*lit=nullptr;
    float4 *image=nullptr,*history=nullptr,*resolved=nullptr;
    unsigned* spray=nullptr;
    uchar4* pixels=nullptr;
    Reservoirs paths{};
    Errands errands{};Crowd crowd{};
    Hit* hits=nullptr;
    float2 jitter=make_float2(0.f,0.f);
    int lastW=0,lastH=0;
    bool lastPath=false;
#ifndef SEA_CPU
    Neural* neural=nullptr;
    NeuralIO io{};
#endif
#ifndef SEA_CPU
    cudaArray_t array=nullptr;
    cudaTextureObject_t texture=0;
#endif
    void freeScreen(){
        void* all[]={image,history,resolved,spray,pixels,paths.info,paths.past,paths.value,paths.pastValue,paths.sum,hits,errands.seed,errands.other,errands.light,errands.ground,cover,lit,crowd.at,crowd.way,crowd.left,crowd.sum,crowd.up,crowd.hit,crowd.count};for(void* p:all)if(p)cudaFree(p);
        for(void* p:crowd.line)if(p)cudaFree(p);
        paths={};errands={};crowd={};hits=nullptr;
        image=history=resolved=nullptr;spray=cover=lit=nullptr;pixels=nullptr;w=h=0;screen=0;
    }
    ~State(){
        freeScreen();
#ifndef SEA_CPU
        neuralDestroy(neural);
#endif
        void* all[]={shoreHeard,mass,a,b,volume,level,top,raw,waves,ripples,zmass,za,zb,zvolume,zlevel,ztop,ground[0],ground[1],dome,soft,shape,detail,shore.tide,shore.echo[0],shore.echo[1],shore.flow[0],shore.flow[1],shore.coast[0],shore.coast[1],shore.drop,shore.fly,shoreMap,shoreWet,shoreRises,pmass,pa,pb,pvolume,plevel,ptop,pblocks,plook,pground[0],pground[1]};for(void* p:all)if(p)cudaFree(p);
#ifndef SEA_CPU
        if(texture)cudaDestroyTextureObject(texture);
        if(ztexture)cudaDestroyTextureObject(ztexture);
        if(ptexture)cudaDestroyTextureObject(ptexture);
        if(parray)cudaFreeArray(parray);
        if(shapes)cudaDestroyTextureObject(shapes);
        if(details)cudaDestroyTextureObject(details);
        if(shapeArray)cudaFreeArray(shapeArray);
        if(detailArray)cudaFreeArray(detailArray);
        if(zarray)cudaFreeArray(zarray);
        if(array)cudaFreeArray(array);
#endif
    }
};
template<class T> void alloc(size_t& total,T*& p,size_t n,const char* label){
    check(cudaMalloc(reinterpret_cast<void**>(&p),n*sizeof(T)),label);total+=n*sizeof(T);
}
float3 vec(const float* a){return make_float3(a[0],a[1],a[2]);}
}

// The body that bends. at: its corners in this picture and in the last one.
struct Body {
    MeshSkin* skin=nullptr;unsigned *index=nullptr,*normal=nullptr;float4* at[2]{};int* order=nullptr;
    std::vector<int> steps;                          // how many boxes of order close together, leaves first
    int corners=0,triangles=0,now=0;bool fresh=true;Skeleton last{};
};
struct SeaModels {SceneMesh m[SceneMeshes]{};float4 ball[SceneMeshes]{};std::vector<void*> all;size_t bytes=0;Body body;float4* rock=nullptr;int* wall=nullptr;int walls=0;float shoreX=0,shoreZ=0;};
void viewCreate(SeaView& v,int R){
    viewDestroy(v);
    State* s=new State;v.impl=s;
    try{
        Field& f=s->f;
        f.vr=R>1?2:1;f.nx=f.nz=int(SeaL)*f.vr;f.ny=int(SeaH)*f.vr;f.plane=f.nx*f.ny;f.texel=1.f/f.vr;f.peak=f.crest=SeaH;
        int total=0;
        for(int n=f.nx;f.mips<MaxMips;n/=2){f.size[f.mips]=n;f.offset[f.mips++]=total;total+=n*n;if(n&1)break;}
        size_t cells=size_t(f.plane)*f.nz;
        alloc(s->fixed,s->mass,cells,"surface mass");alloc(s->fixed,s->a,cells,"surface scratch");alloc(s->fixed,s->b,cells,"surface scratch");
        alloc(s->fixed,s->volume,cells,"surface volume");alloc(s->fixed,s->level,total,"levels");alloc(s->fixed,s->top,total,"bounds");
        alloc(s->fixed,s->raw,f.nx*f.nz,"crests");
        f.ripStride=0;
        for(int m=0;m<RipLevels;m++){f.ripOffset[m]=f.ripStride;f.ripStride+=(RN>>m)*(RN>>m);}
        alloc(s->fixed,s->waves,RN*RN,"ripple spectrum");alloc(s->fixed,s->ripples,size_t(RipMaps)*f.ripStride,"ripples");
        f.level=s->level;f.top=s->top;f.ripples=s->ripples;
#ifdef SEA_CPU
        f.volume=s->volume;
#else
        cudaChannelFormatDesc format=cudaCreateChannelDesc<ushort2>();
        check(cudaMalloc3DArray(&s->array,&format,make_cudaExtent(f.nx,f.ny,f.nz)),"water texture");s->fixed+=cells*4;
        cudaResourceDesc rd{};rd.resType=cudaResourceTypeArray;rd.res.array.array=s->array;
        cudaTextureDesc td{};
        td.addressMode[0]=td.addressMode[2]=cudaAddressModeWrap;td.addressMode[1]=cudaAddressModeClamp;
        td.filterMode=cudaFilterModeLinear;td.readMode=cudaReadModeNormalizedFloat;td.normalizedCoords=1;
        check(cudaCreateTextureObject(&s->texture,&rd,&td,nullptr),"water sampler");
        f.volume=s->texture;
#endif
    }catch(...){viewDestroy(v);throw;}
}
// Brings the old man into his new pose. Returns where his corners were before.
static const float4* bend(SeaModels& k,const float* bones,float second,bool reset){
    Body& b=k.body;const SceneMesh& m=k.m[Man];
    Skeleton s;std::memcpy(s.m,bones,sizeof s.m);s.second=second;
    // A sphere around him wherever he is: from the middle of his body as far as he can reach.
    const float x=0.f,y=3.75f,z=-.2f;k.ball[Man]=make_float4(s.m[0]*x+s.m[1]*y+s.m[2]*z+s.m[3],s.m[4]*x+s.m[5]*y+s.m[6]*z+s.m[7],s.m[8]*x+s.m[9]*y+s.m[10]*z+s.m[11],4.7f);
    if(!b.fresh&&!std::memcmp(&s,&b.last,sizeof s))return b.at[b.now];       // he did not move
    b.now^=1;b.last=s;
    bendSkin<<<blocks(b.corners),NT>>>(s,b.skin,b.at[b.now],b.normal,b.corners);
    bendTriangles<<<blocks(b.triangles),NT>>>(b.index,b.at[b.now],b.normal,const_cast<MeshTri*>(m.tri),const_cast<MeshCorner*>(m.corner),b.triangles);
    int from=0;for(int n:b.steps){closeBoxes<<<blocks(n),NT>>>(b.order+from,n,m.tri,const_cast<MeshNode*>(m.node));from+=n;}
    const bool first=b.fresh;b.fresh=false;
    return b.at[first||reset?b.now:b.now^1];
}
SeaModels* modelsCreate(const MeshModel* const given[4]){
    auto* k=new SeaModels;
    try{
        const MeshModel* model[SceneMeshes]={given[0],given[1],given[2]};model[Man]=given[3];
        if(given[0])for(size_t i=0;i<given[0]->parts.size()&&i<2;i++)model[3+i]=&given[0]->parts[i];
        for(int i=0;i<SceneMeshes;i++){
            if(!model[i])continue;
            const MeshModel& a=*model[i];SceneMesh& m=k->m[i];
            // A sphere around it, for rays that pass by.
            const MeshNode& q=a.nodes[0];
            float3 c=make_float3(.5f*(q.lo[0]+q.hi[0]),.5f*(q.lo[1]+q.hi[1]),.5f*(q.lo[2]+q.hi[2]));float far=0.f;
            for(const MeshTri& t:a.tris)for(int j=0;j<3;j++){
                const float3 e=j==0?make_float3(0,0,0):j==1?t.e1:t.e2;
                const float x=t.a.x+e.x-c.x,y=t.a.y+e.y-c.y,z=t.a.z+e.z-c.z;far=std::fmax(far,x*x+y*y+z*z);
            }
            k->ball[i]=make_float4(c.x,c.y,c.z,std::sqrt(far)*1.001f+.01f);
            if(a.images.size()>size_t(MeshImages))throw std::runtime_error("A model uses more than five texture sets.");
            auto send=[&](auto*& to,const auto& from,const char* what){
                using T=std::remove_const_t<std::remove_pointer_t<std::decay_t<decltype(to)>>>;
                T* p=nullptr;alloc(k->bytes,p,from.size(),what);k->all.push_back(p);
                check(cudaMemcpy(p,from.data(),from.size()*sizeof(T),cudaMemcpyHostToDevice),what);to=p;
            };
            send(m.tri,a.tris,"model triangles");send(m.corner,a.corners,"model corners");send(m.node,a.nodes,"model tree");send(m.mat,a.mats,"model materials");
            for(size_t j=0;j<a.images.size();j++){m.size[j]=a.images[j].size;send(m.paint[j],a.images[j].paint,"model paint");send(m.relief[j],a.images[j].relief,"model relief");}
            if(i==3||i==4)for(int j=0;j<MeshImages;j++){m.size[j]=k->m[0].size[j];m.paint[j]=k->m[0].paint[j];m.relief[j]=k->m[0].relief[j];}   // oars share the boat's textures
        }
        if(model[Man]){
            const MeshModel& a=*model[Man];Body& b=k->body;
            if(a.skin.empty()||a.bones.size()!=sizeof(Skeleton::m)/48)throw std::runtime_error("The old man has no skeleton.");
            b.corners=int(a.skin.size());b.triangles=int(a.tris.size());
            // Children come after their parents, so one pass backwards finds how long each box has to wait.
            const int n=int(a.nodes.size());std::vector<int> wait(n,0),order;int most=0;
            for(int i=n-1;i>=0;i--){const MeshNode& q=a.nodes[i];if(!q.count)wait[i]=1+std::max(wait[q.left],wait[q.left+1]);most=std::max(most,wait[i]);}
            b.steps.assign(most+1,0);for(int w:wait)b.steps[w]++;
            std::vector<int> from(most+2,0);for(int i=0;i<=most;i++)from[i+1]=from[i]+b.steps[i];
            order.resize(n);for(int i=0;i<n;i++)order[from[wait[i]]++]=i;
            auto keep=[&](auto*& p,size_t count,const char* what){alloc(k->bytes,p,count,what);k->all.push_back(p);};
            keep(b.skin,a.skin.size(),"skin");keep(b.index,a.index.size(),"skin corners");keep(b.order,order.size(),"skin tree");keep(b.normal,a.skin.size(),"skin normals");
            for(auto*& p:b.at)keep(p,a.skin.size(),"skin places");
            check(cudaMemcpy(b.skin,a.skin.data(),a.skin.size()*sizeof(MeshSkin),cudaMemcpyHostToDevice),"skin");
            check(cudaMemcpy(b.index,a.index.data(),a.index.size()*4,cudaMemcpyHostToDevice),"skin corners");
            check(cudaMemcpy(b.order,order.data(),order.size()*4,cudaMemcpyHostToDevice),"skin tree");
        }
        if(given[2]){
            const ShoreShape o=shoreShape(*given[2],-IslandHigh);
            k->shoreX=o.x;k->shoreZ=o.z;k->walls=int(o.wall.size());
            alloc(k->bytes,k->rock,o.rock.size(),"shore");k->all.push_back(k->rock);check(cudaMemcpy(k->rock,o.rock.data(),o.rock.size()*sizeof(float4),cudaMemcpyHostToDevice),"shore");
            if(k->walls){alloc(k->bytes,k->wall,o.wall.size(),"shore");k->all.push_back(k->wall);check(cudaMemcpy(k->wall,o.wall.data(),o.wall.size()*sizeof(int),cudaMemcpyHostToDevice),"shore");}
        }
        // Corners know how much sky they see. The lighthouse and its rock shade each other.
        Scene c{};
        for(int i=0;i<SceneMeshes;i++){c.m[i]=k->m[i];c.m[i].on=k->m[i].node!=nullptr;c.m[i].ax=make_float3(1,0,0);c.m[i].ay=make_float3(0,1,0);c.m[i].az=make_float3(0,0,1);}
#ifdef SEA_CPU
        const int rays=16;
#else
        const int rays=192;
#endif
        for(int i=0;i<SceneMeshes;i++)if(model[i]){
            const int n=int(model[i]->tris.size());
            for(int from=0;from<n;from+=65536){                                   // in portions, so that Windows does not lose its patience
                const int to=std::min(n,from+65536);
                openCorners<<<blocks((to-from)*3),NT>>>(c,i,i==0?1:i<3?6:i==Man?1|1<<Man:1<<i,const_cast<MeshCorner*>(k->m[i].corner),from,to,rays);
            }
        }
        check(cudaGetLastError(),"model shading");check(cudaDeviceSynchronize(),"model shading");
    }catch(...){modelsDestroy(k);throw;}
    return k;
}
void modelsDestroy(SeaModels* k)noexcept{if(!k)return;cudaDeviceSynchronize();for(void* p:k->all)cudaFree(p);delete k;}
std::size_t modelsBytes(const SeaModels* k){return k?k->bytes:0;}
void viewSize(SeaView& v,int w,int h){
    auto* s=static_cast<State*>(v.impl);
    if(!s||w<16||h<16)throw std::runtime_error("Invalid view size.");
    if(s->w==w&&s->h==h)return;
    cudaDeviceSynchronize();s->freeScreen();
    size_t n=size_t(w)*h;
    alloc(s->screen,s->image,n,"image");alloc(s->screen,s->history,n,"history");alloc(s->screen,s->resolved,n,"resolved image");
    alloc(s->screen,s->spray,n,"spray image");alloc(s->screen,s->pixels,n,"pixels");
    alloc(s->screen,s->hits,n,"first hits");
    s->w=w;s->h=h;
}
#ifndef SEA_CPU
static void sendVolume(cudaArray_t to,const Field& f,ushort2* from,int rows){
    cudaMemcpy3DParms c{};
    c.srcPtr=make_cudaPitchedPtr(from,f.nx*sizeof(ushort2),f.nx,f.ny);c.dstArray=to;
    c.extent=make_cudaExtent(f.nx,rows,f.nz);c.kind=cudaMemcpyDeviceToDevice;
    check(cudaMemcpy3DAsync(&c),"copy water texture");
}
#endif
// Returns how many rows changed.
static int buildVolume(Field& f,int& before,float peak,const Sea& sea,unsigned* mass,float2* a,float2* b,ushort2* volume){
    // Air above the waves needs no work, apart from wiping what was there before.
    f.tall=peak>0.f?std::min(f.ny,int(std::ceil((peak+2.f)*f.vr))+2):f.ny;
    const int rows=std::max(f.tall,before);
    if(rows>f.tall)check(cudaMemset2DAsync(volume+size_t(f.nx)*f.tall,size_t(f.plane)*sizeof(ushort2),0,size_t(f.nx)*(rows-f.tall)*sizeof(ushort2),f.nz),"clear the air");
    before=f.tall;
    const int cells=f.nx*f.tall*f.nz;
    check(cudaMemsetAsync(mass,0,sizeof(unsigned)*size_t(f.plane)*f.nz),"clear mass");
    const float ratio=float(f.vr)/sea.R;
    depositSea<<<blocks(sea.count),NT>>>(f,sea.pos,sea.count,mass,1024.f*ratio*ratio*ratio);
    blurX<<<blocks(cells),NT>>>(f,mass,a);
    blurY<<<blocks(cells),NT>>>(f,a,b);
    blurZ<<<blocks(cells),NT>>>(f,b,volume);
    if(sea.hull.on){int n=int(std::ceil(2.f*sea.hull.radius*f.vr))+2;closeHull<<<blocks(n*n*n),NT>>>(f,sea.hull,n,volume);}
    return rows;
}
SeaVolume viewVolume(const SeaView& v){
    auto* s=static_cast<State*>(v.impl);SeaVolume o;
    if(s&&s->built){o.data=s->volume;o.vr=s->f.vr;o.nx=s->f.nx;o.ny=s->f.ny;o.nz=s->f.nz;o.peak=s->f.peak;
        // The step that asks for this is the first to use the new floor.
        if(s->moved){s->standing=1-s->standing;s->moved=false;}
        if(v.tuned&&s->next.map)o.floor=s->next;
    }
    return o;
}
static void buildZone(State* s,const Sea& zone,float peak){
    Field& f=s->f;Field& q=s->zf;
    const int vr=std::max(2,zone.R*3/4);
    if(q.vr!=vr){
        cudaDeviceSynchronize();
        void* old[]={s->zmass,s->za,s->zb,s->zvolume,s->zlevel,s->ztop};for(void* p:old)if(p)cudaFree(p);
        s->zmass=nullptr;s->za=s->zb=nullptr;s->zvolume=nullptr;s->zlevel=s->ztop=nullptr;q=Field{};
        const int n=int(ZoneL)*vr,h=int(ZoneH)*vr;
        const size_t cells=size_t(n)*h*n;
        alloc(s->fixed,s->zmass,cells,"fine surface mass");alloc(s->fixed,s->za,cells,"fine surface scratch");alloc(s->fixed,s->zb,cells,"fine surface scratch");
        alloc(s->fixed,s->zvolume,cells,"fine surface volume");alloc(s->fixed,s->zlevel,n*n,"fine levels");alloc(s->fixed,s->ztop,n*n,"fine crests");
#ifndef SEA_CPU
        if(s->ztexture){cudaDestroyTextureObject(s->ztexture);s->ztexture=0;}
        if(s->zarray){cudaFreeArray(s->zarray);s->zarray=nullptr;}
        cudaChannelFormatDesc format=cudaCreateChannelDesc<ushort2>();
        check(cudaMalloc3DArray(&s->zarray,&format,make_cudaExtent(n,h,n)),"fine water texture");s->fixed+=cells*4;
        cudaResourceDesc rd{};rd.resType=cudaResourceTypeArray;rd.res.array.array=s->zarray;
        cudaTextureDesc td{};
        td.addressMode[0]=td.addressMode[2]=cudaAddressModeWrap;td.addressMode[1]=cudaAddressModeClamp;
        td.filterMode=cudaFilterModeLinear;td.readMode=cudaReadModeNormalizedFloat;td.normalizedCoords=1;
        check(cudaCreateTextureObject(&s->ztexture,&rd,&td,nullptr),"fine water sampler");
#endif
        s->ztall=0;q.nx=q.nz=n;q.ny=h;q.plane=n*h;q.texel=1.f/vr;q.vr=vr;
    }
    q.mid=zone.centre;q.floor=f.floor;
    const int rows=buildVolume(q,s->ztall,peak,zone,s->zmass,s->za,s->zb,s->zvolume);(void)rows;
    s->inside=InPatch{zone.centre.x,zone.centre.z,zone.shift.x,zone.shift.z,1};
    if(zone.ashore)soakRock<<<blocks(q.nx*q.tall*q.nz),NT>>>(q,zone.rock,s->inside,s->zvolume);
#ifdef SEA_CPU
    f.fine=s->zvolume;
#else
    sendVolume(s->zarray,q,s->zvolume,rows);f.fine=s->ztexture;
#endif
    columns<<<blocks(q.nx*q.nz),NT>>>(q,s->zvolume,s->zlevel,s->ztop,true);
    f.near=1;f.nvr=q.vr;f.nn=q.nx;f.nh=q.ny;f.mid=zone.centre;f.ashore=zone.ashore;f.real=zone.world;
}
void viewSurface(SeaView& v,const Sea& sea,const Sea* zone){
    auto* s=static_cast<State*>(v.impl);
    Field& f=s->f;
    stages.start();
    // The highest water of the last picture, unless this sea is brand new.
    const float peak=v.tuned&&sea.frame>1&&s->built?f.peak:0.f;
    f.floor=SeaFloor{};
    if(v.tuned&&zone&&zone->floor.map)f.floor=zone->floor;
    const int rows=buildVolume(f,s->tall,peak,sea,s->mass,s->a,s->b,s->volume);(void)rows;s->built=true;
#ifndef SEA_CPU
    sendVolume(s->array,f,s->volume,rows);
#endif
    columns<<<blocks(f.nx*f.nz),NT>>>(f,s->volume,s->level,s->raw,false);
    stages.mark("sea   surface");
    f.near=0;f.ashore=0;
    if(zone&&zone->impl&&zone->count>100&&zone->faces){
        buildZone(s,*zone,zone->ashore&&peak>0.f?std::fmax(peak,s->pf.vr?s->ppeak:0.f):peak);
        if(!f.ashore)raiseMaps<<<blocks(f.nx*f.nz),NT>>>(f,s->zlevel,s->ztop,s->level,s->raw);
    }
    for(int m=0;m<f.mips;m++){
        int n=f.size[m]*f.size[m];
        mipMax<<<blocks(n),NT>>>(f,s->raw,s->top,m);
        if(m)mipMean<<<blocks(n),NT>>>(f,s->level,m);
    }
    stages.mark("fine  surface and maps");
    check(cudaGetLastError(),"surface");
    // The 4-unit maps are small enough to hand to the camera every step.
    int m=f.vr==2?3:2,n=f.size[m];
    auto& l=v.look;
    l.n=n;l.texel=f.texel*(1<<m);l.level.resize(n*n);l.top.resize(n*n);
    check(cudaMemcpy(l.level.data(),s->level+f.offset[m],sizeof(float)*n*n,cudaMemcpyDeviceToHost),"read levels");
    check(cudaMemcpy(l.top.data(),s->top+f.offset[m],sizeof(float)*n*n,cudaMemcpyDeviceToHost),"read crests");
    float highest=0.f;for(float a:l.top)highest=highest>a?highest:a;
    const float rise=f.surf.map?std::fmax(0.f,f.crest-f.peak):0.f;
    f.peak=l.peak=highest+.01f;f.crest=f.peak+rise;
    if(v.tuned){
        // How deep the fine water has to reach in the next step.
        constexpr float Deep=5.f;
        if(!s->ground[0])for(float*& p:s->ground)alloc(s->fixed,p,n*n,"fine water floor");
        std::vector<float> g(n*n);float high=1.f;
        for(int i=0;i<n*n;i++){g[i]=std::fmax(1.f,l.level[i]-Deep);high=std::fmax(high,g[i]);}
        check(cudaMemcpy(s->ground[1-s->standing],g.data(),sizeof(float)*n*n,cudaMemcpyHostToDevice),"fine water floor");
        s->next=SeaFloor{};s->next.map=s->ground[1-s->standing];s->next.n=n;s->next.texel=l.texel;s->next.high=high+3.7f/FloorSteep;
        s->moved=true;
    }
}
// Draws the markers of the patch into a volume, like those of the sea.
static int patchDetail(int R){return std::max(2,std::min(4,R*3/4));}
size_t viewPatchBytes(int R){
    const size_t vr=patchDetail(R),n=size_t(PatchL)*vr,h=size_t(PatchH)*vr;
    return n*h*n*28+n*n*8;
}
static void dropPatch(State* s){
    if(!s->pf.vr)return;
    cudaDeviceSynchronize();
    void* old[]={s->pmass,s->pa,s->pb,s->pvolume,s->plevel,s->ptop};for(void* p:old)if(p)cudaFree(p);
    s->pmass=nullptr;s->pa=s->pb=nullptr;s->pvolume=nullptr;s->plevel=s->ptop=nullptr;
#ifndef SEA_CPU
    if(s->ptexture){cudaDestroyTextureObject(s->ptexture);s->ptexture=0;}
    if(s->parray){cudaFreeArray(s->parray);s->parray=nullptr;}
#endif
    s->fixed-=s->patchBytes;s->patchBytes=0;s->pf=Field{};
}
static void buildPatch(SeaView& v,State* s,const Sea& sea){
    Field &f=s->f,&q=s->pf;
    const int vr=patchDetail(sea.R);
    if(q.vr!=vr){
        dropPatch(s);
        if(!s->pblocks)alloc(s->fixed,s->pblocks,blocksBefore(PatchBlocks,TallLevels),"surf crests");
        if(!s->plook){alloc(s->fixed,s->plook,PatchLook*PatchLook,"surf levels");for(float*& p:s->pground)alloc(s->fixed,p,PatchLook*PatchLook,"fine water floor");}
        const size_t before=s->fixed;
        const int n=int(PatchL)*vr,h=int(PatchH)*vr;const size_t cells=size_t(n)*h*n;
        alloc(s->fixed,s->pmass,cells,"surf surface");alloc(s->fixed,s->pa,cells,"surf surface");alloc(s->fixed,s->pb,cells,"surf surface");
        alloc(s->fixed,s->pvolume,cells,"surf surface");alloc(s->fixed,s->plevel,size_t(n)*n,"surf levels");alloc(s->fixed,s->ptop,size_t(n)*n,"surf crests");
#ifndef SEA_CPU
        cudaChannelFormatDesc format=cudaCreateChannelDesc<ushort2>();
        check(cudaMalloc3DArray(&s->parray,&format,make_cudaExtent(n,h,n)),"surf texture");s->fixed+=cells*4;
        cudaResourceDesc rd{};rd.resType=cudaResourceTypeArray;rd.res.array.array=s->parray;
        cudaTextureDesc td{};
        td.addressMode[0]=td.addressMode[1]=td.addressMode[2]=cudaAddressModeClamp;
        td.filterMode=cudaFilterModeLinear;td.readMode=cudaReadModeNormalizedFloat;td.normalizedCoords=1;
        check(cudaCreateTextureObject(&s->ptexture,&rd,&td,nullptr),"surf sampler");
#endif
        s->patchBytes=s->fixed-before;s->ptall=0;q.nx=q.nz=n;q.ny=h;q.plane=n*h;q.texel=1.f/vr;q.vr=vr;
    }
    const int rows=buildVolume(q,s->ptall,sea.top,sea,s->pmass,s->pa,s->pb,s->pvolume);(void)rows;
    soakRock<<<blocks(q.nx*q.tall*q.nz),NT>>>(q,sea.rock,InPatch{},s->pvolume);
#ifdef SEA_CPU
    f.surf.water=s->pvolume;
#else
    sendVolume(s->parray,q,s->pvolume,rows);f.surf.water=s->ptexture;
#endif
    columns<<<blocks(q.nx*q.nz),NT>>>(q,s->pvolume,s->plevel,s->ptop,false);
    if(f.near&&f.ashore)raisePatch<<<blocks(q.nx*q.nz),NT>>>(q,s->inside,f.nvr,f.nn,s->zlevel,s->ztop,s->plevel,s->ptop);
    patchTall<<<blocks(PatchBlocks*PatchBlocks),NT>>>(q,s->ptop,s->pblocks);
    lookDown<<<blocks(PatchLook*PatchLook),NT>>>(q,sea.rock,s->plevel,s->ptop,s->plook);
    // What the camera and the oars need to know, and how deep the fine water has to reach here.
    constexpr int N=PatchLook*PatchLook;constexpr float Deep=5.f;
    std::vector<float2> down(N);check(cudaMemcpy(down.data(),s->plook,N*sizeof(float2),cudaMemcpyDeviceToHost),"read surf levels");
    auto& l=v.shoal;l.n=PatchLook;l.texel=4.f;l.level.resize(N);l.top.resize(N);l.peak=0;
    for(int i=0;i<N;i++){l.level[i]=down[i].x;l.top[i]=down[i].y;l.peak=std::fmax(l.peak,l.top[i]);}
    // Squares full of rock take the height of the water next to them.
    for(int pass=0;pass<4;pass++){
        const auto was=l.level;
        for(int z=0;z<PatchLook;z++)for(int x=0;x<PatchLook;x++)if(was[x+PatchLook*z]<0.f){
            float a=0,n=0;for(int k=0;k<9;k++){const int i=x+k%3-1,j=z+k/3-1;if(i<0||j<0||i>=PatchLook||j>=PatchLook||was[i+PatchLook*j]<0.f)continue;a+=was[i+PatchLook*j];n++;}
            if(n>0)l.level[x+PatchLook*z]=a/n;
        }
    }
    for(float& a:l.level)if(a<0.f)a=SeaDepth;
    s->ppeak=l.peak+.01f;
    std::vector<float> g(N);float high=1.f;
    for(int i=0;i<N;i++){g[i]=std::fmax(1.f,l.level[i]-Deep);high=std::fmax(high,g[i]);}
    check(cudaMemcpy(s->pground[1-s->pstanding],g.data(),sizeof(float)*N,cudaMemcpyHostToDevice),"fine water floor");
    s->pnext=SeaFloor{};s->pnext.map=s->pground[1-s->pstanding];s->pnext.n=PatchLook;s->pnext.texel=4.f;s->pnext.high=high+3.7f/FloorSteep;s->pmoved=true;
    f.surf.vr=q.vr;f.surf.nn=q.nx;f.surf.nh=q.ny;f.surf.level=s->plevel;f.surf.tall=s->pblocks;
}
SeaVolume viewShoal(const SeaView& v){
    auto* s=static_cast<State*>(v.impl);SeaVolume o;
    if(s&&s->pf.vr&&s->ppeak>0.f){o.data=s->pvolume;o.vr=s->pf.vr;o.nx=s->pf.nx;o.ny=s->pf.ny;o.nz=s->pf.nz;o.peak=s->ppeak;
        if(s->pmoved){s->pstanding=1-s->pstanding;s->pmoved=false;}
        if(v.tuned&&s->pnext.map)o.floor=s->pnext;
    }
    return o;
}
void viewShore(SeaView& v,const SeaFrame& r,float dt,Sea* patch,bool keep){
    for(float4& a:v.air.shore)a=make_float4(0,0,0,0);
    auto* s=static_cast<State*>(v.impl);
    Field& f=s->f;Shore& q=s->shore;
    if(patch&&(!patch->impl||patch->count<100||!patch->faces))patch=nullptr;
    // Real water fades in over the sea, but only once the cheap surf has gone, and out again
    // before that comes back. The caller keeps the patch going until blend is zero.
    const bool cheap=f.surf.map&&!f.surf.real&&q.power>0.f&&s->shoreSteps>2;
    const bool real=patch!=nullptr&&(f.surf.real||!cheap||!keep);
    if(!patch)dropPatch(s);
    if(real!=(f.surf.real!=0)){
        f.surf.mix=real&&!s->shored&&keep?1.f:0.f;f.surf.map=nullptr;s->shoreSteps=0;q.power=real?1.f:0.f;
    }
    if(real)f.surf.mix=std::fmin(1.f,std::fmax(0.f,f.surf.mix+(keep?.7f:-.9f)*dt));
    v.blend=real?f.surf.mix:0.f;s->shored=true;
    f.surf.real=real&&f.surf.map?1:0;
    const bool on=(real||(r.look.surf>0&&!patch))&&r.models&&r.models->rock&&r.land.on&&s->built;
    // Fades in and out, so that the sea does not jump.
    q.power=std::fmin(1.f,std::fmax(0.f,q.power+(on?.8f:-1.2f)*dt));
    if(!r.models||!r.models->rock||(!on&&q.power<=0.f)){f.surf.map=nullptr;f.surf.real=0;f.crest=f.peak;q.power=0.f;return;}
    if(dt<=0.f&&f.surf.map)return;
    stages.start();
    constexpr size_t N=size_t(ShoreN)*ShoreN;
    if(!s->shoreMap){
        alloc(s->fixed,q.tide,N,"surf");for(int i=0;i<2;i++){alloc(s->fixed,q.echo[i],N,"surf");alloc(s->fixed,q.flow[i],N,"surf");alloc(s->fixed,q.coast[i],N,"surf");}
        q.drops=24576;alloc(s->fixed,q.drop,q.drops,"surf spray");alloc(s->fixed,q.fly,q.drops,"surf spray");
        alloc(s->fixed,s->shoreMap,N,"surf");alloc(s->fixed,s->shoreWet,N,"surf");alloc(s->fixed,s->shoreRises,blocksBefore(ShoreRise,RiseLevels),"surf");
        s->shoreSteps=0;
    }
    if(!f.surf.map&&q.power<.1f||!s->shoreSteps){          // calm water to begin with
        for(int i=0;i<2;i++){check(cudaMemset(q.echo[i],0,N*sizeof(float2)),"surf");check(cudaMemset(q.flow[i],0,N*sizeof(float4)),"surf");check(cudaMemset(q.coast[i],0,N*sizeof(float4)),"surf");}
        check(cudaMemset(q.fly,0,q.drops*sizeof(float4)),"surf spray");s->shoreNow=0;
    }
    q.x=r.models->shoreX;q.z=r.models->shoreZ;q.base=r.land.o.y;q.rock=r.models->rock;q.wall=r.models->wall;q.walls=r.models->walls;q.storm=r.storm;q.seed=++s->shoreSteps;
    f.surf.o=r.land.o;f.surf.ax=r.land.ax;f.surf.az=r.land.az;f.surf.x=q.x;f.surf.z=q.z;q.real=real;
    if(real){f.surf.cx=patch->patch.o.x+patch->patch.x-.5f*PatchL;f.surf.cz=patch->patch.o.z+patch->patch.z-.5f*PatchL;buildPatch(v,s,*patch);f.surf.real=1;stages.mark("surf  surface");}
    // The wind blows the way the waves run.
    const float gale=4.f+16.f*r.storm;q.wind=make_float3(gale*r.land.ax.x,0.f,gale*r.land.az.x);
    dt=std::fmin(dt,.05f);
    const int parts=std::max(1,int(std::ceil(dt*22.f/(.55f*ShoreCell))));q.dt=dt/parts;
    shoreTide<<<blocks(N),NT>>>(f,q);
    int& e=s->shoreNow;const int side=e&1;int echo=e>>1;
    if(!real)for(int i=0;i<parts;i++){shoreEcho<<<blocks(N),NT>>>(q,echo);echo^=1;}
    if(dt>0.f)shoreFlow<<<blocks(N),NT>>>(q,echo,side,dt);
    const int now=dt>0.f?side^1:side;
    shoreMap<<<blocks(N),NT>>>(q,echo,now,s->shoreMap,s->shoreWet);
    shoreRise<<<blocks(ShoreRise*ShoreRise),NT>>>(s->shoreMap,s->shoreRises);
    if(dt>0.f&&!real)shoreSpray<<<blocks(q.drops),NT>>>(q,now,s->shoreMap,dt);
    if(v.listen&&!real){
        if(!s->shoreHeard)alloc(s->fixed,s->shoreHeard,16,"ears");
        check(cudaMemset(s->shoreHeard,0,16*sizeof(float4)),"ears");
        hearShore<<<blocks(q.walls),NT>>>(q,now,s->shoreHeard);
        float4 a[16];check(cudaMemcpy(a,s->shoreHeard,sizeof a,cudaMemcpyDeviceToHost),"ears");
        for(int i=0;i<16;i++){const float k=q.power*q.power,x=a[i].y,z=a[i].z;v.air.shore[i]=make_float4(k*a[i].x,k*(r.land.o.x*a[i].x+r.land.ax.x*x+r.land.az.x*z),0.f,k*(r.land.o.z*a[i].x+r.land.ax.z*x+r.land.az.z*z));}
    }
    e=now|echo<<1;
    float rise[ShoreRise*ShoreRise];check(cudaMemcpy(rise,s->shoreRises,sizeof rise,cudaMemcpyDeviceToHost),"read surf");
    float most=0.f;bool sane=true;for(float a:rise){sane=sane&&a>=0.f&&a<40.f;most=std::fmax(most,a);}
    if(!sane){s->shoreSteps=0;v.upset++;f.surf.map=nullptr;f.surf.real=0;f.crest=f.peak;return;}
    f.crest=f.peak+most;v.swell=most;
    // Wider blocks out of the smallest. extra: how many of those a block looks around itself.
    auto widen=[&](const float* small,int n0,int levels,float* to,auto extra){
        std::vector<float> all(size_t(blocksBefore(n0,levels)));std::copy(small,small+n0*n0,all.begin());
        for(int k=1;k<levels;k++){
            const int n=blocksAt(n0,k),w=1<<k,e=extra(k);float* out=all.data()+blocksBefore(n0,k);
            for(int z=0;z<n;z++)for(int x=0;x<n;x++){
                float a=0.f;
                for(int j=std::max(0,z*w-e);j<std::min(n0,(z+1)*w+e);j++)for(int i=std::max(0,x*w-e);i<std::min(n0,(x+1)*w+e);i++)a=std::fmax(a,small[i+n0*j]);
                out[x+n*z]=a;
            }
        }
        check(cudaMemcpy(to,all.data(),all.size()*sizeof(float),cudaMemcpyHostToDevice),"surf heights");
    };
    // The smallest already reach a whole block (surf) or half a block (patch) further.
    if(!real)widen(rise,ShoreRise,RiseLevels,s->shoreRises,[](int k){return std::max(0,int(std::ceil(.43f*float(1<<k)-1.f)));});
    if(real){
        float tall[PatchBlocks*PatchBlocks];check(cudaMemcpy(tall,s->pblocks,sizeof tall,cudaMemcpyDeviceToHost),"read surf");
        const float top=*std::max_element(tall,tall+PatchBlocks*PatchBlocks);
        widen(tall,PatchBlocks,TallLevels,s->pblocks,[](int k){return int(std::ceil(.57f*float(1<<k)-.5f));});
        f.crest=std::fmax(f.peak,top);patch->top=std::fmin(PatchH-1.f,std::fmax(top,f.peak)+1.f);v.swell=std::fmax(0.f,f.crest-f.peak);
    }
    f.surf.map=s->shoreMap;f.surf.wet=s->shoreWet;f.surf.rise=s->shoreRises;
    check(cudaGetLastError(),"surf");stages.mark("surf");
}
float SeaLook::height(float x,float z)const{
    if(!n)return SeaDepth;
    x=x/texel-.5f;z=z/texel-.5f;
    int i=int(std::floor(x)),j=int(std::floor(z));x-=i;z-=j;
    auto at=[&](int a,int b){a%=n;b%=n;return level[(a<0?a+n:a)+n*(b<0?b+n:b)];};
    return (at(i,j)*(1-x)+at(i+1,j)*x)*(1-z)+(at(i,j+1)*(1-x)+at(i+1,j+1)*x)*z;
}
float SeaLook::highest(float x,float z,float r)const{
    float a=0;
    for(int j=int(std::floor((z-r)/texel));j<=int(std::floor((z+r)/texel));j++)
        for(int i=int(std::floor((x-r)/texel));i<=int(std::floor((x+r)/texel));i++){
            int p=i%n,q=j%n;a=std::fmax(a,top[(p<0?p+n:p)+n*(q<0?q+n:q)]);
        }
    return a;
}
#include "weather.h"
#ifndef SEA_CPU
static void noiseTexture(cudaArray_t& array,cudaTextureObject_t& texture,unsigned char* from,int n){
    cudaChannelFormatDesc format=cudaCreateChannelDesc<unsigned char>();
    check(cudaMalloc3DArray(&array,&format,make_cudaExtent(n,n,n)),"cloud noise");
    cudaMemcpy3DParms c{};c.srcPtr=make_cudaPitchedPtr(from,n,n,n);c.dstArray=array;c.extent=make_cudaExtent(n,n,n);c.kind=cudaMemcpyDeviceToDevice;
    check(cudaMemcpy3D(&c),"copy cloud noise");
    cudaResourceDesc rd{};rd.resType=cudaResourceTypeArray;rd.res.array.array=array;
    cudaTextureDesc td{};td.addressMode[0]=td.addressMode[1]=td.addressMode[2]=cudaAddressModeWrap;
    td.filterMode=cudaFilterModeLinear;td.readMode=cudaReadModeNormalizedFloat;td.normalizedCoords=1;
    check(cudaCreateTextureObject(&texture,&rd,&td,nullptr),"cloud noise sampler");
}
#endif
#ifndef SEA_CPU
// A block of data as a texture that repeats sideways but not upwards. Its rows run x, z, y.
template<class T>static void towerTexture(cudaArray_t& array,cudaTextureObject_t& texture,const void* from,int n,int high,bool host){
    cudaMemcpy3DParms c{};c.extent=make_cudaExtent(n,n,high);
    if(!array){cudaChannelFormatDesc format=cudaCreateChannelDesc<T>();check(cudaMalloc3DArray(&array,&format,c.extent),"cloud towers");}
    c.srcPtr=make_cudaPitchedPtr(const_cast<void*>(from),n*sizeof(T),n,n);c.dstArray=array;c.kind=host?cudaMemcpyHostToDevice:cudaMemcpyDeviceToDevice;
    check(cudaMemcpy3D(&c),"copy cloud towers");
    if(texture)return;
    cudaResourceDesc rd{};rd.resType=cudaResourceTypeArray;rd.res.array.array=array;
    cudaTextureDesc td{};td.addressMode[0]=td.addressMode[1]=cudaAddressModeWrap;td.addressMode[2]=cudaAddressModeClamp;
    td.filterMode=cudaFilterModeLinear;td.readMode=cudaReadModeNormalizedFloat;td.normalizedCoords=1;
    check(cudaCreateTextureObject(&texture,&rd,&td,nullptr),"cloud tower sampler");
}
#endif
// The extreme clouds for this picture. False while they are still growing: until
// then the other clouds stay.
static bool extremeFor(State& s,const SeaFrame& r,Air& a){
    Extreme& e=s.extreme;
    const dim3 b(8,8,1);
    if(!e.grown){
        if(!e.growing.valid())e.growing=std::async(std::launch::async,growTowers,TowerSeed,SunsetWay);
        if(!r.reset&&e.growing.wait_for(std::chrono::seconds(0))!=std::future_status::ready)return false;
        e.field=e.growing.get();e.grown=true;
        TowerField& f=e.field;
        alloc(s.fixed,e.busy,f.busy.size(),"cloud towers");check(cudaMemcpy(e.busy,f.busy.data(),f.busy.size(),cudaMemcpyHostToDevice),"cloud towers");
        alloc(s.fixed,e.clear,f.clear.size(),"clean air");check(cudaMemcpy(e.clear,f.clear.data(),f.clear.size()*sizeof(float4),cudaMemcpyHostToDevice),"clean air");
        alloc(s.fixed,e.many,f.many.size(),"clean air");check(cudaMemcpy(e.many,f.many.data(),f.many.size()*sizeof(float4),cudaMemcpyHostToDevice),"clean air");
        alloc(s.fixed,e.billow,size_t(ShapeN)*ShapeN*ShapeN,"billows");growBillow<<<dim3(ShapeN/8,ShapeN/8,ShapeN),b>>>(e.billow);
        alloc(s.fixed,e.shade,size_t(SunN)*SunN*SunH,"cloud shadows");
        alloc(s.fixed,e.dome,size_t(DomeW)*DomeH,"tall sky map");alloc(s.fixed,e.shown,size_t(DomeW)*DomeH,"tall sky map");alloc(s.fixed,e.bolt,size_t(BoltW)*BoltH,"lightning");
#ifdef SEA_CPU
        e.body=f.body.data();e.shades=e.shade;e.billows=e.billow;
#else
        towerTexture<unsigned char>(e.bodyArray,e.body,f.body.data(),TowerN,TowerH,true);
        noiseTexture(e.billowArray,e.billows,e.billow,ShapeN);
        s.fixed+=f.body.size()+size_t(ShapeN)*ShapeN*ShapeN+size_t(SunN)*SunN*SunH*sizeof(ushort2);
        f.body.clear();f.body.shrink_to_fit();
#endif
    }
    // Light of the hour. Only the shadows take time, so they follow over a few pictures.
    const float moon=r.look.moon?1.f:0.f,moonNow=r.hour>1.45f?s.moon:0.f;
    if(e.litHour!=r.hour||e.litMoon!=moonNow||e.litSwing!=r.swing){
        const bool jump=r.reset&&(std::fabs(e.litHour-r.hour)>.05f||std::fabs(e.litSwing-r.swing)>.05f);
        e.light=towerLight(e.field,r.hour,r.hour>1.45f?s.moon:moon,r.swing);e.litHour=r.hour;e.litMoon=moonNow;e.litSwing=r.swing;
        if(jump)e.ready=false;
    }
    Tall w{};
    w.body=e.body;w.shade=e.shades;w.billow=e.billows;w.busy=e.busy;w.clear=e.clear;w.many=e.many;
    w.light=e.light.way;w.scale=e.light.scale;for(int i=0;i<6;i++)w.level[i]=e.light.level[i];w.disc=e.light.disc;
    // You drift to and fro among them, a few metres a second, so they never get here.
    const float go=r.time*r.look.hurry;w.x=TowerWide*.5f+2500.f*std::sin(go*.002f);w.z=TowerWide*.5f+2500.f*std::sin(go*.0013f+1.f)-2500.f*std::sin(1.f);w.boil=5.f*go;
    const float full=std::fmin(1.f,std::fmax(0.f,(r.storm-.35f)*(1.f/.80f)));
    w.deck=std::fmin(1.f,full+.6f*std::fmin(1.f,s.rain));
    w.open=SunsetWay+.5f*(e.field.side-SunsetWay)*r.swing;       // between the lighthouse and the light
    // Eyes get used to the dark below a closed ceiling.
    const float wide=1.f+.8f*w.deck;w.scale=towers::mul(w.scale,wide);
    // Shadows.
    const float3 l=e.light.way,k=e.shadeWay;
    const bool turned=l.x*k.x+l.y*k.y+l.z*k.z<.9999995f;
    const bool now=!e.ready&&r.reset;
    constexpr int Parts=16;
    auto shadow=[&](int part){shadeTowers<<<(SunN*SunN/Parts+63)/64,64>>>(w,e.shade,part,Parts);};
    auto hand=[&]{
#ifndef SEA_CPU
        towerTexture<ushort2>(e.shadeArray,e.shades,e.shade,SunN,SunH,false);w.shade=e.shades;
#endif
    };
    if(now){for(int i=0;i<Parts;i++)shadow(i);hand();e.shadeWay=l;e.shading=0;}
    else{
        if(!e.shading&&turned){e.shading=Parts;e.shadeWay=l;}
        if(e.shading){Tall v=w;v.light=e.shadeWay;const int part=--e.shading;shadeTowers<<<(SunN*SunN/Parts+63)/64,64>>>(v,e.shade,part,Parts);if(!e.shading)hand();}
    }
    // The map of the sky.
    a.key=make_float3(0.f,0.f,0.f);a.low=towers::mul(e.light.low,wide*(1.f-.45f*w.deck));a.high=towers::mul(e.light.high,wide*(1.f-.45f*w.deck));a.part=0.f;a.keyDir=r.hour>1.45f?swung(MoonWay,(e.field.side-SunsetWay)*r.swing):e.light.way;
    if(now){
        for(int i=0;i<8;i++)paintTall<<<dim3((DomeW+7)/8,(DomeH/8+7)/8),b>>>(w,a,e.dome,i,8,0.f,r.index+i);
        e.ready=true;e.painting=0;
    }else if(e.ready||(!e.shading&&w.shade)){
        // Unseen until all of it is there.
        if(!e.ready&&!e.painting)e.painting=16;
        const bool still=!turned&&!e.shading;
        paintTall<<<dim3((DomeW/4+7)/8,(DomeH/4+7)/8),b>>>(w,a,e.dome,int(r.index&15u),16,!e.ready?0.f:still&&r.look.hurry<2.f?.85f:.5f,r.index);
        if(!e.ready&&!--e.painting)e.ready=true;
    }
    if(!e.ready)return false;
    a.dome=e.dome;
    // Lightning.
    e.glow=0.f;
    const float wild=r.storm+.10f*std::fmin(1.f,s.rain);
    if(wild>.35f&&r.hour>.3f&&!e.field.hearts.empty()){
        constexpr int Pieces=12;
        const double t=r.time;
        if(e.strike>=0&&(t<e.strike-60||t>e.strike+30))e.strike=-1;      // the clock jumped
        if(e.strike<0){
            // The next one: where, when, and how many strokes.
            auto any=[&]{return e.field.hearts[std::min(int(e.roll()*e.field.hearts.size()),int(e.field.hearts.size())-1)];};
            auto h=any();for(int i=0;i<3&&std::cos(h.turn-SunsetWay)<.3f;i++)h=any();      // mostly near the lighthouse
            e.at=make_float3(h.at.x+(e.roll()-.5f)*2400.f,h.at.y+(e.roll()-.35f)*2200.f,h.at.z+(e.roll()-.5f)*2400.f);
            const float way=std::atan2(e.at.z-w.z,e.at.x-w.x);
            e.first=int(((way<0.f?way+6.2831853f:way)/6.2831853f)*DomeW)-BoltW/2;if(e.first<0)e.first+=DomeW;
            const float mean=std::fmax(2.6f,15.f-10.5f*wild);
            e.strike=t+.7+mean*(.25+1.5*e.roll()*e.roll()+.35*e.roll());
            e.count=2+int(e.roll()*4.5f);float at=0.f;
            for(int i=0;i<e.count;i++){e.strokes[i]=at;e.force[i]=(i?.35f+.75f*e.roll():.55f+.45f*e.roll());at+=.045f+.17f*e.roll()*e.roll()+(e.roll()<.2f?.22f:0.f);}
            e.bolting=Pieces;e.told=false;
        }
        w.flash=e.at;
        auto piece=[&](int i){paintBolt<<<(BoltW*BoltH/Pieces+255)/256,256>>>(w,a,e.bolt,e.first,i,Pieces,r.index);};
        if(e.bolting){if(r.reset)while(e.bolting)piece(--e.bolting);else piece(--e.bolting);}
        else if(t>=e.strike){
            const float q=float(t-e.strike);
            if(!e.told){e.told=true;e.seen++;e.way=make_float3(e.at.x-w.x,e.at.y,e.at.z-w.z);}
            for(int i=0;i<e.count;i++)if(q>=e.strokes[i]){const float u=q-e.strokes[i];e.glow+=e.force[i]*(.80f*std::exp(-u/.045f)+.20f*std::exp(-u/.16f));}
            if(q>e.strokes[e.count-1]+.9f)e.strike=-1;
        }
        if(e.glow>.004f){
            const float g=e.glow*(r.hour<1.f?6.f+6.f*r.hour:12.f+4.f*(r.hour-1.f));
            addBolt<<<(DomeW*DomeH+255)/256,256>>>(e.dome,e.bolt,e.shown,e.first,make_float3(.74f*g/a.level.x,.90f*g/a.level.y,1.22f*g/a.level.z));
            a.dome=e.shown;
        }
    }
    return true;
}
// Wind and time of the rain.
static Fall fallFor(State& s,const SeaFrame& r){
    Fall f{};
    // Gusts come and go unevenly, and the wind keeps turning a little.
    const float t=r.time;
    const float gust=std::fmax(.25f,1.f+.42f*std::sin(.53f*t+1.7f*std::sin(.21f*t))+.24f*std::sin(1.31f*t+1.1f*std::sin(.37f*t))+.13f*std::sin(2.9f*t));
    const float veer=.35f+.30f*std::sin(.17f*t)+.20f*std::sin(.47f*t+2.f),mean=4.f*(2.f+9.5f*r.storm),wind=mean*gust;
    f.speed=make_float3(wind*std::cos(veer),0.f,wind*std::sin(veer));f.time=t;f.shutter=1.f/75.f;
    f.wild=std::fmin(1.1f,.14f+.82f*r.storm);
    s.lean+=((wind/31.f)-s.lean)*std::fmin(1.f,r.delta*2.f);s.gale=std::fmin(1.f,mean/50.f)*std::fmin(1.4f,gust);
    s.blownX+=double(f.speed.x)*r.delta;s.blownZ+=double(f.speed.z)*r.delta;
    f.gone=make_float3(float(s.blownX),0.f,float(s.blownZ));
    f.shift=make_float3(float(std::fmod(s.blownX,double(SeaL))),0.f,float(std::fmod(s.blownZ,double(SeaL))));
    if(!r.reset&&r.delta>0.f){
        float v[3];for(int i=0;i<3;i++)v[i]=(r.cam.eye[i]-r.prev.eye[i])/r.delta;
        const float l=std::sqrt(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]);
        if(l<200.f){const float k=l>40.f?40.f/l:1.f;f.ride=make_float3(v[0]*k,v[1]*k,v[2]*k);}
    }
    return f;
}
// Clouds and fog for this picture. Nothing is made before the first use.
// How far sun and moon have moved round to the side.
static float turnOf(const State& s,const SeaFrame& r){return r.swing>0.f?((s.extreme.grown?s.extreme.field.side:SideWay)-SunsetWay)*r.swing:0.f;}
static Air airFor(State& s,const SeaFrame& r){
    // Fog rolls in and thins out over a second or two.
    const float goal=float(r.look.mist);
    s.mist=r.reset||r.delta<=0.f?goal:goal>s.mist?std::fmin(goal,s.mist+.02f):std::fmax(goal,s.mist-.02f);
    // The moon fades in and out. Its clouds need new light at once.
    const float rise=r.look.moon?1.f:0.f;
    s.moon=r.reset||r.delta<=0.f?rise:rise>s.moon?std::fmin(rise,s.moon+.025f):std::fmax(rise,s.moon-.025f);
    if((r.look.moon>0)!=(s.moonWas>0)&&r.hour>1.25f)s.painted=false;
    s.moonWas=r.look.moon;
    // Rain starts and stops over about two seconds. Wood takes longer to dry.
    const float pour=float(r.look.rain);
    s.rain=r.reset||r.delta<=0.f?pour:pour>s.rain?std::fmin(pour,s.rain+.02f):std::fmax(pour,s.rain-.02f);
    const float soak=std::fmin(1.f,s.rain);
    // Stone is dark after a few seconds. Puddles need a minute, and stay longer.
    if(s.dry){s.dry=false;s.wet=s.pool=soak;}
    else{
        s.wet=soak>s.wet?std::fmin(soak,s.wet+r.delta*(.08f+.10f*s.rain)):std::fmax(soak,s.wet-r.delta*.014f);
        s.pool=soak>s.pool?std::fmin(soak,s.pool+r.delta*.018f*s.rain):std::fmax(soak,s.pool-r.delta*.008f);
    }
    s.past+=r.delta*std::fmin(1.f,s.rain+.25f*s.wet);if(s.past>3600.f)s.past-=3600.f;
    if(!r.look.clouds&&s.mist<=0.f&&s.rain<=0.f){s.painted=false;return Air{};}
    if(r.look.clouds!=2){s.extreme.shows=s.extreme.ready=false;s.extreme.painting=0;}
    const dim3 b(8,8,1);
    if(!s.shape){
        alloc(s.fixed,s.shape,size_t(ShapeN)*ShapeN*ShapeN,"cloud noise");alloc(s.fixed,s.detail,size_t(DetailN)*DetailN*DetailN,"cloud noise");
        growShape<<<dim3(ShapeN/8,ShapeN/8,ShapeN),b>>>(s.shape);growDetail<<<dim3(DetailN/8,DetailN/8,DetailN),b>>>(s.detail);
#ifdef SEA_CPU
        s.shapes=s.shape;s.details=s.detail;
#else
        noiseTexture(s.shapeArray,s.shapes,s.shape,ShapeN);noiseTexture(s.detailArray,s.details,s.detail,DetailN);
#endif
    }
    Air a=weather(r.hour,r.storm,r.time*r.look.hurry,s.moon,turnOf(s,r));
    a.shape=s.shapes;a.detail=s.details;a.mist=s.mist;a.clouds=r.look.clouds>0;
    a.rain=s.rain;a.veil=s.mist>0.f||s.rain>0.f;a.cover+=.07f*s.rain;if(a.part>0.f)a.part+=.09f*s.rain;a.lean=s.lean;a.gale=s.gale;a.sweep=make_float3(float(s.blownX),0.f,float(s.blownZ));
    if(!a.clouds){s.painted=false;return a;}
    if(!s.soft)alloc(s.fixed,s.soft,SoftW*SoftH+1+SoftW,"blurred sky map");
    a.soft=s.soft;
    s.extreme.shows=r.look.clouds==2&&extremeFor(s,r,a);
    if(s.extreme.shows)s.painted=false;
    else{
        if(!s.dome)alloc(s.fixed,s.dome,size_t(DomeW)*DomeH,"sky map");
        a.dome=s.dome;
        if(!s.painted)paintDome<<<dim3((DomeW+7)/8,(DomeH+7)/8),b>>>(a,s.dome,0,1,0.f,r.index);
        else paintDome<<<dim3((DomeW/4+7)/8,(DomeH/4+7)/8),b>>>(a,s.dome,int(r.index&15u),16,.5f,r.index);
        s.painted=true;
    }
    softenDome<<<dim3(SoftW/8,(SoftH+7)/8),b>>>(a.dome,s.soft);
    sumDome<<<1,SoftW+1>>>(a,a.dome,s.soft);
    return a;
}
static Mood moodAt(float hour){
    // Colours are linear and were measured from the concept pictures.
    static const Mood m[3]={
        //  overhead                 horizon                  thin cloud               lamp
        {{.800f,.806f,.822f},{.655f,.662f,.680f},{.050f,.050f,.050f},{0,0,0},                .16f,1500.f,.030f,1.f,0.f},
        {{.118f,.152f,.200f},{.078f,.107f,.142f},{.100f,.112f,.130f},{.62f,.47f,.29f},      1.f,1100.f, .045f,.6f,2.f},
        {{.0215f,.0290f,.0430f},{.0165f,.0225f,.0320f},{.030f,.036f,.046f},{1.f,.80f,.53f},  1.f,1300.f,.070f,.35f,2.6f}};
    hour=std::fmin(std::fmax(hour,0.f),2.f);
    int i=hour>=1.f?1:0;float t=hour-i;
    auto f=[&](float a,float b){return a+(b-a)*t;};
    // Light levels fall by a factor, so blend them on a log scale.
    auto g=[&](float3 a,float3 b){return make_float3(std::pow(a.x,1-t)*std::pow(b.x,t),std::pow(a.y,1-t)*std::pow(b.y,t),std::pow(a.z,1-t)*std::pow(b.z,t));};
    const Mood &a=m[i],&b=m[i+1];Mood o;
    o.top=g(a.top,b.top);o.low=g(a.low,b.low);o.cloud=g(a.cloud,b.cloud);
    o.lamp=make_float3(f(a.lamp.x,b.lamp.x),f(a.lamp.y,b.lamp.y),f(a.lamp.z,b.lamp.z));
    o.cloudy=f(a.cloudy,b.cloudy);o.fog=f(a.fog,b.fog);o.grain=f(a.grain,b.grain);o.drops=f(a.drops,b.drops);o.swing=f(a.swing,b.swing);
    return o;
}
const uchar4* viewDraw(SeaView& v,const Sea& sea,const SeaFrame& r){
    auto* s=static_cast<State*>(v.impl);
    viewSize(v,r.w,r.h);
    const SeaQuality& set=r.look;
    int w=r.w,h=r.h;
    unsigned phases=16;
    v.status=SeaStatus{};
#ifndef SEA_CPU
    if(set.dlss){
        // A failure here must never cost the player the sea itself.
        try{
            if(!s->neural)s->neural=neuralCreate();
            neuralConfigure(s->neural,set.dlss,set.rr&&set.path,r.w,r.h,w,h);
            s->io=neuralIO(s->neural);
            phases=unsigned(std::fmax(8.f,std::ceil(8.f*float(r.w)*r.h/(float(w)*h))));
        }catch(const std::exception& e){
            v.status.problem=e.what();neuralDestroy(s->neural);s->neural=nullptr;w=r.w;h=r.h;phases=16;
        }
    }
    const bool neural=set.dlss&&s->neural;
#else
    const bool neural=false;
#endif
    v.status.w=w;v.status.h=h;v.status.neural=neural;
    Shot c{};
    c.w=w;c.h=h;c.time=r.time;c.storm=r.storm;c.index=r.index;
    c.reset=r.reset||w!=s->lastW||h!=s->lastH;
    s->lastW=w;s->lastH=h;
    const float scale=float(w)/r.w;
    c.eye=vec(r.cam.eye);c.right=vec(r.cam.right);c.up=vec(r.cam.up);c.fwd=vec(r.cam.fwd);c.focus=r.cam.focus*scale;
    c.eye0=vec(r.prev.eye);c.right0=vec(r.prev.right);c.up0=vec(r.prev.up);c.fwd0=vec(r.prev.fwd);c.focus0=r.prev.focus*scale;
    c.clear=set.clarity;c.delta=r.delta*TimeScale;c.still=neural?0:r.still;
    c.spp=set.path?set.spp:0;c.plain=set.plain;c.bounces=set.bounces;c.friends=set.friends?set.friends:2;
    auto halton=[](unsigned i,unsigned b){float f=1,q=0;for(;i;i/=b){f/=b;q+=f*(i%b);}return q;};
    c.jx=halton(r.index%phases+1,2)-.5f;c.jy=halton(r.index%phases+1,3)-.5f;
    c.jx0=s->jitter.x;c.jy0=s->jitter.y;s->jitter=make_float2(c.jx,c.jy);
    c.m=moodAt(r.hour);c.surf=s->f.surf.map!=nullptr;
    stages.start();
    const Fall fall=fallFor(*s,r);
    v.air.wind=make_float3(.25f*fall.speed.x,0.f,.25f*fall.speed.z);
    if(s->extreme.shows&&v.air.bolts!=s->extreme.seen){v.air.bolts=s->extreme.seen;v.air.bolt=s->extreme.way;v.air.force=s->extreme.force[0];}
    c.air=airFor(*s,r);
    c.rain=fall;c.rain.amount=s->rain;c.rain.wet=s->wet;c.rain.pool=s->pool;c.rain.past=s->past;
    if(c.air.clouds){c.m.low=c.air.low;c.m.top=make_float3(.5f*(c.air.low.x+c.air.high.x),.5f*(c.air.low.y+c.air.high.y),.5f*(c.air.low.z+c.air.high.z));}
    c.moonDir=swung(MoonWay,turnOf(*s,r));c.veiled=swung(make_float3(-.8593f,.2350f,.4543f),turnOf(*s,r));
    if(s->moon>0.f&&r.hour>.55f){
        const float night=std::fmin(1.f,std::fmax(0.f,(r.hour-.55f)/1.25f)),up=s->moon*night*night*(3.f-2.f*night),big=r.look.moon==2?1.f:0.f;
        s->moonSize+=((r.look.moon==2?.040f:.0113f)-s->moonSize)*(r.reset||r.delta<=0.f||s->moonSize==0.f?1.f:.08f);
        c.moon=make_float3(.62f*up,.76f*up,1.f*up);c.moonWide=s->moonSize;c.moonFull=(.78f-.06f*big)*std::fmin(1.f,1.25f*up);
        if(!c.air.clouds){c.m.cloudy*=1.f-.85f*up;c.m.top=make_float3(c.m.top.x*(1.f-.25f*up),c.m.top.y*(1.f-.10f*up),c.m.top.z*(1.f+.15f*up));}
    }
    // By day the extreme clouds let the real sun through. Around dusk it has set and the moon is not up yet.
    // Air that lets you see clouds 40 km away hides less of what is close.
    if(s->extreme.shows)c.m.fog=std::fmax(c.m.fog,1750.f);
    if(s->extreme.shows&&r.hour<=1.45f){c.moon=s->extreme.light.beam;c.moonDir=s->extreme.light.way;c.sunny=true;c.moonWide=.00465f;c.moonFull=0.f;}
    else if(s->extreme.shows){const float up=std::fmin(1.f,(r.hour-1.45f)/.35f);c.moon=towers::mul(c.moon,up*up);c.moonFull*=up;}
    stages.mark("draw  clouds");
    // The lighthouse keeps its distance, like a real one you have yet to reach.
    c.lampAt=c.eye+make_float3(-262.f*.96f,0.f,-262.f*.28f);c.lampAt.y=SeaDepth+76.f;
    if(r.models&&r.land.on)c.lampAt=r.lamp;
    c.beam=r.time*.42f;
    for(int k=0;k<RipMaps;k++){
        float4* out=s->ripples+size_t(k)*s->f.ripStride;
        ripplePhase<<<blocks(RN*RN),NT>>>(k,r.time,s->waves);
        fftLine<<<RN,NT>>>(s->waves,false);
        fftLine<<<RN,NT>>>(s->waves,true);
        packRipple<<<blocks(RN*RN),NT>>>(s->waves,out);
        for(int m=1;m<RipLevels;m++)
            mipRipple<<<blocks((RN>>m)*(RN>>m)),NT>>>(out+s->f.ripOffset[m-1],out+s->f.ripOffset[m],RN>>m);
    }
    const dim3 b(8,8,1),g((w+7)/8,(h+7)/8,1);
    Scene scene{};
    if(r.models){
        auto* k=r.models;
        const SeaPose* pose[]={&r.boat,&r.land,&r.land,&r.oar[0],&r.oar[1],r.man.on?&r.man:&r.boat};   // the old man's skin already sits in the boat, or stands on the island
        const SeaPose* was[]={&r.boat0,&r.land,&r.land,&r.oar0[0],&r.oar0[1],r.man.on?&r.man0:&r.boat0};
        for(int i=0;i<SceneMeshes;i++){
            scene.m[i]=k->m[i];scene.m[i].on=k->m[i].node&&pose[i]->on;
            scene.m[i].o=pose[i]->o;scene.m[i].ax=pose[i]->ax;scene.m[i].ay=pose[i]->ay;scene.m[i].az=pose[i]->az;
            scene.m[i].o0=was[i]->o;scene.m[i].ax0=was[i]->ax;scene.m[i].ay0=was[i]->ay;scene.m[i].az0=was[i]->az;
        }
        if(!r.keeper)scene.m[Man].on=false;
        if(scene.m[Man].on){scene.m[Man].index=k->body.index;scene.m[Man].was=bend(*k,r.keeper,r.stands,r.reset);stages.mark("draw  old man");}
        scene.hull=sea.hull;scene.hull.on=r.boat.on&&sea.hull.sdf;       // whichever water carries it
        const float3 q=sea.hull.com;            // the solver keeps a wrapped copy, the picture needs the real place
        scene.hull.c=make_float3(r.boat.o.x+r.boat.ax.x*q.x+r.boat.ay.x*q.y+r.boat.az.x*q.z,r.boat.o.y+r.boat.ax.y*q.x+r.boat.ay.y*q.y+r.boat.az.y*q.z,
                                 r.boat.o.z+r.boat.ax.z*q.x+r.boat.ay.z*q.y+r.boat.az.z*q.z);
        scene.hull.ax=r.boat.ax;scene.hull.ay=r.boat.ay;scene.hull.az=r.boat.az;
        if(r.lines==Ropes){
            // A rope longer than the way it has to go hangs through.
            auto& q=scene.lines;q.on=1;float3 lo=r.line[0].a,hi=lo;
            for(int i=0;i<Ropes;i++){
                const SeaLine& a=r.line[i],&b=s->tied&&!r.reset?s->line[i]:a;
                auto sag=[](const SeaLine& l){const float x=l.b.x-l.a.x,y=l.b.y-l.a.y,z=l.b.z-l.a.z,d=std::sqrt(x*x+y*y+z*z);return std::fmin(std::sqrt(std::fmax(0.f,.375f*d*(l.length-d))),.16f*d)+.012f*d;};
                q.line[i]=Rope{a.a,a.b,b.a,b.b,sag(a),sag(b)};
                for(const float3& p:{a.a,a.b}){lo=make_float3(std::fmin(lo.x,p.x),std::fmin(lo.y,p.y-q.line[i].sag),std::fmin(lo.z,p.z));hi=make_float3(std::fmax(hi.x,p.x),std::fmax(hi.y,p.y),std::fmax(hi.z,p.z));}
                s->line[i]=a;
            }
            const float x=hi.x-lo.x,y=hi.y-lo.y,z=hi.z-lo.z;
            q.ball=make_float4(.5f*(lo.x+hi.x),.5f*(lo.y+hi.y),.5f*(lo.z+hi.z),.5f*std::sqrt(x*x+y*y+z*z)+.5f);
        }
        s->tied=r.lines==Ropes;
    }
    if(s->f.near){
        auto close=[](float mid,float at){return mid+SeaL*std::rint((at-mid)/SeaL);};
        if(!s->f.ashore)s->f.real=make_float3(close(s->f.mid.x,r.boat.o.x),0.f,close(s->f.mid.z,r.boat.o.z));
    }
    QuickScene quick{};
    if(v.tuned){
        static_cast<Scene&>(quick)=scene;
        if(r.models){
        auto place=[&](int i){const SceneMesh& m=scene.m[i];const float4 a=r.models->ball[i];return make_float4(m.o.x+m.ax.x*a.x+m.ay.x*a.y+m.az.x*a.z,m.o.y+m.ax.y*a.x+m.ay.y*a.y+m.az.y*a.z,m.o.z+m.ax.z*a.x+m.ay.z*a.y+m.az.z*a.z,m.on?a.w:0.f);};
        auto both=[&](float4 a,int i){const float4 b=quick.ball[i];if(b.w>0.f)a.w=std::fmax(a.w,std::sqrt((a.x-b.x)*(a.x-b.x)+(a.y-b.y)*(a.y-b.y)+(a.z-b.z)*(a.z-b.z))+b.w);return a;};
        for(int i=0;i<SceneMeshes;i++)quick.ball[i]=place(i);
        quick.group[0]=both(both(both(quick.ball[0],3),4),Man);quick.group[1]=both(quick.ball[1],2);
        }
    }
    stages.mark("draw  ripples");
    const bool wet=s->f.surf.map!=nullptr;const CalmField still(s->f);
    if(v.tuned){if(wet)findFirst<<<g,b>>>(s->f,c,quick,s->hits);else findFirst<<<g,b>>>(still,c,quick,s->hits);}else {if(wet)findFirst<<<g,b>>>(s->f,c,scene,s->hits);else findFirst<<<g,b>>>(still,c,scene,s->hits);}
    stages.mark("draw  first hits");
    Flow flow{sea.faces,sea.row,sea.plane,sea.cells,sea.cell};
    if(s->f.near&&r.zone){flow.fine=r.zone->faces;flow.frow=r.zone->row;flow.fplane=r.zone->plane;flow.fcells=r.zone->cells;flow.fcell=r.zone->cell;}
    if(set.path){
        auto& q=s->paths;
        if(!q.info){
            size_t n=size_t(s->w)*s->h;
            alloc(s->screen,q.info,n,"paths");alloc(s->screen,q.past,n,"path history");
            alloc(s->screen,q.value,n,"path light");alloc(s->screen,q.pastValue,n,"path light history");
            alloc(s->screen,q.sum,n,"path sum");
            s->lastPath=false;
        }
        Shot p=c;p.reset|=!s->lastPath;
        q.hit=s->hits;
        if(v.tuned){
            auto& e=s->errands;
            const size_t n=size_t(s->w)*s->h;
            if(!e.seed){
                alloc(s->screen,e.seed,2*n,"errands");alloc(s->screen,e.other,2*n,"errands");alloc(s->screen,e.light,2*n,"light of errands");
                alloc(s->screen,e.ground,6*n,"first surfaces");
                e.n=int(n);
            }
            auto& w=s->crowd;
            if(!w.count){
                for(auto* a:{&w.at,&w.way,&w.left,&w.sum,&w.up,&w.hit})alloc(s->screen,*a,2*n,"paths under way");
                for(auto& a:w.line)alloc(s->screen,a,2*n,"queues of paths");
                alloc(s->screen,w.count,2*Lines+1,"queue lengths");
            }
            auto empty=[&](int first,int count){for(int i:{first,first+int(Lines)})check(cudaMemsetAsync(w.count+i,0,count*sizeof(unsigned)),"queue lengths");};
            const bool lamp=p.m.lamp.x>0.f||p.moon.x>0.f;
            const dim3 crew(1024);const int each=128;        // more would only wait outside
            auto walk=[&]{
                check(cudaMemsetAsync(w.count,0,(2*Lines+1)*sizeof(unsigned)),"queue lengths");
                if(lamp){if(wet)embark<true><<<crew,each>>>(s->f,p,quick,e,w);else embark<true><<<crew,each>>>(still,p,quick,e,w);}else {if(wet)embark<false><<<crew,each>>>(s->f,p,quick,e,w);else embark<false><<<crew,each>>>(still,p,quick,e,w);}
                stages.mark("draw  set out");
                for(int b=0;b<p.bounces;b++){
                    if(b){
                        empty(ToModels,OnWater);
                        if(lamp){
                            {if(wet)turnAt<true,false><<<crew,each>>>(s->f,p,quick,e,w);else turnAt<true,false><<<crew,each>>>(still,p,quick,e,w);}
                            {if(wet)turnAt<true,true><<<crew,each>>>(s->f,p,quick,e,w);else turnAt<true,true><<<crew,each>>>(still,p,quick,e,w);}
                        }else{
                            {if(wet)turnAt<false,false><<<crew,each>>>(s->f,p,quick,e,w);else turnAt<false,false><<<crew,each>>>(still,p,quick,e,w);}
                            {if(wet)turnAt<false,true><<<crew,each>>>(s->f,p,quick,e,w);else turnAt<false,true><<<crew,each>>>(still,p,quick,e,w);}
                        }
                        empty(OnWater,2);
                        stages.mark("draw  turn at surfaces");
                    }
                    lookForModels<false><<<crew,each>>>(p,quick,e,w);
                    stages.mark("draw  look for models");
                    {if(wet)lookForWater<<<crew,each>>>(s->f,p,quick,e,w);else lookForWater<<<crew,each>>>(still,p,quick,e,w);}
                    {if(wet)lookBesideHull<<<crew,each>>>(s->f,p,quick,e,w);else lookBesideHull<<<crew,each>>>(still,p,quick,e,w);}
                    stages.mark("draw  look for water");
                    lookForModels<true><<<crew,each>>>(p,quick,e,w);
                    stages.mark("draw  look for models");
                    {if(wet)wadeOn<<<crew,each>>>(s->f,p,e,w);else wadeOn<<<crew,each>>>(still,p,e,w);}
                    stages.mark("draw  wade through water");
                }
            };
            layGround<<<g,b>>>(s->f,p,scene,s->hits,e);
            for(int k=0;k<p.spp;k++){
                {if(wet)plan<false><<<g,b>>>(s->f,p,scene,flow,q,e,k);else plan<false><<<g,b>>>(still,p,scene,flow,q,e,k);}stages.mark("draw  choose paths");walk();
                settle<false><<<g,b>>>(p,q,e,k);
                {if(wet)plan<true><<<g,b>>>(s->f,p,scene,flow,q,e,k);else plan<true><<<g,b>>>(still,p,scene,flow,q,e,k);}stages.mark("draw  choose paths");walk();
                settle<true><<<g,b>>>(p,q,e,k);
            }
        }else for(int k=0;k<p.spp;k++){
            if(p.m.lamp.x>0.f||p.moon.x>0.f){
                {if(wet)resample<false,true><<<g,b>>>(s->f,p,scene,flow,q,k);else resample<false,true><<<g,b>>>(still,p,scene,flow,q,k);}
                {if(wet)resample<true,true><<<g,b>>>(s->f,p,scene,flow,q,k);else resample<true,true><<<g,b>>>(still,p,scene,flow,q,k);}
            }else{
                {if(wet)resample<false,false><<<g,b>>>(s->f,p,scene,flow,q,k);else resample<false,false><<<g,b>>>(still,p,scene,flow,q,k);}
                {if(wet)resample<true,false><<<g,b>>>(s->f,p,scene,flow,q,k);else resample<true,false><<<g,b>>>(still,p,scene,flow,q,k);}
            }
        }
        stages.mark(v.tuned?"draw  share paths":"draw  light paths");
        developPath<<<g,b>>>(s->f,p,q,s->image);
        if(!(neural&&set.rr)&&c.still==0&&!set.raw){
            unpaint<<<g,b>>>(s->f,p,scene,s->hits,s->image,false);
            calmNoise<<<g,b>>>(p,s->hits,s->image,q.past,s->resolved,1);
            calmNoise<<<g,b>>>(p,s->hits,s->resolved,q.past,s->image,2);
            unpaint<<<g,b>>>(s->f,p,scene,s->hits,s->image,true);
        }
    }else if(v.tuned){if(wet)traceSea<<<g,b>>>(s->f,c,quick,s->hits,s->image);else traceSea<<<g,b>>>(still,c,quick,s->hits,s->image);}
    else {if(wet)traceSea<<<g,b>>>(s->f,c,scene,s->hits,s->image);else traceSea<<<g,b>>>(still,c,scene,s->hits,s->image);}
    stages.mark(set.path?"draw  develop":"draw  fast light");
    if(c.air.veil){addMist<<<g,b>>>(c,s->image);stages.mark("draw  fog");}
    s->lastPath=set.path;
    check(cudaMemsetAsync(s->spray,0,sizeof(unsigned)*size_t(w)*h),"clear spray");
    splatSpray<<<blocks(sea.cap),NT>>>(c,s->f.surf,make_float3(0,0,0),make_float3(0,0,0),sea.foamPos,sea.foamVel,sea.cap,s->image,s->spray);
    if(s->f.surf.real&&r.patch){
        Shore q=s->shore;q.drop=r.patch->foamPos;q.fly=r.patch->foamVel;q.drops=r.patch->cap;q.x=q.z=0.f;q.power=s->f.surf.mix;
        splatShore<<<blocks(q.drops),NT>>>(c,q,make_float3(s->f.surf.cx,0.f,s->f.surf.cz),make_float3(1,0,0),make_float3(0,0,1),make_float3(s->f.real.x,s->f.near?1.f:0.f,s->f.real.z),s->image,s->spray);
    }else if(s->f.surf.map)splatShore<<<blocks(s->shore.drops),NT>>>(c,s->shore,r.land.o,r.land.ax,r.land.az,make_float3(0.f,0.f,0.f),s->image,s->spray);
    if(s->f.near&&r.zone)splatSpray<<<blocks(r.zone->cap),NT>>>(c,s->f.surf,make_float3(s->f.mid.x,1.f,s->f.mid.z),make_float3(s->f.real.x,s->f.ashore?1.f:0.f,s->f.real.z),r.zone->foamPos,r.zone->foamVel,r.zone->cap,s->image,s->spray);
    stages.mark("draw  spray");
    Shot screen=c;screen.w=r.w;screen.h=r.h;screen.focus=r.cam.focus;
    const dim3 full((r.w+7)/8,(r.h+7)/8,1);
    bool done=false;
#ifndef SEA_CPU
    if(neural){
        try{
            const bool rr=set.rr&&set.path;
            neuralGuides<<<g,b>>>(s->f,c,scene,flow,s->io,s->hits,s->image,s->spray,rr);
            check(cudaGetLastError(),"DLSS guides");
            NeuralCamera k{};
            for(int i=0;i<3;i++){k.eye[i]=r.cam.eye[i];k.right[i]=r.cam.right[i];k.up[i]=r.cam.up[i];k.fwd[i]=r.cam.fwd[i];}
            k.focus=r.cam.focus;k.jx=-c.jx;k.jy=-c.jy;k.ms=r.delta*1000.f;k.reset=c.reset;
            neuralRun(s->neural,k);
            takeNeural<<<full,b>>>(screen,s->io,s->resolved);
            done=true;
        }catch(const std::exception& e){
            v.status.problem=e.what();v.status.neural=false;
            neuralDestroy(s->neural);s->neural=nullptr;s->lastW=0;
        }
    }
#endif
    if(!done&&w==r.w&&h==r.h)resolveSea<<<g,b>>>(c,scene,s->hits,s->image,s->spray,s->history,s->resolved);
    else if(!done)check(cudaMemcpyAsync(s->resolved,s->history,sizeof(float4)*size_t(r.w)*r.h,cudaMemcpyDeviceToDevice),"keep the last picture");
    screen.sharp=done?.18f:c.still>0?.35f:.85f;
    Veil veil{};
    if(c.rain.amount>0.f){
        stages.mark(done?"draw  DLSS":"draw  smooth and show");
        const size_t n=size_t(r.w)*r.h;
        if(!s->cover){alloc(s->screen,s->cover,n,"rain");alloc(s->screen,s->lit,n,"rain light");}
        veil.cover=s->cover;veil.lit=s->lit;veil.image=s->image;veil.iw=w;veil.ih=h;
        check(cudaMemsetAsync(s->cover,0,n*sizeof(unsigned)),"clear rain");check(cudaMemsetAsync(s->lit,0,n*sizeof(unsigned)),"clear rain");
        const float share=c.rain.amount>1.f?.35f+.65f*(c.rain.amount-1.f):.35f*c.rain.amount;
        const int drops[3]={6000,46000,140000};
        for(int k=0;k<3;k++){
            const int count=int(drops[k]*share),pieces=k==0?24:k==1?3:1;
            if(count)rainAir<<<blocks(count*pieces),NT>>>(screen,veil,k,count,pieces);
            stages.mark(k==0?"draw  rain, close":k==1?"draw  rain, middle":"draw  rain, far");
        }
        if(r.models){
            const int side[2]={84,110},each[2]={3,3};
            for(int k=0;k<2;k++){const int n=side[k]*side[k]*each[k];if(v.tuned)rainLands<<<blocks(n),NT>>>(screen,veil,quick,k,side[k],each[k]);else rainLands<<<blocks(n),NT>>>(screen,veil,scene,k,side[k],each[k]);}
            stages.mark("draw  rain, splashes");
        }
        check(cudaGetLastError(),"rain");
    }
    present<<<full,b>>>(screen,s->resolved,veil,s->pixels);
    check(cudaGetLastError(),"draw");
    stages.mark(done?"draw  DLSS":"draw  smooth and show");
    std::swap(s->history,s->resolved);
    return s->pixels;
}
std::size_t viewBytes(const SeaView& v){auto* s=static_cast<const State*>(v.impl);if(!s)return 0;
    size_t n=s->fixed+s->screen;
#ifndef SEA_CPU
    n+=neuralBytes(s->neural);
#endif
    return n;}
void viewDestroy(SeaView& v)noexcept{
    if(v.impl){cudaDeviceSynchronize();delete static_cast<State*>(v.impl);}
    v=SeaView{};
}
