// Ocean: staggered FLIP/PIC water on a tile that wraps in X and Z. Built from
// the Dam Break solver. All passes run in order on stream zero.
#include "sea.h"
#include "rock.h"
#include "timing.h"
#include <cuda_fp16.h>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <algorithm>

namespace {
using u32=unsigned;
constexpr int NT=256;
inline int blocks(int n){return (n+NT-1)/NT;}
inline void check(cudaError_t e,const char* label){
    if(e!=cudaSuccess)throw std::runtime_error(std::string("CUDA sea: ")+label+" ("+cudaGetErrorString(e)+")");
}
// How one body of water sees the other. The fine zone wraps around like the sea
// does. Its seam travels with the boat, and near the seam it copies the sea.
struct Link {
    int on;
    float3 c;                           // middle of the zone, tile coordinates
    const float2* pair;const float4* base;const float* pressure;
    int nx,ny,nz,row,plane,cells,halfRow,halfPlane,colorSize;
    float cell,L,ratio;                 // ratio turns its pressures into ours
    const ushort2* volume;int vr,vx,vy,vz;
    SeaFloor floor;                     // of the fine zone, whichever side looks
    float ox,oz;                        // from c to coordinates of the other water
    float3 t;                           // c in the tile
};
struct Grid {
    int R,n,cap,fx,fy,fz,nx,ny,nz;
    int row,plane,cells,halfRow,halfPlane,colorSize;
    int tileX,tileY,tiles;
    float scale,unit,low,cell;          // cell = pressure cells per unit
    unsigned step;
    float dt,floorDrag,airDrag,picMix,foamGain,foamFade,sprayRate;
    Hull hull;
    float L,H;                          // repeat length and height
    Link link;                          // the other water: fine zone <-> open sea
    Link boat;                          // patch at the island only: the fine zone in it
    OarBlade blade[2];
    int fine;                           // 1 in the fine zone around the boat, 2 in the patch at the island
    int rows;                           // rows of cells that can hold water, from the bottom
    RockField rock;const float* room;Patch patch;   // rock: the patch, and the fine zone while it is in there
};
struct State {
    Grid g{};
    bool rangesReady=false;
    int maxCount=0;
    size_t bytes=0;
    float4 *p=nullptr,*v=nullptr,*nextP=nullptr,*nextV=nullptr,*foamP=nullptr,*foamV=nullptr;
    int2 *ranges=nullptr;
    u32 *bins=nullptr,*tileOffset=nullptr,*births=nullptr;
    float2* heard=nullptr;bool hears=false;         // noise per square since somebody last asked
    float *sum=nullptr;                 // 7 channels while splatting, then 3 float2 faces
    float4 *base=nullptr;
    float2 *coeff=nullptr;
    float *pressure=nullptr,*coarse=nullptr;
    float4* cut=nullptr;                // cells around the hull
    float2* cutEq=nullptr;
    float *cutForce=nullptr,*sdf=nullptr,*blade=nullptr;
    u32 *spare=nullptr,*seed=nullptr;
    float *stone=nullptr,*room=nullptr,*swell=nullptr;
    int cutN=0,sorted=-1;
    bool slim=false;                    // velocities are stored as half floats, in the same buffers
    ushort4* v4()const{return reinterpret_cast<ushort4*>(v);}
    ushort4* next4()const{return reinterpret_cast<ushort4*>(nextV);}
    ~State()noexcept{
        void* all[]={p,v,nextP,nextV,foamP,foamV,ranges,bins,tileOffset,births,sum,base,coeff,pressure,coarse,cut,cutEq,cutForce,sdf,blade,spare,seed,stone,room,swell,heard};
        for(void* a:all)if(a)cudaFree(a);
    }
};
template<class T> void alloc(State& s,T*& ptr,size_t n,const char* label){
    check(cudaMalloc(reinterpret_cast<void**>(&ptr),sizeof(T)*n),label);s.bytes+=sizeof(T)*n;
}
#define DEV __device__ __forceinline__
DEV float rand01(u32 x){
    u32 v=x*747796405u+2891336453u;
    v=((v>>((v>>28u)+4u))^v)*277803737u;
    return float((v>>22)^v)*2.3283064365386963e-10f;
}
// Velocities, full size or half. The fourth number is each marker's own dice.
DEV float4 load(const float4* v,int i){return v[i];}
DEV void store(float4* v,int i,float4 a){v[i]=a;}
DEV float4 load(const ushort4* v,int i){
    const ushort4 a=v[i];
    return make_float4(__half2float(__ushort_as_half(a.x)),__half2float(__ushort_as_half(a.y)),__half2float(__ushort_as_half(a.z)),__half2float(__ushort_as_half(a.w)));
}
DEV void store(ushort4* v,int i,float4 a){
    v[i]=make_ushort4(__half_as_ushort(__float2half_rn(a.x)),__half_as_ushort(__float2half_rn(a.y)),__half_as_ushort(__float2half_rn(a.z)),__half_as_ushort(__float2half_rn(a.w)));
}
template<class From,class To>
__global__ void restack(int n,const From* a,To* b){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)store(b,i,load(a,i));
}
DEV float clip(float a,float lo,float hi){return fminf(hi,fmaxf(lo,a));}
DEV float around(float x,float L){               // into [0,L)
    x-=L*floorf(x/L);
    return x>=L||x<0.f?0.f:x;
}
DEV float nearest(float d,float L){return d-L*rintf(d/L);}
DEV int turn(int i,int n){return i<0?i+n:i>=n?i-n:i;}
DEV float4 inside(const Grid& g,float4 p){
    return make_float4(around(p.x,g.L),clip(p.y,g.low,g.H-g.low),around(p.z,g.L),p.w);
}
DEV int cellOf(const Grid& g,float4 p){
    return 1+int(p.x*g.cell)+(1+int(p.y*g.cell))*g.row+(1+int(p.z*g.cell))*g.plane;
}

// Linear waves in finite depth. The vertical profile stops growing above the
// still level, so a tall crest is not driven faster than the swell beneath it.
DEV float3 orbital(const SeaState& s,float x,float y,float z,float& eta){
    float3 u=make_float3(0,0,0);eta=0.f;
    y=fminf(y,SeaDepth);
    for(int i=0;i<SeaWaves;i++){
        const SeaWave w=s.w[i];
        if(w.amp==0.f)continue;
        float a=w.kx*x+w.kz*z-w.omega*s.time+w.phase;
        float c=cosf(a),d=sinf(a);
        float q=w.amp*s.storm*w.omega/sinhf(w.k*SeaDepth);
        float hor=q*coshf(w.k*y)*c/w.k;
        u.x+=hor*w.kx;u.z+=hor*w.kz;u.y+=q*sinhf(w.k*y)*d;
        eta+=w.amp*s.storm*c;
    }
    return u;
}
__global__ void fillSea(Grid g,SeaState s,float4* p0,float4* v0,u32* counter,u32 limit){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=g.fx*g.fy*g.fz)return;
    int x=i%g.fx,z=i/g.fx%g.fz,y=i/(g.fx*g.fz);
    float4 p=make_float4((x+.5f+(rand01(3u*i)-.5f)*.2f)*g.unit,(y+.5f+(rand01(3u*i+1u)-.5f)*.2f)*g.unit,
                         (z+.5f+(rand01(3u*i+2u)-.5f)*.2f)*g.unit,0.f);
    float eta;
    float3 u=orbital(s,p.x,p.y,p.z,eta);
    if(p.y>SeaDepth+eta)return;
    u32 j=atomicAdd(counter,1u);
    if(j>=limit)return;
    p0[j]=inside(g,p);
    v0[j]=make_float4(u.x,u.y,u.z,rand01(i*31u+5u));
}

DEV int tileId(const Grid& g,float4 p){
    const float s=g.scale*.125f;
    return int(p.x*s)+g.tileX*(int(p.y*s)+g.tileY*int(p.z*s));
}
__global__ void histogram(Grid g,const float4* p,u32* counters){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<g.n)atomicAdd(counters+tileId(g,p[i]),1u);
}
__global__ void reserveTiles(int n,u32* counts,int2* ranges){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n||!counts[i])return;
    int count=counts[i],start=atomicAdd(counts+n,u32(count));
    counts[i]=start;
    int batches=(count+NT-1)/NT,base=atomicAdd(counts+n+1,u32(batches));
    for(int k=0;k<batches;k++)ranges[base+k]=make_int2(start+k*NT,start+min(count,(k+1)*NT));
}
// Distance to the rock. The fine zone knows the island by the place in the patch its cells stand for.
DEV float stoneAt(const Grid& g,float x,float y,float z){
    if(g.fine==1){
        const Link& l=g.link;
        auto near=[](float d){return d-ZoneL*rintf(d*(1.f/ZoneL));};
        x=l.c.x+near(x-l.c.x)+l.ox;z=l.c.z+near(z-l.c.z)+l.oz;
    }
    return rockAt(g.rock,x,y,z);
}
// The patch at the island gets programs of its own, so the open sea does not have to ask
// eight million times a step whether there is rock.
struct RockyGrid:Grid{RockyGrid(const Grid& g):Grid(g){}};
template<class G> constexpr bool Rocky=false;
template<> constexpr bool Rocky<RockyGrid> =true;
// Keep markers out of the hull. Returns true if one was pushed.
template<class G> DEV bool keepOut(const G& g,float4& p,float4& v,float margin,float bounce){
    if constexpr(Rocky<G>){
        const float d=stoneAt(g,p.x,p.y,p.z);
        if(d>=margin)return false;
        const float e=.5f;
        float3 n=make_float3(stoneAt(g,p.x+e,p.y,p.z)-stoneAt(g,p.x-e,p.y,p.z),stoneAt(g,p.x,p.y+e,p.z)-stoneAt(g,p.x,p.y-e,p.z),stoneAt(g,p.x,p.y,p.z+e)-stoneAt(g,p.x,p.y,p.z-e));
        const float l=rsqrtf(n.x*n.x+n.y*n.y+n.z*n.z+1e-8f),push=fminf(margin-d,1.5f);n.x*=l;n.y*=l;n.z*=l;
        p=make_float4(p.x+n.x*push,p.y+n.y*push,p.z+n.z*push,p.w);
        float in=v.x*n.x+v.y*n.y+v.z*n.z;
        if(in<0.f){in*=1.f+bounce;v.x-=in*n.x;v.y-=in*n.y;v.z-=in*n.z;}
        return true;
    }
    const Hull& h=g.hull;
    if(!h.on)return false;
    float3 r=make_float3(nearest(p.x-h.c.x,g.L),p.y-h.c.y,nearest(p.z-h.c.z,g.L));
    if(hullmath::dot(r,r)>(h.radius+margin)*(h.radius+margin))return false;
    float d=hullmath::at(h,r);
    if(d>=margin)return false;
    float3 n=hullmath::outward(h,r),u=hullmath::speed(h,r);
    float push=fminf(margin-d,1.5f);
    p=make_float4(p.x+n.x*push,p.y+n.y*push,p.z+n.z*push,p.w);
    float in=(v.x-u.x)*n.x+(v.y-u.y)*n.y+(v.z-u.z)*n.z;
    if(in<0.f){in*=1.f+bounce;v.x-=in*n.x;v.y-=in*n.y;v.z-=in*n.z;}
    return true;
}
// The water takes the boat for closed at the rail. A drop that comes down there has fallen into the boat, and is gone.
template<class G> DEV bool fellIn(const G& g,const float4& p){
    const Hull& h=g.hull;if(!h.on)return false;
    float3 r=make_float3(nearest(p.x-h.c.x,g.L),p.y-h.c.y,nearest(p.z-h.c.z,g.L));
    if(hullmath::dot(r,r)>h.radius*h.radius)return false;
    const float3 q=hullmath::toLocal(h,r);
    return hullmath::local(h,q)<.12f&&hullmath::local(h,make_float3(q.x,q.y-1.1f,q.z))<-.45f;
}
template<class G> DEV void moveMarker(const G& g,float4& p,float4& v){
    if(p.y<1.2f*g.unit){v.x*=g.floorDrag;v.z*=g.floorDrag;}
    // Move with the divergence-free velocity first. Adding gravity before the
    // move makes every marker sink a little and over-packs the floor layer.
    p=make_float4(p.x+g.dt*v.x,p.y+g.dt*v.y,p.z+g.dt*v.z,p.w);
    keepOut(g,p,v,.22f*g.unit,0.f);
    p=inside(g,p);
    v.y-=SeaGravity*g.dt;
}
DEV void insertBin(const Grid& g,u32* bins,float4 p,float3 j,int out){
    int x=turn(int(floorf(p.x*g.scale+j.x)),g.fx);
    int y=max(0,min(g.fy-1,int(p.y*g.scale+j.y)));
    int z=turn(int(floorf(p.z*g.scale+j.z)),g.fz);
    atomicMax(bins+x+g.fx*(y+g.fy*z),u32(out+1));
}
template<bool sort,class V,class G>
__global__ void advance(G g,const float4* p0,const V* v0,float4* dstP,V* dstV,u32* bins,u32* offsets,float3 jitter){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=g.n)return;
    float4 p=p0[i],v=load(v0,i);
    int out=sort?int(atomicAdd(offsets+tileId(g,p),1u)):i;
    const bool live=p.w>=0.f;                    // below zero: a spare marker, waiting for water
    if(live)moveMarker(g,p,v);
    dstP[out]=p;store(dstV,out,v);
    if(live)insertBin(g,bins,p,jitter,out);
}
template<int axis> DEV void scatter(float* sum,int cells,int row,int plane,float x,float y,float z,float v,int shift){
    int ix=int(x),iy=int(y),iz=int(z),i=ix+iy*row+iz*plane-shift;
    float fx=x-ix,fy=y-iy,fz=z-iz;
    #pragma unroll
    for(int k=0;k<8;k++){
        float w=((k&1)?fx:1-fx)*((k&2)?fy:1-fy)*((k&4)?fz:1-fz);
        float* a=sum+i+(k&1)+((k&2)?row:0)+((k&4)?plane:0);
        atomicAdd(a+axis*cells,w);
        if(axis<3)atomicAdd(a+(4+axis)*cells,w*v);
    }
}
// Particle to grid. Fused steps also integrate, separate steps push close
// markers apart first. Halo cells collect whatever crosses the seam.
template<bool fused,class V,class G>
__global__ void transfer(G g,const float4* __restrict__ p0,const V* __restrict__ v0,float4* __restrict__ nextP,
                         V* __restrict__ nextV,const u32* __restrict__ bins,float* sum,float3 jitter,
                         const int2* ranges,const u32* batchCount){
    if(ranges&&u32(blockIdx.x)>=*batchCount)return;
    int start=blockIdx.x*NT;
    int2 r=ranges?ranges[blockIdx.x]:make_int2(start,min(g.n,start+NT));
    int i=r.x+threadIdx.x;
    constexpr int T=7,N=T*T*T;
    __shared__ float tile[N*7];
    for(int u=threadIdx.x;u<N*7;u+=NT)tile[u]=0;
    __syncthreads();
    // Measure the block centre around its first marker, across the seam.
    float4 q=p0[r.x];
    float3 mid=make_float3(0,0,0);
    #pragma unroll
    for(int k=0;k<8;k++){
        float4 p=p0[r.x+((r.y-r.x)*(k*2+1)>>4)];
        mid.x+=nearest(p.x-q.x,g.L);mid.y+=p.y;mid.z+=nearest(p.z-q.z,g.L);
    }
    int ox=__float2int_rn((q.x+.125f*mid.x)*g.cell-2.f);
    int oy=__float2int_rn(.125f*mid.y*g.cell-2.f);
    int oz=__float2int_rn((q.z+.125f*mid.z)*g.cell-2.f);
    if(i<r.y){
        float4 p=p0[i],v=load(v0,i);
        const bool live=p.w>=0.f;
        if(fused){
            if(live)moveMarker(g,p,v);
            store(nextV,i,v);
        }else if(live){
            int x=__float2int_rd(p.x*g.scale+jitter.x-.5f);
            int y=__float2int_rd(p.y*g.scale+jitter.y-.5f);
            int z=__float2int_rd(p.z*g.scale+jitter.z-.5f);
            float cx=0.f,cy=0.f,cz=0.f;
            #pragma unroll
            for(int k=0;k<8;k++){
                int b=y+((k>>1)&1);
                if(unsigned(b)>=unsigned(g.fy))continue;
                int j=int(bins[turn(x+(k&1),g.fx)+g.fx*(b+g.fy*turn(z+(k>>2),g.fz))])-1;
                if(j<0||j==i)continue;
                float4 o=p0[j];
                float dx=nearest(p.x-o.x,g.L),dy=p.y-o.y,dz=nearest(p.z-o.z,g.L),d=dx*dx+dy*dy+dz*dz;
                if(d<.81f*g.unit*g.unit&&d>1e-9f){
                    float m=.9f*g.unit*rsqrtf(d)-1.f;
                    cx+=dx*m;cy+=dy*m;cz+=dz*m;
                }
            }
            p=make_float4(p.x+.35f*cx,p.y+.35f*cy,p.z+.35f*cz,p.w);
            float4 still=v;keepOut(g,p,still,.22f*g.unit,0.f);
            p=inside(g,p);
        }
        nextP[i]=p;
        float tx=p.x*g.cell+.5f,ty=p.y*g.cell+.5f,tz=p.z*g.cell+.5f;
        if(!live){}
        else if(tx>=ox&&ty>=oy&&tz>=oz&&tx<ox+T-1.5f&&ty<oy+T-1.5f&&tz<oz+T-1.5f){
            int shift=ox+oy*T+oz*T*T;
            scatter<0>(tile,N,T,T*T,tx+.5f,ty,tz,v.x,shift);
            scatter<1>(tile,N,T,T*T,tx,ty+.5f,tz,v.y,shift);
            scatter<2>(tile,N,T,T*T,tx,ty,tz+.5f,v.z,shift);
            scatter<3>(tile,N,T,T*T,tx,ty,tz,0.f,shift);
        }else{
            scatter<0>(sum,g.cells,g.row,g.plane,tx+.5f,ty,tz,v.x,0);
            scatter<1>(sum,g.cells,g.row,g.plane,tx,ty+.5f,tz,v.y,0);
            scatter<2>(sum,g.cells,g.row,g.plane,tx,ty,tz+.5f,v.z,0);
            scatter<3>(sum,g.cells,g.row,g.plane,tx,ty,tz,0.f,0);
        }
    }
    __syncthreads();
    for(int u=threadIdx.x;u<N;u+=NT){
        int j=ox+u%T+(oy+u/T%T)*g.row+(oz+u/(T*T))*g.plane;
        #pragma unroll
        for(int k=0;k<7;++k){
            float val=tile[u+k*N];
            if(val!=0.f)atomicAdd(sum+j+g.cells*k,val);
        }
    }
}
// The first and last cell of each wrapped row are ghosts of the opposite side.
// fold adds what landed on a ghost to the real cell, fill copies it back.
template<int channels,bool alongZ>
__global__ void foldSeam(Grid g,float* a){
    int u=blockIdx.x*32+threadIdx.x,v=blockIdx.y*4+threadIdx.y;
    int n=alongZ?g.row:g.ny+2,m=alongZ?g.ny+2:g.nz+2;
    if(u>=n||v>=m)return;
    int i=alongZ?u+v*g.row:u*g.row+v*g.plane,s=alongZ?g.plane:1,len=alongZ?g.nz:g.nx;
    #pragma unroll
    for(int c=0;c<channels;c++){
        float* q=a+size_t(c)*g.cells+i;
        q[s]+=q[(len+1)*s];q[len*s]+=q[0];
    }
}
template<class T,int channels,bool alongZ>
__global__ void fillSeam(Grid g,T* a){
    int u=blockIdx.x*32+threadIdx.x,v=blockIdx.y*4+threadIdx.y;
    int n=alongZ?g.row:g.ny+2,m=alongZ?g.ny+2:g.nz+2;
    if(u>=n||v>=m)return;
    int i=alongZ?u+v*g.row:u*g.row+v*g.plane,s=alongZ?g.plane:1,len=alongZ?g.nz:g.nx;
    #pragma unroll
    for(int c=0;c<channels;c++){
        T* q=a+size_t(c)*g.cells+i;
        q[0]=q[len*s];q[(len+1)*s]=q[s];
    }
}
__global__ void normalizeGrid(Grid g,const float* sum,float4* base){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=g.cells)return;
    const float* d=sum+i;
    int y=i/g.row%(g.ny+2);
    int walls=(y==1)+(y==g.ny);
    base[i]=make_float4(d[4*g.cells]/fmaxf(d[0],1e-6f),d[5*g.cells]/fmaxf(d[g.cells],1e-6f),
                        d[6*g.cells]/fmaxf(d[2*g.cells],1e-6f),
                        (y>0&&y<=g.ny)?d[3*g.cells]*(1.f+walls/7.f):0.f);
}
DEV float face(float a,float b){
    return a*b<0.f?fminf(3.f,1.f-fminf(a,b)/fmaxf(.0001f,fmaxf(a,b))):1.f;
}
DEV float phi(float4 a){return a.w-3.15f;}
// Pressure lives in two dense colour planes. nx and nz are even, so the colours
// still alternate across the seam.
DEV int packed(const Grid& g,int x,int y,int z){
    x=x<1?g.nx:x>g.nx?1:x;z=z<1?g.nz:z>g.nz?1:z;
    return ((x+1)>>1)+g.halfRow*y+g.halfPlane*z+((x+y+z)&1)*g.colorSize;
}
__global__ void divergence(Grid g,const float4* b,float* pressure,float2* coeff){
    int x=blockIdx.x*blockDim.x+threadIdx.x+1;
    int y=blockIdx.y*blockDim.y+threadIdx.y+1,z=blockIdx.z+1;
    if(x>g.nx||y>g.ny)return;
    int i=x+g.row*y+g.plane*z,j=packed(g,x,y,z);
    float4 a=b[i];
    float h=phi(a);
    if(h<=0.f){coeff[j]=make_float2(0.f,0.f);pressure[j]=0.f;return;}
    float4 xp=b[i+1],yp=b[i+g.row],zp=b[i+g.plane];
    float lx=face(h,phi(b[i-1])),ly=y>1?face(h,phi(b[i-g.row])):1.f,lz=face(h,phi(b[i-g.plane]));
    float hx=face(h,phi(xp)),hy=face(h,phi(yp)),hz=face(h,phi(zp));
    bool wet=lx==1&&ly==1&&lz==1&&hx==1&&hy==1&&hz==1;
    float pull=wet?clip(a.w-7.85f,-1.3f,0.f)*.43f:0.f;
    float rhs=fmaxf(0.f,a.w-8.15f)*2.75f+pull,diag=lx+hx+lz+hz;
    rhs+=a.x-xp.x+a.z-zp.z;
    if(y>1){rhs+=a.y;diag+=ly;} if(y<g.ny){rhs-=yp.y;diag+=hy;}
    coeff[j]=make_float2(rhs,1.f/diag);
    pressure[j]*=.94f;
}
#include "coupling.cuh"
#include "relax.cuh"
__global__ void project(Grid g,const float4* base,const float* pressure,float2* pair){
    int x=blockIdx.x*blockDim.x+threadIdx.x+1,y=blockIdx.y*blockDim.y+threadIdx.y,z=blockIdx.z+1;
    if(x>g.nx||y>=g.ny+2)return;
    int i=x+g.row*y+g.plane*z;
    float4 a=base[i];
    float dx=0.f,dy=-a.y,dz=0.f;
    if(y>=1&&y<=g.ny){
        float h=phi(a),p=pressure[packed(g,x,y,z)];
        dx=(pressure[packed(g,x-1,y,z)]-p)*face(h,phi(base[i-1]));
        dz=(pressure[packed(g,x,y,z-1)]-p)*face(h,phi(base[i-g.plane]));
        if(y>1)dy=(pressure[packed(g,x,y-1,z)]-p)*face(h,phi(base[i-g.row]));
    }
    pair[i]=make_float2(a.x,dx);
    pair[i+g.cells]=make_float2(a.y,dy);
    pair[i+2*g.cells]=make_float2(a.z,dz);
}
// Keep a storm running. The water is nudged towards the orbital motion of a
// fixed set of wind waves. Everything else, breaking included, is the solver.
__global__ void windWaves(Grid g,SeaState s,const float4* base,float2* pair,float amount){
    int x=blockIdx.x*blockDim.x+threadIdx.x+1,y=blockIdx.y*blockDim.y+threadIdx.y+1,z=blockIdx.z+1;
    if(x>g.nx||y>g.ny)return;
    int i=x+g.row*y+g.plane*z;
    if(base[i].w<1.f)return;
    const float h=1.f/g.cell;
    float eta;
    float X=(x-1)*h,Y=(y-1)*h,Z=(z-1)*h;
    if(g.fine){X=g.link.c.x+nearest(X-g.link.c.x,g.L);Z=g.link.c.z+nearest(Z-g.link.c.z,g.L);}
    float3 u=orbital(s,X+.25f*h,Y+.33f*h,Z+.25f*h,eta);
    // Fade out above the driven surface so that spray falls freely.
    // Around the boat only the deep water is driven. The wake above is free.
    float k=amount*__saturatef(g.fine?(SeaDepth+eta-1.8f-Y)*.45f:(SeaDepth+eta+2.f-Y)*.5f);
    pair[i].y+=k*(u.x-pair[i].x-pair[i].y);
    if(y>1)pair[i+g.cells].y+=k*(u.y-pair[i+g.cells].x-pair[i+g.cells].y);
    pair[i+2*g.cells].y+=k*(u.z-pair[i+2*g.cells].x-pair[i+2*g.cells].y);
}
#include "zone.cuh"
#include "rock.cuh"
DEV float2 gather(const Grid& g,const float2* pair,float x,float y,float z){
    int ix=int(x),iy=int(y),iz=int(z);
    float fx=x-ix,fy=y-iy,fz=z-iz;
    int i=ix+g.row*iy+g.plane*iz;
    float2 v=make_float2(0.f,0.f);
    #pragma unroll
    for(int k=0;k<8;k++){
        float w=((k&1)?fx:1-fx)*((k&2)?fy:1-fy)*((k&4)?fz:1-fz);
        float2 a=pair[i+(k&1)+((k&2)?g.row:0)+((k&4)?g.plane:0)];
        v.x+=a.x*w;v.y+=a.y*w;
    }
    return v;
}
DEV float avgVelocity(float2 a,float2 b){return .5f*(a.x+a.y+b.x+b.y);}
template<class G>
__global__ void moveSpray(G g,float4* foamP,float4* foamV,const float2* pair,const float4* base,float wind){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=g.cap)return;
    float4 v=foamV[i];
    if(v.w<=0.f)return;
    float4 p=foamP[i];
    v.w-=g.dt;
    int j=cellOf(g,p);
    float rho=base[j].w;
    if(rho>1.32f){
        float lift=rho>6.2f?11.f:clip((rho-3.9f)*2.4f,-3.f,6.f);
        float k=1.f-powf(1.f-fminf(.85f,rho*.22f),96.f*g.dt);
        v.x+=(avgVelocity(pair[j],pair[j+1])-v.x)*k;
        v.y+=(avgVelocity(pair[j+g.cells],pair[j+g.cells+g.row])+lift-v.y)*k;
        v.z+=(avgVelocity(pair[j+2*g.cells],pair[j+2*g.cells+g.plane])-v.z)*k;
        v.w-=g.dt*(rho>2.6f?2.4f:.3f);      // back in the sea, melt into foam
    }else{
        // Airborne. The gale carries small drops downwind.
        v.y-=g.dt*SeaGravity;v.y*=g.airDrag;
        v.x=wind+(v.x-wind)*g.airDrag;v.z*=g.airDrag;v.w-=g.dt*.73f;
    }
    p.x+=v.x*g.dt;p.y+=v.y*g.dt;p.z+=v.z*g.dt;
    if(g.fine&&(g.fine==2?patchEdge(g,p.x,p.z):zoneEdge(g,p))<.6f){foamV[i].w=0.f;return;}
    if(keepOut(g,p,v,.05f,.25f)&&fellIn(g,p)){foamV[i].w=0.f;return;}
    if(p.y<g.low||p.y>g.H-g.low)v.y*=-.24f;
    foamP[i]=inside(g,p);foamV[i]=v;
}
__global__ void dripBlades(Grid g,float4* foamP,float4* foamV,u32* births){
    int i=blockIdx.x*blockDim.x+threadIdx.x,k=i>>5;
    if(k>1)return;
    const OarBlade& o=g.blade[k];
    u32 seed=g.step*915488749u+i*31u;
    if(rand01(seed)>o.drip*o.drip*.55f)return;
    u32 idx=(births[1]+atomicAdd(births,1u))%u32(g.cap);
    float t=(rand01(seed+1u)-.45f)*2.4f;
    foamP[idx]=inside(g,make_float4(o.at.x+o.along.x*t,o.at.y+o.along.y*t-.18f,o.at.z+o.along.z*t,.4f+.6f*rand01(seed+2u)));
    foamV[idx]=make_float4(o.speed.x+3.f*(rand01(seed+3u)-.5f),o.speed.y,o.speed.z+3.f*(rand01(seed+4u)-.5f),.7f);
}
// New drops of this step, for the ears. A big breaker makes more than it takes: then every
// so many-th stands for the ones between.
constexpr u32 HearMost=32768;
__global__ void hearSpray(Grid g,const float4* foamP,const float4* foamV,const u32* births,int n,float2* squares){
    const u32 i=blockIdx.x*blockDim.x+threadIdx.x,all=min(births[0],u32(g.cap)),each=all/HearMost+1u,k=i*each;
    if(k>=all)return;
    const u32 j=(births[1]+k)%u32(g.cap);
    const float4 p=foamP[j],v=foamV[j];
    if(!(v.w>0.f))return;
    const int x=min(n-1,max(0,int(p.x*(1.f/HearCell)))),z=min(n-1,max(0,int(p.z*(1.f/HearCell))));
    atomicAdd(&squares[x+n*z].x,float(each));
    atomicAdd(&squares[x+n*z].y,.5f*(v.x*v.x+v.y*v.y+v.z*v.z)*each);
}
__global__ void beginSpray(u32* births,u32 cap){
    births[1]=(births[1]+min(cap,births[0]))%cap;
    births[0]=0;
}
template<class V>
__global__ void updateWater(Grid g,float4* pos,V* vel,const float2* __restrict__ pair,const float4* __restrict__ base,
                            float4* foamP,float4* foamV,u32* births){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=g.n)return;
    float4 p=pos[i];
    if(p.w<0.f)return;
    float4 v=load(vel,i);
    float x=p.x*g.cell+.5f,y=p.y*g.cell+.5f,z=p.z*g.cell+.5f;
    // Single drops far above the sea feel no pressure. They just fly.
    if(g.rows<g.ny&&y>g.rows-2.f){pos[i].w=p.w*g.foamFade;return;}
    float2 vx=gather(g,pair,x+.5f,y,z);
    float2 vy=gather(g,pair+g.cells,x,y+.5f,z);
    float2 vz=gather(g,pair+2*g.cells,x,y,z+.5f);
    v.x=clip(v.x+(vx.x-v.x)*g.picMix+vx.y,-216.f,216.f);
    v.y=clip(v.y+(vy.x-v.y)*g.picMix+vy.y,-216.f,216.f);
    v.z=clip(v.z+(vz.x-v.z)*g.picMix+vz.y,-216.f,216.f);
    if((p.y<=g.low&&v.y<0.f)||(p.y>=g.H-g.low&&v.y>0.f))v.y*=-.12f;
    float rho=base[cellOf(g,p)].w;
    float speed=v.x*v.x+v.y*v.y+v.z*v.z;
    float air=p.w*g.foamFade;
    float churn=0.f;
    if(g.fine==1&&rho>.6f){
        // Water torn along the planks or stirred by a blade fills with bubbles.
        const Hull& h=g.hull;
        float3 a=make_float3(nearest(p.x-h.c.x,g.L),p.y-h.c.y,nearest(p.z-h.c.z,g.L));
        if(h.on&&hullmath::dot(a,a)<(h.radius+2.f)*(h.radius+2.f)){
            float d=hullmath::at(h,a);
            if(d<1.5f){
                float3 u=hullmath::speed(h,a);
                float q=sqrtf((v.x-u.x)*(v.x-u.x)+(v.y-u.y)*(v.y-u.y)+(v.z-u.z)*(v.z-u.z));
                float shallow=rho<6.9f?1.f:base[cellOf(g,make_float4(p.x,fminf(p.y+1.1f,g.H-g.low),p.z,0.f))].w<6.f?.55f:0.f;
                churn=__saturatef((q-3.5f)*.050f)*__saturatef(1.5f-d)*shallow;
                // Planks slapping down on the surface throw a sheet of drops aside.
                if(d<.7f&&rho<6.2f&&q>11.f){
                    float3 n=hullmath::outward(h,a);
                    float hit=(u.x-v.x)*n.x+(u.y-v.y)*n.y+(u.z-v.z)*n.z;
                    u32 seed=i*71u+g.step*7368787u;
                    if(hit>7.f&&rand01(seed)<fminf(.5f,(hit-7.f)*.030f)*g.sprayRate){
                        u32 first=atomicAdd(births,2u);
                        for(u32 k=0;k<2u&&first+k<u32(g.cap);k++){
                            u32 idx=(births[1]+first+k)%u32(g.cap),j=seed+3u+k*8u;
                            float s=hit*(.45f+.9f*rand01(j)),flat=rsqrtf(n.x*n.x+n.z*n.z+.05f);
                            foamP[idx]=inside(g,make_float4(p.x+n.x*.2f,p.y+.25f*rand01(j+1u),p.z+n.z*.2f,rand01(j+2u)));
                            foamV[idx]=make_float4(u.x+n.x*flat*s+5.f*(rand01(j+3u)-.5f),fmaxf(0.f,v.y)+s*(.35f+.8f*rand01(j+4u)),u.z+n.z*flat*s+5.f*(rand01(j+5u)-.5f),.4f+.7f*rand01(j+6u));
                        }
                    }
                }
            }
        }
        for(int k=0;k<2;k++){
            const OarBlade& o=g.blade[k];
            if(o.stir<=0.f)continue;
            float dx=nearest(p.x-o.at.x,g.L),dy=p.y-o.at.y,dz=nearest(p.z-o.at.z,g.L),d2=dx*dx+dy*dy+dz*dz;
            churn=fmaxf(churn,o.stir*__saturatef(1.f-d2*.62f));
        }
        if(churn>0.f){
            // Bubbles gather in some parcels of water and not in others, which is
            // what tears the foam apart as it spreads.
            float lucky=v.w*v.w*v.w;
            air=fminf(1.f,air+churn*(.03f+.62f*lucky)*g.foamGain);
            u32 seed=i*53u+g.step*122949823u;
            if(rho<5.6f&&rand01(seed)<churn*g.sprayRate*.20f){
                u32 at=atomicAdd(births,1u);
                if(at<u32(g.cap)){
                    u32 idx=(births[1]+at)%u32(g.cap);
                    float kick=9.f+16.f*rand01(seed+6u);
                    foamP[idx]=inside(g,make_float4(p.x+g.unit*(rand01(seed+1u)-.5f),p.y+g.unit*rand01(seed+2u),p.z+g.unit*(rand01(seed+3u)-.5f),rand01(seed+4u)));
                    foamV[idx]=make_float4(v.x+kick*(rand01(seed+5u)-.5f),v.y+kick*.75f*rand01(seed+7u),v.z+kick*(rand01(seed+8u)-.5f),.35f+.8f*rand01(seed+9u));
                }
            }
        }
    }
    if(rho>1.3f&&rho<6.75f&&speed>250.f){
        // Velocity change per base step, so foam does not depend on the frame rate.
        float shock=(fabsf(vx.y)+fabsf(vy.y)+fabsf(vz.y))/(96.f*g.dt);
        float edge=__saturatef((6.8f-rho)*.3f)*__saturatef((rho-1.3f)*.84f);
        float fold=__saturatef((shock-2.8f)*.070f);
        float crest=v.y>12.f?.5f:(v.y<0.f?.09f:.11f);
        float gain=(fold+.14f*__saturatef((fabsf(v.x)+fabsf(v.z))*.015f)+crest)*__saturatef((speed-230.f)/2600.f)*edge;
        air=fminf(1.f,air+gain*g.foamGain);
        u32 seed=i*37u+g.step*203807u;
        if(rand01(seed)<gain*g.sprayRate){
            u32 burst=2u+u32(rand01(seed+1u)*3.f),first=atomicAdd(births,burst);
            for(u32 k=0;k<burst&&first+k<u32(g.cap);k++){
                u32 j=seed+2u+k*8u;
                float w=g.unit*1.32f,kick=(rho<4.1f&&rand01(j+6u)<.24f)?16.f:3.8f;
                float age=.38f+rand01(j+7u)*1.31f+gain*.28f;
                u32 idx=(births[1]+first+k)%u32(g.cap);
                foamP[idx]=inside(g,make_float4(p.x+w*(rand01(j)-.5f),p.y+w*(rand01(j+1u)-.5f),p.z+w*(rand01(j+2u)-.5f),rand01(j+1u)));
                foamV[idx]=make_float4(.92f*v.x+kick*(rand01(j+3u)-.5f),.92f*v.y+kick*(rand01(j+4u)-.5f),.92f*v.z+kick*(rand01(j+5u)-.5f),age);
            }
        }
    }
    pos[i].w=air;
    store(vel,i,v);
}
inline float phase(double t){return float(t-std::floor(t)-.5);}
template<class T,int channels> void fillSeams(const Grid& g,T* a){
    const dim3 b(32,4,1);
    fillSeam<T,channels,false><<<dim3((g.ny+33)/32,(g.nz+5)/4),b>>>(g,a);
    fillSeam<T,channels,true><<<dim3((g.row+31)/32,(g.ny+5)/4),b>>>(g,a);
}
// Wind blows along +X. All wavelengths divide the tile exactly.
void chooseWaves(SeaState& s){
    static const float t[SeaWaves][3]={{1,0,.55f},{1,1,.75f},{2,0,1.45f},{2,1,1.05f},{2,-1,.95f},{3,0,.90f},{3,1,.72f},{3,-2,.62f},
        {4,1,.55f},{4,-1,.50f},{5,2,.36f},{5,-1,.36f},{6,1,.27f},{7,-2,.20f},{1,-2,.4f},{8,3,.1f}};
    for(int i=0;i<SeaWaves;i++){
        auto& w=s.w[i];
        w.kx=6.2831853f*t[i][0]/SeaL;w.kz=6.2831853f*t[i][1]/SeaL;
        w.k=std::sqrt(w.kx*w.kx+w.kz*w.kz);
        w.omega=std::sqrt(SeaGravity*w.k*std::tanh(w.k*SeaDepth));
        w.amp=t[i][2];
        w.phase=float(std::fmod(i*2.3999632+i*i*.71,6.2831853));
    }
}
#undef DEV
}

static void build(Sea& f,int R,int L,int H,int spray,double water){
    seaDestroy(f);
    State* s=new State;f.impl=s;
    Grid& g=s->g;
    f.R=g.R=R;g.scale=float(R);g.unit=1.f/R;g.low=.46f*g.unit;g.cell=.5f*R;f.L=g.L=float(L);g.H=float(H);
    g.fx=g.fz=L*R;g.fy=H*R;g.nx=g.nz=L*R/2;g.ny=H*R/2;
    g.row=g.nx+2;g.plane=g.row*(g.ny+2);g.cells=g.plane*(g.nz+2);
    g.halfRow=g.nx/2+2;g.halfPlane=g.halfRow*(g.ny+2);g.colorSize=g.halfPlane*(g.nz+2);
    g.tileX=(g.fx+7)/8;g.tileY=(g.fy+7)/8;g.tiles=g.tileX*g.tileY*((g.fz+7)/8);
    s->maxCount=int(double(L)*L*water*R*R*R);
    f.cap=g.cap=spray;
    alloc(*s,s->p,s->maxCount,"water positions");alloc(*s,s->v,s->maxCount,"water velocities");
    alloc(*s,s->nextP,s->maxCount,"position scratch");alloc(*s,s->nextV,s->maxCount,"velocity scratch");
    alloc(*s,s->foamP,g.cap,"spray positions");alloc(*s,s->foamV,g.cap,"spray velocities");
    alloc(*s,s->bins,size_t(g.fx)*g.fy*g.fz,"marker bins");
    alloc(*s,s->ranges,blocks(s->maxCount)+g.tiles,"tile batches");alloc(*s,s->tileOffset,g.tiles+2,"tiles");
    alloc(*s,s->births,2,"spray cursor");
    alloc(*s,s->sum,size_t(7)*g.cells,"face sums");alloc(*s,s->base,g.cells,"velocity grid");
    alloc(*s,s->coeff,2*g.colorSize,"pressure coefficients");alloc(*s,s->pressure,2*g.colorSize,"pressure");
    alloc(*s,s->coarse,coarseFloats(g),"coarse pressure");
}
void seaCreate(Sea& f,int R,float storm){
    if(R<1||R>4)throw std::runtime_error("Sea quality must be 1 to 4.");
    try{build(f,R,int(SeaL),int(SeaH),70000*R*R*R,SeaDepth*1.06);seaReset(f,storm);}
    catch(...){seaDestroy(f);throw;}
}
// The fine zone: the same solver with small cells, on a small repeating tile
// that divides the big one evenly, so both share one set of coordinates.
void zoneCreate(Sea& f,int R){
    if(R<2||R>12||int(ZoneL)*R%16||int(SeaL)%int(ZoneL))throw std::runtime_error("Unsupported fine water size.");
    try{
        build(f,R,int(ZoneL),int(ZoneH),std::min(4000*R*R*R,2000000),SeaDepth*1.30);
        auto* s=static_cast<State*>(f.impl);s->g.fine=1;
        alloc(*s,s->spare,s->maxCount,"spare markers");alloc(*s,s->seed,4,"marker cursor");
        check(cudaMemset(s->foamV,0,sizeof(float4)*s->g.cap),"clear spray");check(cudaMemset(s->births,0,2*sizeof(u32)),"clear cursor");
        f.fresh=true;
    }catch(...){seaDestroy(f);throw;}
}
void seaReset(Sea& f,float storm){
    auto* s=static_cast<State*>(f.impl);
    if(!s)throw std::runtime_error("The sea is not initialised.");
    Grid& g=s->g;
    chooseWaves(f.waves);f.waves.time=0.f;f.waves.storm=storm;f.frame=0;s->rangesReady=false;s->slim=false;
    check(cudaMemset(s->pressure,0,sizeof(float)*2*g.colorSize),"clear pressure");
    check(cudaMemset(s->foamV,0,sizeof(float4)*g.cap),"clear spray");
    check(cudaMemset(s->births,0,2*sizeof(u32)),"clear cursor");
    fillSea<<<blocks(g.fx*g.fy*g.fz),NT>>>(g,f.waves,s->p,s->v,s->births,u32(s->maxCount));
    check(cudaGetLastError(),"fill");
    u32 n=0;
    check(cudaMemcpy(&n,s->births,sizeof n,cudaMemcpyDeviceToHost),"count water");
    if(n<1000u||n>u32(s->maxCount))throw std::runtime_error("The sea did not fill correctly.");
    check(cudaMemset(s->births,0,2*sizeof(u32)),"clear cursor");
    g.link.on=0;g.blade[0]=g.blade[1]=OarBlade{};
    f.faces=nullptr;f.count=g.n=int(n);f.pos=s->p;f.vel=s->v;f.foamPos=s->foamP;f.foamVel=s->foamV;
}
void seaHull(Sea& f,const Hull& h,const float* distance){
    auto* s=static_cast<State*>(f.impl);Grid& g=s->g;
    if(!s->sdf||!s->cutN){
        const size_t n=size_t(h.nx)*h.ny*h.nz;
        s->cutN=int(std::ceil(2.f*h.radius*g.cell))+6;
        const size_t m=size_t(s->cutN)*s->cutN*s->cutN;
        alloc(*s,s->sdf,n,"hull distance");alloc(*s,s->cut,m,"hull faces");alloc(*s,s->cutEq,m,"hull equations");alloc(*s,s->cutForce,HullForce,"hull force");
        check(cudaMemcpy(s->sdf,distance,n*sizeof(float),cudaMemcpyHostToDevice),"hull distance");
    }
    g.hull=h;g.hull.sdf=s->sdf;
    const float L=g.L;auto wrap=[L](float x){x-=L*std::floor(x/L);return x>=L?0.f:x;};
    g.hull.c.x=wrap(h.c.x);g.hull.c.z=wrap(h.c.z);
    f.hull=g.hull;
}
void seaBlades(Sea& f,const OarBlade* two){
    auto& g=static_cast<State*>(f.impl)->g;
    for(int k=0;k<2;k++){g.blade[k]=two[k];g.blade[k].at.x-=g.L*std::floor(two[k].at.x/g.L);g.blade[k].at.z-=g.L*std::floor(two[k].at.z/g.L);}
}
void seaStorm(Sea& f,float storm){f.waves.storm=storm;}
// Switch how velocities are stored. The buffers are big enough for either.
static void slimVelocities(Sea& f,bool slim){
    auto* s=static_cast<State*>(f.impl);
    if(!s||s->slim==slim)return;
    const int n=s->g.n;
    if(n){
        if(slim)restack<<<blocks(n),NT>>>(n,s->v,s->next4());else restack<<<blocks(n),NT>>>(n,s->v4(),s->nextV);
        check(cudaGetLastError(),"velocity size");std::swap(s->v,s->nextV);
    }
    s->slim=slim;f.vel=s->v;
}
static void advanceWater(Sea& f,float wall){
    auto* s=static_cast<State*>(f.impl);
    if(!s||!(wall>0.f)||!(wall<=.05f))throw std::runtime_error("Invalid sea step.");
    Grid& g=s->g;
    g.dt=wall*TimeScale;
    const float k=g.dt*96.f;
    g.floorDrag=std::pow(.988f,k);g.airDrag=std::pow(.985f,k);g.picMix=1.f-std::pow(.955f,k);
    g.foamGain=.52f*k;g.foamFade=std::pow(g.fine?.9962f:.990f,k);g.sprayRate=.26f*k;
    const int step=++f.frame;
    g.step=u32(step);f.waves.time+=g.dt;
    const float3 jitter=make_float3(phase(step*.754877666),phase(step*.569840296),phase(step*.43858));
    const bool sort=step%24==1,separate=step%3==1;
    // Rows above the waves hold no pressure, so the solver can leave them out.
    g.rows=f.tuned&&f.top>0.f?std::min(g.ny,((int(std::ceil((f.top+3.f)*g.cell))+4)/4)*4):g.ny;
    auto mark=[&](const char* sea,const char* fine){stages.mark(g.fine==2?"surf  water":g.fine?fine:sea);};
    stages.start();
    check(cudaMemsetAsync(s->sum,0,size_t(7)*sizeof(float)*g.cells),"clear sums");
    if(separate)check(cudaMemsetAsync(s->bins,0,sizeof(u32)*size_t(g.fx)*g.fy*g.fz),"clear bins");
    if(sort){
        check(cudaMemsetAsync(s->tileOffset,0,sizeof(u32)*(g.tiles+2)),"clear tiles");
        histogram<<<blocks(g.n),NT>>>(g,s->p,s->tileOffset);
        reserveTiles<<<blocks(g.tiles),NT>>>(g.tiles,s->tileOffset,s->ranges);
        if(g.room){if(s->slim)advance<true><<<blocks(g.n),NT>>>(RockyGrid(g),s->p,s->v4(),s->nextP,s->next4(),s->bins,s->tileOffset,jitter);else advance<true><<<blocks(g.n),NT>>>(RockyGrid(g),s->p,s->v,s->nextP,s->nextV,s->bins,s->tileOffset,jitter);}
        else if(s->slim)advance<true><<<blocks(g.n),NT>>>(g,s->p,s->v4(),s->nextP,s->next4(),s->bins,s->tileOffset,jitter);
        else advance<true><<<blocks(g.n),NT>>>(g,s->p,s->v,s->nextP,s->nextV,s->bins,s->tileOffset,jitter);
        std::swap(s->p,s->nextP);std::swap(s->v,s->nextV);s->rangesReady=true;
    }else if(separate){
        if(g.room){if(s->slim)advance<false><<<blocks(g.n),NT>>>(RockyGrid(g),s->p,s->v4(),s->p,s->v4(),s->bins,s->tileOffset,jitter);else advance<false><<<blocks(g.n),NT>>>(RockyGrid(g),s->p,s->v,s->p,s->v,s->bins,s->tileOffset,jitter);}
        else if(s->slim)advance<false><<<blocks(g.n),NT>>>(g,s->p,s->v4(),s->p,s->v4(),s->bins,s->tileOffset,jitter);
        else advance<false><<<blocks(g.n),NT>>>(g,s->p,s->v,s->p,s->v,s->bins,s->tileOffset,jitter);
    }
    const int batches=blocks(g.n)+(s->rangesReady?g.tiles:0);
    const int2* ranges=s->rangesReady?s->ranges:nullptr;
    const u32* batchCount=s->tileOffset+g.tiles+1;
    if(separate){
        if(g.room){if(s->slim)transfer<false><<<batches,NT>>>(RockyGrid(g),s->p,s->v4(),s->nextP,s->next4(),s->bins,s->sum,jitter,ranges,batchCount);else transfer<false><<<batches,NT>>>(RockyGrid(g),s->p,s->v,s->nextP,s->nextV,s->bins,s->sum,jitter,ranges,batchCount);}
        else if(s->slim)transfer<false><<<batches,NT>>>(g,s->p,s->v4(),s->nextP,s->next4(),s->bins,s->sum,jitter,ranges,batchCount);
        else transfer<false><<<batches,NT>>>(g,s->p,s->v,s->nextP,s->nextV,s->bins,s->sum,jitter,ranges,batchCount);
    }else{
        if(g.room){if(s->slim)transfer<true><<<batches,NT>>>(RockyGrid(g),s->p,s->v4(),s->nextP,s->next4(),s->bins,s->sum,jitter,ranges,batchCount);else transfer<true><<<batches,NT>>>(RockyGrid(g),s->p,s->v,s->nextP,s->nextV,s->bins,s->sum,jitter,ranges,batchCount);}
        else if(s->slim)transfer<true><<<batches,NT>>>(g,s->p,s->v4(),s->nextP,s->next4(),s->bins,s->sum,jitter,ranges,batchCount);
        else transfer<true><<<batches,NT>>>(g,s->p,s->v,s->nextP,s->nextV,s->bins,s->sum,jitter,ranges,batchCount);
        std::swap(s->v,s->nextV);
    }
    std::swap(s->p,s->nextP);
    mark("sea   markers to grid","fine  markers to grid");
    const dim3 b(32,4,1);
    foldSeam<7,false><<<dim3((g.ny+33)/32,(g.nz+5)/4),b>>>(g,s->sum);
    foldSeam<7,true><<<dim3((g.row+31)/32,(g.ny+5)/4),b>>>(g,s->sum);
    fillSeams<float,7>(g,s->sum);
    normalizeGrid<<<blocks(g.cells),NT>>>(g,s->sum,s->base);
    if(g.rows<g.ny){
        // Nothing below writes to the rows above. Keep them empty.
        const size_t from=size_t(g.row)*(g.rows+1),wide=size_t(g.row)*(g.ny+1-g.rows);
        check(cudaMemset2DAsync(s->base+from,size_t(g.plane)*sizeof(float4),0,wide*sizeof(float4),g.nz+2),"clear the air");
    }
    if(g.room)rockWeights<<<blocks(g.cells),NT>>>(g,s->base);
    // Cells around the hull, snapped to the grid.
    const bool boat=g.hull.on&&s->cutN;
    HullBox box{0,0,0,s->cutN,s->cut,s->cutEq,s->cutForce};
    const int cutBlocks=blocks(s->cutN*s->cutN*s->cutN);
    if(boat){
        auto low=[&](float c){return int(std::floor(c*g.cell))+1-s->cutN/2;};
        box.ox=low(g.hull.c.x);box.oy=low(g.hull.c.y);box.oz=low(g.hull.c.z);
        check(cudaMemsetAsync(s->cutForce,0,sizeof(float)*HullForce),"clear hull force");
        hullCut<<<cutBlocks,NT>>>(g,box,s->base);
        hullWet<<<cutBlocks,NT>>>(g,box,s->base);
        fillSeams<float4,1>(g,s->base);
    }
    mark("sea   grid","fine  grid");
    const dim3 full((g.nx+31)/32,(g.rows+3)/4,g.nz);
    divergence<<<full,b>>>(g,s->base,s->pressure,s->coeff);
    if(g.room)rockEquations<<<full,b>>>(g,s->base,s->coeff);
    if(g.fine==2)patchPressure<<<full,b>>>(g,s->base,s->coeff,s->pressure);
    if(g.fine==1&&g.link.on)zonePressure<<<full,b>>>(g,s->base,s->coeff,s->pressure);
    if(!g.fine&&g.link.on)zoneLevel<<<full,b>>>(g,g.link,s->base,s->coeff);
    if(g.fine==2&&g.boat.on)zoneLevel<<<full,b>>>(g,g.boat,s->base,s->coeff);
    if(boat)hullEquations<<<cutBlocks,NT>>>(g,box,s->base,s->coeff);
    solvePressure(g,s->base,s->coeff,s->pressure,s->coarse,boat?&box:nullptr);
    mark("sea   pressure","fine  pressure");
    auto* pair=reinterpret_cast<float2*>(s->sum);
    project<<<dim3((g.nx+31)/32,g.rows<g.ny?g.rows/4:(g.ny+5)/4,g.nz),b>>>(g,s->base,s->pressure,pair);
    if(g.rows<g.ny)check(cudaMemset2DAsync(pair+size_t(g.row)*g.rows,size_t(g.plane)*sizeof(float2),0,size_t(g.row)*(g.ny+2-g.rows)*sizeof(float2),size_t(g.nz+2)*3),"clear the air");
    // The forcing changes slowly. Apply four steps' worth at once.
    if(g.fine==2){
        if(g.boat.on)zoneReturn<<<full,b>>>(g,g.boat,s->base,pair);
        rockFaces<<<full,b>>>(g,pair);
        const int area=g.row*(g.nz+2);float* high=s->swell;
        patchLevels<<<blocks(area),NT>>>(g,s->base,high);patchEven<<<blocks(area),NT>>>(g,high,high+area);
        patchSteer<<<full,b>>>(g,s->base,high+area,pair);}
    else if(g.link.on){if(g.fine)zoneFollow<<<full,b>>>(g,s->base,pair);else zoneReturn<<<full,b>>>(g,g.link,s->base,pair);}
    if(g.room&&g.fine==1)rockFaces<<<full,b>>>(g,pair);
    stirWater(*s,pair);
    if(step%4==0&&!g.room)windWaves<<<full,b>>>(g,f.waves,s->base,pair,1.f-std::exp(-(g.fine?5.f:1.7f)*4.f*g.dt));
    if(boat){hullPush<<<cutBlocks,NT>>>(g,box,s->pressure);hullFaces<<<cutBlocks,NT>>>(g,box,pair);}
    fillSeams<float2,3>(g,pair);
    mark("sea   forces","fine  forces");
    if(g.room)moveSpray<<<blocks(g.cap),NT>>>(RockyGrid(g),s->foamP,s->foamV,pair,s->base,26.f+26.f*f.waves.storm);
    else moveSpray<<<blocks(g.cap),NT>>>(g,s->foamP,s->foamV,pair,s->base,26.f+26.f*f.waves.storm);
    beginSpray<<<1,1>>>(s->births,u32(g.cap));
    if(g.fine&&(g.blade[0].drip>.03f||g.blade[1].drip>.03f))dripBlades<<<1,64>>>(g,s->foamP,s->foamV,s->births);
    mark("sea   spray","fine  spray");
    if(s->slim)updateWater<<<blocks(g.n),NT>>>(g,s->p,s->v4(),pair,s->base,s->foamP,s->foamV,s->births);
    else updateWater<<<blocks(g.n),NT>>>(g,s->p,s->v,pair,s->base,s->foamP,s->foamV,s->births);
    if(f.listen){
        const int n=int(g.L)/HearCell;
        if(!s->heard){alloc(*s,s->heard,size_t(n)*n,"ears");check(cudaMemset(s->heard,0,sizeof(float2)*n*n),"ears");}
        hearSpray<<<blocks(int(HearMost)),NT>>>(g,s->foamP,s->foamV,s->births,n,s->heard);s->hears=true;
    }
    check(cudaGetLastError(),"step");
    mark("sea   grid to markers","fine  grid to markers");
    readBlades(f,*s);
    if(boat)check(cudaMemcpy(f.push,s->cutForce,sizeof f.push,cudaMemcpyDeviceToHost),"hull force");
    else std::fill_n(f.push,HullForce,0.f);
    f.pos=s->p;f.vel=s->v;
    f.base=s->base;f.pressure=s->pressure;
    f.faces=pair;f.row=g.row;f.plane=g.plane;f.cells=g.cells;f.cell=g.cell;
}
static Link linkTo(const Sea& other,float3 centre,float ratio){
    const Grid& o=static_cast<const State*>(other.impl)->g;
    Link l{};
    l.on=other.faces!=nullptr;l.c=centre;l.pair=other.faces;l.base=other.base;l.pressure=other.pressure;
    l.nx=o.nx;l.ny=o.ny;l.nz=o.nz;l.row=o.row;l.plane=o.plane;l.cells=o.cells;l.halfRow=o.halfRow;l.halfPlane=o.halfPlane;l.colorSize=o.colorSize;
    l.cell=o.cell;l.L=o.L;l.ratio=ratio;l.t=centre;
    return l;
}
void seaStep(Sea& f,float wall,const Sea* zone){
    auto& g=static_cast<State*>(f.impl)->g;
    slimVelocities(f,f.tuned);
    g.link=Link{};
    if(zone&&zone->impl&&zone->faces&&!zone->fresh){g.link=linkTo(*zone,zone->centre,0.f);g.link.floor=zone->floor;}
    advanceWater(f,wall);
}
// One part of a frame of the fine zone. The sea has already taken its step.
void zoneStep(Sea& f,const Sea& sea,const SeaVolume& vol,float3 centre,float wall,float3 shift){
    auto* s=static_cast<State*>(f.impl);Grid& g=s->g;
    f.centre=centre;f.waves=sea.waves;
    // Pressures are stored as velocity change per cell and per step.
    const Grid& o=static_cast<const State*>(sea.impl)->g;
    g.link=linkTo(sea,centre,(g.cell/o.cell)*(wall*TimeScale/fmaxf(o.dt,1e-6f)));
    g.link.ox=shift.x;g.link.oz=shift.z;f.shift=shift;f.ashore=sea.rock.d!=nullptr;
    // In the patch at the island there is rock, and it moves through the cells as the boat goes.
    g.rock=f.rock=sea.rock;g.room=nullptr;
    if(g.rock.d){
        if(!s->room)alloc(*s,s->room,g.cells,"rock");
        stoneRoom<<<blocks(g.cells),NT>>>(g,s->room);g.room=s->room;
    }
    f.floor=SeaFloor{};
    if(f.tuned){const auto by=[](float hull,float mid){float d=hull-mid;return mid+d-ZoneL*std::rint(d/ZoneL);};   // the zone only knows the hull within its own tile
        f.floor=vol.floor;f.floor.x=by(g.hull.c.x,centre.x);f.floor.z=by(g.hull.c.z,centre.z);f.floor.cap=f.keel;f.floor.ox=shift.x;f.floor.oz=shift.z;f.top=vol.peak;}
    g.link.floor=f.floor;
    g.link.volume=vol.data;g.link.vr=vol.vr;g.link.vx=vol.nx;g.link.vy=vol.ny;g.link.vz=vol.nz;
    if(!g.link.on||!vol.data)return;
    if(f.fresh)s->slim=f.tuned;else slimVelocities(f,f.tuned);
    // Empty the outer rim and pour it full again from the sea.
    const bool all=f.fresh;
    if(all){g.n=0;s->rangesReady=false;check(cudaMemsetAsync(s->pressure,0,sizeof(float)*2*g.colorSize),"clear pressure");check(cudaMemsetAsync(s->foamV,0,sizeof(float4)*g.cap),"clear spray");}
    check(cudaMemsetAsync(s->seed,0,4*sizeof(u32)),"clear marker cursor");
    stages.start();
    if(g.n)zoneDrain<<<blocks(g.n),NT>>>(g,s->p,s->spare,s->seed);
    if(all||!f.tuned||!f.floor.map){
        if(s->slim)zonePour<<<blocks(g.fx*g.fy*g.fz),NT>>>(g,s->base,all,s->p,s->v4(),s->spare,s->seed,u32(s->maxCount));
        else zonePour<<<blocks(g.fx*g.fy*g.fz),NT>>>(g,s->base,all,s->p,s->v,s->spare,s->seed,u32(s->maxCount));
    }else{
        // Only visit the rim: two strips along the seam and a thin layer on the floor.
        const Rim r{2*g.R+3,std::min(g.fy,int(std::ceil((vol.peak+2.f)*g.scale))),int(std::ceil(RimPour/FloorSteep*g.scale))+3};
        zonePourRim<0><<<blocks(r.wide*g.fz*r.tall),NT>>>(g,s->base,r,s->p,s->v4(),s->spare,s->seed,u32(s->maxCount));
        zonePourRim<1><<<blocks(g.fx*r.wide*r.tall),NT>>>(g,s->base,r,s->p,s->v4(),s->spare,s->seed,u32(s->maxCount));
        zonePourRim<2><<<blocks(g.fx*g.fz*r.deep),NT>>>(g,s->base,r,s->p,s->v4(),s->spare,s->seed,u32(s->maxCount));
    }
    stages.mark("fine  refill the rim");
    u32 c[4];check(cudaMemcpy(c,s->seed,sizeof c,cudaMemcpyDeviceToHost),"count fine water");
    // c0 spare markers, c1 wanted ones. Whatever the spares could not cover was appended.
    u32 n=u32(g.n)+(c[1]>c[0]?c[1]-c[0]:0u);
    if(n>u32(s->maxCount))n=u32(s->maxCount);
    g.n=int(n);f.count=g.n;f.fresh=false;
    if(g.n<100)return;
    if(int(n)!=s->sorted)s->rangesReady=false;       // batches cover the markers of the last sort only
    advanceWater(f,wall);
    if((f.frame)%24==1)s->sorted=g.n;
    f.foamPos=s->foamP;f.foamVel=s->foamV;
}
void patchCreate(Sea& f,int R,const RockGrid& rock){
    if(R<2||R>6)throw std::runtime_error("Unsupported surf size.");
    try{
        build(f,R,int(PatchL),int(PatchH),std::min(30000*R*R*R,2000000),(SeaDepth*1.15-PatchFloor)*.80);
        auto* s=static_cast<State*>(f.impl);Grid& g=s->g;g.fine=2;
        alloc(*s,s->spare,s->maxCount,"spare markers");alloc(*s,s->seed,4,"marker cursor");
        alloc(*s,s->stone,rock.d.size(),"rock");alloc(*s,s->room,g.cells,"rock");alloc(*s,s->swell,size_t(2)*g.row*(g.nz+2),"surf rim");
        check(cudaMemcpy(s->stone,rock.d.data(),rock.d.size()*sizeof(float),cudaMemcpyHostToDevice),"rock");
        g.rock.d=s->stone;g.rock.n=rock.n;g.rock.ny=rock.ny;g.rock.inv=1.f/rock.step;f.rock=g.rock;
        rockRoom<<<blocks(g.cells),NT>>>(g,s->room);g.room=s->room;
        check(cudaMemset(s->foamV,0,sizeof(float4)*g.cap),"clear spray");check(cudaMemset(s->births,0,2*sizeof(u32)),"clear cursor");
        check(cudaGetLastError(),"rock");
        f.fresh=true;
    }catch(...){seaDestroy(f);throw;}
}
void patchStep(Sea& f,const Sea& sea,const SeaVolume& vol,const Patch& where,float wall,const Sea* zone){
    auto* s=static_cast<State*>(f.impl);Grid& g=s->g;
    f.waves=sea.waves;f.patch=g.patch=where;
    const Grid& o=static_cast<const State*>(sea.impl)->g;
    g.link=linkTo(sea,where.o,(g.cell/o.cell)*(wall*TimeScale/fmaxf(o.dt,1e-6f)));
    g.link.volume=vol.data;g.link.vr=vol.vr;g.link.vx=vol.nx;g.link.vy=vol.ny;g.link.vz=vol.nz;
    if(!g.link.on||!vol.data)return;
    g.boat=Link{};
    if(zone&&zone->impl&&zone->faces&&!zone->fresh){
        // The middle of the fine water, in here and in its own small tile.
        const float3 c=make_float3(zone->centre.x+zone->shift.x,0.f,zone->centre.z+zone->shift.z);
        g.boat=linkTo(*zone,c,0.f);g.boat.floor=zone->floor;g.boat.t=zone->centre;
        g.boat.ox=zone->centre.x-ZoneL*std::floor(zone->centre.x/ZoneL)-c.x;g.boat.oz=zone->centre.z-ZoneL*std::floor(zone->centre.z/ZoneL)-c.z;
    }
    const bool all=f.fresh;f.tuned=true;
    if(all){s->slim=true;g.n=0;s->rangesReady=false;check(cudaMemsetAsync(s->pressure,0,sizeof(float)*2*g.colorSize),"clear pressure");check(cudaMemsetAsync(s->foamV,0,sizeof(float4)*g.cap),"clear spray");}
    check(cudaMemsetAsync(s->seed,0,4*sizeof(u32)),"clear marker cursor");
    stages.start();
    if(g.n)patchDrain<<<blocks(g.n),NT>>>(g,s->p,s->spare,s->seed);
    if(all)patchPour<<<blocks(g.fx*g.fy*g.fz),NT>>>(g,4,0,s->p,s->v4(),s->spare,s->seed,u32(s->maxCount));
    else{
        const int wide=g.R+2,tall=std::min(g.fy,int(std::ceil((vol.peak+1.f)*g.scale)));
        for(int k=0;k<4;k++)patchPour<<<blocks(wide*g.fx*tall),NT>>>(g,k,wide,s->p,s->v4(),s->spare,s->seed,u32(s->maxCount));
    }
    u32 c[4];check(cudaMemcpy(c,s->seed,sizeof c,cudaMemcpyDeviceToHost),"count surf");
    u32 n=u32(g.n)+(c[1]>c[0]?c[1]-c[0]:0u);
    if(n>u32(s->maxCount))n=u32(s->maxCount);
    g.n=int(n);f.count=g.n;f.fresh=false;
    stages.mark("surf  refill the rim");
    if(g.n<100)return;
    if(int(n)!=s->sorted)s->rangesReady=false;
    advanceWater(f,wall);
    if(f.frame%24==1)s->sorted=g.n;
    f.foamPos=s->foamP;f.foamVel=s->foamV;
}
float seaSwell(const SeaState& s,float x,float z){
    float e=0.f;
    for(const auto& w:s.w)e+=w.amp*s.storm*std::cos(w.kx*x+w.kz*z-w.omega*s.time+w.phase);
    return e;
}
bool seaHear(Sea& f,std::vector<float2>& out){
    auto* s=static_cast<State*>(f.impl);
    if(!s||!s->heard||!s->hears)return false;
    const int n=int(s->g.L)/HearCell;out.resize(size_t(n)*n);
    check(cudaMemcpy(out.data(),s->heard,out.size()*sizeof(float2),cudaMemcpyDeviceToHost),"ears");
    check(cudaMemsetAsync(s->heard,0,out.size()*sizeof(float2)),"ears");s->hears=false;
    const float one=1.f/(f.R*f.R*f.R);for(float2& a:out){a.x*=one;a.y*=one;}
    return true;
}
SeaHealth seaHealth(const Sea& f){
    SeaHealth h;
    auto read=[](const float4* p,int n){
        std::vector<float4> a(n);
        check(cudaMemcpy(a.data(),p,sizeof(float4)*n,cudaMemcpyDeviceToHost),"read back");return a;
    };
    // Half floats, unpacked by hand: this runs on the host.
    auto velocities=[&]{
        if(!static_cast<const State*>(f.impl)->slim)return read(f.vel,f.count);
        std::vector<ushort4> a(f.count);std::vector<float4> b(f.count);
        check(cudaMemcpy(a.data(),f.vel,sizeof(ushort4)*f.count,cudaMemcpyDeviceToHost),"read back");
        auto wide=[](unsigned h){
            const int e=int(h>>10&31),m=int(h&1023);
            const float x=e==31?(m?NAN:INFINITY):e?std::ldexp(float(m+1024),e-25):std::ldexp(float(m),-24);
            return h&32768?-x:x;
        };
        for(int i=0;i<f.count;i++)b[i]=make_float4(wide(a[i].x),wide(a[i].y),wide(a[i].z),wide(a[i].w));
        return b;
    };
    auto p=read(f.pos,f.count),v=velocities(),d=read(f.foamVel,f.cap);
    for(int i=0;i<f.count;i++){
        if(!std::isfinite(p[i].x+p[i].y+p[i].z+p[i].w+v[i].x+v[i].y+v[i].z)){h.invalid++;continue;}
        if(p[i].w<0){h.spare++;continue;}
        h.outside+=p[i].x<0||p[i].x>=f.L||p[i].y<0||p[i].y>SeaH||p[i].z<0||p[i].z>=f.L;
        double e=double(v[i].x)*v[i].x+double(v[i].y)*v[i].y+double(v[i].z)*v[i].z;
        h.px+=v[i].x;h.py+=v[i].y;h.pz+=v[i].z;h.y+=p[i].y;h.e+=e;h.peak=std::max(h.peak,float(std::sqrt(e)));
    }
    double n=std::max(1u,unsigned(f.count)-h.spare);h.px/=n;h.py/=n;h.pz/=n;h.y/=n;h.e=std::sqrt(h.e/n);
    for(auto& a:d)h.spray+=a.w>0;
    return h;
}
std::size_t seaBytes(const Sea& f){return f.impl?static_cast<const State*>(f.impl)->bytes:0;}
void seaDestroy(Sea& f)noexcept{
    if(f.impl){cudaDeviceSynchronize();delete static_cast<State*>(f.impl);}
    f=Sea{};
}
