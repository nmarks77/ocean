#pragma once
// A moving solid the water can feel. Local space is glTF: X forward, Y up,
// Z to starboard, in sea units (a quarter of a metre), origin under the keel.
struct Hull {
    int on=0,nx=0,ny=0,nz=0;
    float inv=0,radius=0;             // distance samples per unit, bounding sphere
    float3 lo{},com{};                // first sample and centre of mass, local
    float3 c{},ax{},ay{},az{};        // centre of mass in the tile, local axes in the world
    float3 v{},w{};                   // velocity and spin, solver seconds
    const float* sdf=nullptr;         // signed distance to the hull with its inside filled up to the rail
};
#if defined(__CUDACC__) || defined(SEA_CPU)
namespace hullmath {
#define HD __host__ __device__ inline
HD float dot(float3 a,float3 b){return a.x*b.x+a.y*b.y+a.z*b.z;}
HD float3 cross(float3 a,float3 b){return make_float3(a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x);}
HD float wrapped(float d,float L){return d-L*rintf(d*(1.f/L));}
// World offset from the centre of mass to local coordinates and back.
HD float3 toLocal(const Hull& h,float3 r){return make_float3(dot(r,h.ax)+h.com.x,dot(r,h.ay)+h.com.y,dot(r,h.az)+h.com.z);}
HD float3 turn(const Hull& h,float3 q){return make_float3(q.x*h.ax.x+q.y*h.ay.x+q.z*h.az.x,q.x*h.ax.y+q.y*h.ay.y+q.z*h.az.y,q.x*h.ax.z+q.y*h.ay.z+q.z*h.az.z);}
HD float3 speed(const Hull& h,float3 r){float3 s=cross(h.w,r);return make_float3(h.v.x+s.x,h.v.y+s.y,h.v.z+s.z);}
__device__ inline float local(const Hull& h,float3 q){
    float x=(q.x-h.lo.x)*h.inv,y=(q.y-h.lo.y)*h.inv,z=(q.z-h.lo.z)*h.inv;
    float X=fminf(fmaxf(x,0.f),h.nx-1.001f),Y=fminf(fmaxf(y,0.f),h.ny-1.001f),Z=fminf(fmaxf(z,0.f),h.nz-1.001f);
    float away=fabsf(x-X)+fabsf(y-Y)+fabsf(z-Z);
    int i=int(X),j=int(Y),k=int(Z);
    X-=i;Y-=j;Z-=k;
    const float* p=h.sdf+i+h.nx*(j+h.ny*k);
    const int r=h.nx,s=h.nx*h.ny;
    float a=(p[0]*(1-X)+p[1]*X)*(1-Y)+(p[r]*(1-X)+p[r+1]*X)*Y;
    float b=(p[s]*(1-X)+p[s+1]*X)*(1-Y)+(p[s+r]*(1-X)+p[s+r+1]*X)*Y;
    return a*(1-Z)+b*Z+away/h.inv*.7f;
}
__device__ inline float at(const Hull& h,float3 r){return local(h,toLocal(h,r));}
__device__ inline float3 outward(const Hull& h,float3 r){
    const float e=.22f;float3 q=toLocal(h,r);
    float3 g=make_float3(local(h,make_float3(q.x+e,q.y,q.z))-local(h,make_float3(q.x-e,q.y,q.z)),
                         local(h,make_float3(q.x,q.y+e,q.z))-local(h,make_float3(q.x,q.y-e,q.z)),
                         local(h,make_float3(q.x,q.y,q.z+e))-local(h,make_float3(q.x,q.y,q.z-e)));
    g=turn(h,g);
    float l=rsqrtf(fmaxf(1e-8f,dot(g,g)));
    return make_float3(g.x*l,g.y*l,g.z*l);
}
#undef HD
}
#endif
