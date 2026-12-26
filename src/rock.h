#pragma once
#include "mesh.h"
#include "sea.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <thread>
#include <vector>
// The island as a solid for the water solver: how far every point around it is from
// the rock, below zero inside. Level by level the outline is drawn and the water is
// let in from outside. What it cannot reach is rock, hollow or not.
struct RockGrid {
    int n=0,ny=0;float step=.5f;                      // PatchL wide and deep, PatchH high, from the bottom of the sea
    float x=0,z=0;                                    // middle of it, seen from the island, along the axes of the sea
    std::vector<float> d;
    // The same as rockAt, on this side. Coordinates from the corner of the grid.
    float at(float X,float Y,float Z)const{
        auto put=[](float a,int m){return std::fmin(std::fmax(a,0.f),m-1.001f);};
        X=put(X/step-.5f,n);Y=put(Y/step-.5f,ny);Z=put(Z/step-.5f,n);
        const int i=int(X),j=int(Y),k=int(Z);X-=i;Y-=j;Z-=k;const float* q=&d[i+size_t(n)*(k+size_t(n)*j)];const size_t l=size_t(n)*n;
        auto flat=[&](const float* a){return (a[0]*(1-X)+a[1]*X)*(1-Z)+(a[n]*(1-X)+a[n+1]*X)*Z;};
        return flat(q)*(1-Y)+flat(q+l)*Y;
    }
};
// base: height of the island's origin in the sea. ax, az: how it lies in the sea. Below
// PatchFloor all is solid.
inline RockGrid rockGrid(const MeshModel& m,float base,float3 ax,float3 az){
    RockGrid o;const float s=o.step;const int N=o.n=int(PatchL/s),H=o.ny=int(PatchH/s);const size_t layer=size_t(N)*N;
    float lo[2]={1e9f,1e9f},hi[2]={-1e9f,-1e9f};
    auto turned=[&](float3 q){return make_float3(ax.x*q.x+az.x*q.z,q.y,ax.z*q.x+az.z*q.z);};
    auto corner=[&](const MeshTri& t,int k){return turned(make_float3(t.a.x+(k==1?t.e1.x:k==2?t.e2.x:0),t.a.y+(k==1?t.e1.y:k==2?t.e2.y:0),t.a.z+(k==1?t.e1.z:k==2?t.e2.z:0)));};
    for(const MeshTri& t:m.tris)for(int k=0;k<3;k++){const float3 p=corner(t,k);if(p.y+base>SeaDepth){lo[0]=std::fmin(lo[0],p.x);hi[0]=std::fmax(hi[0],p.x);lo[1]=std::fmin(lo[1],p.z);hi[1]=std::fmax(hi[1],p.z);}}
    o.x=.5f*(lo[0]+hi[0]);o.z=.5f*(lo[1]+hi[1]);
    std::vector<unsigned char> v(layer*H,0);
    const float fx=o.x-.5f*PatchL,fz=o.z-.5f*PatchL;
    for(size_t which=0;which<m.tris.size();which++){
        const MeshTri& t=m.tris[which];
        const float3 a=corner(t,0),b=corner(t,1),c=corner(t,2);
        const float y0=std::min({a.y,b.y,c.y})+base,y1=std::max({a.y,b.y,c.y})+base;if(y1<0||y0>PatchH)continue;
        // Blades of grass and weed are too thin to stop water. The hewn stones are small pieces all over, and all of them count.
        const float3 e1=make_float3(b.x-a.x,b.y-a.y,b.z-a.z),e2=make_float3(c.x-a.x,c.y-a.y,c.z-a.z);
        const float3 n=make_float3(e1.y*e2.z-e1.z*e2.y,e1.z*e2.x-e1.x*e2.z,e1.x*e2.y-e1.y*e2.x);
        auto len=[](float3 q){return std::sqrt(q.x*q.x+q.y*q.y+q.z*q.z);};
        const float3 e3=make_float3(c.x-b.x,c.y-b.y,c.z-b.z);const float most=std::max({len(e1),len(e2),len(e3)}),area=len(n);
        if(area/std::fmax(most,1e-6f)<.13f&&most<2.6f&&m.mats[t.mat].kind!=KindHewn)continue;
        const int q=std::max(1,int(std::ceil(most/(.42f*s))));
        for(int i=0;i<=q;i++)for(int j=0;j<=q-i;j++){
            const float u=float(i)/q,w=float(j)/q;
            const int X=int(std::floor((a.x+u*e1.x+w*e2.x-fx)/s)),Y=int(std::floor((a.y+u*e1.y+w*e2.y+base)/s)),Z=int(std::floor((a.z+u*e1.z+w*e2.z-fz)/s));
            if(X>=0&&Z>=0&&Y>=0&&X<N&&Z<N&&Y<H)v[X+N*size_t(Z)+layer*Y]=1;
        }
    }
    auto share=[](int n,auto f){std::atomic<int> next{0};auto work=[&]{for(int i;(i=next++)<n;)f(i);};std::vector<std::thread> t;for(unsigned k=1,m=std::max(1u,std::thread::hardware_concurrency());k<m;k++)t.emplace_back(work);work();for(auto& q:t)q.join();};
    share(H,[&](int k){
        unsigned char* a=&v[layer*k];
        if((k+.5f)*s<PatchFloor){std::fill(a,a+layer,(unsigned char)1);return;}
        auto grow=[&](std::vector<unsigned char>& q,int r,unsigned char what){
            for(int pass=0;pass<r;pass++){auto w=q;for(int j=1;j<N-1;j++)for(int i=1;i<N-1;i++){const size_t p=i+N*size_t(j);if(w[p]!=what&&(w[p-1]==what||w[p+1]==what||w[p-N]==what||w[p+N]==what))q[p]=what;}}
        };
        std::vector<unsigned char> wall(a,a+layer);grow(wall,2,1);                 // close small gaps
        std::vector<unsigned char> water(layer,0);std::vector<int> todo;
        auto wetten=[&](int p){if(!water[p]&&!wall[p]){water[p]=1;todo.push_back(p);}};
        for(int i=0;i<N;i++){wetten(i);wetten(i+N*(N-1));wetten(i*N);wetten(i*N+N-1);}
        while(!todo.empty()){const int p=todo.back(),x=p%N,z=p/N;todo.pop_back();if(x)wetten(p-1);if(x<N-1)wetten(p+1);if(z)wetten(p-N);if(z<N-1)wetten(p+N);}
        grow(water,2,1);                                                            // and give back what that took
        grow(water,1,1);grow(water,1,0);                                            // thin fins go
        for(size_t p=0;p<layer;p++)a[p]=!water[p];
    });
    // Exact distances, axis by axis, outside and inside.
    auto distances=[&](unsigned char to){
        std::vector<float> d(layer*H);for(size_t i=0;i<d.size();i++)d[i]=v[i]==to?0.f:1e12f;
        auto line=[](float* a,size_t step,int n,std::vector<float>& f,std::vector<float>& z,std::vector<int>& v){
            f.resize(n);z.resize(n+1);v.resize(n);for(int i=0;i<n;i++)f[i]=a[i*step];
            int k=0;v[0]=0;z[0]=-1e20f;z[1]=1e20f;
            for(int q=1;q<n;q++){float x;do{const int p=v[k];x=((f[q]+float(q)*q)-(f[p]+float(p)*p))/(2.f*(q-p));}while(x<=z[k]&&--k>=0);v[++k]=q;z[k]=x;z[k+1]=1e20f;}
            k=0;for(int q=0;q<n;q++){while(z[k+1]<q)k++;const float e=float(q-v[k]);a[q*step]=e*e+f[v[k]];}
        };
        share(H,[&](int k){std::vector<float> f,z;std::vector<int> v;for(int i=0;i<N;i++)line(&d[i+layer*k],N,N,f,z,v);for(int j=0;j<N;j++)line(&d[size_t(j)*N+layer*k],1,N,f,z,v);});
        share(N,[&](int j){std::vector<float> f,z;std::vector<int> v;for(int i=0;i<N;i++)line(&d[i+size_t(j)*N],layer,H,f,z,v);});
        return d;
    };
    const std::vector<float> out=distances(1),in=distances(0);
    o.d.resize(layer*H);
    for(size_t i=0;i<o.d.size();i++)o.d[i]=v[i]?-(std::sqrt(in[i])-.5f)*s:(std::sqrt(out[i])-.5f)*s;
    // Round the steps of the blocks.
    for(int pass=0;pass<2;pass++){
        std::vector<float> a=o.d;
        share(H,[&](int k){for(int j=1;j<N-1;j++)for(int i=1;i<N-1;i++){const size_t p=i+N*size_t(j)+layer*k,u=k<H-1?p+layer:p,l=k?p-layer:p;o.d[p]=.4f*a[p]+.1f*(a[p-1]+a[p+1]+a[p-N]+a[p+N]+a[u]+a[l]);}});
    }
    return o;
}
