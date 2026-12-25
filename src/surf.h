#pragma once
#include "mesh.h"
#include <algorithm>
#include <cmath>
#include <vector>
// Where the rock stands in the water, seen from above. Worked out once from the
// model of the island, in its own axes, so any other island works as well.
constexpr int ShoreN=512,ShoreBlock=32,ShoreRise=ShoreN/ShoreBlock;
constexpr float ShoreCell=.5f,ShoreWide=ShoreN*ShoreCell;
struct ShoreShape {
    float x=0,z=0;                                   // the corner of the map
    std::vector<float4> rock;                        // highest rock, distance to the shore (negative inside), way out to sea
    std::vector<int> wall;                           // water right beside the rock
};
// sea: height of the calm water in the axes of the model.
inline ShoreShape shoreShape(const MeshModel& m,float sea){
    constexpr int N=ShoreN;constexpr float s=ShoreCell;constexpr float Deep=-1e4f;
    ShoreShape o;
    // The middle of everything that stands out of the water.
    float lo[2]={1e9f,1e9f},hi[2]={-1e9f,-1e9f};
    for(const MeshTri& t:m.tris)for(int k=0;k<3;k++){
        const float x=t.a.x+(k==1?t.e1.x:k==2?t.e2.x:0),y=t.a.y+(k==1?t.e1.y:k==2?t.e2.y:0),z=t.a.z+(k==1?t.e1.z:k==2?t.e2.z:0);
        if(y>sea){lo[0]=std::fmin(lo[0],x);hi[0]=std::fmax(hi[0],x);lo[1]=std::fmin(lo[1],z);hi[1]=std::fmax(hi[1],z);}
    }
    o.x=.5f*(lo[0]+hi[0])-.5f*ShoreWide;o.z=.5f*(lo[1]+hi[1])-.5f*ShoreWide;
    std::vector<float> top(N*N,Deep);
    for(const MeshTri& t:m.tris){
        const float X[3]={(t.a.x-o.x)/s-.5f,(t.a.x+t.e1.x-o.x)/s-.5f,(t.a.x+t.e2.x-o.x)/s-.5f},Z[3]={(t.a.z-o.z)/s-.5f,(t.a.z+t.e1.z-o.z)/s-.5f,(t.a.z+t.e2.z-o.z)/s-.5f};
        const float area=(X[1]-X[0])*(Z[2]-Z[0])-(X[2]-X[0])*(Z[1]-Z[0]);if(std::fabs(area)<1e-9f)continue;
        const int x0=std::max(0,int(std::ceil(std::min({X[0],X[1],X[2]})))),x1=std::min(N-1,int(std::floor(std::max({X[0],X[1],X[2]})))),z0=std::max(0,int(std::ceil(std::min({Z[0],Z[1],Z[2]})))),z1=std::min(N-1,int(std::floor(std::max({Z[0],Z[1],Z[2]}))));
        for(int j=z0;j<=z1;j++)for(int i=x0;i<=x1;i++){
            const float b=((i-X[0])*(Z[2]-Z[0])-(X[2]-X[0])*(j-Z[0]))/area,c=((X[1]-X[0])*(j-Z[0])-(i-X[0])*(Z[1]-Z[0]))/area;
            if(b<-1e-4f||c<-1e-4f||b+c>1.0001f)continue;
            top[i+N*j]=std::fmax(top[i+N*j],t.a.y+b*t.e1.y+c*t.e2.y);
        }
    }
    // Rock counts as a wall if it stands 40 cm out of calm water. Specks do not count, holes are closed.
    std::vector<unsigned char> solid(N*N,0),next;
    for(int i=0;i<N*N;i++)solid[i]=top[i]>sea+1.6f;
    for(int pass=0;pass<2;pass++){
        next=solid;
        for(int j=1;j<N-1;j++)for(int i=1;i<N-1;i++){int c=0;for(int q=-1;q<=1;q++)for(int p=-1;p<=1;p++)c+=solid[i+p+N*(j+q)];next[i+N*j]=c>=5;}
        solid.swap(next);
    }
    // Exact distances, one axis after the other.
    auto distances=[&](bool inside){
        std::vector<float> d(N*N);for(int i=0;i<N*N;i++)d[i]=(solid[i]!=0)!=inside?0.f:1e12f;
        std::vector<float> f(N),z(N+1);std::vector<int> v(N);
        auto line=[&](float* a,int step){
            for(int i=0;i<N;i++)f[i]=a[i*step];
            int k=0;v[0]=0;z[0]=-1e20f;z[1]=1e20f;
            for(int q=1;q<N;q++){
                float x;do{const int p=v[k];x=((f[q]+float(q)*q)-(f[p]+float(p)*p))/(2.f*(q-p));}while(x<=z[k]&&--k>=0);
                v[++k]=q;z[k]=x;z[k+1]=1e20f;
            }
            k=0;for(int q=0;q<N;q++){while(z[k+1]<q)k++;const float e=float(q-v[k]);a[q*step]=e*e+f[v[k]];}
        };
        for(int i=0;i<N;i++)line(&d[i],N);
        for(int j=0;j<N;j++)line(&d[j*N],1);
        return d;
    };
    const std::vector<float> out=distances(false),in=distances(true);
    std::vector<float> d(N*N);
    for(int i=0;i<N*N;i++)d[i]=solid[i]?-(std::sqrt(in[i])-.5f)*s:(std::sqrt(out[i])-.5f)*s;
    // The way out to sea, from a smoother copy.
    std::vector<float> soft=d,t2(N*N);
    for(int pass=0;pass<6;pass++){
        for(int j=0;j<N;j++)for(int i=0;i<N;i++)t2[i+N*j]=.25f*(soft[std::max(i-1,0)+N*j]+2*soft[i+N*j]+soft[std::min(i+1,N-1)+N*j]);
        for(int j=0;j<N;j++)for(int i=0;i<N;i++)soft[i+N*j]=.25f*(t2[i+N*std::max(j-1,0)]+2*t2[i+N*j]+t2[i+N*std::min(j+1,N-1)]);
    }
    o.rock.resize(N*N);
    for(int j=0;j<N;j++)for(int i=0;i<N;i++){
        float gx=soft[std::min(i+1,N-1)+N*j]-soft[std::max(i-1,0)+N*j],gz=soft[i+N*std::min(j+1,N-1)]-soft[i+N*std::max(j-1,0)];const float l=std::sqrt(gx*gx+gz*gz);
        if(l>1e-6f){gx/=l;gz/=l;}else gx=gz=0;
        o.rock[i+N*j]=make_float4(top[i+N*j],d[i+N*j],gx,gz);
        if(!solid[i+N*j]&&d[i+N*j]<1.1f*s&&i>2&&j>2&&i<N-3&&j<N-3)o.wall.push_back(i+N*j);
    }
    return o;
}
