// Two-way coupling between the water and one floating hull. Included in sea.cu.
//
// Cells the hull cuts through get their own pressure equations. Each face knows
// how much of it is open water, and the closed part moves with the hull. The
// same pressures, summed over the closed parts, push the hull. Nothing else
// makes it float.
struct HullBox {int ox,oy,oz,n;float4* face;float2* eq;float* force;};  // face: open share of the low x,y,z faces and of the cell
constexpr int HullForce=8;
DEV bool boxCell(const HullBox& b,int& x,int& y,int& z){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=b.n*b.n*b.n)return false;
    x=i%b.n;y=i/b.n%b.n;z=i/(b.n*b.n);
    return true;
}
DEV int boxAt(const HullBox& b,int x,int y,int z){return x+b.n*(y+b.n*z);}
DEV int gridAt(const Grid& g,const HullBox& b,int x,int y,int z){
    x=(b.ox+x-1)%g.nx;if(x<0)x+=g.nx;z=(b.oz+z-1)%g.nz;if(z<0)z+=g.nz;
    return 1+x+g.row*(b.oy+y)+g.plane*(1+z);
}
DEV int packAt(const Grid& g,const HullBox& b,int x,int y,int z){
    x=(b.ox+x-1)%g.nx;if(x<0)x+=g.nx;z=(b.oz+z-1)%g.nz;if(z<0)z+=g.nz;
    return packed(g,1+x,b.oy+y,1+z);
}
// Offset from the hull's centre of mass. dx,dy,dz pick a face or the centre.
DEV float3 armAt(const Grid& g,const HullBox& b,float x,float y,float z){
    const float s=1.f/g.cell;
    return make_float3((b.ox+x-1.f)*s-g.hull.c.x,(b.oy+y-1.f)*s-g.hull.c.y,(b.oz+z-1.f)*s-g.hull.c.z);
}
DEV float openShare(float s){return s<.08f?0.f:s>.96f?1.f:s;}
__global__ void hullCut(Grid g,HullBox b,float4* base){
    int x,y,z;
    if(!boxCell(b,x,y,z))return;
    const Hull& h=g.hull;
    auto share=[&](float dx,float dy,float dz){return openShare(__saturatef(.5f+hullmath::at(h,armAt(g,b,x+dx,y+dy,z+dz))*g.cell));};
    float4 f=make_float4(share(0,.5f,.5f),share(.5f,0,.5f),share(.5f,.5f,0),share(.5f,.5f,.5f));
    b.face[boxAt(b,x,y,z)]=f;
    int Y=b.oy+y;
    if(Y<1||Y>g.ny||f.w==1.f)return;
    // Markers can only fill the open part of a cell.
    float4& a=base[gridAt(g,b,x,y,z)];
    a.w=f.w>=.3f?a.w/f.w:0.f;
}
// Nearly closed cells hold too few markers to tell, so ask the open neighbours.
__global__ void hullWet(Grid g,HullBox b,float4* base){
    int x,y,z;
    if(!boxCell(b,x,y,z)||x<1||y<1||z<1||x>b.n-2||y>b.n-2||z>b.n-2)return;
    int Y=b.oy+y;
    float4 f=b.face[boxAt(b,x,y,z)];
    if(Y<1||Y>g.ny||f.w>=.3f)return;
    const int d[6][3]={{-1,0,0},{1,0,0},{0,-1,0},{0,1,0},{0,0,-1},{0,0,1}};
    float w[6]={f.x,b.face[boxAt(b,x+1,y,z)].x,f.y,b.face[boxAt(b,x,y+1,z)].y,f.z,b.face[boxAt(b,x,y,z+1)].z},sum=0.f,mean=0.f;
    for(int k=0;k<6;k++){
        int i=x+d[k][0],j=y+d[k][1],l=z+d[k][2];
        if(w[k]<=0.f||b.oy+j<1||b.oy+j>g.ny||b.face[boxAt(b,i,j,l)].w<.3f)continue;
        sum+=w[k];mean+=w[k]*base[gridAt(g,b,i,j,l)].w;
    }
    base[gridAt(g,b,x,y,z)].w=sum>0.f?mean/sum:0.f;
}
__global__ void hullEquations(Grid g,HullBox b,const float4* base,float2* coeff){
    int x,y,z;
    if(!boxCell(b,x,y,z))return;
    int j=boxAt(b,x,y,z),Y=b.oy+y;
    b.eq[j]=make_float2(0.f,-1.f);                      // -1: an ordinary cell
    if(x<1||y<1||z<1||x>b.n-2||y>b.n-2||z>b.n-2||Y<1||Y>g.ny)return;
    float4 f=b.face[j];
    float hx=b.face[boxAt(b,x+1,y,z)].x,hy=b.face[boxAt(b,x,y+1,z)].y,hz=b.face[boxAt(b,x,y,z+1)].z;
    if(f.w==1.f&&f.x==1.f&&f.y==1.f&&f.z==1.f&&hx==1.f&&hy==1.f&&hz==1.f)return;
    int i=gridAt(g,b,x,y,z);
    float4 a=base[i],xp=base[i+1],yp=base[i+g.row],zp=base[i+g.plane];
    float h=phi(a);
    b.eq[j]=make_float2(0.f,0.f);
    coeff[packAt(g,b,x,y,z)]=make_float2(0.f,0.f);     // the ordinary sweeps leave it alone
    if(h<=0.f)return;
    if(Y==1)f.y=0.f;
    if(Y==g.ny)hy=0.f;
    // Rock beside the cell shuts the whole face, whatever the hull leaves open, and stands still.
    float sx=1.f,sy=1.f,sz=1.f,tx=1.f,ty=1.f,tz=1.f;
    if(g.room){
        auto still=[&](int at,float& open,float& moves){if(g.room[at]<=0.f)open=moves=0.f;};
        still(i-1,f.x,sx);still(i-g.row,f.y,sy);still(i-g.plane,f.z,sz);still(i+1,hx,tx);still(i+g.row,hy,ty);still(i+g.plane,hz,tz);
    }
    float diag=f.x*face(h,phi(base[i-1]))+hx*face(h,phi(xp))+f.z*face(h,phi(base[i-g.plane]))+hz*face(h,phi(zp));
    if(Y>1)diag+=f.y*face(h,phi(base[i-g.row]));
    if(Y<g.ny)diag+=hy*face(h,phi(yp));
    if(diag<.05f)return;
    const Hull& u=g.hull;
    auto solid=[&](float dx,float dy,float dz){return hullmath::speed(u,armAt(g,b,x+dx,y+dy,z+dz));};
    float rhs=f.x*a.x+(1.f-f.x)*sx*solid(0,.5f,.5f).x-hx*xp.x-(1.f-hx)*tx*solid(1,.5f,.5f).x
             +f.z*a.z+(1.f-f.z)*sz*solid(.5f,.5f,0).z-hz*zp.z-(1.f-hz)*tz*solid(.5f,.5f,1).z;
    if(Y>1)rhs+=f.y*a.y+(1.f-f.y)*sy*solid(.5f,0,.5f).y;
    if(Y<g.ny)rhs-=hy*yp.y+(1.f-hy)*ty*solid(.5f,1,.5f).y;
    rhs+=clip(a.w-8.6f,0.f,.8f)*2.f*f.w;
    b.eq[j]=make_float2(rhs,1.f/diag);
}
template<int parity>
__global__ void hullRelax(Grid g,HullBox b,float* p,float omega){
    int x,y,z;
    if(!boxCell(b,x,y,z)||((b.ox+x+b.oy+y+b.oz+z)&1)!=parity)return;
    int j=boxAt(b,x,y,z);
    float2 q=b.eq[j];
    if(q.y<=0.f)return;
    float4 f=b.face[j];
    float n=f.x*p[packAt(g,b,x-1,y,z)]+b.face[boxAt(b,x+1,y,z)].x*p[packAt(g,b,x+1,y,z)]
           +f.y*p[packAt(g,b,x,y-1,z)]+b.face[boxAt(b,x,y+1,z)].y*p[packAt(g,b,x,y+1,z)]
           +f.z*p[packAt(g,b,x,y,z-1)]+b.face[boxAt(b,x,y,z+1)].z*p[packAt(g,b,x,y,z+1)];
    float& v=p[packAt(g,b,x,y,z)];
    v+=omega*((n+q.x)*q.y-v);
}
// Impulse and turning impulse on the hull, and how much of it is wet.
__global__ void hullPush(Grid g,HullBox b,const float* p){
    int x,y,z;
    if(!boxCell(b,x,y,z)||x<1||y<1||z<1||x>b.n-2||y>b.n-2||z>b.n-2)return;
    int Y=b.oy+y;
    if(Y<1||Y>g.ny)return;
    float4 f=b.face[boxAt(b,x,y,z)];
    float here=p[packAt(g,b,x,y,z)];
    const float s=1.f/g.cell,vol=s*s*s;
    auto side=[&](float shut,float jump,float dx,float dy,float dz,int axis){
        if(shut<=0.f||jump==0.f)return;
        float k=shut*jump*vol;
        float3 r=armAt(g,b,x+dx,y+dy,z+dz),t=hullmath::cross(r,make_float3(axis==0?k:0.f,axis==1?k:0.f,axis==2?k:0.f));
        atomicAdd(b.force+axis,k);atomicAdd(b.force+3,t.x);atomicAdd(b.force+4,t.y);atomicAdd(b.force+5,t.z);
        atomicAdd(b.force+6,shut*s*s);
    };
    side(1.f-f.x,p[packAt(g,b,x-1,y,z)]-here,0,.5f,.5f,0);
    if(Y>1)side(1.f-f.y,p[packAt(g,b,x,y-1,z)]-here,.5f,0,.5f,1);
    side(1.f-f.z,p[packAt(g,b,x,y,z-1)]-here,.5f,.5f,0,2);
}
// Closed faces carry the hull's own velocity, so markers beside it are dragged along.
__global__ void hullFaces(Grid g,HullBox b,float2* pair){
    int x,y,z;
    if(!boxCell(b,x,y,z))return;
    int Y=b.oy+y;
    if(Y<1||Y>g.ny)return;
    float4 f=b.face[boxAt(b,x,y,z)];
    if(f.x>=.12f&&f.y>=.12f&&f.z>=.12f)return;
    int i=gridAt(g,b,x,y,z);
    auto set=[&](int k,float want){float2& a=pair[i+k*g.cells];a.y=want-a.x;};
    if(f.x<.12f)set(0,hullmath::speed(g.hull,armAt(g,b,x,y+.5f,z+.5f)).x);
    if(f.y<.12f&&Y>1)set(1,hullmath::speed(g.hull,armAt(g,b,x+.5f,y,z+.5f)).y);
    if(f.z<.12f)set(2,hullmath::speed(g.hull,armAt(g,b,x+.5f,y+.5f,z)).z);
}
