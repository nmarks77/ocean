// Two-level pressure solve on the wrapped grid. Included in sea.cu's anonymous
// namespace. Based on the Dam Break adaptive solver with every sideways
// neighbour taken across the seam instead of stopping at a wall.
struct Coarse {
    int nx,ny,nz,row,plane,span,tilesX,tilesY,tiles;
    float2* coeff;
    float* error;
    unsigned* detail;
};
Coarse coarseGrid(const Grid& g,float* memory){
    Coarse c{};
    c.nx=g.nx/2;c.ny=g.ny/2;c.nz=g.nz/2;
    c.row=c.nx/2+2;c.plane=c.row*(c.ny+2);c.span=c.plane*(c.nz+2);
    c.tilesX=(c.nx+7)/8;c.tilesY=(c.ny+1)/2;c.tiles=c.tilesX*c.tilesY*((c.nz+1)/2);
    c.coeff=reinterpret_cast<float2*>(memory);c.error=memory+4*c.span;
    c.detail=reinterpret_cast<unsigned*>(memory+6*c.span);
    return c;
}
size_t coarseFloats(const Grid& g){Coarse c=coarseGrid(g,nullptr);return size_t(6)*c.span+c.tiles+1;}
DEV int coarseIndex(const Coarse& c,int x,int y,int z){
    x=x<1?c.nx:x>c.nx?1:x;z=z<1?c.nz:z>c.nz?1:z;
    return ((x+1)>>1)+y*c.row+z*c.plane+((x+y+z)&1)*c.span;
}
// Opposite-colour neighbours of packed cell (x,y,z). half is the packed row length.
template<int parity> DEV float neighborSum(const float* p,int x,int y,int z,int half,int nz,int row,int plane,int span){
    const float* q=p+(1-parity)*span+y*row;
    int side=((y+z+parity)&1)?(x==1?half:x-1):(x==half?1:x+1);
    const float* m=q+z*plane;
    return m[x]+m[side]+m[x-row]+m[x+row]+q[x+(z==1?nz:z-1)*plane]+q[x+(z==nz?1:z+1)*plane];
}
__global__ void restrictResidual(Grid g,Coarse c,const float2* coeff,const float* p,const float4* base){
    const int lane=threadIdx.x&31;
    int tile=(blockIdx.x*blockDim.x+threadIdx.x)>>5;
    if(tile>=c.tiles)return;
    int tx=tile%c.tilesX,ty=tile/c.tilesX%c.tilesY,tz=tile/(c.tilesX*c.tilesY);
    int x=tx*8+(lane&7)+1,y=ty*2+((lane>>3)&1)+1,z=tz*2+(lane>>4)+1;
    bool detail=false;
    if(x<=c.nx&&y<=c.ny&&z<=c.nz){
        float residual=0.f;
        int wet=0;
        #pragma unroll
        for(int k=0;k<8;k++){
            int X=2*x-1+(k&1),Y=2*y-1+((k>>1)&1),Z=2*z-1+(k>>2);
            int i=packed(g,X,Y,Z);
            float2 a=coeff[i];
            if(a.y==0.f)continue;
            ++wet;
            float n=p[packed(g,X-1,Y,Z)]+p[packed(g,X+1,Y,Z)]+p[packed(g,X,Y-1,Z)]
                   +p[packed(g,X,Y+1,Z)]+p[packed(g,X,Y,Z-1)]+p[packed(g,X,Y,Z+1)];
            residual+=a.x+n-p[i]/a.y;
            float w=base[X+g.row*Y+g.plane*Z].w;
            detail|=fabsf(6.f*a.y-1.f)>1e-4f||w<6.f||w>10.f;
        }
        int diag=6-(y==1)-(y==c.ny);
        c.coeff[coarseIndex(c,x,y,z)]=wet==8?make_float2(.5f*residual,1.f/diag):make_float2(0.f,0.f);
        detail|=wet>0&&wet<8;
    }
    if(__any_sync(0xffffffffu,detail)&&lane==0){
        unsigned slot=atomicAdd(c.detail,1u);
        c.detail[1+slot]=(tx*8+1)|((ty*4+1)<<10)|((tz*4+1)<<20);
    }
}
template<int parity>
__global__ void coarseRelax(Coarse c){
    int x=blockIdx.x*blockDim.x+threadIdx.x+1,y=blockIdx.y*blockDim.y+threadIdx.y+1,z=blockIdx.z+1;
    if(x>c.nx/2||y>c.ny)return;
    int i=x+c.row*y+c.plane*z+parity*c.span;
    float2 a=c.coeff[i];
    if(a.y==0.f)return;
    float n=neighborSum<parity>(c.error,x,y,z,c.nx/2,c.nz,c.row,c.plane,c.span),v=c.error[i];
    c.error[i]=v+1.8f*((a.x+n)*a.y-v);
}
__global__ void prolongate(Grid g,Coarse c,const float2* coeff,float* p){
    int x=blockIdx.x*blockDim.x+threadIdx.x+1,y=blockIdx.y*blockDim.y+threadIdx.y+1,z=blockIdx.z+1;
    if(x>g.nx||y>g.ny)return;
    int i=packed(g,x,y,z);
    if(coeff[i].y==0.f)return;
    int X=(x+1)>>1,Y=min(c.ny,(y+1)>>1),Z=(z+1)>>1;
    int u=X+1-2*(x&1),v=min(c.ny,max(1,Y+1-2*(y&1))),w=Z+1-2*(z&1);
    float e=0.f;
    #pragma unroll
    for(int k=0;k<8;k++)
        e+=((k&1)?.25f:.75f)*((k&2)?.25f:.75f)*((k&4)?.25f:.75f)*c.error[coarseIndex(c,(k&1)?u:X,(k&2)?v:Y,(k&4)?w:Z)];
    p[i]+=.98f*e;
}
template<int parity,bool local>
__global__ void smoothPressure(Grid g,const float2* __restrict__ coeff,float* p,const unsigned* jobs,float omega){
    int x,y,z;
    if constexpr(local){
        if(unsigned(blockIdx.x)>=jobs[0])return;
        unsigned o=jobs[1+blockIdx.x];
        x=(o&1023)+threadIdx.x;y=((o>>10)&1023)+threadIdx.y;z=(o>>20)+threadIdx.z;
    }else{
        x=blockIdx.x*blockDim.x+threadIdx.x+1;y=blockIdx.y*blockDim.y+threadIdx.y+1;z=blockIdx.z+1;
    }
    if(x>g.nx/2||y>g.ny||z>g.nz)return;
    int i=x+g.halfRow*y+g.halfPlane*z+parity*g.colorSize;
    float2 a=coeff[i];
    if(a.y==0.f)return;
    float n=neighborSum<parity>(p,x,y,z,g.nx/2,g.nz,g.halfRow,g.halfPlane,g.colorSize),v=p[i];
    p[i]=v+omega*((n+a.x)*a.y-v);
}
void solvePressure(const Grid& g,const float4* base,const float2* coeff,float* p,float* memory,const HullBox* hull){
    Coarse c=coarseGrid(g,memory);
    const dim3 block(32,4,1),full((g.nx+31)/32,(g.rows+3)/4,g.nz),half((g.nx/2+31)/32,(g.rows+3)/4,g.nz);
    // The hull's own cells take part in every sweep, each colour in its turn.
    auto beside=[&](int parity,float omega){
        if(!hull)return;
        const int n=blocks(hull->n*hull->n*hull->n);
        if(parity)hullRelax<1><<<n,NT>>>(g,*hull,p,omega);else hullRelax<0><<<n,NT>>>(g,*hull,p,omega);
    };
    auto smooth=[&](int count,float omega){
        for(int k=0;k<count;++k){
            smoothPressure<0,false><<<half,block>>>(g,coeff,p,nullptr,omega);
            beside(0,omega);
            smoothPressure<1,false><<<half,block>>>(g,coeff,p,nullptr,omega);
            beside(1,omega);
        }
    };
    smooth(2,1.38f);
    check(cudaMemsetAsync(c.error,0,sizeof(float)*2*c.span+sizeof(unsigned)),"clear coarse error");
    restrictResidual<<<(c.tiles+3)/4,128>>>(g,c,coeff,p,base);
    const dim3 lower((c.nx/2+31)/32,(g.rows/2+3)/4,c.nz);
    for(int k=0;k<14;++k){
        coarseRelax<0><<<lower,block>>>(c);
        coarseRelax<1><<<lower,block>>>(c);
    }
    prolongate<<<full,block>>>(g,c,coeff,p);
    const dim3 fine(8,4,4);
    for(int k=0;k<3;++k){
        smoothPressure<0,true><<<c.tiles,fine>>>(g,coeff,p,c.detail,1.42f);
        beside(0,1.42f);
        smoothPressure<1,true><<<c.tiles,fine>>>(g,coeff,p,c.detail,1.42f);
        beside(1,1.42f);
    }
    smooth(3,1.60f);
    smooth(1,1.05f);
}
