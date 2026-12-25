// The patch of real surf around the island. Included in sea.cu.
//
// It is the same solver as the sea, with rock in it. Cells whose middle lies in rock are
// walls. They hold no water and no pressure, and nothing flows through their faces.
// Around the outside the patch is drained and poured full from the sea, like the fine
// water around the boat, and echoes that run out are calmed before they get there.
// When the boat comes in, the patch carries it and feeds the fine water in the sea's place.
constexpr float PatchFollow=13.f,RimLeave=6.8f;     // sqrt(gravity / depth)
DEV float patchEdge(const Grid& g,float x,float z){return fminf(fminf(x,g.L-x),fminf(z,g.L-z));}
// The same place in the sea.
DEV float3 atSea(const Grid& g,float x,float y,float z){
    const Patch& q=g.patch;x-=.5f*g.L-q.x;z-=.5f*g.L-q.z;
    return make_float3(around(q.o.x+q.ax.x*x+q.az.x*z,g.link.L),y,around(q.o.z+q.ax.z*x+q.az.z*z,g.link.L));
}
// Flow of the sea there, seen from the island. k: which part of it.
DEV float seaFlow(const Grid& g,int k,float3 o){
    if(k==1)return otherFlow(g.link,1,o);
    const float3 a=k==0?g.patch.ax:g.patch.az;
    return a.x*(otherFlow(g.link,0,o)-g.patch.drift.x)+a.z*(otherFlow(g.link,2,o)-g.patch.drift.z);
}
__global__ void patchDrain(Grid g,float4* p,u32* spare,u32* count){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=g.n)return;
    const float4 a=p[i];
    if(a.w>=0.f){if(patchEdge(g,a.x,a.z)>=RimPour)return;p[i].w=-1.f;}
    spare[atomicAdd(count,1u)]=u32(i);
}
// side 0 to 3: only the strip along one side. Otherwise everywhere.
template<class V>
__global__ void patchPour(Grid g,int side,int wide,float4* p,V* v,const u32* spare,u32* count,u32 limit){
    const int id=blockIdx.x*blockDim.x+threadIdx.x;
    int x,y,z;
    if(side>3){if(id>=g.fx*g.fy*g.fz)return;x=id%g.fx;z=id/g.fx%g.fz;y=id/(g.fx*g.fz);}
    else{
        const int a=id%wide,b=id/wide%g.fx;y=id/(wide*g.fx);
        const int in=side&1?g.fx-1-a:a;
        if(side<2){x=in;z=b;}else{x=b;z=in;if(x<wide||x>=g.fx-wide)return;}      // the corners belong to the first two
    }
    if(y>=g.fy)return;
    const int i=x+g.fx*(z+g.fz*y);
    // Markers of the rim must reach right up to its edge, somewhere else every step. With a
    // gap there slow water never gets across, and a trench opens behind it.
    const u32 r=3u*i+(side>3?0u:g.step*2654435761u);const float loose=side>3?.3f:1.f;
    float4 a=make_float4((x+.5f+(rand01(r)-.5f)*loose)*g.unit,(y+.5f+(rand01(r+1u)-.5f)*loose)*g.unit,(z+.5f+(rand01(r+2u)-.5f)*loose)*g.unit,0.f);
    if(side<=3&&patchEdge(g,a.x,a.z)>=RimPour)return;
    if(rockAt(g.rock,a.x,a.y,a.z)<.3f*g.unit)return;
    const float3 o=atSea(g,a.x,a.y,a.z);
    const float2 w=otherSurface(g.link,o);
    if(w.x<.46f)return;
    const u32 slot=atomicAdd(count+1,1u),free=count[0],j=slot<free?spare[slot]:u32(g.n)+slot-free;
    if(j>=limit)return;
    a.w=__saturatef(w.y/fmaxf(w.x,.3f));
    p[j]=inside(g,a);
    store(v,int(j),make_float4(seaFlow(g,0,o),seaFlow(g,1,o),seaFlow(g,2,o),rand01(i*31u+5u)));
}
// How much of a cell, as the markers see it, is not rock. 0: the cell is a wall.
__global__ void rockRoom(Grid g,float* room){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=g.cells)return;
    const int x=i%g.row,y=i/g.row%(g.ny+2),z=i/g.plane;
    const float h=1.f/g.cell,X=(x-.5f)*h,Y=(y-.5f)*h,Z=(z-.5f)*h;
    if(rockAt(g.rock,X,Y,Z)<0.f){room[i]=0.f;return;}
    float open=0.f,all=0.f;
    for(int k=0;k<216;k++){
        const float a=(k%6-2.5f)*(1.f/3.f),b=(k/6%6-2.5f)*(1.f/3.f),c=(k/36-2.5f)*(1.f/3.f),w=(1.f-fabsf(a))*(1.f-fabsf(b))*(1.f-fabsf(c));
        all+=w;if(rockAt(g.rock,X+a*h,Y+b*h,Z+c*h)>.1f*g.unit)open+=w;
    }
    room[i]=fmaxf(.30f,open/all);
}
// The same for the fine zone, whose cells see other rock on every step. One look at the
// distance has to do: what a flat wall that far away would leave of the cell.
__global__ void stoneRoom(Grid g,float* room){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=g.cells)return;
    const int x=i%g.row,y=i/g.row%(g.ny+2),z=i/g.plane;
    const float h=1.f/g.cell,d=stoneAt(g,(x-.5f)*h,(y-.5f)*h,(z-.5f)*h);
    if(d<0.f){room[i]=0.f;return;}
    const float t=1.f-__saturatef((d-.1f*g.unit)*g.cell);
    room[i]=fmaxf(.30f,1.f-.5f*t*t);
}
__global__ void rockWeights(Grid g,float4* base){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=g.cells)return;
    const float r=g.room[i];
    if(r<1.f)base[i].w=r>0.f?base[i].w/r:0.f;
}
// Cells beside a wall: their equation without the faces that are shut.
__global__ void rockEquations(Grid g,const float4* b,float2* coeff){
    const int x=blockIdx.x*blockDim.x+threadIdx.x+1,y=blockIdx.y*blockDim.y+threadIdx.y+1,z=blockIdx.z+1;
    if(x>g.nx||y>g.ny)return;
    const int i=x+g.row*y+g.plane*z,j=packed(g,x,y,z);
    if(g.room[i]<=0.f||coeff[j].y==0.f)return;
    const int step[3]={1,g.row,g.plane};
    bool shut=false;
    #pragma unroll
    for(int k=0;k<3;k++)shut|=g.room[i-step[k]]<=0.f||g.room[i+step[k]]<=0.f;
    if(!shut)return;
    const float4 a=b[i];const float h=phi(a),speed[3]={a.x,a.y,a.z};
    float rhs=fmaxf(0.f,a.w-8.15f)*2.75f,diag=0.f;bool wet=true;
    #pragma unroll
    for(int k=0;k<3;k++){
        const float4 lo=b[i-step[k]],hi=b[i+step[k]];
        if(g.room[i-step[k]]>0.f&&(k!=1||y>1)){const float f=face(h,phi(lo));wet=wet&&f==1.f;diag+=f;rhs+=speed[k];}
        if(g.room[i+step[k]]>0.f&&(k!=1||y<g.ny)){const float f=face(h,phi(hi));wet=wet&&f==1.f;diag+=f;rhs-=k==0?hi.x:k==1?hi.y:hi.z;}
    }
    if(wet)rhs+=clip(a.w-7.85f,-1.3f,0.f)*.43f;
    coeff[j]=diag>0.f?make_float2(rhs,1.f/diag):make_float2(0.f,0.f);
}
// Shut faces stand still. Faces deep in the rock borrow the flow beside them, so that
// water slides along the stone instead of sticking to it.
__global__ void rockFaces(Grid g,float2* pair){
    const int x=blockIdx.x*blockDim.x+threadIdx.x+1,y=blockIdx.y*blockDim.y+threadIdx.y+1,z=blockIdx.z+1;
    if(x>g.nx||y>g.ny)return;
    const int i=x+g.row*y+g.plane*z,step[3]={1,g.row,g.plane};
    #pragma unroll
    for(int k=0;k<3;k++){
        const bool here=g.room[i]<=0.f,there=g.room[i-step[k]]<=0.f;
        if(!here&&!there)continue;
        float2* q=pair+k*size_t(g.cells);
        if(here!=there){q[i].y=-q[i].x;continue;}
        float2 s=make_float2(0.f,0.f);float n=0.f;
        #pragma unroll
        for(int a=0;a<3;a++){
            if(a==k)continue;
            #pragma unroll
            for(int e=-1;e<=1;e+=2){
                const int c=i+e*step[a];
                if(c-step[k]<0||c>=g.cells||g.room[c]<=0.f||g.room[c-step[k]]<=0.f)continue;
                s.x+=q[c].x;s.y+=q[c].y;n+=1.f;
            }
        }
        q[i]=n>0.f?make_float2(s.x/n,s.y/n):make_float2(0.f,0.f);
    }
}
__global__ void patchPressure(Grid g,const float4* base,float2* coeff,float* pressure){
    const int x=blockIdx.x*blockDim.x+threadIdx.x+1,y=blockIdx.y*blockDim.y+threadIdx.y+1,z=blockIdx.z+1;
    if(x>g.nx||y>g.ny)return;
    const float h=1.f/g.cell,X=(x-.5f)*h,Y=(y-.5f)*h,Z=(z-.5f)*h;
    if(patchEdge(g,X,Z)>=.8f)return;
    const int i=x+g.row*y+g.plane*z,j=packed(g,x,y,z);
    coeff[j]=make_float2(0.f,0.f);
    pressure[j]=phi(base[i])>0.f&&g.room[i]>0.f?otherPressure(g.link,atSea(g,X,Y,Z))*g.link.ratio:0.f;
}
// How much higher the patch stands than the sea, near the outside. Without this the
// patch would slowly run dry or flood, and echoes would bounce off its edge.
__global__ void patchLevels(Grid g,const float4* base,float* high){
    const int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=g.row*(g.nz+2))return;
    const int x=id%g.row,z=id/g.row;const float h=1.f/g.cell,X=(x-.5f)*h,Z=(z-.5f)*h;
    high[id]=0.f;
    if(x<1||z<1||x>g.nx||z>g.nz||patchEdge(g,X,Z)>PatchFollow+3.f)return;
    float sum=0.f;
    for(int y=1;y<=g.ny;y++){
        const float Y=(y-.5f)*h;
        if(Y<PatchFloor)continue;
        const int i=x+g.row*y+g.plane*z;
        if(g.room[i]<=0.f)return;                                   // stone in the way
        float want=0.f;
        for(int q=0;q<4;q++)want+=.25f*fminf(8.f,otherFill(g.link,atSea(g,X+((q&1)?.25f:-.25f)*h,Y+((q&2)?.25f:-.25f)*h,Z+((q==1||q==2)?.25f:-.25f)*h)));
        sum+=fminf(8.f,base[i].w)-want;
    }
    high[id]=sum*.125f*h;
}
DEV float patchOver(const Grid& g,const float* high,float X,float Z){
    const int x=1+int(X*g.cell),z=1+int(Z*g.cell),r=max(1,int(1.5f*g.cell+.5f));
    float sum=0.f,n=0.f;
    for(int b=-r;b<=r;b++)for(int a=-r;a<=r;a++){
        if(x+a<1||z+b<1||x+a>g.nx||z+b>g.nz)continue;
        sum+=high[x+a+g.row*(z+b)];n+=1.f;
    }
    return clip(sum/n,-3.f,3.f);
}
__global__ void patchEven(Grid g,const float* high,float* even){
    const int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=g.row*(g.nz+2))return;
    const int x=id%g.row,z=id/g.row;const float h=1.f/g.cell,X=(x-.5f)*h,Z=(z-.5f)*h;
    even[id]=x<1||z<1||x>g.nx||z>g.nz||patchEdge(g,X,Z)>PatchFollow+1.f?0.f:patchOver(g,high,X,Z);
}
__global__ void patchSteer(Grid g,const float4* base,const float* even,float2* pair){
    const int x=blockIdx.x*blockDim.x+threadIdx.x+1,y=blockIdx.y*blockDim.y+threadIdx.y+1,z=blockIdx.z+1;
    if(x>g.nx||y>g.ny)return;
    const float h=1.f/g.cell,X=(x-.5f)*h,Y=(y-.5f)*h,Z=(z-.5f)*h,e=patchEdge(g,X,Z);
    if(e>=PatchFollow)return;
    float k=e<=RimPour?1.f:(PatchFollow-e)/(PatchFollow-RimPour);
    k=e<=RimPour?1.f:1.f-powf(1.f-.5f*k*k,96.f*g.dt);
    if(k<1e-4f||otherFill(g.link,atSea(g,X,Y,Z))<2.f)return;
    const int i=x+g.row*y+g.plane*z;
    float2 &a=pair[i],&b=pair[i+g.cells],&c=pair[i+2*g.cells];
    // Water that stands too high leaves at the speed of a long wave, and too low lets it in.
    const float dx=PatchFollow-fminf(X,g.L-X),dz=PatchFollow-fminf(Z,g.L-Z),wx=fmaxf(dx,0.f),wz=fmaxf(dz,0.f);
    const float out=RimLeave*even[x+g.row*z]/sqrtf(fmaxf(1e-3f,wx*wx+wz*wz)),ox=X<.5f*g.L?-out*wx:out*wx,oz=Z<.5f*g.L?-out*wz:out*wz;
    a.y+=k*(seaFlow(g,0,atSea(g,X-.5f*h,Y,Z))+ox-a.x-a.y);
    if(y>1)b.y+=k*(seaFlow(g,1,atSea(g,X,Y-.5f*h,Z))-b.x-b.y);
    c.y+=k*(seaFlow(g,2,atSea(g,X,Y,Z-.5f*h))+oz-c.x-c.y);
}
