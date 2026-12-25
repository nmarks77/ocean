// The join between the open sea and the fine zone. Included in sea.cu.
//
// The zone never moves its data. Its cells stand for the piece of sea nearest
// to the boat, and the seam where the tile wraps sits behind the edge of that
// piece. Along the edge the zone is drained and poured full from the sea, takes
// the sea's pressure, and is steered to the sea's flow. Further in it is free.
constexpr float RimPour=1.f,RimFollow=3.6f;
DEV float edgeOf(float dx,float dz){return .5f*ZoneL-fmaxf(fabsf(dx),fabsf(dz));}
// The same measure towards the floor, dx and dz from the middle of the zone.
DEV float floorOf(const Link& l,float dx,float y,float dz){return l.floor.map?(y-floorAt(l.floor,l.t.x+dx,l.t.z+dz))*FloorSteep:1000.f;}
DEV float zoneEdge(const Grid& g,float4 p){
    float dx=nearest(p.x-g.link.c.x,ZoneL),dz=nearest(p.z-g.link.c.z,ZoneL);
    return fminf(edgeOf(dx,dz),floorOf(g.link,dx,p.y,dz));
}
// The same place in the other water.
DEV float3 there(const Link& l,float dx,float y,float dz){return make_float3(around(l.c.x+dx+l.ox,l.L),y,around(l.c.z+dz+l.oz,l.L));}
DEV float2 otherFace(const Link& l,int k,float3 p){
    float x=p.x*l.cell+(k==0?1.f:.5f),y=fminf(fmaxf(p.y*l.cell+(k==1?1.f:.5f),0.f),l.ny+.999f),z=p.z*l.cell+(k==2?1.f:.5f);
    int ix=int(x),iy=int(y),iz=int(z);
    float fx=x-ix,fy=y-iy,fz=z-iz;
    const float2* q=l.pair+k*l.cells+ix+l.row*iy+l.plane*iz;
    float2 v=make_float2(0.f,0.f);
    #pragma unroll
    for(int j=0;j<8;j++){
        float w=((j&1)?fx:1-fx)*((j&2)?fy:1-fy)*((j&4)?fz:1-fz);
        float2 a=q[(j&1)+((j&2)?l.row:0)+((j&4)?l.plane:0)];
        v.x+=w*(a.x+a.y);v.y+=w;
    }
    return v;
}
DEV float otherFlow(const Link& l,int k,float3 p){return otherFace(l,k,p).x;}
DEV float otherFill(const Link& l,float3 p){
    int i=1+int(p.x*l.cell)+(1+int(fminf(fmaxf(p.y,0.f)*l.cell,l.ny-1.f)))*l.row+(1+int(p.z*l.cell))*l.plane;
    return l.base[i].w;
}
DEV float otherPressure(const Link& l,float3 p){
    float x=p.x*l.cell+.5f,y=p.y*l.cell+.5f,z=p.z*l.cell+.5f;
    int ix=int(x),iy=int(y),iz=int(z);
    float fx=x-ix,fy=y-iy,fz=z-iz,s=0.f;
    #pragma unroll
    for(int j=0;j<8;j++){
        int X=ix+(j&1),Y=iy+((j>>1)&1),Z=iz+(j>>2);
        Y=Y<1?1:Y>l.ny?l.ny:Y;X=X<1?l.nx:X>l.nx?1:X;Z=Z<1?l.nz:Z>l.nz?1:Z;
        s+=((j&1)?fx:1-fx)*((j&2)?fy:1-fy)*((j&4)?fz:1-fz)*l.pressure[((X+1)>>1)+l.halfRow*Y+l.halfPlane*Z+((X+Y+Z)&1)*l.colorSize];
    }
    return s;
}
// Water and foam of the drawn surface, both 0 to 1.
DEV float2 otherSurface(const Link& l,float3 p){
    float x=p.x*l.vr-.5f,y=fminf(fmaxf(p.y*l.vr-.5f,0.f),l.vy-1.001f),z=p.z*l.vr-.5f;
    int ix=int(floorf(x)),iy=int(y),iz=int(floorf(z));
    float a=x-ix,b=y-iy,c=z-iz;
    int X[2]={turn(ix,l.vx),turn(ix+1,l.vx)},Z[2]={turn(iz,l.vz),turn(iz+1,l.vz)};
    float2 r=make_float2(0.f,0.f);
    #pragma unroll
    for(int k=0;k<8;k++){
        float w=((k&1)?a:1-a)*((k&2)?b:1-b)*((k&4)?c:1-c);
        ushort2 q=l.volume[X[k&1]+l.vx*(iy+(k>>1&1))+l.vx*l.vy*Z[k>>2]];
        r.x+=w*q.x;r.y+=w*q.y;
    }
    return make_float2(r.x*(2.f/65535.f),r.y*(1.f/65535.f));
}
__global__ void zoneDrain(Grid g,float4* p,u32* spare,u32* count){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=g.n)return;
    float4 a=p[i];
    if(a.w>=0.f){
        // Every step replaces the water at the sides. On the floor only what sinks
        // below it goes, so that most markers keep their place in memory.
        const float dx=nearest(a.x-g.link.c.x,ZoneL),dz=nearest(a.z-g.link.c.z,ZoneL);
        // Water that came along from the open sea into the rock at the island goes, too.
        if(edgeOf(dx,dz)>=RimPour&&floorOf(g.link,dx,a.y,dz)>=0.f&&!(g.rock.d&&stoneAt(g,a.x,a.y,a.z)<-.3f))return;
        p[i].w=-1.f;
    }
    spare[atomicAdd(count,1u)]=u32(i);
}
template<class V> DEV void pourSite(const Grid& g,const float4* base,int x,int y,int z,bool all,float4* p,V* v,const u32* spare,u32* count,u32 limit){
    const int i=x+g.fx*(z+g.fz*y);
    // Every site keeps its own small offset, so that refilled water stands still.
    float4 a=make_float4((x+.5f+(rand01(3u*i)-.5f)*.3f)*g.unit,(y+.5f+(rand01(3u*i+1u)-.5f)*.3f)*g.unit,(z+.5f+(rand01(3u*i+2u)-.5f)*.3f)*g.unit,0.f);
    const Link& l=g.link;
    float dx=nearest(a.x-l.c.x,ZoneL),dz=nearest(a.z-l.c.z,ZoneL);
    const float up=floorOf(l,dx,a.y,dz);
    if(up<0.f)return;
    if(g.rock.d&&stoneAt(g,a.x,a.y,a.z)<.3f*g.unit)return;
    if(!all&&edgeOf(dx,dz)>=RimPour){
        // The floor: fill gaps in cells that lie fully above it. A full cell has 8.
        if(up>=RimPour)return;
        const int cy=int(a.y*g.cell);
        if(floorOf(l,dx,cy/g.cell,dz)<0.f)return;
        const float full=base[1+int(a.x*g.cell)+g.row*(1+cy)+g.plane*(1+int(a.z*g.cell))].w;
        if(rand01(u32(i)*7u+g.step*2654435761u)>=(6.6f-full)*.25f)return;
    }
    float3 o=there(l,dx,a.y,dz);
    float2 w=otherSurface(l,o);
    if(w.x<.46f)return;
    if(all&&g.hull.on){
        float3 h=make_float3(nearest(a.x-g.hull.c.x,g.L),a.y-g.hull.c.y,nearest(a.z-g.hull.c.z,g.L));
        if(hullmath::at(g.hull,h)<.2f*g.unit)return;
    }
    u32 slot=atomicAdd(count+1,1u),free=count[0];
    u32 j=slot<free?spare[slot]:u32(g.n)+slot-free;
    if(j>=limit)return;
    a.w=__saturatef(w.y/fmaxf(w.x,.3f));
    p[j]=inside(g,a);
    store(v,int(j),make_float4(otherFlow(l,0,o),otherFlow(l,1,o),otherFlow(l,2,o),rand01(i*31u+5u)));
}
template<class V>
__global__ void zonePour(Grid g,const float4* base,bool all,float4* p,V* v,const u32* spare,u32* count,u32 limit){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<g.fx*g.fy*g.fz)pourSite(g,base,i%g.fx,i/(g.fx*g.fz),i/g.fx%g.fz,all,p,v,spare,count,limit);
}
// Optimization: the same sites without a look at all the others. Part 0 is the
// strip where X wraps, part 1 the one where Z wraps, part 2 the floor between.
struct Rim {int wide,tall,deep;};
template<int part,class V>
__global__ void zonePourRim(Grid g,const float4* base,Rim r,float4* p,V* v,const u32* spare,u32* count,u32 limit){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    // First column of the strips: just inside the far edge of the zone.
    auto from=[&](float c){return int(floorf((c+.5f*ZoneL-RimPour)*g.scale))-1;};
    auto inStrip=[&](int a,float c){int q=(a-from(c))%g.fx;if(q<0)q+=g.fx;return q<r.wide;};
    auto strip=[&](int a,float c){int q=(from(c)+a)%g.fx;return q<0?q+g.fx:q;};
    if(part==0){
        if(i>=r.wide*g.fz*r.tall)return;
        pourSite(g,base,strip(i%r.wide,g.link.c.x),i/(r.wide*g.fz),i/r.wide%g.fz,false,p,v,spare,count,limit);
    }else if(part==1){
        if(i>=g.fx*r.wide*r.tall)return;
        const int x=i%g.fx;
        if(!inStrip(x,g.link.c.x))pourSite(g,base,x,i/(g.fx*r.wide),strip(i/g.fx%r.wide,g.link.c.z),false,p,v,spare,count,limit);
    }else{
        if(i>=g.fx*g.fz*r.deep)return;
        const int x=i%g.fx,z=i/g.fx%g.fz;
        if(inStrip(x,g.link.c.x)||inStrip(z,g.link.c.z))return;
        const Link& l=g.link;
        const float X=(x+.5f)*g.unit,Z=(z+.5f)*g.unit;
        const int y=int(floorf(floorAt(l.floor,l.c.x+nearest(X-l.c.x,ZoneL),l.c.z+nearest(Z-l.c.z,ZoneL))*g.scale))-1+i/(g.fx*g.fz);
        if(y>=0&&y<g.fy)pourSite(g,base,x,y,z,false,p,v,spare,count,limit);
    }
}
// The rim takes the sea's pressure and is left out of the solve.
__global__ void zonePressure(Grid g,const float4* base,float2* coeff,float* pressure){
    int x=blockIdx.x*blockDim.x+threadIdx.x+1,y=blockIdx.y*blockDim.y+threadIdx.y+1,z=blockIdx.z+1;
    if(x>g.nx||y>g.ny)return;
    const float h=1.f/g.cell;
    float X=(x-.5f)*h,Y=(y-.5f)*h,Z=(z-.5f)*h;
    const Link& l=g.link;
    float dx=nearest(X-l.c.x,ZoneL),dz=nearest(Z-l.c.z,ZoneL);
    const float up=floorOf(l,dx,Y,dz);
    if(fminf(edgeOf(dx,dz),up)>=.8f)return;
    int j=packed(g,x,y,z);
    coeff[j]=make_float2(0.f,0.f);
    pressure[j]=up<.8f||phi(base[x+g.row*y+g.plane*z])>0.f?otherPressure(l,there(l,dx,Y,dz))*l.ratio:0.f;
}
__global__ void zoneFollow(Grid g,const float4* base,float2* pair){
    int x=blockIdx.x*blockDim.x+threadIdx.x+1,y=blockIdx.y*blockDim.y+threadIdx.y+1,z=blockIdx.z+1;
    if(x>g.nx||y>g.ny)return;
    const float h=1.f/g.cell;
    float X=(x-.5f)*h,Y=(y-.5f)*h,Z=(z-.5f)*h;
    const Link& l=g.link;
    float dx=nearest(X-l.c.x,ZoneL),dz=nearest(Z-l.c.z,ZoneL),e=fminf(edgeOf(dx,dz),floorOf(l,dx,Y,dz));
    if(e>=RimFollow)return;
    float k=e<=RimPour?1.f:(RimFollow-e)/(RimFollow-RimPour);
    k=e<=RimPour?1.f:1.f-powf(1.f-.5f*k*k,96.f*g.dt);
    float3 o=there(l,dx,Y,dz);
    if(otherFill(l,o)<2.f)return;
    int i=x+g.row*y+g.plane*z;
    if(g.room&&g.room[i]<=0.f)return;
    float2 &a=pair[i],&b=pair[i+g.cells],&c=pair[i+2*g.cells];
    a.y+=k*(otherFlow(l,0,there(l,dx-.5f*h,Y,dz))-a.x-a.y);
    if(y>1)b.y+=k*(otherFlow(l,1,there(l,dx,Y-.5f*h,dz))-b.x-b.y);
    c.y+=k*(otherFlow(l,2,there(l,dx,Y,dz-.5f*h))-c.x-c.y);
}
// The sea takes over the fine zone's motion, so wakes and splashes travel on.
__global__ void zoneReturn(Grid g,Link l,const float4* base,float2* pair){
    int x=blockIdx.x*blockDim.x+threadIdx.x+1,y=blockIdx.y*blockDim.y+threadIdx.y+1,z=blockIdx.z+1;
    if(x>g.nx||y>g.ny)return;
    const float h=1.f/g.cell;
    float X=(x-.5f)*h,Y=(y-.5f)*h,Z=(z-.5f)*h;
    float dx=nearest(X-l.c.x,g.L),dz=nearest(Z-l.c.z,g.L),e=edgeOf(dx,dz);
    if(e>0.f)e=fminf(e,floorOf(l,dx,Y-.5f*h,dz));
    if(e<=RimFollow)return;
    int i=x+g.row*y+g.plane*z;
    if(base[i].w<2.f||otherFill(l,there(l,dx,Y,dz))<4.f)return;
    float k=.55f*__saturatef((e-RimFollow)*.4f);
    auto mean=[&](int c,float ax,float ay,float az){
        // Average over the coarse face, otherwise it would pick up single eddies.
        float s=0.f;
        #pragma unroll
        for(int q=0;q<4;q++){float u=((q&1)?.25f:-.25f)*h,w=((q&2)?.25f:-.25f)*h;s+=.25f*otherFlow(l,c,there(l,dx+ax+(c==0?0.f:u),Y+ay+(c==0?u:c==1?0.f:w),dz+az+(c==2?0.f:w)));}
        return s;
    };
    float2 &a=pair[i],&b=pair[i+g.cells],&c=pair[i+2*g.cells];
    a.y+=k*(mean(0,-.5f*h,0,0)-a.x-a.y);
    if(y>1)b.y+=k*(mean(1,0,-.5f*h,0)-b.x-b.y);
    c.y+=k*(mean(2,0,0,-.5f*h)-c.x-c.y);
}
// Shared speeds alone let the two surfaces drift apart. Where the sea stands
// higher than the fine zone it gets a gentle drain, where lower a gentle spring.
__global__ void zoneLevel(Grid g,Link l,const float4* base,float2* coeff){
    int x=blockIdx.x*blockDim.x+threadIdx.x+1,y=blockIdx.y*blockDim.y+threadIdx.y+1,z=blockIdx.z+1;
    if(x>g.nx||y>g.ny)return;
    int j=packed(g,x,y,z);
    if(coeff[j].y==0.f)return;
    const float h=1.f/g.cell;
    float dx=nearest((x-.5f)*h-l.c.x,g.L),dz=nearest((z-.5f)*h-l.c.z,g.L),e=edgeOf(dx,dz),Y=(y-.5f)*h;
    if(e>0.f)e=fminf(e,floorOf(l,dx,Y-1.5f*h,dz));
    if(e<=1.5f)return;
    float mine=0.f,want=0.f;
    // Two cells up and down is enough to see where the surface lies.
    #pragma unroll
    for(int k=-1;k<=1;k++){
        if(y+k<1||y+k>g.ny)continue;
        mine+=fminf(8.f,base[x+g.row*(y+k)+g.plane*z].w);
        #pragma unroll
        for(int q=0;q<8;q++)want+=.125f*fminf(8.f,otherFill(l,there(l,dx+((q&1)?.25f:-.25f)*h,Y+k*h+((q&2)?.25f:-.25f)*h,dz+((q&4)?.25f:-.25f)*h)));
    }
    coeff[j].x+=clip((mine-want)*.35f,-3.f,3.f)*__saturatef((e-1.5f)*.5f);
}
// Oar blades: hand their impulse to the water around them and feel how it moves.
struct BladeBox {int ox,oy,oz,n;float share[3];};
__global__ void stirBlade(Grid g,BladeBox b,int which,const float4* base,float2* pair,float* felt){
    int q=blockIdx.x*blockDim.x+threadIdx.x;
    if(q>=b.n*b.n*b.n)return;
    int x=q%b.n,y=b.oy+q/b.n%b.n,z=q/(b.n*b.n);
    if(y<1||y>g.ny)return;
    const OarBlade& o=g.blade[which];
    const float h=1.f/g.cell;
    float3 a=make_float3((b.ox+x-1)*h-o.at.x,(y-1)*h-o.at.y,(b.oz+z-1)*h-o.at.z);
    int X=(b.ox+x-1)%g.nx,Z=(b.oz+z-1)%g.nz;
    if(X<0)X+=g.nx;if(Z<0)Z+=g.nz;
    int i=1+X+g.row*y+g.plane*(1+Z);
    const bool wet=base[i].w>3.f;
    const float push[3]={o.impulse.x,o.impulse.y,o.impulse.z};
    float sum=0.f;
    for(int k=0;k<3;k++){
        float rx=a.x+(k==0?0.f:.5f*h),ry=a.y+(k==1?0.f:.5f*h),rz=a.z+(k==2?0.f:.5f*h);
        float w=1.f-(rx*rx+ry*ry+rz*rz)/(o.reach*o.reach);
        if(w<=0.f)continue;
        sum+=w;
        if(!wet)continue;
        float2& f=pair[i+k*g.cells];
        atomicAdd(felt+5*which+k,w*(f.x+f.y));
        atomicAdd(felt+5*which+3,w*(1.f/3.f));
        f.y+=push[k]*w*b.share[k];
    }
    atomicAdd(felt+5*which+4,sum*(1.f/3.f));
}
void stirWater(State& s,float2* pair){
    Grid& g=s.g;
    if(g.blade[0].reach<=0.f&&g.blade[1].reach<=0.f)return;
    if(!s.blade)alloc(s,s.blade,10,"oar blades");
    check(cudaMemsetAsync(s.blade,0,10*sizeof(float)),"clear oar blades");
    const float h=1.f/g.cell;
    for(int k=0;k<2;k++){
        const OarBlade& o=g.blade[k];
        if(o.reach<=0.f)continue;
        BladeBox b{};
        b.n=int(std::ceil(2.f*o.reach*g.cell))+2;
        auto low=[&](float c){return int(std::floor((c-o.reach)*g.cell))+1;};
        b.ox=low(o.at.x);b.oy=low(o.at.y);b.oz=low(o.at.z);
        double sum[3]={};
        for(int z=0;z<b.n;z++)for(int y=0;y<b.n;y++)for(int x=0;x<b.n;x++)for(int c=0;c<3;c++){
            float rx=(b.ox+x-1+(c==0?0.f:.5f))*h-o.at.x,ry=(b.oy+y-1+(c==1?0.f:.5f))*h-o.at.y,rz=(b.oz+z-1+(c==2?0.f:.5f))*h-o.at.z;
            sum[c]+=std::max(0.f,1.f-(rx*rx+ry*ry+rz*rz)/(o.reach*o.reach));
        }
        for(int c=0;c<3;c++)b.share[c]=float(1./std::max(1e-3,sum[c]*h*h*h));
        stirBlade<<<blocks(b.n*b.n*b.n),NT>>>(g,b,k,s.base,pair,s.blade);
    }
}
void readBlades(Sea& f,State& s){
    for(float& a:f.felt)a=0.f;
    if(!s.blade||(s.g.blade[0].reach<=0.f&&s.g.blade[1].reach<=0.f))return;
    check(cudaMemcpy(f.felt,s.blade,sizeof f.felt,cudaMemcpyDeviceToHost),"oar blades");
    for(int k=0;k<2;k++){float* a=f.felt+5*k;float w=a[3]>1e-4f?1.f/a[3]:0.f;for(int c=0;c<3;c++)a[c]*=w;a[3]=a[4]>1e-4f?a[3]/a[4]:0.f;}
}
