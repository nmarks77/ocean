// Surf, the cheap kind. Around the island runs a flat wave solver: the waves of the
// sea arrive, cannot enter the rock, and what is thrown back is added to them. That
// echo raises the water at the cliff and calms the lee side. How fast the water climbs
// makes foam, spray and wet rock. It only knows the height of the water, so nothing
// can curl over.
struct Shore {
    float x,z,base;                                  // corner of the map in the axes of the island, and how high its origin is
    const float4* rock;const int* wall;int walls;
    float* tide;float2 *echo[2];                     // the arriving waves; what comes back, now and a step ago
    float4 *flow[2],*coast[2];                       // speed, foam, level before; how high it is wet, film of water, force of the hit
    float4 *drop,*fly;int drops;                     // spray: place and size, speed and time left
    float dt,storm,power;float3 wind;unsigned seed;int real;
};
DEV float shoreRand(unsigned& h){h=hashi(h+0x9e3779b9u);return float(h>>8)*(1.f/16777216.f);}
constexpr float ShoreSpeed2=484.f,Gravity=39.2f;     // speed of waves some 20 m long, squared
__global__ void shoreTide(Field f,Shore q){
    const int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=ShoreN*ShoreN)return;
    const float x=q.x+(id%ShoreN+.5f)*ShoreCell,z=q.z+(id/ShoreN+.5f)*ShoreCell;
    const float X=f.surf.o.x+f.surf.ax.x*x+f.surf.az.x*z,Z=f.surf.o.z+f.surf.ax.z*x+f.surf.az.z*z;
    if(q.real){q.tide[id]=seaLevel(f,X,Z,.8f);return;}
    q.tide[id]=tideLevel(f,f.surf.o.x+f.surf.ax.x*x+f.surf.az.x*z,f.surf.o.z+f.surf.ax.z*x+f.surf.az.z*z,1.f);
}
__global__ void shoreEcho(Shore q,int from){
    const int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=ShoreN*ShoreN)return;
    const int x=id%ShoreN,z=id/ShoreN;
    const float2* a=q.echo[from];float2& out=q.echo[from^1][id];
    if(x<1||z<1||x>=ShoreN-1||z>=ShoreN-1){out=make_float2(0.f,0.f);return;}
    const int near[4]={id-1,id+1,id-ShoreN,id+ShoreN};
    const float here=a[id].x,tide=q.tide[id];
    if(q.rock[id].y<=0.f){
        // Carry the level on into the rock, so that it meets the stone without a step.
        float s=0.f;for(int k=0;k<4;k++)s+=q.tide[near[k]]+a[near[k]].x;
        const float r=s*.25f-tide;out=make_float2(r,r);return;
    }
    float lap=0.f,soft=0.f;
    for(int k=0;k<4;k++){
        if(q.rock[near[k]].y<=0.f)lap-=.88f*(q.tide[near[k]]-tide);          // some of it breaks and does not come back
        else{lap+=a[near[k]].x-here;soft+=a[near[k]].x-here;}
    }
    const float depth=fmaxf(1.2f,tide+here-q.base-q.rock[id].x);
    const float c=fminf(ShoreSpeed2,Gravity*depth);
    const int rim=min(min(x,z),min(ShoreN-1-x,ShoreN-1-z));
    const float lose=.22f+7.f*ramp(56.f,4.f,float(rim));
    float r=here+(here-a[id].y)*fmaxf(0.f,1.f-lose*q.dt)+c*q.dt*q.dt*(1.f/(ShoreCell*ShoreCell))*lap+.03f*soft;
    r*=1.f-.4f*lose*q.dt;
    // Very high ones fall over.
    const float most=8.f;r=r>0.f?most*r/(most+fmaxf(0.f,r-.5f*most)):fmaxf(r,-6.f);
    out=make_float2(r,here);
}
DEV float4 shoreSoft(const float4* a,float x,float z){
    x=fminf(fmaxf(x,0.f),ShoreN-1.001f);z=fminf(fmaxf(z,0.f),ShoreN-1.001f);
    const int i=int(x),j=int(z);x-=i;z-=j;const float4* q=a+i+ShoreN*j;
    return lerp4(lerp4(q[0],q[1],x),lerp4(q[ShoreN],q[ShoreN+1],x),z);
}
// Water that runs to and fro, and the foam it carries. dt: the whole step.
__global__ void shoreFlow(Shore q,int echo,int from,float dt){
    const int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=ShoreN*ShoreN)return;
    const int x=id%ShoreN,z=id/ShoreN;
    float4& out=q.flow[from^1][id];float4& coast=q.coast[from^1][id];
    const float2* e=q.echo[echo];const float4 *a=q.flow[from],*b=q.coast[from];
    const float level=q.tide[id]+e[id].x;
    if(x<1||z<1||x>=ShoreN-1||z>=ShoreN-1){out=make_float4(0.f,0.f,0.f,level);coast=make_float4(SeaDepth+1.f,0.f,0.f,0.f);return;}
    const float4 rock=q.rock[id];
    const int near[4]={id-1,id+1,id-ShoreN,id+ShoreN};
    if(rock.y<=0.f){
        float foam=0.f,wet=0.f,film=0.f;
        for(int k=0;k<4;k++){foam+=.25f*a[near[k]].z;wet=fmaxf(wet,b[near[k]].x);film=fmaxf(film,b[near[k]].y);}
        out=make_float4(0.f,0.f,foam*.99f,level);
        coast=rock.y<-16.f?make_float4(SeaDepth,0.f,0.f,0.f):make_float4(fmaxf(b[id].x-.16f*dt,wet-.03f),fmaxf(b[id].y*expf(-dt*.5f),film*.985f),0.f,0.f);
        return;
    }
    const float rate=a[id].w>0.f?fminf(30.f,fmaxf(-30.f,(level-a[id].w)/dt)):0.f;
    const float gx=(q.tide[id+1]+e[id+1].x-q.tide[id-1]-e[id-1].x)*(.5f/ShoreCell),gz=(q.tide[id+ShoreN]+e[id+ShoreN].x-q.tide[id-ShoreN]-e[id-ShoreN].x)*(.5f/ShoreCell);
    const float hold=expf(-.45f*dt);
    float u=a[id].x*hold-Gravity*gx*dt,w=a[id].y*hold-Gravity*gz*dt;
    // Nothing flows into the rock.
    if(rock.y<1.5f){const float in=u*rock.z+w*rock.w;if(in<0.f){u-=in*rock.z;w-=in*rock.w;}}
    const float v2=u*u+w*w;if(v2>196.f){const float k=14.f*rsqrtf(v2);u*=k;w*=k;}
    const float4 was=shoreSoft(a,x-u*dt*(1.f/ShoreCell),z-w*dt*(1.f/ShoreCell));
    float foam=was.z;
    foam=mixf(foam,.25f*(a[near[0]].z+a[near[1]].z+a[near[2]].z+a[near[3]].z),.05f);
    foam*=expf(-dt/(2.2f+6.f*__saturatef(1.f-foam)));
    const float close=ramp(34.f,4.f,rock.y),depth=level-rock.x-q.base,steep=sqrtf(gx*gx+gz*gz);
    const float hit=rock.y<2.2f?ramp(2.2f,11.f,rate):0.f;
    foam+=dt*(3.6f*hit+close*2.4f*fmaxf(0.f,steep-.36f)+(depth<6.f?.07f*(6.f-depth)*fminf(1.f,fabsf(rate)*.2f):0.f));
    out=make_float4(u,w,fminf(1.25f,foam),level);
    // Rock beside this water: soaked up to where it splashed, then it runs off and dries.
    coast=make_float4(fmaxf(b[id].x-.16f*dt,level+.4f+4.5f*hit),fmaxf(b[id].y*expf(-dt*.5f),hit),hit,rate);
}
// What the renderer looks up.
__global__ void shoreMap(Shore q,int echo,int from,float4* map,float2* wet){
    const int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=ShoreN*ShoreN)return;
    const int x=id%ShoreN,z=id/ShoreN,rim=min(min(x,z),min(ShoreN-1-x,ShoreN-1-z));
    const float k=q.power*ramp(3.f,40.f,float(rim));
    const float4 a=q.flow[from][id];
    map[id]=make_float4(q.echo[echo][id].x*k,a.z*k,q.tide[id]+q.echo[echo][id].x*k,0.f);
    wet[id]=make_float2(q.coast[from][id].x,q.coast[from][id].y*q.power);
}
// How much the water rises in each block and around it, for rays that want to skip it.
__global__ void shoreRise(const float4* map,float* rise){
    const int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=ShoreRise*ShoreRise)return;
    const int x=id%ShoreRise*ShoreBlock,z=id/ShoreRise*ShoreBlock;
    float most=0.f;
    for(int j=max(0,z-ShoreBlock);j<min(ShoreN,z+2*ShoreBlock);j++)for(int i=max(0,x-ShoreBlock);i<min(ShoreN,x+2*ShoreBlock);i++)most=fmaxf(most,map[i+ShoreN*j].x);
    rise[id]=most+.02f;
}
// Spray, in the axes of the island. Every drop that is free tries its luck at one place of the shore.
__global__ void shoreSpray(Shore q,int from,const float4* map,float dt){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=q.drops)return;
    float4 p=q.drop[i],v=q.fly[i];
    unsigned h=hashi(unsigned(i)*7919u^q.seed*104729u);
    if(v.w>0.f){
        const float light=1.f-p.w,slow=expf(-dt*(.25f+1.5f*light));
        v.x=q.wind.x+(v.x-q.wind.x)*slow;v.z=q.wind.z+(v.z-q.wind.z)*slow;v.y=v.y*slow-Gravity*(1.f-.45f*light)*dt;
        p.x+=v.x*dt;p.y+=v.y*dt;p.z+=v.z*dt;v.w-=dt;
        const float4 m=shoreSoft(map,(p.x-q.x)*(1.f/ShoreCell)-.5f,(p.z-q.z)*(1.f/ShoreCell)-.5f);
        if(v.y<0.f&&p.y<m.z-q.base-.3f)v.w=0.f;
    }else if(q.walls){
        const int id=q.wall[min(q.walls-1,int(shoreRand(h)*q.walls))];
        const float4 c=q.coast[from][id];
        if(shoreRand(h)<c.z*c.z*1.2f*q.power){
            const float4 rock=q.rock[id];
            const float a=shoreRand(h),b=shoreRand(h),force=fminf(20.f,c.w),out=.8f+7.f*shoreRand(h)*a,side=(shoreRand(h)-.5f)*9.f;
            p.w=.15f+.85f*shoreRand(h)*shoreRand(h);
            const float up=force*(.45f+1.55f*b*b)+2.5f;
            v=make_float4(rock.z*out-rock.w*side,up,rock.w*out+rock.z*side,1.2f+(2.f+1.6f*(1.f-p.w))*shoreRand(h));
            p.x=q.x+(id%ShoreN+.5f+rock.z)*ShoreCell+(shoreRand(h)-.5f)*1.4f;p.z=q.z+(id/ShoreN+.5f+rock.w)*ShoreCell+(shoreRand(h)-.5f)*1.4f;
            p.y=map[id].z-q.base+v.y*dt*shoreRand(h);
        }
    }
    q.drop[i]=p;q.fly[i]=v;
}
// How hard the cheap surf hits, in 16 directions around the island: x how hard, times where in y, z.
__global__ void hearShore(Shore q,int from,float4* out){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=q.walls)return;
    const int id=q.wall[i];const float4 c=q.coast[from][id];
    const float p=c.z*c.z*fminf(20.f,c.w);
    if(!(p>.01f))return;
    const float x=q.x+(id%ShoreN+.5f)*ShoreCell,z=q.z+(id/ShoreN+.5f)*ShoreCell;
    const int k=int(floorf((atan2f(z,x)*(1.f/6.2831853f)+1.f)*16.f))&15;
    atomicAdd(&out[k].x,p);atomicAdd(&out[k].y,p*x);atomicAdd(&out[k].z,p*z);
}
// Drawn once, as soft points that spread while they fly.
// boat: middle of the fine water in the patch, y is zero if there is none.
__global__ void splatShore(Shot s,Shore q,float3 o,float3 ax,float3 az,float3 boat,const float4* image,unsigned* sum){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=q.drops)return;
    const float4 v=q.fly[i],p=q.drop[i];
    if(v.w<=0.f)return;
    // Spray of the real surf counts from the corner of its patch and from the bottom of the sea.
    const float px=p.x+(q.real?q.x:0.f),pz=p.z+(q.real?q.z:0.f);
    const float3 a=make_float3(o.x+ax.x*px+az.x*pz-s.eye.x,(q.real?0.f:o.y)+p.y-s.eye.y,o.z+ax.z*px+az.z*pz-s.eye.z);
    const float z=dot3(a,s.fwd);
    if(z<.6f||z>900.f)return;
    const float age=fmaxf(0.f,3.2f-v.w)*.75f,k=s.focus/z,x=.5f*s.w+dot3(a,s.right)*k,y=.5f*s.h-dot3(a,s.up)*k;
    // Drops of the real surf are as small as those of the open sea. Where
    // water is thrown they are larger, and every other one is drawn as a puff of mist. The
    // wind carries every drop along, so only height and upward speed tell the two apart.
    const bool mist=q.real&&i%2==0;
    const float thrown=fmaxf(ramp(SeaDepth+3.f,SeaDepth+9.f,p.y),ramp(45.f,120.f,v.y));
    float r=(!q.real?.14f+.24f*p.w+.62f*age*(1.f-p.w):mist?.25f+.70f*p.w:(.013f+.036f*p.w*p.w*p.w)*(1.f+2.2f*thrown))*k;
    if(x<-20.f||y<-20.f||x>s.w+20.f||y>s.h+20.f)return;
    // The fine water around the boat throws its own, and only that knows the planks.
    const float free=boat.y>0.f?1.f-ramp(1.2f,3.4f,.5f*ZoneL-fmaxf(fabsf(a.x+s.eye.x-boat.x),fabsf(a.z+s.eye.z-boat.z))):1.f;
    if(free<=0.f)return;
    const float dist=sqrtf(dot3(a,a));
    float alpha=free*(q.real?q.power*__saturatef(v.w*3.f)*(mist?.16f*thrown:1.f):__saturatef(v.w*1.6f)*(.60f-.46f*__saturatef(age*.5f)*(1.f-p.w)))*airClear(s,s.eye.y,a.y/dist,dist);
    if(r<.8f){alpha*=1.6f*r*r;r=.8f;}else if(r>14.f){alpha*=14.f/r;r=14.f;}
    const int x0=int(floorf(x-r)),x1=int(floorf(x+r)),y0=int(floorf(y-r)),y1=int(floorf(y+r));
    for(int Y=max(0,y0);Y<=min(s.h-1,y1);Y++)for(int X=max(0,x0);X<=min(s.w-1,x1);X++){
        if(image[X+Y*s.w].w<dist-1.f)continue;
        const float dx=X+.5f-x,dy=Y+.5f-y,w=__saturatef(1.f-(dx*dx+dy*dy)/(r*r+.35f));
        const unsigned u=__float2uint_rn(alpha*w*w*620.f);
        if(u)atomicAdd(sum+X+Y*s.w,u);
    }
}
