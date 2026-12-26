// Clouds and sea fog, both optional.
// The clouds are a real layer of vapour between about 600 and 2200 m, walked by
// rays that also look towards the sun or moon. They are painted into a map of the
// whole sky, a sixteenth of it per picture. Every ray that leaves the sea reads
// that map, so the water mirrors the same clouds and is lit by them.
constexpr int ShapeN=128,DetailN=32;
#ifdef SEA_CPU
#ifndef DomeWide
#define DomeWide 1536
#endif
constexpr int DomeW=DomeWide,DomeH=DomeWide/8;
typedef const unsigned char* Noise3;
DEV float swirl(Noise3 v,int n,float x,float y,float z){
    x=x*n-.5f;y=y*n-.5f;z=z*n-.5f;
    const int i=int(floorf(x)),j=int(floorf(y)),k=int(floorf(z)),m=n-1;x-=i;y-=j;z-=k;
    float r=0.f;
    for(int q=0;q<8;q++)r+=((q&1)?x:1-x)*((q&2)?y:1-y)*((q&4)?z:1-z)*v[((i+(q&1))&m)+n*(((j+(q>>1&1))&m)+n*((k+(q>>2))&m))];
    return r*(1.f/255.f);
}
#else
constexpr int DomeW=6144,DomeH=768;
typedef cudaTextureObject_t Noise3;
DEV float swirl(Noise3 v,int,float x,float y,float z){return tex3D<float>(v,x,y,z);}
#endif
constexpr int SoftW=96,SoftH=12;
struct Air {
    const float4 *dome,*soft;                        // the sky map, sharp and blurred
    Noise3 shape,detail;
    bool clouds;
    float mist;                                      // sea fog, 0 none
    float rain;                                      // 0 none, 2 downpour
    float3 sweep;                                    // how far the wind has carried the rain, units
    float lean,gale;                                 // slant of the rain, strength of the wind 0 to 1
    bool veil;                                       // any fog or rain in the air
    float3 level;                                    // brightness the map is stored in units of
    float3 key,keyDir,high,low;                      // light of sun or moon, sky above the clouds, haze
    float part;                                      // clouds thin out in front of the moon, more or less over time
    float3 rayDir;                                   // the way that light takes through the clouds, never too flat
    float cover,thick,drift;                         // share of closed sky, density, seconds of wind
    float soften;                                    // how fast distant clouds fade into the haze, metres
};
DEV float remap(float x,float a,float b){return __saturatef((x-a)/(b-a));}
DEV int hash3(int x,int y,int z){return int(hashi(unsigned(x)*73856093u^unsigned(y)*19349663u^unsigned(z)*83492791u));}
// Repeating noise: distance to the nearest of one random point per cell, inverted.
DEV float cells(float x,float y,float z,int n){
    x*=n;y*=n;z*=n;
    const int i=int(floorf(x)),j=int(floorf(y)),k=int(floorf(z));
    float best=9.f;
    for(int c=0;c<27;c++){
        const int a=i+c%3-1,b=j+c/3%3-1,e=k+c/9-1;
        const unsigned h=unsigned(hash3(wrap(a,n)+n*7,wrap(b,n),wrap(e,n)));
        const float dx=a+(h&1023u)*(1.f/1023.f)-x,dy=b+(h>>10&1023u)*(1.f/1023.f)-y,dz=e+(h>>20&1023u)*(1.f/1023.f)-z;
        best=fminf(best,dx*dx+dy*dy+dz*dz);
    }
    return 1.f-fminf(1.f,sqrtf(best));
}
DEV float gradient(int x,int y,int z,int n,float a,float b,float c){
    const int h=hash3(wrap(x,n)+n*31,wrap(y,n),wrap(z,n))&15;
    const float u=h<8?a:b,v=h<4?b:h==12||h==14?a:c;
    return ((h&1)?-u:u)+((h&2)?-v:v);
}
DEV float billow(float x,float y,float z,int n){
    x*=n;y*=n;z*=n;
    const int i=int(floorf(x)),j=int(floorf(y)),k=int(floorf(z));x-=i;y-=j;z-=k;
    auto f=[](float t){return t*t*t*(t*(t*6.f-15.f)+10.f);};
    const float u=f(x),v=f(y),w=f(z);
    float r=0.f;
    for(int q=0;q<8;q++){
        const int a=q&1,b=q>>1&1,c=q>>2;
        r+=(a?u:1-u)*(b?v:1-v)*(c?w:1-w)*gradient(i+a,j+b,k+c,n,x-a,y-b,z-c);
    }
    return r;
}
__global__ void growShape(unsigned char* out){
    const int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y,z=blockIdx.z;
    const float a=(x+.5f)/ShapeN,b=(y+.5f)/ShapeN,c=(z+.5f)/ShapeN;
    float p=0.f,s=.5f;
    for(int n=4;n<=64;n*=2){p+=s*billow(a,b,c,n);s*=.5f;}
    p=__saturatef(.5f+.75f*p);
    const float w=.625f*cells(a,b,c,6)+.25f*cells(a,b,c,12)+.125f*cells(a,b,c,24);
    out[x+ShapeN*(y+ShapeN*z)]=(unsigned char)__float2int_rn(255.f*__saturatef(mixf(p,1.f,w*.85f)*1.25f-.22f));
}
__global__ void growDetail(unsigned char* out){
    const int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y,z=blockIdx.z;
    const float a=(x+.5f)/DetailN,b=(y+.5f)/DetailN,c=(z+.5f)/DetailN;
    out[x+DetailN*(y+DetailN*z)]=(unsigned char)__float2int_rn(255.f*__saturatef(.625f*cells(a,b,c,4)+.25f*cells(a,b,c,8)+.125f*cells(a,b,c,16)));
}
constexpr float Middle=.66f;                       // of the shape noise
constexpr float CloudLow=620.f,CloudHigh=2300.f,EarthR=6371000.f;
// Vapour at a place, in metres. h: height within the layer, 0 to 1.
DEV float vapour(const Air& s,float x,float z,float h,int fine,float thin=0.f){
    if(h<=0.f||h>=1.f)return 0.f;
    x+=s.drift*7.f;z+=s.drift*2.5f;
    const float y=h*(CloudHigh-CloudLow);
    // Where clouds gather, and how tall they grow there.
    const float wide=swirl(s.shape,ShapeN,x*(1.f/31000.f),.37f,z*(1.f/31000.f)),local=swirl(s.shape,ShapeN,x*(1.f/11000.f)+.3f,.81f,z*(1.f/11000.f));
    const float gather=__saturatef(s.cover-thin+2.6f*(wide-Middle)+1.5f*(local-Middle));
    // Bases hang at different heights, tops grow with the gathering.
    const float form=ramp(0.f,.10f,h)*ramp(1.f,.25f,h);
    const float lean=h*500.f;                        // the wind is stronger above
    const float base=swirl(s.shape,ShapeN,(x+lean)*(1.f/3000.f),y*(1.f/2600.f),z*(1.f/3000.f));
    // The place is inside a cloud where the noise beats a threshold that falls with cover.
    float d=(base-Middle)*3.2f+gather*1.55f-1.15f+.55f*form-.55f*h;
    if(d<=0.f)return 0.f;
    d=fminf(1.f,d)*form;
    if(fine){
        const float q=swirl(s.detail,DetailN,(x+lean)*(1.f/640.f),y*(1.f/640.f)-s.drift*.004f,z*(1.f/640.f));
        d=remap(d,(h<.2f?mixf(1.f-q,q,h*5.f):q)*.55f*(1.f-d),1.f);
        if(fine>1&&d>0.f){const float w=swirl(s.detail,DetailN,z*(1.f/190.f),(x+lean)*(1.f/190.f),y*(1.f/190.f)-s.drift*.012f);d=remap(d,w*.38f*(1.f-d),1.f);}
    }
    return __saturatef(d*1.6f);
}
DEV float lobe(float c,float g){const float a=1.f+g*g-2.f*g*c;return (1.f-g*g)/(12.566371f*a*sqrtf(a));}
// Colour of the open sky beyond the clouds.
DEV float3 beyond(const Air& s,float3 d){
    const float y=fmaxf(0.f,d.y),c=__saturatef(dot3(d,s.keyDir));
    const float c2=c*c,c8=c2*c2*c2*c2;
    return mix(s.low,s.high,ramp(0.f,.42f,y))+s.key*(.012f*c2+.035f*c8+.10f*c8*c8*c8*c8);
}
DEV float reach(float up,float height){            // distance to a height above a round earth
    const float b=EarthR*up,q=(2.f*EarthR+height)*height;
    return q/(b+sqrtf(b*b+q));
}
// One look into the sky. jitter moves the samples between pictures.
// w is how much of the sky behind stays visible.
DEV float4 cloudSky(const Air& s,float3 d,float jitter){
    const float3 back=beyond(s,d);
    const float up=fmaxf(d.y,0.f),t0=reach(up,CloudLow),t1=fminf(reach(up,CloudHigh),t0+26000.f);
    const float veil=expf(-t0/s.soften);
    if(veil<.004f)return make_float4(back.x,back.y,back.z,0.f);
    const float c=dot3(d,s.keyDir),thin=s.part>0.f?s.part*expf(-(2.f-2.f*c)*(1.f/.050f)):0.f;
    // Light that scattered often forgets its direction and gets farther.
    const float p0=mixf(lobe(c,.78f),lobe(c,-.18f),.38f),p1=mixf(lobe(c,.40f),lobe(c,-.09f),.4f),p2=lobe(c,.12f);
    float3 sum=make_float3(0.f,0.f,0.f);
    float through=1.f,reached=0.f,weight=0.f;
    float dt=0.f;
    for(float begin=t0;begin<t1&&through>.01f;begin+=dt){
        dt=fmaxf(28.f,begin*.0125f);                 // a step looks equally long at any distance
        const float t=begin+jitter*dt;
        const float alt=t*up+t*t*(1.f-up*up)/(2.f*EarthR),h=(alt-CloudLow)/(CloudHigh-CloudLow);
        const float v=vapour(s,d.x*t,d.z*t,h,t<7000.f?2:t<30000.f?1:0,thin);
        if(v<=0.f)continue;
        const float sigma=v*s.thick;
        float depth=0.f,last=0.f,far=45.f;
        for(int k=0;k<6;k++){
            const float at=.5f*(last+far),hh=h+at*s.rayDir.y/(CloudHigh-CloudLow);
            if(hh>=1.f)break;
            depth+=vapour(s,d.x*t+s.rayDir.x*at,d.z*t+s.rayDir.z*at,hh,k<3?1:0,thin)*(far-last);
            last=far;far*=2.1f;
        }
        depth*=s.thick;
        const float light=p0*expf(-depth)+p1*.62f*expf(-.32f*depth)+p2*.42f*expf(-.085f*depth);
        const float edge=1.f-.55f*expf(-sigma*90.f);      // thin rims are a little darker inside
        const float3 sky=mix(s.low*.40f,s.high,h*h*(1.6f-.6f*h))*(.34f+.66f*expf(-v*2.2f));
        const float3 glow=s.key*(light*edge*12.f)+sky;
        const float pass=expf(-sigma*dt),part=through*(1.f-pass);
        sum=sum+glow*part;reached+=t*part;weight+=part;
        through*=pass;
    }
    if(weight<=0.f)return make_float4(back.x,back.y,back.z,1.f);
    // Distant clouds fade into the haze.
    const float clear=expf(-(reached/weight)/s.soften);
    const float3 all=back*through+mix(back*(1.f-through),sum,clear);
    return make_float4(all.x,all.y,all.z,through);
}
// The map: all directions across, height above the horizon up, finest at the horizon.
DEV float3 domeRay(int w,int h,float x,float y){
    const float a=6.2831853f*x/w,v=y/h,e=1.5707963f*v*v;
    return make_float3(cosf(a)*cosf(e),sinf(e),sinf(a)*cosf(e));
}
DEV float4 domeRead(const float4* map,int w,int h,float3 d){
    float x=(atan2f(d.z,d.x)*(1.f/6.2831853f)+1.f)*w-.5f;
    float y=fminf(h-1.001f,fmaxf(0.f,sqrtf(asinf(fminf(1.f,fmaxf(0.f,d.y)))*(1.f/1.5707963f))*h-.5f));
    const int i=int(x),j=int(y);x-=i;y-=j;
    const float4 a=map[i%w+j*w],b=map[(i+1)%w+j*w],c=map[i%w+(j+1)*w],e=map[(i+1)%w+(j+1)*w];
    return make_float4(mixf(mixf(a.x,b.x,x),mixf(c.x,e.x,x),y),mixf(mixf(a.y,b.y,x),mixf(c.y,e.y,x),y),mixf(mixf(a.z,b.z,x),mixf(c.z,e.z,x),y),mixf(mixf(a.w,b.w,x),mixf(c.w,e.w,x),y));
}
__global__ void paintDome(Air s,float4* dome,int turn,int parts,float keep,unsigned seed){
    // parts 16: one pixel of every 4 x 4 per picture. parts 1: all of them.
    const int wide=parts==16?4:1,i=blockIdx.x*blockDim.x+threadIdx.x,j=blockIdx.y*blockDim.y+threadIdx.y;
    int x=i,y=j;
    if(wide==4){const int o=(turn*5)&15;x=i*4+((o&1)<<1|(o>>2&1));y=j*4+((o>>1&1)<<1|(o>>3&1));}
    if(x>=DomeW||y>=DomeH)return;
    const int id=x+y*DomeW;
    const float4 c=cloudSky(s,domeRay(DomeW,DomeH,x+.5f,y+.5f),float(hashi(unsigned(id)*9781u^seed*6271u)>>8)*(1.f/16777216.f));
    const float3 e=s.level;
    const float4 o=dome[id];
    dome[id]=make_float4(mixf(c.x/e.x,o.x,keep),mixf(c.y/e.y,o.y,keep),mixf(c.z/e.z,o.z,keep),mixf(c.w,o.w,keep));
}
__global__ void softenDome(const float4* dome,float4* out){
    const int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y,nx=DomeW/SoftW,ny=DomeH/SoftH;
    if(x>=SoftW||y>=SoftH)return;
    float3 a=make_float3(0.f,0.f,0.f);float open=0.f;int n=0;
    for(int j=0;j<ny;j+=4)for(int i=0;i<nx;i+=4){const float4 q=dome[x*nx+i+(j&4?2:0)+(y*ny+j)*DomeW];a=a+make_float3(q.x,q.y,q.z);open+=q.w;n++;}
    a=a*(1.f/n);
    out[x+y*SoftW]=make_float4(a.x,a.y,a.z,open/n);
}
// Behind the blurred map: the light of the whole sky on a level surface, then a
// ring of haze. Haze gathers light from a wide part of the sky, so single clouds
// must not show in it.
__global__ void sumDome(Air s,const float4* dome,float4* soft){
    const int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>SoftW)return;
    if(id){
        float3 a=make_float3(0.f,0.f,0.f);float w=0.f;
        for(int k=-SoftW/4;k<=SoftW/4;k++){
            const float g=cosf(k*(6.2831853f/SoftW)),q=g*g;
            for(int y=0;y<4;y++){const float4 c=soft[wrap(id-1+k,SoftW)+y*SoftW];a=a+make_float3(c.x,c.y,c.z)*q;w+=q;}
        }
        soft[SoftW*SoftH+id]=make_float4(a.x/w,a.y/w,a.z/w,0.f);
        return;
    }
    float3 a=make_float3(0.f,0.f,0.f);float w=0.f;
    for(int y=0;y<SoftH;y++){
        const float v=(y+.5f)/SoftH,e=1.5707963f*v*v,q=sinf(e)*cosf(e)*v;
        for(int x=0;x<SoftW;x+=2){const float4 c=soft[x+y*SoftW];a=a+make_float3(c.x,c.y,c.z)*q;w+=q;}
    }
    // And how open the sky is right around the moon.
    float open=0.f;
    for(int k=0;k<24;k++){const float g=2.3999632f*k,r=.045f*sqrtf((k+.5f)*(1.f/24.f));open+=domeRead(dome,DomeW,DomeH,unit(s.keyDir+make_float3(-s.keyDir.z*cosf(g)*r,sinf(g)*r,s.keyDir.x*cosf(g)*r))).w;}
    soft[SoftW*SoftH]=make_float4(a.x/w,a.y/w,a.z/w,open*(1.f/24.f));
}
DEV float3 domeAt(const Air& s,float3 d){const float4 a=domeRead(s.dome,DomeW,DomeH,d);return make_float3(a.x,a.y,a.z)*s.level;}
DEV float3 softDomeAt(const Air& s,float3 d){const float4 a=domeRead(s.soft,SoftW,SoftH,d);return make_float3(a.x,a.y,a.z)*s.level;}
DEV float softOpen(const Air& s,float3 d){return domeRead(s.soft,SoftW,SoftH,d).w;}
DEV float3 hazeAt(const Air& s,float3 d){
    float x=(atan2f(d.z,d.x)*(1.f/6.2831853f)+1.f)*SoftW-.5f;
    const int i=int(x);x-=i;
    const float4 *r=s.soft+SoftW*SoftH+1,a=r[i%SoftW],b=r[(i+1)%SoftW];
    return make_float3(mixf(a.x,b.x,x),mixf(a.y,b.y,x),mixf(a.z,b.z,x))*s.level;
}
DEV float3 domeMean(const Air& s){const float4 a=s.soft[SoftW*SoftH];return make_float3(a.x,a.y,a.z)*s.level;}

// Sea fog lies on the water and thins out upwards. In sea units from here on.
DEV float mistHigh(const Air& s){return mixf(46.f,100.f,__saturatef(s.mist-1.f));}
DEV float mistThick(const Air& s){return s.mist>1.f?mixf(1.f/400.f,1.f/140.f,s.mist-1.f):s.mist*(1.f/400.f);}
// Rain hides far things too. Its depth is limited, so that clouds stay visible.
constexpr float RainDeep=520.f;
DEV float rainThick(const Air& s){return s.rain>1.f?mixf(1.f/2100.f,1.f/640.f,s.rain-1.f):s.rain*(1.f/2100.f);}
// Share of light that gets through, for a smooth layer. Used by all rays but the first.
DEV float mistClear(const Air& s,float y,float up,float t){
    const float H=mistHigh(s),a=expf(-fmaxf(0.f,y-SeaDepth)/H),q=up*t/H;
    return expf(-mistThick(s)*a*t*(fabsf(q)<1e-3f?1.f:q>-20.f?(1.f-expf(-q))/q:1.f)-rainThick(s)*fminf(t,RainDeep*(1.f-.45f*__saturatef(up*1.6f))));
}
// It comes in sheets, long along the wind, that race past with it.
DEV float sheetAt(const Air& s,float3 p){
    const float h=p.y-SeaDepth,x=p.x-s.sweep.x+h*s.lean*.94f,z=p.z-s.sweep.z+h*s.lean*.34f;
    const float along=.94f*x+.34f*z,across=.94f*z-.34f*x;
    const float a=swirl(s.shape,ShapeN,along*(1.f/1500.f),h*(1.f/1700.f)+s.drift*.011f,across*(1.f/700.f));
    const float b=swirl(s.shape,ShapeN,along*(1.f/430.f)+.3f,h*(1.f/330.f)-s.drift*.037f+.6f,across*(1.f/170.f)+.2f);
    return __saturatef(.46f+3.9f*(a-Middle)+4.2f*(b-Middle));
}
// Spray and torn drops that a strong wind blows low over the waves.
DEV float spindrift(const Air& s,float3 p){
    const float h=fmaxf(0.f,p.y-SeaDepth);
    if(h>40.f)return 0.f;
    const float x=p.x-s.sweep.x*1.15f,z=p.z-s.sweep.z*1.15f,along=.94f*x+.34f*z,across=.94f*z-.34f*x;
    const float q=__saturatef(.30f+4.6f*(swirl(s.shape,ShapeN,along*(1.f/190.f),h*(1.f/60.f)-s.drift*.09f,across*(1.f/62.f))-Middle));
    return q*q*expf(-h*(1.f/9.f));
}
// Its banks drift with the wind.
// far: how far away the eye is. Within some ten metres rain hides next to nothing.
DEV float mistAt(const Air& s,float3 p,float far=300.f){
    const float rain=far>RainDeep?0.f:s.rain>0.f?mixf(.08f,1.f,ramp(14.f,150.f,far))*rainThick(s)*(.10f+mixf(1.9f,3.6f,fminf(1.f,s.gale))*sheetAt(s,p)*sheetAt(s,p)+s.gale*6.5f*spindrift(s,p)):0.f;
    if(s.mist<=0.f)return rain;
    const float h=p.y-SeaDepth,H=mistHigh(s),w=s.drift*4.f;
    const float a=swirl(s.shape,ShapeN,(p.x+w)*(1.f/620.f),h*(1.f/360.f)+s.drift*.0021f,(p.z+w*.35f)*(1.f/620.f));
    const float b=swirl(s.shape,ShapeN,(p.x+w*1.3f)*(1.f/240.f)+.4f,h*(1.f/150.f)-s.drift*.0040f,(p.z+w*.2f)*(1.f/240.f)+.7f);
    const float bank=__saturatef(.46f+4.2f*(a-Middle)+2.2f*(b-Middle));
    return rain+mistThick(s)*expf(-fmaxf(0.f,h-H*.8f*(bank-.5f))/H)*(.12f+2.1f*bank*(.35f+.65f*bank));
}
