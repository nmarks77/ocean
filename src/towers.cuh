// Extreme clouds. Towers of vapour kilometres high stand around the horizon in air
// that colours the light by itself: blue scatters out of it first, so a low sun turns
// orange and red. The low clouds of a storm hang in front of them. All of it goes into
// the same sky map as the other clouds, so sea, boat and old man need nothing new.
#ifdef SEA_CPU
typedef const unsigned char* TowerBody;typedef const ushort2* TowerShade;
DEV float bodyAt(TowerBody v,float x,float y,float z){             // in periods of the field, y in heights
    x=x*TowerN-.5f;z=z*TowerN-.5f;y=y*TowerH-.5f;
    const int i=int(floorf(x)),j=int(floorf(y)),k=int(floorf(z));x-=i;y-=j;z-=k;
    float r=0.f;
    for(int q=0;q<8;q++)r+=((q&1)?x:1-x)*((q&2)?y:1-y)*((q&4)?z:1-z)*v[wrap(i+(q&1),TowerN)+size_t(TowerN)*(wrap(k+(q>>2),TowerN)+size_t(TowerN)*min(max(j+(q>>1&1),0),TowerH-1))];
    return r*(1.f/255.f);
}
DEV float2 shadeAt(TowerShade v,float x,float y,float z){
    x=x*SunN-.5f;z=z*SunN-.5f;y=y*SunH-.5f;
    const int i=int(floorf(x)),j=int(floorf(y)),k=int(floorf(z));x-=i;y-=j;z-=k;
    float a=0.f,b=0.f;
    for(int q=0;q<8;q++){const float w=((q&1)?x:1-x)*((q&2)?y:1-y)*((q&4)?z:1-z);const ushort2 c=v[wrap(i+(q&1),SunN)+size_t(SunN)*(wrap(k+(q>>2),SunN)+size_t(SunN)*min(max(j+(q>>1&1),0),SunH-1))];a+=w*c.x;b+=w*c.y;}
    return make_float2(a*(1.f/65535.f),b*(1.f/65535.f));
}
#else
typedef cudaTextureObject_t TowerBody;typedef cudaTextureObject_t TowerShade;
DEV float bodyAt(TowerBody v,float x,float y,float z){return tex3D<float>(v,x,z,y);}
DEV float2 shadeAt(TowerShade v,float x,float y,float z){return tex3D<float2>(v,x,z,y);}
#endif
constexpr float TowerThick=.045f;                    // light lost per metre of dense cloud
struct Tall {
    TowerBody body;TowerShade shade;                 // the towers, and how much of them lies towards the light and above
    Noise3 billow;
    const unsigned char* busy;
    const float4 *clear,*many;                       // tables of the air
    float3 light,scale;                              // way to the sun or moon; from real light to that of the picture
    float3 level[6];                                 // light of the open sky at three heights, from above and from below
    float disc;                                      // 1: the sun itself shows
    float x,z,boil;                                  // where you are in the field, how far the billows have risen
    float deck,open;                                 // low storm clouds, 0 to 1, and the way they leave open
    float3 flash;                                    // lightning, in the field
};
DEV float brinkAt(float h){const float q=EarthR/(EarthR+h);return -sqrtf(fmaxf(0.f,1.f-q*q));}
DEV float3 rows(const float4* t,int w,int h,float x,float y){
    const int i=min(int(x),w-2),j=min(int(y),h-2);x-=i;y-=j;
    const float4 a=t[i+j*w],b=t[i+1+j*w],c=t[i+(j+1)*w],d=t[i+1+(j+1)*w];
    return make_float3(mixf(mixf(a.x,b.x,x),mixf(c.x,d.x,x),y),mixf(mixf(a.y,b.y,x),mixf(c.y,d.y,x),y),mixf(mixf(a.z,b.z,x),mixf(c.z,d.z,x),y));
}
// Sunlight left at height h when the sun stands at mu. It sinks behind the horizon bit by bit.
DEV float3 sunLeft(const Tall& w,float h,float mu){
    h=fminf(fmaxf(h,0.f),AirTop-1000.f);
    const float low=brinkAt(h),disc=ramp(low-.0047f,low+.0047f,mu);
    if(disc<=0.f)return make_float3(0.f,0.f,0.f);
    return rows(w.clear,AirW,AirH,sqrtf(__saturatef((fmaxf(mu,low+1e-4f)-low)/(1.f-low)))*(AirW-1),sqrtf(h/AirTop)*(AirH-1))*disc;
}
DEV float3 often(const Tall& w,float h,float mu){return rows(w.many,ManyN,ManyN,__saturatef(mu*.5f+.5f)*(ManyN-1),sqrtf(__saturatef(h/AirTop))*(ManyN-1));}
DEV void airAt(float h,float3& blue,float& mist,float3& lost){
    const float r=expf(-h*(1.f/8000.f)),m=expf(-h*(1.f/1200.f))*towers::Haze,o=fmaxf(0.f,1.f-fabsf(h-25000.f)*(1.f/15000.f));
    blue=make_float3(5.802e-6f*r,13.558e-6f*r,33.1e-6f*r);mist=3.996e-6f*m;const float a=mist+4.4e-7f*m;
    lost=make_float3(blue.x+a+.650e-6f*o,blue.y+a+1.881e-6f*o,blue.z+a+.085e-6f*o);
}
DEV bool nothing(const Tall& w,float3 p){
    const int j=int(p.y*(BusyH/TowerTall));
    if(j<0||j>=BusyH)return true;
    return !w.busy[wrap(int(floorf(p.x*(BusyN/TowerWide))),BusyN)+BusyN*(wrap(int(floorf(p.z*(BusyN/TowerWide))),BusyN)+BusyN*j)];
}
DEV float deepAt(const Tall& w,float3 p){return p.y<=0.f||p.y>=TowerTall?0.f:bodyAt(w.body,p.x*(1.f/TowerWide),p.y*(1.f/TowerTall),p.z*(1.f/TowerWide))*TowerBand;}
// Vapour of a tower, 0 to 1. fine: how many sizes of billows are carved out of it.
DEV float towerAt(const Tall& w,float3 p,int fine){
    float s=deepAt(w,p);
    if(s<=0.f)return 0.f;
    if(!fine)return __saturatef((s-95.f)*(1.f/110.f));
    const float h=__saturatef((p.y-TowerBase)*(1.f/2500.f)),y=p.y-w.boil;
    s-=125.f*(1.f-swirl(w.billow,ShapeN,p.x*(1.f/4200.f),y*(1.f/4200.f),p.z*(1.f/4200.f)));
    if(s<=0.f)return 0.f;
    if(fine>1)s-=mixf(105.f,120.f,h)*(1.f-swirl(w.billow,ShapeN,p.z*(1.f/1250.f)+.37f,p.x*(1.f/1250.f),y*(1.f/1250.f)+.11f));
    if(fine>2)s-=mixf(48.f,44.f,h)*(1.f-swirl(w.billow,ShapeN,y*(1.f/390.f)+.2f,p.z*(1.f/390.f)+.6f,p.x*(1.f/390.f)));
    if(s<=0.f)return 0.f;
    // Crisp where it still boils, frayed where it dries out.
    const float dry=swirl(w.billow,ShapeN,p.x*(1.f/7300.f)+.5f,p.y*(1.f/9000.f),p.z*(1.f/7300.f)+.2f);
    return __saturatef(s/(mixf(110.f,30.f,h)+190.f*ramp(.52f,.30f,dry)));
}
constexpr float DeckLow=640.f,DeckHigh=1500.f,DeckThick=.034f;
// Low clouds of the storm: a dark ceiling over you that ends before it reaches the towers.
DEV float deckAt(const Tall& w,const Air& s,float x,float z,float y,int fine){
    if(w.deck<=0.f||y<=DeckLow||y>=DeckHigh)return 0.f;
    // Its middle lies behind you.
    const float cx=x+cosf(w.open)*9000.f,cz=z+sinf(w.open)*9000.f,r=sqrtf(cx*cx+cz*cz);
    const float gone=ramp(8500.f+3000.f*w.deck,16500.f+3500.f*w.deck,r);
    if(gone>=1.f)return 0.f;
    const float h=(y-DeckLow)/(DeckHigh-DeckLow);
    x+=s.drift*9.f;z+=s.drift*3.f;
    const float wide=swirl(s.shape,ShapeN,x*(1.f/13000.f),.37f,z*(1.f/13000.f)),base=swirl(s.shape,ShapeN,x*(1.f/3600.f),y*(1.f/3000.f),z*(1.f/3600.f));
    const float form=ramp(0.f,.12f,h)*ramp(1.f,.30f,h);
    float d=(base-Middle)*3.4f+(wide-Middle)*3.f+1.35f*w.deck-.62f+.45f*form-.45f*h-2.2f*gone;
    if(d<=0.f)return 0.f;
    d=fminf(1.f,d)*form;
    if(fine){
        d=remap(d,(1.f-swirl(w.billow,ShapeN,x*(1.f/1700.f),y*(1.f/1500.f)-s.drift*.002f,z*(1.f/1700.f)))*.80f*(1.f-.75f*d),1.f);
        if(fine>1&&d>0.f)d=remap(d,(1.f-swirl(w.billow,ShapeN,z*(1.f/430.f)+.4f,x*(1.f/430.f),y*(1.f/430.f)-s.drift*.006f))*.55f*(1.f-.8f*d),1.f);
    }
    return __saturatef(d*1.5f);
}
// How much light a cloud sends on, for light that crossed depth of it. One bright lobe
// forward, and flatter ones for light that scattered often and got farther.
struct Lobes {float a,b,c;};
DEV Lobes lobes(float c){return {.62f*lobe(c,.86f)+.38f*lobe(c,-.15f)+.10f*lobe(c,.985f),(.6f*lobe(c,.45f)+.4f*lobe(c,-.09f))*.55f,lobe(c,.12f)*.50f};}
DEV float sent(const Lobes& l,float depth){return l.a*expf(-depth)+l.b*expf(-.30f*depth)+l.c*expf(-.075f*depth);}
DEV float2 shadeOf(const Tall& w,float3 p){
    if(p.y>=TowerTall)return make_float2(0.f,0.f);
    const float2 e=shadeAt(w.shade,p.x*(1.f/TowerWide),p.y*(1.f/TowerTall),p.z*(1.f/TowerWide));
    return make_float2(-logf(fmaxf(e.x,1e-3f))*(1.f/.15f),-logf(fmaxf(e.y,1e-3f))*(1.f/.15f));
}
// Light the air itself sends from up to a distance along d, seen from a height.
DEV float3 airLight(const Tall& w,float3 d,float from,float limit,int steps,float jitter,bool shaded,float3& left){
    const float R=EarthR+from,g=R*R*(d.y*d.y-1.f)+EarthR*EarthR,top=EarthR+AirTop;
    const float D=fminf(limit,d.y<0.f&&g>0.f?-R*d.y-sqrtf(g):-R*d.y+sqrtf(fmaxf(0.f,R*R*(d.y*d.y-1.f)+top*top)));
    const float c=dot3(d,w.light),pr=.0596831f*(1.f+c*c),pm=.86f*lobe(c,.78f)+.14f*lobe(c,-.1f);
    float3 sum=make_float3(0.f,0.f,0.f);left=make_float3(1.f,1.f,1.f);
    float last=0.f;
    for(int m=1;m<=steps;m++){
        const float u=float(m)/steps,t=D*u*sqrtf(u)*sqrtf(sqrtf(u)),dt=t-last,mid=last+dt*(.25f+.5f*jitter);last=t;
        const float px=d.x*mid,py=R+d.y*mid,pz=d.z*mid,r=sqrtf(px*px+py*py+pz*pz),h=r-EarthR,mu=(px*w.light.x+py*w.light.y+pz*w.light.z)/r;
        float3 blue,lost;float mist;airAt(h,blue,mist,lost);
        float3 lit=sunLeft(w,h,mu);
        // Towers throw their shadows through the haze.
        if(shaded&&h<TowerTall&&mid<90000.f)lit=lit*mixf(1.f,expf(-shadeOf(w,make_float3(px+w.x,h,pz+w.z)).x),expf(-mid*(1.f/90000.f)));
        const float3 st=make_float3(expf(-lost.x*dt),expf(-lost.y*dt),expf(-lost.z*dt)),all=make_float3(blue.x+mist,blue.y+mist,blue.z+mist);
        const float3 in=(blue*pr+make_float3(mist*pm,mist*pm,mist*pm))*lit+all*often(w,h,mu);
        sum=sum+left*in*make_float3((1.f-st.x)/fmaxf(lost.x,1e-12f),(1.f-st.y)/fmaxf(lost.y,1e-12f),(1.f-st.z)/fmaxf(lost.z,1e-12f));
        left=left*st;
    }
    return sum;
}
DEV float3 levelAt(const Tall& w,int below,float h){
    const float3* a=w.level+3*below;
    const bool high=h>=4500.f;const float t=__saturatef(high?(h-4500.f)*(1.f/4500.f):(h-1000.f)*(1.f/3500.f));
    return mix(a[high?1:0],a[high?2:1],t);
}
// One look into the sky. w of the result: how much of what lies behind stays visible.
// bolt: only what lightning adds, in x.
DEV float4 tallSky(const Tall& w,const Air& s,float3 d,float jitter,bool bolt){
    const float up=fmaxf(d.y,1e-4f),c=dot3(d,w.light);
    const Lobes to=lobes(c);
    const float eye=3.f,B=EarthR*up,lo=(w.deck>0.f?DeckLow:TowerBase-120.f)-eye;
    float t=2.f*EarthR*lo/(2.f*(B+sqrtf(B*B+2.f*EarthR*lo)));
    float3 sum=make_float3(0.f,0.f,0.f);
    float pass=1.f,reached=0.f,weight=0.f;
    auto high=[&](float q){return eye+q*up+q*q*(1.f-up*up)*(1.f/(2.f*EarthR));};
    // Farther clouds would stick out of the horizon as stumps, so they thin out before that.
    for(int n=0;n<520&&t<80000.f&&pass>.004f;n++){
        const float pix=fmaxf(30.f,t*.00085f),h=high(t);
        if(h>TowerTall-50.f)break;
        const float3 p=make_float3(d.x*t+w.x,h,d.z*t+w.z);
        const bool none=nothing(w,p);
        float v=0.f;bool low=false;float dt=pix;
        float3 q=p;
        if(w.deck>0.f&&h<DeckHigh&&t<42000.f){
            // Through the low clouds with longer steps.
            dt=fmaxf(38.f,t*.011f);
            const float m=t+jitter*dt;q=make_float3(d.x*m+w.x,high(m),d.z*m+w.z);
            v=deckAt(w,s,d.x*m,d.z*m,q.y,m<14000.f?2:1);low=v>0.f;
        }
        if(!low){
            if(none){t+=w.deck>0.f&&h<DeckHigh&&t<42000.f?dt:fmaxf(450.f,pix*4.f)*(.8f+.4f*jitter);continue;}
            if(deepAt(w,p)<=0.f){t+=fmaxf(75.f,pix*1.5f);continue;}
            dt=pix;
            const float m=t+jitter*dt;q=make_float3(d.x*m+w.x,high(m),d.z*m+w.z);
            v=towerAt(w,q,dt<110.f?3:2)*ramp(80000.f,62000.f,t);
        }
        t+=dt;
        if(v<=0.f)continue;
        const float sigma=v*(low?DeckThick:TowerThick),a=expf(-sigma*dt),part=pass*(1.f-a);
        float3 glow=make_float3(0.f,0.f,0.f);
        if(bolt){
            const float3 way=w.flash-q;const float r2=dot3(way,way);
            if(r2<14000.f*14000.f){
                float depth=0.f;
                for(int k=0;k<5;k++)depth+=towerAt(w,q+way*((k+.5f)*.2f),k?1:2);
                depth*=sqrtf(r2)*.2f*TowerThick;
                glow.x=(.10f*expf(-depth)+.55f*expf(-.055f*depth)+.35f*expf(-.016f*depth))/(r2*1e-6f+.05f);
            }
        }else{
            // The ground curves away, so far clouds see the sun a little higher or lower.
            const float mu=w.light.y+(d.x*w.light.x+d.z*w.light.z)*t*(1.f/EarthR);
            const float3 sun=make_float3(w.light.x,mu,w.light.z);
            float depth=0.f,last=0.f,far=low?45.f:28.f;
            for(int k=0;k<6;k++){
                const float3 e=q+sun*(.5f*(last+far));
                depth+=(low?deckAt(w,s,e.x-w.x,e.z-w.z,e.y,k<2)*(DeckThick/TowerThick):towerAt(w,e,k<2?3:k<4?2:1))*(far-last);last=far;far*=2.05f;
            }
            depth=depth*TowerThick+shadeOf(w,q+sun*last).x;
            const float above=low?4.6f*(deckAt(w,s,q.x-w.x,q.z-w.z,q.y+180.f,0)+1.4f*deckAt(w,s,q.x-w.x,q.z-w.z,q.y+430.f,0)):shadeOf(w,q).y;
            const float edge=1.f-.5f*expf(-depth*2.2f-sigma*30.f);
            const float3 sky=levelAt(w,0,q.y)*(.75f*expf(-.16f*above)+(low?.065f:.10f))+levelAt(w,1,q.y)*(low?.50f:.30f*__saturatef(1.f-(q.y-TowerBase)*(1.f/2600.f))+.10f);
            glow=sunLeft(w,q.y,mu)*(sent(to,depth)*edge*2.1f)+sky*(1.f-.45f*v*__saturatef(above));
        }
        sum=sum+glow*part;reached+=t*part;weight+=part;pass*=a;
    }
    float3 left;
    if(bolt){
        if(weight<=0.f)return make_float4(0.f,0.f,0.f,1.f);
        const float D=reached/weight;
        return make_float4(sum.x*expf(-D*(1.f/60000.f)),0.f,0.f,pass);
    }
    float3 out=make_float3(0.f,0.f,0.f);
    if(pass>.004f){
        out=airLight(w,d,eye,1e9f,34,jitter,true,left);
        // The disc of the sun, dimmed, because a point that bright only makes sparks on the water.
        const float disc=w.disc*ramp(.99998648f,.99999032f,c);
        if(disc>0.f)out=out+sunLeft(w,eye,d.y)*(disc*3.f);
        out=out*pass;
    }
    if(weight>0.f){
        const float3 front=airLight(w,d,eye,reached/weight,20,jitter,true,left);
        out=out+front*(1.f-pass)+sum*left;
    }
    return make_float4(out.x,out.y,out.z,pass);
}
// ---- kernels ----
__global__ void growBillow(unsigned char* out){
    const int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y,z=blockIdx.z;
    const float a=(x+.5f)/ShapeN,b=(y+.5f)/ShapeN,c=(z+.5f)/ShapeN;
    out[x+ShapeN*(y+ShapeN*z)]=(unsigned char)__float2int_rn(255.f*__saturatef((.58f*cells(a,b,c,4)+.28f*cells(a,b,c,9)+.14f*cells(a,b,c,19))*1.25f-.12f));
}
// How much cloud lies between every place and the light, and above it. One column per
// thread, a sixteenth of them at a time.
__global__ void shadeTowers(Tall w,ushort2* out,int turn,int parts){
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    id=id*parts+turn;
    if(id>=SunN*SunN)return;
    const float dx=TowerWide/SunN,dy=TowerTall/SunH;
    float above=0.f;
    for(int j=SunH-1;j>=0;j--){
        const float3 p=make_float3((id%SunN+.5f)*dx,(j+.5f)*dy,(id/SunN+.5f)*dx);
        const float v=towerAt(w,p,0)*dy*TowerThick;
        float t=0.f,depth=0.f,st=130.f;
        for(int n=0;n<46&&depth<40.f;n++){
            const float m=t+.5f*st;float3 q=p+w.light*m;q.y+=m*m*(1.f-w.light.y*w.light.y)*(1.f/(2.f*EarthR));
            if(q.y>TowerTall||q.y<TowerBase-200.f)break;
            if(!nothing(w,q))depth+=towerAt(w,q,0)*st*TowerThick;
            t+=st;st*=1.085f;
        }
        out[id+size_t(SunN)*SunN*j]=make_ushort2((unsigned short)__float2int_rn(65535.f*expf(-.15f*depth)),(unsigned short)__float2int_rn(65535.f*expf(-.15f*(above+.5f*v))));
        above+=v;
    }
}
__global__ void paintTall(Tall w,Air s,float4* dome,int turn,int parts,float keep,unsigned seed){
    const int i=blockIdx.x*blockDim.x+threadIdx.x,j=blockIdx.y*blockDim.y+threadIdx.y;
    int x=i,y=j;
    if(parts==16){const int o=(turn*5)&15;x=i*4+((o&1)<<1|(o>>2&1));y=j*4+((o>>1&1)<<1|(o>>3&1));}
    else y=y*parts+turn;                             // all of the row, but only some of the rows
    if(x>=DomeW||y>=DomeH)return;
    const int id=x+y*DomeW;
    const unsigned r=hashi(unsigned(id)*9781u^seed*6271u);
    const float4 c=tallSky(w,s,domeRay(DomeW,DomeH,x+(r&255u)*(1.f/256.f),y+(r>>8&255u)*(1.f/256.f)),float(r>>16)*(1.f/65536.f),false);
    const float3 e=s.level;const float4 o=dome[id];
    // The low clouds of a storm move fast overhead.
    if(w.deck>0.f&&y>DomeH*2/5)keep=fminf(keep,.55f);
    dome[id]=make_float4(mixf(c.x*w.scale.x/e.x,o.x,keep),mixf(c.y*w.scale.y/e.y,o.y,keep),mixf(c.z*w.scale.z/e.z,o.z,keep),mixf(c.w,o.w,keep));
}
// Lightning glows for a few hundredths of a second, far too short for the map. So its
// light is painted ahead of time into a map of its own, and flickers from there.
constexpr int BoltW=DomeW/4,BoltH=DomeH*5/8;
__global__ void paintBolt(Tall w,Air s,float* out,int first,int turn,int parts,unsigned seed){
    const int id=(blockIdx.x*blockDim.x+threadIdx.x)*parts+turn;
    if(id>=BoltW*BoltH)return;
    const int x=id%BoltW,y=id/BoltW;
    const unsigned r=hashi(unsigned(id)*7919u^seed*104729u);
    out[id]=tallSky(w,s,domeRay(DomeW,DomeH,wrap(first+x,DomeW)+(r&255u)*(1.f/256.f),y+(r>>8&255u)*(1.f/256.f)),float(r>>16)*(1.f/65536.f),true).x;
}
__global__ void addBolt(const float4* dome,const float* bolt,float4* out,int first,float3 colour){
    const int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=DomeW*DomeH)return;
    float4 c=dome[id];
    const int x=wrap(id%DomeW-first,DomeW),y=id/DomeW;
    if(x<BoltW&&y<BoltH){
        const float e=fminf(1.f,fminf(float(x),float(BoltW-1-x))*(1.f/60.f)),b=bolt[x+y*BoltW]*e;
        c.x+=b*colour.x;c.y+=b*colour.y;c.z+=b*colour.z;
    }
    out[id]=c;
}
