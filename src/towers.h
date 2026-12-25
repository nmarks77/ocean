#pragma once
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <random>
#include <thread>
#include <vector>
// Extreme clouds: towers piled up from balls, kilometres high. They are shaped here
// once, on the processor, and then live on the graphics card (towers.cuh).
// Metres, y up. The field repeats and you start in its middle.
constexpr int TowerN=768,TowerH=128,SunN=384,SunH=64,BusyN=96,BusyH=16,AirW=256,AirH=96,ManyN=32;
constexpr float TowerWide=96000.f,TowerTall=12800.f,TowerBand=320.f,TowerBase=850.f;
constexpr float EarthRound=6371000.f,AirTop=100000.f;
constexpr unsigned TowerSeed=7;
constexpr float SunsetWay=2.98f;                   // where the sun goes down, close to the lighthouse
constexpr float SideWay=1.58f;                     // the other place for it: to the left, so that it lights the front of the island
struct TowerField {
    std::vector<unsigned char> body,busy;            // how deep inside a cloud, and where there is anything at all
    std::vector<float4> clear,many;                  // sunlight left after the air, and light scattered often
    struct Heart {float3 at;float away,turn;};
    std::vector<Heart> hearts;                       // where lightning can live
    float side=SideWay;                              // the clearest gap between the towers near there
};
namespace towers {
struct Ball {float x,y,z,r;};
struct Pile {
    std::vector<Ball> balls;std::mt19937 dice;
    float U(){return float(dice()>>8)*(1.f/16777216.f);}
    static float mix(float a,float b,float t){return a+(b-a)*t;}
    void puff(float x,float y,float z,float r,int level){
        balls.push_back({x,y,z,r});
        if(!level)return;
        for(int k=0,n=level==2?15:9;k<n;k++){
            const float u=1-1.35f*U(),f=6.2831853f*U(),q=std::sqrt(std::fmax(0.f,1-u*u)),s=r*(.34f+.24f*U());
            puff(x+q*std::cos(f)*r*.86f,y+u*r*.86f,z+q*std::sin(f)*r*.86f,s,level-1);
        }
    }
    // A column of balls that leans a little and bulges on its way up.
    void tower(float x,float z,float high,float fat){
        float y=TowerBase+fat*.35f,r=fat;const float lean=(U()-.35f)*.25f,turn=6.2831853f*U();
        for(int k=0;k<60&&(y+r*.8f<high||y<TowerBase+fat);k++){
            puff(x,y,z,r,2);
            const float up=r*(.62f+.35f*U());y+=up;
            x+=up*lean*std::cos(turn)+(U()-.5f)*r*.55f;z+=up*lean*std::sin(turn)+(U()-.5f)*r*.55f;
            const float h=std::fmin(1.f,std::fmax(0.f,(y-TowerBase)/(high-TowerBase)));
            r=fat*(1-.48f*h)*(.80f+.40f*U());if(h>.68f&&U()<.55f)r*=1.25f;
        }
    }
    // Heaps, not chimneys: every tower leans on shorter, fatter ones.
    void heap(float x,float z,float top){
        const float tall=top-TowerBase,fat=std::fmin(2300.f,std::fmax(650.f,tall*mix(.19f,.27f,U())));tower(x,z,top,fat);
        const int q=3+int(U()*3);const float first=6.2831853f*U();
        for(int k=0;k<q;k++){const float f=first+6.2831853f*(k+.6f*U())/q,r=fat*mix(.75f,1.35f,U());tower(x+std::cos(f)*r,z+std::sin(f)*r,TowerBase+tall*mix(.30f,.74f,U()),fat*mix(.62f,.95f,U()));}
    }
    void group(float x,float z,float high,int n){
        const float dir=6.2831853f*U();
        for(int k=0;k<n;k++){const float s=(k-n*.5f)*mix(1900,3300,U()),f=k==n/2?1.f:mix(.28f,.8f,U());heap(x+std::cos(dir)*s+(U()-.5f)*1900,z+std::sin(dir)*s+(U()-.5f)*1900,TowerBase+(high-TowerBase)*f);}
        for(int k=0;k<10;k++){const float r=1500+6000*U(),f=6.2831853f*U();tower(x+std::cos(f)*r,z+std::sin(f)*r,TowerBase+mix(400,2000,U()),mix(420,850,U()));}
    }
    // A wall of towers where the sun goes down, scattered groups all around, small
    // fair weather clouds between them, and nothing right overhead.
    void field(unsigned seed,float way){
        dice.seed(seed);const float m=TowerWide*.5f;
        for(int g=0;g<17;g++){const float a=way+mix(-1.25f,1.25f,(g+U())/17),d=mix(33000,46000,U());group(m+std::cos(a)*d,m+std::sin(a)*d,mix(3200,9600,std::pow(U(),1.5f)),3+int(U()*4));}
        for(int g=0;g<12;g++){const float a=way+mix(1.4f,4.9f,(g+U())/12),d=mix(26000,46000,U());group(m+std::cos(a)*d,m+std::sin(a)*d,mix(2600,6500,U()*U()),2+int(U()*3));}
        for(int g=0;g<420;g++){const float x=U()*TowerWide,z=U()*TowerWide;if(std::hypot(x-m,z-m)>27000)tower(x,z,TowerBase+mix(300,900,U()*U()),mix(320,560,U()));}
    }
};
template<class F>void share(int n,F f){             // on all cores
    std::atomic<int> next{0};auto work=[&]{for(int i;(i=next++)<n;)f(i);};
    std::vector<std::thread> t;for(unsigned k=1,m=std::max(1u,std::thread::hardware_concurrency());k<m;k++)t.emplace_back(work);
    work();for(auto& q:t)q.join();
}
// ---- clean air, haze near the sea and ozone, after Hillaire (2020) ----
constexpr float Haze=2.f;
inline float3 mul(float3 a,float3 b){return make_float3(a.x*b.x,a.y*b.y,a.z*b.z);}
inline float3 mul(float3 a,float b){return make_float3(a.x*b,a.y*b,a.z*b);}
inline float3 add(float3 a,float3 b){return make_float3(a.x+b.x,a.y+b.y,a.z+b.z);}
inline void air(float h,float3& blue,float& mist,float3& lost){
    const float r=std::exp(-h/8000),m=std::exp(-h/1200)*Haze,o=std::fmax(0.f,1-std::fabs(h-25000)/15000);
    blue=make_float3(5.802e-6f*r,13.558e-6f*r,33.1e-6f*r);mist=3.996e-6f*m;const float a=mist+4.4e-7f*m;
    lost=make_float3(blue.x+a+.650e-6f*o,blue.y+a+1.881e-6f*o,blue.z+a+.085e-6f*o);
}
inline float brink(float h){const float q=EarthRound/(EarthRound+h);return -std::sqrt(std::fmax(0.f,1-q*q));}      // height of the horizon seen from up there
inline float far_(float h,float mu){const float r=EarthRound+h,t=EarthRound+AirTop;return -r*mu+std::sqrt(std::fmax(0.f,r*r*(mu*mu-1)+t*t));}
inline float3 left(const std::vector<float4>& T,float h,float mu){
    h=std::fmin(std::fmax(h,0.f),AirTop-1000);const float low=brink(h);
    float e=std::fmin(1.f,std::fmax(0.f,(mu-low+.0047f)/.0094f));e=e*e*(3-2*e);if(e<=0)return make_float3(0,0,0);
    const float x=std::sqrt(std::fmin(1.f,(std::fmax(mu,low+1e-4f)-low)/(1-low)))*(AirW-1),y=std::sqrt(h/AirTop)*(AirH-1);const int i=std::min(int(x),AirW-2),j=std::min(int(y),AirH-2);const float a=x-i,b=y-j;
    auto g=[&](int p,int q,float w){const float4& c=T[p+q*AirW];return make_float3(c.x*w*e,c.y*w*e,c.z*w*e);};
    return add(add(g(i,j,(1-a)*(1-b)),g(i+1,j,a*(1-b))),add(g(i,j+1,(1-a)*b),g(i+1,j+1,a*b)));
}
inline void tables(TowerField& f){
    f.clear.resize(AirW*AirH);f.many.resize(ManyN*ManyN);
    share(AirH,[&](int j){for(int i=0;i<AirW;i++){
        const float q=j/float(AirH-1),h=q*q*AirTop,r=EarthRound+h,low=brink(h),u=i/float(AirW-1),mu=low+1e-4f+u*u*(1-low),L=far_(h,mu);
        float3 tau=make_float3(0,0,0);float last=0;
        for(int k=1;k<=120;k++){const float t=L*(k/120.f)*(k/120.f),m=.5f*(t+last),y=std::sqrt(r*r+m*m+2*r*m*mu)-EarthRound;float3 s,e;float d;air(std::fmax(y,0.f),s,d,e);tau=add(tau,mul(e,t-last));last=t;}
        f.clear[i+j*AirW]=make_float4(std::exp(-tau.x),std::exp(-tau.y),std::exp(-tau.z),0);
    }});
    share(ManyN,[&](int j){for(int i=0;i<ManyN;i++){
        const float q=j/float(ManyN-1),h=std::fmax(5.f,q*q*(AirTop-1000)),ms=i/float(ManyN-1)*2-1,sx=std::sqrt(std::fmax(0.f,1-ms*ms)),R=EarthRound+h;const int N=128;
        float3 L=make_float3(0,0,0),F=L;
        for(int k=0;k<N;k++){
            const float c=1-2*(k+.5f)/N,a=2.39996323f*k,s=std::sqrt(1-c*c),dx=s*std::cos(a),dz=s*std::sin(a);
            const float g=R*R*(c*c-1)+EarthRound*EarthRound;const bool sea=c<0&&g>0;const float D=sea?-R*c-std::sqrt(g):far_(h,c);
            float3 tr=make_float3(1,1,1);float last=0;
            for(int m=1;m<=24;m++){
                const float t=D*std::pow(m/24.f,1.6f),mid=.5f*(t+last),dt=t-last;last=t;const float px=dx*mid,py=R+c*mid,pz=dz*mid,r=std::sqrt(px*px+py*py+pz*pz),mu=(px*sx+py*ms)/r;
                float3 b,e;float d;air(r-EarthRound,b,d,e);const float3 st=make_float3(std::exp(-e.x*dt),std::exp(-e.y*dt),std::exp(-e.z*dt)),sc=make_float3(b.x+d,b.y+d,b.z+d);
                const float3 w=make_float3((1-st.x)/std::fmax(e.x,1e-12f),(1-st.y)/std::fmax(e.y,1e-12f),(1-st.z)/std::fmax(e.z,1e-12f)),part=mul(mul(tr,sc),mul(w,1.f/N));
                L=add(L,mul(part,mul(left(f.clear,r-EarthRound,mu),1/12.566371f)));F=add(F,part);tr=mul(tr,st);
            }
            if(sea){const float mu=(dx*D*sx+(R+c*D)*ms)/EarthRound;L=add(L,mul(mul(tr,left(f.clear,0,mu)),std::fmax(mu,0.f)*.06f/3.14159265f/N));}
        }
        f.many[i+j*ManyN]=make_float4(L.x/(1-F.x),L.y/(1-F.y),L.z/(1-F.z),0);
    }});
}
}
static TowerField growTowers(unsigned seed,float way){
    using namespace towers;
    TowerField f;Pile p;p.field(seed,way);
    const int N=TowerN;const float dx=TowerWide/N,dy=TowerTall/TowerH;const size_t layer=size_t(N)*N;
    auto around=[](int a,int n){a%=n;return a<0?a+n:a;};
    f.body.assign(layer*TowerH,0);
    share(TowerH,[&](int j){
        const float y=(j+.5f)*dy;unsigned char* v=&f.body[layer*j];
        for(const Ball& b:p.balls){
            const float ey=y-b.y;if(std::fabs(ey)>=b.r)continue;
            const float rr=std::sqrt(b.r*b.r-ey*ey);const int x0=int(std::floor((b.x-rr)/dx-.5f)),x1=int(std::ceil((b.x+rr)/dx-.5f)),z0=int(std::floor((b.z-rr)/dx-.5f)),z1=int(std::ceil((b.z+rr)/dx-.5f));
            for(int k=z0;k<=z1;k++)for(int i=x0;i<=x1;i++){
                const float ex=(i+.5f)*dx-b.x,ez=(k+.5f)*dx-b.z,in=b.r-std::sqrt(ex*ex+ey*ey+ez*ez);if(in<=0)continue;
                unsigned char& c=v[around(i,N)+size_t(N)*around(k,N)];const int q=int(255*std::fmin(1.f,in/TowerBand));if(q>c)c=(unsigned char)q;
            }
        }
        // Flat undersides.
        const float cut=255*std::fmin(1.f,std::fmax(0.f,(y-TowerBase+60)/170));if(cut<255)for(size_t i=0;i<layer;i++)v[i]=(unsigned char)std::fmin(float(v[i]),cut);
    });
    const int a=N/BusyN,b=TowerH/BusyH;f.busy.assign(size_t(BusyN)*BusyN*BusyH,0);
    share(BusyH,[&](int j){for(int k=0;k<BusyN;k++)for(int i=0;i<BusyN;i++){
        int m=0;for(int q=-1;q<=b&&!m;q++)for(int p_=-1;p_<=a&&!m;p_++)for(int o=-1;o<=a&&!m;o++){const int y=j*b+q;if(y>=0&&y<TowerH)m=f.body[around(i*a+o,N)+size_t(N)*around(k*a+p_,N)+layer*y];}
        f.busy[i+size_t(BusyN)*(k+size_t(BusyN)*j)]=m>0;}});
    // The thickest place in each part of the horizon.
    const int S=20;f.hearts.assign(S,{make_float3(0,0,0),0,0});std::vector<float> most(S,0.f);
    for(int j=int(2200/dy);j<int(3600/dy);j+=2)for(int k=4;k<N-4;k+=4)for(int i=4;i<N-4;i+=4){
        const float x=(i+.5f)*dx-TowerWide/2,z=(k+.5f)*dx-TowerWide/2,d=std::hypot(x,z);if(d<14000||d>45000)continue;
        float m=0;for(int o=-3;o<=3;o+=3)for(int q=-3;q<=3;q+=3)m+=f.body[i+o+size_t(N)*(k+q)+layer*j];m*=1-d/120000;
        const float t=std::atan2(z,x)+3.14159265f;const int s=std::min(S-1,int(t/6.2831853f*S));
        if(m>most[s]){most[s]=m;f.hearts[s]={make_float3((i+.5f)*dx,(j+.5f)*dy,(k+.5f)*dx),d,t-3.14159265f};}
    }
    for(int s=S-1;s>=0;s--)if(most[s]<9*255*.45f)f.hearts.erase(f.hearts.begin()+s);
    // A low sun needs a gap in the clouds. Looks from everywhere you drift to.
    float best=1e30f;
    for(int k=-14;k<=14;k++){
        const float way=SideWay+k*.02f;float c=.004f*k*k;
        for(int p=0;p<5;p++)for(int e=0;e<5;e++)for(int q=-1;q<=1;q++){
            const float x=TowerWide*.5f+(p==1?2500.f:p==2?-2500.f:0.f),z=TowerWide*.5f+(p==3?2500.f:p==4?-2500.f:0.f),t=(3.f+1.4f*e)*3.14159265f/180,a=way+q*.022f;
            float in=0;for(float d=18000;d<47000;d+=250){const int j=int((d*std::tan(t)+d*d/(2*EarthRound))/dy);if(j<TowerH)in+=f.body[around(int((x+d*std::cos(a))/dx),N)+size_t(N)*around(int((z+d*std::sin(a))/dx),N)+layer*j]*(1/255.f);}
            c+=std::fmin(1.f,in*.25f)/15;
        }
        if(c<best){best=c;f.side=way;}
    }
    tables(f);
    return f;
}
// ---- the light of the hour, worked out on the processor ----
struct TowerLight {
    float3 way,scale;                                // towards sun or moon; from the light of the real sky to that of the picture
    float3 level[6];                                 // open sky seen from 1000, 4500 and 9000 m, upper half and lower half
    float3 low,high;                                 // haze and zenith, in the light of the picture
    float disc;                                      // 1: the sun itself shows
    float3 beam;                                     // its direct light, in the units of the lamp
};
namespace towers {
// Clean air along one line of sight.
inline float3 seen(const TowerField& f,float3 d,float h,float3 l){
    const float R=EarthRound+h,g=R*R*(d.y*d.y-1)+EarthRound*EarthRound,D=d.y<0&&g>0?-R*d.y-std::sqrt(g):far_(h,d.y),c=d.x*l.x+d.y*l.y+d.z*l.z;
    const float pr=.0596831f*(1+c*c),a=1.6084f-1.56f*c,pm=.86f*.3916f/(12.566371f*a*std::sqrt(a))+.14f*.0788f;
    float3 sum=make_float3(0,0,0),tr=make_float3(1,1,1);float last=0;
    for(int m=1;m<=18;m++){
        const float t=D*std::pow(m/18.f,1.75f),mid=.5f*(t+last),dt=t-last;last=t;
        const float px=d.x*mid,py=R+d.y*mid,pz=d.z*mid,r=std::sqrt(px*px+py*py+pz*pz),y=r-EarthRound,mu=(px*l.x+py*l.y+pz*l.z)/r;
        float3 b,e;float k;air(std::fmax(y,0.f),b,k,e);const float3 lit=left(f.clear,y,mu);
        const float u=std::fmin(1.f,std::fmax(0.f,mu*.5f+.5f))*(ManyN-1),v=std::sqrt(std::fmin(1.f,std::fmax(0.f,y/AirTop)))*(ManyN-1);const int i=std::min(int(u),ManyN-2),j=std::min(int(v),ManyN-2);const float p=u-i,q=v-j;
        auto o=[&](float float4::*w){return (f.many[i+j*ManyN].*w*(1-p)+f.many[i+1+j*ManyN].*w*p)*(1-q)+(f.many[i+(j+1)*ManyN].*w*(1-p)+f.many[i+1+(j+1)*ManyN].*w*p)*q;};
        const float3 st=make_float3(std::exp(-e.x*dt),std::exp(-e.y*dt),std::exp(-e.z*dt));
        auto part=[&](float bl,float li,float of,float tr_,float s,float ex){return tr_*((bl*pr+k*pm)*li+(bl+k)*of)*(1-s)/std::fmax(ex,1e-12f);};
        sum=add(sum,make_float3(part(b.x,lit.x,o(&float4::x),tr.x,st.x,e.x),part(b.y,lit.y,o(&float4::y),tr.y,st.y,e.y),part(b.z,lit.z,o(&float4::z),tr.z,st.z,e.z)));
        tr=mul(tr,st);
    }
    return sum;
}
inline float3 around(const TowerField& f,float h,bool below,float3 l,int n){
    float3 s=make_float3(0,0,0);
    for(int i=0;i<n;i++){const float c=(i+.5f)/n,a=2.39996323f*i,q=std::sqrt(1-c*c);s=add(s,seen(f,make_float3(q*std::cos(a),below?-c:c,q*std::sin(a)),h,l));}
    return mul(s,1.f/n);
}
}
// By day the sun stands behind the towers. It goes down there at dusk, and at night
// the moon takes over, or some faint light from behind you if there is none.
static TowerLight towerLight(const TowerField& f,float hour,float moon,float swing){
    using namespace towers;
    auto mix=[](float a,float b,float t){t=std::fmin(1.f,std::fmax(0.f,t));return a+(b-a)*t;};
    TowerLight o{};
    const bool night=hour>1.45f;
    float turn=SunsetWay,up;
    if(!night){
        up=hour<1.f?mix(14.f,-1.2f,hour):mix(-1.2f,-7.f,(hour-1)/.45f);turn-=mix(.62f,0,hour);
        // At the side it is still up at dusk and shines across the rock.
        if(swing>0.f){up=mix(up,hour<1.f?mix(17.f,5.2f,hour):mix(5.2f,-7.f,(hour-1)/.45f),swing);turn+=(f.side-turn)*swing;}
    }
    else if(moon>.5f){turn=std::atan2(.1279f,-.9716f)+(f.side-SunsetWay)*swing;up=11.5f;}
    else{turn=SunsetWay+2.3f;up=24.f;}
    up*=3.14159265f/180;o.way=make_float3(std::cos(up)*std::cos(turn),std::sin(up),std::cos(up)*std::sin(turn));o.disc=night?0.f:1.f;
    // Brightness falls by a factor from one hour to the next, like everywhere in the game.
    const float dark=.0125f+.0085f*moon,dusk=.097f,want=hour<1?.21f*std::pow(dusk/.21f,hour):dusk*std::pow(dark/dusk,std::fmin(1.f,(hour-1)/.75f));
    const float3 mean=around(f,3,false,o.way,72);const float g=want/std::fmax(1e-9f,.3f*mean.x+.5f*mean.y+.2f*mean.z),n=night?1.f:0.f;
    o.scale=make_float3(g*(1-.20f*n),g*(1-.06f*n),g*(1+.20f*n));
    // A lamp of strength 1 lights a white wall with .034, the sun with 1 / pi. Half of that, or
    // everything in the shade would have to be black, as in a photo.
    if(!night)o.beam=mul(mul(left(f.clear,3,o.way.y),o.scale),.5f/(3.14159265f*.034f));
    const float at[3]={1000,4500,9000};
    for(int i=0;i<6;i++)o.level[i]=around(f,at[i%3],i>2,o.way,40);
    float3 low=make_float3(0,0,0);for(int i=0;i<12;i++){const float a=i*.5235988f;low=add(low,mul(seen(f,make_float3(.9945f*std::cos(a),.1045f,.9945f*std::sin(a)),3,o.way),1/12.f));}
    o.low=mul(low,o.scale);o.high=mul(seen(f,make_float3(.05f,.9987f,0),3,o.way),o.scale);
    return o;
}
