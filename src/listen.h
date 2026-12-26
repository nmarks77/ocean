#pragma once
#include "harbour.h"
#include "sound.h"
// What the listener hears of the game: gathers what breaks, blows and knocks from the
// water, the weather, the boat and the harbour, once per picture.
struct Listener {
    std::vector<float2> squares;std::vector<float> sea,shoal;     // noise per square, a little smoothed
    int bolts=0;sound::Flock flock;
    static sound::V3 metres(double x,double y,double z){return {float(x*.25),float(y*.25),float(z*.25)};}
    // Power of one square as heard from (dx, dz) metres away.
    static void hear(sound::Frame& f,float power,float dx,float dy,float dz){
        const float d2=dx*dx+dy*dy+dz*dz,d=std::sqrt(d2);
        const int k=int(std::floor((std::atan2(dz,dx)*(1.f/6.2831853f)+1.f)*sound::Ways))&(sound::Ways-1);
        const float p=power/(1.f+d2*(1.f/16.f)),close=std::exp(-d*(1.f/16.f));
        f.crash[k]+=p*close;f.roar[k]+=p*(1.f-close);
    }
    // wall: seconds since the last call. eye, right, ahead: the camera in world units.
    sound::Frame gather(Sea& water,Sea* zone,Harbour& isl,Boat& boat,const SeaView& v,const SeaPose& pose,float3 eye,float3 right,float3 ahead,float storm,float rain,bool aboard,float wall,float cheer=0){
        sound::Frame f;f.wall=wall;f.ear=metres(eye.x,eye.y,eye.z);f.right={right.x,right.y,right.z};f.ahead={ahead.x,ahead.y,ahead.z};f.aboard=aboard;f.storm=storm;f.rain=rain;
        const float w=std::hypot(v.air.wind.x,v.air.wind.z);f.wind=w;if(w>0)f.wayWind={v.air.wind.x/w,0,v.air.wind.z/w};
        // Gulls live on the island. Far out you hear none of them, and in a storm they sit down and keep quiet.
        flock.fly(wall,metres(isl.x,SeaDepth+1,isl.z));for(int i=0;i<sound::Flock::Birds;i++)f.bird[i]=flock.bird[i].at;
        const float off=float(std::hypot(isl.x-eye.x,isl.z-eye.z))*.25f;
        f.cheer=cheer*std::clamp((92.f-off)/50.f,0.f,1.f)*std::clamp((.88f-storm)/.30f,0.f,1.f)*(1.f-.65f*rain);
        // Energy of the new spray per second and square. One of these is about a wave that tips over.
        auto smooth=[&](Sea& s,std::vector<float>& to){
            if(!seaHear(s,squares)){for(float& a:to)a*=.9f;return;}
            to.resize(squares.size());const float k=1.f-std::exp(-wall/.05f),one=Loud/wall;
            for(size_t i=0;i<to.size();i++)to[i]+=(squares[i].y*one-to[i])*k;
        };
        smooth(water,sea);
        const bool nigh=isl.patch.impl&&v.blend>.5f;
        if(isl.patch.impl)smooth(isl.patch,shoal);
        constexpr double cell=HearCell;const int n=int(SeaL)/HearCell;const float up=float((SeaDepth+1-eye.y)*.25);
        if(sea.size()==size_t(n)*n)for(int j=0;j<n;j++)for(int i=0;i<n;i++){
            const float p=sea[i+n*j];if(p<1e-5f)continue;
            // The tile repeats all the way to the horizon, and so does its noise.
            double x=(i+.5)*cell-eye.x,z=(j+.5)*cell-eye.z;x-=SeaL*std::rint(x/SeaL);z-=SeaL*std::rint(z/SeaL);
            for(int b=-2;b<=2;b++)for(int a=-2;a<=2;a++){
                const double X=x+a*SeaL,Z=z+b*SeaL;
                if(nigh&&Harbour::edge(eye.x+X-isl.cornerX(),eye.z+Z-isl.cornerZ())>4)continue;
                hear(f,p,float(X*.25),up,float(Z*.25));
            }
        }
        const int m=int(PatchL)/HearCell;
        if(nigh&&shoal.size()==size_t(m)*m)for(int j=0;j<m;j++)for(int i=0;i<m;i++){
            const float p=shoal[i+m*j];if(p>1e-5f)hear(f,p,float((isl.cornerX()+(i+.5)*cell-eye.x)*.25),up,float((isl.cornerZ()+(j+.5)*cell-eye.z)*.25));
        }
        for(const float4& a:v.air.shore)if(a.x>1e-3f)hear(f,a.x*Rock,(a.y/a.x-eye.x)*.25f,up,(a.w/a.x-eye.z)*.25f);
        // The boat.
        if(boat.ready){
            f.boatOn=1;f.boat=metres(boat.x,boat.y,boat.z);f.press=boat.press;f.scrape=boat.scrape;f.knock=boat.knock;boat.knock=0;
            const float unit=.25f*TimeScale;                                             // solver speed to m/s
            f.speed=std::hypot(boat.v.x,boat.v.z)*unit;
            if(zone&&zone->impl&&seaHear(*zone,squares)){float s=0;for(const float2& a:squares)s+=a.y;around+=(s*Loud/wall*2.f-around)*(1.f-std::exp(-wall/.06f));}else around*=.9f;
            f.splash=around;
            for(int k=0;k<2;k++){
                const Oar& o=boat.oar[k];auto& to=f.oar[k];to.at=metres(boat.x+o.blade.x,boat.y+o.blade.y,boat.z+o.blade.z);
                const float drop=o.dipRate*Boat::BladeAt,pull=o.swingRate*Boat::BladeAt;
                to.under=o.under;to.speed=std::sqrt(drop*drop+pull*pull*.25f)*unit;to.load=std::min(1.5f,o.load*boat.might/Boat::Steady);to.swing=o.swingRate*TimeScale;to.drip=o.under<.05f?o.wetness*(1.f-.7f*o.ship):0.f;
            }
            SeaLine l[2];f.lines=isl.ropes(pose,l);
            for(int k=0;k<f.lines;k++){
                const float3 a=l[k].a,b=l[k].b;const float d=std::sqrt((a.x-b.x)*(a.x-b.x)+(a.y-b.y)*(a.y-b.y)+(a.z-b.z)*(a.z-b.z));
                f.line[k]=metres(.5*(a.x+b.x),.5*(a.y+b.y),.5*(a.z+b.z));f.pull[k]=std::clamp((d-.90f*l[k].length)/(.22f*l[k].length),0.f,1.6f);
            }
        }
        f.bolts=v.air.bolts;f.bolt={v.air.bolt.x,v.air.bolt.y,v.air.bolt.z};f.force=v.air.force;
        return f;
    }
    static constexpr float Loud=1e-4f,Rock=.004f;
private:
    float around=0;
};
