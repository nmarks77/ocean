#pragma once
#include "sea.h"
#include "mesh.h"
#include <algorithm>
#include <cmath>
// The rowboat as a rigid body. Works in solver units: water weighs 1 per cubic
// unit, so one unit of mass is 16 kg.
// One oar. It turns about the oarlock: swing towards the bow, dip into the water.
struct Oar {
    float side=1;                                    // +1 starboard (+Z), -1 port
    float3 pin{};                                    // oarlock, local
    float phase=0,want=0,swing=0,dip=-.05f,twist=0,ease=1,part=1;   // part: share of a full stroke
    float swingRate=0,dipRate=0,load=0;
    float3 dir{},face{},blade{};                     // world: along the oar, blade normal, blade centre offset from the boat's centre
    float under=0,wetness=0;                         // share of the blade under water, water still on it
};
struct Boat {
    static constexpr float BladeAt=5.7f,Newton=38.26f/16.02f;
    Oar oar[2];
    static constexpr float Kg=1.f/(1025.f/64.f);
    HullShape shape;
    float3 com{};                                    // centre of mass, local units
    float mass=0;float3 inertia{};                   // about local X, Y, Z
    double x=0,y=0,z=0;                              // centre of mass, not wrapped
    float q[4]={0,0,0,1};                            // x y z w
    float3 v{},w{},dv{},dw{};                        // velocity, spin, and their last change
    float wet=0;
    bool ready=false;
    static float3 add(float3 a,float3 b){return make_float3(a.x+b.x,a.y+b.y,a.z+b.z);}
    static float3 mul(float3 a,float s){return make_float3(a.x*s,a.y*s,a.z*s);}
    static float dot(float3 a,float3 b){return a.x*b.x+a.y*b.y+a.z*b.z;}
    void load(const MeshModel& m){
        shape=meshHull(m.solid,.1f);
        // 240 kg of old waterlogged planks and 80 kg of keeper on the middle seat.
        mass=320.f*Kg;com=make_float3(-.2f,1.55f,0.f);
        inertia=make_float3(80.f,390.f,365.f);ready=true;
        const float3 *l=m.spot("Oarlock_Left"),*r=m.spot("Oarlock_Right");
        // Seen from the bow direction, port is towards -Z.
        oar[0].side=-1;oar[0].pin=l?*l:make_float3(-3.16f,3.2f,-2.67f);
        oar[1].side=1;oar[1].pin=r?*r:make_float3(-3.16f,3.2f,2.67f);
    }
    void axes(float3& a,float3& b,float3& c)const{
        float X=q[0],Y=q[1],Z=q[2],W=q[3];
        a=make_float3(1-2*(Y*Y+Z*Z),2*(X*Y+Z*W),2*(X*Z-Y*W));
        b=make_float3(2*(X*Y-Z*W),1-2*(X*X+Z*Z),2*(Y*Z+X*W));
        c=make_float3(2*(X*Z+Y*W),2*(Y*Z-X*W),1-2*(X*X+Y*Y));
    }
    void drop(double X,double Y,double Z,float yaw,float roll=0){
        x=X;y=Y;z=Z;v=w=dv=dw=make_float3(0,0,0);wet=0;
        // yaw turns +X towards +Z, like the camera.
        float a=std::cos(-.5f*yaw),b=std::sin(-.5f*yaw),c=std::cos(.5f*roll),d=std::sin(.5f*roll);
        q[0]=a*d;q[1]=b*c;q[2]=-b*d;q[3]=a*c;
    }
    // Move to the end of the coming step.
    void move(float dt){
        x+=v.x*dt;y+=v.y*dt;z+=v.z*dt;
        float h=.5f*dt,a=w.x*h,b=w.y*h,c=w.z*h,X=q[0],Y=q[1],Z=q[2],W=q[3];
        q[0]+=a*W+b*Z-c*Y;q[1]+=b*W+c*X-a*Z;q[2]+=c*W+a*Y-b*X;q[3]-=a*X+b*Y+c*Z;
        float l=1/std::sqrt(q[0]*q[0]+q[1]*q[1]+q[2]*q[2]+q[3]*q[3]);for(float& t:q)t*=l;
    }
    Hull hull()const{
        Hull h;h.on=ready;h.nx=shape.nx;h.ny=shape.ny;h.nz=shape.nz;h.inv=1.f/shape.step;h.lo=shape.lo;h.com=com;
        float r=0;for(int k=0;k<8;k++){float a=shape.lo.x+(k&1?(shape.nx-1)*shape.step-1.3f:1.3f)-com.x,b=shape.lo.y+(k&2?(shape.ny-1)*shape.step-1.3f:1.3f)-com.y,c=shape.lo.z+(k&4?(shape.nz-1)*shape.step-1.3f:1.3f)-com.z;r=std::max(r,std::sqrt(a*a+b*b+c*c));}
        h.radius=r;h.c=make_float3(float(x-SeaL*std::floor(x/SeaL)),float(y),float(z-SeaL*std::floor(z/SeaL)));
        axes(h.ax,h.ay,h.az);
        // The water needs the speed at the end of the step. Guess that it keeps changing as it did.
        h.v=add(v,dv);h.w=add(w,dw);
        return h;
    }
    // push comes from a step that already felt the guessed speed. Treating the
    // water the hull must shove aside as extra mass keeps a light boat stable,
    // and cancels out once the guess is right.
    void react(const float* push,float dt){
        float3 A[3];axes(A[0],A[1],A[2]);
        wet=std::min(1.f,push[6]/60.f);
        const float s=.06f+wet;
        const float em[3]={14.f*s,170.f*s,100.f*s},ej[3]={170.f*s,900.f*s,1500.f*s};
        const float J[3]={inertia.x,inertia.y,inertia.z};
        float3 I=make_float3(push[0],push[1]-mass*SeaGravity*dt,push[2]),T=make_float3(push[3],push[4],push[5]);
        float3 nv=make_float3(0,0,0),nw=nv;
        float wb[3]={dot(w,A[0]),dot(w,A[1]),dot(w,A[2])};
        const float gyro[3]={(J[2]-J[1])*wb[1]*wb[2]*dt,(J[0]-J[2])*wb[2]*wb[0]*dt,(J[1]-J[0])*wb[0]*wb[1]*dt};
        for(int k=0;k<3;k++){
            nv=add(nv,mul(A[k],(dot(I,A[k])+em[k]*dot(dv,A[k]))/(mass+em[k])));
            nw=add(nw,mul(A[k],(dot(T,A[k])-gyro[k]+ej[k]*dot(dw,A[k]))/(J[k]+ej[k])));
        }
        dv=nv;dw=nw;v=add(v,dv);w=add(w,dw);
        // Friction along the planks, which the coarse grid cannot see.
        const float f=std::exp(-(.06f+.22f*wet)*dt),r=std::exp(-(.4f+5.f*wet)*dt);
        v.x*=f;v.z*=f;w=mul(w,r);
        float sp=std::sqrt(dot(v,v)),sw=std::sqrt(dot(w,w));
        if(sp>140.f)v=mul(v,140.f/sp);
        if(sw>14.f)w=mul(w,14.f/sw);
        if(y<2.f){y=2.f;v.y=std::max(v.y,0.f);}
        if(y>SeaH-3.f){y=SeaH-3.f;v.y=std::min(v.y,0.f);}
    }
    static float3 cross(float3 a,float3 b){return make_float3(a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x);}
    float3 out(float3 p)const{float3 a,b,c;axes(a,b,c);return add(add(mul(a,p.x),mul(b,p.y)),mul(c,p.z));}
    // Rowing. ahead and turn run from -1 to 1. Turning rows harder on one side.
    void row(float ahead,float turn){
        oar[0].want=std::clamp(ahead+turn,-1.f,1.f);     // the port oar pushes the bow to starboard
        oar[1].want=std::clamp(ahead-turn,-1.f,1.f);
    }
    // As far as his arms and back go: blades towards the bow, towards the stern,
    // and the share of the stroke that pulls.
    static constexpr float Drive=.45f,Front=.60f,Back=-.48f;
    // Both oars through dt solver seconds of their stroke. One back moves two
    // oars, so while both are at work they keep time.
    void beat(float dt){
        const float wall=dt/TimeScale;
        float pace[2];bool busy[2];
        for(int k=0;k<2;k++){
            Oar& o=oar[k];busy[k]=std::fabs(o.want)>.05f;
            // A loaded blade slows the stroke down, as it does your back.
            pace[k]=(o.phase<Drive?1.f/(1.f+o.load*.55f):1.f)/1.55f;
        }
        const bool both=busy[0]&&busy[1],against=both&&oar[0].want*oar[1].want<0;
        if(both){
            const float mid=.5f*(pace[0]+pace[1]);float d=oar[0].phase-oar[1].phase;d-=std::rint(d);
            const float pull=std::clamp(2.5f*d,-.7f,.7f);pace[0]=mid*(1-pull);pace[1]=mid*(1+pull);
        }
        for(int k=0;k<2;k++){
            Oar& o=oar[k];
            // One hand pulls while the other pushes: shorter strokes.
            o.part+=((against?.85f:1.f)-o.part)*(1-std::exp(-wall*3.f));
            if(busy[k]||o.phase>0){o.phase+=wall*pace[k];if(o.phase>=1)o.phase=busy[k]?o.phase-1:0;}
        }
    }
    // Move an oar through its stroke for dt solver seconds. level: water height at its blade.
    void stroke(Oar& o,float level,float dt){
        const float wall=dt/TimeScale;
        const bool busy=std::fabs(o.want)>.05f;
        float s0=o.swing,d0=o.dip,target=0,lift=1.5f;
        o.ease+=((busy?1.f:0.f)-o.ease)*(1-std::exp(-wall*4.f));
        bool pull=false;
        if(busy||o.phase>0){
            auto soft=[](float t){t=std::clamp(t,0.f,1.f);return t*t*(3-2*t);};
            if(o.phase<Drive){float t=o.phase/Drive;target=Front+(Back-Front)*(.25f*t+.75f*soft(t));lift=t<.10f||t>.93f?.3f:-1.0f;pull=true;}
            else{float t=(o.phase-Drive)/(1-Drive);target=Back+(Front-Back)*soft(t*1.08f);lift=t>.93f?.35f:1.35f;}
            if(o.want<0)target=Front+Back-target;            // pushing: the same way round, backwards
            target=.5f*(Front+Back)+(target-.5f*(Front+Back))*o.part;
        }
        o.swing+=(target-o.swing)*(1-std::exp(-wall*(busy?26.f:5.f)));
        // Reach for the water wherever the boat has put the oarlock.
        float3 a,b,c;axes(a,b,c);
        const float cs=std::cos(o.swing),sn=std::sin(o.swing);
        float3 flat=add(mul(a,sn),mul(c,cs*o.side));
        float3 pin=out(make_float3(o.pin.x-com.x,o.pin.y-com.y,o.pin.z-com.z));
        float need=std::clamp((level+lift-(float(y)+pin.y))/BladeAt,-.80f,.5f);
        float R=std::sqrt(flat.y*flat.y+b.y*b.y)+1e-4f,dip=std::atan2(flat.y,std::max(.15f,b.y))-std::asin(std::clamp(need/R,-.95f,.95f));
        dip=std::clamp(dip,-.25f,.66f);                      // from his lap to his chest
        o.dip+=std::clamp((dip-o.dip)*(1-std::exp(-wall*18.f)),-wall*4.5f,wall*4.5f);
        o.twist+=((pull?0.f:1.f)-o.twist)*(1-std::exp(-wall*14.f));
        o.swingRate=(o.swing-s0)/dt;o.dipRate=(o.dip-d0)/dt;
        const float cd=std::cos(o.dip),sd=std::sin(o.dip);
        o.dir=add(mul(flat,cd),mul(b,-sd));
        float3 along=add(mul(a,cs),mul(c,-sn*o.side)),upper=add(mul(flat,sd),mul(b,cd));   // swing direction, and up from the shaft
        const float tw=o.twist*1.35f;
        o.face=add(mul(along,std::cos(tw)),mul(upper,std::sin(tw)));
        o.blade=add(pin,mul(o.dir,BladeAt));
    }
    // Water on a blade. felt: water velocity there and share under water.
    // Returns the impulse on the boat, stores what the water gets.
    float3 pullOn(Oar& o,const float* felt,float dt,OarBlade& give){
        float3 a,b,c;axes(a,b,c);
        o.under=felt[3];
        float3 pin=out(make_float3(o.pin.x-com.x,o.pin.y-com.y,o.pin.z-com.z)),arm=mul(o.dir,BladeAt);
        // Swing turns about the boat's upright axis, dip about the one along the shaft's side.
        float3 along=add(mul(a,std::cos(o.swing)),mul(c,-std::sin(o.swing)*o.side)),upper=add(mul(add(mul(a,std::sin(o.swing)),mul(c,std::cos(o.swing)*o.side)),std::sin(o.dip)),mul(b,std::cos(o.dip)));
        float3 own=add(mul(along,o.swingRate*BladeAt*std::cos(o.dip)),mul(upper,-o.dipRate*BladeAt));
        float3 u=add(add(v,cross(w,add(pin,arm))),own);
        float3 rel=make_float3(u.x-felt[0],u.y-felt[1],u.z-felt[2]);
        float vn=dot(rel,o.face),f=-.5f*1.9f*1.32f*std::fabs(vn)*vn*o.under;
        const float most=330.f*Newton;
        o.load=std::fabs(f)/most;f=std::clamp(f,-most,most);
        // A light blade cannot be thrown back harder than it came in.
        f=std::clamp(f,-std::fabs(vn)*mass*.30f/dt,std::fabs(vn)*mass*.30f/dt);
        float3 J=mul(o.face,f*dt);
        give.at=make_float3(float(x)+o.blade.x,float(y)+o.blade.y,float(z)+o.blade.z);give.impulse=mul(J,-1.f);give.reach=1.1f;
        // A lifted blade drips for a moment.
        o.wetness=o.under>.2f?1.f:o.wetness*std::exp(-dt*5.5f);
        give.drip=o.under<.05f?o.wetness:0.f;give.along=mul(o.dir,1.f);give.speed=u;
        give.stir=std::min(1.f,o.load*1.2f)*(o.under>.05f?1.f:0.f);
        return J;
    }
    // One frame of sea, fine zone and boat. level(x,z) is the drawn water height.
    template<class Level> void step(Sea& sea,Sea* zone,const SeaVolume& vol,float wall,Level level){
        sea.top=vol.data?vol.peak:0.f;
        if(!ready){seaStep(sea,wall);return;}
        const float whole=wall*TimeScale;
        const bool fine=zone&&zone->impl&&vol.data;
        const float* d=shape.d.data();
        if(!fine){
            OarBlade give[2];float3 J[2];beat(whole);
            for(int k=0;k<2;k++){stroke(oar[k],level(x+oar[k].blade.x,z+oar[k].blade.z),whole);J[k]=pullOn(oar[k],sea.felt+5*k,whole,give[k]);}
            move(whole);seaHull(sea,hull(),d);seaBlades(sea,give);seaStep(sea,wall);
            settle(sea.push,J,whole);return;
        }
        // The sea first, with the hull where it is about to be.
        {const double X=x,Y=y,Z=z;float Q[4]={q[0],q[1],q[2],q[3]};move(whole);seaHull(sea,hull(),d);x=X;y=Y;z=Z;for(int i=0;i<4;i++)q[i]=Q[i];}
        const OarBlade none[2]={};seaBlades(sea,none);
        seaStep(sea,wall,zone);
        constexpr int Parts=2;
        const float dt=whole/Parts;
        for(int n=0;n<Parts;n++){
            OarBlade give[2];float3 J[2];beat(dt);
            for(int k=0;k<2;k++){stroke(oar[k],level(x+oar[k].blade.x,z+oar[k].blade.z),dt);J[k]=pullOn(oar[k],zone->felt+5*k,dt,give[k]);}
            move(dt);seaHull(*zone,hull(),d);seaBlades(*zone,give);zone->keel=float(y)-3.6f;
            // Look a little astern, where the wake is.
            float3 a,b,c;axes(a,b,c);float l=std::sqrt(a.x*a.x+a.z*a.z)+1e-3f;
            trail=add(trail,mul(add(make_float3(-a.x/l*2.6f,0,-a.z/l*2.6f),mul(trail,-1.f)),1-std::exp(-dt*3.f)));
            double cx=x+trail.x,cz=z+trail.z;
            zoneStep(*zone,sea,vol,make_float3(float(cx-SeaL*std::floor(cx/SeaL)),0,float(cz-SeaL*std::floor(cz/SeaL))),wall/Parts);
            settle(zone->push,J,dt);
        }
    }
    float3 trail{};
    void settle(const float* push,const float3* J,float dt){
        float p[8];for(int i=0;i<8;i++)p[i]=push[i];
        for(int k=0;k<2;k++){float3 t=cross(oar[k].blade,J[k]);p[0]+=J[k].x;p[1]+=J[k].y;p[2]+=J[k].z;p[3]+=t.x;p[4]+=t.y;p[5]+=t.z;}
        react(p,dt);
    }
    // How the renderer should place an oar. Its model runs along X, flat side up.
    void oarAxes(int k,float3& o,float3& ax,float3& ay,float3& az)const{
        const Oar& r=oar[k];float3 pin=out(make_float3(r.pin.x-com.x,r.pin.y-com.y,r.pin.z-com.z));
        o=make_float3(float(x)+pin.x,float(y)+pin.y,float(z)+pin.z);ax=r.dir;ay=r.face;az=cross(ax,ay);
    }
    float upright()const{float3 a,b,c;axes(a,b,c);return b.y;}
};
