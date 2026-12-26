#pragma once
#include "keeper.h"
#include "view.h"
#include <vector>
// The old man on his feet: the ground he can stand on, where his boots go, and how he
// gets out of the boat and back. All of it in metres in the island's own axes, Z up, so
// it does not matter where in the endless sea the island lies.
// What the models look like from above, on a grid of three centimetres.
struct Ground {
    static constexpr double Cell=.03,X0=-15.,Y0=-14.5;static constexpr int W=1240,D=940;
    static constexpr float None=-99.f;
    std::vector<float> top;                          // the highest thing that carries him
    std::vector<unsigned char> wall;                 // the house stands here
    bool ready()const{return !top.empty();}
    // Grass and seaweed are painted from a thin strip of the lawn's sheet. They carry nobody, and no water stops at them.
    static bool blade(const MeshModel& m,size_t i){const float* u=m.corners[i].uv;const float v=std::max({u[1],u[3],u[5]});return m.mats[m.tris[i].mat].kind==KindLawn&&v<.0145f&&v>0;}
    void build(const MeshModel& island,const MeshModel& house){
        top.assign(size_t(W)*D,None);wall.assign(size_t(W)*D,0);
        auto each=[&](const MeshModel& m,auto keep,auto put){
            for(size_t i=0;i<m.tris.size();i++){
                const MeshTri& t=m.tris[i];if(!keep(i))continue;
                const float3 p[3]={t.a,make_float3(t.a.x+t.e1.x,t.a.y+t.e1.y,t.a.z+t.e1.z),make_float3(t.a.x+t.e2.x,t.a.y+t.e2.y,t.a.z+t.e2.z)};
                double x[3],y[3],z[3];for(int k=0;k<3;k++){x[k]=(p[k].x/MeshScale-X0)/Cell-.5;y[k]=(-p[k].z/MeshScale-Y0)/Cell-.5;z[k]=p[k].y/MeshScale;}
                const double area=(x[1]-x[0])*(y[2]-y[0])-(x[2]-x[0])*(y[1]-y[0]);if(std::fabs(area)<1e-9)continue;
                const int i0=std::max(0,int(std::ceil(std::min({x[0],x[1],x[2]})))),i1=std::min(W-1,int(std::floor(std::max({x[0],x[1],x[2]})))),j0=std::max(0,int(std::ceil(std::min({y[0],y[1],y[2]})))),j1=std::min(D-1,int(std::floor(std::max({y[0],y[1],y[2]}))));
                for(int j=j0;j<=j1;j++)for(int q=i0;q<=i1;q++){
                    const double b=((q-x[0])*(y[2]-y[0])-(x[2]-x[0])*(j-y[0]))/area,c=((x[1]-x[0])*(j-y[0])-(q-x[0])*(y[1]-y[0]))/area;
                    if(b<-1e-4||c<-1e-4||b+c>1.0001)continue;
                    put(size_t(q)+size_t(W)*j,float(z[0]+b*(z[1]-z[0])+c*(z[2]-z[0])));
                }
            }
        };
        // Posts, ropes and rings share a part of that sheet with the flagstones, which are the only wide flat things there.
        each(island,[&](size_t i){
            if(blade(island,i))return false;
            const MeshTri& t=island.tris[i];const float* u=island.corners[i].uv;
            if(island.mats[t.mat].kind!=KindLawn||std::max({u[1],u[3],u[5]})>.2560f)return true;
            const float3 n=make_float3(t.e1.y*t.e2.z-t.e1.z*t.e2.y,t.e1.z*t.e2.x-t.e1.x*t.e2.z,t.e1.x*t.e2.y-t.e1.y*t.e2.x);const float l=std::sqrt(n.x*n.x+n.y*n.y+n.z*n.z);
            return std::fabs(n.y)>.9f*l&&l>.05f;
        },[&](size_t c,float z){top[c]=std::max(top[c],z);});
        each(house,[](size_t){return true;},[&](size_t c,float z){if(z>top[c]+.22f&&z<top[c]+1.8f)wall[c]=1;});
        // Walls are upright and hardly show from above, so walk along their edges as well.
        for(const MeshTri& t:house.tris)for(int e=0;e<3;e++){
            auto at=[&](int k){return make_float3(t.a.x+(k==1?t.e1.x:k==2?t.e2.x:0),t.a.y+(k==1?t.e1.y:k==2?t.e2.y:0),t.a.z+(k==1?t.e1.z:k==2?t.e2.z:0));};
            const float3 a=at(e),b=at((e+1)%3);const int n=1+int(std::hypot(b.x-a.x,b.z-a.z)/(MeshScale*Cell));
            const float lo=std::min(a.y,b.y)/MeshScale,hi=std::max(a.y,b.y)/MeshScale;if(lo>1.8f||hi<.2f||n>400)continue;
            for(int k=0;k<=n;k++){const float s=float(k)/n;const int i=int((( a.x+(b.x-a.x)*s)/MeshScale-X0)/Cell),j=int((-(a.z+(b.z-a.z)*s)/MeshScale-Y0)/Cell);if(i>=0&&j>=0&&i<W&&j<D){const size_t c=size_t(i)+size_t(W)*j;if(hi>top[c]+.25f)wall[c]=1;}}
        }
        // Pinholes between stones.
        for(int pass=0;pass<2;pass++){auto a=top;for(int j=1;j<D-1;j++)for(int i=1;i<W-1;i++){const size_t c=size_t(i)+size_t(W)*j;float s=None;for(size_t q:{c-1,c+1,c-W,c+W})s=std::max(s,a[q]);if(a[c]<s-1.f){int n=0;for(size_t q:{c-1,c+1,c-W,c+W})n+=a[q]>s-.1f;if(n>=3)top[c]=s;}}}
    }
    size_t cell(double x,double y)const{const int i=std::clamp(int(std::floor((x-X0)/Cell)),0,W-1),j=std::clamp(int(std::floor((y-Y0)/Cell)),0,D-1);return size_t(i)+size_t(W)*j;}
    // Height of the ground. wide: the highest within that distance, so that a boot does not sink into a joint.
    float at(double x,double y,double wide=0)const{
        if(wide<=0)return top[cell(x,y)];
        float h=None;for(int k=0;k<9;k++){const double a=k*.785398,r=k==8?0:wide;h=std::max(h,top[cell(x+r*std::cos(a),y+r*std::sin(a))]);}return h;
    }
    // Is there room for him, coming from height z?
    bool room(double x,double y,double z,double sea)const{
        const float h=at(x,y,.05);if(h<sea+.30||h>z+.40||h<z-.45)return false;
        for(int k=0;k<12;k++){const double a=k*.5235988,c=std::cos(a),s=std::sin(a);
            if(wall[cell(x+.27*c,y+.27*s)]||wall[cell(x+.14*c,y+.14*s)])return false;
            const float q=at(x+.20*c,y+.20*s,.03);if(q<h-.42||q>h+.42)return false;}
        return true;
    }
};
struct Walker {
    enum {Aboard,Out,Ashore,In};                     // sitting in the boat, climbing out, on his feet, climbing in
    int state=Aboard;
    pose::V at{};                                    // his hips
    double heading=0,speed=0,look=0;                 // look: which way his head turns, seen from his body
    float stands=0;                                  // 0 seated coat, 1 the one that hangs
    float3 eye{};
    struct Step{float loud=0;pose::V at;int kind=0;} step;      // a boot that has just come down. kind: 0 stone, 1 grass, 2 wood
    bool ashore()const{return state!=Aboard;}
    // How boat and island lie to each other. Both given in the world, in sea units.
    struct Frame{pose::M r;pose::V o;pose::V operator()(pose::V p)const{return pose::operator+(pose::operator*(r,p),o);}};
    static Frame between(const SeaPose& boat,const SeaPose& land){
        // Metres with Z up on both sides: (x, y, z) here is (x, z, -y) there.
        const float3 a[3]={boat.ax,make_float3(-boat.az.x,-boat.az.y,-boat.az.z),boat.ay};
        auto in=[&](float3 v){auto d=[&](float3 q){return double(v.x)*q.x+double(v.y)*q.y+double(v.z)*q.z;};return pose::V{d(land.ax),-d(land.az),d(land.ay)};};
        Frame f;f.r=pose::columns(in(a[0]),in(a[1]),in(a[2]));
        f.o=pose::operator*(in(make_float3(boat.o.x-land.o.x,boat.o.y-land.o.y,boat.o.z-land.o.z)),1./MeshScale);return f;
    }
    // Is the landing beside the boat close enough to step over? Finds the spots for his boots.
    bool reach(const Ground& g,const Frame& f,double sea){
        for(int s=-1;s<=1;s+=2){
            const pose::V a=f({-.40,s*.60,.7}),b=f({-.40,s*1.60,.7});pose::V d{b.x-a.x,b.y-a.y,0};d=pose::unit(d);
            for(double r=.05;r<1.05;r+=.03){
                auto stone=[&](double q,double w){const float h=g.at(a.x+d.x*q-d.y*w,a.y+d.y*q+d.x*w,.03);return h>sea+.45&&h<sea+1.6&&std::fabs(h-g.at(a.x+d.x*(q+.25),a.y+d.y*(q+.25),.03))<.10;};
                if(!stone(r,0)||!stone(r+.10,.1)||!stone(r+.10,-.1)||!stone(r+.5,0))continue;
                side=s;inland=std::atan2(d.y,d.x);
                // The boot that goes first ends up nearer to the bow.
                const pose::V bow=f({1,0,0}),o=f({0,0,0});const double w=(bow.x-o.x)*-d.y+(bow.y-o.y)*d.x>0?.115:-.115;
                auto put=[&](double q,double w){pose::V p{a.x+d.x*q-d.y*w,a.y+d.y*q+d.x*w,0};p.z=g.at(p.x,p.y,.04);return p;};
                spot[0]=put(r+.21,w);spot[1]=put(r+.24,-w);return true;
            }
        }
        return false;
    }
    void leave(){state=Out;t=0;settled=false;}
    // way: where to, in the island's axes, up to 1 long. face: where the camera looks.
    void update(Keeper& k,const Ground& g,const Frame& f,pose::V way,bool hurry,double face,double sea,float wall,bool headless){
        using namespace pose;step.loud=0;
        if(state==Aboard)return;
        const double dt=std::min<double>(wall,.05);clock+=dt;
        const M body=k.bodyOf(f.r);(void)body;
        if(state==Out||state==In){
            t=std::clamp(t+(state==Out?dt:-dt),0.,Long);climb(k,f);
            if(state==Out&&t>=Long){state=Ashore;heading=inland;for(int s=0;s<2;s++){foot[s].air=false;foot[s].since=1;}speed=0;}
            if(state==In&&t<=0){state=Aboard;stands=0;return;}
        }
        if(state==Ashore){
            stands=1;
            double wish=std::min(1.,std::hypot(way.x,way.y))*(hurry?1.75:1.05);
            if(back){                                 // to the edge of the landing, and round with his face to the steps
                const V m=(spot[0]+spot[1])*.5;const double dx=m.x-place.x,dy=m.y-place.y,l=std::hypot(dx,dy);
                patience+=dt;
                if(l>.07&&patience<9){way={dx/l,dy/l,0};wish=std::min(.85,.25+l*1.4);}
                else{way={};wish=0;const double off=wrap(inland-heading);heading+=std::clamp(off,-2.2*dt,2.2*dt);
                    if((std::fabs(off)<.08&&still>.35)||patience>12){state=In;back=false;t=Long;for(int s=0;s<2;s++)foot[s].air=false;}}
            }
            // Slower uphill and on steps, and before a turn.
            const double want=wish>.02?std::atan2(way.y,way.x):heading,off=wrap(want-heading);
            if(wish>.02)heading+=std::clamp(off,-(3.4+1.2*(speed<.3))*dt,(3.4+1.2*(speed<.3))*dt);
            heading=wrap(heading);
            const V d{std::cos(heading),std::sin(heading),0};
            const double steep=std::fabs(g.at(place.x+.45*d.x,place.y+.45*d.y,.05)-g.at(place.x-.15*d.x,place.y-.15*d.y,.05))/.60;
            wish*=std::max(0.,std::cos(std::min(1.5,std::fabs(off))))/(1+1.55*std::min(steep,1.2));
            speed+=(wish-speed)*(1-std::exp(-dt*(wish>speed?3.6:6.5)));if(speed<.01&&wish<.01)speed=0;
            if(speed>0){
                bool ok=false;
                for(double a:{0.,.45,-.45,.9,-.9,1.25,-1.25}){
                    const double c=std::cos(heading+a),s=std::sin(heading+a),v=speed*dt*std::cos(a),x=place.x+c*v,y=place.y+s*v;
                    if(!g.room(x+c*.03,y+s*.03,place.z,sea))continue;
                    vel=V{c,s,0}*(speed*std::cos(a));place.x=x;place.y=y;ok=true;break;
                }
                if(!ok){vel={};speed*=std::exp(-dt*12);}
                const float h=g.at(place.x,place.y,.05);place.z+=(h-place.z)*(1-std::exp(-dt*9));
            }else vel={};
            still=speed<.03?still+dt:0;
            feet(g,dt);
        }
        carry(k,f,face,dt,headless);
    }
    void board(){if(state==Ashore&&!back){back=true;patience=0;}}
    bool boarding()const{return back||state==In;}
    double off(const pose::V& p)const{return std::hypot(p.x-place.x,p.y-place.y);}
    pose::V edge()const{return pose::operator*(pose::operator+(spot[0],spot[1]),.5);}
    pose::V place{};                                 // the ground under him
private:
    static constexpr double Long=5.6,Ankle=.103,Leg=.874;
    struct Boot{pose::V at,from,to;double yaw=0,yaw0=0,yaw1=0,lift=0,u=0,time=.5,heel=0,heel0=0,since=1;bool air=false;} foot[2];   // at: on the ground, below the ankle
    double t=0,clock=0,still=0,patience=0,inland=0;int side=1;pose::V spot[2],vel{};bool back=false,settled=false;
    double hipZ=0,hipV=0;pose::V hip{};double lean=0,arm[2]{},seat=1,sway=0;
    static double wrap(double a){return a-6.283185307179586*std::rint(a/6.283185307179586);}
    static double soft(double a,double b,double x){x=std::clamp((x-a)/(b-a),0.,1.);return x*x*(3-2*x);}
    pose::V home(int s,pose::V p,double h)const{const double w=s?-.105:.105;return {p.x-std::sin(h)*w,p.y+std::cos(h)*w,0};}      // 0 is his left
    // A spot near p where the whole sole finds stone: heel, ball and toes on one step.
    static pose::V footing(const Ground& g,pose::V p,double yaw,double room){
        const double c=std::cos(yaw),s=std::sin(yaw);double best=1e9;pose::V b=p;
        for(int k=0;k<=8;k++)for(int q=-1;q<=1;q+=2){
            const double d=q*k*room/8,x=p.x+c*d,y=p.y+s*d;double lo=1e9,hi=-1e9;
            for(double e:{-.07,.0,.07,.135,.19}){const double h=g.at(x+c*e,y+s*e,.025);lo=std::min(lo,h);hi=std::max(hi,h);}
            const double cost=std::max(0.,hi-lo-.015)*9+std::fabs(d)*1.1;if(cost<best){best=cost;b={x,y,hi>lo+.09?hi-.0:.5*(hi+lo)+.5*std::min(hi-lo,.03)};}
        }
        return b;
    }
    void feet(const Ground& g,double dt){
        using namespace pose;
        const bool goes=speed>.06;const double T=std::clamp(.56-.13*speed,.33,.52),both=.07;
        for(Boot& b:foot)if(!b.air)b.since+=dt;
        for(int s=0;s<2;s++){
            Boot& b=foot[s];if(!b.air)continue;
            b.u=std::min(1.,b.u+dt/b.time);
            if(b.u<.62){                              // it can still change its mind
                const double rest=(1-b.u)*b.time;V p=place+vel*(rest+(goes?.5*(T+2*both):0));b.yaw1=heading+(s?-.12:.12);
                b.to=footing(g,home(s,p,heading),b.yaw1,goes?.13:.05);
            }
            if(b.u>=1){b.air=false;b.at=b.to;b.yaw=b.yaw1;b.since=0;b.heel=0;step.loud=float(std::min(1.,.35+.45*speed));step.at=b.at;step.kind=b.at.z>-.09?1:0;}
        }
        if(foot[0].air||foot[1].air)return;
        // Whose turn is it? The one that is farther behind, or farther from where it should stand.
        int s=0;double worst=-1;
        for(int k=0;k<2;k++){const V q=home(k,place,heading);const double dx=q.x-foot[k].at.x,dy=q.y-foot[k].at.y,d=goes?dx*std::cos(heading)+dy*std::sin(heading)+.02*(foot[k].since>foot[1-k].since):std::hypot(dx,dy)+.25*std::fabs(wrap(heading-foot[k].yaw+(k?.12:-.12)));if(d>worst){worst=d;s=k;}}
        if(goes?std::min(foot[0].since,foot[1].since)<both*(speed<.7?1.5:1):worst<.085)return;
        Boot& b=foot[s];b.air=true;b.u=0;b.time=goes?T:.42;b.from=b.at;b.yaw0=b.yaw;b.heel0=b.heel;b.yaw1=heading+(s?-.12:.12);
        b.to=footing(g,home(s,place+vel*(b.time+(goes?.5*(T+2*both):0)),heading),b.yaw1,goes?.13:.05);
        b.lift=.045+.025*speed;
    }
    // Out of the boat: up, round, onto the bench, onto the rail, and over. Backwards it is the way in.
    void climb(Keeper& k,const Frame& f){
        using namespace pose;(void)k;
        struct Key{double a,b;int who;V p;double yaw;};
        const double aft=std::atan2(f.r.m[3]*-1,f.r.m[0]*-1),out=inland;   // he sits facing the stern
        const int one=side<0?0:1,two=1-one;
        const V on[2]={spot[0],spot[1]};
        const Key keys[]={{1.25,1.70,one,f({-.55,side*.25,.125}),out},{1.75,2.20,two,f({-.77,side*.21,.125}),out},{2.35,2.95,one,f({-.25,side*.37,.505}),out},{3.10,3.75,two,f({-.50,side*.70,.755}),out},{3.90,4.55,one,on[0],out},{4.70,5.30,two,on[1],out}};
        for(int s=0;s<2;s++){
            Boot& b=foot[s];const double w=s?-.12:.12;
            V p=f({-.86,(s?1.:-1.)*.17,.125});double yaw=aft+w;b.air=false;b.heel=0;b.u=0;
            for(const Key& q:keys){
                if(q.who!=s||t<=q.a)continue;
                const double u=std::min(1.,(t-q.a)/(q.b-q.a)),e=soft(0,1,u);const V z=p;
                p=p+(q.p-p)*e;p.z=z.z+(q.p.z-z.z)*(q.p.z>z.z?soft(0,.62,u):soft(.38,1,u))+.11*std::sin(3.14159265*std::pow(u,.8));yaw+=wrap(q.yaw+w-yaw)*e;
                if(u<1){b.air=true;b.u=state==In?1-u:u;b.from=state==In?q.p:z;b.to=state==In?z:q.p;}
            }
            b.at=p;b.yaw=b.yaw0=b.yaw1=yaw;b.since=1;
        }
        stands=float(soft(.15,1.25,t));seat=1-soft(.10,1.20,t);
        heading=aft+wrap(out-aft)*soft(1.10,2.25,t);
        const V m=(foot[0].at+foot[1].at)*.5;place=m;speed=0;vel={};
    }
    // The rest of him follows his feet.
    void carry(Keeper& k,const Frame& f,double face,double dt,bool headless){
        using namespace pose;
        const V d{std::cos(heading),std::sin(heading),0},l{-d.y,d.x,0};
        const bool climbs=state!=Ashore;
        double level,weight=0;V over;
        const int up=foot[0].air?0:foot[1].air?1:-1;
        if(up<0){level=.5*(foot[0].at.z+foot[1].at.z);over=(foot[0].at+foot[1].at)*.5;}
        else{
            const Boot &b=foot[up],&o=foot[1-up];const double u=b.u;
            level=.5*(b.from.z+o.at.z)+.5*(b.to.z-b.from.z)*u;weight=std::sin(3.14159265*u)*(up?1:-1);
            over=climbs?o.at+(b.at-o.at)*(.5*std::pow(std::fabs(2*u-1),1.5)):place;
        }
        if(!climbs)over=place;
        sway+=((climbs?0:weight*.026)-sway)*(1-std::exp(-dt*12));
        V want=over+l*sway;
        if(!settled){hip=want;hipZ=level+.955;hipV=0;settled=true;}
        const double drawn=1-std::exp(-dt*(climbs?7.5:30));hip.x+=(want.x-hip.x)*drawn;hip.y+=(want.y-hip.y)*drawn;
        // Swinging boots, clear of what they pass over.
        V ankle[2];double pitch[2];
        for(int s=0;s<2;s++){
            Boot& b=foot[s];
            if(b.air&&!climbs){
                const double u=b.u,e=soft(0,1,u);const V p=b.from+(b.to-b.from)*e;
                b.at={p.x,p.y,b.from.z+(b.to.z-b.from.z)*(b.to.z>b.from.z?soft(0,.55,u):soft(.40,1,u))+b.lift*4*u*(1-u)*(1.35-.7*u)};
                b.yaw=b.yaw0+wrap(b.yaw1-b.yaw0)*e;
                b.heel=b.heel0*(1-soft(0,.45,u))-std::min(.30,.24*speed)*soft(.45,.85,u)*(1-soft(.9,1,u)*.6);
            }else if(!b.air&&!climbs)b.heel=b.heel>0?b.heel:b.heel*std::exp(-dt*16);
            pitch[s]=b.heel;
        }
        // As high as his legs allow, a little bent.
        lean+=((climbs?.20:.085+.07*speed+(foot[0].at.z!=foot[1].at.z?std::min(.16,.6*std::fabs(foot[0].at.z-foot[1].at.z)):0))-lean)*(1-std::exp(-dt*4));
        const double yaw=(foot[0].at.x-foot[1].at.x)*d.x+(foot[0].at.y-foot[1].at.y)*d.y;     // left boot ahead of the right one
        const M turnTo=turn({0,0,1},heading+1.5707963267949);auto facing=[&](double y,double p,double r){return turn({0,0,1},y)*turn(l,p)*turn(d,r)*turnTo;};
        const M hips=facing(-std::clamp(yaw*.22,-.16,.16),lean*.35,climbs?0:weight*.045);
        double most=level+.958-(climbs?.03:0);
        const V joint0=hips*(k.spotOf(0,4)-k.spotOf(-1,0)),joint1=hips*(k.spotOf(1,4)-k.spotOf(-1,0));const V joints[2]={joint0,joint1};const double tall=k.spotOf(0,4).z-k.spotOf(-1,0).z;(void)tall;
        for(int s=0;s<2;s++){
            const Boot& b=foot[s];const double dx=hip.x+joints[s].x-b.at.x,dy=hip.y+joints[s].y-b.at.y,h=std::sqrt(std::max(.09,.9702*Leg*Leg-dx*dx-dy*dy));
            const double behind=dx*d.x+dy*d.y;const double give=b.air?.10*(1-soft(.45,1,b.u))+.02:behind>.05?std::min(.085,behind*.30):0;
            most=std::min(most,b.at.z+Ankle+give+h);
        }
        // hipZ is the height of the leg joints.
        const double pull=climbs?60:210,slow=climbs?14:26;hipV+=((most-hipZ)*pull-hipV*slow)*dt;hipZ+=hipV*dt;if(hipZ>most+.012){hipZ=most+.012;hipV=std::min(hipV,0.);}
        Keeper::Stand o;
        o.hip={hip.x,hip.y,hipZ};o.hips=hips;
        const double bow=climbs?std::sin(3.14159265*std::clamp((t-.05)/1.35,0.,1.))*.62:0;
        o.spine=facing(-std::clamp(yaw*.10,-.1,.1),lean*.8+bow*.5,-weight*.02);o.chest=facing(std::clamp(yaw*.16,-.13,.13),lean*1.25+bow,-weight*.03);
        double see=wrap(face-heading);see=std::fabs(see)<1.9&&!climbs?std::clamp(see,-.95,.95):0;look+=(see*.75-look)*(1-std::exp(-dt*3.2));
        const double idle=.05*std::sin(clock*.9)+.04*std::sin(clock*.37+2);
        o.neck=facing(look*.45,lean*.9+bow*.4+.05,0);o.head=facing(look+idle,.05+lean*.25-(climbs?-.22:0)+.03*std::sin(clock*.61),0);
        for(int s=0;s<2;s++){
            Boot& b=foot[s];const V fw{std::cos(b.yaw),std::sin(b.yaw),0};
            // The heel comes up when the leg gets too short.
            const V top=o.hip+o.hips*(k.spotOf(s,4)-k.middle());double p=pitch[s];
            auto rolled=[&](double p){const double c=std::cos(p),n=std::sin(p);const V ball=b.at+fw*.125;return p>=0?ball+fw*(-.125*c+Ankle*n)+V{0,0,.125*n+Ankle*c}:b.at+fw*(-.05*(1-c)+Ankle*n)+V{0,0,Ankle*c-.06*n*0.};};
            if(!b.air){double q=0;for(int i=0;i<16&&len(rolled(q)-top)>Leg*.985;i++)q+=.05;p=std::max(q,climbs?0.:std::min(p,q));b.heel=q>0?q:std::min(b.heel,0.);if(b.heel<0)p=b.heel;}
            ankle[s]=rolled(p);const M yawTo=turn({0,0,1},b.yaw+1.5707963267949+(s?.225:-.225));
            const V lf{-fw.y,fw.x,0};o.ankle[s]=ankle[s];o.foot[s]=turn(lf,p)*yawTo;o.knee[s]=fw*1.+l*((s?-1:1)*.10);
            // Arms swing against the legs.
            const double other=(foot[1-s].at.x-hip.x)*d.x+(foot[1-s].at.y-hip.y)*d.y;const double goal=climbs?.35*(1-seat)*(1-soft(4.6,5.4,t)):std::clamp(other*.95,-.42,.50)*std::min(1.,speed*1.6);
            arm[s]+=(goal-arm[s])*(1-std::exp(-dt*9));
            o.swing[s]=arm[s];o.bend[s]=.16+.50*std::max(0.,arm[s])+(climbs?.35*(1-seat)*(1-soft(4.6,5.4,t)):0);o.wide[s]=climbs?-.09+.30*(1-seat)*(1-soft(4.6,5.4,t)):-.03;
        }
        o.left=l;o.seat=climbs?seat:0;
        k.stand(o,f.r,f.o,headless);eye=k.eye;at={hip.x,hip.y,hipZ};
    }
};
