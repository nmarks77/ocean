#pragma once
#include "boat.h"
#include <string>
// The old man at the oars. His skeleton is worked out here every frame: the
// hands go where the oar handles are, everything else follows. The graphics card
// then bends his skin to it.
// Works in metres with the bow along X and Z up. He sits facing the stern.
namespace pose {
struct V {double x=0,y=0,z=0;};
inline V operator+(V a,V b){return {a.x+b.x,a.y+b.y,a.z+b.z};}
inline V operator-(V a,V b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
inline V operator*(V a,double s){return {a.x*s,a.y*s,a.z*s};}
inline double dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
inline V cross(V a,V b){return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
inline double len(V a){return std::sqrt(dot(a,a));}
inline V unit(V a){const double l=len(a);return l>1e-12?a*(1/l):V{0,0,1};}
struct M {double m[9]={1,0,0,0,1,0,0,0,1};};         // rows
inline V operator*(const M& a,V p){return {a.m[0]*p.x+a.m[1]*p.y+a.m[2]*p.z,a.m[3]*p.x+a.m[4]*p.y+a.m[5]*p.z,a.m[6]*p.x+a.m[7]*p.y+a.m[8]*p.z};}
inline M operator*(const M& a,const M& b){M r;for(int i=0;i<3;i++)for(int j=0;j<3;j++)r.m[3*i+j]=a.m[3*i]*b.m[j]+a.m[3*i+1]*b.m[3+j]+a.m[3*i+2]*b.m[6+j];return r;}
inline M columns(V a,V b,V c){return {{a.x,b.x,c.x,a.y,b.y,c.y,a.z,b.z,c.z}};}
inline M flip(const M& a){return {{a.m[0],a.m[3],a.m[6],a.m[1],a.m[4],a.m[7],a.m[2],a.m[5],a.m[8]}};}
inline M turn(V n,double t){                         // about n by t
    n=unit(n);const double c=std::cos(t),s=std::sin(t),q=1-c;
    return {{c+q*n.x*n.x,q*n.x*n.y-s*n.z,q*n.x*n.z+s*n.y,q*n.x*n.y+s*n.z,c+q*n.y*n.y,q*n.y*n.z-s*n.x,q*n.x*n.z-s*n.y,q*n.y*n.z+s*n.x,c+q*n.z*n.z}};
}
inline M between(V a,V b){a=unit(a);b=unit(b);const V c=cross(a,b);const double s=len(c);return s<1e-8?M{}:turn(c,std::atan2(s,dot(a,b)));}
inline double curve(double x,const double* X,const double* Y,int n){if(x<=X[0])return Y[0];for(int i=1;i<n;i++)if(x<X[i])return Y[i-1]+(Y[i]-Y[i-1])*(x-X[i-1])/(X[i]-X[i-1]);return Y[n-1];}
// The middle joint of a limb from a to c. pole: the way it bends.
inline V bend(V a,V c,double l1,double l2,V pole){
    const V d=c-a,u=unit(d);const double L=std::min(len(d),(l1+l2)*.999),x=(l1*l1-l2*l2+L*L)/(2*L),h=std::sqrt(std::max(0.,l1*l1-x*x));
    return a+u*x+unit(pole-u*dot(pole,u))*h;
}
}
struct Keeper {
    static constexpr int Bones=49;
    static constexpr int Count=Bones;                // 5 down the middle, 22 on each side
    static constexpr double Grip=.57,Seat=.505,Floor=.125;     // hands on the shaft, from the oarlock
    bool ready=false;
    float bones[Bones*12]{};                         // rest to boat, for every bone of the model, in sea units
    float3 eye{};                                    // between his eyes, in the boat
    double miss=0;                                   // how far a hand is off its handle, in metres
    void load(const MeshModel& m,const Boat& b){
        if(m.bones.size()!=size_t(Bones))throw std::runtime_error("OldMan.glb has an unexpected skeleton.");
        auto at=[&](const std::string& n){const float3* p=m.spot(n.c_str());if(!p)throw std::runtime_error("OldMan.glb has no bone "+n+".");return pose::V{p->x/MeshScale,-p->z/MeshScale,p->y/MeshScale};};
        static const char* mid[]={"hips","spine","chest","neck","head"};
        for(int i=0;i<Count;i++){
            std::string n;
            if(i<5)n=mid[i];
            else{
                const int s=(i-5)/22,k=(i-5)%22;static const char* limb[]={"clavicle","upperarm","forearm","hand","thigh","shin","foot"};
                n=k<7?limb[k]:"finger"+std::to_string((k-7)/3+1)+"-"+std::to_string((k-7)%3+1);n+=s?".R":".L";
                if(k==9||k==15)tip[s][k==15]=at(n+".tip");
            }
            rest[i]=at(n);slot[i]=-1;for(int j=0;j<Bones;j++)if(m.bones[j]==n)slot[i]=j;
            if(slot[i]<0)throw std::runtime_error("OldMan.glb does not use its bone "+n+".");
        }
        for(int k=0;k<2;k++)pin[k]=metres(b.oar[k].pin);
        ready=true;
        // Rowing halfway through a pull. His ray tracing tree is built in this pose.
        const float s[2]={.08f,.08f},d[2]={.08f,.08f};solve(s,d,pose::V{0,0,1},0,0,false);
    }
    void update(const Boat& b,float wall,bool headless){
        // He balances against the rolling, a little late. up: the real up, seen from the boat.
        float3 x,y,z;b.axes(x,y,z);
        const pose::V now{x.y,-z.y,y.y};const double k=1-std::exp(-wall*4.);
        up=pose::unit(up+(now-up)*k);if(up.z<.2)up=pose::unit(pose::V{up.x,up.y,.2});
        clock+=wall;
        // His eyes wander, and now and then he looks past his shoulder to see where he is going.
        auto wave=[&](double p,double f){return std::sin(clock*6.2831853/p+f);};
        const double busy=std::max(b.oar[0].ease*std::fabs(b.oar[0].want),b.oar[1].ease*std::fabs(b.oar[1].want));
        double glance=std::fmod(clock,17.);glance=busy>.1&&glance>13?std::sin((glance-13)/4*3.14159265):0.;glance*=glance;
        look+=(.10*wave(7.3,0)+.07*wave(3.1,2)+.52*glance-look)*(1-std::exp(-wall*5.));
        const float s[2]={b.oar[0].swing,b.oar[1].swing},d[2]={b.oar[0].dip,b.oar[1].dip};
        solve(s,d,up,look,.03*wave(5.7,1)-.06*glance,headless);
    }
    // swing and dip of the port and the starboard oar.
    void solve(const float* swing,const float* dip,pose::V upright,double yaw,double nod,bool headless){
        // If an arm is too short, his back helps out.
        double more=0;
        for(int k=0;k<4;k++){fit(swing,dip,upright,yaw,nod,headless,more);if(miss<.004)break;more+=1.5*miss;}
    }
    // On his feet: where his hips are, which way every part looks, and where his ankles have to be.
    struct Stand {
        pose::V hip,ankle[2],knee[2],left;pose::M hips,spine,chest,neck,head,foot[2];   // hip: between the leg joints
        double swing[2]{},bend[2]{},wide[2]{},seat=0;                                   // arms: forward, elbow, outward. seat: how much of him still sits
    };
    pose::V spotOf(int s,int k)const{return s<0?middle():rest[limb(s,k)];}
    pose::V middle()const{return pose::operator*(pose::operator+(rest[thigh(0)],rest[thigh(1)]),.5);}
    static pose::M bodyOf(const pose::M& a){return a;}
    // r, o: how the boat lies, as long as a part of him still sits in it.
    void stand(const Stand& a,const pose::M& r,pose::V o,bool headless){
        using namespace pose;
        // Where he would sit right now, for the way up and down.
        static thread_local M R1[Count];static thread_local V h1[Count];
        const bool both=a.seat>0;if(both)for(int i=0;i<Count;i++){R1[i]=r*Rs[i];h1[i]=r*hs[i]+o;}
        auto mid=[&](int i,const M& m){return both?slerp(m,R1[i],a.seat):m;};
        V hip=a.hip;if(both)hip=hip+(h1[0]+R1[0]*(middle()-rest[0])-hip)*a.seat;
        R[0]=mid(0,a.hips);h[0]=hip-R[0]*(middle()-rest[0]);
        set(1,0,mid(1,a.spine));set(2,1,mid(2,a.chest));set(3,2,mid(3,a.neck));set(4,3,mid(4,a.head));
        miss=0;
        for(int s=0;s<2;s++){
            const double way=s?-1:1;const V fw=cross(a.left,{0,0,1});
            const int cl=limb(s,0),ua=limb(s,1),fa=limb(s,2),hd=limb(s,3),th=limb(s,4),sh=limb(s,5),ft=limb(s,6);
            set(cl,2,mid(cl,a.chest));
            const M up=turn(fw,-way*a.wide[s])*turn(a.left,-a.swing[s])*a.chest,low=turn(a.left,-a.bend[s])*up;
            set(ua,cl,mid(ua,up));set(fa,ua,mid(fa,low));
            // Palms towards his legs, fingers together and a little curled.
            auto fi=[&](int i,int j){return limb(s,7+3*(i-1)+j-1);};
            const V k=(rest[fi(2,1)]+rest[fi(3,1)]+rest[fi(4,1)])*(1./3),f0=unit(k-rest[hd]);V c0=rest[fi(2,1)]-rest[fi(5,1)];c0=unit(c0-f0*dot(c0,f0));V p0=cross(f0,c0);if(dot(p0,tip[s][1]-rest[fi(3,1)])<0)p0=p0*-1;
            const M palm=low*turn({0,0,1},way*.55);set(hd,fa,mid(hd,palm));
            static const double in[]={0,-.10,-.15,.04,.17,.27},curl[]={0,.20,.50,.80};
            for(int i=1;i<6;i++)for(int j=1;j<4;j++){const int f=fi(i,j);const M c=palm*turn(cross(f0,c0),in[i])*turn(cross(f0,p0),curl[j]*(i==1?.25:.75+.08*i));set(f,j==1?hd:f-1,mid(f,c));}
            const V top=h[0]+R[0]*(rest[th]-rest[0]);V an=a.ankle[s];
            const V kn=bend(top,an,len(rest[sh]-rest[th]),len(rest[ft]-rest[sh]),a.knee[s]);
            aim(th,0,rest[sh]-rest[th],kn-top,R[0]);aim(sh,th,rest[ft]-rest[sh],an-(h[th]+R[th]*(rest[sh]-rest[th])),R[th]);
            set(ft,sh,a.foot[s]);miss=std::max(miss,len(h[ft]-an));
        }
        give(headless);
    }
private:
    pose::M Rs[49];pose::V hs[49];                   // how he sits
    static pose::M slerp(const pose::M& a,const pose::M& b,double t){
        using namespace pose;const M d=b*flip(a);const double c=std::clamp((d.m[0]+d.m[4]+d.m[8]-1)*.5,-1.,1.),w=std::acos(c);
        if(w<1e-5)return a;
        V n{d.m[7]-d.m[5],d.m[2]-d.m[6],d.m[3]-d.m[1]};if(len(n)<1e-7)return t<.5?a:b;
        return turn(n,w*t)*a;
    }
    void fit(const float* swing,const float* dip,pose::V upright,double yaw,double nod,bool headless,double more){
        using namespace pose;
        const V Y{0,1,0};const M Z=turn({0,0,1},-1.57079632679);              // the model faces -Y
        // Facing the stern, his left hand holds the starboard oar.
        V at[2],out[2];double gx[2];
        for(int s=0;s<2;s++){const int k=1-s;const double a=swing[k],e=dip[k],side=s?1.:-1.;at[s]=pin[k];out[s]={std::sin(a)*std::cos(e),side*std::cos(a)*std::cos(e),-std::sin(e)};gx[s]=(at[s]-out[s]*Grip).x-seatX;}
        const double most=std::min(gx[0],gx[1]),reach=.4*.5*(gx[0]+gx[1])+.6*most;      // negative: ahead of him
        static const double LX[]={.15,.45,.95},LY[]={-.24,.02,.60};
        const double low=std::max(0.,.80-.5*((at[0]-out[0]*Grip).z+(at[1]-out[1]*Grip).z));      // handles down in his lap
        const double lean=curve(-reach,LX,LY,3)+1.5*low+more,twist=std::asin(std::clamp(.42*(gx[0]-gx[1])/.38,-.55,.55));
        const double off=std::min(.40,std::acos(std::clamp(upright.z,-1.,1.)));const V tilt=cross({0,0,1},upright);
        auto level=[&](double k){return len(tilt)>1e-6?turn(tilt,off*k):M{};};
        auto body=[&](double pitch,double k,double t){return level(k)*turn({0,0,1},twist*t)*turn(Y,pitch)*Z;};
        const M R0=turn(Y,-lean*.35)*Z;const V hip{seatX,0,Seat+.098},th=(rest[thigh(0)]+rest[thigh(1)])*.5;
        R[0]=R0;h[0]=hip-R0*(th-rest[0]);
        set(1,0,body(-lean*.75-.05,.20,.35));set(2,1,body(-lean*1.08-.12,.42,1.));
        set(3,2,body(-lean*.75-.02,.55,.5));set(4,3,level(.75)*turn({0,0,1},yaw+twist*.15)*turn(Y,-lean*.18+.03+nod)*Z);
        miss=0;
        for(int s=0;s<2;s++){
            const double side=s?1.:-1.;const V g=at[s]-out[s]*Grip,u=out[s]*-1;   // u: along the shaft to its end
            V to=V{-1,0,-.10}-u*dot({-1,0,-.10},u);to=unit(to);
            V top=cross(u,to);if(top.z<=0)top=top*-1;
            to=unit(to*std::cos(.35)+top*std::sin(.35));top=cross(u,to);if(top.z<=0)top=top*-1;
            const int hand=limb(s,3);auto f=[&](int i,int j){return limb(s,7+3*(i-1)+j-1);};
            // At rest: along the fingers, out of the back of the hand, across it.
            const V k=(rest[f(2,1)]+rest[f(3,1)]+rest[f(4,1)])*(1./3),f0=unit(k-rest[hand]);V c0=rest[f(2,1)]-rest[f(5,1)];c0=unit(c0-f0*dot(c0,f0));
            V n0=cross(c0,f0);if(dot(n0,tip[s][1]-rest[f(3,1)])>=0)n0=n0*-1;
            const M Rh=columns(to,top,cross(to,top))*flip(columns(f0,n0,cross(f0,n0)));
            const V wrist=g-to*(len(k-rest[hand])*.98)+top*.030;
            const int cl=limb(s,0),ua=limb(s,1),fa=limb(s,2);
            // The shoulder comes along with the arm.
            const V neck=h[2]+R[2]*(rest[cl]-rest[2]),still=R[2]*(rest[ua]-rest[cl]);static const double SX[]={.3,.95},SY[]={-.03,.055};
            aim(cl,2,rest[ua]-rest[cl],still+V{-curve(-gx[s],SX,SY,2),0,0},R[2]);
            const V sh=h[cl]+R[cl]*(rest[ua]-rest[cl]);const V el=bend(sh,wrist,len(rest[fa]-rest[ua]),len(rest[hand]-rest[fa]),{.25,side*.75,-.75});
            aim(ua,cl,rest[fa]-rest[ua],el-sh,R[cl]);const V eh=h[ua]+R[ua]*(rest[fa]-rest[ua]);
            aim(fa,ua,rest[hand]-rest[fa],wrist-eh,R[ua]);set(hand,fa,Rh);
            // Never let go of the oar: what the arm cannot reach, the wrist gives.
            miss=std::max(miss,len(h[hand]-wrist));h[hand]=wrist;
            const double way=dot(cross(u,to),top)<0?1:-1;static const double curl[]={1.05,1.35,.75};
            for(int i=2;i<6;i++){double t=0;for(int j=1;j<4;j++){t+=curl[j-1];set(f(i,j),j==1?hand:f(i,j-1),turn(u,way*t)*Rh);}}
            const V thumb[3]={to*.30-top*.72+u*.45,to*.85-top*.45+u*.15,to-top*.02};
            for(int j=1;j<4;j++)aim(f(1,j),j==1?hand:f(1,j-1),(j<3?rest[f(1,j+1)]:tip[s][0])-rest[f(1,j)],thumb[j-1],Rh);
            // Legs braced against the floor.
            const int t=limb(s,4),n=limb(s,5),o=limb(s,6);const V hj=h[0]+R[0]*(rest[t]-rest[0]),an{-.86,side*.17,Floor+.115};
            const V kn=bend(hj,an,len(rest[n]-rest[t]),len(rest[o]-rest[n]),{-.2,side*.28,1.});
            aim(t,0,rest[n]-rest[t],kn-hj,R0);aim(n,t,rest[o]-rest[n],an-(h[t]+R[t]*(rest[n]-rest[t])),R[t]);
            set(o,n,turn(Y,.10)*turn({0,0,1},side*-.05)*Z);
        }
        for(int i=0;i<Count;i++){Rs[i]=R[i];hs[i]=h[i];}
        give(headless);
    }
    void give(bool headless){
        using namespace pose;
        const V e=h[4]+R[4]*(V{0,-.125,1.705}-rest[4]);eye=make_float3(float(e.x*MeshScale),float(e.z*MeshScale),float(-e.y*MeshScale));
        for(int i=0;i<Count;i++){
            const M& a=R[i];float* b=bones+12*slot[i];
            const double c=i==4&&headless?1e-4:1.;                // seen from his own eyes his head would be in the way
            // From (x, y, z up) to the sea's (x, up, -y).
            const double q[9]={a.m[0],a.m[2],-a.m[1],a.m[6],a.m[8],-a.m[7],-a.m[3],-a.m[5],a.m[4]};
            const V r=rest[i],p=h[i];const double r_[3]={r.x*MeshScale,r.z*MeshScale,-r.y*MeshScale},p_[3]={p.x*MeshScale,p.z*MeshScale,-p.y*MeshScale};
            for(int j=0;j<3;j++){for(int k=0;k<3;k++)b[4*j+k]=float(c*q[3*j+k]);b[4*j+3]=float(p_[j]-c*(q[3*j]*r_[0]+q[3*j+1]*r_[1]+q[3*j+2]*r_[2]));}
        }
    }
    static constexpr double seatX=-.239;
    pose::V rest[Count],tip[2][2],pin[2],h[Count],up{0,0,1};pose::M R[Count];
    int slot[Count]{};double clock=0,look=0;
    static pose::V metres(float3 p){return {p.x/MeshScale,-p.z/MeshScale,p.y/MeshScale};}
    static int limb(int s,int k){return 5+22*s+k;}
    static int thigh(int s){return limb(s,4);}
    void set(int b,int parent,const pose::M& r){h[b]=pose::operator+(h[parent],pose::operator*(R[parent],pose::operator-(rest[b],rest[parent])));R[b]=r;}
    void aim(int b,int parent,pose::V along,pose::V way,const pose::M& base){set(b,parent,pose::operator*(pose::between(pose::operator*(base,along),way),base));}
};
