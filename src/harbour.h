#pragma once
#include "boat.h"
#include "rock.h"
#include "view.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
// Where the boat meets the island: the island's own water, the rock, the landing and
// the lines that hold the boat there.
struct Harbour {
    // The boat's place at the landing, seen from the island, and how close the boat has to be for real water there.
    static constexpr float BerthX=-24.8f,BerthZ=51.6f,Awake=215.f,Asleep=240.f;
    Sea patch;RockGrid rock;
    double x=0,z=0;                                  // the island in the world, and which way it lies
    float3 ax{0,0,-1},az{1,0,0};
    bool open=true;                                  // false if the card has no memory for this water
    bool keep=true,carried=false;                    // it fades out; it carries the boat
    bool moored=false,beside=false;                  // tied up; close enough to do so
    float age=0,tie=0,heading=0;
    double wasX=0,wasZ=0;
    double cornerX()const{return x+rock.x-.5*PatchL;}
    double cornerZ()const{return z+rock.z-.5*PatchL;}
    double berthX()const{return x+ax.x*BerthX+az.x*BerthZ;}
    double berthZ()const{return z+ax.z*BerthX+az.z*BerthZ;}
    float toRock(double X,double Y,double Z)const{       // far away where there is none
        X-=cornerX();Z-=cornerZ();
        return rock.d.empty()||X<1||Z<1||X>PatchL-1||Z>PatchL-1?99.f:rock.at(float(X),float(Y),float(Z));
    }
    static double edge(double X,double Z){return std::min(std::min(X,PatchL-X),std::min(Z,PatchL-Z));}
    // Height of the drawn water, and of the crests around a place. Close to the island its own water counts.
    bool inside(const SeaView& v,double X,double Z)const{return patch.impl&&v.blend>.5f&&v.shoal.n&&edge(X-cornerX(),Z-cornerZ())>9;}
    static float tile(double a){return float(a-SeaL*std::floor(a/SeaL));}
    float level(const SeaView& v,double X,double Z)const{return inside(v,X,Z)?v.shoal.height(float(X-cornerX()),float(Z-cornerZ())):v.look.height(tile(X),tile(Z));}
    float crest(const SeaView& v,double X,double Z,float r)const{return inside(v,X,Z)?v.shoal.highest(float(X-cornerX()),float(Z-cornerZ()),r):v.look.highest(tile(X),tile(Z),r);}
    // size: markers per cell side for the surf of the current setting, 0 for none. Whatever the
    // setting, there is real water when the boat is close, because the open sea would pass
    // through the rock. Throws if it does not fit in memory. True while it stays.
    void water(int size,const Boat& boat,const SeaView& v){
        if(rock.d.empty())size=0;
        else if(!size&&open&&boat.ready&&std::hypot(boat.x-x-rock.x,boat.z-z-rock.z)<(patch.impl?Asleep:Awake))size=3;
        keep=size>0||!patch.impl;
        if(patch.R==size||(!size&&v.blend>0))return;     // it fades out first
        cudaDeviceSynchronize();seaDestroy(patch);carried=false;age=0;keep=true;
        if(!size)return;
        try{
            patchCreate(patch,size,rock);wasX=x;wasZ=z;
            size_t room=0,all=0;cudaMemGetInfo(&room,&all);
            if(room<viewPatchBytes(size)+(size_t(400)<<20))throw std::runtime_error("Not enough video memory");
        }catch(...){seaDestroy(patch);throw;}
    }
    // Where that water is now, and whether it carries the boat.
    Boat::Shoal shoal(const Boat& boat,const SeaView& v,float wall){
        Boat::Shoal o;if(!patch.impl)return o;
        // The island keeps up with you, so it can slide over the sea. The water around it has to know.
        auto moved=[&](double now,double was){const double d=now-was;return float((d-SeaL*std::rint(d/SeaL))/(wall*TimeScale));};
        Patch& q=o.where;q.o=make_float3(float(x),SeaDepth+IslandHigh,float(z));q.ax=make_float3(1,0,0);q.az=make_float3(0,0,1);q.x=rock.x;q.z=rock.z;
        q.drift=make_float3(moved(x,wasX),0.f,moved(z,wasZ));wasX=x;wasZ=z;
        o.water=&patch;o.vol=viewShoal(v);o.x=cornerX();o.z=cornerZ();age+=wall;
        carried=boat.ready&&o.vol.data&&v.blend>=1.f&&age>1.f&&edge(boat.x-o.x,boat.z-o.z)>(carried?22.:26.);
        o.carries=carried;return o;
    }
    // Rock, landing and lines, once per picture. True when the landing has just come within reach.
    bool work(Boat& boat,float wall){
        boat.touch(rock,cornerX(),cornerZ(),wall);
        const double d=std::hypot(boat.x-berthX(),boat.z-berthZ());
        if(d>60)moored=false;
        const bool was=beside;beside=open&&d<(was?44:34);
        tie=std::clamp(tie+(moored?.8f:-2.f)*wall,0.f,1.f);
        if(tie>0)boat.moor(berthX(),berthZ(),heading,tie,wall);
        boat.tuck(rock,cornerX(),cornerZ(),wall,moored);
        return beside&&!was&&!moored;
    }
    void lines(const Boat& boat){                    // tie up, bow whichever way is closer, or cast off
        if(moored||!beside){moored=false;return;}
        float3 a,b,c;boat.axes(a,b,c);
        const float s=a.x*ax.x+a.z*ax.z<0?-1.f:1.f;heading=std::atan2(s*ax.z,s*ax.x);moored=true;
    }
    void letGo(){moored=false;tie=0;}
    // Rows there without you and ties up. For films and tests.
    void visit(const Boat& boat,float& ahead,float& turn){
        ahead=turn=0;if(moored)return;
        const double dx=berthX()+8*az.x-boat.x,dz=berthZ()+8*az.z-boat.z,d=std::hypot(dx,dz);
        if(beside&&d<7){lines(boat);return;}
        float3 a,b,c;boat.axes(a,b,c);
        float off=float(std::atan2(dz,dx))-std::atan2(a.z,a.x);off-=6.2831853f*std::rint(off/6.2831853f);
        turn=std::clamp(off*1.5f,-1.f,1.f);ahead=std::max(0.f,1.f-std::fabs(off)*1.2f)*(d<22?.6f:1.f);
    }
    // The two lines, from the bollard to the end of the boat next to it, and from the foot of
    // the railing to the other end.
    int ropes(const SeaPose& p,SeaLine* l)const{
        if(!moored)return 0;
        const float3 at[2]={make_float3(-31.8f,-14.4f,41.35f),make_float3(-19.7f,-13.7f,46.8f)};
        const bool bow=p.ax.x*ax.x+p.ax.z*ax.z<0;     // it points towards the bollard
        for(int k=0;k<2;k++){
            l[k].a=make_float3(float(x)+ax.x*at[k].x+az.x*at[k].z,SeaDepth+IslandHigh+at[k].y,float(z)+ax.z*at[k].x+az.z*at[k].z);
            const float side=(l[k].a.x-p.o.x)*p.az.x+(l[k].a.z-p.o.z)*p.az.z>0?1.f:-1.f;
            const float3 e=bow==(k==0)?make_float3(7.5f,4.02f,0.f):make_float3(-7.55f,3.2f,1.9f*side);
            l[k].b=make_float3(p.o.x+p.ax.x*e.x+p.ay.x*e.y+p.az.x*e.z,p.o.y+p.ax.y*e.x+p.ay.y*e.y+p.az.y*e.z,p.o.z+p.ax.z*e.x+p.ay.z*e.y+p.az.z*e.z);
            l[k].length=k==0?11.f:6.2f;
        }
        return 2;
    }
    // How much higher this water stands than the open sea at the same places, on average and away from the rock.
    float surplus(const SeaView& v)const{
        if(!patch.impl||!v.shoal.n)return 0;
        const float cell=v.shoal.texel;double sum=0;int n=0;
        for(int k=0;k<v.shoal.n;k++)for(int i=0;i<v.shoal.n;i++){
            const float X=(i+.5f)*cell,Z=(k+.5f)*cell;
            if(edge(X,Z)<14||rock.at(X,SeaDepth+7,Z)<9)continue;      // up there the seabed is too far down to count
            sum+=v.shoal.level[i+size_t(v.shoal.n)*k]-v.look.height(tile(cornerX()+X),tile(cornerZ()+Z));n++;
        }
        return n?float(sum/n):0;
    }
    // How far a camera behind the boat can go before there is rock in the way.
    float clear(double X,double Y,double Z,float3 way,float most)const{
        for(float d=2;d<most+1.5f;d+=.5f)if(toRock(X+way.x*d,Y+way.y*d,Z+way.z*d)<1.3f)return std::max(3.f,d-1.5f);
        return most;
    }
};
