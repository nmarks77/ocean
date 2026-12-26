#pragma once
// Small building blocks for sound: dice, noise, filters and two ears.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <vector>
namespace sound {
constexpr float Rate=48000.f,Tau=6.2831853f;
constexpr int Ways=16;                               // directions of the world, from +X towards +Z
struct V3 {float x=0,y=0,z=0;};
inline V3 operator-(V3 a,V3 b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
inline float dot(V3 a,V3 b){return a.x*b.x+a.y*b.y+a.z*b.z;}
inline float length(V3 a){return std::sqrt(dot(a,a));}
struct Dice {
    uint32_t s=2463534242u;
    explicit Dice(uint32_t seed=1){s^=seed*2654435761u;for(int i=0;i<8;i++)next();}
    uint32_t next(){s^=s<<13;s^=s>>17;s^=s<<5;return s;}
    float one(){return float(next()>>8)*(1.f/16777216.f);}            // 0 to 1
    float two(){return float(int32_t(next()))*(1.f/2147483648.f);}    // -1 to 1
};
// Equal loudness in every octave, like most things in nature.
struct Pink {
    float a=0,b=0,c=0;
    float go(float w){a=.99765f*a+w*.0990460f;b=.96300f*b+w*.2965164f;c=.57000f*c+w*1.0526913f;return (a+b+c+w*.1848f)*.22f;}
};
// Low, band and high part around one pitch.
struct Filter {
    float g=.1f,k=1,d=.8f,u=0,v=0,low=0,band=0,high=0;
    void tune(float hz,float q){g=std::tan(3.14159265f*std::clamp(hz,8.f,Rate*.42f)/Rate);k=1.f/q;d=1.f/(1.f+g*(g+k));}
    void go(float x){high=(x-(k+g)*u-v)*d;const float a=g*high;band=a+u;u=band+a;const float b=g*band;low=b+v;v=low+b;}
};
struct Smooth {float now=0;void go(float to,float seconds,float dt){now+=(to-now)*(1.f-std::exp(-dt/std::max(1e-4f,seconds)));}};
// One sound at one place: later and duller in the ear that is turned away.
struct Ears {
    static constexpr int N=64;
    float line[N]{};int at=0;
    float late[2]{},open[2]{1,1},loud[2]{.7f,.7f},dull[2]{};
    float toLate[2]{},toOpen[2]{1,1},toLoud[2]{.7f,.7f};
    // side: -1 left to 1 right. front: 1 ahead to -1 behind. wide: 0 a point, 1 all around
    void place(float side,float front,float gain,float wide=0){
        side*=1.f-.75f*wide;
        for(int e=0;e<2;e++){
            const float s=e?side:-side;                       // 1: straight into this ear
            toLate[e]=1.f+std::max(0.f,-s)*30.f;              // up to .65 ms around the head
            toOpen[e]=std::clamp(1.f-.72f*std::max(0.f,-s)-.22f*std::max(0.f,-front),.12f,1.f);
            toLoud[e]=gain*(.74f+.26f*s);
        }
    }
    void block(float t){for(int e=0;e<2;e++){late[e]+=(toLate[e]-late[e])*t;open[e]+=(toOpen[e]-open[e])*t;loud[e]+=(toLoud[e]-loud[e])*t;}}
    void go(float x,float* out){
        line[at]=x;
        for(int e=0;e<2;e++){
            const float d=late[e];const int i=int(d);const float f=d-i;
            const float y=line[(at-i)&(N-1)]*(1.f-f)+line[(at-i-1)&(N-1)]*f;
            dull[e]+=(y-dull[e])*open[e];out[e]+=dull[e]*loud[e];
        }
        at=(at+1)&(N-1);
    }
};
}
