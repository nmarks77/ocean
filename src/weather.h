#pragma once
// Light and cover of the cloud layer for the time of day and the storm.
// moon: 0 to 1, how much of it is up.
const float3 MoonWay=make_float3(-.9716f,.1994f,.1279f);
// way: how far sun and moon are turned round from their place near the lighthouse.
static float3 swung(float3 d,float way){
    if(way==0.f)return d;
    const float c=std::cos(way),s=std::sin(way);return make_float3(d.x*c-d.z*s,d.y,d.x*s+d.z*c);
}
static Air weather(float hour,float storm,float time,float moon=0.f,float way=0.f){
    struct Light {float3 key,high,low;};
    static const Light m[3]={
        //  sun or moon             above the clouds         haze at the horizon
        {{1.62f,1.55f,1.45f},{.600f,.640f,.700f},{.560f,.580f,.610f}},
        {{.420f,.300f,.215f},{.100f,.140f,.200f},{.080f,.106f,.138f}},
        {{.110f,.130f,.160f},{.0120f,.0175f,.0290f},{.0125f,.0175f,.0260f}}};
    hour=std::fmin(std::fmax(hour,0.f),2.f);
    const int i=hour>=1.f?1:0;const float t=hour-i;
    auto g=[&](float3 a,float3 b){return make_float3(std::pow(a.x,1-t)*std::pow(b.x,t),std::pow(a.y,1-t)*std::pow(b.y,t),std::pow(a.z,1-t)*std::pow(b.z,t));};
    Air s{};
    s.key=g(m[i].key,m[i+1].key);s.high=g(m[i].high,m[i+1].high);s.low=g(m[i].low,m[i+1].low);
    s.level=s.high;
    s.keyDir=s.rayDir=make_float3(-.7995f,.4197f,.4298f);         // unit length
    // Late at dusk the light of the clouds goes over from the sun to the moon.
    const float up=moon*std::fmin(1.f,std::fmax(0.f,(hour-1.25f)*2.f));
    if(up>0.f){
        auto between=[&](float3 a,float3 b){a=make_float3(a.x+(b.x-a.x)*up,a.y+(b.y-a.y)*up,a.z+(b.z-a.z)*up);const float l=1.f/std::sqrt(a.x*a.x+a.y*a.y+a.z*a.z);return make_float3(a.x*l,a.y*l,a.z*l);};
        s.keyDir=between(s.keyDir,MoonWay);s.rayDir=between(s.rayDir,make_float3(-.878f,.4615f,.1258f));
        s.key=make_float3(s.key.x*(1.f+.75f*up),s.key.y*(1.f+.85f*up),s.key.z*(1.f+up));
    }
    s.keyDir=swung(s.keyDir,way);s.rayDir=swung(s.rayDir,way);
    // The gap around the moon breathes over a minute or so, so that clouds keep crossing it.
    s.part=up*(.39f+.36f*storm+.13f*std::sin(.090f*time+.6f)+.09f*std::sin(.037f*time+2.f));
    s.cover=.30f+.36f*storm;s.thick=.012f+.010f*storm;s.drift=time;s.soften=15000.f;
    return s;
}
