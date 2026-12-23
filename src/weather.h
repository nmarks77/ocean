#pragma once
// Light and cover of the cloud layer for the time of day and the storm.
static Air weather(float hour,float storm,float time){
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
    s.keyDir=make_float3(-.7995f,.4197f,.4298f);         // unit length
    s.cover=.30f+.36f*storm;s.thick=.012f+.010f*storm;s.drift=time;s.soften=15000.f;
    return s;
}
