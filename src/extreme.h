#pragma once
// Runs the extreme clouds: grows them once, then keeps their shadows, the sky map
// and the lightning up to date, a little in every picture.
struct Extreme {
    std::future<TowerField> growing;TowerField field;bool grown=false;
    unsigned char *busy=nullptr,*billow=nullptr;float4 *clear=nullptr,*many=nullptr;
    ushort2* shade=nullptr;float4 *dome=nullptr,*shown=nullptr;float* bolt=nullptr;
    TowerBody body{};TowerShade shades{};Noise3 billows{};
#ifndef SEA_CPU
    cudaArray_t bodyArray=nullptr,shadeArray=nullptr,billowArray=nullptr;
#endif
    TowerLight light{};float3 shadeWay{};            // what the shadows were worked out for
    float litHour=-1,litMoon=-1,litSwing=0;          // and the light
    int shading=0,painting=0;                        // parts still to do
    bool ready=false,shows=false;                    // the map can be shown, and is
    // Lightning: painted ahead of time, then it flickers.
    std::mt19937 dice{77};
    int bolting=0,first=0;float3 at{};
    double strike=-1;float strokes[6]{},force[6]{};int count=0;float glow=0.f;
    int seen=0;bool told=true;float3 way{};          // strikes so far and where the last one was, for the thunder
    float roll(){return float(dice()>>8)*(1.f/16777216.f);}
    ~Extreme(){
        if(growing.valid())growing.wait();
#ifndef SEA_CPU
        for(cudaTextureObject_t t:{body,shades,billows})if(t)cudaDestroyTextureObject(t);
        for(cudaArray_t a:{bodyArray,shadeArray,billowArray})if(a)cudaFreeArray(a);
#endif
        void* all[]={busy,billow,clear,many,shade,dome,shown,bolt};for(void* p:all)if(p)cudaFree(p);
    }
};
