#pragma once
// Where the time of a frame goes. Only used by --profile: it waits for the card
// after every stage, which makes the whole frame a little slower than usual.
#include <cuda_runtime.h>
#include <chrono>
#include <cstring>
#include <vector>
struct Stages {
    struct One {const char* name;double ms;};
    bool on=false;
    std::vector<One> all;
    void start(){if(on){cudaDeviceSynchronize();from=now();}}
    void mark(const char* name){
        if(!on)return;
        cudaDeviceSynchronize();
        const double t=now(),ms=(t-from)*1000;from=t;
        for(auto& a:all)if(!std::strcmp(a.name,name)){a.ms+=ms;return;}
        all.push_back({name,ms});
    }
private:
    double from=0;
    static double now(){return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();}
};
inline Stages stages;
