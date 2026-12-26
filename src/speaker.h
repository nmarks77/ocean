#pragma once
#include "sound.h"
#include <atomic>
#include <string>
#include <thread>
// Hands the sound to Windows. If there is no sound card, or it goes away, the game goes on
// without it and tries again every few seconds.
class Speaker {
public:
    explicit Speaker(sound::Synth& s):synth(s),worker([this]{work();}){}
    ~Speaker(){stop=true;worker.join();}
    std::atomic<bool> playing{false};
private:
    void work();
    bool play();
    sound::Synth& synth;std::atomic<bool> stop{false};std::thread worker;
};
