#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <mmreg.h>
#include <mmdeviceapi.h>
#include <audioclient.h>
#include <avrt.h>
#include "speaker.h"
namespace {
template<class T> struct Held {                      // lets go of a COM object by itself
    T* p=nullptr;~Held(){if(p)p->Release();}
    T* operator->()const{return p;}
    void** out(){return reinterpret_cast<void**>(&p);}
};
const GUID FloatData={3,0,0x10,{0x80,0,0,0xaa,0,0x38,0x9b,0x71}};      // KSDATAFORMAT_SUBTYPE_IEEE_FLOAT
}
void Speaker::work(){
    if(FAILED(CoInitializeEx(nullptr,COINIT_MULTITHREADED)))return;
    while(!stop){
        play();playing=false;
        for(int i=0;i<30&&!stop;i++)Sleep(100);
    }
    CoUninitialize();
}
// Plays on the default device until that changes. False if it could not start.
bool Speaker::play(){
    Held<IMMDeviceEnumerator> all;Held<IMMDevice> device;Held<IAudioClient> client;Held<IAudioRenderClient> to;
    if(FAILED(CoCreateInstance(__uuidof(MMDeviceEnumerator),nullptr,CLSCTX_ALL,__uuidof(IMMDeviceEnumerator),all.out())))return false;
    if(FAILED(all->GetDefaultAudioEndpoint(eRender,eConsole,&device.p)))return false;
    if(FAILED(device->Activate(__uuidof(IAudioClient),CLSCTX_ALL,nullptr,client.out())))return false;
    // Two ears at 48 kHz. Windows turns that into whatever the device wants.
    WAVEFORMATEXTENSIBLE f{};f.Format.wFormatTag=WAVE_FORMAT_EXTENSIBLE;f.Format.nChannels=2;f.Format.nSamplesPerSec=48000;f.Format.wBitsPerSample=32;
    f.Format.nBlockAlign=8;f.Format.nAvgBytesPerSec=48000*8;f.Format.cbSize=sizeof f-sizeof f.Format;f.Samples.wValidBitsPerSample=32;f.dwChannelMask=3;f.SubFormat=FloatData;
    constexpr DWORD convert=0x80000000|0x08000000;       // AUTOCONVERTPCM, SRC_DEFAULT_QUALITY
    HANDLE ready=CreateEventW(nullptr,FALSE,FALSE,nullptr);if(!ready)return false;
    struct Close {HANDLE h;~Close(){CloseHandle(h);}} close{ready};
    if(FAILED(client->Initialize(AUDCLNT_SHAREMODE_SHARED,AUDCLNT_STREAMFLAGS_EVENTCALLBACK|convert,400000,0,&f.Format,nullptr)))return false;
    UINT32 size=0;
    if(FAILED(client->SetEventHandle(ready))||FAILED(client->GetBufferSize(&size))||FAILED(client->GetService(__uuidof(IAudioRenderClient),to.out())))return false;
    DWORD task=0;HANDLE pro=AvSetMmThreadCharacteristicsW(L"Pro Audio",&task);
    bool ok=SUCCEEDED(client->Start());playing=ok;
    wchar_t* name=nullptr;std::wstring mine;if(SUCCEEDED(device->GetId(&name))){mine=name;CoTaskMemFree(name);}
    for(unsigned turn=0;ok&&!stop;turn++){
        if(WaitForSingleObject(ready,500)!=WAIT_OBJECT_0)break;
        UINT32 full=0;if(FAILED(client->GetCurrentPadding(&full)))break;
        const UINT32 n=size-full;BYTE* a=nullptr;
        if(n){if(FAILED(to->GetBuffer(n,&a)))break;synth.render(reinterpret_cast<float*>(a),int(n));if(FAILED(to->ReleaseBuffer(n,0)))break;}
        // Follow when somebody plugs in headphones.
        if(turn%100==99){
            Held<IMMDevice> now;wchar_t* id=nullptr;
            if(SUCCEEDED(all->GetDefaultAudioEndpoint(eRender,eConsole,&now.p))&&SUCCEEDED(now->GetId(&id))){const bool other=mine!=id;CoTaskMemFree(id);if(other)break;}
        }
    }
    client->Stop();if(pro)AvRevertMmThreadCharacteristics(pro);
    return ok;
}
