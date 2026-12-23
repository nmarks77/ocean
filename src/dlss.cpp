#include "dlss.h"
#include "ngx.h"
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#include <cuda_runtime_api.h>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
using Microsoft::WRL::ComPtr;
constexpr auto uav=D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
constexpr auto shaderRead=D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
constexpr auto copyTo=D3D12_RESOURCE_STATE_COPY_DEST;
constexpr auto copyFrom=D3D12_RESOURCE_STATE_COPY_SOURCE;

void check(HRESULT hr,const char* step){
    if(FAILED(hr)){
        char text[180];
        std::snprintf(text,sizeof text,"Direct3D %s (0x%08lx)",step,static_cast<unsigned long>(hr));
        throw std::runtime_error(text);
    }
}
void checkCuda(cudaError_t e,const char* step){
    if(e!=cudaSuccess){cudaGetLastError();throw std::runtime_error(std::string(step)+" - "+cudaGetErrorString(e));}
}
struct Handle {
    HANDLE h=nullptr;
    Handle()=default;
    Handle(const Handle&)=delete;
    Handle& operator=(const Handle&)=delete;
    ~Handle(){if(h)CloseHandle(h);}
};
D3D12_HEAP_PROPERTIES videoMemory(){
    D3D12_HEAP_PROPERTIES p{};
    p.Type=D3D12_HEAP_TYPE_DEFAULT;p.CreationNodeMask=p.VisibleNodeMask=1;
    return p;
}
// A texture for NGX and the linear buffer that CUDA sees in its place.
struct Plane {
    ComPtr<ID3D12Resource> tex,buffer;
    cudaExternalMemory_t ext=nullptr;
    void* ptr=nullptr;
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT layout{};
    size_t bytes=0;
    Plane()=default;
    Plane(const Plane&)=delete;
    Plane& operator=(const Plane&)=delete;
    ~Plane(){if(ptr)cudaFree(ptr);if(ext)cudaDestroyExternalMemory(ext);}
    void create(ID3D12Device* device,UINT w,UINT h,DXGI_FORMAT format,D3D12_RESOURCE_STATES state){
        const auto heap=videoMemory();
        D3D12_RESOURCE_DESC d{};
        d.Dimension=D3D12_RESOURCE_DIMENSION_TEXTURE2D;d.Width=w;d.Height=h;
        d.DepthOrArraySize=1;d.MipLevels=1;d.Format=format;d.SampleDesc.Count=1;
        d.Flags=D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        check(device->CreateCommittedResource(&heap,D3D12_HEAP_FLAG_NONE,&d,state,nullptr,IID_PPV_ARGS(&tex)),"texture");
        bytes=size_t(device->GetResourceAllocationInfo(0,1,&d).SizeInBytes);
        device->GetCopyableFootprints(&d,0,1,0,&layout,nullptr,nullptr,nullptr);

        const size_t size=size_t(layout.Footprint.RowPitch)*h;
        D3D12_RESOURCE_DESC b{};
        b.Dimension=D3D12_RESOURCE_DIMENSION_BUFFER;b.Width=size;b.Height=1;b.DepthOrArraySize=1;b.MipLevels=1;
        b.SampleDesc.Count=1;b.Layout=D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        check(device->CreateCommittedResource(&heap,D3D12_HEAP_FLAG_SHARED,&b,D3D12_RESOURCE_STATE_COMMON,nullptr,IID_PPV_ARGS(&buffer)),"shared buffer");
        const size_t held=size_t(device->GetResourceAllocationInfo(0,1,&b).SizeInBytes);
        bytes+=held;
        Handle handle;
        check(device->CreateSharedHandle(buffer.Get(),nullptr,GENERIC_ALL,nullptr,&handle.h),"sharing");
        cudaExternalMemoryHandleDesc e{};
        e.type=cudaExternalMemoryHandleTypeD3D12Resource;e.handle.win32.handle=handle.h;
        e.flags=cudaExternalMemoryDedicated;e.size=held;
        checkCuda(cudaImportExternalMemory(&ext,&e),"Sharing DLSS memory with CUDA");
        cudaExternalMemoryBufferDesc m{};m.size=size;
        checkCuda(cudaExternalMemoryGetMappedBuffer(&ptr,ext,&m),"Mapping DLSS memory");
    }
};
struct Planes {
    Plane in[7],out;
    size_t bytes()const{size_t n=out.bytes;for(auto& p:in)n+=p.bytes;return n;}
};
}

struct Neural {
    ComPtr<ID3D12Device> device;
    ComPtr<ID3D12CommandQueue> queue;
    ComPtr<ID3D12CommandAllocator> allocator;
    ComPtr<ID3D12GraphicsCommandList> list;
    ComPtr<ID3D12Fence> fence;
    Handle event;
    UINT64 serial=0;
    std::unique_ptr<Planes> planes;
    // Declared last, so NGX shuts down while the device still exists.
    std::unique_ptr<Ngx,decltype(&ngxDestroy)> ngx{nullptr,&ngxDestroy};
    int mode=0,w=0,h=0,outW=0,outH=0;
    bool rr=false,first=true;

    void wait(){
        check(queue->Signal(fence.Get(),++serial),"fence signal");
        if(fence->GetCompletedValue()<serial){
            check(fence->SetEventOnCompletion(serial,event.h),"fence event");
            if(WaitForSingleObject(event.h,INFINITE)!=WAIT_OBJECT_0)throw std::runtime_error("Direct3D fence failed");
        }
        if(fence->GetCompletedValue()==UINT64_MAX)check(device->GetDeviceRemovedReason(),"device removed");
    }
    void turn(ID3D12Resource* r,D3D12_RESOURCE_STATES a,D3D12_RESOURCE_STATES b){
        D3D12_RESOURCE_BARRIER t{};
        t.Type=D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        t.Transition.pResource=r;t.Transition.Subresource=D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        t.Transition.StateBefore=a;t.Transition.StateAfter=b;
        list->ResourceBarrier(1,&t);
    }
    void copy(const Plane& p,bool intoTexture){
        D3D12_TEXTURE_COPY_LOCATION tex{},buf{};
        tex.pResource=p.tex.Get();tex.Type=D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        buf.pResource=p.buffer.Get();buf.Type=D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;buf.PlacedFootprint=p.layout;
        // Buffers promote to the copy state and fall back to COMMON when the
        // submission ends. CUDA only touches them in between.
        list->CopyTextureRegion(intoTexture?&tex:&buf,0,0,0,intoTexture?&buf:&tex,nullptr);
    }
};

Neural* neuralCreate(){
    auto n=std::make_unique<Neural>();
    int ordinal=0;cudaDeviceProp prop{};
    checkCuda(cudaGetDevice(&ordinal),"CUDA adapter");
    checkCuda(cudaGetDeviceProperties(&prop,ordinal),"CUDA adapter ID");
    ComPtr<IDXGIFactory4> factory;ComPtr<IDXGIAdapter1> adapter;
    check(CreateDXGIFactory1(IID_PPV_ARGS(&factory)),"factory");
    LUID luid{};
    static_assert(sizeof(luid)==sizeof(prop.luid));
    std::memcpy(&luid,prop.luid,sizeof luid);
    check(factory->EnumAdapterByLuid(luid,IID_PPV_ARGS(&adapter)),"adapter match");
    check(D3D12CreateDevice(adapter.Get(),D3D_FEATURE_LEVEL_12_0,IID_PPV_ARGS(&n->device)),"device");
    D3D12_COMMAND_QUEUE_DESC q{};q.Type=D3D12_COMMAND_LIST_TYPE_DIRECT;
    check(n->device->CreateCommandQueue(&q,IID_PPV_ARGS(&n->queue)),"queue");
    check(n->device->CreateCommandAllocator(q.Type,IID_PPV_ARGS(&n->allocator)),"allocator");
    check(n->device->CreateCommandList(0,q.Type,n->allocator.Get(),nullptr,IID_PPV_ARGS(&n->list)),"command list");
    check(n->list->Close(),"command list");
    check(n->device->CreateFence(0,D3D12_FENCE_FLAG_NONE,IID_PPV_ARGS(&n->fence)),"fence");
    n->event.h=CreateEventW(nullptr,FALSE,FALSE,nullptr);
    if(!n->event.h)throw std::runtime_error("Direct3D fence event failed");
    n->ngx.reset(ngxCreate(n->device.Get()));
    return n.release();
}
void neuralDestroy(Neural* n)noexcept{
    if(!n)return;
    cudaDeviceSynchronize();       // nothing may still write to the shared memory
    delete n;
}
void neuralConfigure(Neural* n,int mode,bool rr,int outW,int outH,int& w,int& h){
    if(!n->planes||n->mode!=mode||n->rr!=rr||n->outW!=outW||n->outH!=outH){
        checkCuda(cudaDeviceSynchronize(),"Changing DLSS mode");
        n->wait();
        n->planes.reset();
        unsigned iw=0,ih=0;
        ngxDimensions(n->ngx.get(),mode,rr,unsigned(outW),unsigned(outH),iw,ih);
        auto p=std::make_unique<Planes>();
        constexpr DXGI_FORMAT rgba=DXGI_FORMAT_R16G16B16A16_FLOAT;
        constexpr DXGI_FORMAT formats[]={rgba,DXGI_FORMAT_R32_FLOAT,DXGI_FORMAT_R16G16_FLOAT,rgba,rgba,rgba,DXGI_FORMAT_R32_FLOAT};
        for(int i=0;i<7;i++)p->in[i].create(n->device.Get(),iw,ih,formats[i],shaderRead);
        p->out.create(n->device.Get(),UINT(outW),UINT(outH),rgba,uav);
        n->planes=std::move(p);
        n->mode=mode;n->rr=rr;n->outW=outW;n->outH=outH;n->w=int(iw);n->h=int(ih);n->first=true;
    }
    w=n->w;h=n->h;
}
NeuralIO neuralIO(const Neural* n){
    NeuralIO io;
    for(int i=0;i<7;i++){io.in[i]=n->planes->in[i].ptr;io.pitch[i]=n->planes->in[i].layout.Footprint.RowPitch;}
    io.out=n->planes->out.ptr;io.outPitch=n->planes->out.layout.Footprint.RowPitch;
    return io;
}
void neuralRun(Neural* n,const NeuralCamera& c){
    auto& p=*n->planes;
    checkCuda(cudaDeviceSynchronize(),"Finishing DLSS inputs");
    check(n->allocator->Reset(),"allocator reset");
    check(n->list->Reset(n->allocator.Get(),nullptr),"command reset");
    const int used=n->rr?7:3;
    for(int i=0;i<used;i++){
        n->turn(p.in[i].tex.Get(),shaderRead,copyTo);
        n->copy(p.in[i],true);
        n->turn(p.in[i].tex.Get(),copyTo,shaderRead);
    }
    NgxFrame f{};
    f.hdr=p.in[0].tex.Get();f.depth=p.in[1].tex.Get();f.motion=p.in[2].tex.Get();
    f.normal=p.in[3].tex.Get();f.diffuse=p.in[4].tex.Get();f.specular=p.in[5].tex.Get();f.hitDist=p.in[6].tex.Get();
    f.output=p.out.tex.Get();
    // Unjittered row-vector matrices with positive view depth.
    const float* axis[]={c.right,c.up,c.fwd};
    for(int col=0;col<3;col++)for(int row=0;row<3;row++){
        f.worldToView[4*row+col]=axis[col][row];
        f.worldToView[12+col]-=c.eye[row]*axis[col][row];
    }
    f.worldToView[15]=1.f;
    const float z=1.f/(1.f-.1f/65000.f);
    f.viewToClip[0]=2.f*c.focus/n->outW;f.viewToClip[5]=2.f*c.focus/n->outH;
    f.viewToClip[10]=z;f.viewToClip[11]=1.f;f.viewToClip[14]=-.1f*z;
    f.jx=c.jx;f.jy=c.jy;f.ms=c.ms;f.reset=c.reset||n->first;
    try{ngxEvaluate(n->ngx.get(),n->list.Get(),f);}
    catch(...){n->list->Close();throw;}
    n->turn(f.output,uav,copyFrom);
    n->copy(p.out,false);
    n->turn(f.output,copyFrom,uav);
    check(n->list->Close(),"command list close");
    ID3D12CommandList* work[]={n->list.Get()};
    n->queue->ExecuteCommandLists(1,work);
    n->wait();
    n->first=false;
}
std::size_t neuralBytes(const Neural* n)noexcept{return n&&n->planes?n->planes->bytes():0;}
