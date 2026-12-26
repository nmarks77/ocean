// Ocean - endless storm sea. Win32 window, OpenGL presentation, CUDA water and
// rendering. One physics step per displayed frame, scaled to the frame time.
#include <windows.h>
#include <windowsx.h>
#include <objidl.h>
#include <shellapi.h>
#include <shlwapi.h>
#include <GL/gl.h>
#include <cuda_runtime.h>
#include <cuda_gl_interop.h>
#include <algorithm>
namespace Gdiplus {using std::min;using std::max;}   // its headers expect the old macros
#include <gdiplus.h>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include "sea.h"
#include "boat.h"
#include "keeper.h"
#include "walk.h"
#include "harbour.h"
#include "listen.h"
#include "speaker.h"
#include "timing.h"

namespace fs=std::filesystem;
using std::wstring;
static double now(){return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();}
static void cu(cudaError_t e,const char* w){if(e!=cudaSuccess)throw std::runtime_error(std::string(w)+" - "+cudaGetErrorString(e));}
static wstring wide(const std::string& s){return wstring(s.begin(),s.end());}

struct Mood {const wchar_t* name;float storm;};
static const Mood moods[]={{L"Calm",.18f},{L"Swell",.42f},{L"Rough",.72f},{L"Storm",.98f},{L"Monster storm",1.26f}};
static const wchar_t* hours[]={L"Gray day",L"Dusk",L"Night"};
static const wchar_t* surfNames[]={L"No surf",L"Surf",L"Real surf, 17 cm cells",L"Real surf, 12.5 cm cells",L"Real surf, 8.3 cm cells"};
static const int surfMarkers[]={0,0,3,4,6};
struct Options {
    int quality=3,mood=2,hour=0,width=1600,height=900,frames=0,warmup=60;
    bool bench=false,check=false,profile=false;
    bool tuned=false;         // the Optimization switch
    bool behind=false;float ahead=0,offing=0;bool tied=false,visit=false,late=false;    // offing: start this far out from the landing
    int stroll=0;float trail=9;            // tests and films: he climbs out by himself and walks this many legs of the way to the door. trail: the camera's angle to his way
    float yaw=3.36f,pitch=-.12f,height0=4.8f;
    wstring report,shot,film;  // film: one JPEG after another in a single file, 60 a second
    SeaQuality look;
    bool sound=true,gulls=true;float volume=.8f;
    Options(){look.surf=1;}
    int view=0,fine=8;bool boat=true,man=true;float range=34.f,row=0,turn=0,lens=1;      // 0 follow, 1 in the stern, 2 through his eyes, 3 free
};
static const wchar_t* viewNames[]={L"Following the boat",L"Aboard",L"Through his eyes",L"Free camera"};
static const wchar_t* cloudNames[]={L"Clouds off",L"Clouds",L"Extreme clouds"};
static const wchar_t* mistNames[]={L"Fog off",L"Light fog",L"Thick fog"};
static const wchar_t* rainNames[]={L"Rain off",L"Light rain",L"Downpour"};
static const wchar_t* moonNames[]={L"Moon off",L"Moon",L"Big moon"};
static const wchar_t* dlssNames[]={L"Off",L"Quality",L"Balanced",L"Performance",L"DLAA"};
static wstring describe(const SeaQuality& q,const SeaStatus& s){
    std::wostringstream o;
    if(q.path)o<<L"Path tracing  "<<q.spp<<L" spp, "<<q.bounces<<L" bounces";else o<<L"Fast renderer";
    if(s.neural){
        o<<L"    "<<(q.dlss==4?L"":L"DLSS ")<<dlssNames[q.dlss]<<(q.path&&q.rr?L" + Ray Reconstruction":L"")<<L"    drawn at "<<s.w<<L" x "<<s.h;
    }else o<<L"    DLSS off";
    return o.str();
}

// JPEG and PNG textures inside the models.
static bool decodePicture(const uint8_t* data,size_t bytes,Picture& out){
    IStream* st=SHCreateMemStream(data,UINT(bytes));if(!st)return false;
    bool ok=false;
    {
        Gdiplus::Bitmap b(st);
        if(b.GetLastStatus()==Gdiplus::Ok){
            out.w=int(b.GetWidth());out.h=int(b.GetHeight());
            Gdiplus::BitmapData d;Gdiplus::Rect r(0,0,out.w,out.h);
            if(b.LockBits(&r,Gdiplus::ImageLockModeRead,PixelFormat32bppARGB,&d)==Gdiplus::Ok){
                out.rgba.resize(size_t(out.w)*out.h*4);
                for(int y=0;y<out.h;y++){const uint8_t* p=static_cast<const uint8_t*>(d.Scan0)+ptrdiff_t(y)*d.Stride;uint8_t* q=&out.rgba[size_t(y)*out.w*4];
                    for(int x=0;x<out.w;x++,p+=4,q+=4){q[0]=p[2];q[1]=p[1];q[2]=p[0];q[3]=p[3];}}
                b.UnlockBits(&d);ok=true;
            }
        }
    }
    st->Release();return ok;
}
class App {
    HINSTANCE inst;HWND hwnd=nullptr;HDC dc=nullptr;HGLRC gl=nullptr;
    GLuint picture=0,overlay=0;cudaGraphicsResource* link=nullptr;
    ULONG_PTR gdi=0;
    Options opt;
    Sea sea,zone;SeaView view;SeaCamera last;SeaPose oarWas[2];
    int w=0,h=0,picW=0,picH=0,hudW=0,hudH=0;
    double camX=80,camZ=80;float yaw,pitch,lift,eyeY=20,storm=1.f,hour=0.f,swing=0.f;
    bool paused=false,help=true,dragging=false,full=false,fresh=true,running=true,shoot=false,stepOnce=false,dirtyHud=true;
    POINT grab{};WINDOWPLACEMENT place{sizeof(WINDOWPLACEMENT)};
    bool key[256]{};
    unsigned frame=0;float clock=0,dt=1.f/60,fps=60;
    double physicsMs=0,drawMs=0;
    wstring note;double noteUntil=0;
    int still=0;
    Boat boat;Keeper keeper;SeaModels* models=nullptr;SeaPose boatWas,land;float3 lampSpot{};
    double seenX=0,seenY=20,seenZ=0;                      // smoothed boat position
    float range=26.f,aYaw=0,aPitch=-.16f;                 // follow distance, looking around aboard
    float reach=26.f;                                     // the same, as far as the rock lets it
    sound::Synth synth;Listener ears;std::unique_ptr<Speaker> speaker;bool hearing=false;float realDt=1.f/60;   // hearing: somebody listens, or a film wants sound
    Harbour island;                                       // where it is, its rock, its water and its landing
    int treads=0,treadOn=0;float tread=0;float3 treadAt{};      // his footsteps so far, and the last one
    Walker walker;Ground ground;SeaPose manWas;           // the old man on his feet, the ground he knows, what his bones belonged to in the last picture
    float onLand=0,casting=0,eyeLag=0;bool eased=false;int leg=0;       // onLand: the camera is with him, not with the boat. casting: how long you have pulled at the oars of a tied boat
public:
    App(HINSTANCE i,const Options& o):inst(i),opt(o),yaw(o.yaw),pitch(o.pitch),lift(o.height0),storm(moods[o.mood].storm),hour(float(o.hour)),swing(float(o.look.sun)),range(o.range){}
    ~App(){
        if(gl){wglMakeCurrent(dc,gl);}
        if(link)cudaGraphicsUnregisterResource(link);
        speaker.reset();modelsDestroy(models);viewDestroy(view);seaDestroy(island.patch);seaDestroy(zone);seaDestroy(sea);
        if(gl){if(picture)glDeleteTextures(1,&picture);if(overlay)glDeleteTextures(1,&overlay);wglMakeCurrent(nullptr,nullptr);wglDeleteContext(gl);}
        if(hwnd){ReleaseDC(hwnd,dc);DestroyWindow(hwnd);}
        if(gdi)Gdiplus::GdiplusShutdown(gdi);
    }
    static LRESULT CALLBACK proc(HWND hw,UINT m,WPARAM a,LPARAM b){
        App* s=reinterpret_cast<App*>(GetWindowLongPtrW(hw,GWLP_USERDATA));
        if(m==WM_NCCREATE){SetWindowLongPtrW(hw,GWLP_USERDATA,LONG_PTR(reinterpret_cast<CREATESTRUCTW*>(b)->lpCreateParams));}
        if(s)return s->message(hw,m,a,b);
        return DefWindowProcW(hw,m,a,b);
    }
    void say(const wstring& t,double seconds=2.2){note=t;noteUntil=now()+seconds;dirtyHud=true;}
    void look(const wstring& t){still=0;say(t);}
    void cycle(int& value,std::initializer_list<int> all,bool back){
        std::vector<int> v(all);
        int i=int(std::find(v.begin(),v.end(),value)-v.begin()),n=int(v.size());
        value=v[i>=n?0:(i+(back?n-1:1))%n];
    }
    // Light settings. Sharing paths needs path tracing, and Ray Reconstruction
    // needs both that and a DLSS mode, so turning it on turns those on too.
    void lightKey(WPARAM a){
        auto& q=opt.look;const bool back=GetKeyState(VK_SHIFT)<0;
        switch(a){
        case 'P':q.path=!q.path;look(q.path?L"Path tracing on":L"Path tracing off");break;
        case 'N':cycle(q.spp,{1,2,4,8,16,32},back);q.path=true;look(std::to_wstring(q.spp)+(q.spp==1?L" sample per pixel":L" samples per pixel"));break;
        case 'B':cycle(q.bounces,{2,4,6,8,12},back);q.path=true;look(std::to_wstring(q.bounces)+L" bounces");break;
        case 'U':cycle(q.dlss,{0,1,2,3,4},back);look(wstring(q.dlss==4?L"":L"DLSS  ")+dlssNames[q.dlss]);break;
        case 'Y':q.rr=!(q.rr&&q.path&&q.dlss);if(q.rr){q.path=true;if(!q.dlss)q.dlss=1;}
            look(q.rr?L"Ray Reconstruction on":L"Ray Reconstruction off");break;
        case VK_OEM_4:case VK_OEM_6:
            q.clarity=std::clamp(q.clarity*(a==VK_OEM_6?1.25f:.8f),.4f,3.f);
            look(L"Water clarity  "+std::to_wstring(int(q.clarity*100+.5f))+L"%");break;
        }
    }
    void mood(int m){opt.mood=std::clamp(m,0,4);seaStorm(sea,moods[opt.mood].storm);say(moods[opt.mood].name);}
    void quality(int q){
        static const wchar_t* names[]={L"",L"Low",L"Medium",L"High",L"Ultra"};
        q=q>4?2:q;const int before=sea.R;
        cudaDeviceSynchronize();seaDestroy(island.patch);seaDestroy(zone);seaDestroy(sea);viewDestroy(view);
        try{seaCreate(sea,q,storm);viewCreate(view,q);}
        catch(const std::exception&){
            if(!before)throw;
            q=before;seaCreate(sea,q,storm);viewCreate(view,q);
        }
        seaStorm(sea,moods[opt.mood].storm);
        viewSurface(view,sea);fineWater(opt.fine);opt.quality=q;fresh=true;say(wstring(L"Quality  ")+names[q]);
    }
    // Cells per metre of the water that travels with the boat. 0 turns it off.
    void fineWater(int r){
        cudaDeviceSynchronize();seaDestroy(zone);opt.fine=r;
        if(!r||!boat.ready)return;
        try{zoneCreate(zone,r);}
        catch(const std::exception&){seaDestroy(zone);opt.fine=0;say(L"Not enough video memory for the fine water",5);}
    }
    // Same water and light with less waste. The zone starts over, because its
    // water reaches down to the seabed in one mode and not in the other.
    void optimize(bool on){opt.tuned=on;zone.fresh=true;}
    wstring fineName()const{return zone.impl?wstring(L"Fine water  ")+(opt.fine==6?L"8.3":opt.fine==8?L"6.3":L"5")+L" cm cells":wstring(L"Fine water off");}
    // Real water around the island comes and goes with the setting, and when the boat gets there.
    Boat::Shoal islandWater(float wall){
        try{island.water(models?surfMarkers[opt.look.surf]:0,boat,view);}
        catch(const std::exception&){
            if(opt.look.surf>1){opt.look.surf=1;say(L"Not enough video memory for the real surf",5);}
            else{island.open=false;say(L"Not enough video memory to get close to the island",5);}
        }
        return island.shoal(boat,view,wall);
    }
    void lines(){
        if(!boat.ready||!land.on)return;
        const bool was=island.moored;island.lines(boat);
        if(island.moored)say(keeper.ready?L"Tied up.  E   climb out.  Row to cast off":L"Tied up.  E   cast off",4);else say(was?L"Cast off":L"There is nothing here to tie up to");
        casting=0;eased=false;
    }
    // Where the boat lies, seen from the island.
    Walker::Frame lying()const{return Walker::between(pose(),landPose());}
    SeaPose landPose()const{SeaPose p=land;p.o=make_float3(float(island.x),SeaDepth+IslandHigh,float(island.z));return p;}
    static constexpr double SeaLevel=-IslandHigh/MeshScale;
    // One key for the next thing his hands would do: tie up, climb out, climb back in.
    void hand(){
        if(!boat.ready||!land.on)return;
        if(walker.state==Walker::Ashore){
            if(walker.boarding())return;
            if(!island.moored||!walker.reach(ground,lying(),SeaLevel)){say(L"The boat is out of reach.  T   drop it again",4);return;}
            if(walker.off(walker.edge())>4.5){say(L"Go back down to the boat first",3);return;}
            walker.board();return;
        }
        if(walker.state!=Walker::Aboard)return;
        if(!island.moored||!keeper.ready||!ground.ready()){lines();return;}
        if(island.tie<.95f||!walker.reach(ground,lying(),SeaLevel)){say(L"Wait until the boat lies at the stones",3);return;}
        climbOut();
    }
    void climbOut(){
        if(opt.view==2){const SeaCamera c=camera();yaw=std::atan2(c.fwd[2],c.fwd[0]);pitch=std::asin(std::clamp(c.fwd[1],-1.f,1.f));}
        if(opt.view==1)opt.view=0;
        walker.leave();say(L"W A S D   walk       Shift   faster       E   back into the boat",5);
    }
    // A place on the island, in metres and Z up, as a place in the world.
    static float3 onIsland(const SeaPose& p,pose::V a){
        const float x=float(a.x*MeshScale),y=float(a.z*MeshScale),z=float(-a.y*MeshScale);
        return make_float3(p.o.x+p.ax.x*x+p.ay.x*y+p.az.x*z,p.o.y+p.ax.y*x+p.ay.y*y+p.az.y*z,p.o.z+p.ax.z*x+p.ay.z*y+p.az.z*z);
    }
    pose::V toIsland(float3 d)const{return {double(d.x*land.ax.x+d.y*land.ax.y+d.z*land.ax.z),-double(d.x*land.az.x+d.y*land.az.y+d.z*land.az.z),double(d.y)};}     // a direction
    // The old man on his feet, once per picture.
    void walk(float wall,bool hands){
        if(!walker.ashore()||!keeper.ready)return;
        pose::V way{};bool hurry=false;
        const pose::V ahead=toIsland(make_float3(std::cos(yaw),0,std::sin(yaw)));double face=std::atan2(ahead.y,ahead.x);
        if(hands){
            const float f=float(key['W'])-float(key['S']),r=float(key['D'])-float(key['A']),l=std::sqrt(f*f+r*r);
            if(l>0){way=toIsland(make_float3((f*std::cos(yaw)-r*std::sin(yaw))/l,0,(f*std::sin(yaw)+r*std::cos(yaw))/l));hurry=key[VK_SHIFT];}
        }
        if(opt.stroll&&walker.state==Walker::Ashore&&leg<std::min(opt.stroll,8)){
            static const double path[][2]={{-6.3,-9.9},{-4.6,-10.8},{-1.5,-11.4},{1.2,-11.1},{2.3,-10.4},{2.2,-8.6},{3.4,-6.},{5.9,-4.4}};
            const double dx=path[leg][0]-walker.place.x,dy=path[leg][1]-walker.place.y,d=std::hypot(dx,dy);
            if(d<.35)leg++;else way={dx/d,dy/d,0};
            if(leg<std::min(opt.stroll,8)){face=std::atan2(dy,dx);const float w=float(face)+opt.trail*.0174533f;const float want=std::atan2(land.ax.z*std::cos(w)-land.az.z*std::sin(w),land.ax.x*std::cos(w)-land.az.x*std::sin(w));float off=want-yaw;off-=6.2831853f*std::rint(off/6.2831853f);yaw+=off*(1.f-std::exp(-wall*1.1f));}
        }
        walker.update(keeper,ground,lying(),way,hurry,face,SeaLevel,wall,opt.view==2);
        if(walker.step.loud>0){treads++;tread=walker.step.loud;treadAt=onIsland(landPose(),walker.step.at);treadOn=walker.step.kind;}
    }
    // How far a camera behind him can go before it runs into rock or house.
    float clearLand(const SeaPose& p,float3 from,float3 way,float most)const{
        for(float d=1.f;d<most+1.2f;d+=.35f){
            const float3 q=make_float3(from.x+way.x*d-p.o.x,from.y+way.y*d-p.o.y,from.z+way.z*d-p.o.z);const pose::V a=toIsland(q)*(1./MeshScale);
            if(a.x<Ground::X0||a.y<Ground::Y0||a.x>Ground::X0+Ground::W*Ground::Cell||a.y>Ground::Y0+Ground::D*Ground::Cell)continue;
            if(a.z<ground.at(a.x,a.y,.12)+.22||(ground.wall[ground.cell(a.x,a.y)]&&a.z<9))return std::max(2.2f,d-1.2f);
        }
        return most;
    }
    void restart(){island.letGo();walker=Walker();leg=0;storm=moods[opt.mood].storm;seaReset(sea,storm);zone.fresh=island.patch.fresh=true;viewSurface(view,sea);fresh=true;say(L"New sea");}
    void fullscreen(){
        full=!full;
        LONG style=GetWindowLongW(hwnd,GWL_STYLE);
        if(full){
            GetWindowPlacement(hwnd,&place);
            MONITORINFO mi{sizeof mi};GetMonitorInfoW(MonitorFromWindow(hwnd,MONITOR_DEFAULTTONEAREST),&mi);
            SetWindowLongW(hwnd,GWL_STYLE,style&~WS_OVERLAPPEDWINDOW);
            SetWindowPos(hwnd,HWND_TOP,mi.rcMonitor.left,mi.rcMonitor.top,mi.rcMonitor.right-mi.rcMonitor.left,
                         mi.rcMonitor.bottom-mi.rcMonitor.top,SWP_NOOWNERZORDER|SWP_FRAMECHANGED);
        }else{
            SetWindowLongW(hwnd,GWL_STYLE,style|WS_OVERLAPPEDWINDOW);SetWindowPlacement(hwnd,&place);
            SetWindowPos(hwnd,nullptr,0,0,0,0,SWP_NOMOVE|SWP_NOSIZE|SWP_NOZORDER|SWP_NOOWNERZORDER|SWP_FRAMECHANGED);
        }
    }
    LRESULT message(HWND hw,UINT m,WPARAM a,LPARAM b){
        switch(m){
        case WM_CLOSE:running=false;return 0;
        case WM_ERASEBKGND:return 1;
        case WM_SIZE:if(a!=SIZE_MINIMIZED){w=LOWORD(b);h=HIWORD(b);dirtyHud=true;}else w=h=0;return 0;
        case WM_KILLFOCUS:std::fill_n(key,256,false);return 0;
        case WM_LBUTTONDOWN:dragging=true;grab={GET_X_LPARAM(b),GET_Y_LPARAM(b)};SetCapture(hw);return 0;
        case WM_LBUTTONUP:dragging=false;ReleaseCapture();return 0;
        case WM_MOUSEMOVE:if(dragging){
            if((opt.view==1||(opt.view==2&&!walker.ashore()))&&boat.ready){aYaw-=(GET_X_LPARAM(b)-grab.x)*.0032f;aPitch=std::clamp(aPitch+(GET_Y_LPARAM(b)-grab.y)*.0032f,-1.3f,1.f);grab={GET_X_LPARAM(b),GET_Y_LPARAM(b)};return 0;}
            yaw+=(GET_X_LPARAM(b)-grab.x)*-.0032f;pitch=std::clamp(pitch+(GET_Y_LPARAM(b)-grab.y)*.0032f,-1.35f,1.0f);
            grab={GET_X_LPARAM(b),GET_Y_LPARAM(b)};}return 0;
        case WM_MOUSEWHEEL:if(opt.view==0&&boat.ready){range=std::clamp(range*std::pow(1.12f,-GET_WHEEL_DELTA_WPARAM(a)/120.f),9.f,120.f);return 0;}
            lift=std::clamp(lift*std::pow(1.12f,-GET_WHEEL_DELTA_WPARAM(a)/120.f),1.6f,40.f);return 0;
        case WM_KEYUP:key[a&255]=false;return 0;
        case WM_KEYDOWN:{
            bool first=!(b&(1<<30));key[a&255]=true;
            if(!first)return 0;
            if(a>='1'&&a<='5')mood(int(a-'1'));
            else switch(a){
                case VK_ESCAPE:if(full)fullscreen();else running=false;break;
                case VK_SPACE:paused=!paused;dirtyHud=true;break;
                case VK_RIGHT:if(paused)stepOnce=true;break;
                case 'R':restart();break;
                case 'T':if(boat.ready){launch();say(L"Boat dropped");}break;
                case 'F':if(boat.ready){fineWater(opt.fine==0?6:opt.fine==6?8:opt.fine==8?10:0);look(fineName());}break;
                case 'O':optimize(!opt.tuned);look(opt.tuned?L"Optimization on":L"Optimization off");break;
                case 'C':if(boat.ready){opt.view=(opt.view+1)%4;if(opt.view==1&&walker.ashore())opt.view=2;if(opt.view==2&&!keeper.ready)opt.view=3;aYaw=0;fresh=true;say(viewNames[opt.view]);}break;
                case 'L':opt.hour=(opt.hour+1)%3;say(hourName());break;
                case 'E':hand();break;
                case 'Z':opt.sound=!opt.sound;say(opt.sound?L"Sound on":L"Sound off");break;
                case 'I':opt.gulls=!opt.gulls;say(!opt.gulls?L"Gulls off":opt.hour==2?L"Gulls on.  They sleep at night":storm>.85f?L"Gulls on.  They keep quiet in a storm":L"Gulls on.  Listen near the island");break;
                case VK_OEM_MINUS:case VK_SUBTRACT:case VK_OEM_PLUS:case VK_ADD:
                    opt.volume=std::clamp(opt.volume+(a==VK_OEM_MINUS||a==VK_SUBTRACT?-.1f:.1f),0.f,1.f);opt.sound=opt.volume>.01f;say(L"Volume  "+std::to_wstring(int(opt.volume*100+.5f))+L"%");break;
                case 'X':opt.look.surf=(opt.look.surf+1)%5;look(wstring(surfNames[opt.look.surf])+(models?L"":L".  There is no island here"));break;
                case 'J':opt.look.sun^=1;look(wstring(opt.look.sun?L"Light from the side":L"Light behind the lighthouse")+(opt.look.clouds<2&&!(opt.look.moon&&opt.hour)?L".  There is no sun or moon out: press K for extreme clouds":L""));break;
                case 'K':opt.look.clouds=(opt.look.clouds+1)%3;look(cloudNames[opt.look.clouds]);break;
                case 'G':opt.look.mist=(opt.look.mist+1)%3;look(mistNames[opt.look.mist]);break;
                case 'V':opt.look.rain=(opt.look.rain+1)%3;look(rainNames[opt.look.rain]);break;
                case 'M':opt.look.moon=(opt.look.moon+1)%3;look(wstring(moonNames[opt.look.moon])+(!opt.look.moon?L"":opt.look.clouds==2&&opt.hour<2?L".  With extreme clouds it comes out at night: press L":opt.hour==0?L".  It comes out at dusk and at night: press L":L""));break;
                case 'Q':quality(opt.quality+1);break;
                case 'P':case 'N':case 'B':case 'U':case 'Y':case VK_OEM_4:case VK_OEM_6:lightKey(a);break;
                case 'H':help=!help;dirtyHud=true;break;
                case VK_F11:fullscreen();break;
                case VK_F12:shoot=true;break;
            }
            return 0;}
        }
        return DefWindowProcW(hw,m,a,b);
    }
    void open(){
        SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
        Gdiplus::GdiplusStartupInput in;Gdiplus::GdiplusStartup(&gdi,&in,nullptr);
        WNDCLASSW c{};c.style=CS_OWNDC;c.lpfnWndProc=proc;c.hInstance=inst;c.lpszClassName=L"OceanStormWindow";
        c.hCursor=LoadCursorW(nullptr,IDC_ARROW);c.hIcon=LoadIconW(inst,MAKEINTRESOURCEW(101));RegisterClassW(&c);
        RECT r{0,0,opt.width,opt.height};DWORD style=WS_OVERLAPPEDWINDOW;AdjustWindowRect(&r,style,FALSE);
        RECT desk{};SystemParametersInfoW(SPI_GETWORKAREA,0,&desk,0);
        int ww=r.right-r.left,hh=r.bottom-r.top;
        if(!opt.bench&&!opt.check){ww=std::min<int>(ww,desk.right-desk.left);hh=std::min<int>(hh,desk.bottom-desk.top);}
        hwnd=CreateWindowExW(0,c.lpszClassName,L"Ocean",style,desk.left+std::max<int>(0,(desk.right-desk.left-ww)/2),
            desk.top+std::max<int>(0,(desk.bottom-desk.top-hh)/2),ww,hh,nullptr,nullptr,inst,this);
        if(!hwnd)throw std::runtime_error("Window creation failed");
        dc=GetDC(hwnd);
        PIXELFORMATDESCRIPTOR p{};p.nSize=sizeof p;p.nVersion=1;p.dwFlags=PFD_DRAW_TO_WINDOW|PFD_SUPPORT_OPENGL|PFD_DOUBLEBUFFER;
        p.iPixelType=PFD_TYPE_RGBA;p.cColorBits=32;
        int f=ChoosePixelFormat(dc,&p);
        if(!f||!SetPixelFormat(dc,f,&p)||!(gl=wglCreateContext(dc))||!wglMakeCurrent(dc,gl))throw std::runtime_error("OpenGL is unavailable");
        // Run CUDA on the GPU that drives this window.
        int dev[4]{};unsigned n=0;
        if(cudaGLGetDevices(&n,dev,4,cudaGLDeviceListAll)!=cudaSuccess||!n)throw std::runtime_error("The display must be driven by an NVIDIA GPU");
        cu(cudaSetDevice(dev[0]),"Selecting the GPU");
        typedef BOOL(WINAPI*Swap)(int);
        if(auto swap=reinterpret_cast<Swap>(wglGetProcAddress("wglSwapIntervalEXT")))swap(opt.bench||opt.check?0:1);
        glGenTextures(1,&picture);glGenTextures(1,&overlay);
        RECT client;GetClientRect(hwnd,&client);w=client.right;h=client.bottom;
        if(opt.bench||opt.check){w=opt.width;h=opt.height;}
        else{ShowWindow(hwnd,SW_SHOW);splash();}
        loadModels();quality(opt.quality);if(boat.ready)launch(true);note.clear();
    }
    // The models sit next to the app, so a new export from Blender only needs to
    // be copied over them.
    void loadModels(){
        if(!opt.boat)return;
        wchar_t self[MAX_PATH]{};GetModuleFileNameW(nullptr,self,MAX_PATH);
        fs::path dir=fs::path(self).parent_path()/L"models";
        const MeshModel b=meshLoad((dir/L"Rowboat.glb").wstring(),decodePicture,4096),l=meshLoad((dir/L"Lighthouse.glb").wstring(),decodePicture,4096),
                        k=meshLoad((dir/L"Island.glb").wstring(),decodePicture,4096);
        MeshModel man;boat.load(b);
        if(opt.man){man=meshLoad((dir/L"OldMan.glb").wstring(),decodePicture,4096);keeper.load(man,boat);meshBend(man,keeper.bones);}
        if(opt.man)ground.build(k,l);
        const MeshModel* all[4]={&b,&l,&k,opt.man?&man:nullptr};models=modelsCreate(all);
        const float3* p=l.spot("Lamp_Centre");if(!p)throw std::runtime_error("Lighthouse.glb has no Lamp_Centre marker.");
        lampSpot=*p;
        // The landing and the door look downwind, where the rock keeps the waves off.
        land.on=true;land.az=make_float3(1,0,0);land.ax=make_float3(land.az.z,0,-land.az.x);
        island.ax=land.ax;island.az=land.az;island.rock=rockGrid(k,SeaDepth+IslandHigh,land.ax,land.az);
        island.x=camX-290*.96;island.z=camZ-290*.28;
        if(opt.behind){island.x=camX+290*.96;island.z=camZ+290*.28;}
        if(opt.offing>0){island.x+=camX-opt.offing-island.berthX();island.z+=camZ-island.berthZ();}
    }
    void launch(bool first=false){
        double x=boat.x,z=boat.z;
        if(first){x=camX;z=camZ;}else if(opt.view==3){x=camX+std::cos(yaw)*20;z=camZ+std::sin(yaw)*20;}
        if(land.on&&island.toRock(x,SeaDepth+2,z)<9){x=island.berthX()+14;z=island.berthZ();}      // not onto the rock
        island.letGo();walker=Walker();leg=0;manWas.on=false;
        boat.drop(x,island.crest(view,x,z,6.f)+(first?2.2f:4.5f),z,2.75f);
        if(first){seenX=boat.x;seenY=boat.y;seenZ=boat.z;if(opt.view==3){camX+=std::cos(yaw)*opt.ahead;camZ+=std::sin(yaw)*opt.ahead;}}
        if(first&&opt.tied){island.beside=true;lines();}
        boatWas=pose();oarWas[0]=oarPose(0);oarWas[1]=oarPose(1);still=0;zone.fresh=true;
    }
    SeaPose oarPose(int k)const{SeaPose p;p.on=boat.ready;boat.oarAxes(k,p.o,p.ax,p.ay,p.az);return p;}
    SeaPose pose()const{
        SeaPose p;p.on=boat.ready;boat.axes(p.ax,p.ay,p.az);const float3 q=boat.com;
        p.o=make_float3(float(boat.x-p.ax.x*q.x-p.ay.x*q.y-p.az.x*q.z),float(boat.y-p.ax.y*q.x-p.ay.y*q.y-p.az.y*q.z),float(boat.z-p.ax.z*q.x-p.ay.z*q.y-p.az.z*q.z));
        return p;
    }
    void splash(){
        glViewport(0,0,w,h);glClearColor(.05f,.07f,.08f,1);glClear(GL_COLOR_BUFFER_BIT);SwapBuffers(dc);
    }
    static void filter(GLint f){
        glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,f);glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAG_FILTER,f);
        glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_S,0x812F);glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_T,0x812F);
    }
    void target(){
        if(picW==w&&picH==h)return;
        if(link){cudaGraphicsUnregisterResource(link);link=nullptr;}
        glBindTexture(GL_TEXTURE_2D,picture);
        glTexImage2D(GL_TEXTURE_2D,0,0x8058,w,h,0,GL_RGBA,GL_UNSIGNED_BYTE,nullptr);filter(GL_NEAREST);
        cu(cudaGraphicsGLRegisterImage(&link,picture,GL_TEXTURE_2D,cudaGraphicsRegisterFlagsWriteDiscard),"Sharing the window image");
        picW=w;picH=h;fresh=true;
    }
    static void quad(float x0,float y0,float x1,float y1){
        glBegin(GL_QUADS);glTexCoord2f(0,0);glVertex2f(x0,y0);glTexCoord2f(1,0);glVertex2f(x1,y0);
        glTexCoord2f(1,1);glVertex2f(x1,y1);glTexCoord2f(0,1);glVertex2f(x0,y1);glEnd();
    }
    void drawHud(){
        using namespace Gdiplus;
        const float k=GetDpiForWindow(hwnd)/96.f;
        hudW=int(760*k);hudH=int(340*k);
        Bitmap bmp(hudW,hudH,PixelFormat32bppPARGB);
        {
            Graphics g(&bmp);g.SetSmoothingMode(SmoothingModeAntiAlias);g.SetTextRenderingHint(TextRenderingHintAntiAliasGridFit);g.Clear(Color(0,0,0,0));
            auto text=[&](float x,float y,float size,bool bold,const wstring& t,BYTE alpha=235){
                Font f(L"Segoe UI",size*k,bold?FontStyleBold:FontStyleRegular,UnitPixel);
                const bool ink=hour<.55f&&opt.look.clouds<2;      // dark text on the pale day sky
                SolidBrush d(ink?Color(BYTE(alpha*.45f),255,255,255):Color(BYTE(alpha*.55f),0,8,12)),b(ink?Color(alpha,26,38,42):Color(alpha,232,238,240));
                g.DrawString(t.c_str(),-1,&f,PointF(x*k+k,y*k+k),&d);g.DrawString(t.c_str(),-1,&f,PointF(x*k,y*k),&b);
            };
            text(18,12,25,true,L"Ocean");
            wstring s=wstring(moods[opt.mood].name)+L"    "+hourName()+(opt.look.clouds?wstring(L"    ")+cloudNames[opt.look.clouds]:wstring())+(opt.look.moon&&opt.hour?wstring(L"    ")+moonNames[opt.look.moon]:wstring())+(opt.look.sun?L"    Side light":L"")+(opt.look.surf?wstring(L"    ")+surfNames[opt.look.surf]:wstring())+(opt.look.mist?wstring(L"    ")+mistNames[opt.look.mist]:wstring())+(opt.look.rain?wstring(L"    ")+rainNames[opt.look.rain]:wstring())+(paused?L"    Paused":L"");
            text(20,45,15,false,s);
            const float k2=boat.ready?19.f:0.f;
            if(help){
                std::wostringstream a;a<<std::fixed<<std::setprecision(0)<<fps<<L" fps    Optimization "<<(opt.tuned?L"on    ":L"off    ")<<std::setprecision(1)<<sea.count*1e-6<<L"M particles";
                text(20,66,13,false,a.str(),205);
                text(20,84,13,false,describe(opt.look,view.status),205);
                if(boat.ready)text(20,103,13,false,wstring(walker.ashore()&&opt.view==0?L"Following him":viewNames[opt.view])+L"    "+fineName()+(boat.upright()<0?L"    Capsized! Press T":L""),205);
                text(20,114+k2,13,false,L"1 \u2013 5   calm to monster storm",205);
                text(20,133+k2,13,false,boat.ready?L"W A S D   row, walk       Shift   harder, faster       C   camera       E   tie up, climb out and in       T   drop the boat again       Drag   look       Scroll   distance":L"W A S D   move       Drag   look       Scroll   height",205);
                text(20,152+k2,13,false,L"L   day, dusk, night       J   light from the side       X   surf       M   moon       K   clouds       G   fog       V   rain       Q   quality       R   new sea       Space   pause",205);
                text(20,171+k2,13,false,L"P   path tracing       N   samples       B   bounces       [  ]   water clarity",205);
                text(20,190+k2,13,false,L"U   DLSS mode       Y   Ray Reconstruction       F   fine water       O   optimization",205);
                text(20,209+k2,13,false,L"Z   sound       I   gulls       \u2013  +   volume       F11   fullscreen       F12   screenshot       H   hide this",205);
            }
            if(now()<noteUntil)text(20,help?242.f+k2:74.f,17,true,note);
        }
        BitmapData d;Rect r(0,0,hudW,hudH);
        bmp.LockBits(&r,ImageLockModeRead,PixelFormat32bppPARGB,&d);
        glBindTexture(GL_TEXTURE_2D,overlay);glPixelStorei(GL_UNPACK_ROW_LENGTH,d.Stride/4);
        glTexImage2D(GL_TEXTURE_2D,0,0x8058,hudW,hudH,0,0x80E1,GL_UNSIGNED_BYTE,d.Scan0);filter(GL_LINEAR);
        glPixelStorei(GL_UNPACK_ROW_LENGTH,0);bmp.UnlockBits(&d);
        dirtyHud=false;
    }
    void moveCamera(float t){
        if(boat.ready&&opt.view<3){
            // Trail the boat smoothly, over the wave tops.
            float k=1.f-std::exp(-t*7.f);if(fresh)k=1;
            const bool his=walker.ashore()&&opt.view!=1;onLand+=((his?1.f:0.f)-onLand)*(1.f-std::exp(-t*1.6f));if(fresh)onLand=his?1.f:0.f;
            const float3 man=his?onIsland(landPose(),walker.at):make_float3(0,0,0);
            const double tx=his?man.x:boat.x,ty=his?man.y-1.1:boat.y,tz=his?man.z:boat.z;
            seenX+=(tx-seenX)*k;seenY+=(ty-seenY)*(1.f-std::exp(-t*(fresh?1e3f:his?5.f:3.f)));seenZ+=(tz-seenZ)*k;
            keepNear();
            if(opt.view>0){camX=his?tx:boat.x;camZ=his?tz:boat.z;eyeY=float(his?man.y+3:boat.y);return;}
            if(his&&walker.state==Walker::Ashore&&!dragging&&!opt.stroll&&walker.speed>.2&&(key['A']||key['D'])){
                // The view comes round with him while you steer.
                const double h=walker.heading;const float want=float(std::atan2(land.ax.z*std::cos(h)-land.az.z*std::sin(h),land.ax.x*std::cos(h)-land.az.x*std::sin(h)));float off=want-yaw;off-=6.2831853f*std::rint(off/6.2831853f);
                yaw+=std::clamp(off,-1.f,1.f)*t*.9f;
            }
            // It comes closer where the rock is in the way.
            const float cp=std::cos(pitch),up=.20f-std::sin(pitch),away=range*(1.f-.48f*onLand),room=std::min(his&&ground.ready()?away:island.clear(seenX,seenY+2.6,seenZ,make_float3(-std::cos(yaw)*cp,up,-std::sin(yaw)*cp),away),
                                                                        his&&ground.ready()?clearLand(landPose(),make_float3(float(seenX),float(seenY)+2.6f,float(seenZ)),make_float3(-std::cos(yaw)*cp,up,-std::sin(yaw)*cp),away):away);
            reach=fresh?room:reach+(room-reach)*(1.f-std::exp(-t*(room<reach?14.f:2.2f)));
            camX=seenX-std::cos(yaw)*cp*reach;camZ=seenZ-std::sin(yaw)*cp*reach;
            float want=float(seenY)+2.6f+up*reach,floor=island.crest(view,camX,camZ,3.f)+1.2f;
            want=std::max(want,floor);eyeY=fresh?want:eyeY+(want-eyeY)*(1.f-std::exp(-t*(his?11.f:5.f)));eyeY=std::max(eyeY,floor-.4f);
            if(paused&&std::abs(want-eyeY)<.01f)eyeY=want;
            return;
        }
        float f=float(key['W'])-float(key['S']),r=float(key['D'])-float(key['A']);
        float speed=(key[VK_SHIFT]?40.f:12.f)*t;
        camX+=(f*std::cos(yaw)-r*std::sin(yaw))*speed;camZ+=(f*std::sin(yaw)+r*std::cos(yaw))*speed;
        keepNear();
        const bool jump=fresh&&frame==0;
        // Ride the swell with a little lag, but never let a crest swallow the view.
        float want=.88f*island.level(view,camX,camZ)+.12f*SeaDepth+lift,floor=island.crest(view,camX,camZ,3.f)+1.1f;
        want=std::max(want,floor);
        float rate=want>eyeY?6.f:4.f;
        eyeY=jump?want:eyeY+(want-eyeY)*(1.f-std::exp(-rate*t));
        eyeY=std::max(eyeY,floor-.5f);
        if(paused&&std::abs(want-eyeY)<.01f)eyeY=want;    // come to rest
    }
    // Stay near the origin so that long trips keep full precision, and keep the lighthouse in sight.
    void keepNear(){
        constexpr double lap=SeaL*64;
        const bool follow=boat.ready&&opt.view<3;
        const double x=follow?boat.x:camX,z=follow?boat.z:camZ,mx=-lap*std::floor(x/lap),mz=-lap*std::floor(z/lap);
        if(std::abs(mx)>1||std::abs(mz)>1){camX+=mx;camZ+=mz;boat.x+=mx;boat.z+=mz;seenX+=mx;seenZ+=mz;island.x+=mx;island.z+=mz;fresh=true;}
        auto hold=[&](double x,double z,double least,double most){
            const double dx=island.x-x,dz=island.z-z,d=std::sqrt(dx*dx+dz*dz),want=std::clamp(d,least,most);
            if(d>1&&want!=d){island.x=x+dx*want/d;island.z=z+dz*want/d;}
        };
        // The island never gets out of sight. Without water of its own the boat has to stay clear of it.
        if(!follow)hold(camX,camZ,boat.ready?0.:235.,330.);
        if(boat.ready)hold(boat.x,boat.z,island.open?0.:235.,follow?330.:1e9);
    }
    SeaCamera camera()const{
        SeaCamera c;
        if(boat.ready&&opt.view==2&&walker.ashore()){
            // His own eyes. They ride a little calmer than his head.
            const float a=std::cos(yaw),b=std::sin(yaw),p=std::cos(pitch),q=std::sin(pitch);
            const float fw[]={a*p,q,b*p},r[]={-b,0,a},u[]={-a*q,p,-b*q};for(int i=0;i<3;i++){c.fwd[i]=fw[i];c.right[i]=r[i];c.up[i]=u[i];}
            const SeaPose l=landPose();const float3 e=make_float3(l.o.x+l.ax.x*walker.eye.x+l.ay.x*(walker.eye.y+eyeLag)+l.az.x*walker.eye.z,l.o.y+walker.eye.y+eyeLag,l.o.z+l.ax.z*walker.eye.x+l.az.z*walker.eye.z);
            c.eye[0]=e.x+a*.35f;c.eye[1]=e.y;c.eye[2]=e.z+b*.35f;c.focus=.62f*opt.lens*std::max(float(w),h*1.6f);return c;
        }
        if(boat.ready&&(opt.view==1||opt.view==2)){
            // Seated, across from the old man or in his place. The head follows about half of the rolling.
            SeaPose p=pose();auto unit=[](float3 v){float l=1.f/std::sqrt(v.x*v.x+v.y*v.y+v.z*v.z);return make_float3(v.x*l,v.y*l,v.z*l);};
            auto cross=[](float3 a,float3 b){return make_float3(a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x);};
            float3 up=unit(make_float3(p.ay.x*.5f,.5f+p.ay.y*.5f+1e-3f,p.ay.z*.5f)),fw=p.ax,side=unit(cross(fw,up));fw=cross(up,side);
            const bool his=opt.view==2&&keeper.ready;               // he looks astern
            float ca=std::cos(aYaw+(his?3.14159265f:0.f)),sa=std::sin(aYaw+(his?3.14159265f:0.f)),cb=std::cos(aPitch),sb=std::sin(aPitch);
            float3 g=make_float3(fw.x*ca+side.x*sa,fw.y*ca+side.y*sa,fw.z*ca+side.z*sa),s=make_float3(side.x*ca-fw.x*sa,side.y*ca-fw.y*sa,side.z*ca-fw.z*sa);
            float3 look=make_float3(g.x*cb+up.x*sb,g.y*cb+up.y*sb,g.z*cb+up.z*sb),u=cross(s,look);
            const float3 q=his?keeper.eye:keeper.ready?make_float3(-7.f,5.5f,0.f):make_float3(-3.6f,5.6f,0.f);
            float3 e=make_float3(p.o.x+p.ax.x*q.x+p.ay.x*q.y+p.az.x*q.z,p.o.y+p.ax.y*q.x+p.ay.y*q.y+p.az.y*q.z,p.o.z+p.ax.z*q.x+p.ay.z*q.y+p.az.z*q.z);
            c.eye[0]=e.x;c.eye[1]=e.y;c.eye[2]=e.z;
            const float3* from[]={&look,&s,&u};float* to[]={c.fwd,c.right,c.up};for(int i=0;i<3;i++){to[i][0]=from[i]->x;to[i][1]=from[i]->y;to[i][2]=from[i]->z;}
            c.focus=.62f*opt.lens*std::max(float(w),h*1.6f);return c;
        }
        float a=std::cos(yaw),b=std::sin(yaw),p=std::cos(pitch),q=std::sin(pitch);
        float fw[]={a*p,q,b*p},r[]={-b,0,a},u[]={-a*q,p,-b*q};
        for(int i=0;i<3;i++){c.fwd[i]=fw[i];c.right[i]=r[i];c.up[i]=u[i];}
        c.eye[0]=float(camX);c.eye[1]=eyeY;c.eye[2]=float(camZ);   // moveCamera keeps these small
        c.focus=.62f*opt.lens*std::max(float(w),h*1.6f);return c;
    }
    void save(const uchar4* pixels,const wstring& name){
        std::vector<uchar4> a(size_t(w)*h);
        cu(cudaMemcpy(a.data(),pixels,a.size()*4,cudaMemcpyDeviceToHost),"Reading the picture");
        for(auto& c:a)std::swap(c.x,c.z);
        Gdiplus::Bitmap b(w,h,w*4,PixelFormat32bppRGB,reinterpret_cast<BYTE*>(a.data()));
        CLSID png;CLSIDFromString(L"{557cf406-1a04-11d3-9a73-0000f81ef32e}",&png);
        if(b.Save(name.c_str(),&png)!=Gdiplus::Ok)throw std::runtime_error("Could not save the picture");
    }
    // What a film sounds like, as a WAV file: 48 kHz, two ears, 16 bits.
    static void saveSound(const std::vector<float>& a,const fs::path& name){
        std::ofstream f(name,std::ios::binary);
        auto put=[&](uint32_t v,int n){f.write(reinterpret_cast<const char*>(&v),n);};
        const uint32_t bytes=uint32_t(a.size()*2);
        f<<"RIFF";put(36+bytes,4);f<<"WAVEfmt ";put(16,4);put(1,2);put(2,2);put(48000,4);put(192000,4);put(4,2);put(16,2);f<<"data";put(bytes,4);
        for(float x:a){const int16_t v=int16_t(std::lround(std::clamp(x,-1.f,1.f)*32767));f.write(reinterpret_cast<const char*>(&v),2);}
        if(!f)throw std::runtime_error("Could not save the sound");
    }
    // One more picture for a film.
    void film(const uchar4* pixels,std::ofstream& to){
        std::vector<uchar4> a(size_t(w)*h);
        cu(cudaMemcpy(a.data(),pixels,a.size()*4,cudaMemcpyDeviceToHost),"Reading the picture");
        for(auto& c:a)std::swap(c.x,c.z);
        Gdiplus::Bitmap b(w,h,w*4,PixelFormat32bppRGB,reinterpret_cast<BYTE*>(a.data()));
        CLSID jpeg;CLSIDFromString(L"{557cf401-1a04-11d3-9a73-0000f81ef32e}",&jpeg);
        ULONG fine=91;Gdiplus::EncoderParameters how;how.Count=1;CLSIDFromString(L"{1d5be4b5-fa4a-452d-9cdd-5db35105e7eb}",&how.Parameter[0].Guid);
        how.Parameter[0].Type=4;how.Parameter[0].NumberOfValues=1;how.Parameter[0].Value=&fine;
        IStream* s=nullptr;if(CreateStreamOnHGlobal(nullptr,TRUE,&s)!=S_OK)throw std::runtime_error("Could not film");
        const bool ok=b.Save(s,&jpeg,&how)==Gdiplus::Ok;
        HGLOBAL m=nullptr;STATSTG size{};
        if(ok&&s->Stat(&size,STATFLAG_NONAME)==S_OK&&GetHGlobalFromStream(s,&m)==S_OK){to.write(static_cast<const char*>(GlobalLock(m)),std::streamsize(size.cbSize.QuadPart));GlobalUnlock(m);}
        s->Release();
        if(!ok||!to)throw std::runtime_error("Could not film");
    }
    const wchar_t* hourName()const{return opt.hour==0&&opt.look.clouds==2?L"Day":hours[opt.hour];}
    wstring shotName(){
        wchar_t* home=nullptr;size_t n=0;_wdupenv_s(&home,&n,L"USERPROFILE");
        fs::path dir=home?fs::path(home)/L"Pictures":fs::path(L".");free(home);
        if(!fs::exists(dir))dir=L".";
        for(int i=1;;i++){auto p=dir/(L"Ocean "+std::to_wstring(i)+L".png");if(!fs::exists(p))return p.wstring();}
    }
    // Runs one frame. Returns the picture so tests can inspect it.
    const uchar4* tick(float wall,bool timed){
        const bool step=!paused||stepOnce;stepOnce=false;
        sea.tuned=zone.tuned=view.tuned=opt.tuned;
        sea.listen=zone.listen=island.patch.listen=view.listen=hearing&&opt.sound;synth.volume=opt.sound?opt.volume*opt.volume*1.5f:0.f;synth.quiet=!step;
        hour+=(opt.hour-hour)*(1.f-std::exp(-wall*1.1f));
        if(std::abs(opt.hour-hour)<.002f)hour=float(opt.hour);
        swing+=(opt.look.sun-swing)*(1.f-std::exp(-wall*1.1f));
        if(std::abs(opt.look.sun-swing)<.002f)swing=float(opt.look.sun);
        double a=now();
        if(step){
            // The forcing changes over a few seconds, like a squall arriving.
            storm+=(moods[opt.mood].storm-storm)*(1.f-std::exp(-wall*.8f));seaStorm(sea,storm);
            if(boat.ready){
                const bool hands=opt.view<3&&walker.state==Walker::Aboard;
                float ahead=hands?float(key['W'])-float(key['S']):0.f,turn=hands?float(key['D'])-float(key['A']):0.f;
                if(opt.visit&&land.on)island.visit(boat,ahead,turn);
                if(island.moored&&hands){
                    // Leaning into the oars for a moment casts off. Not with the stroke that brought him here.
                    const bool pulls=ahead!=0||turn!=0;if(!pulls)eased=true;
                    casting=pulls&&eased?casting+wall:0.f;if(casting>.7f&&keeper.ready){island.lines(boat);say(L"Cast off");casting=0;}
                }
                if(opt.stroll&&!walker.ashore()&&island.moored&&island.tie>=1&&!leg&&walker.reach(ground,lying(),SeaLevel))climbOut();
                boat.row(island.moored?0.f:ahead+opt.row,island.moored?0.f:turn+opt.turn,hands&&key[VK_SHIFT]);
                const auto coast=islandWater(wall);
                if(land.on&&island.work(boat,wall))say(L"E   tie up at the landing",4);
                boat.step(sea,zone.impl?&zone:nullptr,viewVolume(view),wall,[this](double x,double z){return island.level(view,x,z);},coast.water?&coast:nullptr);
            }else{
                const auto coast=islandWater(wall);const SeaVolume v=viewVolume(view);
                sea.top=v.peak;seaStep(sea,wall);if(coast.water)patchStep(island.patch,sea,v,coast.where,wall);
            }
            viewSurface(view,sea,zone.impl?&zone:nullptr);clock+=wall;
            if(clock>7200.f)clock=0;
        }
        if(keeper.ready&&walker.state!=Walker::Ashore)keeper.update(boat,step?wall:0.f,opt.view==2);
        if(step){const double was=walker.eye.y;walk(wall,opt.view<3);const float up=float(walker.eye.y-was);eyeLag=std::fabs(up)>2.f?0.f:std::clamp((eyeLag-up*.55f)*std::exp(-wall*9.f),-.5f,.5f);}
        moveCamera(wall);
        if(timed){cudaDeviceSynchronize();physicsMs=(now()-a)*1000;a=now();}
        SeaFrame f;f.w=w;f.h=h;f.cam=camera();f.prev=fresh?f.cam:last;f.time=clock;f.storm=storm;f.hour=hour;f.swing=swing;f.reset=fresh;f.index=frame++;
        if(models){
            f.models=models;f.boat=pose();f.boat0=fresh?f.boat:boatWas;boatWas=f.boat;f.zone=zone.impl?&zone:nullptr;f.keeper=keeper.ready?keeper.bones:nullptr;
            f.lines=island.ropes(f.boat,f.line);
            for(int k=0;k<2;k++){f.oar[k]=oarPose(k);f.oar0[k]=fresh?f.oar[k]:oarWas[k];oarWas[k]=f.oar[k];}
            land=landPose();f.land=land;
            f.man=walker.ashore()?land:f.boat;f.man0=fresh||!manWas.on?f.man:manWas;manWas=f.man;f.stands=walker.stands;
            f.lamp=make_float3(land.o.x+land.ax.x*lampSpot.x+land.az.x*lampSpot.z,land.o.y+lampSpot.y,land.o.z+land.ax.z*lampSpot.x+land.az.z*lampSpot.z);
        }
        f.look=opt.look;f.delta=step?wall:0.f;
        // A paused, untouched view keeps gathering light and cleans itself up.
        const bool rest=!step&&!fresh&&std::memcmp(&f.cam,&last,sizeof last)==0&&hour==float(opt.hour)&&swing==float(opt.look.sun);
        still=rest?std::min(still+1,4096):0;f.still=still;
        f.patch=island.patch.impl?&island.patch:nullptr;
        if(step||fresh)viewShore(view,f,step?wall:0.f,island.patch.impl?&island.patch:nullptr,island.keep);
        const uchar4* p=viewDraw(view,sea,f);
        if(!view.status.problem.empty()){
            if(opt.bench||opt.check)throw std::runtime_error(view.status.problem);
            opt.look.dlss=0;opt.look.rr=false;say(L"DLSS is off.  "+wide(view.status.problem),9);
        }
        if(hearing&&opt.sound&&step){
            const SeaCamera& c=f.cam;
            sound::Frame g=ears.gather(sea,zone.impl?&zone:nullptr,island,boat,view,f.boat,make_float3(c.eye[0],c.eye[1],c.eye[2]),make_float3(c.right[0],c.right[1],c.right[2]),make_float3(c.fwd[0],c.fwd[1],c.fwd[2]),storm,opt.look.rain*.5f,opt.view==1||opt.view==2,wall,
                opt.gulls&&models?(hour<1?1.f-.3f*hour:.7f*std::max(0.f,2.f-hour)):0.f);        // by day most of all, at night they sleep
            g.steps=treads;g.foot=Listener::metres(treadAt.x,treadAt.y,treadAt.z);g.tread=tread;g.under=treadOn;
            g.wall=realDt;synth.feed(g);      // when the sea runs slower than the clock, so do the strokes, but not the pitch of the sound
        }
        last=f.cam;fresh=false;
        if(timed){cudaDeviceSynchronize();drawMs=(now()-a)*1000;}
        return p;
    }
    void show(const uchar4* p){
        target();
        cu(cudaGraphicsMapResources(1,&link),"Mapping the window image");
        cudaArray_t arr{};cudaError_t e=cudaGraphicsSubResourceGetMappedArray(&arr,link,0,0);
        if(e==cudaSuccess)e=cudaMemcpy2DToArrayAsync(arr,0,0,p,size_t(w)*4,size_t(w)*4,h,cudaMemcpyDeviceToDevice);
        cudaGraphicsUnmapResources(1,&link);cu(e,"Copying the picture");
        glViewport(0,0,w,h);glMatrixMode(GL_PROJECTION);glLoadIdentity();glOrtho(0,w,h,0,-1,1);glMatrixMode(GL_MODELVIEW);glLoadIdentity();
        glEnable(GL_TEXTURE_2D);glColor4f(1,1,1,1);glDisable(GL_BLEND);
        glBindTexture(GL_TEXTURE_2D,picture);quad(0,0,float(w),float(h));
        if(dirtyHud)drawHud();
        glEnable(GL_BLEND);glBlendFunc(GL_ONE,GL_ONE_MINUS_SRC_ALPHA);
        glBindTexture(GL_TEXTURE_2D,overlay);quad(0,0,float(hudW),float(hudH));
        SwapBuffers(dc);
    }
    int loop(){
        double before=now(),hudAt=0;bool noted=false;
        speaker=std::make_unique<Speaker>(synth);hearing=true;
        while(running){
            MSG m;while(PeekMessageW(&m,nullptr,0,0,PM_REMOVE)){TranslateMessage(&m);DispatchMessageW(&m);}
            if(!running)break;
            if(w<64||h<64){Sleep(20);before=now();continue;}
            double t=now(),real=t-before;before=t;
            // Follow the display rate smoothly. Slow frames slow the sea down.
            float goal=std::clamp(float(real),1.f/165,1.f/40);
            dt+=(goal-dt)*.08f;fps+=(1.f/std::max(1e-3f,float(real))-fps)*.05f;
            target();realDt=std::clamp(float(real),1.f/500,.1f);
            const uchar4* p=tick(dt,false);
            if(shoot){shoot=false;auto n=shotName();save(p,n);say(L"Saved to Pictures");}
            bool noting=t<noteUntil;
            if(t-hudAt>.5||noting!=noted){hudAt=t;noted=noting;dirtyHud=true;}
            show(p);
        }
        return 0;
    }
    int bench(){
        std::ofstream log(fs::path(opt.report.empty()?L"Ocean-benchmark.txt":opt.report));
        log<<std::fixed<<std::setprecision(2);
        for(int i=0;i<opt.warmup;i++)tick(1.f/60,false);
        cudaDeviceSynchronize();
        double physics=0,draw=0;std::vector<double> all;const uchar4* p=nullptr;
        std::ofstream reel;if(!opt.film.empty())reel.open(fs::path(opt.film),std::ios::binary);
        std::vector<float> track;
        hearing=opt.sound;                       // what listening costs the card belongs into the numbers, --silent leaves it out
        if(reel.is_open()&&opt.sound){std::vector<float> skip(1600);for(int i=0;i<60;i++){tick(1.f/60,false);synth.render(skip.data(),800);}}     // let the ears settle
        for(int i=0;i<opt.frames;i++){double a=now();p=tick(1.f/60,true);if(hearing&&reel.is_open()){track.resize(track.size()+1600);synth.render(track.data()+track.size()-1600,800);}physics+=physicsMs;draw+=drawMs;all.push_back((now()-a)*1000);if(reel.is_open())film(p,reel);}
        if(!track.empty())saveSound(track,fs::path(opt.film).replace_extension(L".wav"));
        std::sort(all.begin(),all.end());
        double mean=0;for(double a:all)mean+=a;mean/=all.size();
        auto h0=seaHealth(sea);
        cudaDeviceProp d{};cudaGetDeviceProperties(&d,0);
        log<<"Ocean 2.5    "<<d.name<<"    "<<w<<" x "<<h<<"    quality "<<sea.R<<"    storm "<<moods[opt.mood].storm<<"    "<<fs::path(hours[opt.hour]).string()<<"\n"
           <<fs::path(describe(opt.look,view.status)).string()<<"\n"<<"Optimization "<<(opt.tuned?"on":"off")<<"\n"
           <<sea.count<<" particles    "<<(seaBytes(sea)+seaBytes(zone)+seaBytes(island.patch)+viewBytes(view)+modelsBytes(models))/1048576.<<" MiB\n"
           <<"Mean ms    water and surface "<<physics/opt.frames<<"    drawing "<<draw/opt.frames<<"    frame "<<mean<<"    p95 "<<all[size_t(all.size()*.95)]<<"\n"
           <<"Throughput "<<1000/mean<<" fps\n"
           <<"Invalid "<<h0.invalid<<"    Outside "<<h0.outside<<"    Spray "<<h0.spray<<" of "<<sea.cap<<"    Mean height "<<h0.y<<"    Peak speed "<<h0.peak<<"\n";
        if(zone.impl){auto z=seaHealth(zone);log<<fs::path(fineName()).string()<<"    "<<zone.count-int(z.spare)<<" fine particles    invalid "<<z.invalid<<" outside "<<z.outside<<" spray "<<z.spray<<"\n";if(z.invalid||z.outside)return 1;}
        if(island.patch.impl){auto z=seaHealth(island.patch);log<<fs::path(surfNames[opt.look.surf]).string()<<"    "<<island.patch.count-int(z.spare)<<" particles    "<<seaBytes(island.patch)/1048576.<<" MiB    invalid "<<z.invalid<<" outside "<<z.outside<<" spray "<<z.spray<<"\n";if(z.invalid||z.outside)return 1;}
        if(boat.ready)log<<"Boat at "<<boat.x<<" "<<boat.y<<" "<<boat.z<<"    upright "<<boat.upright()<<"    speed "<<std::sqrt(Boat::dot(boat.v,boat.v))<<"\n";
        if(!opt.shot.empty())save(p,opt.shot);
        if(opt.profile){
            // Again, waiting after every stage to see where the time goes.
            const int n=60;stages.on=true;for(int i=0;i<n;i++)tick(1.f/60,false);stages.on=false;
            double sum=0;log<<"Stages, mean ms per frame\n";
            for(const auto& a:stages.all){sum+=a.ms/n;log<<"  "<<std::left<<std::setw(28)<<a.name<<std::right<<std::setw(8)<<a.ms/n<<"\n";}
            log<<"  "<<std::left<<std::setw(28)<<"together"<<std::right<<std::setw(8)<<sum<<"\n";
        }
        return h0.invalid||h0.outside?1:0;
    }
    // Drives the visible path as well: every mood, quality change, reset, pause.
    int check(){
        std::ofstream log(fs::path(opt.report.empty()?L"Ocean-check.txt":opt.report));
        auto verify=[&](const char* what){
            auto a=seaHealth(sea);
            log<<what<<"    invalid "<<a.invalid<<" outside "<<a.outside<<" mean height "<<a.y<<" peak "<<a.peak<<" spray "<<a.spray<<std::endl;
            if(a.invalid||a.outside||a.y<5||a.y>8)throw std::runtime_error(std::string("Check failed: ")+what);
        };
        // The late half alone looks at the island and notes every problem instead of stopping at the first.
        bool bad=false;auto wrong=[&](const std::string& what){if(!opt.late)throw std::runtime_error(what);log<<"PROBLEM  "<<what<<std::endl;bad=true;};
        const int startView=opt.view;opt.view=3;
        if(!opt.late){
        for(int m=0;m<5;m++){opt.hour=m%3;mood(m);for(int i=0;i<90;i++)show(tick(i%7?1.f/60:1.f/40,false));verify("mood");}
        for(int q=1;q<=4;q++){quality(q);for(int i=0;i<40;i++)show(tick(1.f/60,false));verify("quality");}
        quality(3);restart();show(tick(1.f/60,false));verify("reset");
        paused=true;int before=sea.frame;for(int i=0;i<5;i++)show(tick(1.f/60,false));
        if(sea.frame!=before)throw std::runtime_error("Pause failed");
        stepOnce=true;tick(1.f/60,false);if(sea.frame!=before+1)throw std::runtime_error("Single step failed");
        paused=false;camX=SeaL*64-3;camZ=2;key['W']=true;yaw=-.4f;for(int i=0;i<30;i++)show(tick(1.f/60,false));verify("far travel");key['W']=false;
        if(camX>SeaL*2||camZ<SeaL*60)throw std::runtime_error("The sea did not wrap around");
        if(boat.ready){
            auto afloat=[&](const char* what){
                log<<what<<"    boat height "<<boat.y<<" upright "<<boat.upright()<<" speed "<<std::sqrt(Boat::dot(boat.v,boat.v))<<" wet "<<boat.wet<<std::endl;
                if(!std::isfinite(boat.x+boat.y+boat.z)||boat.y<4||boat.y>26)throw std::runtime_error(std::string("The boat is lost: ")+what);
            };
            opt.view=0;mood(0);for(int i=0;i<200;i++)show(tick(1.f/60,false));launch();for(int i=0;i<300;i++)show(tick(1.f/60,false));afloat("calm water");
            if(boat.upright()<.9f||boat.wet<.2f)throw std::runtime_error("The boat does not float level in calm water");
            verify("boat in calm water");
            mood(4);for(int i=0;i<900;i++){opt.view=i/300;show(tick(i%5?1.f/60:1.f/40,false));if(i%300==299)afloat("monster storm");}
            verify("boat in a monster storm");
            boat.drop(boat.x,view.look.peak+3,boat.z,1.f,3.f);zone.fresh=true;for(int i=0;i<200;i++)show(tick(1.f/60,false));afloat("dropped upside down");
            // Rowing on a fresh calm sea, compared with a boat left to drift there:
            // forwards, then a turn, with every fineness of water.
            opt.view=0;mood(0);
            for(int r:{0,6,8,10}){
                double went[2];SeaPose p;float h0=0;
                fineWater(r);
                for(int rows=0;rows<2;rows++){
                    restart();launch();for(int i=0;i<120;i++)show(tick(1.f/60,false));
                    double x=boat.x,z=boat.z;p=pose();h0=std::atan2(p.ax.z,p.ax.x);
                    key['W']=rows>0;for(int i=0;i<420;i++)show(tick(1.f/60,false));
                    went[rows]=((boat.x-x)*p.ax.x+(boat.z-z)*p.ax.z)*.25;
                }
                const double ahead=went[1]-went[0];
                key['D']=true;key['W']=false;for(int i=0;i<300;i++)show(tick(1.f/60,false));key['D']=false;
                p=pose();float turned=std::atan2(p.ax.z,p.ax.x)-h0;turned-=6.2831853f*std::rint(turned/6.2831853f);
                log<<fs::path(fineName()).string()<<"    went "<<went[1]<<" m ahead in 7 s rowing, "<<went[0]<<" m drifting, then turned "<<turned*57.3f<<" degrees to starboard    fine particles "<<zone.count;
                if(zone.impl){auto q=seaHealth(zone);log<<" invalid "<<q.invalid<<" outside "<<q.outside<<" spray "<<q.spray;if(q.invalid||q.outside)throw std::runtime_error("The fine water broke");}
                log<<std::endl;afloat("rowing");verify("rowing");
                if(ahead<2||turned<.1f)throw std::runtime_error("Rowing does not work");
                if(r&&!zone.impl)throw std::runtime_error("The fine water did not start");
            }
            // Optimization must not change how the boat floats or rows.
            fineWater(8);
            double way[2],height[2];
            for(int on=0;on<2;on++){
                optimize(on>0);restart();launch();for(int i=0;i<120;i++)show(tick(1.f/60,false));
                double x=boat.x,z=boat.z,y=0;SeaPose p=pose();
                key['W']=true;for(int i=0;i<420;i++){show(tick(1.f/60,false));y+=boat.y/420;}key['W']=false;
                way[on]=((boat.x-x)*p.ax.x+(boat.z-z)*p.ax.z)*.25;height[on]=y;
                auto q=seaHealth(zone);
                log<<"optimization "<<(on?"on":"off")<<"    rowed "<<way[on]<<" m in 7 s, mean height "<<y<<"    fine particles "<<zone.count-int(q.spare)<<" invalid "<<q.invalid<<" outside "<<q.outside<<std::endl;
                if(q.invalid||q.outside)throw std::runtime_error("The fine water broke");
                afloat("rowing");verify("rowing");
            }
            if(way[1]<way[0]*.5-1||std::abs(height[1]-height[0])>.6)throw std::runtime_error("Optimization changed the boat");
            mood(4);for(int i=0;i<600;i++){if(i%50==49)optimize(!opt.tuned);show(tick(i%5?1.f/60:1.f/40,false));}
            {auto q=seaHealth(zone);if(q.invalid||q.outside)throw std::runtime_error("The fine water broke while switching");}
            afloat("switching in a monster storm");verify("switching in a monster storm");
            optimize(true);boat.drop(boat.x,view.look.peak+6,boat.z,1.f,3.f);for(int i=0;i<200;i++)show(tick(1.f/60,false));afloat("dropped upside down, optimized");
            {auto q=seaHealth(zone);if(q.invalid||q.outside)throw std::runtime_error("The fine water broke after a drop");}
            optimize(false);mood(0);
            opt.view=0;boat.drop(SeaL*64-1,20,3,0);zone.fresh=true;boat.v.x=60;for(int i=0;i<60;i++)show(tick(1.f/60,false));afloat("across the edge of the map");
            if(boat.x>SeaL*8)throw std::runtime_error("The boat did not wrap around");
            opt.view=startView;launch();fresh=true;
        }
        }
        w=900;h=700;for(int i=0;i<5;i++)show(tick(1.f/144,false));verify("resize");
        // Every way of drawing must give the same picture, apart from sharpness.
        w=1280;h=720;opt.hour=0;hour=0;mood(2);for(int i=0;i<30;i++)show(tick(1.f/60,false));
        const SeaQuality before2=opt.look;
        auto light=[&](const uchar4* p){
            std::vector<uchar4> a(size_t(w)*h);cu(cudaMemcpy(a.data(),p,a.size()*4,cudaMemcpyDeviceToHost),"Reading the picture");
            double sum=0;for(auto& c:a)sum+=.2126*c.x+.7152*c.y+.0722*c.z;return sum/a.size();
        };
        if(!opt.late){
        double fast=0;
        for(int path=0;path<2;path++)for(int dlss=0;dlss<5;dlss++)for(int rr=0;rr<=(path&&dlss?1:0);rr++){
            opt.look=SeaQuality{};opt.look.path=path!=0;opt.look.dlss=dlss;opt.look.rr=rr!=0;
            const uchar4* p=nullptr;for(int i=0;i<16;i++)show(p=tick(1.f/60,false));
            const double b=light(p);if(!path&&!dlss)fast=b;
            log<<fs::path(describe(opt.look,view.status)).string()<<"    brightness "<<b<<std::endl;
            if((dlss>0)!=view.status.neural)throw std::runtime_error("DLSS did not run");
            if(std::abs(b-fast)>.10*fast)throw std::runtime_error("A renderer changed the brightness of the picture");
        }
        for(int spp:{2,8,32})for(int bounces:{2,12}){
            opt.look=SeaQuality{};opt.look.path=true;opt.look.spp=spp;opt.look.bounces=bounces;opt.look.dlss=3;opt.look.rr=true;
            const uchar4* p=nullptr;for(int i=0;i<4;i++)show(p=tick(1.f/60,false));
            log<<fs::path(describe(opt.look,view.status)).string()<<"    brightness "<<light(p)<<std::endl;
        }
        // Clouds and fog at every time of day, in both renderers.
        for(int at=0;at<3;at++){
            opt.hour=at;hour=float(at);
            for(int clouds=0;clouds<3;clouds++)for(int mist=0;mist<3;mist++){
                double b[2];
                for(int path=0;path<2;path++){
                    opt.look=SeaQuality{};opt.look.clouds=clouds;opt.look.mist=mist;opt.look.path=path!=0;opt.look.dlss=1;opt.look.rr=path!=0;
                    opt.tuned=path&&mist==1;fresh=true;
                    const uchar4* p=nullptr;for(int i=0;i<24;i++)show(p=tick(1.f/60,false));
                    b[path]=light(p);
                }
                log<<fs::path(hours[at]).string()<<"    clouds "<<clouds<<" fog "<<mist<<"    brightness "<<b[0]<<" fast, "<<b[1]<<" path traced"<<std::endl;
                if(!(b[0]>2&&b[1]>2&&b[0]<250&&b[1]<250)||std::abs(b[0]-b[1])>.25*b[0]+4)throw std::runtime_error("Clouds or fog broke the picture");
            }
        }
        // Rain in both renderers, at every size it can be drawn, with everything else on.
        for(int at=0;at<3;at++)for(int rain=1;rain<3;rain++)for(int full=0;full<3;full++){
            opt.hour=at;hour=float(at);double b[2];
            for(int path=0;path<2;path++){
                opt.look=SeaQuality{};opt.look.rain=rain;opt.look.clouds=full;opt.look.mist=full?1:0;opt.look.path=path!=0;opt.look.dlss=path?1:0;opt.look.rr=path!=0;
                opt.tuned=path!=0;fresh=true;
                const uchar4* p=nullptr;for(int i=0;i<24;i++)show(p=tick(1.f/60,false));
                b[path]=light(p);
            }
            log<<fs::path(hours[at]).string()<<"    rain "<<rain<<(full==2?" with extreme clouds and fog":full?" with clouds and fog":"")<<"    brightness "<<b[0]<<" fast, "<<b[1]<<" path traced"<<std::endl;
            if(!(b[0]>2&&b[1]>2&&b[0]<250&&b[1]<250)||std::abs(b[0]-b[1])>.25*b[0]+4)throw std::runtime_error("Rain broke the picture");
        }
        // Light from the side and the surf at the island, in every storm.
        if(models)for(int at=0;at<3;at++)for(int full=0;full<3;full++){
            opt.hour=at;hour=float(at);double b[2];mood((at*3+full)%5);
            for(int path=0;path<2;path++){
                opt.look=SeaQuality{};opt.look.sun=1;swing=1;opt.look.surf=1;opt.look.moon=at?1:0;opt.look.clouds=full;opt.look.rain=full==1?2:0;opt.look.path=path!=0;opt.look.dlss=1;opt.look.rr=path!=0;
                opt.tuned=path!=0;fresh=true;
                const uchar4* p=nullptr;for(int i=0;i<150;i++)show(p=tick(i%9?1.f/60:1.f/24,false));
                b[path]=light(p);
            }
            log<<fs::path(hours[at]).string()<<"    surf, light from the side, sky "<<full<<", storm "<<moods[opt.mood].storm<<"    lift "<<view.swell<<"    brightness "<<b[0]<<" fast, "<<b[1]<<" path traced"<<std::endl;
            if(!(b[0]>2&&b[1]>2&&b[0]<250&&b[1]<250)||std::abs(b[0]-b[1])>.25*b[0]+4)throw std::runtime_error("Side light or surf broke the picture");
            if(view.upset||!(view.swell>.05f&&view.swell<16.f))throw std::runtime_error("The surf got out of hand");
        }
        verify("surf");
        }
        swing=0;mood(2);
        // Real surf at every size this card can hold: it must stay in one piece and keep its water.
        if(models)for(int size=2;size<5;size++){
            opt.look=SeaQuality{};opt.look.sun=1;opt.look.surf=size;opt.look.path=opt.look.rr=true;opt.look.dlss=1;opt.tuned=true;mood(size+1);fresh=true;
            const uchar4* p=nullptr;double ms=0,over=0;int least=1<<30,most=0;float low=1e9f,high=-1e9f;
            for(int i=0;i<720;i++){
                show(p=tick(i%50==49?1.f/24:1.f/60,i>=660));if(i>=660)ms+=physicsMs/60;
                if(i>=120&&island.patch.impl){const float a=island.surplus(view);low=std::min(low,a);high=std::max(high,a);if(i>=360)over+=a/360;}
                if(i>=120&&i%60==0&&island.patch.impl){const int c=island.patch.count-int(seaHealth(island.patch).spare);least=std::min(least,c);most=std::max(most,c);}
            }
            if(!island.patch.impl){log<<"Real surf "<<size-1<<" does not fit in the memory of this card"<<std::endl;break;}
            auto z=seaHealth(island.patch);
            log<<"Real surf "<<size-1<<"    "<<least<<" to "<<most<<" particles    "<<seaBytes(island.patch)/1048576.<<" MiB    all water "<<ms<<" ms    lift "<<view.swell<<"    peak speed "<<z.peak<<"    stands "<<over*25<<" cm above the sea, "<<low*25<<" to "<<high*25<<"    invalid "<<z.invalid<<" outside "<<z.outside<<"    brightness "<<light(p)<<std::endl;
            // It rises and falls with the swell, but on average it has to stand as high as the sea.
            // Under the monster storm it swings much further, so there it gets twice the room.
            if(z.invalid||z.outside||view.upset||std::abs(over)>(moods[opt.mood].storm>1.1f?2.4:1.2)||least<.6*most)wrong("The real surf broke");
            if(!(light(p)>2&&light(p)<250))wrong("The real surf broke the picture");
        }
        opt.look=SeaQuality{};opt.tuned=false;mood(2);for(int i=0;i<150;i++)show(tick(1.f/60,false));
        if(island.patch.impl)wrong("The real surf did not go away");
        verify("real surf");
        // To the landing: out of the open sea into the island's water, against the stone, tied
        // up in a storm, and away again. With the surf off, cheap and real.
        if(models&&boat.ready&&island.open)for(int run=0;run<3;run++){
            opt.look=SeaQuality{};opt.look.surf=run;opt.look.path=opt.look.rr=run>0;opt.look.dlss=1;opt.view=0;optimize(run!=1);mood(run?3:1);
            fineWater(8);restart();key['W']=false;
            auto dock=[&](const char* what){
                const auto a=seaHealth(zone),c=seaHealth(island.patch);const float free=island.toRock(boat.x,boat.y,boat.z);
                log<<"landing, surf "<<run<<", "<<what<<"    boat "<<std::hypot(boat.x-island.berthX(),boat.z-island.berthZ())*.25<<" m from its place, height "<<boat.y<<" upright "<<boat.upright()<<", rock "<<free*.25<<" m away, "
                   <<(island.carried?"on the island's water":"on the open sea")<<"    stands "<<island.surplus(view)*25<<" cm above the sea    fine water invalid "<<a.invalid<<" outside "<<a.outside<<"    island water "<<island.patch.count-int(c.spare)<<" invalid "<<c.invalid<<" outside "<<c.outside<<"    all water "<<physicsMs<<" ms"<<std::endl;
                if(a.invalid||a.outside||c.invalid||c.outside||view.upset||!std::isfinite(boat.x+boat.y+boat.z)||free<1.f||boat.upright()<.3f)wrong(std::string("The landing broke: ")+what);
            };
            boat.drop(island.berthX()+90,view.look.peak+2,island.berthZ(),3.14159265f);fresh=true;zone.fresh=true;
            for(int i=0;i<200;i++)show(tick(1.f/60,false));
            // The last part of the way with a good push, so that it gets there in time and hits hard.
            boat.drop(island.berthX()+40,island.crest(view,island.berthX()+40,island.berthZ(),6)+1,island.berthZ()-4,3.14159265f);zone.fresh=true;
            for(int i=0;i<90;i++)show(tick(1.f/60,false));
            key['W']=true;boat.v.x-=30;for(int i=0;i<420;i++){show(tick(i%50==49?1.f/24:1.f/60,true));if(i%60==0&&island.toRock(boat.x,SeaDepth+7,boat.z)>10)boat.v.x-=14;}
            key['W']=false;dock("rowed against the stone");
            if(!island.carried)wrong("The island's water does not carry the boat");
            lines();if(!island.moored)wrong("Cannot tie up at the landing");
            for(int i=0;i<900;i++)show(tick(1.f/60,i>890));dock("tied up");
            if(std::hypot(boat.x-island.berthX(),boat.z-island.berthZ())>6)wrong("The lines do not hold the boat");
            if(run==2)for(int size:{3,0,1,2}){opt.look.surf=size;for(int i=0;i<200;i++)show(tick(1.f/60,i>190));dock("other surf");}
            lines();boat.drop(boat.x+300,view.look.peak+2,boat.z,0.f);zone.fresh=true;opt.look.surf=run<2?run:0;for(int i=0;i<200;i++)show(tick(1.f/60,false));
            if(island.carried||island.patch.impl)wrong("The island's water did not go away");
            verify("away from the landing");
        }
        // Rowing in from 15 m out, against the waves, as you would. The last sea may be too much for him.
        if(models&&boat.ready&&island.open)for(int sea=1;sea<4;sea++){
            opt.look=SeaQuality{};opt.look.surf=1;opt.look.dlss=1;opt.view=0;optimize(true);mood(sea);restart();
            boat.drop(island.berthX()+60,view.look.peak+2,island.berthZ()+6,3.14159265f);fresh=true;zone.fresh=true;
            for(int i=0;i<240;i++)show(tick(1.f/60,false));
            const double from=std::hypot(boat.x-island.berthX(),boat.z-island.berthZ())*.25;opt.visit=true;int i=0;
            // Listen in as well: every layer has to say something, and nothing may crackle.
            hearing=opt.sound=true;double heard=0;size_t bits=0;bool clean=true;std::vector<float> two(1600);std::fill_n(synth.part,9,0.f);synth.peak=0;synth.least=1;
            auto listen=[&]{synth.render(two.data(),800);for(float x:two){clean=clean&&std::isfinite(x);heard+=x*x;bits++;}};
            for(;i<(sea==2?7200:2700)&&!(island.moored&&std::hypot(boat.x-island.berthX(),boat.z-island.berthZ())<3);i++){show(tick(1.f/60,false));listen();}
            opt.visit=false;const double left=std::hypot(boat.x-island.berthX(),boat.z-island.berthZ())*.25;
            log<<"rowing in, storm "<<moods[sea].storm<<"    from "<<from<<" m to "<<left<<" m in "<<i/60.<<" s"<<(island.moored?", tied up":"")<<"    height "<<boat.y<<" upright "<<boat.upright()<<std::endl;
            log<<"    sound "<<10*std::log10(heard/bits+1e-12)<<" dB, loudest "<<synth.peak<<", held back to "<<synth.least<<"    layers";
            for(float a:synth.part)log<<" "<<10*std::log10(a/bits+1e-12);
            log<<" dB"<<std::endl;hearing=false;
            if(!clean||synth.peak>1.f||heard/bits<1e-6||synth.part[0]<=0||synth.part[4]<=0||synth.part[5]<=0)wrong("The sound broke");
            // In a swell he has to get there. A rough sea can hold him off for a while, that is the weather, but it must not carry him away.
            if(!island.moored&&(sea==1||(sea==2&&left>from+5)))wrong("He cannot row to the landing");
            island.letGo();
        }
        // Out of the boat, up to the door, back down and into the boat again, in a swell and in rain.
        if(models&&boat.ready&&keeper.ready&&island.open)for(int run=0;run<2;run++){
            opt.look=SeaQuality{};opt.look.surf=1;opt.look.dlss=1;opt.look.rain=run*2;opt.view=run*2;optimize(true);mood(run?3:1);restart();
            boat.drop(island.berthX(),view.look.peak+2,island.berthZ(),3.14159265f);fresh=true;zone.fresh=true;
            for(int i=0;i<240;i++)show(tick(1.f/60,false));
            if(!island.moored)lines();
            for(int i=0;i<1200&&(island.tie<1||!walker.reach(ground,lying(),SeaLevel));i++)show(tick(1.f/60,false));
            leg=0;const int before=treads;int i=0;double worst=0,high=-99;bool sane=true;pose::V was{};float rise=0;
            auto look=[&]{
                const pose::V a=walker.at;sane=sane&&std::isfinite(a.x+a.y+a.z+walker.eye.x+walker.eye.y+walker.eye.z);
                if(walker.state==Walker::Ashore){if(rise>0)worst=std::max(worst,std::sqrt((a.x-was.x)*(a.x-was.x)+(a.y-was.y)*(a.y-was.y)+(a.z-was.z)*(a.z-was.z))*60);was=a;rise=1;high=std::max(high,a.z);}else rise=0;
            };
            climbOut();opt.stroll=8;
            for(;i<5400&&leg<8;i++){show(tick(1.f/60,i%30==29));look();}
            const double door=std::hypot(walker.place.x-5.9,walker.place.y+4.4);const int up=treads-before;
            opt.stroll=0;if(leg>=8)for(leg=0;leg<8;){                                    // the same way back
                static const double path[][2]={{5.9,-4.4},{3.4,-6.},{2.2,-8.6},{2.3,-10.4},{1.2,-11.1},{-1.5,-11.4},{-4.6,-10.8},{-6.3,-9.9}};
                const double dx=path[leg][0]-walker.place.x,dy=path[leg][1]-walker.place.y;
                if(std::hypot(dx,dy)<.35){leg++;continue;}
                if(++i>10800)break;
                const float3 to=onIsland(landPose(),{path[leg][0],path[leg][1],0}),from=onIsland(landPose(),{walker.place.x,walker.place.y,0});yaw=std::atan2(to.z-from.z,to.x-from.x);
                key['W']=true;show(tick(1.f/60,i%30==29));look();
            }
            key['W']=false;leg=0;const bool down=walker.off(walker.edge())<4.5;
            for(int k=0;k<1200&&!walker.reach(ground,lying(),SeaLevel);k++)show(tick(1.f/60,false));
            hand();for(int k=0;k<1500&&walker.ashore();k++,i++)show(tick(1.f/60,false));
            log<<"on foot, storm "<<moods[run?3:1].storm<<(run?", rain":"")<<"    door missed by "<<door<<" m, highest "<<high<<" m, "<<up<<" steps up, "<<treads-before-up<<" down, fastest "<<worst<<" m/s"
               <<(walker.ashore()?", still ashore":", back in the boat")<<" after "<<i/60.<<" s"<<std::endl;
            if(!sane||worst>4)wrong("The old man jumped");
            if(door>.6||up<25)wrong("He did not get to the door");
            if(!down)wrong("He did not get back to the landing");
            if(walker.ashore())wrong("He did not get back into the boat");
            verify("after the walk");walker=Walker();island.letGo();
        }
        opt.view=3;opt.tuned=false;mood(2);
        if(opt.late){log<<(bad?"There were problems.":"The island passed.")<<std::endl;return bad?1:0;}
        // The moon with and without clouds, alone and with all the weather there is.
        for(int at=0;at<3;at++)for(int moon=1;moon<3;moon++)for(int full=0;full<4;full++){
            opt.hour=at;hour=float(at);double b[2];
            for(int path=0;path<2;path++){
                opt.look=SeaQuality{};opt.look.moon=moon;opt.look.clouds=full==3?2:full>0;opt.look.mist=opt.look.rain=full==2?2:0;opt.look.path=path!=0;opt.look.dlss=1;opt.look.rr=path!=0;
                opt.tuned=path&&full!=1;fresh=true;
                const uchar4* p=nullptr;for(int i=0;i<24;i++)show(p=tick(1.f/60,false));
                b[path]=light(p);
            }
            log<<fs::path(hours[at]).string()<<"    moon "<<moon<<(full==3?" with extreme clouds":full==2?" with clouds, fog and rain":full?" with clouds":"")<<"    brightness "<<b[0]<<" fast, "<<b[1]<<" path traced"<<std::endl;
            if(!(b[0]>2&&b[1]>2&&b[0]<250&&b[1]<250)||std::abs(b[0]-b[1])>.25*b[0]+4)throw std::runtime_error("The moon broke the picture");
        }
        opt.hour=0;hour=0;opt.tuned=false;opt.look=SeaQuality{};opt.look.path=opt.look.rr=true;opt.look.dlss=1;
        mood(4);for(int i=0;i<240;i++){if(i%20==19)opt.look.clouds=(opt.look.clouds+1)%3;if(i%30==29)opt.look.mist=(opt.look.mist+1)%3;if(i%25==24)opt.look.rain=(opt.look.rain+1)%3;if(i%35==34)opt.look.moon=(opt.look.moon+1)%3;if(i%80==79)opt.hour=(opt.hour+1)%3;if(i%55==54)opt.look.sun^=1;if(i%45==44)opt.look.surf=(opt.look.surf+1)%4;show(tick(1.f/60,false));}
        verify("switching clouds, fog and light in a monster storm");opt.hour=0;hour=0;
        w=1000;h=620;for(int i=0;i<4;i++)show(tick(1.f/60,false));
        if(!view.status.neural)throw std::runtime_error("DLSS stopped after a resize");
        opt.look=before2;verify("light settings");
        log<<"All checks passed."<<std::endl;return 0;
    }
    int run(){open();return opt.check?check():opt.bench?bench():loop();}
};

int WINAPI wWinMain(HINSTANCE inst,HINSTANCE,PWSTR,int){
    Options o;
    o.look.path=o.look.rr=true;o.look.dlss=1;      // the best looking set that stays fast
    try{
        int n=0;wchar_t** a=CommandLineToArgvW(GetCommandLineW(),&n);
        for(int i=1;i<n;i++){
            wstring k=a[i];
            auto next=[&]()->wstring{if(++i>=n)throw std::runtime_error("Missing value after an option");return a[i];};
            if(k==L"--quality")o.quality=std::clamp(std::stoi(next()),1,4);
            else if(k==L"--storm")o.mood=std::clamp(std::stoi(next()),1,5)-1;
            else if(k==L"--hour")o.hour=std::clamp(std::stoi(next()),0,2);
            else if(k==L"--width")o.width=std::clamp(std::stoi(next()),64,7680);
            else if(k==L"--height")o.height=std::clamp(std::stoi(next()),64,4320);
            else if(k==L"--bench")o.bench=true;
            else if(k==L"--check")o.check=true;
            else if(k==L"--late")o.late=true;        // only the checks of the island
            else if(k==L"--frames")o.frames=std::stoi(next());
            else if(k==L"--warmup")o.warmup=std::stoi(next());
            else if(k==L"--yaw")o.yaw=std::stof(next());
            else if(k==L"--pitch")o.pitch=std::stof(next());
            else if(k==L"--lift")o.height0=std::stof(next());
            else if(k==L"--view")o.view=std::clamp(std::stoi(next()),0,3);
            else if(k==L"--row")o.row=std::stof(next());
            else if(k==L"--turn")o.turn=std::stof(next());
            else if(k==L"--fine"){o.fine=std::stoi(next());if(o.fine!=0&&o.fine!=6&&o.fine!=8&&o.fine!=10)throw std::runtime_error("--fine takes 0, 6, 8 or 10");}
            else if(k==L"--optimize")o.tuned=true;
            else if(k==L"--clouds")o.look.clouds=1;
            else if(k==L"--extreme")o.look.clouds=2;
            else if(k==L"--fog")o.look.mist=std::clamp(std::stoi(next()),0,2);
            else if(k==L"--rain")o.look.rain=std::clamp(std::stoi(next()),0,2);
            else if(k==L"--side")o.look.sun=1;
            else if(k==L"--ahead")o.ahead=std::stof(next());     // free camera: start this much closer to the island
            else if(k==L"--near")o.offing=std::max(4.f,std::stof(next()));     // start this far out from the landing
            else if(k==L"--tied"){o.offing=std::max(o.offing,6.f);o.tied=true;}      // tied up there
            else if(k==L"--visit")o.visit=true;      // he rows to the landing by himself
            else if(k==L"--stroll"){o.stroll=std::clamp(std::stoi(next()),1,8);}      // and climbs out there and walks
            else if(k==L"--trail")o.trail=std::stof(next());
            else if(k==L"--behind"){o.behind=true;o.yaw-=3.14159265f;}      // start on the side where the waves hit the rock
            else if(k==L"--surf")o.look.surf=std::clamp(std::stoi(next()),0,4);
            else if(k==L"--moon")o.look.moon=std::clamp(std::stoi(next()),0,2);
            else if(k==L"--friends")o.look.friends=std::clamp(std::stoi(next()),0,2);
            else if(k==L"--profile")o.profile=true;
            else if(k==L"--no-boat")o.boat=false;
            else if(k==L"--no-man")o.man=false;
            else if(k==L"--range")o.range=std::stof(next());
            else if(k==L"--path"){o.look.path=true;o.look.rr=false;}
            else if(k==L"--fast"){o.look.path=false;o.look.dlss=0;o.look.rr=false;}
            else if(k==L"--spp"){o.look.path=true;o.look.spp=std::clamp(std::stoi(next()),1,32);}
            else if(k==L"--bounces"){o.look.path=true;o.look.bounces=std::clamp(std::stoi(next()),1,16);}
            else if(k==L"--dlss")o.look.dlss=std::clamp(std::stoi(next()),0,4);
            else if(k==L"--rr"){o.look.path=o.look.rr=true;if(!o.look.dlss)o.look.dlss=1;}
            else if(k==L"--clarity")o.look.clarity=std::clamp(std::stof(next()),.4f,3.f);
            else if(k==L"--report")o.report=next();
            else if(k==L"--capture")o.shot=next();
            else if(k==L"--film")o.film=next();
            else if(k==L"--silent")o.sound=false;
            else if(k==L"--no-gulls")o.gulls=false;
            else if(k==L"--volume")o.volume=std::clamp(std::stof(next()),0.f,1.f);
            else if(k==L"--hurry")o.look.hurry=std::stof(next());
            else if(k==L"--lens")o.lens=std::clamp(std::stof(next()),.5f,8.f);       // a longer lens for pictures
            else throw std::runtime_error("Unknown option");
        }
        LocalFree(a);
        o.frames=std::max(1,o.frames);
        App app(inst,o);
        return app.run();
    }catch(const std::exception& e){
        if(o.bench||o.check){std::ofstream f(fs::path(o.report.empty()?L"Ocean-error.txt":o.report),std::ios::app);f<<"FAILED "<<e.what()<<"\n";}
        else MessageBoxW(nullptr,wide(e.what()).c_str(),L"Ocean",MB_OK|MB_ICONERROR);
        return 1;
    }
}
