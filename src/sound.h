#pragma once
// The sound of the storm. Nothing here is a recording: the game says 60 times a second
// what breaks, drips, knocks and blows, and where. This turns it into two ears.
// Lengths are in metres. No Windows and no CUDA in here, so that films and tests can use it.
#include "gull.h"
namespace sound {
// What there is to hear in one picture.
struct Frame {
    float wall=1.f/60;                               // seconds it lasts
    V3 ear,right{0,0,1},ahead{1,0,0};
    float aboard=0;                                  // 1: the listener sits in the boat
    float crash[Ways]{},roar[Ways]{};                // breaking water by direction: close and sharp, distant and dull
    float storm=0,wind=0;V3 wayWind{1,0,0};          // m/s and where it blows to
    float rain=0;                                    // 0 to 1
    int boatOn=0;V3 boat;float speed=0,press=1,splash=0,knock=0,scrape=0;   // splash: spray made around the boat
    struct Oar {V3 at;float under=0,speed=0,load=0,swing=0,drip=0;} oar[2];
    int lines=0;V3 line[2];float pull[2]{};          // ropes: where, and how tight
    int bolts=0;V3 bolt;float force=0;               // lightning so afar, and the last one
    int steps=0;V3 foot;float tread=0;int under=0;   // footsteps so far, and the last one. under: 0 stone, 1 grass, 2 wood
    float cheer=0;V3 bird[Flock::Birds];             // gulls: how much they feel like calling, and where they fly
};
// ------------------------------------------------------------------ things that sound
// A ringing thing that dies away: a bubble, a plank, a drop.
struct Ring {
    float x=0,y=0,c=1,s=0,rise=0,fade=0,l=0,r=0;int wait=0;bool on=false;
};
// A gust of noise: a splash.
struct Burst {bool on=false;float t=0,up=.01f,down=.1f,from=2000,to=800,gain=0,q=.8f;Filter f;Ears e;};
// Something that keeps ringing for a while: where bubbles are being made.
struct Fizz {float left=0,all=0,rate=0,tiny=.001f,big=.004f,gain=0,side=0,front=1;};
// Two dry things that stick and slip.
struct Creak {
    float phase=0,rate=60,gain=0,toGain=0,toRate=60,level=.6f,push=0,soft=0,round=0,was=0;Filter f[4];Ears e;
    float hz[4]{},q=10,bend=0,dull=0;
    void tune(const float* h,float w){q=w;for(int i=0;i<4;i++)hz[i]=h[i];slide(1);}
    void slide(float by){if(std::fabs(by-bend)<.004f)return;bend=by;for(int i=0;i<4;i++)f[i].tune(hz[i]*by,q);}
    float go(Dice& d){
        // Wood does not click, it lets go softly. Every slip is a rounded push, and they follow each other fast enough to groan.
        phase+=rate/Rate;
        if(phase>=1){phase-=1+.16f*d.two();level+=(.35f+.9f*d.one()-level)*.35f;push=level*(.85f+.3f*d.one());}
        push*=.988f;soft+=(push*gain-soft)*.09f;round+=(soft-round)*.09f;const float x=(round-was)*.75f;was=round;
        static const float w[4]={1.f,.8f,.5f,.28f};float y=0;for(int i=0;i<4;i++){f[i].go(x);y+=f[i].band*w[i];}
        dull+=(y-dull)*.22f;return dull;
    }
};
// ------------------------------------------------------------------ the whole thing
class Synth {
public:
    float volume=1;                                  // 0 to 1, may change at any time
    bool quiet=false;                                // paused: fade away
    Synth(){
        static const float wood[4]={430,790,1270,2150},rope[4]={225,405,660,1090};
        for(int i=0;i<Flock::Birds;i++){gull[i].born(i);patience[i]=1.f+13.f*dice.one();}
        for(int i=0;i<2;i++){lock[i].tune(wood,14);rope_[i].tune(rope,11);}
        for(int i=0;i<Ways;i++){way[i].dice=Dice(100+i);way[i].body.tune(900,.7f);way[i].deep.tune(92,.62f);way[i].floor.tune(170,.7f);way[i].air.tune(3300,.55f);}
        frothF.tune(2700,.6f);for(int e=0;e<2;e++)gust[e].tune(2200,.6f);
        plank[0].tune(610,3.2f);plank[1].tune(1130,3.f);plank[2].tune(2050,2.6f);leaf[0].tune(2600,.6f);leaf[1].tune(2600,.6f);
        for(int e=0;e<2;e++){afar[e].tune(620,.7f);farFloor[e].tune(55,.7f);hiss[e].tune(430,.60f);shade[e].tune(6200,.55f);buffet[e].tune(70,.7f);rumble[e].tune(125,.7f);crack[e].tune(480,.7f);dc[e].tune(34,.7f);}
    }
    // From the game, once per picture.
    void feed(const Frame& f){std::lock_guard<std::mutex> l(gate);if(waiting.size()>8)waiting.erase(waiting.begin());waiting.push_back(f);}
    // From the sound card: n pairs of samples, left and right.
    void render(float* out,int n){
        for(int i=0;i<n;){
            if(left<=0){take();left=Block;control(Block/Rate);}
            const int m=std::min(n-i,left);samples(out+2*i,m);i+=m;left-=m;
        }
    }
    float peak=0,least=1;                            // for tests: loudest sample, hardest that the limiter pressed
    int healed=0;float part[9]{};int solo=-1;                     // for tests: energy of every layer, and one layer alone
private:
    static constexpr int Block=64;
    std::mutex gate;std::vector<Frame> waiting;Frame f,was;bool any=false;
    int left=0;Dice dice{7};float clock=0;
    // Breaking water in one direction of the world.
    struct Way {Dice dice;Pink pink;Filter body,deep,floor,air;Ears e;Smooth close,afar,foam,grain;float a=0,b=0,c=0,toA=0,toB=0,toC=0,rough=1,toRough=1;} way[Ways];
    Ring ring[320];int nextRing=0;Burst burst[14];int nextBurst=0;Fizz fizz[24];int nextFizz=0;
    Creak lock[2],rope_[2];
    Filter plank[3],leaf[2],afar[2],farFloor[2],hiss[2],buffet[2],rumble[2],crack[2],dc[2];
    Pink pinkFar[2],pinkWind[2],pinkStorm[2];Filter wind1[2],wind2[2],whistle[2];
    struct Tick {float amp=0,now=0,fade=0,l=0,r=0;} tick[16];int nextTick=0;Filter shade[2];
    Pink pinkRain[2],pinkRoll;Smooth rush;float rushTo=1,tap=0,tap0=0,tap1=0;
    Smooth sea,blow,wet,boatNear,scrape,wash,volumeNow,hush;float farGain=0,windGain=0,whistleGain=0,buffetGain=0,rainGain=0,plankRate=0,scrapeGain=0,washGain=0;
    Filter scrapeF,washF,frothF,gust[2];Smooth surge,froth;float surgeTo=1,fizzTo=.5f,frothGain=0,washNow=0,frothNow=0;Ears scrapeE,washE,plankE;Pink washPink;
    float sway[4]{},limiter=0;
    float sinceSlam=1,sinceKnock=1,sinceDip[2]{1,1},underWas[2]{},swingWas[2]{},loadWas[2]{},pullWas[2]{},pressWas=1,lapIn=.4f;int boltsWas=-1,stepsWas=-1;
    // Thunder on its way. Many claps from many parts of a long bolt.
    struct Clap {float at=0,up=.01f,fade=1,low=0,high=0;};
    struct Storm {bool on=false;float t=0;Clap clap[26];int n=0;float side=0;V3 way;} storm[4];int nextStorm=0;
    float low=0,high=0,toLow=0,toHigh=0,stormSide=0,tired=1,tiredFar=1;bool used=false;
    void take(){
        std::lock_guard<std::mutex> l(gate);
        if(waiting.empty()||(age<f.wall*.98f&&any&&waiting.size()<3))return;
        f=waiting.front();waiting.erase(waiting.begin());age=0;fresh=true;
    }
    float age=1e9f;bool fresh=false;
    // Where something is, for these ears.
    void aim(V3 at,float& side,float& front,float& afar)const{
        const V3 d=at-f.ear;afar=length(d);const float k=1.f/std::max(.3f,afar);
        side=std::clamp(dot(d,f.right)*k,-1.f,1.f);front=std::clamp(dot(d,f.ahead)*k,-1.f,1.f);
    }
    // Kinder than nature, like a film: what is close to you is still there in a storm.
    float fall(float afar)const{return std::pow(1.6f/std::max(1.6f,afar),.72f)*(1.f+1.1f*std::min(1.3f,f.storm));}
    void ringAt(float hz,float seconds,float gain,float side,int wait=0,float rise=0){
        Ring& r=ring[nextRing];nextRing=(nextRing+1)%320;
        const float w=Tau*std::min(hz,15000.f)/Rate;
        r.x=0;r.y=1;r.c=std::cos(w);r.s=std::sin(w);r.fade=std::exp(-1.f/(seconds*Rate));r.rise=rise;r.wait=wait;r.on=true;
        side=.85f*std::clamp(side,-1.f,1.f);r.l=gain*std::sqrt(.5f*(1.f-side));r.r=gain*std::sqrt(.5f*(1.f+side));
    }
    // A bubble of radius r metres. It sings at 3 / r hertz, and the pitch climbs as it nears the surface.
    void bubble(float r,float gain,float side,int wait){
        const float hz=3.f/r,damp=.13f/r+.0072f*std::pow(r,-1.5f);
        ringAt(hz,1.f/damp,gain*std::pow(r*300.f,.55f),side,wait,dice.one()<.35f?damp*.09f*dice.one():0.f);
    }
    void splash(V3 at,float hard,float size){       // hard: 0 to 1 and more. size: metres
        float side,front,afar;aim(at,side,front,afar);const float g=fall(afar)*hard;
        Burst& b=burst[nextBurst];nextBurst=(nextBurst+1)%14;
        // The hull drops onto the water: a soft rush and much foam. No low tones, they sound like a drum.
        b=Burst{};b.on=true;b.up=.035f+.030f*size;b.down=.10f+.16f*size;b.from=1900.f-500.f*size;b.to=700.f;b.gain=.34f*g;b.q=.5f;b.e.place(side,front,1);b.e.block(1);
        Fizz& z=fizz[nextFizz];nextFizz=(nextFizz+1)%24;
        z.left=z.all=.28f+.35f*size;z.rate=(190.f+240.f*size)*std::min(1.5f,.4f+hard);z.tiny=.0011f;z.big=.0036f+.0014f*size;z.gain=.12f*g;z.side=side;z.front=front;
    }
    // An oar blade slides in, or comes out. No slap: a soft push of water, a few big bubbles that close
    // behind the wood, never the same ones, and a cloud of tiny ones that thins out.
    void dip(V3 at,float hard,bool in){
        float side,front,afar;aim(at,side,front,afar);
        const float g=std::pow(1.6f/std::max(1.6f,afar),.72f)*(1.f+.35f*std::min(1.3f,f.storm))*hard*(.7f+.6f*dice.one());
        Burst& b=burst[nextBurst];nextBurst=(nextBurst+1)%14;b=Burst{};b.on=true;b.q=.55f;
        Fizz& z=fizz[nextFizz];nextFizz=(nextFizz+1)%24;z.side=side;z.front=front;
        if(in){
            b.up=.022f+.012f*dice.one();b.down=.075f+.04f*dice.one();b.from=1250.f+350.f*dice.one();b.to=420.f;b.gain=.20f*g;
            z.left=z.all=.22f+.14f*dice.one();z.rate=330.f;z.tiny=.0011f;z.big=.0046f;z.gain=.095f*g;
            const int n=2+int(3.f*dice.one());        // below some 500 Hz a single bubble goes "doonk"
            for(int i=0;i<n;i++)bubble(.0036f+.0022f*dice.one(),.040f*g*(.4f+.6f*dice.one()),side,int((.012f+.13f*dice.one())*Rate));
        }else{
            b.up=.030f;b.down=.07f;b.from=1500.f;b.to=800.f;b.gain=.055f*g;
            z.left=z.all=.30f;z.rate=75.f;z.tiny=.0010f;z.big=.0032f;z.gain=.075f*g;
        }
        b.e.place(side,front,1);b.e.block(1);
    }
    void knock(V3 at,float hard,float deep){        // wood. deep: 0 a pin, 1 the whole hull
        float side,front,afar;aim(at,side,front,afar);const float g=fall(afar)*hard;
        static const float tiny[5]={560,870,1290,1830,2600},big[5]={78,131,214,322,498};
        for(int i=0;i<5;i++){
            const float hz=tiny[i]+(big[i]-tiny[i])*deep,j=1.f+.04f*dice.two();
            ringAt(hz*j,(.013f+.021f*deep)/(1.f+.35f*i),g*(.34f+.62f*deep)/(1.f+.38f*i)*(.6f+.4f*dice.one()),side,int(dice.one()*90));
        }
        Burst& b=burst[nextBurst];nextBurst=(nextBurst+1)%14;
        b=Burst{};b.on=true;b.up=.0008f;b.down=.012f+.045f*deep;b.from=2600.f-1700.f*deep;b.to=700.f-480.f*deep;b.gain=(.34f+.9f*deep)*g;b.q=.8f;b.e.place(side,front,1);b.e.block(1);
    }
    // A boot comes down: the heel, and a moment later the sole. Soft, with some grit under it or some water; never a thud.
    void footfall(V3 at,float hard,int kind){
        float side,front,afar;aim(at,side,front,afar);const float g=fall(afar)*hard*(.75f+.5f*dice.one()),damp=std::min(1.f,wet.now);
        const bool grass=kind==1;
        for(int k=0;k<2;k++){
            Burst& b=burst[nextBurst];nextBurst=(nextBurst+1)%14;b=Burst{};b.on=true;b.q=.55f;b.t=-(k?.085f+.05f*dice.one():0.f);
            b.up=grass?.016f:.006f;b.down=(grass?.050f:.024f)*(k?1.35f:1.f);
            b.from=(grass?1500.f:1250.f)+500.f*dice.one()+(k?500.f:0.f);b.to=grass?900.f:620.f;b.gain=(k?.42f:.56f)*(grass?.75f:1.f)*g;
            b.e.place(side,front,1);b.e.block(1);
        }
        if(damp>.05f){                               // wet ground: a thin film squeezed out from under the sole
            Fizz& z=fizz[nextFizz];nextFizz=(nextFizz+1)%24;z.left=z.all=.11f+.07f*dice.one();z.rate=260.f*damp;z.tiny=.0008f;z.big=.0021f;z.gain=.17f*g*damp;z.side=side;z.front=front;
        }
    }
    void thunder(){
        // The towers stand 25 to 45 km away. From there nobody hears a thing: in fair weather it stays silent,
        // and in a storm it sounds as if it were 1 to 3 km off.
        const float here=std::clamp((f.storm-.45f)/.40f,0.f,1.f);if(here<=0)return;
        Storm& s=storm[nextStorm];nextStorm=(nextStorm+1)%4;s=Storm{};s.on=true;
        const float real=length(f.bolt)*.001f,km=std::clamp(.9f+(real-20.f)*.085f,.9f,3.2f);
        const float lead=km*2.92f,k=1.f/std::max(1e-3f,length({f.bolt.x,0,f.bolt.z}));s.way={f.bolt.x*k,0,f.bolt.z*k};
        const float loud=(.55f+.65f*f.force)*std::pow(1.4f/km,.8f)*here;
        // Many pushes that run into each other: a roll that swells and dies away, not a row of thumps.
        s.n=20+int(dice.one()*6);float at=0;const float crest=.06f+.16f*dice.one();
        for(int i=0;i<s.n;i++){
            Clap& c=s.clap[i];const float late=float(i)/s.n;
            c.at=lead+at;at+=(.18f+.50f*dice.one())*(.7f+.8f*late);
            const float swell=std::min(1.f,.62f+.38f*late/crest)*(late<.45f?1.f:std::pow(1.f-(late-.45f)/.60f,1.5f)),a=.42f*loud*swell*(.55f+.45f*dice.one());
            c.up=(i==0?.03f:.12f)+.04f*km+.25f*late;c.fade=.90f+.60f*dice.one()+.90f*late;c.low=a*(.8f+.3f*dice.one());
            c.high=a*std::max(.06f,1.0f-.30f*km)*(1.f-.8f*late)*(.6f+.4f*dice.one())*(i<3?1.4f:1.f);
        }
    }
    // Everything that does not have to happen in every sample.
    void control(float dt){
        age+=dt;clock+=dt;
        if(fresh){news();fresh=false;}
        any=any||age<1;
        const float calm=quiet||!any||age>1.5f?0.f:1.f;hush.go(calm,.35f,dt);volumeNow.go(volume,.05f,dt);
        for(int i=0;i<4;i++)sway[i]+=(dice.two()-sway[i])*dt*(.9f+.7f*i);
        // Breakers. Ears get used to a loud sea and notice what sticks out of it, so every wave is
        // held against the last few seconds. The sea itself only grows a little louder with its power.
        float all=0,power=0,dull=0;
        for(int i=0;i<Ways;i++){power+=f.crash[i];dull+=f.roar[i];}
        power/=Ways;dull/=Ways;
        if(any){if(!used){used=true;tired=power+.002f;tiredFar=dull+.002f;}const float k=1.f-std::exp(-dt/7.f);tired+=(power+.002f-tired)*k;tiredFar+=(dull+.002f-tiredFar)*k;}
        const float body=.058f*std::pow(tired,.30f),haze=.060f*std::pow(tiredFar,.20f);
        for(int i=0;i<Ways;i++){
            Way& w=way[i];
            const float x=f.crash[i]/tired,a=std::min(.75f,body*std::pow(x/(1.f+x*.04f),.78f)),b=std::min(.5f,haze*std::pow(f.roar[i]/tiredFar,.65f));
            w.close.go(a,a>w.close.now?.045f:.38f,dt);w.afar.go(b,b>w.afar.now?.15f:.8f,dt);
            w.foam.go(a,a>w.foam.now?.12f:1.7f,dt);                    // the foam goes on fizzing
            w.grain.go(1.f+1.1f*w.dice.two(),.05f,dt);w.toRough=std::clamp(w.grain.now,.35f,1.8f);
            w.toA=.85f*w.close.now+.22f*w.afar.now;w.toB=.62f*w.close.now*std::min(1.6f,.25f+4.f*w.close.now)+.22f*w.afar.now;w.toC=.62f*w.foam.now*(.45f+.55f*w.toRough);
            w.body.tune(520.f+2300.f*std::min(1.f,w.close.now*1.5f/(.05f+w.afar.now+w.close.now))*(.8f+.2f*w.toRough),.62f);
            const float t=Tau*(i+.5f)/Ways;const V3 d{std::cos(t),0,std::sin(t)};
            w.e.place(dot(d,f.right),dot(d,f.ahead),1);w.e.block(.12f);all+=4.f*b*b+a*a;
        }
        sea.go(std::sqrt(all),1.2f,dt);
        for(int e=0;e<2;e++)afar[e].tune(330.f+420.f*std::min(1.3f,f.storm)+90.f*sway[e],.6f);
        farGain=(.016f+.040f*f.storm+.10f*std::min(1.5f,sea.now))*(1.f+.35f*sway[2]);
        // Wind. It is loudest when you face across it, and it whistles when it means it.
        blow.go(f.wind,.18f,dt);const float w=blow.now,across=1.f-.35f*std::fabs(dot(f.wayWind,f.ahead));
        for(int e=0;e<2;e++){
            wind1[e].tune(150.f+17.f*w+45.f*sway[e],.75f);wind2[e].tune(390.f+34.f*w+120.f*sway[e+1],2.2f);whistle[e].tune(700.f+42.f*w+(e?9.f:0.f)+160.f*sway[3],16.f);
        }
        windGain=.30f*std::pow(w/14.f,1.6f)*across;whistleGain=.020f*std::pow(std::max(0.f,w-6.f)/8.f,2.f);buffetGain=.10f*std::pow(w/14.f,2.f);
        // Rain.
        wet.go(f.rain,.8f,dt);rainGain=.080f*std::pow(wet.now,.7f);
        if(dice.one()<dt*2.2f)rushTo=.88f+.24f*dice.one();rush.go(rushTo,.4f,dt);rainGain*=rush.now;
        // A drop close by is a tick of a few thousandths of a second. Most are faint, a few are clear.
        for(float n=70.f*std::pow(wet.now,.8f)*dt;n>0;n-=1)if(dice.one()<n){
            Tick& k=tick[nextTick];nextTick=(nextTick+1)%16;const float a=dice.one(),side=dice.two();
            k.now=0;k.amp=(.05f+1.f*a*a*a*a*a*a)*.30f;k.fade=std::exp(-1.f/((.0025f+.0055f*dice.one())*Rate));k.l=std::sqrt(.5f*(1.f-.85f*side));k.r=std::sqrt(.5f*(1.f+.85f*side));
        }
        for(float n=60.f*std::pow(wet.now,.8f)*dt;n>0;n-=1)if(dice.one()<n){       // some leave a bubble that rings
            const float a=dice.one();ringAt(1400.f*std::pow(3.2f,dice.one()),.0022f+.0050f*dice.one(),.060f*(.12f+1.f*a*a*a*a*a),dice.two(),int(dice.one()*Block),dice.one()<.4f?14.f*dice.one():0.f);
        }
        float side=0,front=1,afar=50;if(f.boatOn)aim(f.boat,side,front,afar);
        const float nigh=f.boatOn?fall(afar):0.f;boatNear.go(nigh,.1f,dt);plankRate=95.f*wet.now*(nigh>.15f?1.f:0.f)*rush.now;plankE.place(side,front,1,.6f);plankE.block(.1f);
        // The boat: water along the planks, and stone.
        const float run=std::min(1.6f,f.speed*.55f);
        if(dice.one()<dt*13.f)surgeTo=.25f+1.5f*dice.one()*dice.one();
        if(dice.one()<dt*24.f)fizzTo=1.9f*dice.one()*dice.one();
        surge.go(surgeTo,.045f,dt);froth.go(fizzTo,.025f,dt);
        wash.go(f.boatOn?nigh*(.035f*run+.13f*std::pow(std::min(30.f,f.splash),.32f)):0.f,.14f,dt);washF.tune(430.f+420.f*std::min(1.3f,std::sqrt(f.splash))+170.f*sway[1]+160.f*surge.now,.6f);washGain=1.35f*wash.now*surge.now;frothGain=.075f*wash.now*froth.now;washE.place(side,front,1,.45f);washE.block(.1f);
        scrape.go(nigh*std::min(1.f,f.scrape),.03f,dt);scrapeF.tune(900.f+500.f*sway[2],1.6f);scrapeGain=.22f*scrape.now;scrapeE.place(side,front,1);scrapeE.block(.1f);
        if(f.boatOn){
            // Gurgling along the hull, and tiny waves that lap against it now and then.
            if(dice.one()<dt*(4.f+20.f*run+50.f*std::min(1.f,f.splash)))bubble(.0012f+.0032f*dice.one()*dice.one(),.070f*nigh*(.4f+.6f*dice.one()),side+.5f*dice.two(),int(dice.one()*Block));
            lapIn-=dt*(.5f+f.storm*1.3f+run);
            if(lapIn<0){lapIn=.35f+1.7f*dice.one();const float g=nigh*(.30f+.45f*dice.one());Fizz& z=fizz[nextFizz];nextFizz=(nextFizz+1)%24;z.left=.10f+.16f*dice.one();z.rate=90;z.tiny=.0025f;z.big=.012f;z.gain=.11f*g;z.side=std::clamp(side+.6f*dice.two(),-1.f,1.f);}
        }
        for(Fizz& z:fizz)if(z.left>0){
            z.left-=dt;const float thin=z.all>0?std::max(0.f,z.left/z.all):1.f;float n=z.rate*dt*(.25f+.75f*thin);
            while(n>0){if(dice.one()<n){const float r=z.tiny*std::pow(z.big/z.tiny,dice.one()*dice.one());bubble(r,z.gain*(.35f+.65f*dice.one())*(.4f+.6f*thin),std::clamp(z.side+.12f*dice.two(),-1.f,1.f),int(dice.one()*Block));}n-=1;}
        }
        for(int i=0;i<2;i++){
            // Oars: the shaft groans in the lock while he pulls, and the lifted blade drips.
            const Frame::Oar& o=f.oar[i];float s,fr,d;aim(o.at,s,fr,d);const float g=f.boatOn?fall(d):0.f;
            const float turning=std::fabs(o.swing);
            if(o.load>.05f){if(!pulling[i]){pulling[i]=true;mood[i]=dice.one()<.35f?1.f:.12f+.35f*dice.one();tug2[i]=dice.one();bent[i]=.92f+.16f*dice.one();}bent[i]=std::clamp(bent[i]+dt*(.22f-.10f*turning),.8f,1.35f);}else pulling[i]=false;
            lock[i].slide(bent[i]+.02f*sway[i]);
            lock[i].toGain=g*5.f*mood[i]*std::min(1.f,o.load)*std::min(1.f,turning*.9f);lock[i].toRate=(58.f+46.f*turning)*(1.f+.10f*sway[i+1]);lock[i].gain+=(lock[i].toGain-lock[i].gain)*.08f;lock[i].rate+=(lock[i].toRate-lock[i].rate)*.05f;
            float bs=0,bf=1,bd=9;aim(f.boat,bs,bf,bd);lock[i].e.place(.7f*bs+.3f*s,bf,1);lock[i].e.block(.1f);
            if(o.drip>.05f&&dice.one()<dt*42.f*o.drip)bubble(.0009f+.0016f*dice.one(),.10f*g*(.3f+.7f*dice.one()),s,int(dice.one()*Block));
            if(o.under>.15f&&o.load>.04f&&dice.one()<dt*(20.f+75.f*tug2[i])*std::min(1.f,o.load))bubble(.0014f+.0036f*dice.one()*dice.one(),.12f*g*std::min(1.f,.3f+o.load),s,int(dice.one()*Block));
            // Ropes complain while they are being stretched.
            Creak& r=rope_[i];aim(f.line[i],s,fr,d);const float t=i<f.lines?f.pull[i]:0.f,rate=std::fabs(t-pullWas[i])/std::max(1e-3f,dt)+.45f*f.speed*std::min(1.f,t);       // or hauled in under load
            tug[i].go(rate,.10f,dt);pullWas[i]=t;
            r.toGain=(i<f.lines?fall(d):0.f)*5.f*std::min(1.f,t)*std::min(1.f,tug[i].now*1.4f);r.slide(.86f+.30f*std::min(1.2f,t));r.toRate=(34.f+30.f*std::min(1.5f,tug[i].now))*(1.f+.12f*sway[i]);r.gain+=(r.toGain-r.gain)*.06f;r.rate+=(r.toRate-r.rate)*.05f;r.e.place(s,fr,1);r.e.block(.1f);
        }
        // Thunder.
        toLow=toHigh=0;
        // Gulls. Now and then one calls, and a laugh is catching.
        for(int i=0;i<Flock::Birds;i++){
            Gull& b=gull[i];if(f.cheer>0)patience[i]-=dt*f.cheer;
            if(patience[i]<0&&!b.on){
                patience[i]=6.f+17.f*dice.one();const float w=dice.one();
                if(w<.36f){b.laugh(1);for(int k=0;k<Flock::Birds;k++)if(k!=i&&dice.one()<.22f)patience[k]=std::min(patience[k],1.f+3.5f*dice.one());}
                else if(w<.80f)b.cry(1);else b.sigh(1);
            }
            if(!b.on)continue;
            float s,fr,d;aim(f.bird[i],s,fr,d);
            b.hush.tune(1800.f+9000.f*std::exp(-d/45.f),.6f);b.ears.place(s,fr,GullLoud*std::pow(12.f/std::max(12.f,d),.95f),.25f);b.ears.block(.08f);b.control(Block);
        }
        for(Storm& s:storm)if(s.on){
            s.t+=dt;bool more=false;float a=0,b=0;
            for(int i=0;i<s.n;i++){const Clap& c=s.clap[i];const float q=s.t-c.at;if(q<0){more=true;continue;}const float e=(1.f-std::exp(-q/c.up))*std::exp(-q/c.fade);a+=c.low*e;b+=c.high*std::exp(-q/(.35f*c.fade))*(1.f-std::exp(-q/(.4f*c.up)));if(q<6*c.fade)more=true;}
            toLow+=a;toHigh+=b;if(a>1e-3f)stormSide=dot(s.way,f.right);s.on=more;
        }
    }
    static constexpr float GullLoud=.32f;Gull gull[Flock::Birds];Echo echo;float tail=0;float patience[Flock::Birds]{},birdFar[Flock::Birds]{};
    Smooth tug[2];bool pulling[2]{};float mood[2]{.3f,.3f},tug2[2]{.5f,.5f},bent[2]{1,1};
    // A new picture: what has just happened?
    void news(){
        if(!f.boatOn)pressWas=1;
        for(int i=0;i<2;i++){
            const Frame::Oar& o=f.oar[i];
            // The blade's speed through the water jumps about with every ripple, so it only colours the sound.
            sinceDip[i]+=f.wall;const float brisk=.60f+.12f*std::min(3.f,o.speed);
            if(f.boatOn&&o.under>.12f&&underWas[i]<=.12f&&sinceDip[i]>.40f){dip(o.at,brisk,true);sinceDip[i]=0;}
            if(f.boatOn&&o.under<=.08f&&underWas[i]>.08f)dip(o.at,brisk,false);
            // The shaft takes up the slack in the lock at both ends of the stroke.
            if(f.boatOn&&o.load>.10f&&loadWas[i]<=.10f)knock(f.boat,(.025f+.045f*std::min(1.f,o.load))*(.4f+.9f*dice.one()),0.f);
            if(f.boatOn&&o.swing*swingWas[i]<0&&std::fabs(o.swing-swingWas[i])>.10f)knock(f.boat,.03f*(.4f+.9f*dice.one()),0.f);
            underWas[i]=o.under;swingWas[i]=o.swing;loadWas[i]=o.load;
        }
        if(f.boatOn){
            // The hull slams when the water suddenly carries much more than its weight.
            const float slam=f.press-std::max(1.f,pressWas);
            sinceSlam+=f.wall;sinceKnock+=f.wall;
            if(slam>.80f&&sinceSlam>.7f){splash(f.boat,std::min(1.4f,.15f+.55f*(slam-.8f)),1.f);sinceSlam=0;}
            pressWas+=(f.press-pressWas)*std::min(1.f,f.wall*9.f);
            if(f.knock>.10f&&sinceKnock>.30f){knock(f.boat,std::min(1.1f,.9f*(f.knock-.08f)),.45f);sinceKnock=0;}        // a touch is not a blow
        }
        for(int i=0;i<Flock::Birds;i++){        // a bird that comes closer sounds a little higher
            const float d=length(f.bird[i]-f.ear),v=birdFar[i]>0?std::clamp((d-birdFar[i])/std::max(1e-3f,f.wall),-16.f,16.f):0.f;birdFar[i]=d;gull[i].dop+=(343.f/(343.f+v)-gull[i].dop)*.2f;
        }
        if(boltsWas>=0&&f.bolts>boltsWas)thunder();
        if(stepsWas>=0&&f.steps>stepsWas)footfall(f.foot,f.tread,f.under);
        boltsWas=f.bolts;stepsWas=f.steps;was=f;
    }
    void samples(float* out,int n){
        const float t=1.f/Block;
        for(int i=0;i<n;i++){
            float p[9][2]{};                           // breakers, distance, wind, rain, bubbles and planks, splashes, creaks, thunder, gulls
            for(Way& w:way){
                w.a+=(w.toA-w.a)*t;w.b+=(w.toB-w.b)*t;w.c+=(w.toC-w.c)*t;w.rough+=(w.toRough-w.rough)*t;
                if(w.a+w.b+w.c<2e-4f)continue;
                const float white=w.dice.two(),k=w.pink.go(white);
                w.body.go(k*2.1f);w.floor.go(w.body.low);w.deep.go(k*2.6f);w.air.go(white*.5f);
                w.e.go((w.floor.high*w.a+w.air.band*w.c)*w.rough+w.deep.band*w.b,p[0]);
            }
            for(int e=0;e<2;e++){
                afar[e].go(pinkFar[e].go(dice.two()));farFloor[e].go(afar[e].low);p[1][e]+=farFloor[e].high*farGain*2.2f;
                const float w=pinkWind[e].go(dice.two());
                wind1[e].go(w);wind2[e].go(w);whistle[e].go(w);buffet[e].go(w*(1.f+.8f*sway[3]));
                gust[e].go(wind1[e].band*windGain*1.2f+wind2[e].band*windGain*.95f+whistle[e].band*whistleGain+buffet[e].low*buffetGain);p[2][e]+=gust[e].low;
                if(rainGain>1e-4f){
                    float d=0;for(Tick& k:tick)if(k.amp>1e-5f)d+=k.now*(e?k.r:k.l);
                    leaf[e].go(d*dice.two());hiss[e].go(pinkRain[e].go(dice.two())*3.f);shade[e].go(hiss[e].high*rainGain+leaf[e].high);p[3][e]+=shade[e].low;
                }
            }
            if(rainGain>1e-4f)for(Tick& k:tick)if(k.amp>1e-5f){k.amp*=k.fade;k.now+=(k.amp-k.now)*.06f;}
            if(plankRate>0){
                const float a=dice.one()<plankRate/Rate?.4f+4.f*dice.one()*dice.one()*dice.one():0.f;tap0+=(a*dice.two()*14.f-tap0)*.060f;tap1+=(tap0-tap1)*.060f;tap+=(tap1-tap)*.12f;float y=0;for(int k=0;k<3;k++){plank[k].go(tap);y+=plank[k].band*(k==0?1.f:.7f);}
                plankE.go(y*.30f*boatNear.now,p[3]);
            }
            for(Ring& r:ring)if(r.on){
                if(r.wait>0){r.wait--;continue;}
                const float x=(r.x*r.c+r.y*r.s)*r.fade,y=(r.y*r.c-r.x*r.s)*r.fade;r.x=x;r.y=y;
                if(r.rise>0){        // turn a little faster, and keep the turn from growing by rounding
                    const float d=r.rise*(1.f/Rate)*r.s,c=r.c-d*r.s,s=r.s+d*r.c,k=1.5f-.5f*(c*c+s*s);r.c=c*k;r.s=s*k;
                }
                p[4][0]+=x*r.l;p[4][1]+=x*r.r;
                if(x*x+y*y<1e-7f)r.on=false;
            }
            for(Burst& b:burst)if(b.on){
                b.t+=1.f/Rate;if(b.t<0)continue;const float e=(1.f-std::exp(-b.t/b.up))*std::exp(-b.t/b.down);
                if((int(b.t*Rate)&31)==1)b.f.tune(b.to+(b.from-b.to)*std::exp(-b.t/(b.down*.8f)),b.q);
                b.f.go(dice.two()*e*b.gain);b.e.go(b.f.band*1.5f+b.f.low*.3f,p[5]);
                if(b.t>7*b.down)b.on=false;
            }
            washNow+=(washGain-washNow)*t;frothNow+=(frothGain-frothNow)*t;
            if(washNow+frothNow>1e-4f){const float white=dice.two();washF.go(washPink.go(white)*3.2f);frothF.go(white);washE.go(washF.band*washNow+frothF.band*frothNow,p[5]);}
            if(scrapeGain>1e-4f){scrapeF.go(dice.two());scrapeE.go(scrapeF.band*scrapeGain,p[6]);}
            for(int k=0;k<2;k++){if(lock[k].gain>1e-4f)lock[k].e.go(lock[k].go(dice),p[6]);if(rope_[k].gain>1e-4f)rope_[k].e.go(rope_[k].go(dice),p[6]);}
            low+=(toLow-low)*t*2;high+=(toHigh-high)*t*2;
            if(low>1e-4f){const float roll=pinkRoll.go(dice.two());for(int e=0;e<2;e++){
                const float w=.94f*roll+.34f*pinkStorm[e].go(dice.two());rumble[e].go(w);crack[e].go(w);   // nearly the same in both ears
                p[7][e]+=(rumble[e].low*low*1.3f+(crack[e].low-rumble[e].low)*high*1.75f)*(1.f+(e?.35f:-.35f)*stormSide);
            }}
            bool sung=false;for(Gull& b:gull)if(b.on){b.hush.go(b.go());b.ears.go(b.hush.low,p[8]);sung=true;}
            tail=sung?Rate*1.5f:tail-1;
            if(tail>0){float l,r;echo.go(p[8][0],p[8][1],l,r);p[8][0]+=.20f*l;p[8][1]+=.20f*r;}
            float y[2]={0,0};
            for(int k=0;k<9;k++){part[k]+=p[k][0]*p[k][0]+p[k][1]*p[k][1];if(solo<0||solo==k)for(int e=0;e<2;e++)y[e]+=p[k][e];}
            const float g=volumeNow.now*hush.now*Master;
            for(int e=0;e<2;e++){dc[e].go(y[e]*g);y[e]=dc[e].high;}
            // A gentle hand on the loudest moments.
            const float top=std::max(std::fabs(y[0]),std::fabs(y[1]));limiter=top>limiter?limiter+(top-limiter)*.02f:limiter*.99992f;
            const float hold=limiter>.62f?.62f/limiter+.38f*(1.f-.62f/limiter)*.5f:1.f;least=std::min(least,hold);
            if(!std::isfinite(y[0]+y[1]+limiter)){heal();y[0]=y[1]=0;}
            for(int e=0;e<2;e++){const float x=y[e]*hold;out[2*i+e]=x/std::pow(1.f+std::fabs(x*x*x),1.f/3);peak=std::max(peak,std::fabs(out[2*i+e]));}
        }
    }
    static constexpr float Master=1.f;
    // Should a number ever go bad, forget everything that rings and start again quietly.
    void heal(){
        healed++;limiter=0;low=high=0;hush.now=0;
        auto calm=[](Filter& f){f.u=f.v=f.low=f.band=f.high=0;};auto still=[](Ears& e){std::memset(e.line,0,sizeof e.line);e.dull[0]=e.dull[1]=0;for(int k=0;k<2;k++){e.late[k]=1;e.open[k]=1;e.loud[k]=0;}};
        for(Way& w:way){calm(w.body);calm(w.deep);calm(w.floor);calm(w.air);w.pink=Pink();still(w.e);w.a=w.b=w.c=0;w.rough=1;w.close.now=w.afar.now=w.foam.now=w.grain.now=0;}
        for(Filter* a:{afar,plank,leaf,hiss,wind1,wind2,whistle})for(int i=0;i<2;i++)calm(a[i]);
        for(Filter* a:{farFloor,buffet,rumble,crack,dc})for(int i=0;i<2;i++)calm(a[i]);
        calm(plank[2]);calm(washF);calm(frothF);calm(shade[0]);calm(shade[1]);calm(gust[0]);calm(gust[1]);calm(scrapeF);still(scrapeE);still(washE);still(plankE);washPink=Pink();
        for(int i=0;i<2;i++){pinkFar[i]=pinkWind[i]=pinkStorm[i]=pinkRain[i]=Pink();tap=tap0=tap1=0;for(Creak* c:{&lock[i],&rope_[i]}){for(Filter& f:c->f)calm(f);still(c->e);c->gain=c->push=c->soft=c->round=c->was=c->dull=0;}}
        echo=Echo();tail=0;
        for(Gull& b:gull){b.on=false;still(b.ears);calm(b.hush);calm(b.breath);b.rasp=b.phase=b.turn=0;std::memset(b.amp,0,sizeof b.amp);}
        for(Ring& r:ring)r.on=false;for(Burst& b:burst)b.on=false;for(Fizz& z:fizz)z.left=0;
    }
};
}
