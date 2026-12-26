#pragma once
#include "tone.h"
// Herring gulls. No recordings: a gull is a tone with overtones whose pitch slides, breaks between two
// registers and cracks at the start of every note. The curves below are rounded measurements of real birds.
namespace sound {
// One moment of a note: milliseconds, pitch, level in dB, six overtones in dB, and how rough it is, 0 to 1.
struct Moment {float ms,hz,db,h[6],rough;};
struct Note {const Moment* m;int n;};
namespace birds {
    // One "ha" of the laughing call. The first bird holds the note and lets it break down a third.
    inline const Moment laughA[]={
        {0,1120,-32,{-14,-14,-22,-34,-50,-60},1},{16,1330,-14,{-10,-9,-26,-40,-52,-70},.7f},{26,1405,-5,{-7,-6,-26,-42,-52,-70},.12f},{60,1422,-3,{-5,-6,-23,-34,-50,-70},0},
        {95,1436,-1,{-3,-10,-22,-28,-50,-70},0},{116,1430,0,{-4,-10,-24,-29,-52,-70},0},{126,1362,1,{-11,-8,-27,-46,-45,-60},.05f},{144,1335,0,{-12,-6,-29,-50,-42,-60},.15f},
        {149,1118,2,{-9,-20,-20,-32,-34,-38},.35f},{168,1090,-1,{-7,-18,-18,-20,-46,-44},.25f},{186,1062,-12,{-9,-19,-19,-20,-46,-48},.4f},{200,1045,-34,{-10,-19,-19,-20,-46,-50},.4f}};
    // The second slides up and is loudest on its way down.
    inline const Moment laughB[]={
        {0,1060,-32,{-10,-16,-20,-30,-45,-60},1},{14,1110,-15,{-3,-12,-16,-24,-45,-60},.7f},{28,1138,-7,{-2,-11,-12,-20,-45,-60},.2f},{60,1205,-4,{-1,-13,-24,-44,-50,-60},0},
        {105,1250,-3,{-1,-14,-32,-54,-50,-60},0},{122,1262,-2,{-1,-13,-27,-40,-45,-60},.05f},{130,1205,1,{-2,-12,-14,-34,-45,-60},.1f},{148,1140,0,{-2,-13,-9,-26,-45,-55},.05f},
        {168,1092,-4,{-3,-11,-8,-14,-45,-55},.2f},{184,1062,-13,{-3,-9,-9,-11,-45,-55},.35f},{196,1045,-32,{-4,-9,-10,-12,-45,-55},.4f}};
    // The third is deep and climbs faster and faster before it falls over.
    inline const Moment laughC[]={
        {0,1010,-32,{-8,-9,-16,-34,-45,-60},1},{16,1062,-13,{-4,-6,-16,-34,-45,-60},.6f},{50,1078,-9,{-3,-5,-20,-42,-50,-60},.08f},{85,1130,-6,{-2,-6,-24,-44,-50,-60},0},
        {112,1215,-2,{-2,-8,-26,-44,-50,-60},0},{126,1240,0,{-2,-9,-28,-44,-50,-60},.05f},{132,1025,0,{-4,-6,-7,-36,-38,-50},.25f},{152,1000,-1,{-4,-5,-7,-36,-38,-50},.08f},
        {176,984,-7,{-3,-5,-9,-36,-38,-50},.15f},{196,972,-30,{-3,-7,-12,-38,-40,-50},.3f}};
    // The long notes in front, with the head going down and up again. Almost a whistle, an octave above the voice.
    inline const Moment longA[]={
        {0,1130,-34,{-20,-20,-26,-35,-48,-50},1},{14,1300,-12,{-12,-9,-26,-40,-50,-60},.7f},{28,1425,-2,{-10,-5,-28,-44,-52,-70},.15f},{60,1480,-2,{-6,-4,-34,-38,-52,-70},0},
        {84,1502,-6,{-5,-7,-27,-50,-58,-70},.15f},{89,1145,-8,{-36,-4,-46,-32,-60,-45},.25f},{110,1147,-5,{-40,-2,-56,-38,-64,-40},0},{180,1165,-8,{-40,-2,-60,-32,-62,-38},0},
        {262,1184,-13,{-38,-2,-46,-23,-60,-34},.05f},{267,1474,-10,{-32,-4,-50,-40,-56,-70},.2f},{290,1478,-4,{-34,-2,-48,-35,-54,-70},0},{430,1478,-5,{-34,-2,-48,-37,-60,-70},0},
        {520,1470,-3,{-40,-2,-58,-36,-68,-70},0},{560,1444,0,{-40,-2,-60,-28,-68,-70},.05f},{615,1456,0,{-38,-2,-58,-28,-64,-70},.05f},{620,1105,-5,{-20,-6,-24,-18,-46,-38},.8f},
        {665,1090,-7,{-18,-8,-20,-18,-44,-38},.9f},{690,1070,-34,{-18,-8,-20,-18,-44,-38},1}};
    inline const Moment longB[]={
        {0,1130,-34,{-18,-16,-26,-32,-48,-50},1},{16,1340,-10,{-8,-12,-18,-50,-46,-60},.7f},{30,1400,-3,{-5,-9,-32,-55,-46,-60},.1f},{70,1442,-8,{-12,-9,-40,-40,-52,-65},0},
        {82,1450,-12,{-20,-10,-48,-38,-52,-65},.1f},{87,1128,-10,{-38,-3,-48,-45,-60,-40},.25f},{130,1150,-9,{-40,-2,-58,-24,-66,-30},0},{195,1172,-15,{-38,-5,-44,-14,-60,-26},.05f},
        {200,1464,-8,{-40,-4,-60,-30,-60,-70},.15f},{260,1470,-4,{-46,-2,-64,-32,-72,-70},0},{345,1486,-2,{-40,-2,-52,-34,-50,-70},0},{352,1105,-1,{-22,-7,-24,-26,-46,-36},.7f},
        {400,1070,-1,{-20,-9,-24,-26,-44,-34},.8f},{425,1050,-32,{-20,-10,-22,-30,-40,-40},1}};
    // The same place in the song of the other birds: a plain rising cry.
    inline const Moment longC[]={
        {0,1080,-32,{-10,-10,-14,-30,-45,-60},1},{18,1235,-7,{-2,-20,-18,-34,-46,-60},.5f},{60,1255,-4,{-1,-26,-34,-42,-50,-60},0},{180,1245,-5,{-1,-25,-28,-44,-50,-60},0},
        {300,1290,-5,{-1,-24,-24,-40,-50,-60},0},{420,1385,-3,{-1,-26,-34,-46,-50,-60},0},{500,1408,-3,{-1,-23,-32,-44,-50,-60},.03f},{520,1330,-3,{-2,-13,-18,-38,-50,-60},.1f},
        {560,1130,-3,{-4,-7,-10,-26,-45,-55},.15f},{590,1010,-12,{-3,-8,-14,-26,-45,-55},.4f},{605,980,-32,{-3,-8,-14,-26,-45,-55},.5f}};
    // A single call, the one that everybody knows from a harbour: it falls like a sigh.
    inline const Moment kyow[]={
        {0,1090,-32,{-9,-9,-16,-28,-40,-50},1},{12,1205,-6,{-4,-7,-13,-25,-38,-50},.6f},{30,1224,0,{-3,-6,-12,-24,-38,-50},.1f},{75,1214,0,{-3,-7,-11,-25,-38,-50},.04f},
        {110,1180,0,{-3,-9,-13,-26,-40,-50},.04f},{140,1130,-2,{-2,-14,-10,-24,-42,-50},.08f},{175,1050,-5,{-1,-15,-11,-38,-46,-52},.1f},{215,975,-6,{-1,-22,-20,-42,-50,-55},.08f},
        {250,925,-9,{-1,-23,-30,-42,-50,-55},.12f},{280,890,-18,{-1,-24,-34,-42,-50,-55},.25f},{300,870,-34,{-1,-24,-34,-42,-50,-55},.4f}};
    // Softer and rounder.
    inline const Moment mew[]={
        {0,1130,-32,{-16,-16,-24,-34,-50,-45},1},{18,1212,-10,{-10,-16,-22,-32,-50,-45},.6f},{40,1252,-3,{-6,-7,-20,-28,-44,-50},.12f},{90,1252,-1,{-6,-6,-14,-30,-35,-52},0},
        {135,1240,0,{-5,-6,-12,-42,-32,-44},0},{165,1211,-1,{-7,-8,-11,-39,-40,-35},.04f},{190,1180,-4,{-5,-13,-12,-31,-44,-34},.1f},{212,1145,-11,{-6,-20,-16,-30,-42,-38},.25f},{232,1115,-34,{-8,-18,-20,-34,-46,-42},.4f}};
    template<int N> constexpr Note note(const Moment (&m)[N]){return {m,N};}
}
// One bird's throat. Sings a list of notes.
struct Gull {
    struct Beat {Note n;float at=0,stretch=1,tune=1,loud=1;};
    Beat beat[32];int beats=0,now=0;float t=0;bool on=false;
    // Every bird has a voice of its own: how high, how bright, how hasty, and which laugh.
    float high=1,hasty=1,tint[6]{};int kind=0;
    Dice dice;Ears ears;Filter hush;float amp[12]{},step[12]{},phase=0,turn=0,turnStep=0,wander=0,tremble=0,rasp=0,raspStep=0;Filter breath;float dop=1;
    void born(int id){
        dice=Dice(977+31*id);for(int i=0;i<9;i++)dice.one();
        kind=id%3;high=(kind==0?1.f:kind==1?.985f:1.01f)*(1.f+.055f*dice.two());hasty=1.f+.09f*dice.two();for(int i=1;i<6;i++)tint[i]=3.2f*dice.two();breath.tune(2000,1.7f);hush.tune(9000,.6f);
    }
    void add(Note n,float at,float stretch,float tune,float loud){if(beats<32)beat[beats++]={n,at,stretch*(1.f+.05f*dice.two()),tune*(1.f+.007f*dice.two()),loud*std::pow(10.f,.05f*1.2f*dice.two())};}
    static float span(const Note& n){return n.m[n.n-1].ms*.001f;}
    void begin(){beats=now=0;t=0;on=true;}
    // The great laughing call: one or two long notes, then a row that starts quick and runs out of breath.
    void laugh(float loud){
        using namespace birds;begin();float at=0;loud*=kind==0?1.f:kind==1?.62f:.66f;
        if(dice.one()<.45f){add(note(mew),at,1.f,.97f,.45f*loud);at+=.42f+.25f*dice.one();}
        const float s=hasty;
        if(kind==0){add(note(longA),at,s,1,.80f*loud);at+=.69f*s+.13f;add(note(longB),at,s,1,.85f*loud);at+=.425f*s+.08f;}
        else{add(note(longC),at,s,1,.55f*loud);at+=.60f*s+.14f+.2f*dice.one();if(dice.one()<.6f){add(note(longC),at,s*.62f,1.01f,.55f*loud);at+=.38f*s+.09f;}}
        const Note ha=kind==0?note(laughA):kind==1?note(laughB):note(laughC);
        const int n=8+int(10*dice.one());const float beat0=(kind==0?.272f:kind==1?.298f:.345f)*s;
        for(int i=0;i<n;i++){
            const float q=float(i)/n,late=std::max(0.f,q-.72f)/.28f;
            add(ha,at,s*(1.f-.08f*late),1.f+.012f*std::sin(3.1f*q)-.035f*late,loud*(.72f+.28f*std::min(1.f,i/3.f))*(1.f-.62f*late*late));
            at+=beat0*(1.f+.20f*late*late)*(1.f+.02f*dice.two());
        }
    }
    void cry(float loud){using namespace birds;begin();loud*=.66f;const int n=1+int(2.6f*dice.one()*dice.one());float at=0;for(int i=0;i<n;i++){const float s=1.05f+.55f*dice.one();add(note(kyow),at,s,1.02f-.03f*i,loud*(1.f-.15f*i));at+=.30f*s+.35f+.5f*dice.one();}}
    void sigh(float loud){using namespace birds;begin();const float s=1.3f+.9f*dice.one();add(note(mew),0,s,.96f,.6f*loud);if(dice.one()<.4f)add(note(mew),.24f*s+.3f,s*.9f,.95f,.5f*loud);}
    // Every block of samples.
    void control(int block){
        if(!on)return;const float dt=block/Rate;t+=dt;
        while(now<beats&&t>beat[now].at+span(beat[now].n)*beat[now].stretch+.002f)now++;
        float a[12]{},hz=turn>0?turn*Rate:1100,rough=0;
        if(now<beats&&t>=beat[now].at){
            const Beat& b=beat[now];const float ms=(t-b.at)*1000.f/b.stretch;int i=0;while(i<b.n.n-2&&ms>b.n.m[i+1].ms)i++;
            const Moment &p=b.n.m[i],&q=b.n.m[i+1];const float u=std::clamp((ms-p.ms)/(q.ms-p.ms),0.f,1.f);
            hz=(p.hz+(q.hz-p.hz)*u)*b.tune*high*dop;rough=p.rough+(q.rough-p.rough)*u;
            const float db=p.db+(q.db-p.db)*u;tremble+=(dice.two()-tremble)*.12f;
            for(int h=0;h<6;h++){
                const float x=b.loud*std::pow(10.f,.05f*(db+p.h[h]+(q.h[h]-p.h[h])*u+tint[h]+2.2f*tremble));
                a[2*h+1]=x;a[2*h]=x*rough*(h?.95f:.18f)*(.75f+.5f*dice.two());        // a rough voice also sings between its overtones
            }
            wander+=(dice.two()-wander)*.05f;hz*=1.f+.012f*wander+.035f*rough*dice.two();
            raspStep=(b.loud*std::pow(10.f,.05f*db)*(.012f+.15f*rough)-rasp)/block;
        }else raspStep=-rasp/block;
        for(int k=0;k<12;k++)step[k]=(a[k]-amp[k])/block;
        turnStep=(hz/Rate-turn)/block;if(turn==0){turn=hz/Rate;turnStep=0;}
        if(now>=beats&&t>beat[beats-1].at+span(beat[beats-1].n)*beat[beats-1].stretch+.1f)on=false;
    }
    float go(){
        turn+=turnStep;phase+=turn;if(phase>=2.f)phase-=2.f;rasp+=raspStep;
        const float w=.5f*Tau*phase,s=std::sin(w),c=2.f*std::cos(w);float y=0,s0=0,s1=s;
        for(int k=0;k<12;k++){amp[k]+=step[k];y+=s1*amp[k];const float s2=c*s1-s0;s0=s1;s1=s2;}
        breath.go(dice.two());return y+breath.band*rasp;
    }
};
// What the cliff and the water send back: a short, soft tail.
struct Echo {
    static constexpr int N=4096;float line[4][N]{},dull[4]{};int at=0;
    void go(float l,float r,float& outL,float& outR){
        static const int late[4]={1553,2203,2851,3677};float v[4];
        for(int i=0;i<4;i++){const float x=line[i][(at-late[i])&(N-1)];dull[i]+=(x-dull[i])*.42f;v[i]=dull[i]*.80f;}
        const float h=.5f*(v[0]+v[1]+v[2]+v[3]);const float in[4]={l,r,.7f*r,.7f*l};
        for(int i=0;i<4;i++)line[i][at]=in[i]+v[i]-h;
        at=(at+1)&(N-1);outL=v[0]+v[2];outR=v[1]+v[3];
    }
};
// Where the birds are. They circle the lighthouse, now wide and high, now low over the landing.
struct Flock {
    static constexpr int Birds=6;
    struct Bird {float around=0,sense=1,pace=10,seed=0;V3 at;} bird[Birds];float clock=0;
    Flock(){Dice d(41);for(int i=0;i<Birds;i++){Bird& b=bird[i];b.around=Tau*i/Birds+.5f*d.two();b.sense=i%3==1?-1.f:1.f;b.pace=8.5f+3.f*d.one();b.seed=50.f*d.one();}}
    // middle: foot of the tower in metres.
    void fly(float dt,V3 middle){
        clock+=dt;
        for(Bird& b:bird){
            const float t=clock+b.seed*7.f,wide=24.f+13.f*std::sin(.071f*t+b.seed)+6.f*std::sin(.19f*t),up=19.f+7.f*std::sin(.093f*t+2.f*b.seed)+3.f*std::sin(.31f*t);
            b.around+=b.sense*b.pace/std::max(9.f,wide)*dt;if(b.around>Tau)b.around-=Tau;if(b.around<0)b.around+=Tau;
            b.at={middle.x+wide*std::cos(b.around)+4.f*std::sin(.13f*t),middle.y+up,middle.z+wide*std::sin(b.around)+4.f*std::cos(.11f*t)};
        }
    }
};
}
