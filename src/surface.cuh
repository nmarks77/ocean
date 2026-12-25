// What the water looks like at one point. Shared by the fast renderer and the
// path tracer, so switching between them does not change the sea.
struct Skin {
    float3 p,broad,n;       // position, smooth normal, rippled normal
    float varX,varZ;        // slope variance that the ripples below a pixel hide
    float width,foam,tone;  // pixel footprint, foam cover, foam brightness
    float lens;             // light gathered or spread by the ripples above
    int solid=0;            // 0 water, otherwise mesh number + 1
    float3 paint;           // solids only
    float rough,metal,glow,open;
};
template<class Waters> DEV float3 gradient(const Waters& f,float3 p,float e){
    float3 n=make_float3(water(f,make_float3(p.x-e,p.y,p.z)).x-water(f,make_float3(p.x+e,p.y,p.z)).x,
                         water(f,make_float3(p.x,p.y-e,p.z)).x-water(f,make_float3(p.x,p.y+e,p.z)).x,
                         water(f,make_float3(p.x,p.y,p.z-e)).x-water(f,make_float3(p.x,p.y,p.z+e)).x);
    return unit(n+make_float3(0.f,1e-4f,0.f));
}
template<class Waters> DEV float3 heightNormal(const Waters& f,float x,float z,float span){
    return unit(make_float3(seaLevel(f,x-span,z,span)-seaLevel(f,x+span,z,span),2.f*span,
                            seaLevel(f,x,z-span,span)-seaLevel(f,x,z+span,span)));
}
DEV void foamAt(const Shot& s,Skin& k,float2 here,float t){
    // Thin lace that follows the wind and tears into streaks.
    float raw=here.y/fmaxf(here.x,.25f);
    float3 p=k.p;
    k.foam=0.f;k.tone=1.f;
    if(raw<=.012f)return;
    raw*=mixf(1.f,ramp(.18f,.62f,noise(p.x*.021f+4.f,p.z*.021f+31.f))*1.25f,ramp(60.f,150.f,t));
    float cover=.36f*ramp(.02f,.24f,raw)+.64f*ramp(.20f,.68f,raw);
    if(cover<=0.f)return;
    float wx=noise(p.x*.45f,p.z*.45f+40.f)-.5f,wz=noise(p.x*.45f+23.f,p.z*.45f)-.5f;
    float x=p.x+2.2f*wx,z=p.z+2.2f*wz;
    float lace=1.f-fabsf(2.f*noise(x*.62f,z*1.05f)-1.f);
    float fine=1.f-fabsf(2.f*noise(x*1.9f+7.f,z*2.6f)-1.f);
    float cells=1.f-fabsf(2.f*noise(x*5.3f+3.f,z*6.1f)-1.f),grain=noise(p.x*13.f,p.z*13.f);
    cells=mixf(cells,.5f,__saturatef(k.width*4.f));grain=mixf(grain,.5f,__saturatef(k.width*8.f));
    lace=.38f*lace+.30f*fine+.20f*cells+.12f*grain;
    lace=mixf(lace,.52f,__saturatef(k.width*1.3f));
    float edge=1.f-.90f*cover;
    k.foam=ramp(edge-.10f,edge+.24f,lace)*(.22f+.76f*cover);
    k.tone=.46f+.42f*lace+.24f*grain;
}
template<bool primary,class Waters> DEV Skin skinAt(const Waters& f,const Shot& s,float3 p,float3 d,float t){
    Skin k;
    k.p=p;k.width=t/s.focus;
    const float close=fineness(f,p);
    float3 n=gradient(f,p,mixf(.62f,.17f,close));
    if(primary){
        float graze=fmaxf(.05f,fabsf(d.y)),span=fmaxf(1.f,1.5f*k.width/graze);
        n=unit(mix(n,heightNormal(f,p.x,p.z,span),mixf(.45f,.06f,close)+mixf(.55f,.94f,close)*ramp(45.f,150.f,t)));
    }else n=unit(mix(n,heightNormal(f,p.x,p.z,1.f),n.y>.3f?mixf(.45f,.06f,close):0.f));
    k.broad=n;
    // Ripples, filtered along the stretched footprint of the pixel. What it
    // cannot resolve becomes roughness instead of being lost.
    float4 rip=make_float4(0.f,0.f,0.f,0.f);
    const int taps=primary?4:1;
    float face=fmaxf(.05f,fabsf(dot3(n,d))),flat=rsqrtf(fmaxf(1e-4f,d.x*d.x+d.z*d.z));
    float reach=fminf(k.width/face,9.f),wide=primary?fmaxf(k.width,reach*.25f):fmaxf(.10f,reach);
    for(int i=0;i<taps;i++){
        float q=primary?(i-1.5f)*.25f*reach*flat:0.f;
        float4 a=make_float4(0.f,0.f,0.f,0.f);
        for(int c=0;c<RipMaps;c++){
            float4 b=ripSample(f,c,p.x+d.x*q,p.z+d.z*q,wide);
            a.z+=2.f*a.x*b.x+b.z;a.w+=2.f*a.y*b.y+b.w;a.x+=b.x;a.y+=b.y;
        }
        float w=1.f/taps;
        rip=make_float4(rip.x+w*a.x,rip.y+w*a.y,rip.z+w*a.z,rip.w+w*a.w);
    }
    // Gusts leave smoother and rougher lanes.
    float gust=.62f+.76f*noise(p.x*.021f-s.time*.16f,p.z*.034f+3.f);
    float power=(.42f+.72f*__saturatef(s.storm))*gust*(1.f-.30f*close),sx=rip.x*power,sz=rip.y*power;
    if(s.rain.amount>0.f){
        // Gusts of the squall race over the water as dark, rough patches.
        const float x=(p.x-s.rain.gone.x)*.94f+(p.z-s.rain.gone.z)*.34f,z=(p.z-s.rain.gone.z)*.94f-(p.x-s.rain.gone.x)*.34f;
        power*=1.f+fminf(1.f,s.rain.amount)*s.rain.wild*(.95f*noise(x*.016f+7.f,z*.034f)+.45f*noise(x*.055f,z*.12f+3.f)-.55f);
    }
    k.varX=fmaxf(0.f,rip.z-rip.x*rip.x)*power*power+2e-5f;
    k.varZ=fmaxf(0.f,rip.w-rip.y*rip.y)*power*power+2e-5f;
    float2 rings=make_float2(0.f,0.f);
    if(s.rain.amount>0.f){
        // Rings close by, a rough and matt sea farther out.
        float lost=0.f;
        if(primary){rings=rainRings(s.rain,p.x,p.z,fmaxf(sqrtf(k.width*reach),t*.0032f),lost);sx+=rings.x;sz+=rings.y;}
        else lost=.0035f*fminf(1.f,.5f*s.rain.amount);
        k.varX+=lost;k.varZ+=lost;
    }
    k.n=unit(make_float3(n.x-sx*n.y,n.y,n.z-sz*n.y));
    k.lens=fminf(1.55f,fmaxf(.62f,1.f+1.5f*(sx*n.y*.8f+sz*.6f)));
    float2 here=water(f,p);
    foamAt(s,k,here,t);
    // Far away the drops together leave a faint pale skin on the water.
    if(s.rain.amount>0.f){
        // Drops sink into foam without a ring.
        if(k.foam>.05f){const float q=__saturatef(k.foam*1.5f);k.n=unit(k.n+make_float3(rings.x*n.y*q,0.f,rings.y*n.y*q));}
        k.foam=1.f-(1.f-k.foam)*(1.f-.022f*s.rain.amount*ramp(30.f,170.f,t)*(primary?1.f:.6f));
    }
    // Close to the boat only thick foam covers the surface. Thinner foam stays
    // a cloud of bubbles in the water, which wade() lets the light through.
    if(close>0.f)k.foam*=mixf(1.f,ramp(.30f,1.05f,here.y/fmaxf(here.x,.25f)),close);
    return k;
}
// A facet that turns away is hidden. The ray meets the front of the wavelet
// before it, which leans towards the viewer instead.
DEV float3 facingNormal(float3 n,float3 d,float lean){
    float facing=dot3(n,d);
    if(facing>-lean)n=unit(n-d*(facing+lean+.75f*(facing+lean)));
    return n;
}
DEV float lampFlash(const Shot& s,float3 l){
    float turn=atan2f(-l.z,-l.x)-s.beam;
    return 1.f+s.m.swing*(expf(-14.f*(1.f-cosf(turn)))+expf(-14.f*(1.f+cosf(turn))));
}
// The two lights that are looked for on their own: 0 the lamp, 1 the moon.
struct Glare {float3 way,light;};
DEV bool glareAt(const Shot& s,int i,float3 p,Glare& g){
    if(i==0){
        if(s.m.lamp.x<=0.f)return false;
        g.way=unit(s.lampAt-p);g.light=s.m.lamp*lampFlash(s,g.way);
    }else{
        if(s.moon.x<=0.f)return false;
        g.way=s.moonDir;g.light=moonLight(s);
    }
    return true;
}
constexpr float MoonShine=2.4f;                      // glitter of the moon next to that of the lamp
// Mirror glitter of the lamp from ripples too small to see one by one.
DEV float lampShine(const Skin& k,float3 n,float3 d,float3 l){
    float3 h=unit(l-d);
    float hy=fmaxf(.12f,dot3(h,k.broad));
    float3 miss=h*(1.f/hy)-n*(1.f/fmaxf(.2f,dot3(n,k.broad)));
    float vx=k.varX*.55f+5e-5f,vz=k.varZ*.55f+5e-5f;
    float spread=miss.x*miss.x/vx+miss.z*miss.z/vz;
    float density=expf(-.5f*fminf(spread,60.f))/(6.2831853f*sqrtf(vx*vz));
    float c=1.f-fmaxf(0.f,dot3(h,l)),c2=c*c,fr=.02f+.98f*c2*c2*c;
    return .020f*fminf(density*fr/(4.f*hy*hy*hy*hy*fmaxf(.10f,-dot3(n,d))),700.f);
}
// Faint clouds of fine bubbles that breakers leave behind, drifting below the
// surface. They are what the eye uses to judge how clear the water is.
DEV float bubbleCloud(const Shot& s,float3 a,float depth){
    float band=ramp(.6f,2.6f,depth)*ramp(15.f,5.f,depth);
    if(band<=0.f)return 0.f;
    float drift=s.time*.10f,x=a.x+.5f*a.y,z=a.z-.3f*a.y;
    float big=noise(x*.055f+drift*.2f+9.f,z*.070f+17.f);
    float fine=noise(x*.23f-drift*.5f,z*.29f+a.y*.17f+5.f),wisp=noise(x*.71f+3.f,z*.83f+a.y*.45f);
    return .058f*__saturatef(.35f+s.storm*.8f)*band*ramp(.46f,.92f,.50f*big+.32f*fine+.24f*wisp);
}
// Torn structure of bubbly water close to the boat. Thick foam stays closed,
// thin foam breaks into threads and holes with dark water between them.
DEV float torn(float foam,float3 a){
    if(foam<=.004f)return 0.f;
    float x=a.x+.45f*a.y,z=a.z-.35f*a.y;
    float wx=noise(x*.8f+3.f,z*.8f)-.5f,wz=noise(x*.8f,z*.8f+7.f)-.5f;
    x+=1.1f*wx;z+=1.1f*wz;
    float big=noise(x*1.15f,z*1.15f+a.y*.6f),mid=1.f-fabsf(2.f*noise(x*2.6f+5.f,z*2.6f-a.y)-1.f),fine=1.f-fabsf(2.f*noise(x*6.7f,z*6.7f+a.y*3.f)-1.f);
    float s=.42f*big+.36f*mid+.22f*fine;
    return __saturatef((foam*1.25f+s-.78f)*2.1f)*fminf(1.f,foam*2.2f+.10f);
}
// Walk through the water. Adds the glow of the lit water on the way and thins
// what lies behind. Returns the distance to the way out, or -1 in the deep.
template<int steps,class Waters> DEV float wade(const Waters& f,const Shot& s,float3 p,float3 q,float jitter,float3& glow,float3& through,float stop=1e9f){
    // Clear, slightly green coastal water. Light reaches further than it did in
    // the first version, so crests and foam below the surface show through.
    const float clear=1.f/fmaxf(.2f,s.clear);
    const float3 sigma=make_float3(.150f,.084f,.092f)*clear,albedo=make_float3(.047f,.095f,.084f);
    const float3 light=ambient(s);
    float3 lamp=make_float3(0.f,0.f,0.f);
    if(s.m.lamp.x>0.f){float3 to=s.lampAt-p;lamp=s.m.lamp*(.05f*lampFlash(s,unit(to)));}
    if(s.moon.x>0.f)lamp=lamp+moonLight(s)*.040f;
    const float close=fineness(f,p);
    float t=0.f,step=mixf(.50f,.16f,close),last=0.f;
    for(int i=0;i<steps;i++){
        float go=step*(i==0?.35f+jitter:1.f);
        t+=go;
        const bool end=t>=stop;                 // something solid is in the way
        if(end){go=fmaxf(0.f,go-(t-stop));t=stop;}
        float3 a=p+q*t;
        float2 w=water(f,a);
        if(w.x<Iso&&!end){
            float lo=last,hi=t;
            for(int k=0;k<4;k++){float m=.5f*(lo+hi);if(water(f,p+q*m).x<Iso)hi=m;else lo=m;}
            float rest=lo-last;
            through=through*make_float3(expf(-sigma.x*rest),expf(-sigma.y*rest),expf(-sigma.z*rest));
            return hi;
        }
        float depth=fmaxf(0.f,seaLevel(f,a.x,a.z,1.f)-a.y);
        float3 lit=light*(.30f+.95f*expf(-.115f*clear*depth))+lamp*expf(-.22f*clear*depth);
        float foam=__saturatef(w.y/fmaxf(w.x,.2f)*1.6f);
        if(close>0.f)foam=mixf(foam,torn(foam,a),close);
        float milk=foam*mixf(.60f,.5f+2.6f*foam,close)+bubbleCloud(s,a,depth);
        float3 total=sigma+make_float3(milk,milk,milk);
        float3 scatter=make_float3((sigma.x*albedo.x+milk*.62f)/total.x,(sigma.y*albedo.y+milk*.68f)/total.y,(sigma.z*albedo.z+milk*.67f)/total.z);
        float3 pass=make_float3(expf(-total.x*go),expf(-total.y*go),expf(-total.z*go));
        glow=glow+through*(make_float3(1.f,1.f,1.f)-pass)*scatter*lit;
        through=through*pass;
        if(end)return stop;
        last=t;step*=mixf(steps>10?1.20f:1.30f,1.36f,close);
    }
    glow=glow+through*albedo*light*.30f;through=make_float3(0.f,0.f,0.f);
    return -1.f;
}
// Average reflectance of a rough sea (Bruneton et al. 2010).
DEV float seaFresnel(float c,float sigma){
    return .02f+.98f*powf(1.f-c,5.f*expf(-2.69f*sigma))/(1.f+22.7f*sigma*sqrtf(sigma));
}
