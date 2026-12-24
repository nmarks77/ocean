// The moon. Its disc and halo are drawn into the sky, and it lights the scene
// like a second lamp that is infinitely far away. Clouds thin all of it.
DEV float moonOpen(const Shot& s){return s.air.clouds?mixf(s.sunny?0.f:.16f,1.f,s.air.soft[SoftW*SoftH].w):1.f;}   // share that gets through to the sea
DEV float3 moonLight(const Shot& s){return s.moon*moonOpen(s);}
// Seas of the moon as soft patches that run into each other: x to the right, y up,
// size, stretch, depth.
DEV float moonFace(float x,float y){
    const int N=15;
    const float sea[N][5]={{-.33f,.50f,.27f,1.08f,1.f},{.23f,.44f,.18f,1.05f,1.f},{.40f,.14f,.22f,1.1f,1.f},{.73f,.28f,.10f,.75f,1.f},{.70f,-.10f,.16f,.70f,.80f},
        {.47f,-.25f,.10f,1.f,.75f},{-.14f,-.34f,.19f,1.25f,.75f},{-.55f,-.38f,.11f,1.f,.95f},{-.68f,.16f,.27f,.55f,.85f},{-.40f,.02f,.24f,1.25f,.75f},{.02f,.82f,.09f,5.4f,.60f},{.04f,.16f,.10f,1.2f,.70f},{-.55f,.40f,.20f,.85f,.70f},{.10f,.02f,.08f,1.4f,.55f},{-.32f,-.18f,.14f,1.3f,.65f}};
    // Ragged coasts.
    const float wx=.16f*(fbm(x*2.6f+7.f,y*2.6f,5)-.5f)+.07f*(fbm(x*9.f+2.f,y*9.f+4.f,4)-.5f),wy=.16f*(fbm(x*2.6f,y*2.6f+19.f,5)-.5f)+.07f*(fbm(x*9.f+31.f,y*9.f,4)-.5f);
    float sum=0.f;
    for(int i=0;i<N;i++){
        const float dx=(x+wx-sea[i][0])/(sea[i][2]*sea[i][3]),dy=(y+wy-sea[i][1])/sea[i][2];
        sum+=sea[i][4]*expf(-1.25f*powf(dx*dx+dy*dy,1.35f));
    }
    const float dark=ramp(.22f,.86f,sum*(.80f+.40f*fbm(x*4.5f+1.f,y*4.5f+8.f,4)));
    float light=1.f-.50f*dark;
    light*=1.f+(.30f-.16f*dark)*(fbm(x*8.f+3.f,y*8.f+5.f,5)-.5f)+.20f*(1.f-dark)*(fbm(x*30.f,y*30.f+9.f,3)-.5f);
    // Young craters with bright rays: the big one in the south, two in the west.
    const float ray[3][4]={{-.12f,-.70f,.050f,1.15f},{-.33f,.16f,.042f,.36f},{-.60f,.13f,.026f,.24f}};
    for(int i=0;i<3;i++){
        const float dx=x-ray[i][0],dy=y-ray[i][1],q=sqrtf(dx*dx+dy*dy),a=atan2f(dy,dx)+3.2f;
        const float beams=ramp(.34f,.86f,.72f*noise(a*2.6f+i*7.f,1.f+q*.8f)+.30f*noise(a*6.f+3.f,2.f+q*3.f))*(.45f+.9f*fbm(x*7.f+11.f,y*7.f+2.f,4));
        light+=(.26f*beams+.07f)*powf(fmaxf(0.f,1.f-q/ray[i][3]),1.6f)+.20f*ramp(ray[i][2],ray[i][2]*.35f,q)-.16f*ramp(ray[i][2]*.5f,.0f,fabsf(q-ray[i][2]));
    }
    return light;
}
// Glow of thin cloud and damp air around it. Wide and smooth enough for reflections.
DEV float3 moonHalo(const Shot& s,float3 d,float open){
    if(s.sunny)return make_float3(0.f,0.f,0.f);
    const float c=dot3(d,s.moonDir),away=sqrtf(fmaxf(0.f,2.f-2.f*c)),damp=fminf(2.f,s.air.mist+.5f*s.air.rain);
    const float near=fmaxf(0.f,away-s.moonWide*.9f);
    const float g=.110f*expf(-near/(.018f+.010f*damp))+.030f*expf(-near/.085f)+(.0085f+.006f*damp)*expf(-near/.34f);
    return s.moon*(g*(.12f+.88f*open));
}
// Everything behind the clouds: moon and stars. Only for rays from the eye.
DEV float3 beyondClouds(const Shot& s,float3 d){
    if(s.moon.x<=0.f||s.sunny||d.y<=-.01f)return make_float3(0.f,0.f,0.f);
    const float open=s.air.clouds?domeRead(s.air.dome,DomeW,DomeH,d).w:1.f;
    float3 c=moonHalo(s,d,open);
    if(open<=.004f)return c;
    const float low=ramp(-.005f,.10f,d.y);               // thick air at the horizon
    const float3 side=unit(make_float3(-s.moonDir.z,0.f,s.moonDir.x)),up=make_float3(side.y*s.moonDir.z-side.z*s.moonDir.y,side.z*s.moonDir.x-side.x*s.moonDir.z,side.x*s.moonDir.y-side.y*s.moonDir.x);
    float x=dot3(d,side)/s.moonWide,y=dot3(d,up)/s.moonWide;
    const float r=sqrtf(x*x+y*y),edge=1.2f/(s.focus*s.moonWide);
    if(dot3(d,s.moonDir)>0.f&&r<1.f+edge){
        const float tilt=-.35f,cs=cosf(tilt),sn=sinf(tilt),u=x*cs-y*sn,v=x*sn+y*cs;
        // A few days before full: one limb falls into shade.
        const float z=sqrtf(fmaxf(0.f,1.f-fminf(1.f,r*r))),lit=ramp(-.02f,.30f,z*.955f+u*.27f+v*.10f);
        const float3 face=make_float3(1.f,.955f,.875f)*(moonFace(u,v)*lit*s.moonFull);
        c=c+face*(open*open*__saturatef((1.f+edge-r)/(2.f*edge))*(.35f+.65f*low));
        return c;
    }
    // Stars, thinned by the moonlight.
    const float a=atan2f(d.z,d.x),e=asinf(fminf(1.f,d.y)),size=.021f;
    const int j=int(floorf(e/size)),n=max(8,int(6.2831853f*cosf((j+.5f)*size)/size));
    const float t=(a+3.14159265f)*(n/6.2831853f);const int i=int(floorf(t));
    const unsigned h=hashi(unsigned(i)*9277u^unsigned(j)*68917u^51u);
    if((h&1023u)<74u){
        const float fx=(t-i-.15f-.7f*float(h>>10&255u)*(1.f/255.f))*6.2831853f/n*cosf(e),fy=e-(j+.15f+.7f*float(h>>18&255u)*(1.f/255.f))*size;
        const float wide=.95f/s.focus,q=(fx*fx+fy*fy)/(wide*wide);
        if(q<9.f){
            const float m=float(h>>26)*(1.f/63.f),bright=.035f+.42f*m*m*m*m*m;
            c=c+make_float3(.86f,.93f,1.f)*(bright*expf(-q)*open*open*open*low*ramp(.10f,.55f,sqrtf(fmaxf(0.f,2.f-2.f*dot3(d,s.moonDir))))*(.75f+.25f*sinf(s.time*5.f+float(h&255u))));
        }
    }
    return c;
}
