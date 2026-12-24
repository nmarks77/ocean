// Rain: what it does to surfaces, and the wind that carries it.
struct Fall {
    float amount;                 // 0 none, 1 light, 2 downpour
    float wet;                    // how soaked wood and stone are, 0 to 1
    float time;                   // seconds
    float3 speed;                 // wind of this moment, units per second
    float3 ride;                  // speed of the camera
    float3 shift;                 // how far the wind has carried the rain, within the sea tile
    float3 gone;                  // the same without a limit
    float wild;                   // size of the eddies, grows with the storm
    float shutter;                // seconds one picture is exposed
};
// Rain hardly marks a moving sea. Close by there are small faint dimples, each
// gone in a third of a second. A pixel that cannot show them gets rougher instead.
DEV float2 rainRings(const Fall& r,float x,float z,float wide,float& lost){
    float2 g=make_float2(0.f,0.f);
    lost=0.f;
    const float full=fminf(1.f,.30f+.35f*r.amount)*fminf(1.f,r.amount*4.f);
    for(int layer=0;layer<4;layer++){
        const float C=layer==0?1.25f:.625f,length=layer==0?.105f:.070f,seen=ramp(length*.62f,length*.18f,wide);
        lost+=(1.f-seen*seen)*full*.0011f;
        if(seen<=0.f)continue;
        const float px=x+layer*.37f*C,pz=z+layer*.61f*C,life=.36f+.06f*layer;
        const int n=int(SeaL/C+.5f),i=int(floorf(px/C)),j=int(floorf(pz/C));
        const unsigned place=hashi(unsigned(wrap(i,n)*n+wrap(j,n))*7919u+unsigned(layer)*104729u+17u);
        const float t=r.time/life+float(place>>12)*(1.f/1048576.f),slot=floorf(t),age=t-slot;
        const unsigned h=hashi(place^hashi(unsigned(int(slot))+3u));
        if(float(h&1023u)*(1.f/1023.f)>full)continue;
        const float size=.45f+.55f*float(h>>10&255u)*(1.f/255.f),R=.36f*C*size;
        const float dx=px-(i+.36f+.28f*float(h>>18&127u)*(1.f/127.f))*C,dz=pz-(j+.36f+.28f*float(h>>25&127u)*(1.f/127.f))*C;
        const float q=sqrtf(dx*dx+dz*dz+1e-8f);
        if(q>R)continue;
        const float off=q-R*powf(age,.70f),slope=.34f*size*(1.f-age)*(1.f-age)*ramp(1.f,.80f,q/R)*fminf(1.f,age*10.f)*sinf(6.2831853f*off/length)*expf(-off*off/(length*length));
        g.x+=slope*seen*dx/q;g.y+=slope*seen*dz/q;
    }
    return g;
}
// Eddies in the wind. They carry a drop off its straight course; pace is how it
// moves on that course. Returns the offset and adds the extra speed.
DEV float3 eddies(const Fall& r,float3 p,float3 pace,float3& speed){
    float3 off=make_float3(0.f,0.f,0.f);
    const float turn[5]={.35f,2.05f,4.4f,1.2f,5.5f},size[5]={150.f,92.f,55.f,31.f,17.f},far[5]={7.5f,5.0f,2.7f,1.35f,.62f};
    #pragma unroll
    for(int i=0;i<5;i++){
        const float k=6.2831853f/size[i],c=cosf(turn[i]),s=sinf(turn[i]);
        const float phase=k*(p.x*c+p.z*s+p.y*(i&1?.45f:-.30f))+r.time*(.7f+.45f*i)+i*2.1f;
        const float rate=k*(pace.x*c+pace.z*s+pace.y*(i&1?.45f:-.30f))+(.7f+.45f*i);
        const float A=far[i]*r.wild,a=A*sinf(phase),v=A*rate*cosf(phase);
        // Mostly across its own direction, like a roll of air.
        const float3 way=make_float3(-s*.8f+c*.35f,i&1?.42f:-.42f,c*.8f+s*.35f);
        off=off+way*a;speed=speed+way*v;
    }
    return off;
}
