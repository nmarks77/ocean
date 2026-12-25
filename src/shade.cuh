// The fast renderer's water: one reflection, one refraction.
template<class S,class Waters> DEV float3 shadeWater(const Waters& f,const Shot& s,const S& c,float3 p,float3 d,float t,unsigned seed){
    Skin k=skinAt<true>(f,s,p,d,t);
    float3 n=facingNormal(k.n,d,.070f+.10f*fabsf(d.y));
    float facing=fminf(-.02f,dot3(n,d)),sigma=sqrtf(.5f*(k.varX+k.varZ));
    float fresnel=.86f*seaFresnel(-facing,sigma*1.25f);
    float3 r=d-n*(2.f*facing);
    r.y+=1.2f*sigma*(1.f+facing);            // rough water mirrors higher sky
    r=unit(r);

    float3 bend=unit(mix(k.broad,n,.35f));
    float enter=fminf(-.06f,dot3(bend,d)),eta=.75f;
    float3 q=unit(d*eta-bend*(eta*enter+sqrtf(1.f-eta*eta*(1.f-enter*enter))));
    float3 body=make_float3(0.f,0.f,0.f),through=make_float3(1.f,1.f,1.f);
    Hit under=noHit(16.f);
    if(t<260.f)traceScene<false>(c,p-k.broad*.05f,q,.01f,under,Aboard);
    float out=wade<12>(f,s,p-k.broad*.25f,q,float(hashi(seed)>>8)*(1.f/16777216.f),body,through,under.id?fmaxf(.05f,under.t-.2f):1e9f);
    if(under.id&&out>=under.t-.21f){
        float3 at=p-k.broad*.05f+q*under.t;
        body=body+through*shadeSolid(s,skinSolid(f,s,c,under,at,q,(t+under.t)/s.focus,false),q);
    }else if(out>0.f){
        // Seen through a crest: sky, dimmed by the second surface.
        float3 o=unit(q+make_float3(0.f,.12f,0.f));
        body=body+through*(softSky(s,make_float3(o.x,fabsf(o.y),o.z))*.66f);
    }
    body=body*k.lens;

    // Reflection. Nearby waves block the sky, which gives troughs their weight.
    float3 mirror=softSky(s,make_float3(r.x,fabsf(r.y)+.02f,r.z));
    float hidden=ramp(.05f,-.16f,r.y);
    float3 calm=unit(mix(k.broad,n,.22f)),v=d-calm*(2.f*fminf(-.02f,dot3(calm,d)));
    v.y=fmaxf(v.y,.015f);v=unit(v);
    if(t<170.f&&v.y<.45f){
        float hit=seaHit(f,c,p+k.broad*.55f+v*.35f,v,.3f,38.f,60);
        if(hit>0.f)hidden=fmaxf(hidden,mixf(.9f,.10f,ramp(3.f,36.f,hit)));
    }
    Hit seen=noHit(700.f);
    float3 g=unit(mix(v,r,.35f));
    if(traceScene<false>(c,p+k.broad*.25f,g,.05f,seen)){
        float3 at=p+k.broad*.25f+g*seen.t;
        mirror=mix(haze(s,g),shadeSolid(s,skinSolid(f,s,c,seen,at,g,(t+seen.t)*2.f/s.focus,false),g),airClear(s,p.y,g.y,seen.t));
        hidden*=.35f;
    }
    mirror=mix(mirror,body*.75f+mirror*.24f,hidden*mixf(1.f,.6f,ramp(90.f,170.f,t)));
    float3 colour=mix(body,mirror,fresnel),lampLight=make_float3(0.f,0.f,0.f);
    if(s.m.lamp.x>0.f){
        float3 l=unit(s.lampAt-p);
        Hit block=noHit(40.f);
        float flash=lampFlash(s,l)*(traceScene<true>(c,p+k.broad*.1f,l,.05f,block,Aboard)?.06f:1.f);
        lampLight=s.m.lamp*(flash*__saturatef(dot3(n,l)*1.4f+.15f));
        colour=colour+s.m.lamp*(flash*lampShine(k,n,d,l));
    }
    if(s.moon.x>0.f){
        const float3 l=s.moonDir,m=moonLight(s);
        Hit block=noHit(40.f);
        const float open=traceScene<true>(c,p+k.broad*.1f,l,.05f,block,Aboard)?.06f:1.f;
        lampLight=lampLight+m*(open*__saturatef(dot3(n,l)*1.4f+.15f));
        colour=colour+m*(open*MoonShine*lampShine(k,n,d,l))+moonHalo(s,unit(make_float3(r.x,fabsf(r.y)+.02f,r.z)),s.air.clouds?softOpen(s.air,l):1.f)*(fresnel*(1.f-hidden));
    }
    if(k.foam>0.f){
        float open=.38f+.62f*__saturatef(.5f+.5f*n.y);
        colour=mix(colour,ambient(s)*(open*k.tone)+lampLight*.030f,k.foam);
    }
    return colour;
}
