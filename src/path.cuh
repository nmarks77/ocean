// Path traced sea with reservoir resampling (ReSTIR PT, after Lin et al. 2022).
// A path is fully described by its random seed. Pixels share good paths by
// replaying each other's seeds from their own point on the water.
DEV float roll(unsigned& s){s+=0x9e3779b9u;return (float(hashi(s)>>9)+.5f)*(1.f/8388608.f);}
DEV float luma(float3 c){return c.x*.2126f+c.y*.7152f+c.z*.0722f;}
DEV float3 frameAround(float3 n,float a,float b,float c){
    float3 t=fabsf(n.y)<.9f?make_float3(0.f,1.f,0.f):make_float3(1.f,0.f,0.f);
    float3 u=unit(make_float3(t.y*n.z-t.z*n.y,t.z*n.x-t.x*n.z,t.x*n.y-t.y*n.x));
    float3 v=make_float3(n.y*u.z-n.z*u.y,n.z*u.x-n.x*u.z,n.x*u.y-n.y*u.x);
    return unit(u*a+v*b+n*c);
}
DEV float3 around(float3 n,unsigned& seed){     // cosine weighted
    float a=6.2831853f*roll(seed),r=roll(seed);
    return frameAround(n,cosf(a)*sqrtf(r),sinf(a)*sqrtf(r),sqrtf(1.f-r));
}
DEV float3 microFacet(const Skin& k,float3 n,unsigned& seed){
    float a=6.2831853f*roll(seed),r=sqrtf(-2.f*logf(roll(seed)));
    float x=r*cosf(a)*sqrtf(k.varX),z=r*sinf(a)*sqrtf(k.varZ);
    return unit(make_float3(n.x-x*fabsf(n.y),n.y,n.z-z*fabsf(n.y)));
}
// Exact reflectance of a water surface. eta is outside index / inside index
// along the ray. Returns 1 for total internal reflection.
DEV float dielectric(float c,float eta,float& cosT){
    float k=1.f-eta*eta*(1.f-c*c);
    if(k<=0.f){cosT=0.f;return 1.f;}
    cosT=sqrtf(k);
    float a=(eta*c-cosT)/(eta*c+cosT),b=(c*1.f-eta*cosT)/(c+eta*cosT);
    return .5f*(a*a+b*b);
}
DEV float3 heaven(const Shot& s,float3 d,int bounce){
    float3 c=bounce<2?misted(s,d,sky(s,d,3)):softSky(s,d);
    if(s.m.lamp.x>0.f)c=c+lampGlow(s,d,Far,false);
    if(s.moon.x>0.f)c=c+moonHalo(s,d,s.air.clouds?softOpen(s.air,d):1.f);
    return c;
}
template<class S,class Waters> DEV float lampVisible(const Waters& f,const S& c,const Shot& s,float3 p,float3 n,float3 l){
    if(l.y<=0.f)return 0.f;
    float far=fminf(90.f,(f.crest-p.y)/fmaxf(.02f,l.y)+1.f);
    Hit h=noHit(40.f);
    if(traceScene<true>(c,p+n*.05f,l,.05f,h,Aboard))return 0.f;
    return seaHit(f,c,p+n*.45f+l*.3f,l,.2f,far,70)>0.f?0.f:1.f;
}
// A path on its way: everything seen along direction d that ends at the point k.
struct Walk {Skin k;float3 d,sum,left;unsigned seed;int b;bool inside;};
DEV void setOut(Walk& w,const Skin& k,float3 d,unsigned seed){
    w.k=k;w.d=d;w.sum=make_float3(0.f,0.f,0.f);w.left=make_float3(1.f,1.f,1.f);w.seed=seed;w.b=0;w.inside=false;
}
// Choose where it goes from this surface. True: it ends here and sum is its light.
template<bool lamp,class S,class Waters> DEV bool turn(const Waters& f,const Shot& s,const S& c,Walk& w){
    Skin& k=w.k;float3 &d=w.d,&sum=w.sum,&left=w.left;unsigned& seed=w.seed;bool& inside=w.inside;
    const int b=w.b;
    const float foam=k.foam*(inside?.8f:1.f);
    if(k.solid){
        if(k.glow>0.f){sum=sum+left*glowOf(s,k,d);return true;}
        if(lamp)for(int i=0;i<2;i++){
            Glare g;
            if((i==0&&!aboard(k.solid))||!glareAt(s,i,k.p,g))continue;
            const float faceL=__saturatef(dot3(k.n,g.way));
            if(faceL<=0.f||dot3(k.broad,g.way)<=0.f)continue;
            float3 much=k.paint*(.034f*(1.f-k.metal));
            if(i)much=much+make_float3(1.f,1.f,1.f)*gloss(k,d,g.way);
            sum=sum+left*much*g.light*(faceL*lampVisible(f,c,s,k.p,k.broad,g.way));
        }
        float F=schlick(-dot3(k.n,d),k.rough)*(1.f-k.metal);
        float shine=F+k.metal*luma(k.paint),pick=fminf(.9f,fmaxf(.08f,shine/(shine+(1.f-k.metal)*luma(k.paint)+1e-4f)));
        if(roll(seed)<pick){
            float a=6.2831853f*roll(seed),r=k.rough*k.rough*sqrtf(-2.f*logf(roll(seed)))*.7f;
            float3 m=frameAround(k.n,r*cosf(a),r*sinf(a),1.f);
            d=unit(d-m*(2.f*fminf(-.02f,dot3(m,d))));
            left=left*((k.paint*k.metal+make_float3(F,F,F))*(1.f/pick));
        }else{
            d=around(k.n,seed);
            left=left*(k.paint*((1.f-k.metal)*(1.f-F)/(1.f-pick)));
        }
        float up=dot3(d,k.broad);
        if(up<.02f)d=unit(d+k.broad*(.04f-2.f*fminf(0.f,up)));
    }else if(foam>0.f&&roll(seed)<foam){
        // Foam scatters like fresh snow, dimmer where it is thin.
        float white=__saturatef(k.tone*.95f);
        if(inside){sum=sum+left*ambient(s)*(.45f*white);return true;}
        if(lamp)for(int i=0;i<2;i++){
            Glare g;
            if(!glareAt(s,i,k.p,g))continue;
            const float face=__saturatef(dot3(k.n,g.way)*1.4f+.15f);
            if(face>0.f)sum=sum+left*g.light*(.030f*white*face*lampVisible(f,c,s,k.p,k.broad,g.way));
        }
        d=around(unit(mix(k.broad,k.n,.5f)),seed);
        left=left*white;
    }else{
        float3 n=inside?k.n*-1.f:facingNormal(k.n,d,b==0?.070f+.10f*fabsf(d.y):.05f);
        if(!inside&&b<2&&lamp)for(int i=0;i<2;i++){
            Glare g;
            if(!glareAt(s,i,k.p,g))continue;
            const float shine=lampShine(k,n,d,g.way)*(i?MoonShine:1.f);
            if(shine>2e-4f)sum=sum+left*g.light*(shine*lampVisible(f,c,s,k.p,k.broad,g.way));
        }
        float3 m=microFacet(k,n,seed);
        if(dot3(m,d)>-.02f)m=facingNormal(m,d,.05f);
        float cs=fmaxf(.02f,-dot3(m,d)),ct,eta=inside?1.333f:.7502f;
        float mirror=dielectric(cs,eta,ct);
        // Look into the water and at its reflection evenly enough for both to converge.
        float pick=mirror>=1.f?1.f:fminf(.88f,fmaxf(b==0?.22f:.10f,mirror));
        if(roll(seed)<pick){
            left=left*(mirror/pick);
            d=unit(d+m*(2.f*cs));
            float up=dot3(d,inside?k.broad*-1.f:k.broad);
            if(up<.02f){float3 g=inside?k.broad*-1.f:k.broad;d=unit(d+g*(.04f-2.f*fminf(0.f,up)));}
        }else{
            left=left*((1.f-mirror)/(1.f-pick));
            d=unit(d*eta+m*(eta*cs-ct));
            inside=!inside;
            float3 g=inside?k.broad*-1.f:k.broad;
            float go=dot3(d,g);
            if(go<.05f)d=unit(d+g*(.10f-go));
            if(b==0)left=left*k.lens;
        }
    }
    return false;
}
// After a surface was found: does the path stop here?
DEV bool halt(const Shot& s,Walk& w){
    float3 &sum=w.sum,&left=w.left;
    if(w.b>1){                              // stop weak paths early, without bias
        float stay=fminf(.95f,fmaxf(left.x,fmaxf(left.y,left.z)));
        if(roll(w.seed)>stay)return true;
        left=left*(1.f/fmaxf(.02f,stay));
    }
    const float cap=60.f*luma(ambient(s))+(s.m.lamp.x>0.f||s.moon.x>0.f?6.f:0.f);
    if(luma(sum)>cap){sum=sum*(cap/luma(sum));return true;}
    if(++w.b<s.bounces)return false;
    // Out of bounces. Close with a plain estimate instead of black.
    const float3 d=w.d;
    float3 rest=w.inside?ambient(s)*make_float3(.047f,.095f,.084f)
                      :mix(ambient(s)*make_float3(.030f,.062f,.052f),softSky(s,make_float3(d.x,fabsf(d.y)+.2f,d.z)),.22f);
    sum=sum+left*rest;
    return true;
}
// Follow it to the next surface. True: it is done and sum is its light.
template<bool lamp,class Waters> DEV bool stride(const Waters& f,const Shot& s,const Scene& c,Walk& w){
    if(turn<lamp>(f,s,c,w))return true;
    Skin& k=w.k;float3 &d=w.d,&sum=w.sum,&left=w.left;unsigned& seed=w.seed;const bool inside=w.inside;
    const int b=w.b;
    float t;
    const float3 from=k.p+k.broad*(k.solid?.02f:inside?-.05f:.05f);
    if(inside){
        float3 glow=make_float3(0.f,0.f,0.f),through=make_float3(1.f,1.f,1.f);
        const float3 start=k.solid?from:k.p-k.broad*.25f;
        Hit h=noHit(40.f);
        traceScene<false>(c,from,d,.01f,h);
        t=wade<13>(f,s,start,d,roll(seed),glow,through,h.id?fmaxf(.04f,h.t):1e9f);
        sum=sum+left*glow;left=left*through;
        if(t<0.f)return true;
        if(h.id&&t>=h.t-.001f)k=skinSolid(f,s,c,h,from+d*h.t,d,.06f,false);
        else k=skinAt<false>(f,s,start+d*t,d,t*18.f+60.f);
    }else{
        float3 o=k.solid?from:k.p+k.broad*.35f+d*.15f;
        t=seaHit(f,c,o,d,k.solid?.02f:.15f,420.f,90);
        Hit h=noHit(t<0.f?700.f:t);
        traceScene<false>(c,from,d,.01f,h);
        if(t<0.f&&!h.id){sum=sum+left*heaven(s,d,b);return true;}
        t=h.t;
        float clear=airClear(s,k.p.y,d.y,t);
        sum=sum+left*haze(s,d)*(1.f-clear);left=left*clear;
        k=h.id?skinSolid(f,s,c,h,from+d*t,d,.02f+t/s.focus,false):skinAt<false>(f,s,o+d*t,d,t+40.f);
    }
    return halt(s,w);
}
template<bool lamp,class Waters> DEV float3 tracePath(const Waters& f,const Shot& s,const Scene& c,const Skin& k,float3 d,unsigned seed){
    Walk w;setOut(w,k,d,seed);
    while(!stride<lamp>(f,s,c,w));
    return w.sum;
}

struct Reservoirs {uint4 *info,*past;float4 *value,*pastValue,*sum;const Hit* hit;};
DEV unsigned packNormal(float3 v){
    float a=1.f/(fabsf(v.x)+fabsf(v.y)+fabsf(v.z)),x=v.x*a,y=v.z*a;     // Y is up
    if(v.y<0.f){float q=(1.f-fabsf(y))*(x<0?-1.f:1.f);y=(1.f-fabsf(x))*(y<0?-1.f:1.f);x=q;}
    return (unsigned(__float2int_rn(x*32767.f))&65535u)|(unsigned(__float2int_rn(y*32767.f))<<16);
}
DEV float3 unpackNormal(unsigned u){
    float x=float(short(u&65535u))/32767.f,y=float(short(u>>16))/32767.f,z=1.f-fabsf(x)-fabsf(y);
    if(z<0.f){float q=(1.f-fabsf(y))*(x<0?-1.f:1.f);y=(1.f-fabsf(x))*(y<0?-1.f:1.f);x=q;}
    return unit(make_float3(x,z,y));
}
// Depth change that still counts as the same water. Far away the sea is seen
// edge-on, so one pixel already spans a long stretch of it.
DEV float slack(const Shot& s,float t,float pixels){return .5f+.012f*t+pixels*t*t/(5.f*s.focus);}
struct Pool {unsigned key;float weight,count;float3 value;};
DEV float worth(float3 c,float floor){return luma(c)+floor;}
DEV void feed(Pool& r,unsigned key,float3 value,float W,float count,float floor,unsigned& dice){
    float w=worth(value,floor)*count*W;
    r.weight+=w;r.count+=count;
    if(roll(dice)*r.weight<w){r.key=key;r.value=value;}
}
DEV bool project(const Shot& s,float3 p,float& x,float& y,float& dist){
    float3 a=p-s.eye0;
    float z=dot3(a,s.fwd0);
    if(z<.01f)return false;
    x=.5f*s.w+dot3(a,s.right0)/z*s.focus0;y=.5f*s.h-dot3(a,s.up0)/z*s.focus0;
    dist=sqrtf(dot3(a,a));
    return true;
}
struct Flow {const float2* pair;int row,plane,cells;float cell;const float2* fine=nullptr;int frow=0,fplane=0,fcells=0;float fcell=0;};
// Water velocity in units per solver second, just below the surface.
template<class Waters> DEV float3 waterSpeed(const Waters& f,const Flow& q,float3 p,float3 n){
    if(!q.pair)return make_float3(0.f,0.f,0.f);
    const bool close=q.fine&&fineness(f,p)>.5f;
    const float L=close?ZoneL:SeaL,cell=close?q.fcell:q.cell;
    const int row=close?q.frow:q.row,plane=close?q.fplane:q.plane,cells=close?q.fcells:q.cells;
    const float2* pair=close?q.fine:q.pair;
    p=p-n*(close?.2f:.5f);
    float x=(p.x-L*floorf(p.x/L))*cell,z=(p.z-L*floorf(p.z/L))*cell;
    float y=fminf(fmaxf(p.y,.01f),(close?ZoneH:SeaH)-.1f)*cell;
    int i=1+int(x)+(1+int(y))*row+(1+int(z))*plane;
    auto mean=[&](int c,int step){float2 a=pair[i+c*cells],b=pair[i+c*cells+step];return .5f*(a.x+a.y+b.x+b.y);};
    float3 v=make_float3(mean(0,1),mean(1,row),mean(2,plane));
    float l=sqrtf(dot3(v,v));
    return l>90.f?v*(90.f/l):v;
}
template<bool spatial>
DEV void keepPath(const Reservoirs& a,int id,const Pool& r,float3 broad,float t,float floor,int sample,bool last){
    float W=r.weight/(fmaxf(1.f,r.count)*worth(r.value,floor));
    uint4 out;out.x=r.key;memcpy(&out.y,&W,4);out.z=unsigned(fminf(255.f,r.count));out.w=packNormal(broad);
    float4 value=make_float4(r.value.x,r.value.y,r.value.z,t);
    if(!spatial){a.info[id]=out;a.value[id]=value;}
    else{
        float4 m=make_float4(r.value.x*W,r.value.y*W,r.value.z*W,1.f);
        if(sample>0){float4 z=a.sum[id];m.x+=z.x;m.y+=z.y;m.z+=z.z;m.w+=z.w;}
        a.sum[id]=m;
        if(last){a.past[id]=out;a.pastValue[id]=value;}
    }
}
template<bool spatial,bool lamp,class Waters>
__global__ void resample(Waters f,Shot s,Scene c,Flow flow,Reservoirs a,int sample){
    int px=blockIdx.x*blockDim.x+threadIdx.x,py=blockIdx.y*blockDim.y+threadIdx.y;
    if(px>=s.w||py>=s.h)return;
    const int id=px+py*s.w;
    const bool last=sample+1==s.spp;
    const Hit first=a.hit[id];
    const float t=first.t;
    if(t<0.f){
        if(!spatial)a.info[id].z=0u;
        else{if(sample==0)a.sum[id]=make_float4(0.f,0.f,0.f,0.f);if(last)a.past[id].z=0u;}
        return;
    }
    const float3 d=rayOf(s,px+.5f+s.jx,py+.5f+s.jy),p=s.eye+d*t;
    const Skin k=first.id?skinSolid(f,s,c,first,p,d,t/s.focus,true):skinAt<true>(f,s,p,d,t);
    const float floor=.045f*luma(ambient(s));
    unsigned root=hashi(unsigned(id)^hashi(s.index*64u+unsigned(sample)+0x812d1a73u)),dice=hashi(root^(spatial?0x989432ddu:0x2d7520a7u));
    Pool r{0u,0.f,0.f,make_float3(0.f,0.f,0.f)};
    if(!spatial){
        unsigned key=hashi(root^0x1a75fb47u);
        feed(r,key,tracePath<lamp>(f,s,c,k,d,key),1.f,1.f,floor,dice);
        float x,y,dist;
        if(!s.plain&&!s.reset&&last&&project(s,k.solid?wasAt(c,first,p):p-waterSpeed(f,flow,p,k.broad)*s.delta,x,y,dist)){
            int i=int(floorf(x-s.jx0)),j=int(floorf(y-s.jy0));
            if(i>=0&&j>=0&&i<s.w&&j<s.h){
                int q=i+j*s.w;
                uint4 o=a.past[q];
                if((o.z&255u)&&fabsf(a.pastValue[q].w-dist)<slack(s,dist,1.5f)&&dot3(unpackNormal(o.w),k.broad)>.88f){
                    float W;memcpy(&W,&o.y,4);
                    feed(r,o.x,tracePath<lamp>(f,s,c,k,d,o.x),W,fminf(6.f,float(o.z&255u)),floor,dice);
                }
            }
        }
    }else{
        uint4 o=a.info[id];float4 v=a.value[id];
        float W;memcpy(&W,&o.y,4);
        feed(r,o.x,make_float3(v.x,v.y,v.z),W,float(o.z&255u),floor,dice);
        float turn=6.2831853f*roll(dice);
        for(int n=0;n<s.friends&&!s.plain;n++){
            float far=1.5f+9.f*roll(dice),g=turn+n*2.399963f;
            int i=px+__float2int_rn(cosf(g)*far),j=py+__float2int_rn(sinf(g)*far);
            if(i<0||j<0||i>=s.w||j>=s.h)continue;
            int q=i+j*s.w;
            o=a.info[q];
            if(!(o.z&255u)||fabsf(a.value[q].w-t)>slack(s,t,4.f)||dot3(unpackNormal(o.w),k.broad)<.80f)continue;
            memcpy(&W,&o.y,4);
            feed(r,o.x,tracePath<lamp>(f,s,c,k,d,o.x),W,float(o.z&255u),floor,dice);
        }
    }
    keepPath<spatial>(a,id,r,k.broad,t,floor,sample,last);
}
// Optimization: the same paths, but not one pixel at a time. First every pixel
// writes down which seeds it wants to follow. Then all these paths walk together,
// one surface at a time, and at the end every pixel picks from their light.
struct Errands {
    unsigned *seed;int *other;float4 *light;          // two for every pixel
    float4 *ground;                                   // what each pixel shows, 6 rows of the picture
    int n;
};
__global__ void layGround(Field f,Shot s,Scene c,const Hit* hits,Errands e){
    int px=blockIdx.x*blockDim.x+threadIdx.x,py=blockIdx.y*blockDim.y+threadIdx.y;
    if(px>=s.w||py>=s.h)return;
    const int id=px+py*s.w;
    const Hit h=hits[id];
    if(h.t<0.f)return;
    const float3 d=rayOf(s,px+.5f+s.jx,py+.5f+s.jy),p=s.eye+d*h.t;
    const Skin k=h.id?skinSolid(f,s,c,h,p,d,h.t/s.focus,true):skinAt<true>(f,s,p,d,h.t);
    float4* g=e.ground+id;
    g[0]=make_float4(k.p.x,k.p.y,k.p.z,float(k.solid));
    g[e.n]=make_float4(k.broad.x,k.broad.y,k.broad.z,k.width);
    g[2*e.n]=make_float4(k.n.x,k.n.y,k.n.z,k.foam);
    g[3*e.n]=make_float4(k.varX,k.varZ,k.tone,k.lens);
    if(k.solid){g[4*e.n]=make_float4(k.paint.x,k.paint.y,k.paint.z,k.rough);g[5*e.n]=make_float4(k.metal,k.glow,k.open,0.f);}
}
DEV Skin ground(const Errands& e,int id){
    const float4* g=e.ground+id;const float4 a=g[0],b=g[e.n],c=g[2*e.n],d=g[3*e.n];
    Skin k;k.p=make_float3(a.x,a.y,a.z);k.solid=int(a.w);k.broad=make_float3(b.x,b.y,b.z);k.width=b.w;
    k.n=make_float3(c.x,c.y,c.z);k.foam=c.w;k.varX=d.x;k.varZ=d.y;k.tone=d.z;k.lens=d.w;
    if(k.solid){const float4 p=g[4*e.n],q=g[5*e.n];k.paint=make_float3(p.x,p.y,p.z);k.rough=p.w;k.metal=q.x;k.glow=q.y;k.open=q.z;}
    return k;
}
// The same choices as in resample, before any light is known.
template<bool spatial,class Waters>
__global__ void plan(Waters f,Shot s,Scene c,Flow flow,Reservoirs a,Errands e,int sample){
    int px=blockIdx.x*blockDim.x+threadIdx.x,py=blockIdx.y*blockDim.y+threadIdx.y;
    if(px>=s.w||py>=s.h)return;
    const int id=px+py*s.w;
    unsigned* seed=e.seed+id;int* other=e.other+id;
    seed[0]=seed[e.n]=0u;
    const float t=a.hit[id].t;
    if(t<0.f)return;
    const float4 g0=e.ground[id],g1=e.ground[id+e.n];
    const float3 p=make_float3(g0.x,g0.y,g0.z),broad=make_float3(g1.x,g1.y,g1.z);
    const int solid=int(g0.w);
    unsigned root=hashi(unsigned(id)^hashi(s.index*64u+unsigned(sample)+0x812d1a73u)),dice=hashi(root^(spatial?0x989432ddu:0x2d7520a7u));
    if(!spatial){
        seed[0]=max(1u,hashi(root^0x1a75fb47u));
        float x,y,dist;
        if(s.plain||s.reset||sample+1!=s.spp||!project(s,solid?wasAt(c,a.hit[id],p):p-waterSpeed(f,flow,p,broad)*s.delta,x,y,dist))return;
        int i=int(floorf(x-s.jx0)),j=int(floorf(y-s.jy0));
        if(i<0||j<0||i>=s.w||j>=s.h)return;
        int q=i+j*s.w;
        uint4 o=a.past[q];
        if((o.z&255u)&&fabsf(a.pastValue[q].w-dist)<slack(s,dist,1.5f)&&dot3(unpackNormal(o.w),broad)>.88f){seed[e.n]=max(1u,o.x);other[e.n]=q;}
    }else{
        roll(dice);
        float turn=6.2831853f*roll(dice);
        for(int n=0;n<s.friends&&!s.plain;n++){
            float far=1.5f+9.f*roll(dice),g=turn+n*2.399963f;
            int i=px+__float2int_rn(cosf(g)*far),j=py+__float2int_rn(sinf(g)*far);
            if(i<0||j<0||i>=s.w||j>=s.h)continue;
            int q=i+j*s.w;
            uint4 o=a.info[q];
            if(!(o.z&255u)||fabsf(a.value[q].w-t)>slack(s,t,4.f)||dot3(unpackNormal(o.w),broad)<.80f)continue;
            seed[n*e.n]=max(1u,o.x);other[n*e.n]=q;
            roll(dice);
        }
    }
}
// Errands are handed out in small tiles, so that paths side by side start together.
DEV int errandPixel(const Shot& s,int i){
    const int wide=(s.w+7)/8,tile=i>>5,x=(tile%wide)*8+(i&7),y=(tile/wide)*4+(i>>3&3);
    return x<s.w&&y<s.h?x+y*s.w:-1;
}
// The walking. One program that does everything needs so many
// registers that the card can only hold a third of its threads, and those wait for
// each other. Here every step has its own small program: choose a direction, look
// for water, look for models, wade through water. Paths queue up between them.
enum Line {ToModels,ToWater,Beside,ToWade,MoreModels,OnWater,OnSolid,Lines};
struct Crowd {
    float4 *at,*way,*left,*sum,*up,*hit;             // one of each for every errand
    unsigned *line[Lines],*count;                    // count: waiting in every line, taken from every line, set out
};
// Threads of a warp fetch work together and queue their paths together.
DEV unsigned fetch(unsigned* taken,unsigned& first){
#ifdef SEA_CPU
    return first=atomicAdd(taken,1u);
#else
    const unsigned lane=threadIdx.x&31u;
    first=lane?0u:atomicAdd(taken,32u);
    first=__shfl_sync(~0u,first,0);
    return first+lane;
#endif
}
DEV void enqueue(const Crowd& q,int to,int from,int until,unsigned task){
#ifdef SEA_CPU
    if(to>=0)q.line[to][atomicAdd(q.count+to,1u)]=task;
#else
    for(int i=from;i<=until;i++){
        const unsigned who=__ballot_sync(~0u,to==i);
        if(!who)continue;
        const int lane=threadIdx.x&31,lead=__ffs(who)-1;
        unsigned place=lane==lead?atomicAdd(q.count+i,unsigned(__popc(who))):0u;
        place=__shfl_sync(~0u,place,lead);
        if(to==i)q.line[i][place+__popc(who&((1u<<lane)-1u))]=task;
    }
#endif
}
DEV float4 pack(float3 a,float w){return make_float4(a.x,a.y,a.z,w);}
DEV float3 xyz(const float4& a){return make_float3(a.x,a.y,a.z);}
DEV float bits(unsigned u){float a;memcpy(&a,&u,4);return a;}
DEV unsigned unbits(float a){unsigned u;memcpy(&u,&a,4);return u;}
DEV unsigned marks(int b,bool inside,int solid){return unsigned(b)|(inside?256u:0u)|unsigned(solid)<<9;}
// Leaving a surface: where to look first.
DEV int leave(const QuickScene& c,const Crowd& q,unsigned task,const Walk& w){
    const Skin& k=w.k;const float3 d=w.d;
    q.at[task]=pack(k.p,bits(marks(w.b,w.inside,k.solid)));q.way[task]=pack(d,bits(w.seed));
    q.left[task]=pack(w.left,0.f);q.sum[task]=pack(w.sum,0.f);q.up[task]=pack(k.broad,0.f);
    q.hit[task]=make_float4(w.inside?40.f:700.f,0.f,0.f,bits(0u));
    const float3 from=k.p+k.broad*(k.solid?.02f:w.inside?-.05f:.05f);
    if(w.inside)return passes(c.group[0],from,d,40.f)||passes(c.group[1],from,d,40.f)?ToModels:ToWade;
    // Light leaving the boat mostly meets the boat again.
    if(k.solid)return passes(c.group[0],from,d,700.f)||passes(c.group[1],from,d,700.f)?ToModels:Beside;
    if(!c.hull.on)return ToWater;
    const float3 r=k.p+k.broad*.35f+d*.15f-c.hull.c;
    const float b=dot3(r,d),e=dot3(r,r)-c.hull.radius*c.hull.radius;
    return b*b-e<=0.f||(e>0.f&&b>0.f)?ToWater:Beside;
}
// The next surface is known: add what lies between, and queue for its program.
DEV int arrive(const Shot& s,const Crowd& q,const Errands& e,unsigned task,const float4& at,const float4& way,const float4& up,Hit h,bool water,float far){
    const unsigned m=unbits(at.w);
    Walk w;w.b=int(m&255u);w.inside=m>>8&1u;w.d=xyz(way);w.seed=unbits(way.w);
    const bool solid=m>>9;
    const float3 p=xyz(at),broad=xyz(up),d=w.d,from=p+broad*(solid?.02f:w.inside?-.05f:.05f);
    w.left=xyz(q.left[task]);w.sum=xyz(q.sum[task]);
    float3 next;float width;bool over=false;
    if(w.inside){
        if(h.id&&far>=h.t-.001f){next=from+d*h.t;width=.06f;}
        else{next=(solid?from:p-broad*.25f)+d*far;width=far*18.f+60.f;h.id=0u;}
    }else if(!water&&!h.id){
        w.sum=w.sum+w.left*heaven(s,d,w.b);over=true;
    }else{
        const float clear=airClear(s,p.y,d.y,h.t);
        w.sum=w.sum+w.left*haze(s,d)*(1.f-clear);w.left=w.left*clear;
        if(h.id){next=from+d*h.t;width=.02f+h.t/s.focus;}
        else{next=(solid?from:p+broad*.35f+d*.15f)+d*h.t;width=h.t+40.f;}
    }
    if(over||halt(s,w)){e.light[task]=pack(w.sum,0.f);return -1;}
    q.at[task]=pack(next,bits(marks(w.b,w.inside,0)));q.way[task]=pack(d,bits(w.seed));
    q.left[task]=pack(w.left,width);q.sum[task]=pack(w.sum,0.f);
    if(h.id)q.hit[task]=make_float4(h.t,h.u,h.v,bits(h.id));
    return h.id?OnSolid:OnWater;
}
template<bool lamp,class Waters>
__global__ void embark(Waters f,Shot s,QuickScene c,Errands e,Crowd q){
    const unsigned tiles=unsigned((s.w+7)/8)*unsigned((s.h+3)/4)*32u,total=2u*tiles;
    for(unsigned first;;){
        const unsigned at=fetch(q.count+2*Lines,first);
        if(first>=total)return;
        int to=-1;unsigned task=0;
        const int id=at<total?errandPixel(s,int(at%tiles)):-1;
        if(id>=0){
            task=unsigned(id)+(at>=tiles?unsigned(e.n):0u);
            const unsigned seed=e.seed[task];
            if(seed){
                Walk w;setOut(w,ground(e,id),rayOf(s,id%s.w+.5f+s.jx,id/s.w+.5f+s.jy),seed);
                if(turn<lamp>(f,s,c,w))e.light[task]=pack(w.sum,0.f);
                else to=leave(c,q,task,w);
            }
        }
        enqueue(q,to,ToModels,ToWade,task);
    }
}
template<bool lamp,bool solid,class Waters>
__global__ void turnAt(Waters f,Shot s,QuickScene c,Errands e,Crowd q){
    const int line=solid?OnSolid:OnWater;
    const unsigned total=q.count[line];
    for(unsigned first;;){
        const unsigned at=fetch(q.count+Lines+line,first);
        if(first>=total)return;
        int to=-1;unsigned task=0;
        if(at<total){
            task=q.line[line][at];
            const float4 a=q.at[task],v=q.way[task],l=q.left[task];
            const unsigned m=unbits(a.w);
            Walk w;w.d=xyz(v);w.seed=unbits(v.w);w.b=int(m&255u);w.inside=m>>8&1u;
            if(solid){const float4 g=q.hit[task];Hit h;h.t=g.x;h.u=g.y;h.v=g.z;h.id=unbits(g.w);w.k=skinSolid(f,s,c,h,xyz(a),w.d,l.w,false);}
            else{w.k=skinAt<false>(f,s,xyz(a),w.d,l.w);w.k.solid=0;}
            w.left=xyz(l);w.sum=xyz(q.sum[task]);
            if(turn<lamp>(f,s,c,w))e.light[task]=pack(w.sum,0.f);
            else to=leave(c,q,task,w);
        }
        enqueue(q,to,ToModels,ToWade,task);
    }
}
template<class Waters>
__global__ void lookForWater(Waters f,Shot s,QuickScene c,Errands e,Crowd q){
    const int line=ToWater;
    const unsigned total=q.count[line];
    for(unsigned first;;){
        const unsigned i=fetch(q.count+Lines+line,first);
        if(first>=total)return;
        int to=-1;unsigned task=0;
        if(i<total){
            task=q.line[line][i];
            const float4 at=q.at[task],way=q.way[task],up=q.up[task];
            const float3 p=xyz(at),n=xyz(up),d=xyz(way);
            const float t=traceWater(f,p+n*.35f+d*.15f,d,.15f,420.f,90);
            Hit h=noHit(t<0.f?700.f:t);
            const float3 from=p+n*.05f;
            if(passes(c.group[0],from,d,h.t)||passes(c.group[1],from,d,h.t)){q.hit[task]=make_float4(h.t,t<0.f?0.f:1.f,0.f,bits(0u));to=MoreModels;}
            else to=arrive(s,q,e,task,at,way,up,h,t>=0.f,0.f);
        }
        enqueue(q,to,MoreModels,OnSolid,task);
    }
}
template<class Waters>
__global__ void lookBesideHull(Waters f,Shot s,QuickScene c,Errands e,Crowd q){
    const unsigned total=q.count[Beside];
    for(unsigned first;;){
        const unsigned i=fetch(q.count+Lines+Beside,first);
        if(first>=total)return;
        int to=-1;unsigned task=0;
        if(i<total){
            task=q.line[Beside][i];
            const float4 at=q.at[task],way=q.way[task],up=q.up[task];
            const float3 p=xyz(at),n=xyz(up),d=xyz(way);
            if(unbits(at.w)>>9){
                const float4 g=q.hit[task];Hit h;h.t=g.x;h.u=g.y;h.v=g.z;h.id=unbits(g.w);
                const float t=seaHit(f,c,p+n*.02f,d,.02f,fminf(420.f,h.t),90);
                if(t>=0.f&&t<h.t)h=noHit(t);
                to=arrive(s,q,e,task,at,way,up,h,t>=0.f&&!h.id,0.f);
            }else{
                const float t=seaHit(f,c,p+n*.35f+d*.15f,d,.15f,420.f,90);
                Hit h=noHit(t<0.f?700.f:t);
                const float3 from=p+n*.05f;
                if(passes(c.group[0],from,d,h.t)||passes(c.group[1],from,d,h.t)){q.hit[task]=make_float4(h.t,t<0.f?0.f:1.f,0.f,bits(0u));to=MoreModels;}
                else to=arrive(s,q,e,task,at,way,up,h,t>=0.f,0.f);
            }
        }
        enqueue(q,to,MoreModels,OnSolid,task);
    }
}
// more: the water was found already. Otherwise it is looked for afterwards.
template<bool more>
__global__ void lookForModels(Shot s,QuickScene c,Errands e,Crowd q){
    const int line=more?MoreModels:ToModels;
    const unsigned total=q.count[line];
    for(unsigned first;;){
        const unsigned i=fetch(q.count+Lines+line,first);
        if(first>=total)return;
        int to=-1;unsigned task=0;
        if(i<total){
            task=q.line[line][i];
            const float4 at=q.at[task],way=q.way[task],up=q.up[task],g=q.hit[task];
            const unsigned m=unbits(at.w);
            const bool inside=m>>8&1u;
            const float3 d=xyz(way),from=xyz(at)+xyz(up)*(m>>9?.02f:inside?-.05f:.05f);
            Hit h=noHit(g.x);
            traceModels(c,from,d,.01f,h);
            if(more)to=arrive(s,q,e,task,at,way,up,h,g.y>0.f,0.f);
            else{if(h.id)q.hit[task]=make_float4(h.t,h.u,h.v,bits(h.id));to=inside?ToWade:Beside;}
        }
        if(more)enqueue(q,to,OnWater,OnSolid,task);else enqueue(q,to,Beside,ToWade,task);
    }
}
template<class Waters>
__global__ void wadeOn(Waters f,Shot s,Errands e,Crowd q){
    const unsigned total=q.count[ToWade];
    for(unsigned first;;){
        const unsigned i=fetch(q.count+Lines+ToWade,first);
        if(first>=total)return;
        int to=-1;unsigned task=0;
        if(i<total){
            task=q.line[ToWade][i];
            const float4 at=q.at[task],up=q.up[task],g=q.hit[task];float4 way=q.way[task];
            const float3 p=xyz(at),n=xyz(up),d=xyz(way);
            const bool solid=unbits(at.w)>>9;
            Hit h;h.t=g.x;h.u=g.y;h.v=g.z;h.id=unbits(g.w);
            unsigned seed=unbits(way.w);
            const float jitter=roll(seed);
            float3 glow=make_float3(0.f,0.f,0.f),through=make_float3(1.f,1.f,1.f);
            const float t=wade<13>(f,s,solid?p+n*.02f:p-n*.25f,d,jitter,glow,through,h.id?fmaxf(.04f,h.t):1e9f);
            const float3 left=xyz(q.left[task]),sum=xyz(q.sum[task])+left*glow;
            if(t<0.f)e.light[task]=pack(sum,0.f);
            else{
                q.left[task]=pack(left*through,0.f);q.sum[task]=pack(sum,0.f);
                way.w=bits(seed);
                to=arrive(s,q,e,task,at,way,up,h,true,t);
            }
        }
        enqueue(q,to,OnWater,OnSolid,task);
    }
}
template<bool spatial>
__global__ void settle(Shot s,Reservoirs a,Errands e,int sample){
    int px=blockIdx.x*blockDim.x+threadIdx.x,py=blockIdx.y*blockDim.y+threadIdx.y;
    if(px>=s.w||py>=s.h)return;
    const int id=px+py*s.w;
    const bool last=sample+1==s.spp;
    const float t=a.hit[id].t;
    if(t<0.f){
        if(!spatial)a.info[id].z=0u;
        else{if(sample==0)a.sum[id]=make_float4(0.f,0.f,0.f,0.f);if(last)a.past[id].z=0u;}
        return;
    }
    const float4 g1=e.ground[id+e.n];
    const float floor=.045f*luma(ambient(s));
    unsigned root=hashi(unsigned(id)^hashi(s.index*64u+unsigned(sample)+0x812d1a73u)),dice=hashi(root^(spatial?0x989432ddu:0x2d7520a7u));
    Pool r{0u,0.f,0.f,make_float3(0.f,0.f,0.f)};
    auto light=[&](int slot){const float4 v=e.light[id+slot*e.n];return make_float3(v.x,v.y,v.z);};
    float W;
    if(!spatial){
        feed(r,e.seed[id],light(0),1.f,1.f,floor,dice);
        const unsigned seed=e.seed[id+e.n];
        if(seed){
            const uint4 o=a.past[e.other[id+e.n]];memcpy(&W,&o.y,4);
            feed(r,seed,light(1),W,fminf(6.f,float(o.z&255u)),floor,dice);
        }
    }else{
        uint4 o=a.info[id];float4 v=a.value[id];
        memcpy(&W,&o.y,4);
        feed(r,o.x,make_float3(v.x,v.y,v.z),W,float(o.z&255u),floor,dice);
        roll(dice);
        for(int n=0;n<s.friends&&!s.plain;n++){
            roll(dice);
            const unsigned seed=e.seed[id+n*e.n];
            if(!seed)continue;
            o=a.info[e.other[id+n*e.n]];memcpy(&W,&o.y,4);
            feed(r,seed,light(n),W,float(o.z&255u),floor,dice);
        }
    }
    keepPath<spatial>(a,id,r,make_float3(g1.x,g1.y,g1.z),t,floor,sample,last);
}
__global__ void developPath(Field f,Shot s,Reservoirs a,float4* out){
    int px=blockIdx.x*blockDim.x+threadIdx.x,py=blockIdx.y*blockDim.y+threadIdx.y;
    if(px>=s.w||py>=s.h)return;
    int id=px+py*s.w;
    float3 d=rayOf(s,px+.5f+s.jx,py+.5f+s.jy),c;
    float t=a.hit[id].t;
    if(t<0.f){c=sky(s,d,5)+beyondClouds(s,d);t=Far;}
    else{
        float4 m=a.sum[id];float w=1.f/fmaxf(1.f,m.w);
        c=make_float3(m.x*w,m.y*w,m.z*w);
        if(!isfinite(c.x+c.y+c.z))c=s.m.low;
        c=mix(haze(s,d),c,expf(-t/s.m.fog));
    }
    if(!s.air.veil)c=c+lampGlow(s,d,t);          // or later, with the fog
    out[id]=make_float4(c.x,c.y,c.z,t);
}
// Take the paint out of the light before filtering and put it back afterwards,
// so that wood grain stays sharp.
__global__ void unpaint(Field f,Shot s,Scene c,const Hit* hits,float4* image,bool back){
    int px=blockIdx.x*blockDim.x+threadIdx.x,py=blockIdx.y*blockDim.y+threadIdx.y;
    if(px>=s.w||py>=s.h)return;
    int id=px+py*s.w;
    const Hit h=hits[id];
    if(!h.id)return;
    float3 d=rayOf(s,px+.5f+s.jx,py+.5f+s.jy);
    float3 a=skinSolid(f,s,c,h,s.eye+d*h.t,d,h.t/s.focus,true).paint+make_float3(.04f,.04f,.04f);
    float4 v=image[id];
    if(!back)a=make_float3(1.f/a.x,1.f/a.y,1.f/a.z);
    image[id]=make_float4(v.x*a.x,v.y*a.y,v.z*a.z,v.w);
}
// Edge-aware blur for path tracing without Ray Reconstruction.
__global__ void calmNoise(Shot s,const Hit* hits,const float4* in,const uint4* info,float4* out,int step){
    int px=blockIdx.x*blockDim.x+threadIdx.x,py=blockIdx.y*blockDim.y+threadIdx.y;
    if(px>=s.w||py>=s.h)return;
    int id=px+py*s.w;
    float4 c=in[id];
    if(c.w>=Far){out[id]=c;return;}
    float3 n=unpackNormal(info[id].w),sum=make_float3(0.f,0.f,0.f);
    float total=0.f,l0=luma(make_float3(c.x,c.y,c.z)),soft=1.f/sqrtf(float(max(1,s.spp)));
    for(int j=-2;j<=2;j++)for(int i=-2;i<=2;i++){
        int x=px+i*step,y=py+j*step;
        if(x<0||y<0||x>=s.w||y>=s.h)continue;
        float4 q=in[x+y*s.w];
        if(q.w>=Far||(hits[x+y*s.w].id>>28)!=(hits[id].id>>28))continue;
        float3 v=make_float3(q.x,q.y,q.z);
        float dl=(luma(v)-l0)/(luma(v)+l0+1e-4f);
        float w=expf(-(i*i+j*j)*.45f-fabsf(q.w-c.w)/slack(s,c.w,.7f*step)-9.f*fmaxf(0.f,1.f-dot3(n,unpackNormal(info[x+y*s.w].w)))-dl*dl*2.2f/soft);
        sum=sum+tone(v)*w;total+=w;
    }
    sum=untone(sum*(1.f/fmaxf(1e-6f,total)));
    out[id]=make_float4(sum.x,sum.y,sum.z,c.w);
}
