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
    float3 c=bounce<2?sky(s,d,3):softSky(s,d);
    if(s.m.lamp.x>0.f)c=c+lampGlow(s,d,Far,false);
    return c;
}
DEV float lampVisible(const Field& f,const Scene& c,const Shot& s,float3 p,float3 n,float3 l){
    if(l.y<=0.f)return 0.f;
    float far=fminf(90.f,(f.peak-p.y)/fmaxf(.02f,l.y)+1.f);
    Hit h=noHit(40.f);
    if(traceScene<true>(c,p+n*.05f,l,.05f,h,Aboard))return 0.f;
    return seaHit(f,c,p+n*.45f+l*.3f,l,.2f,far,70)>0.f?0.f:1.f;
}
// Everything seen along direction d that ends at the water point k.
DEV float3 tracePath(const Field& f,const Shot& s,const Scene& c,Skin k,float3 d,unsigned seed){
    float3 sum=make_float3(0.f,0.f,0.f),left=make_float3(1.f,1.f,1.f);
    bool inside=false;
    const float cap=60.f*luma(ambient(s))+(s.m.lamp.x>0.f?6.f:0.f);
    for(int b=0;b<s.bounces;b++){
        const float foam=k.foam*(inside?.8f:1.f);
        if(k.solid){
            if(k.glow>0.f)return sum+left*glowOf(s,k,d);
            if(s.m.lamp.x>0.f&&aboard(k.solid)){
                float3 l=unit(s.lampAt-k.p);
                float faceL=__saturatef(dot3(k.n,l));
                if(faceL>0.f&&dot3(k.broad,l)>0.f)sum=sum+left*k.paint*s.m.lamp*(.034f*(1.f-k.metal)*faceL*lampFlash(s,l)*lampVisible(f,c,s,k.p,k.broad,l));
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
            if(inside){sum=sum+left*ambient(s)*(.45f*white);return sum;}
            if(s.m.lamp.x>0.f){
                float3 l=unit(s.lampAt-k.p);
                float face=__saturatef(dot3(k.n,l)*1.4f+.15f);
                if(face>0.f)sum=sum+left*s.m.lamp*(.030f*white*face*lampFlash(s,l)*lampVisible(f,c,s,k.p,k.broad,l));
            }
            d=around(unit(mix(k.broad,k.n,.5f)),seed);
            left=left*white;
        }else{
            float3 n=inside?k.n*-1.f:facingNormal(k.n,d,b==0?.070f+.10f*fabsf(d.y):.05f);
            if(!inside&&b<2&&s.m.lamp.x>0.f){
                float3 l=unit(s.lampAt-k.p);
                float shine=lampShine(k,n,d,l);
                if(shine>2e-4f)sum=sum+left*s.m.lamp*(shine*lampFlash(s,l)*lampVisible(f,c,s,k.p,k.broad,l));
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
        float t;
        const float3 from=k.p+k.broad*(k.solid?.02f:inside?-.05f:.05f);
        if(inside){
            float3 glow=make_float3(0.f,0.f,0.f),through=make_float3(1.f,1.f,1.f);
            const float3 start=k.solid?from:k.p-k.broad*.25f;
            Hit h=noHit(40.f);
            traceScene<false>(c,from,d,.01f,h);
            t=wade<13>(f,s,start,d,roll(seed),glow,through,h.id?fmaxf(.04f,h.t):1e9f);
            sum=sum+left*glow;left=left*through;
            if(t<0.f)return sum;
            if(h.id&&t>=h.t-.001f)k=skinSolid(f,s,c,h,from+d*h.t,d,.06f,false);
            else k=skinAt<false>(f,s,start+d*t,d,t*18.f+60.f);
        }else{
            float3 o=k.solid?from:k.p+k.broad*.35f+d*.15f;
            t=seaHit(f,c,o,d,k.solid?.02f:.15f,420.f,90);
            Hit h=noHit(t<0.f?700.f:t);
            traceScene<false>(c,from,d,.01f,h);
            if(t<0.f&&!h.id)return sum+left*heaven(s,d,b);
            t=h.t;
            float clear=expf(-t/s.m.fog);
            sum=sum+left*s.m.low*(1.f-clear);left=left*clear;
            k=h.id?skinSolid(f,s,c,h,from+d*t,d,.02f+t/s.focus,false):skinAt<false>(f,s,o+d*t,d,t+40.f);
        }
        if(b>1){                                // stop weak paths early, without bias
            float stay=fminf(.95f,fmaxf(left.x,fmaxf(left.y,left.z)));
            if(roll(seed)>stay)return sum;
            left=left*(1.f/fmaxf(.02f,stay));
        }
        if(luma(sum)>cap)return sum*(cap/luma(sum));
    }
    // Out of bounces. Close with a plain estimate instead of black.
    float3 rest=inside?ambient(s)*make_float3(.047f,.095f,.084f)
                      :mix(ambient(s)*make_float3(.030f,.062f,.052f),softSky(s,make_float3(d.x,fabsf(d.y)+.2f,d.z)),.22f);
    return sum+left*rest;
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
DEV float3 waterSpeed(const Field& f,const Flow& q,float3 p,float3 n){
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
__global__ void resample(Field f,Shot s,Scene c,Flow flow,Reservoirs a,int sample){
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
        feed(r,key,tracePath(f,s,c,k,d,key),1.f,1.f,floor,dice);
        float x,y,dist;
        if(!s.plain&&!s.reset&&last&&project(s,k.solid?wasAt(c,k.solid-1,p):p-waterSpeed(f,flow,p,k.broad)*s.delta,x,y,dist)){
            int i=int(floorf(x-s.jx0)),j=int(floorf(y-s.jy0));
            if(i>=0&&j>=0&&i<s.w&&j<s.h){
                int q=i+j*s.w;
                uint4 o=a.past[q];
                if((o.z&255u)&&fabsf(a.pastValue[q].w-dist)<slack(s,dist,1.5f)&&dot3(unpackNormal(o.w),k.broad)>.88f){
                    float W;memcpy(&W,&o.y,4);
                    feed(r,o.x,tracePath(f,s,c,k,d,o.x),W,fminf(6.f,float(o.z&255u)),floor,dice);
                }
            }
        }
    }else{
        uint4 o=a.info[id];float4 v=a.value[id];
        float W;memcpy(&W,&o.y,4);
        feed(r,o.x,make_float3(v.x,v.y,v.z),W,float(o.z&255u),floor,dice);
        float turn=6.2831853f*roll(dice);
        for(int n=0;n<2&&!s.plain;n++){
            float far=1.5f+9.f*roll(dice),g=turn+n*2.399963f;
            int i=px+__float2int_rn(cosf(g)*far),j=py+__float2int_rn(sinf(g)*far);
            if(i<0||j<0||i>=s.w||j>=s.h)continue;
            int q=i+j*s.w;
            o=a.info[q];
            if(!(o.z&255u)||fabsf(a.value[q].w-t)>slack(s,t,4.f)||dot3(unpackNormal(o.w),k.broad)<.80f)continue;
            memcpy(&W,&o.y,4);
            feed(r,o.x,tracePath(f,s,c,k,d,o.x),W,float(o.z&255u),floor,dice);
        }
    }
    float W=r.weight/(fmaxf(1.f,r.count)*worth(r.value,floor));
    uint4 out;out.x=r.key;memcpy(&out.y,&W,4);out.z=unsigned(fminf(255.f,r.count));out.w=packNormal(k.broad);
    float4 value=make_float4(r.value.x,r.value.y,r.value.z,t);
    if(!spatial){a.info[id]=out;a.value[id]=value;}
    else{
        float4 m=make_float4(r.value.x*W,r.value.y*W,r.value.z*W,1.f);
        if(sample>0){float4 z=a.sum[id];m.x+=z.x;m.y+=z.y;m.z+=z.z;m.w+=z.w;}
        a.sum[id]=m;
        if(last){a.past[id]=out;a.pastValue[id]=value;}
    }
}
__global__ void developPath(Field f,Shot s,Reservoirs a,float4* out){
    int px=blockIdx.x*blockDim.x+threadIdx.x,py=blockIdx.y*blockDim.y+threadIdx.y;
    if(px>=s.w||py>=s.h)return;
    int id=px+py*s.w;
    float3 d=rayOf(s,px+.5f+s.jx,py+.5f+s.jy),c;
    float t=a.hit[id].t;
    if(t<0.f){c=sky(s,d,5);t=Far;}
    else{
        float4 m=a.sum[id];float w=1.f/fmaxf(1.f,m.w);
        c=make_float3(m.x*w,m.y*w,m.z*w);
        if(!isfinite(c.x+c.y+c.z))c=s.m.low;
        c=mix(s.m.low,c,expf(-t/s.m.fog));
    }
    c=c+lampGlow(s,d,t);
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
