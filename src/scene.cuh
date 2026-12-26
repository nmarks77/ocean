// Solid things in the picture: boat, oars, keeper, lighthouse and rock. Rays find
// them through a bounding box tree that mesh.cpp builds from the .glb files.
constexpr int SceneMeshes=6,Man=5,Aboard=1|8|16|32;   // boat, both oars, the old man
constexpr int MeshImages=5;
struct SceneMesh {
    const MeshTri* tri;const MeshCorner* corner;const MeshNode* node;const MeshMaterial* mat;
    const uchar4 *paint[MeshImages],*relief[MeshImages];
    int size[MeshImages];
    float3 o,ax,ay,az;                               // local to world
    float3 o0,ax0,ay0,az0;                           // the same in the last picture
    const unsigned* index;const float4* was;         // a body that bends: its corners, and where they were in the last picture
    bool on;
};
// The lines that hold the boat at the landing. Their ends move all the time, so they are
// not a mesh: each is a slack curve, cut into short round sticks.
constexpr int Ropes=2,RopeParts=12;
constexpr float RopeThick=.062f;
struct Rope {float3 a,b,a0,b0;float sag,sag0;};       // both ends and how far it hangs, now and in the last picture
struct Mooring {int on;float4 ball;Rope line[Ropes];};
struct Scene {
    SceneMesh m[SceneMeshes];                        // 0 is the boat
    Mooring lines;                                   // hits on these count as mesh number SceneMeshes
    Hull hull;                                       // unwrapped, next to the camera
    static constexpr bool quick=false;
};
struct Hit {float t,u,v;unsigned id;};               // id: mesh number + 1 in the top bits, 0 is water or sky
DEV int hitMesh(const Hit& h){return int(h.id>>28)-1;}
DEV bool enter(const MeshNode& n,float3 o,float3 inv,float t0,float t1,float& at){
    float ax=(n.lo[0]-o.x)*inv.x,bx=(n.hi[0]-o.x)*inv.x,ay=(n.lo[1]-o.y)*inv.y,by=(n.hi[1]-o.y)*inv.y,az=(n.lo[2]-o.z)*inv.z,bz=(n.hi[2]-o.z)*inv.z;
    at=fmaxf(fmaxf(fminf(ax,bx),fminf(ay,by)),fmaxf(fminf(az,bz),t0));
    return at<=fminf(fminf(fmaxf(ax,bx),fmaxf(ay,by)),fminf(fmaxf(az,bz),t1));
}
DEV float safe(float a){return 1.f/(fabsf(a)<1e-7f?(a<0.f?-1e-7f:1e-7f):a);}
template<bool any> DEV bool traceMesh(const SceneMesh& m,unsigned id,float3 o,float3 d,float t0,Hit& best){
    if(!m.on)return false;
    float3 r=o-m.o;
    o=make_float3(dot3(r,m.ax),dot3(r,m.ay),dot3(r,m.az));
    d=make_float3(dot3(d,m.ax),dot3(d,m.ay),dot3(d,m.az));
    const float3 inv=make_float3(safe(d.x),safe(d.y),safe(d.z));
    float at;
    if(!enter(m.node[0],o,inv,t0,best.t,at))return false;
    int stack[44],top=0,n=0;
    bool found=false;
    for(;;){
        const MeshNode& q=m.node[n];
        if(q.count){
            for(int i=q.left;i<q.left+q.count;i++){
                const MeshTri& w=m.tri[i];
                float3 p=make_float3(d.y*w.e2.z-d.z*w.e2.y,d.z*w.e2.x-d.x*w.e2.z,d.x*w.e2.y-d.y*w.e2.x);
                float det=dot3(w.e1,p);
                if(fabsf(det)<1e-12f)continue;
                float k=1.f/det;
                float3 s=o-w.a;
                float u=dot3(s,p)*k;
                if(u<0.f||u>1.f)continue;
                float3 c=make_float3(s.y*w.e1.z-s.z*w.e1.y,s.z*w.e1.x-s.x*w.e1.z,s.x*w.e1.y-s.y*w.e1.x);
                float v=dot3(d,c)*k;
                if(v<0.f||u+v>1.f)continue;
                float t=dot3(w.e2,c)*k;
                if(t<=t0||t>=best.t)continue;
                best.t=t;best.u=u;best.v=v;best.id=id|unsigned(i);found=true;
                if(any)return true;
            }
        }else{
            float a,b;
            bool x=enter(m.node[q.left],o,inv,t0,best.t,a),y=enter(m.node[q.left+1],o,inv,t0,best.t,b);
            if(x&&y){
                int near=a<=b?0:1;
                if(top<44)stack[top++]=q.left+1-near;
                n=q.left+near;continue;
            }
            if(x||y){n=q.left+(x?0:1);continue;}
        }
        if(!top)return found;
        n=stack[--top];
    }
}
// Optimization: spheres around every model, and around boat with crew and rock
// with lighthouse, so that most rays skip them after two short tests.
struct QuickScene:Scene {float4 ball[SceneMeshes],group[2];static constexpr bool quick=true;};
// Can this ray touch a sphere before distance far?
DEV bool passes(const float4& s,float3 o,float3 d,float far){
    const float3 r=make_float3(s.x-o.x,s.y-o.y,s.z-o.z);
    const float b=dot3(r,d),q=dot3(r,r)-s.w*s.w;
    if(q<=0.f)return true;
    const float w=b*b-q;
    return b>0.f&&w>=0.f&&b-sqrtf(w)<=far;
}
DEV float3 along(const Rope& l,float t){
    return make_float3(mixf(l.a.x,l.b.x,t),mixf(l.a.y,l.b.y,t)-4.f*l.sag*t*(1.f-t),mixf(l.a.z,l.b.z,t));
}
DEV bool traceLines(const Mooring& q,float3 o,float3 d,float t0,Hit& best){
    if(!q.on||!passes(q.ball,o,d,best.t))return false;
    // Start close by, for the sake of the digits.
    const float skip=fmaxf(0.f,dot3(make_float3(q.ball.x,q.ball.y,q.ball.z)-o,d)-q.ball.w),r=RopeThick+.0004f*skip;
    o=o+d*skip;
    bool found=false;
    for(int k=0;k<Ropes;k++){
        float3 a=q.line[k].a;
        for(int i=0;i<RopeParts;i++){
            const float3 b=along(q.line[k],(i+1.f)/RopeParts),e=b-a,s=o-a;a=b;
            const float ee=dot3(e,e),ed=dot3(e,d),es=dot3(e,s),A=ee-ed*ed,B=ee*dot3(d,s)-es*ed,C=ee*(dot3(s,s)-r*r)-es*es,h=B*B-A*C;
            if(h<0.f||A<1e-6f*ee)continue;
            const float t=(-B-sqrtf(h))/A,y=(es+t*ed)/ee;
            if(y<-.02f||y>1.02f||t+skip<=t0||t+skip>=best.t)continue;
            best.t=t+skip;best.u=(i+y)/RopeParts;best.v=0.f;best.id=unsigned(SceneMeshes+1)<<28|unsigned(k);found=true;
        }
    }
    return found;
}
// All models in one loop, for programs where neighbouring rays go different ways:
// a ray in the boat and one in the lighthouse still take their steps together.
template<class S> DEV bool traceModels(const S& c,float3 from,float3 way,float t0,Hit& best){
    int mask=0;
    if(passes(c.group[0],from,way,best.t))mask|=Aboard;
    if(passes(c.group[1],from,way,best.t))mask|=6;
    int stack[44],top=0,n=-1,k=-1;
    float3 o=from,d=way,inv=way;
    const float4* node=nullptr;const MeshTri* tri=nullptr;
    bool found=traceLines(c.lines,from,way,t0,best);
    auto load=[&](int i){MeshNode q;const float4 a=node[2*i],b=node[2*i+1];q.lo[0]=a.x;q.lo[1]=a.y;q.lo[2]=a.z;memcpy(&q.left,&a.w,4);q.hi[0]=b.x;q.hi[1]=b.y;q.hi[2]=b.z;memcpy(&q.count,&b.w,4);return q;};
    int left=0,count=0;
    float at;
    for(;;){
        if(n<0){
            if(top)n=stack[--top];
            else{
                do if(++k>=SceneMeshes)return found;
                while(!(mask>>k&1)||!c.m[k].on||!passes(c.ball[k],from,way,best.t));
                const SceneMesh& m=c.m[k];
                const float3 r=from-m.o;
                o=make_float3(dot3(r,m.ax),dot3(r,m.ay),dot3(r,m.az));
                d=make_float3(dot3(way,m.ax),dot3(way,m.ay),dot3(way,m.az));
                inv=make_float3(safe(d.x),safe(d.y),safe(d.z));
                node=reinterpret_cast<const float4*>(m.node);tri=m.tri;
                if(!enter(load(0),o,inv,t0,best.t,at))continue;
                n=0;
            }
            const float4 a=node[2*n],b=node[2*n+1];memcpy(&left,&a.w,4);memcpy(&count,&b.w,4);
        }
        if(count){
            for(int i=left;i<left+count;i++){
                const float2* w=reinterpret_cast<const float2*>(tri+i);      // 40 bytes in five reads
                const float2 a=w[0],b=w[1],g=w[2],h=w[3],j=w[4];
                const float3 e1=make_float3(b.y,g.x,g.y),e2=make_float3(h.x,h.y,j.x);
                float3 p=make_float3(d.y*e2.z-d.z*e2.y,d.z*e2.x-d.x*e2.z,d.x*e2.y-d.y*e2.x);
                float det=dot3(e1,p);
                if(fabsf(det)<1e-12f)continue;
                float q=1.f/det;
                float3 s=o-make_float3(a.x,a.y,b.x);
                float u=dot3(s,p)*q;
                if(u<0.f||u>1.f)continue;
                float3 x=make_float3(s.y*e1.z-s.z*e1.y,s.z*e1.x-s.x*e1.z,s.x*e1.y-s.y*e1.x);
                float v=dot3(d,x)*q;
                if(v<0.f||u+v>1.f)continue;
                float t=dot3(e2,x)*q;
                if(t<=t0||t>=best.t)continue;
                best.t=t;best.u=u;best.v=v;best.id=unsigned(k+1)<<28|unsigned(i);found=true;
            }
            n=-1;
        }else{
            const int first=left;
            const MeshNode l=load(first),r=load(first+1);
            float a,b;
            const bool x=enter(l,o,inv,t0,best.t,a),y=enter(r,o,inv,t0,best.t,b);
            if(!x&&!y){n=-1;continue;}
            const bool second=!x||(y&&b<a);
            if(x&&y&&top<44)stack[top++]=first+(second?0:1);
            n=first+(second?1:0);left=second?r.left:l.left;count=second?r.count:l.count;
        }
    }
}
// Bits of mask choose meshes. best.t is the farthest distance of interest.
template<bool any,class S> DEV bool traceScene(const S& c,float3 o,float3 d,float t0,Hit& best,int mask=(1<<SceneMeshes)-1){
    bool found=(mask&6)==6&&traceLines(c.lines,o,d,t0,best);
    if(any&&found)return true;
    if constexpr(S::quick){
        if((mask&Aboard)&&!passes(c.group[0],o,d,best.t))mask&=~Aboard;
        if((mask&6)&&!passes(c.group[1],o,d,best.t))mask&=~6;
    }
    for(int k=0;k<SceneMeshes;k++){
        if(!(mask>>k&1))continue;
        if constexpr(S::quick)if(!passes(c.ball[k],o,d,best.t))continue;
        found|=traceMesh<any>(c.m[k],unsigned(k+1)<<28,o,d,t0,best);
        if(any&&found)return true;
    }
    return found;
}
DEV bool aboard(int solid){return solid==1||solid>3;}
DEV Hit noHit(float far){Hit h;h.t=far;h.u=h.v=0.f;h.id=0u;return h;}
// Water along a ray. The water volume runs on through the hull so that distant
// copies of the tile show no hole. Here, beside the real boat, that part is skipped.
template<class S,class Waters> DEV float seaHit(const Waters& f,const S& c,float3 o,float3 d,float t0,float far,int steps){
    const Hull& h=c.hull;
    if(!h.on)return traceWater(f,o,d,t0,far,steps);
    float3 r=o-h.c;
    float b=dot3(r,d),e=dot3(r,r)-h.radius*h.radius,q=b*b-e;
    if(q<=0.f||(e>0.f&&b>0.f))return traceWater(f,o,d,t0,far,steps);
    // Planks are thin. Light leaving their inner face must not find the water
    // that lies just behind them.
    const bool within=e<0.f&&hullmath::at(h,r+d*t0)<=.02f;
    for(int k=0;k<4;k++){
        float t=traceWater(f,o,d,t0,far,steps);
        if(t<0.f)return t;
        float s=hullmath::at(h,r+d*t);
        if(s>.02f)return t;
        // Between the two faces of a plank: real only for a ray from outside.
        if(s>-.10f&&!within&&hullmath::at(h,r+d*fmaxf(t0,t-.15f))>=s)return t;
        for(int j=0;j<40&&s<=.02f;j++){t+=fmaxf(.10f,-s*.9f);s=hullmath::at(h,r+d*t);}
        t0=t+.02f;
        if(t0>far)return -1.f;
    }
    return -1.f;
}
DEV float3 openNormal(unsigned u){
    float x=float(short(u&65535u))/32767.f,y=float(short(u>>16))/32767.f,z=1.f-fabsf(x)-fabsf(y);
    if(z<0.f){float q=(1.f-fabsf(y))*(x<0?-1.f:1.f);y=(1.f-fabsf(x))*(y<0?-1.f:1.f);x=q;}
    return unit(make_float3(x,z,y));
}
DEV float4 readImage(const uchar4* a,int size,int level,float u,float v){
    int n=size>>level;
    u=(u-floorf(u))*n-.5f;v=(v-floorf(v))*n-.5f;
    for(int k=0,w=size;k<level;k++,w>>=1)a+=size_t(w)*w;
    int i=int(floorf(u)),j=int(floorf(v));
    u-=i;v-=j;
    int i0=i&(n-1),i1=(i+1)&(n-1),j0=(j&(n-1))*n,j1=((j+1)&(n-1))*n;
    uchar4 A=a[i0+j0],B=a[i1+j0],C=a[i0+j1],D=a[i1+j1];
    auto mixed=[&](float p,float q,float r,float s){return mixf(mixf(p,q,u),mixf(r,s,u),v)*(1.f/255.f);};
    return make_float4(mixed(A.x,B.x,C.x,D.x),mixed(A.y,B.y,C.y,D.y),mixed(A.z,B.z,C.z,D.z),mixed(A.w,B.w,C.w,D.w));
}
DEV float3 linearise(float4 c){
    auto g=[](float x){return x*(x*(x*.305306011f+.682171111f)+.012522878f);};
    return make_float3(g(c.x),g(c.y),g(c.z));
}
// Old hemp: three strands laid around each other.
DEV Skin skinLine(const Mooring& c,const Hit& h,float3 p,float3 d,float width){
    const Rope& l=c.line[h.id&1u];
    const float3 mid=along(l,h.u),e=unit(along(l,h.u+.01f)-along(l,h.u-.01f)),x=l.b-l.a;
    float3 n=p-mid;n=unit(n-e*dot3(n,e));
    Skin k;
    k.p=p;k.width=width;k.foam=0.f;k.tone=1.f;k.lens=1.f;k.varX=k.varZ=1e-4f;k.solid=SceneMeshes+1;
    k.open=.85f;k.metal=0.f;k.glow=0.f;k.rough=.85f;
    const float3 u=unit(make_float3(e.z,0.f,-e.x)),v=make_float3(e.y*u.z-e.z*u.y,e.z*u.x-e.x*u.z,e.x*u.y-e.y*u.x);
    const float turn=3.f*atan2f(dot3(n,v),dot3(n,u))+h.u*sqrtf(dot3(x,x))*17.f,near=__saturatef(2.f-width*60.f);
    k.paint=make_float3(.30f,.235f,.150f)*(1.f-near*(.32f-.32f*sinf(turn)));
    k.broad=n;k.n=unit(n+e*(.55f*near*cosf(turn)));
    if(dot3(k.n,d)>-.02f)k.n=unit(k.n-d*(dot3(k.n,d)+.06f));
    return k;
}
// Lumps of random size and how they slope: x is the height (-1 to 1), y z w its slope.
DEV float4 crumbs(float3 p){
    const float bx=floorf(p.x),by=floorf(p.y),bz=floorf(p.z),x=p.x-bx,y=p.y-by,z=p.z-bz;const int i=int(bx),j=int(by),k=int(bz);
    auto h=[&](int a,int b,int c){return float(hashi(unsigned(i+a)*73856093u^unsigned(j+b)*19349663u^unsigned(k+c)*83492791u)&65535u)*(2.f/65535.f)-1.f;};
    const float u=x*x*(3.f-2.f*x),v=y*y*(3.f-2.f*y),w=z*z*(3.f-2.f*z),du=6.f*x*(1.f-x),dv=6.f*y*(1.f-y),dw=6.f*z*(1.f-z);
    const float a=h(0,0,0),b=h(1,0,0),c=h(0,1,0),d=h(1,1,0),e=h(0,0,1),f=h(1,0,1),g=h(0,1,1),l=h(1,1,1);
    const float k1=b-a,k2=c-a,k3=e-a,k4=a-b-c+d,k5=a-c-e+g,k6=a-b-e+f,k7=-a+b+c-d+e-f-g+l;
    return make_float4(a+k1*u+k2*v+k3*w+k4*u*v+k5*v*w+k6*w*u+k7*u*v*w,du*(k1+k4*v+k6*w+k7*v*w),dv*(k2+k5*w+k4*u+k7*w*u),dw*(k3+k6*u+k5*v+k7*u*v));
}
// From close by a sheet runs out of points. Four sizes of grain, from a thumb down to a grain of sand, carry on
// where it ends. Each one shows only when a pixel is small enough for it.
DEV void grit(Skin& k,int kind,float3 q,float width){
    const float much=kind==KindRock?1.f:kind==KindHewn?.8f:kind==KindPlaster?.45f:kind==KindLawn?.5f:0.f;
    if(much<=0.f||width>.07f)return;
    const float often[4]={8.f,21.f,57.f,149.f},deep[4]={.0095f,.0046f,.0019f,.00065f},tint[4]={.13f,.17f,.20f,.16f};
    const float c[4]={.80f,.36f,-.55f,.95f},s[4]={.60f,.933f,.835f,-.312f};
    float3 g=make_float3(0.f,0.f,0.f);float light=1.f;
    for(int i=0;i<4;i++){
        const float show=ramp(.62f/often[i],.22f/often[i],width)*much*(i<2&&kind!=KindRock?.35f:1.f);
        if(show<=0.f)continue;
        // Every size has its own grain direction, so that no grid shows.
        const float3 a=make_float3(c[i],0.f,s[i]),b=make_float3(s[i]*.6f,.8f,-c[i]*.6f),e=make_float3(-s[i]*.8f,.6f,c[i]*.8f);
        const float4 h=crumbs(make_float3(dot3(q,a),dot3(q,b),dot3(q,e))*often[i]);
        g=g+(a*h.y+b*h.z+e*h.w)*(show*deep[i]*often[i]);
        light*=1.f+show*tint[i]*h.x*(i==2?1.f+.8f*h.x:1.f);
    }
    k.paint=k.paint*light;k.n=unit(k.n-(g-k.broad*dot3(g,k.broad)));
}
// Rain on a solid. First the pores fill and it gets dark, then a film makes it shine. On walls the water runs
// down in threads, on flat stone it gathers in the hollows, and every drop that falls there leaves a ring.
DEV void rainOn(const Shot& s,Skin& k,const SceneMesh& m,int kind,float high,float3 p,float width,int which,bool primary){
    const Thirst w=thirstOf(kind);
    const bool land=which==1||which==2;
    // Wind drives it against one side, and what lies under a roof stays dry.
    const float3 from=unit(make_float3(-s.rain.speed.x,30.f,-s.rain.speed.z));
    const float up=k.broad.y,sky=land?ramp(.10f,.42f,k.open):.35f+.65f*k.open,hit=ramp(-.10f,.45f,dot3(k.broad,from));
    float wet=s.rain.wet*sky*mixf(.45f+.40f*s.rain.pool,1.f,hit);   // after a while spray and runoff reach the lee side as well
    if(wet<=0.f)return;
    // Patches dry out first where the stone stands proud.
    const float3 q=land?p-m.o:p;
    const float rag=noise(p.x*1.7f+p.y*.9f,p.z*1.7f-p.y*.6f);
    wet=__saturatef(wet*1.35f-.35f*(high>=0.f?high:rag)*(1.f-s.rain.wet)*2.f);
    k.paint=soaked(k.paint,w.soaks*wet);
    const float close=ramp(.09f,.02f,width);           // how much of the small things a pixel can still show
    float film=w.film*wet,rough=mixf(k.rough,mixf(.42f,.15f,w.film)+.18f*rag*(1.f-.5f*s.rain.pool),film);
    float3 n=k.n;
    if(up<.75f&&w.film>.2f){
        // Threads. side: along the wall, level.
        const float3 side=unit(make_float3(k.broad.z,0.f,-k.broad.x+1e-4f));
        const float x=dot3(q,side),steep=ramp(.75f,.35f,up)*ramp(-.45f,-.05f,up),fall=p.y+s.rain.past*(kind==KindPlaster?2.2f:5.5f);
        auto thread=[&](float x){const float bend=.55f*(noise(x*.8f,p.y*.55f)-.5f);return .62f*noise((x+bend)*2.1f+3.f,fall*.22f)+.38f*noise((x+bend)*6.3f,fall*.55f+7.f);};
        const float e=.05f,h=thread(x),run=ramp(.52f,.80f,h)*steep*wet*fminf(1.f,.35f+.65f*s.rain.amount);
        if(run>0.f){
            rough=mixf(rough,.09f,.85f*run);k.paint=soaked(k.paint,.35f*run);
            if(close>0.f)n=unit(n-side*(fminf(3.f,fmaxf(-3.f,(thread(x+e)-h)/e))*.16f*run*close));
        }
    }
    if(w.bead>0.f&&close>0.f&&primary){
        // Drops that cling to paint and iron.
        const float3 side=fabsf(up)<.9f?unit(make_float3(k.broad.z,0.f,-k.broad.x)):make_float3(1.f,0.f,0.f),along=make_float3(k.broad.y*side.z-k.broad.z*side.y,k.broad.z*side.x-k.broad.x*side.z,k.broad.x*side.y-k.broad.y*side.x);
        const float a=dot3(q,side)*9.f,b=dot3(q,along)*9.f;const int i=int(floorf(a)),j=int(floorf(b));
        const unsigned h=hashi(unsigned(i)*73856093u^unsigned(j)*19349663u);
        if(float(h&255u)*(1.f/255.f)<.75f*wet*w.bead){
            const float r=.13f+.27f*float(h>>8&255u)*(1.f/255.f),x=a-i-.5f-(.5f-r)*(float(h>>16&255u)*(1.f/128.f)-1.f),y=b-j-.5f-(.5f-r)*(float(h>>24)*(1.f/128.f)-1.f),d2=(x*x+y*y)/(r*r);
            if(d2<1.f){const float c=close*ramp(.03f,.008f,width);n=unit(n+(side*x+along*y)*(c*.9f/r));rough=mixf(rough,.06f,c);}
        }
    }
    if(up>.55f){
        // Standing water: it fills the lowest spots first and its surface is level.
        const float low=high>=0.f?high:.35f+.45f*noise(p.x*.9f+4.f,p.z*.9f)+.30f*(rag-.5f)*1.4f;
        const float level=s.rain.pool*wet*(.24f+.33f*w.holds)+.10f*(noise(p.x*.55f,p.z*.55f+9.f)-.5f),pool=w.holds*ramp(-.02f,.055f,level-low-(1.f-up)*2.6f);
        const float sheen=mixf(.35f,1.f,pool)*film;
        n=unit(mix(n,k.broad,.30f*film));
        if(pool>0.f){
            n=unit(mix(n,make_float3(0.f,1.f,0.f),.94f*pool));rough=mixf(rough,.045f,pool);
            k.paint=mix(k.paint,k.paint*make_float3(.62f,.66f,.62f),pool);
        }
        if(s.rain.amount>0.f&&width<.045f&&kind!=KindMan&&kind!=KindLawn){
            // Rings in standing water, and a short dimple in the thin film on the stone between.
            float lost;const float sx=land?1.25f:1.5f;
            const float2 g=land?rainRings(s.rain,p.x*sx,p.z*sx,width*sx,lost):rainRings(s.rain,dot3(p-m.o,m.ax)*sx+40.f,dot3(p-m.o,m.az)*sx+40.f,width*sx,lost);
            n=unit(n-(land?make_float3(g.x,0.f,g.y):m.ax*g.x+m.az*g.y)*(1.15f*sheen));
        }
    }
    k.rough=rough;k.n=n;
}
// What a solid looks like where a ray met it. width is the size of a pixel there.
template<class Waters> DEV Skin skinSolid(const Waters& f,const Shot& s,const Scene& c,const Hit& h,float3 p,float3 d,float width,bool primary){
    const int which=hitMesh(h),i=int(h.id&0xfffffffu);
    if(which==SceneMeshes)return skinLine(c.lines,h,p,d,width);
    const SceneMesh& m=c.m[which];
    const MeshTri& t=m.tri[i];const MeshCorner& e=m.corner[i];const MeshMaterial& a=m.mat[t.mat];
    int kind=a.kind;float high=-1.f;                 // high: how far a spot stands out of its stone, if its sheet knows
    Skin k;
    k.p=p;k.width=width;k.foam=0.f;k.tone=1.f;k.lens=1.f;k.varX=k.varZ=1e-4f;k.solid=which+1;
    k.open=(e.open[0]*(1.f-h.u-h.v)+e.open[1]*h.u+e.open[2]*h.v)*(1.f/255.f);
    k.paint=make_float3(a.color[0],a.color[1],a.color[2]);k.rough=a.rough;k.metal=a.metal;k.glow=a.glow;
    const float w=1.f-h.u-h.v;
    float3 n=unit(openNormal(e.n[0])*w+openNormal(e.n[1])*h.u+openNormal(e.n[2])*h.v),face=n;
    if(a.image>=0){
        const int g=a.image,size=m.size[g];
        float u=e.uv[0]*w+e.uv[2]*h.u+e.uv[4]*h.v,v=e.uv[1]*w+e.uv[3]*h.u+e.uv[5]*h.v;
        float u1=e.uv[2]-e.uv[0],v1=e.uv[3]-e.uv[1],u2=e.uv[4]-e.uv[0],v2=e.uv[5]-e.uv[1],det=u1*v2-u2*v1;
        float3 x=make_float3(t.e1.y*t.e2.z-t.e1.z*t.e2.y,t.e1.z*t.e2.x-t.e1.x*t.e2.z,t.e1.x*t.e2.y-t.e1.y*t.e2.x);
        float dense=size*sqrtf(fabsf(det)/fmaxf(1e-9f,sqrtf(dot3(x,x)))),lod=log2f(fmaxf(1.f,width*dense));
        int last=0;for(int q=size;q>1;q>>=1)last++;
        lod=fminf(lod,last-.001f);int L=int(lod);float mixL=lod-L;
        float4 P=readImage(m.paint[g],size,L,u,v),R=readImage(m.relief[g],size,L,u,v);
        if(primary&&mixL>.02f){P=lerp4(P,readImage(m.paint[g],size,L+1,u,v),mixL);R=lerp4(R,readImage(m.relief[g],size,L+1,u,v),mixL);}
        k.paint=k.paint*linearise(P);
        // The film look washes colours out. Give the boat its painted green back.
        if(aboard(which+1)&&which!=Man&&R.z<.5f){float g0=dot3(k.paint,make_float3(.21f,.72f,.07f));k.paint=make_float3(fmaxf(0.f,g0+(k.paint.x-g0)*1.55f),fmaxf(0.f,g0+(k.paint.y-g0)*1.55f),fmaxf(0.f,g0+(k.paint.z-g0)*1.55f))*.88f;}
        k.rough=a.rough*P.w;k.metal=a.metal*R.z;
        if(kind==KindHewn)high=R.w;
        // Posts, rope and rings share the lawn's sheet with the flagstones, and the boat has iron fittings.
        if(kind==KindLawn&&v<.2560f&&v>.0145f)kind=R.z>.02f?KindLantern:KindHewn;
        if(kind==KindWood&&R.z>.5f)kind=KindLantern;
        // On his sheet: his face and hands, and his boots.
        if(kind==KindMan){if((u>.5f&&v<.5f)||(u>.5f&&u<.75f&&v>.75f))kind=KindOther;else if(u>.25f&&u<.5f&&v>.5f&&v<.75f)kind=KindSlate;}
        if(fabsf(det)>1e-12f){
            float q=1.f/det;
            float3 tu=unit(make_float3((t.e1.x*v2-t.e2.x*v1)*q,(t.e1.y*v2-t.e2.y*v1)*q,(t.e1.z*v2-t.e2.z*v1)*q));
            float3 tv=unit(make_float3((t.e2.x*u1-t.e1.x*u2)*q,(t.e2.y*u1-t.e1.y*u2)*q,(t.e2.z*u1-t.e1.z*u2)*q));
            // glTF counts V downwards while the green channel points up.
            float nx=R.x*2.f-1.f,ny=1.f-R.y*2.f;
            n=unit(n*sqrtf(fmaxf(.05f,1.f-nx*nx-ny*ny))+tu*nx+tv*ny);
        }
    }
    auto out=[&](float3 q){return unit(m.ax*q.x+m.ay*q.y+m.az*q.z);};
    n=out(n);face=out(face);
    if(which==Man){
        // Stretched cloth and bent fingers turn away from the normals they brought
        // along. The triangle itself knows better which way it looks now.
        float3 g=make_float3(t.e1.y*t.e2.z-t.e1.z*t.e2.y,t.e1.z*t.e2.x-t.e1.x*t.e2.z,t.e1.x*t.e2.y-t.e1.y*t.e2.x);
        g=dot3(g,g)>1e-24f?out(g):d*-1.f;
        if(dot3(g,d)>0.f){g=g*-1.f;face=face*-1.f;n=n*-1.f;}
        const float off=.5f-dot3(face,g);
        if(off>0.f){face=unit(face+g*(1.6f*off));n=unit(n+g*(1.6f*off));}
        const float away=dot3(face,d);
        if(away>-.02f)face=unit(face-d*(away+.04f));
    }
    if(dot3(face,d)>0.f){face=face*-1.f;n=n*-1.f;}
    if(dot3(n,d)>-.02f)n=unit(n-d*(dot3(n,d)+.06f));
    k.broad=face;k.n=n;
    if(primary&&(which==1||which==2)){grit(k,kind,p-m.o,width);n=k.n;if(dot3(n,d)>-.02f)n=unit(n-d*(dot3(n,d)+.06f));k.n=n;}
    // Spray and passing waves keep everything near the waterline dark and shiny.
    if(k.glow==0.f){
        const bool ours=aboard(which+1);
        float level=ours?seaLevel(f,p.x,p.z,1.f):SeaDepth,u=0.f,v=0.f;
        bool surf=false;
        if constexpr(Rolling<Waters>)surf=which==2&&f.surf.map&&ashore(f.surf,p.x+face.x*1.2f,p.z+face.z*1.2f,u,v);
        float wet=surf?0.f:ramp(ours?1.5f:4.2f+3.f*s.storm,ours?-.2f:1.2f,p.y-level+noise(p.x*.5f+p.z*.35f,p.y*.4f+p.z*.3f)*(ours?.8f:2.f));
        if(surf){
            // Below the old waterline the model has plain sides. Deep troughs lay them bare,
            // so weed and shells grow over them.
            const float bare=ramp(SeaDepth+1.2f,SeaDepth-1.8f,p.y+2.6f*(noise(p.x*.42f+3.f,p.z*.42f+p.y*.30f)-.5f)+1.2f*(noise(p.x*1.6f,p.z*1.6f+p.y*1.1f)-.5f));
            if(bare>0.f){
                auto rag=[&](float3 q){return noise(q.x*1.3f+q.y*.9f,q.z*1.3f-q.y*.7f)+.55f*noise(q.x*3.4f-q.y*2.6f+9.f,q.z*3.4f+q.y*2.1f)+.3f*noise(q.x*8.f+q.y*6.f,q.z*8.f-q.y*5.f);};
                const float e=.12f,h=rag(p);
                const float3 up=make_float3(rag(p+make_float3(e,0,0))-h,rag(p+make_float3(0,e,0))-h,rag(p+make_float3(0,0,e))-h)*(.55f/e);
                n=unit(n-(up-face*dot3(up,face))*(.55f*bare));if(dot3(n,d)>-.02f)n=unit(n-d*(dot3(n,d)+.06f));k.n=n;
                const float w=__saturatef(h*.54f);
                k.paint=mix(k.paint,mix(make_float3(.030f,.034f,.022f),make_float3(.110f,.105f,.080f),w*w),.88f*bare);k.rough=mixf(k.rough,.55f,.6f*bare);
            }
            // As high as the last waves reached. What they threw up runs down again in white threads.
            const float2 a=f.surf.wet[int(u)+ShoreN*int(v)];
            // Seen from the side it faces, like paper wrapped round the rock.
            const float lx=(p.x-f.surf.o.x)*f.surf.ax.x+(p.z-f.surf.o.z)*f.surf.ax.z,lz=(p.x-f.surf.o.x)*f.surf.az.x+(p.z-f.surf.o.z)*f.surf.az.z;
            const float nx=fabsf(face.x*f.surf.ax.x+face.z*f.surf.ax.z),nz=fabsf(face.x*f.surf.az.x+face.z*f.surf.az.z),q=nx*nx*nx/(nx*nx*nx+nz*nz*nz+1e-4f);
            auto wrapped=[&](float a,float y){return mixf(noise(lx*a,y),noise(lz*a+19.f,y),q);};
            const float ragged=wrapped(.55f,p.y*.35f+7.f)*2.2f+wrapped(2.3f,p.y*.9f)*.8f;
            wet=ramp(a.x+.8f,a.x-1.2f,p.y+ragged-1.2f);
            const float steep=1.f-.75f*__saturatef(face.y),fall=p.y+s.time*11.f*steep,far=__saturatef(1.6f-width*7.f);
            const float thread=.5f+.70f*(wrapped(1.5f,fall*.055f)-.5f)+far*(.60f*(wrapped(4.1f,fall*.10f)-.5f)+.35f*(wrapped(9.f,fall*.24f)-.5f));
            const float film=a.y*wet*ramp(.50f-.24f*a.y,1.04f-.14f*a.y,thread)*ramp(-.5f,3.5f,a.x-p.y);
            k.paint=mix(k.paint*(1.f-.45f*wet),make_float3(.66f,.70f,.71f),.34f*film);k.rough=mixf(mixf(k.rough,k.rough*.28f+.05f,wet),.5f,film);
        }else{
        k.paint=k.paint*(1.f-.42f*wet);k.rough=mixf(k.rough,k.rough*.35f+.05f,wet);}
    }
    if(s.rain.wet>0.f&&k.glow==0.f)rainOn(s,k,m,kind,high,p,width,which,primary);
    k.rough=fminf(1.f,fmaxf(.05f,k.rough));
    return k;
}
DEV float3 glowOf(const Shot& s,const Skin& k,float3 d){return s.m.lamp*1.6f+k.paint*softSky(s,make_float3(d.x,fabsf(d.y)+.2f,d.z))*.45f;}
DEV float schlick(float c,float rough){float q=1.f-__saturatef(c),q2=q*q;return .04f+.96f*q2*q2*q*(1.f-rough)*(1.f-rough);}
// Highlight of the moon on wet or worn wood.
DEV float gloss(const Skin& k,float3 d,float3 l){
    const float3 h=unit(l-d);
    const float a=fmaxf(.02f,k.rough*k.rough),a2=a*a,c=__saturatef(dot3(k.n,h)),q=c*c*(a2-1.f)+1.f;
    return .027f*schlick(__saturatef(-dot3(d,h)),k.rough)*fminf(60.f,a2/(3.14159f*q*q));
}
// Plain daylight on a solid, without tracing.
DEV float3 shadeSolid(const Shot& s,const Skin& k,float3 d){
    const float up=.10f+.90f*k.open;
    if(k.glow>0.f)return glowOf(s,k,d);
    float3 light=ambient(s)*((.40f+.60f*(.5f+.5f*k.n.y))*up);
    if(s.m.lamp.x>0.f){float3 l=unit(s.lampAt-k.p);light=light+s.m.lamp*(.034f*__saturatef(dot3(k.n,l))*lampFlash(s,l)*up*(aboard(k.solid)?1.f:.0f));}
    if(s.moon.x>0.f)light=light+moonLight(s)*(.034f*__saturatef(dot3(k.n,s.moonDir))*up);
    float c=-dot3(k.n,d);float3 r=d+k.n*(2.f*c);r.y=fabsf(r.y);
    float F=schlick(c,k.rough);
    float3 mirror=softSky(s,r)*(up*mixf(1.f,.55f,k.rough));
    return k.paint*light*(1.f-k.metal)*(1.f-F)+mirror*(k.paint*k.metal+make_float3(F,F,F)*(1.f-k.metal));
}
// How open each corner of a model is to its surroundings. Done once, on loading.
__global__ void openCorners(Scene c,int which,int mask,MeshCorner* out,int from,int to,int rays){
    int i=from*3+blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=to*3)return;
    const MeshTri& t=c.m[which].tri[i/3];
    const int k=i%3;
    float3 p=k==0?t.a:k==1?t.a+t.e1:t.a+t.e2,n=openNormal(out[i/3].n[k]);
    float3 g=unit(make_float3(t.e1.y*t.e2.z-t.e1.z*t.e2.y,t.e1.z*t.e2.x-t.e1.x*t.e2.z,t.e1.x*t.e2.y-t.e1.y*t.e2.x));
    if(dot3(g,n)<0.f)g=g*-1.f;
    p=p+(t.a+(t.e1+t.e2)*.33333f-p)*.04f+g*.03f;         // step off the edge
    float3 b=fabsf(n.y)<.9f?make_float3(0.f,1.f,0.f):make_float3(1.f,0.f,0.f);
    float3 u=unit(make_float3(b.y*n.z-b.z*n.y,b.z*n.x-b.x*n.z,b.x*n.y-b.y*n.x)),v=make_float3(n.y*u.z-n.z*u.y,n.z*u.x-n.x*u.z,n.x*u.y-n.y*u.x);
    const float reach=which==0?12.f:which<3?34.f:which==Man?5.f:3.f;
    float sum=0.f,count=0.f;
    for(int q=0;q<rays;q++){
        float a=q*2.3999632f,r=(q+.5f)/rays,m=sqrtf(r);
        float3 d=unit(u*(m*cosf(a))+v*(m*sinf(a))+n*sqrtf(1.f-r));
        Hit h=noHit(reach);
        traceScene<false>(c,p,d,.01f,h,mask);
        if(which==Man&&hitMesh(h)==Man){
            // Seen from behind: this spot is stuck in a sleeve or a finger right now. It won't be for long.
            const MeshTri& o=c.m[Man].tri[h.id&0xfffffffu];
            if(dot3(make_float3(o.e1.y*o.e2.z-o.e1.z*o.e2.y,o.e1.z*o.e2.x-o.e1.x*o.e2.z,o.e1.x*o.e2.y-o.e1.y*o.e2.x),d)>0.f)continue;
        }
        sum+=h.id?.5f*h.t/reach:1.f;count+=1.f;
    }
    out[i/3].open[k]=(unsigned char)__float2int_rn(255.f*fmaxf(which==Man?.25f:0.f,count<.15f*rays?.55f:sum/count));
}
// Where this spot of a solid was one picture ago.
DEV float3 wasAt(const Scene& c,const Hit& h,float3 p){
    const int which=hitMesh(h);
    if(which!=0&&which<3)return p;                   // sky, water and land stand still here
    if(which==SceneMeshes){
        const Rope& l=c.lines.line[h.id&1u];
        return p+(l.a0-l.a)*(1.f-h.u)+(l.b0-l.b)*h.u-make_float3(0.f,4.f*(l.sag0-l.sag)*h.u*(1.f-h.u),0.f);
    }
    const SceneMesh& m=c.m[which];
    float3 r=p-m.o;
    r=make_float3(dot3(r,m.ax),dot3(r,m.ay),dot3(r,m.az));
    if(m.was){
        const unsigned i=h.id&0xfffffffu;const MeshTri& t=m.tri[i];const unsigned* q=m.index+3*size_t(i);
        const float4 a=m.was[q[0]],b=m.was[q[1]],g=m.was[q[2]];const float w=1.f-h.u-h.v;
        r=r+make_float3(a.x*w+b.x*h.u+g.x*h.v,a.y*w+b.y*h.u+g.y*h.v,a.z*w+b.z*h.u+g.z*h.v)-(t.a+t.e1*h.u+t.e2*h.v);
    }
    return m.o0+m.ax0*r.x+m.ay0*r.y+m.az0*r.z;
}
// The old man. His skin follows his bones, then the tree of boxes around him
// closes up again from the leaves to the root. Its layout never changes.
struct Skeleton {float m[49*12];float second;};      // second: how much of the model's second shape shows
DEV unsigned foldNormal(float3 v){
    const float l=fabsf(v.x)+fabsf(v.y)+fabsf(v.z);
    if(!(l>0.f))return 0u;
    float x=v.x/l,y=v.z/l;
    if(v.y<0.f){float q=(1.f-fabsf(y))*(x<0?-1.f:1.f);y=(1.f-fabsf(x))*(y<0?-1.f:1.f);x=q;}
    return (unsigned(__float2int_rn(x*32767.f))&65535u)|((unsigned(__float2int_rn(y*32767.f))&65535u)<<16);
}
__global__ void bendSkin(Skeleton b,const MeshSkin* skin,float4* at,unsigned* normal,int count){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count)return;
    const MeshSkin v=skin[i];
    float m[12];
    for(int j=0;j<12;j++)m[j]=0.f;
    for(int k=0;k<4;k++)if(v.weight[k]){const float w=v.weight[k]*(1.f/255.f);const int o=12*v.bone[k];for(int j=0;j<12;j++)m[j]+=b.m[o+j]*w;}
    const float3 p=mix(v.p,v.q,b.second),n=unit(mix(openNormal(v.n),openNormal(v.m),b.second));
    at[i]=make_float4(m[0]*p.x+m[1]*p.y+m[2]*p.z+m[3],m[4]*p.x+m[5]*p.y+m[6]*p.z+m[7],m[8]*p.x+m[9]*p.y+m[10]*p.z+m[11],0.f);
    normal[i]=foldNormal(make_float3(m[0]*n.x+m[1]*n.y+m[2]*n.z,m[4]*n.x+m[5]*n.y+m[6]*n.z,m[8]*n.x+m[9]*n.y+m[10]*n.z));
}
__global__ void bendTriangles(const unsigned* index,const float4* at,const unsigned* normal,MeshTri* tri,MeshCorner* corner,int count){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count)return;
    const unsigned a=index[3*i],b=index[3*i+1],c=index[3*i+2];
    const float4 A=at[a],B=at[b],C=at[c];
    MeshTri& t=tri[i];
    t.a=make_float3(A.x,A.y,A.z);t.e1=make_float3(B.x-A.x,B.y-A.y,B.z-A.z);t.e2=make_float3(C.x-A.x,C.y-A.y,C.z-A.z);
    corner[i].n[0]=normal[a];corner[i].n[1]=normal[b];corner[i].n[2]=normal[c];
}
__global__ void closeBoxes(const int* order,int count,const MeshTri* tri,MeshNode* node){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count)return;
    MeshNode& n=node[order[i]];
    float3 lo=make_float3(1e30f,1e30f,1e30f),hi=make_float3(-1e30f,-1e30f,-1e30f);
    auto take=[&](float x0,float y0,float z0,float x1,float y1,float z1){
        lo=make_float3(fminf(lo.x,x0),fminf(lo.y,y0),fminf(lo.z,z0));hi=make_float3(fmaxf(hi.x,x1),fmaxf(hi.y,y1),fmaxf(hi.z,z1));};
    if(n.count)for(int k=n.left;k<n.left+n.count;k++){
        const MeshTri t=tri[k];
        const float3 b=t.a+t.e1,c=t.a+t.e2;
        take(t.a.x,t.a.y,t.a.z,t.a.x,t.a.y,t.a.z);take(b.x,b.y,b.z,b.x,b.y,b.z);take(c.x,c.y,c.z,c.x,c.y,c.z);
    }else for(int k=0;k<2;k++){const MeshNode q=node[n.left+k];take(q.lo[0],q.lo[1],q.lo[2],q.hi[0],q.hi[1],q.hi[2]);}
    n.lo[0]=lo.x;n.lo[1]=lo.y;n.lo[2]=lo.z;n.hi[0]=hi.x;n.hi[1]=hi.y;n.hi[2]=hi.z;
}
