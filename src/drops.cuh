// Rain in the air. Drops are drawn after DLSS at full size, because Ray
// Reconstruction takes thin fast streaks for noise. Each is a line as long as it
// moves during one exposure, soft when it is close to the lens, and hidden by
// whatever stands in front of it.
struct Veil {                                         // the finished size, and what was drawn before it
    unsigned *cover,*lit;                             // how much drops hide, and how much lamp light they carry
    const float4* image;int iw,ih;                    // distances at the size the scene was drawn
};
constexpr float DropScale=4096.f;
DEV float behind(const Veil& v,const Shot& s,float x,float y){
    const int i=min(v.iw-1,max(0,int(x*v.iw/s.w))),j=min(v.ih-1,max(0,int(y*v.ih/s.h)));
    return v.image[i+j*v.iw].w;
}
DEV bool onScreen(const Shot& s,float3 a,float& x,float& y,float& z){
    z=dot3(a,s.fwd);
    if(z<.35f)return false;
    const float q=s.focus/z;x=.5f*s.w+dot3(a,s.right)*q;y=.5f*s.h-dot3(a,s.up)*q;
    return true;
}
// A line from a to b, places relative to the eye. thick: width in units.
DEV void drawLine(const Shot& s,const Veil& v,float3 a,float3 b,float thick,float alpha,float lamp,int piece=0,int pieces=1){
    float x0,y0,z0,x1,y1,z1;
    if(!onScreen(s,a,x0,y0,z0)||!onScreen(s,b,x1,y1,z1))return;
    const float z=.5f*(z0+z1),sharp=thick*s.focus/z;
    // The lens is focused on the boat. Drops right in front of it are soft.
    const float blur=.020f*s.focus*fmaxf(0.f,1.f/z-1.f/22.f),wide=fmaxf(1.f,sqrtf(sharp*sharp+blur*blur)),r=fminf(16.f,.5f*wide);
    alpha*=fminf(1.f,sharp/(2.f*r));
    float dx=x1-x0,dy=y1-y0;
    const float len=sqrtf(dx*dx+dy*dy);
    if(fmaxf(x0,x1)<-r||fmaxf(y0,y1)<-r||fminf(x0,x1)>s.w+r||fminf(y0,y1)>s.h+r)return;
    // One step per pixel along the longer side, and only where the line crosses the picture.
    const int n=1+int(fminf(60000.f,fmaxf(fabsf(dx),fabsf(dy))));
    const bool steep=fabsf(dy)>=fabsf(dx);
    float in=0.f,out=1.f;
    for(int e=0;e<2;e++){
        const float o=e?y0:x0,g=e?dy:dx,most=(e?s.h:s.w)+r;
        if(fabsf(g)<1e-3f)continue;
        const float a0=(-r-o)/g,a1=(most-o)/g;in=fmaxf(in,fminf(a0,a1));out=fminf(out,fmaxf(a0,a1));
    }
    if(in>=out)return;
    const int i0=int(in*n),i1=min(n,int(out*n)+1),all=i1-i0+1;
    const float stretch=len>1e-3f?len/fmaxf(fabsf(dx),fabsf(dy)):1.f,half=(r+.5f)*stretch;
    const float dist=sqrtf(dot3(a,a));
    const int last=i0+all*(piece+1)/pieces-1;
    for(int i=i0+all*piece/pieces;i<=last;i++){
        const float t=float(i)/n,cx=x0+dx*t,cy=y0+dy*t;
        const float end=n>3?fminf(1.f,fminf(t,1.f-t)*5.f+.15f):1.f;
        if(cx<-r||cy<-r||cx>s.w+r||cy>s.h+r)continue;
        if(behind(v,s,cx,cy)<dist-.06f)continue;
        const float mid=steep?cx:cy;const int line=int(steep?cy:cx);
        if(line<0||line>=(steep?s.h:s.w))continue;
        for(int k=int(floorf(mid-half));k<=int(floorf(mid+half));k++){
            if(k<0||k>=(steep?s.w:s.h))continue;
            const float off=fabsf(k+.5f-mid)/stretch,w=r>1.5f?ramp(r+.5f,r*.25f,off):__saturatef(r+.5f-off);
            const unsigned u=__float2uint_rn(alpha*end*w*DropScale);
            if(!u)continue;
            const int id=steep?k+line*s.w:line+k*s.w;
            atomicAdd(v.cover+id,u);
            if(lamp>0.f)atomicAdd(v.lit+id,__float2uint_rn(fminf(60.f,lamp)*u*(1.f/16.f)));
        }
    }
}
// Light of the lamp on a drop. The turning beams catch those that they cross.
DEV float lampOn(const Shot& s,float3 p,float3 d){
    if(s.m.lamp.x<=0.f)return 0.f;
    const float3 to=s.lampAt-p;const float far=sqrtf(dot3(to,to));const float3 l=to*(1.f/far);
    float beam=0.f;
    for(int k=0;k<2;k++){
        const float a=s.beam+3.14159f*k;const float3 b=make_float3(cosf(a),-.035f,sinf(a));
        const float u=-dot3(to,b);
        if(u<=0.f)continue;
        const float w=3.2f+u*.060f;
        beam+=expf(-(far*far-u*u)/(w*w))*expf(-u/420.f);
    }
    // Drops send most light onwards, so they shine when the lamp is behind them.
    const float c=__saturatef(dot3(d,l)),c4=c*c*c*c;
    return (.05f+.5f*c4+2.2f*c4*c4)*(.05f*lampFlash(s,l)+1.6f*beam);
}
// Close drops are long and wide. Several threads share each, so that none is waited for.
__global__ void rainAir(Shot s,Veil v,int layer,int count,int pieces){
    const int all=blockIdx.x*blockDim.x+threadIdx.x,id=all/pieces;
    if(id>=count)return;
    // Boxes of drops around the eye. Their sizes divide the sea tile.
    const float B=layer==0?SeaL/10.f:layer==1?SeaL*(1.f/3.f):SeaL;
    unsigned h=hashi(unsigned(id)*2654435761u+unsigned(layer)*911u);
    auto pick=[&]{h=hashi(h+0x9e3779b9u);return float(h>>8)*(1.f/16777216.f);};
    const float hx=pick(),hy=pick(),hz=pick(),size=pick(),sway=pick();
    const int k=26+int(10.f*size);                    // units per second, bigger drops fall faster
    auto part=[](float a){return a-floorf(a);};
    const float down=part(part(s.rain.time/B)*k);     // whole speeds keep this smooth when it wraps
    // Where the air around the eye came from. The box is filled there, so that
    // eddies never blow it empty.
    float3 q=s.eye,none=make_float3(0.f,0.f,0.f);
    for(int i=0;i<4;i++)q=s.eye-eddies(s.rain,q,none,none);
    float3 a=make_float3((part(hx+(s.rain.shift.x-q.x)/B)-.5f)*B,(part(hy-down-q.y/B)-.5f)*B,(part(hz+(s.rain.shift.z-q.z)/B)-.5f)*B);
    float3 speed=make_float3(s.rain.speed.x*(.88f+.24f*sway),-float(k),s.rain.speed.z*(.88f+.24f*sway));
    const float3 pace=speed;
    a=a+(q-s.eye)+eddies(s.rain,q+a,pace,speed);
    speed=speed-s.rain.ride;
    const float3 p=s.eye+a;
    const float r=sqrtf(dot3(a,a));
    if(s.rain.wild<=0.f)return;
    // Leave the inner part to the finer box, and fade where the box ends.
    float show=ramp(.5f*B,.36f*B,r)*(layer==0?ramp(1.1f,2.4f,r):layer==1?ramp(5.f,9.f,r):ramp(20.f,30.f,r));
    if(show<=0.f||dot3(a,s.fwd)<.3f)return;
    // Rain comes in sheets.
    const float sheet=sheetAt(s.air,p);show*=.38f+1.35f*sheet;
    const float thick=(.0070f+.0085f*size*size)*(layer==2?1.8f:1.f);
    const float3 d=a*(1.f/r);
    drawLine(s,v,a,a-speed*s.rain.shutter,thick,(.17f+.27f*size*size)*show,lampOn(s,p,d),all%pieces,pieces);
}
// Where drops end. Each splash follows one drop down along the wind to the first solid thing in its way, so
// it bursts on steps, planks, rails and his cap, and never under a roof. Stone and iron throw the water up,
// wood less, a puddle sends up fewer and thicker drops, and grass and wool swallow nearly all of it.
template<class S> __global__ void rainLands(Shot s,Veil v,S c,int layer,int side,int each){
    const int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=side*side*each)return;
    const float C=layer==0?.50f:.95f,life=.34f;
    const float3 mid=s.eye+s.fwd*(layer==0?.40f*side*C:.42f*side*C);
    const int cx=int(floorf(mid.x/C))-side/2+id%side,cz=int(floorf(mid.z/C))-side/2+id/side%side,q=id/(side*side);
    unsigned h=hashi(unsigned(cx)*73856093u^unsigned(cz)*19349663u^unsigned(q)*83492791u^unsigned(layer)*911u);
    const float t=s.rain.time/life+float(h>>12)*(1.f/1048576.f),slot=floorf(t),age=(t-slot)*life;
    if(age>.19f)return;                               // it is over quickly
    h=hashi(h^hashi(unsigned(int(slot))+3u));
    auto pick=[&]{h=hashi(h+0x9e3779b9u);return float(h>>8)*(1.f/16777216.f);};
    const float share=s.rain.amount>1.f?.30f+.70f*(s.rain.amount-1.f):.30f*s.rain.amount;
    if(pick()>share)return;
    // Behind the rock the wind is weak and drops fall steeper. Else the lee side would stay dry in a storm.
    const float3 way=unit(make_float3(s.rain.speed.x*.25f,-30.f,s.rain.speed.z*.25f));
    const float3 aim=make_float3((cx+pick())*C,s.eye.y-6.f,(cz+pick())*C);
    const float size=pick(),far0=70.f/fmaxf(.3f,-way.y);
    const float3 from=aim-way*far0;
    Hit hit=noHit(far0+90.f);
    if(!traceScene<false>(c,from,way,.05f,hit)||!hit.id)return;
    const int which=hitMesh(hit);
    if(which>=SceneMeshes)return;
    const float3 p=from+way*hit.t;
    if((which==1||which==2)&&p.y<SeaDepth+2.f)return;  // the sea has its own
    const float3 a=p-s.eye;const float r=sqrtf(dot3(a,a));
    if(r<1.2f||r>(layer==0?.62f:.70f)*side*C||dot3(a,s.fwd)<.4f)return;
    if(layer==1&&r<.30f*side*C*.50f)return;           // the finer ones are there already
    const SceneMesh& m=c.m[which];const MeshTri& w=m.tri[hit.id&0xfffffffu];
    float3 n=make_float3(w.e1.y*w.e2.z-w.e1.z*w.e2.y,w.e1.z*w.e2.x-w.e1.x*w.e2.z,w.e1.x*w.e2.y-w.e1.y*w.e2.x);
    n=unit(m.ax*n.x+m.ay*n.y+m.az*n.z);if(dot3(n,way)>0.f)n=n*-1.f;
    if(dot3(n,way)>-.12f)return;
    const int kind=m.mat[w.mat].kind;
    const float throws=kind==KindMan?.35f:kind==KindLawn?.12f:kind==KindWood?.75f:1.f;
    if(pick()>throws)return;
    const bool wet=n.y>.93f&&(kind==KindHewn||kind==KindRock)&&pick()<.45f*s.rain.pool;
    const float3 u=unit(fabsf(n.y)<.9f?make_float3(n.z,0.f,-n.x):make_float3(1.f,-n.x/fmaxf(.1f,n.y),0.f)),e=make_float3(n.y*u.z-n.z*u.y,n.z*u.x-n.x*u.z,n.x*u.y-n.y*u.x);
    const float show=ramp((layer==0?.62f:.70f)*side*C,(layer==0?.44f:.50f)*side*C,r),lamp=lampOn(s,p,a*(1.f/r));
    const int parts=wet?4:6+int(4.f*size);
    for(int k=0;k<parts;k++){
        const float turn=6.2831853f*(k+pick())/parts,wild=pick(),out=wet?.6f+1.6f*wild:1.2f+5.2f*wild,up=(wet?4.8f:2.2f)+5.6f*pick()*(.4f+size);
        const float3 g=(u*(cosf(turn)*out)+e*(sinf(turn)*out)+n*up)*(kind==KindMan||kind==KindWood?.75f:1.f)+make_float3(s.rain.speed.x,0.f,s.rain.speed.z)*.05f;
        auto at=[&](float b){return a+g*b-make_float3(0.f,19.6f*b*b,0.f);};
        const float3 now=at(age);
        if(dot3(now-a,n)<.01f)continue;               // it has come down again
        const float b=fmaxf(0.f,age-s.rain.shutter*(.25f+.30f*wild));
        drawLine(s,v,now,at(b),(wet?.0085f:.0040f)+.0060f*pick()*(.4f+size),(.50f+.25f*size)*show*ramp(.19f,.10f,age),lamp);
    }
}
// The colour behind drops, from the picture and the whole sky.
DEV float3 rained(const Shot& s,const Veil& v,int px,int py,float3 c){
    const int id=px+py*s.w;
    const unsigned cover=v.cover[id];
    if(!cover)return c;
    const float a=1.f-expf(-float(cover)*(1.f/DropScale));
    // A drop holds a small wide view of everything around it, mostly sky.
    const float3 light=(s.moon.x>0.f?moonLight(s)*.030f:make_float3(0.f,0.f,0.f))+ambient(s)*.98f+c*.22f+s.m.lamp*(float(v.lit[id])*(16.f/DropScale)*.35f/fmaxf(.02f,float(cover)*(1.f/DropScale)));
    return mix(c,make_float3(fmaxf(c.x*.96f,light.x),fmaxf(c.y*.96f,light.y),fmaxf(c.z*.96f,light.z)),.92f*a);
}
// Water on the lens: large, soft, and glowing with the light behind it.
DEV float3 throughLens(const Shot& s,const float4* image,int px,int py,float3 c){
    const float x=(px+.5f)/s.w,y=(py+.5f)/s.w,tall=float(s.h)/s.w;
    const int count=s.rain.amount>0.f?int(4.f+7.f*s.rain.amount):0;
    for(int k=0;k<count;k++){
        const unsigned h0=hashi(unsigned(k)*6151u+77u);
        const float life=2.6f+3.4f*float(h0>>22)*(1.f/1023.f),t=s.rain.time/life+float(h0&1023u)*(1.f/1023.f),slot=floorf(t),age=t-slot;
        const unsigned h=hashi(h0^hashi(unsigned(int(slot))+11u));
        if(float(h&255u)*(1.f/255.f)>.35f+.30f*s.rain.amount)continue;
        const float big=float(h>>8&255u)*(1.f/255.f),R=.010f+.034f*big*big;
        float cx=float(h>>16&255u)*(1.f/255.f),cy=float(h>>24)*(1.f/255.f)*tall;
        cy+=R*2.5f*age*age*(h&256u?1.f:.15f);             // some run down
        cx+=R*age*age*3.f*dot3(s.rain.speed,s.right)*(1.f/45.f);   // the wind pushes them
        const float dx=(x-cx)/R,dy=(y-cy)/(R*1.12f),q=sqrtf(dx*dx+dy*dy)*(1.f+.07f*sinf(2.f*atan2f(dy,dx)+float(h&63u))+.04f*sinf(5.f*atan2f(dy,dx)+float(h>>6&63u)));
        if(q>=1.f)continue;
        const float disc=ramp(1.f,.22f,q)*fminf(1.f,age*12.f)*ramp(1.f,.55f,age);
        // Out of focus and upside down.
        float3 sum=make_float3(0.f,0.f,0.f);
        const float3 most=ambient(s)*2.6f+make_float3(.02f,.02f,.02f);   // the lamp glows in a drop, it does not repeat
        for(int i=0;i<12;i++){
            const float g=2.3999632f*i,e=R*2.1f*sqrtf(i*(1.f/12.f));
            const int u=min(s.w-1,max(0,int((cx-dx*R*1.6f+cosf(g)*e)*s.w))),w=min(s.h-1,max(0,int((cy-dy*R*2.2f+sinf(g)*e)*s.w)));
            const float3 q3=untone(rgb(image[u+w*s.w]));
            sum=sum+make_float3(fminf(q3.x,most.x),fminf(q3.y,most.y),fminf(q3.z,most.z));
        }
        sum=sum*(1.15f/12.f);
        c=mix(c,make_float3(fmaxf(sum.x,c.x),fmaxf(sum.y,c.y),fmaxf(sum.z,c.z)),.80f*disc);
    }
    return c;
}
