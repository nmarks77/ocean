#include "mesh.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <stdexcept>
namespace {
struct Json {
    enum Kind{Null,Number,String,Array,Object}kind=Null;
    double n=0;std::string s;std::vector<Json> a;std::map<std::string,Json> o;
    const Json& operator[](const char* k)const{static const Json none;auto i=o.find(k);return i==o.end()?none:i->second;}
    const Json& operator[](size_t i)const{static const Json none;return i<a.size()?a[i]:none;}
    bool has(const char* k)const{return o.count(k)!=0;}
    explicit operator bool()const{return kind!=Null;}
    double num(double d=0)const{return kind==Number?n:d;}
    int idx()const{return kind==Number?int(n):-1;}
};
struct Reader {
    const char *p,*e;
    [[noreturn]] void bad(){throw std::runtime_error("The model file has damaged JSON.");}
    void space(){while(p<e&&(*p==' '||*p=='\n'||*p=='\r'||*p=='\t'))++p;}
    std::string text(){
        std::string r;++p;
        while(p<e&&*p!='"'){if(*p=='\\'&&p+1<e){++p;if(*p=='u'){p+=std::min<ptrdiff_t>(4,e-p-1);r+='?';}else r+=*p;}else r+=*p;++p;}
        if(p>=e)bad();++p;return r;
    }
    Json value(int depth=0){
        if(depth>64)bad();
        space();if(p>=e)bad();
        Json j;
        if(*p=='{'){j.kind=Json::Object;++p;space();while(p<e&&*p!='}'){space();if(p>=e||*p!='"')bad();auto k=text();space();if(p>=e||*p!=':')bad();++p;j.o[k]=value(depth+1);space();if(p<e&&*p==',')++p;space();}if(p>=e)bad();++p;}
        else if(*p=='['){j.kind=Json::Array;++p;space();while(p<e&&*p!=']'){j.a.push_back(value(depth+1));space();if(p<e&&*p==',')++p;space();}if(p>=e)bad();++p;}
        else if(*p=='"'){j.kind=Json::String;j.s=text();}
        else if(*p=='t'||*p=='f'||*p=='n'){j.kind=*p=='n'?Json::Null:Json::Number;j.n=*p=='t';while(p<e&&*p>='a'&&*p<='z')++p;}
        else{std::string t;while(p<e&&std::strchr("+-.0123456789eE",*p))t+=*p++;if(t.empty())bad();j.kind=Json::Number;j.n=std::strtod(t.c_str(),nullptr);}
        return j;
    }
};
struct M4 {double m[12]={1,0,0,0,0,1,0,0,0,0,1,0};     // rows
    float3 point(float3 p)const{return make_float3(float(m[0]*p.x+m[1]*p.y+m[2]*p.z+m[3]),float(m[4]*p.x+m[5]*p.y+m[6]*p.z+m[7]),float(m[8]*p.x+m[9]*p.y+m[10]*p.z+m[11]));}
    float3 vec(float3 p)const{return make_float3(float(m[0]*p.x+m[1]*p.y+m[2]*p.z),float(m[4]*p.x+m[5]*p.y+m[6]*p.z),float(m[8]*p.x+m[9]*p.y+m[10]*p.z));}
};
M4 mul(const M4& a,const M4& b){M4 r;for(int i=0;i<3;i++)for(int j=0;j<4;j++){double s=j==3?a.m[i*4+3]:0;for(int k=0;k<3;k++)s+=a.m[i*4+k]*b.m[k*4+j];r.m[i*4+j]=s;}return r;}
M4 local(const Json& n){
    M4 r;
    if(n.has("matrix")){for(int i=0;i<3;i++)for(int j=0;j<4;j++)r.m[i*4+j]=n["matrix"][j*4+i].num();return r;}
    double q[4]={0,0,0,1},t[3]={0,0,0},s[3]={1,1,1};
    if(n.has("rotation"))for(int i=0;i<4;i++)q[i]=n["rotation"][i].num();
    if(n.has("translation"))for(int i=0;i<3;i++)t[i]=n["translation"][i].num();
    if(n.has("scale"))for(int i=0;i<3;i++)s[i]=n["scale"][i].num();
    double x=q[0],y=q[1],z=q[2],w=q[3];
    double R[9]={1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w),2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)};
    for(int i=0;i<3;i++){for(int j=0;j<3;j++)r.m[i*4+j]=R[i*3+j]*s[j];r.m[i*4+3]=t[i];}
    return r;
}
float3 sub(float3 a,float3 b){return make_float3(a.x-b.x,a.y-b.y,a.z-b.z);}
unsigned packNormal(float3 v){
    float l=std::fabs(v.x)+std::fabs(v.y)+std::fabs(v.z);if(!(l>0))return 0;
    float x=v.x/l,y=v.z/l;
    if(v.y<0){float q=(1-std::fabs(y))*(x<0?-1.f:1.f);y=(1-std::fabs(x))*(y<0?-1.f:1.f);x=q;}
    auto c=[](float a){return unsigned(int(std::lround(std::clamp(a,-1.f,1.f)*32767.f)))&65535u;};
    return c(x)|(c(y)<<16);
}
void bendCorner(const MeshSkin& v,const float* bones,float second,float3& p,unsigned& n){
    float m[12]={};for(int k=0;k<4;k++)if(v.weight[k])for(int j=0;j<12;j++)m[j]+=bones[12*v.bone[k]+j]*v.weight[k]*(1.f/255.f);
    const unsigned N=second>.5f?v.m:v.n;const float3 P=make_float3(v.p.x+(v.q.x-v.p.x)*second,v.p.y+(v.q.y-v.p.y)*second,v.p.z+(v.q.z-v.p.z)*second);
    float x=float(short(N&65535u))/32767.f,y=float(short(N>>16))/32767.f,z=1.f-std::fabs(x)-std::fabs(y);
    if(z<0){float q=(1.f-std::fabs(y))*(x<0?-1.f:1.f);y=(1.f-std::fabs(x))*(y<0?-1.f:1.f);x=q;}
    p=make_float3(m[0]*P.x+m[1]*P.y+m[2]*P.z+m[3],m[4]*P.x+m[5]*P.y+m[6]*P.z+m[7],m[8]*P.x+m[9]*P.y+m[10]*P.z+m[11]);
    n=packNormal(make_float3(m[0]*x+m[1]*z+m[2]*y,m[4]*x+m[5]*z+m[6]*y,m[8]*x+m[9]*z+m[10]*y));
}
void mips(MeshImage& m){
    // Append smaller and smaller copies. Averages colour in linear light well enough by squaring.
    m.levels=1;size_t from=0;
    for(int n=m.size;n>1;n/=2){
        const int h=n/2;size_t to=from+size_t(n)*n;
        m.paint.resize(to+size_t(h)*h);m.relief.resize(to+size_t(h)*h);
        for(int y=0;y<h;y++)for(int x=0;x<h;x++){
            int c[4]={0,0,0,0},r[4]={0,0,0,0};
            for(int k=0;k<4;k++){
                size_t i=from+size_t(2*y+(k>>1))*n+2*x+(k&1);uchar4 a=m.paint[i],b=m.relief[i];
                c[0]+=a.x*a.x;c[1]+=a.y*a.y;c[2]+=a.z*a.z;c[3]+=a.w;r[0]+=b.x;r[1]+=b.y;r[2]+=b.z;r[3]+=b.w;
            }
            auto root=[](int v){return (unsigned char)std::lround(std::sqrt(v*.25));};
            m.paint[to+size_t(y)*h+x]=make_uchar4(root(c[0]),root(c[1]),root(c[2]),(unsigned char)(c[3]/4));
            m.relief[to+size_t(y)*h+x]=make_uchar4((unsigned char)(r[0]/4),(unsigned char)(r[1]/4),(unsigned char)(r[2]/4),(unsigned char)(r[3]/4));
        }
        from=to;m.levels++;
    }
}
struct Builder {
    MeshModel& m;
    std::vector<float3> lo,hi,mid;std::vector<int> order;
    explicit Builder(MeshModel& model):m(model){
        for(auto& t:m.tris){
            float3 a=t.a,b=make_float3(a.x+t.e1.x,a.y+t.e1.y,a.z+t.e1.z),c=make_float3(a.x+t.e2.x,a.y+t.e2.y,a.z+t.e2.z);
            float3 l=make_float3(std::min({a.x,b.x,c.x}),std::min({a.y,b.y,c.y}),std::min({a.z,b.z,c.z})),h=make_float3(std::max({a.x,b.x,c.x}),std::max({a.y,b.y,c.y}),std::max({a.z,b.z,c.z}));
            lo.push_back(l);hi.push_back(h);mid.push_back(make_float3(.5f*(l.x+h.x),.5f*(l.y+h.y),.5f*(l.z+h.z)));order.push_back(int(order.size()));
        }
        m.nodes.resize(1);split(0,0,int(order.size()),0);
        std::vector<MeshTri> t;std::vector<MeshCorner> c;t.reserve(order.size());c.reserve(order.size());
        for(int i:order){t.push_back(m.tris[i]);c.push_back(m.corners[i]);}
        m.tris.swap(t);m.corners.swap(c);
        if(m.index.size()==3*order.size()){std::vector<unsigned> q;q.reserve(m.index.size());for(int i:order)q.insert(q.end(),&m.index[3*size_t(i)],&m.index[3*size_t(i)]+3);m.index.swap(q);}
    }
    struct Box {float l[3]={1e30f,1e30f,1e30f},h[3]={-1e30f,-1e30f,-1e30f};
        void add(const float3& a,const float3& b){const float* p=&a.x;const float* q=&b.x;for(int k=0;k<3;k++){l[k]=std::min(l[k],p[k]);h[k]=std::max(h[k],q[k]);}}
        void add(const Box& b){for(int k=0;k<3;k++){l[k]=std::min(l[k],b.l[k]);h[k]=std::max(h[k],b.h[k]);}}
        float area()const{float x=h[0]-l[0],y=h[1]-l[1],z=h[2]-l[2];return x<0?0:x*y+y*z+z*x;}};
    void split(int node,int from,int to,int depth){
        Box all,cen;for(int i=from;i<to;i++){all.add(lo[order[i]],hi[order[i]]);cen.add(mid[order[i]],mid[order[i]]);}
        auto leaf=[&]{MeshNode& n=m.nodes[node];for(int k=0;k<3;k++){n.lo[k]=all.l[k];n.hi[k]=all.h[k];}n.left=from;n.count=to-from;};
        const int count=to-from;
        if(count<=2||depth>=40){leaf();return;}
        constexpr int B=16;float best=all.area()*count*1.0f;int axis=-1,cut=0;
        for(int k=0;k<3;k++){
            float w=cen.h[k]-cen.l[k];if(w<1e-6f)continue;
            Box b[B];int n[B]={};
            for(int i=from;i<to;i++){int q=std::min(B-1,int(B*((&mid[order[i]].x)[k]-cen.l[k])/w));b[q].add(lo[order[i]],hi[order[i]]);n[q]++;}
            Box R[B];int rn[B]={};Box r;int c=0;for(int i=B-1;i>0;i--){r.add(b[i]);c+=n[i];R[i]=r;rn[i]=c;}
            Box l;c=0;for(int i=1;i<B;i++){l.add(b[i-1]);c+=n[i-1];if(!c||!rn[i])continue;float cost=.8f*all.area()+l.area()*c+R[i].area()*rn[i];if(cost<best||(axis<0&&count>4)){best=cost;axis=k;cut=i;}}
        }
        if(axis<0){leaf();return;}
        float w=cen.h[axis]-cen.l[axis],base=cen.l[axis];
        int half=int(std::partition(order.begin()+from,order.begin()+to,[&](int i){return std::min(B-1,int(B*((&mid[i].x)[axis]-base)/w))<cut;})-order.begin());
        if(half==from||half==to){leaf();return;}
        int kids=int(m.nodes.size());m.nodes.resize(kids+2);
        MeshNode& n=m.nodes[node];for(int k=0;k<3;k++){n.lo[k]=all.l[k];n.hi[k]=all.h[k];}n.left=kids;n.count=0;
        split(kids,from,half,depth+1);split(kids+1,half,to,depth+1);
    }
};
}
MeshModel meshLoad(const std::wstring& path,DecodeImage decode,int maxSize){
    std::ifstream f(std::filesystem::path(path),std::ios::binary);
    const std::string name=std::filesystem::path(path).filename().string();
    if(!f)throw std::runtime_error("Missing model file "+name);
    std::vector<char> all((std::istreambuf_iterator<char>(f)),std::istreambuf_iterator<char>());
    auto u32=[&](size_t i){uint32_t v=0;if(i+4<=all.size())std::memcpy(&v,all.data()+i,4);return v;};
    if(all.size()<28||u32(0)!=0x46546C67u)throw std::runtime_error(name+" is not a .glb model.");
    const size_t jn=u32(12);if(20+jn+8>all.size())throw std::runtime_error(name+" is cut short.");
    Reader rd{all.data()+20,all.data()+20+jn};const Json g=rd.value();
    const size_t bin=20+jn+8,binSize=all.size()-bin;
    struct Span{const uint8_t* p;size_t n;int stride;};
    auto view=[&](int i,size_t offset)->Span{
        const Json& v=g["bufferViews"][size_t(i)];size_t o=size_t(v["byteOffset"].num())+offset,n=size_t(v["byteLength"].num());
        if(i<0||!v||o>binSize||n<offset||size_t(v["byteOffset"].num())+n>binSize)throw std::runtime_error(name+" points outside its data.");
        return {reinterpret_cast<const uint8_t*>(all.data()+bin+o),n-offset,v["byteStride"].idx()};
    };
    MeshModel m;
    std::vector<int> imageOf;     // material -> texture set
    auto source=[&](const Json& t){return t.has("index")?g["textures"][size_t(t["index"].idx())]["source"].idx():-1;};
    std::map<int,int> sets;
    for(const Json& q:g["materials"].a){
        const Json& p=q["pbrMetallicRoughness"];MeshMaterial a{};
        for(int k=0;k<3;k++)a.color[k]=float(p.has("baseColorFactor")?p["baseColorFactor"][size_t(k)].num(1):1);
        a.rough=float(p["roughnessFactor"].num(1));a.metal=float(p["metallicFactor"].num(1));a.image=-1;
        const bool clear=q["extensions"].has("KHR_materials_transmission");
        a.glow=clear?(p["baseColorFactor"][3].num(1)<.9?-1.f:1.f):0.f;      // -1: window glass, left out. 1: the lens
        if(q.has("emissiveFactor"))a.glow=1.f;
        auto is=[&](const char* s){return q["name"].s.find(s)!=std::string::npos;};
        a.kind=is("Steps")?KindHewn:is("Rock")||is("Ledges")?KindRock:is("Ground")?KindLawn:is("Tower")||is("Walls")?KindPlaster:is("Roof")?KindSlate:is("Lantern")?KindLantern:is("Rowboat")?KindWood:is("OldMan")?KindMan:KindOther;
        const bool high=a.kind==KindHewn;
        int c=source(p["baseColorTexture"]),o=source(p["metallicRoughnessTexture"]),n=source(q["normalTexture"]);
        if(c>=0){
            if(!sets.count(c)){
                auto load=[&](int i){Picture pic;if(i>=0){auto s=view(g["images"][size_t(i)]["bufferView"].idx(),0);if(!decode(s.p,s.n,pic)||pic.w<1||pic.w!=pic.h||(pic.w&(pic.w-1)))throw std::runtime_error(name+" has a texture I can't read. Use square powers of two.");
                        while(pic.w>maxSize){Picture h;h.w=h.h=pic.w/2;h.rgba.resize(size_t(h.w)*h.h*4);for(int y=0;y<h.h;y++)for(int x=0;x<h.w;x++)for(int k=0;k<4;k++){int s2=0;for(int z=0;z<4;z++)s2+=pic.rgba[(size_t(2*y+(z>>1))*pic.w+2*x+(z&1))*4+k];h.rgba[(size_t(y)*h.w+x)*4+k]=uint8_t(s2/4);}pic=std::move(h);}}
                    return pic;};
                Picture A=load(c),B=load(o),C=load(n);MeshImage im;im.size=A.w;
                if((o>=0&&B.w!=A.w)||(n>=0&&C.w!=A.w))throw std::runtime_error(name+" mixes texture sizes in one material.");
                const size_t N=size_t(A.w)*A.w;im.paint.resize(N);im.relief.resize(N);
                for(size_t i=0;i<N;i++){
                    im.paint[i]=make_uchar4(A.rgba[4*i],A.rgba[4*i+1],A.rgba[4*i+2],o>=0?B.rgba[4*i+1]:255);
                    im.relief[i]=make_uchar4(n>=0?C.rgba[4*i]:128,n>=0?C.rgba[4*i+1]:128,o>=0?B.rgba[4*i+2]:0,high&&o>=0?B.rgba[4*i]:255);
                }
                mips(im);sets[c]=int(m.images.size());m.images.push_back(std::move(im));
            }
            a.image=sets[c];
        }
        m.mats.push_back(a);
    }
    if(m.mats.empty())m.mats.push_back({{.6f,.6f,.6f},.8f,0,0,-1,KindOther});
    auto floats=[&](int acc,int comps,std::vector<float>& out){
        const Json& a=g["accessors"][size_t(acc)];size_t n=size_t(a["count"].num());
        const int kind=a["componentType"].idx(),w=kind==5126?4:kind==5123?2:kind==5121?1:0;const bool share=a["normalized"].num()!=0;
        if(acc<0||!w)throw std::runtime_error(name+" has an unexpected vertex format.");
        Span s=view(a["bufferView"].idx(),size_t(a["byteOffset"].num()));size_t step=s.stride>0?s.stride:comps*w;
        if(n&&(n-1)*step+comps*w>s.n)throw std::runtime_error(name+" has too little vertex data.");
        out.resize(n*comps);
        for(size_t i=0;i<n;i++){
            const uint8_t* q=s.p+i*step;
            if(w==4)std::memcpy(&out[i*comps],q,comps*4);
            else for(int k=0;k<comps;k++)out[i*comps+k]=w==2?(q[2*k]+256*q[2*k+1])/(share?65535.f:1.f):q[k]/(share?255.f:1.f);
        }
    };
    auto walk=[&](auto&& self,int node,const M4& up,int depth)->void{
        const Json& n=g["nodes"][size_t(node)];if(!n||depth>32)return;
        M4 t=mul(up,local(n));
        if(!n.has("mesh")){float3 o=t.point(make_float3(0,0,0));m.spots.push_back({n["name"].s,make_float3(o.x*MeshScale,o.y*MeshScale,o.z*MeshScale)});}
        else{
            const Json& me=g["meshes"][size_t(n["mesh"].idx())];const bool physics=n["name"].s.find("Physics")!=std::string::npos,part=!physics&&n["name"].s.rfind("Oar_",0)==0;
            MeshModel* into=&m;
            if(part){m.parts.emplace_back();into=&m.parts.back();into->mats=m.mats;t=M4{};}
            const bool bends=n.has("skin");
            if(bends){t=M4{};m.bones.clear();for(const Json& b:g["skins"][size_t(n["skin"].idx())]["joints"].a)m.bones.push_back(g["nodes"][size_t(b.idx())]["name"].s);}
            for(const Json& p:me["primitives"].a){
                std::vector<float> P,N,U;floats(p["attributes"]["POSITION"].idx(),3,P);
                if(p["attributes"].has("NORMAL"))floats(p["attributes"]["NORMAL"].idx(),3,N);
                if(p["attributes"].has("TEXCOORD_0"))floats(p["attributes"]["TEXCOORD_0"].idx(),2,U);
                const int mat=std::max(0,p["material"].idx());
                const unsigned first=unsigned(m.skin.size());
                if(bends){
                    std::vector<float> B,W,P2,N2;floats(p["attributes"]["JOINTS_0"].idx(),4,B);floats(p["attributes"]["WEIGHTS_0"].idx(),4,W);
                    if(p.has("targets")&&!p["targets"].a.empty()){const Json& t2=p["targets"][size_t(0)];floats(t2["POSITION"].idx(),3,P2);floats(t2["NORMAL"].idx(),3,N2);if(P2.size()!=P.size()||N2.size()!=P.size())throw std::runtime_error(name+" has a damaged second shape.");}
                    const size_t c=P.size()/3;if(N.size()!=P.size()||B.size()!=4*c||W.size()!=4*c)throw std::runtime_error(name+" has a damaged skin.");
                    for(size_t i=0;i<c;i++){
                        MeshSkin v;v.p=make_float3(P[3*i]*MeshScale,P[3*i+1]*MeshScale,P[3*i+2]*MeshScale);v.n=packNormal(make_float3(N[3*i],N[3*i+1],N[3*i+2]));
                        v.q=v.p;v.m=v.n;if(!P2.empty()){v.q=make_float3((P[3*i]+P2[3*i])*MeshScale,(P[3*i+1]+P2[3*i+1])*MeshScale,(P[3*i+2]+P2[3*i+2])*MeshScale);v.m=packNormal(make_float3(N[3*i]+N2[3*i],N[3*i+1]+N2[3*i+1],N[3*i+2]+N2[3*i+2]));}
                        for(int k=0;k<4;k++){if(B[4*i+k]>=m.bones.size())throw std::runtime_error(name+" has a damaged skin.");v.bone[k]=(unsigned char)B[4*i+k];v.weight[k]=(unsigned char)std::lround(255*std::clamp(W[4*i+k],0.f,1.f));}
                        m.skin.push_back(v);
                    }
                }
                if(!physics&&size_t(mat)<m.mats.size()&&m.mats[mat].glow<0)continue;
                std::vector<uint32_t> I;
                if(p.has("indices")){
                    const Json& a=g["accessors"][size_t(p["indices"].idx())];Span s=view(a["bufferView"].idx(),size_t(a["byteOffset"].num()));int ct=a["componentType"].idx(),w=ct==5125?4:ct==5123?2:1;
                    I.resize(size_t(a["count"].num()));if(I.size()*w>s.n)throw std::runtime_error(name+" has too few indices.");
                    for(size_t i=0;i<I.size();i++){uint32_t v=0;std::memcpy(&v,s.p+i*w,w);I[i]=v;}
                }else{I.resize(P.size()/3);for(size_t i=0;i<I.size();i++)I[i]=uint32_t(i);}
                for(size_t i=0;i+2<I.size();i+=3){
                    float3 v[3];MeshCorner c{};
                    for(int k=0;k<3;k++){
                        uint32_t q=I[i+k];if(size_t(q)*3+2>=P.size())throw std::runtime_error(name+" has a bad index.");
                        v[k]=t.point(make_float3(P[q*3],P[q*3+1],P[q*3+2]));v[k].x*=MeshScale;v[k].y*=MeshScale;v[k].z*=MeshScale;
                        c.n[k]=N.size()>size_t(q)*3+2?packNormal(t.vec(make_float3(N[q*3],N[q*3+1],N[q*3+2]))):0;
                        if(U.size()>size_t(q)*2+1){c.uv[2*k]=U[q*2];c.uv[2*k+1]=U[q*2+1];}
                    }
                    if(physics){m.solid.insert(m.solid.end(),v,v+3);continue;}
                    MeshTri r{v[0],sub(v[1],v[0]),sub(v[2],v[0]),unsigned(std::min<size_t>(mat,m.mats.size()-1))};
                    if(!N.size()){float3 x=make_float3(r.e1.y*r.e2.z-r.e1.z*r.e2.y,r.e1.z*r.e2.x-r.e1.x*r.e2.z,r.e1.x*r.e2.y-r.e1.y*r.e2.x);c.n[0]=c.n[1]=c.n[2]=packNormal(x);}
                    into->tris.push_back(r);into->corners.push_back(c);
                    if(bends)for(int k=0;k<3;k++)m.index.push_back(first+I[i+k]);
                }
            }
        }
        for(const Json& c:n["children"].a)self(self,c.idx(),t,depth+1);
    };
    for(const Json& r:g["scenes"][size_t(std::max(0,g["scene"].idx()))]["nodes"].a)walk(walk,r.idx(),M4{},0);
    if(m.tris.empty())throw std::runtime_error(name+" has no visible triangles.");
    if(m.skin.empty())Builder build(m);
    for(auto& p:m.parts)if(!p.tris.empty())Builder(static_cast<MeshModel&>(p));
    return m;
}
void meshBend(MeshModel& m,const float* bones,float second){
    std::vector<float3> p(m.skin.size());std::vector<unsigned> n(m.skin.size());
    for(size_t i=0;i<m.skin.size();i++)bendCorner(m.skin[i],bones,second,p[i],n[i]);
    for(size_t t=0;t<m.tris.size();t++){
        const unsigned* q=&m.index[3*t];
        m.tris[t].a=p[q[0]];m.tris[t].e1=sub(p[q[1]],p[q[0]]);m.tris[t].e2=sub(p[q[2]],p[q[0]]);
        for(int k=0;k<3;k++)m.corners[t].n[k]=n[q[k]];
    }
    m.nodes.clear();Builder build(m);
}
HullShape meshHull(const std::vector<float3>& v,float step){
    if(v.size()<12)throw std::runtime_error("The boat model needs a mesh with Physics in its name.");
    float3 lo=v[0],hi=v[0];
    for(auto& p:v){lo.x=std::min(lo.x,p.x);lo.y=std::min(lo.y,p.y);lo.z=std::min(lo.z,p.z);hi.x=std::max(hi.x,p.x);hi.y=std::max(hi.y,p.y);hi.z=std::max(hi.z,p.z);}
    HullShape h;h.step=step;const float pad=1.3f;
    h.lo=make_float3(lo.x-pad,lo.y-pad,lo.z-pad);
    h.nx=int((hi.x-lo.x+2*pad)/step)+2;h.ny=int((hi.y-lo.y+2*pad)/step)+2;h.nz=int((hi.z-lo.z+2*pad)/step)+2;
    const int X=h.nx,Y=h.ny,Z=h.nz;
    // Lowest and highest crossing of every upright line. The rail height at
    // each station closes the open top, so the hull floats like a sealed boat.
    std::vector<float> bottom(size_t(X)*Z,1e9f),top(size_t(X)*Z,-1e9f),rail(X,-1e9f);
    for(size_t t=0;t+2<v.size();t+=3){
        const float3 &a=v[t],&b=v[t+1],&c=v[t+2];
        double d=(double(b.x)-a.x)*(double(c.z)-a.z)-(double(c.x)-a.x)*(double(b.z)-a.z);if(std::fabs(d)<1e-10)continue;
        int x0=std::max(0,int((std::min({a.x,b.x,c.x})-h.lo.x)/step)),x1=std::min(X-1,int((std::max({a.x,b.x,c.x})-h.lo.x)/step)+1);
        int z0=std::max(0,int((std::min({a.z,b.z,c.z})-h.lo.z)/step)),z1=std::min(Z-1,int((std::max({a.z,b.z,c.z})-h.lo.z)/step)+1);
        for(int z=z0;z<=z1;z++)for(int x=x0;x<=x1;x++){
            double px=h.lo.x+x*step,pz=h.lo.z+z*step;
            double s=((px-a.x)*(double(c.z)-a.z)-(double(c.x)-a.x)*(pz-a.z))/d,u=((double(b.x)-a.x)*(pz-a.z)-(px-a.x)*(double(b.z)-a.z))/d;
            if(s<-1e-6||u<-1e-6||s+u>1+1e-6)continue;
            float y=float(a.y+s*(b.y-a.y)+u*(c.y-a.y));size_t i=x+size_t(X)*z;
            bottom[i]=std::min(bottom[i],y);top[i]=std::max(top[i],y);rail[x]=std::max(rail[x],y);
        }
    }
    const size_t n=size_t(X)*Y*Z;std::vector<uint8_t> in(n,0);size_t count=0;
    for(int z=0;z<Z;z++)for(int x=0;x<X;x++){size_t c=x+size_t(X)*z;if(bottom[c]>1e8f||top[c]-bottom[c]<step)continue;
        for(int y=0;y<Y;y++){float p=h.lo.y+y*step;if(p>=bottom[c]&&p<=rail[x]){in[x+size_t(X)*(y+size_t(Y)*z)]=1;count++;}}}
    h.volume=float(count)*step*step*step;
    // Exact distance transform, one axis at a time (Felzenszwalb and Huttenlocher).
    auto edt=[&](uint8_t which){
        std::vector<float> f(n);for(size_t i=0;i<n;i++)f[i]=in[i]==which?0.f:1e12f;
        const int L=std::max({X,Y,Z});std::vector<float> g(L),z(L+1);std::vector<int> s(L);
        auto line=[&](size_t at,size_t stride,int len){
            for(int i=0;i<len;i++)g[i]=f[at+i*stride];
            int k=0;s[0]=0;z[0]=-1e20f;z[1]=1e20f;
            for(int q=1;q<len;q++){float r;for(;;){int p=s[k];r=((g[q]+float(q)*q)-(g[p]+float(p)*p))/(2.f*q-2.f*p);if(r>z[k]||k==0)break;--k;}
                if(r<=z[k]&&k==0){s[0]=q;z[1]=1e20f;}else{++k;s[k]=q;z[k]=r;z[k+1]=1e20f;}}
            k=0;for(int q=0;q<len;q++){while(z[k+1]<q)k++;float d=float(q-s[k]);f[at+q*stride]=d*d+g[s[k]];}
        };
        for(int c=0;c<Z;c++)for(int b=0;b<Y;b++)line(size_t(X)*(b+size_t(Y)*c),1,X);
        for(int c=0;c<Z;c++)for(int a=0;a<X;a++)line(a+size_t(X)*Y*c,X,Y);
        for(int b=0;b<Y;b++)for(int a=0;a<X;a++)line(a+size_t(X)*b,size_t(X)*Y,Z);
        return f;
    };
    auto out=edt(1),deep=edt(0);h.d.resize(n);
    for(size_t i=0;i<n;i++)h.d[i]=step*(in[i]?.5f-std::sqrt(deep[i]):std::sqrt(out[i])-.5f);
    return h;
}
