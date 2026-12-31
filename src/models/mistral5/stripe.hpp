#pragma once
#include <cstring>
#include <unordered_set>
// Experimental same-layer GDP split. One shared model stream, one target window at a time.
// The existing tier still handles expert routing. The second card also computes independent output rows.
#include "basalt/core/on_device.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/bf16_gemv.hpp"
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace basalt::models::mistral5 {
namespace asym {
void publish_step(float*,const float*,const float*,const float*,const float*,float,const StreamRead*,int,float,int,void*,cudaStream_t);
void record(unsigned*,int,int,cudaStream_t);
void bring(const void*,int,int,cudaStream_t);
void move_rows(const void*,void*,int,int,int,cudaStream_t);
inline void check(cudaError_t e, const char* how) {
    if(e!=cudaSuccess)throw std::runtime_error(std::string("NS_ASYM ")+how+" "+cudaGetErrorString(e));
}
void branch_near(const uint8_t*,const uint8_t*,const void*,void*,float*,float*,int,float,cudaStream_t);
void branch_far(const uint8_t*,const uint8_t*,const void*,void*,float*,int,float,cudaStream_t);
void branch_finish(float*,const float*,const float*,int,cudaStream_t);
inline int grid_mode(){static const int m=[](){auto p=std::getenv("NS_GRID");return p?std::atoi(p):0;}();return m;}
void four_grid(const void*,const void*,float*,int,int,int,cudaStream_t,int);
void helper_grid(const void*,void*,const uint8_t*,void*,int,int,cudaStream_t);
void replay_grid(const float*,const float*,const float*,float*,float*,int,int,cudaStream_t);
void grid_run(float*,const float*,int,const float*,const float*,int,float*,float*,float*,const float*,const float*,
              const float*,float*,float*,const float*,float,void*,const uint8_t*,float*,cudaStream_t);
void fold_prep(float*,const float*,int,const float*,const float*,int,float*,float*,float*,const float*,const float*,cudaStream_t);
class Stripe {
    static constexpr int K=3072,N=18432,cap=4,rowbytes=K/128*132,qbytes=K/32*36;
    int primary=-1,helper=-1,take=0;
    cudaStream_t edge=nullptr,compute=nullptr;
    cudaEvent_t ready=nullptr,sent=nullptr,computed=nullptr,joined=nullptr;
    void *hx=nullptr,*hy=nullptr,*dx=nullptr,*dy=nullptr;
    uint8_t* buf=nullptr;
    std::unordered_map<const void*,const uint8_t*> far;
    std::unordered_map<const void*,int> routed;
    const void* pending=nullptr;
    bool sent_in_step=false;
    unsigned* ticks=nullptr;
    unsigned slot=0;
    int back=0;
    int early=0, part=0, limit=4;
    unsigned mask=0xfffff;
    int trace=0, hint=0, route=0;
    std::unordered_map<const void*,const uint8_t*> next;
    void *x0=nullptr,*x1=nullptr,*y0=nullptr,*y1=nullptr;
public:
    ~Stripe(){
        if(primary<0)return;
        core::OnDevice main(primary);
        if(edge)cudaStreamSynchronize(edge);
        if(ticks) {
            std::vector<unsigned> h(1+8192*256);
            if(cudaMemcpy(h.data(),ticks,h.size()*4,cudaMemcpyDeviceToHost)==cudaSuccess) {
                for(unsigned i=0;i<h[0]&&i<8192;++i) {
                    const unsigned* p=h.data()+1+i*256;
                    std::fprintf(stderr,"NS_TICKS %u %u",i,p[1]);
                    for(int j=2;j<203;++j)std::fprintf(stderr," %u",p[j]?p[j]-p[0]:0);
                    std::fprintf(stderr,"\n");
                }
            }
            cudaFree(ticks);
        }
        if(helper>=0){
            core::OnDevice on(helper);
            if(compute)cudaStreamSynchronize(compute);
            if(slab)cudaFree(slab);
            if(hidden)cudaFree(hidden);
            if(buf)cudaFree(buf);
            if(dx)cudaFree(dx);
            if(dy)cudaFree(dy);
            if(compute)cudaStreamDestroy(compute);
            if(computed)cudaEventDestroy(computed);
        }
        if(odd)cudaFree(odd);
        if(hx)cudaFreeHost(hx);
        if(hy)cudaFreeHost(hy);
        if(edge)cudaStreamDestroy(edge);
        if(ready)cudaEventDestroy(ready);
        if(sent)cudaEventDestroy(sent);
        if(joined)cudaEventDestroy(joined);
    }
    void prepare(Mistral5Model& m,int mode,int nfar) {
        if(m.tp2() || m.slots()<1 || m.slots()>4 || m.adapters() || !m.tier() || m.tier()->peers().size()!=1)
            throw std::runtime_error("NS_ASYM requires one to four sessions and two cards");
        if(mode<1||mode>3||nfar<1536||nfar>6144||nfar%128)throw std::runtime_error("NS_ASYM shape");
        primary=m.device();
        helper=m.tier()->peer()->device();
        if (primary != 0 || helper != 1 || mode != 2 || m.slots() > 2)
            throw std::runtime_error("BreadChonk v4 requires one or two sessions with NS_ASYM=2 on primary 0 and helper 1");
        take=nfar;
        std::vector<const uint8_t*> sources;
        int all=0, expert=0;
        auto envint=[](const char* name,int fallback) {
            const char* s=std::getenv(name);
            return s?int(std::strtol(s,nullptr,0)):fallback;
        };
        fold=envint("NS_FOLD_BACK",0);
        if(fold<0 || fold>2) throw std::runtime_error("NS_FOLD_BACK invalid");
        std::fprintf(stderr,"NS_FOLD_BACK mode=%d\n",fold);
        back=envint("NS_RETURN_DMA",0);
        if(back<0 || back>3)throw std::runtime_error("NS_RETURN_DMA unknown");
        std::fprintf(stderr,"NS_RETURN_DMA method=%d\n",back);
        early=envint("NS_JOINT",0);
        width_plan=envint("NS_WIDTH_PLAN",0);
        std::fprintf(stderr,"NS_WIDTH_PLAN plan=%d\n",width_plan);
        part=envint("NS_JOINT_ROWS",take);
        limit=envint("NS_JOINT_WIDTH",4);
        mask=envint("NS_JOINT_MASK",0xfffff);
        if(width_plan && (width_plan<1||width_plan>2||take!=4608||part!=3072||early!=4||mask!=0xfffff||limit!=4))
            throw std::runtime_error("NS_WIDTH_PLAN invalid setup");
        if(early<0||early>4||part<512||part>take||part%128||limit<1||limit>4)
            throw std::runtime_error("NS_JOINT invalid plan");
        for(const auto& b:m.blocks()) {
            if(b.b.kind!=Kind::Gdp)continue;
            ++all;
            if((mode==1 && b.b.moe>=0)||(mode==3 && b.b.moe<0))continue;
            const auto& d=b.gdp.in;
            if(!d.w || d.rows!=N || d.K!=K || d.paired)throw std::runtime_error("NS_ASYM unexpected tensor");
            if(b.b.moe>=0){
                if(expert>=20)throw std::runtime_error("NS_JOINT unexpected layer count");
                bool use=mask & (1u<<expert);
                ++expert;
                if(!use)continue;
                routed.emplace(d.w,expert);
            }
            sources.push_back(d.w);
        }
        if(sources.empty())throw std::runtime_error("NS_ASYM empty layer plan");
        core::OnDevice main(primary);
        if(envint("NS_JOINT_PROBE",0)){
            check(cudaMalloc(&ticks,(1+8192*256)*4),"timeline");
            check(cudaMemset(ticks,0,(1+8192*256)*4),"reset timeline");
        }
        check(cudaStreamCreateWithFlags(&edge,cudaStreamNonBlocking),"edge");
        for(auto* ev:{&ready,&sent,&joined})check(cudaEventCreateWithFlags(ev,cudaEventDisableTiming),"main event");
        check(cudaHostAlloc(&hx,qbytes*cap,cudaHostAllocMapped|cudaHostAllocPortable),"host input");
        check(cudaHostAlloc(&hy,take*cap*4,cudaHostAllocMapped|cudaHostAllocPortable),"host output");
        hint=std::getenv("NS_ASYM_WARM")?std::atoi(std::getenv("NS_ASYM_WARM")):0;
        route=std::getenv("NS_ASYM_PATH")?std::atoi(std::getenv("NS_ASYM_PATH")):0;
        if(early && route!=2)throw std::runtime_error("NS_JOINT requires mapped output");
        std::fprintf(stderr,"NS_JOINT early=%d part=%d limit=%d mask=%x routed=%zu\n",early,part,limit,mask,routed.size());
        std::fprintf(stderr,"NS_ASYM warm=%d path=%d\n",hint,route);
        check(cudaHostGetDevicePointer(&x0,hx,0),"map primary input");
        check(cudaHostGetDevicePointer(&y0,hy,0),"map primary output");
        const size_t weight_bytes=(size_t)take*rowbytes;
        {
            core::OnDevice on(helper);
            int dev=-1;check(cudaGetDevice(&dev),"current helper");
            if(dev!=helper)throw std::runtime_error("NS_ASYM device selection");
            size_t free=0,total=0;
            check(cudaMemGetInfo(&free,&total),"free space");
            std::fprintf(stderr,"NS_ASYM plan layers=%zu/%d near=%d far=%d bytes=%zu free=%zu mode=%d\n",
                         sources.size(),all,N-take,take,sources.size()*weight_bytes,free,mode);
            if(free < sources.size()*weight_bytes+(640ull<<20))throw std::runtime_error("NS_ASYM insufficient free room");
            check(cudaStreamCreateWithFlags(&compute,cudaStreamNonBlocking),"compute");
            check(cudaEventCreateWithFlags(&computed,cudaEventDisableTiming),"helper event");
            check(cudaHostGetDevicePointer(&x1,hx,0),"map helper input");
            check(cudaHostGetDevicePointer(&y1,hy,0),"map helper output");
            check(cudaMalloc(&buf,sources.size()*weight_bytes),"weights");
            check(cudaMalloc(&dx,cap*qbytes),"helper input");
            check(cudaMalloc(&dy,cap*take*4),"helper output");
        }
        std::vector<uint8_t> blob(weight_bytes);
        const char* vm=std::getenv("NS_VECTOR");
        const int vector_mode=vm?std::atoi(vm):0;
        if(vector_mode && (vector_mode<1 || vector_mode>2 || route!=2 || grid_mode()!=2))throw std::runtime_error("invalid vector layout");
        std::vector<uint8_t> vec(vector_mode?weight_bytes:0);
        if(vector_mode)std::fprintf(stderr,"NS_VECTOR packed rows=%d layers=%zu\n",take,sources.size());
        const void* prev_plain=nullptr;
        for(size_t i=0;i<sources.size();++i){
            const auto* src=sources[i];
            check(cudaMemcpy(blob.data(),src+(size_t)(N-take)*rowbytes,weight_bytes,cudaMemcpyDeviceToHost),"load source");
            core::OnDevice on(helper);
            auto* dst=buf+i*weight_bytes;
            // Preserve each 16-row boundary for all width-dependent suffixes.
            // One lane reads its two four-byte fragments from each of the paired rows.
            if(vector_mode){
                for(int r=0;r<take;r+=16){
                    auto* tile=vec.data()+(size_t)r*rowbytes;
                    for(int u=0;u<K/32;u++)for(int j=0;j<16;j++){
                        const auto* base=blob.data()+(size_t)(r+j)*rowbytes+132*(u/4);
                        const auto* data=base+4+32*(u%4);
                        tile[K*16+u*16+2*(j%8)+j/8]=base[u%4];
                        for(int v=0;v<4;v++){
                            auto* dst4=tile+512*u+16*(4*(j%8)+v)+8*(j/8);
                            std::memcpy(dst4,data+4*v,4);
                            std::memcpy(dst4+4,data+16+4*v,4);
                        }
                    }
                }
            }
            check(cudaMemcpy(dst,vector_mode?vec.data():blob.data(),weight_bytes,cudaMemcpyHostToDevice),"load destination");
            far.emplace(src,dst);
            if(!routed.count(src)) {
                if(prev_plain)next.emplace(prev_plain,dst);
                prev_plain=src;
            }
        }
        // Load modules before capture, with the same dimensions, and no outstanding helper work.
        {
            core::OnDevice on(helper);
            check(cudaStreamSynchronize(nullptr),"complete helper uploads");
            bring(buf,1024,1,compute);
            move_rows(buf,dx,1024,1024,1,compute);
            check(cudaMemsetAsync(dx,0,qbytes*cap,compute),"warmup");
            if(vector_mode){std::memset(hx,0,qbytes*cap);helper_grid(x1,dx,buf,dy,take,1,compute);}
            else for(int t=1;t<=cap;++t)kernels::native_mxfp8_mmvq(buf,dx,(float*)dy,K,take,t,compute);
            if(!vector_mode && part!=take)for(int t=1;t<=cap;++t)kernels::native_mxfp8_mmvq(buf,dx,(float*)dy,K,part,t,compute);
            check(cudaStreamSynchronize(compute),"warmup sync");
        }
        prepare_branch(m);
    }
    int branch=0;
    int branch_calls=0,branch_seen[5]={};
    static constexpr int upbytes=3072*3168;
    uint8_t* slab=nullptr;
    void* hidden=nullptr;
    float* odd=nullptr;
    std::unordered_map<const void*,uint8_t*> shards;
    void prepare_branch(Mistral5Model& m) {
        branch=std::getenv("NS_BRANCH")?std::atoi(std::getenv("NS_BRANCH")):0;
        if(!branch)return;
        if(branch<1 || branch>2 || take<3072 || route!=2)throw std::runtime_error("NS_BRANCH unsupported shape");
        check(cudaMalloc(&odd,cap*K*sizeof(float)),"odd partial");
        {
            core::OnDevice on(helper);
            size_t left,total;check(cudaMemGetInfo(&left,&total),"ffn free");
            if(left<8*upbytes+(640ull<<20))throw std::runtime_error("NS_BRANCH allocation limit");
            check(cudaMalloc(&slab,8*upbytes),"ffn tiles");
            check(cudaMalloc(&hidden,cap*qbytes),"ffn codes");
        }
        // Every fourth group of 32 ReLU outputs feeds one subtree of the exact paired-down reduction.
        std::vector<uint8_t> in(4*upbytes),out(2*upbytes);
        for(const auto& block:m.blocks()){
            if(block.b.kind!=Kind::Mlp)continue;
            const auto& u=block.up;
            const auto& v=block.down;
            if(!u.w||u.K!=K||u.rows!=12288||u.paired||!v.w||v.rows!=K||v.K!=12288||!v.paired||shards.size()>=4)
                throw std::runtime_error("NS_BRANCH invalid FFN");
            check(cudaMemcpy(in.data(),u.w,in.size(),cudaMemcpyDeviceToHost),"ffn up source");
            constexpr int s=32*3168;
            for(int j=0;j<96;++j)std::memcpy(out.data()+j*s,in.data()+(4*j+3)*s,s);
            check(cudaMemcpy(in.data(),v.w,in.size(),cudaMemcpyDeviceToHost),"ffn down source");
            // The paired 12288-wide down matrix stores 32 outputs per tile.
            // Retain every fourth input group, including its 32 scale bytes.
            constexpr int tile_codes=1024, tile_scales=32, tile_bytes=tile_codes+tile_scales;
            for(int r=0;r<96;++r){
                auto* src=in.data()+r*384*tile_bytes;
                auto* dst=out.data()+upbytes+r*96*tile_bytes;
                for(int j=0;j<96;++j){
                    std::memcpy(dst+j*tile_codes,src+(4*j+3)*tile_codes,tile_codes);
                    std::memcpy(dst+96*tile_codes+j*tile_scales,src+384*tile_codes+(4*j+3)*tile_scales,tile_scales);
                }
            }
            core::OnDevice on(helper);
            auto* dst=slab+shards.size()*2*upbytes;
            check(cudaMemcpy(dst,out.data(),out.size(),cudaMemcpyHostToDevice),"ffn upload");
            shards.emplace(u.w,dst);
        }
        if(shards.size()!=4)throw std::runtime_error("NS_BRANCH expected four MLPs");
        std::fprintf(stderr,"NS_BRANCH mode=%d sets=%zu bytes=%d\n",branch,shards.size(),8*upbytes);
    }
    void* branch_target(const Mx8& u,int rows) {
        if(!branch || rows<1 || rows>cap || !shards.count(u.w))return nullptr;
        check_join();
        return x0;
    }
    void dense(const Mx8& up,const Mx8& down,const void* q,void* temp,float* y,int rows,float clamp,cudaStream_t st) {
        auto* tile=shards.at(up.w);
        ++branch_calls;
        if (++branch_seen[rows]<=8)std::fprintf(stderr,"NS_BRANCH launch rows=%d id=%d\n",rows,branch_calls);
        kernels::PdlScope plain(false);
        check(cudaEventRecord(sent,st),"ffn publish");
        branch_near(up.w,down.w,q,temp,y,odd,rows,clamp,st);
        {
            core::OnDevice on(helper);
            check(cudaStreamWaitEvent(compute,sent),"ffn activation");
            move_rows(x1,dx,qbytes,qbytes,rows,compute);
            branch_far(tile,tile+upbytes,dx,hidden,(float*)(branch==1?y1:dy),rows,clamp,compute);
            if(branch==2)move_rows(dy,y1,K*4,K*4,rows,compute);
            check(cudaEventRecord(computed,compute),"ffn helper done");
        }
        check(cudaStreamWaitEvent(st,computed),"ffn partial");
        branch_finish(y,odd,(const float*)y0,rows,st);
    }

    int fold=0;
    unsigned folds[5]={};
    unsigned products=0,coefficients=0;
    int width_plan=0, launched_rows=0, width_seen[5]={};
    int helper_rows(const void* key, bool expert, int rows) const {
        if(!expert)return take;
        if(!width_plan || rows<1 || rows>cap)return part;
        // The helper already has a suffix of the weight matrix. Only its start address changes.
        static constexpr int light[4]={3072,3072,2560,2048};
        static constexpr int cut[4][20]={{3072,3072,3072,3072,3072,3072,3072,3072,3072,3072,3072,3072,3072,3072,3072,3072,3072,3072,3072,3072},{4096,4096,4096,4096,4096,4096,3072,4096,4096,3072,4096,4096,3072,4096,4096,3584,3072,3584,4096,4096},{4096,4096,4096,4096,4096,4096,3072,3072,4096,2560,4096,4096,2560,4096,4096,3072,3072,3072,3072,4096},{4096,4096,4096,4096,3072,4096,2048,3072,3072,2048,3072,3072,2048,3072,3072,2048,2048,2048,2048,4096}};
        return width_plan==1 ? light[rows-1] : cut[rows-1][routed.at(key)-1];
    }
    bool mapped(const Mx8& m,int rows) const {
        return route && far.count(m.w) && (rows<=limit || !routed.count(m.w));
    }
    unsigned starts=0,mirrors=0;
    bool trace_on() const { return ticks!=nullptr; }
    void begin(int rows,cudaStream_t st) {
        slot=0;
        record(ticks,0,rows,st);
    }
    void end(cudaStream_t st){record(ticks,202,0,st);}
    void block(unsigned num,cudaStream_t st) {
        slot=num;
        mark(0,st);
    }
    void mark(int j,cudaStream_t st){
        if(ticks && slot && slot<=20 && (j==0 || j==1 || j==2 || j==6 || j==7 || j==8 || j==9))record(ticks,2+10*(slot-1)+j,0,st);
    }
    void* mirror(const Mx8& m,int rows) {
        if(early<3 || !mapped(m,rows) || (early==3 && !routed.count(m.w)))return nullptr;
        if(sent_in_step)throw std::runtime_error("NS_JOINT duplicate mirror");
        sent_in_step=true;
        ++mirrors;
        return x0;
    }
    void start(const Mx8& m,const void* q,int rows,cudaStream_t st) {
        if(!early || rows>limit || !routed.count(m.w))return;
        if(pending)throw std::runtime_error("NS_JOINT duplicate prelaunch");
        pending=m.w;
        ++starts;
        // The recurrent and router inputs are siblings. Only the former crosses the bus here.
        // On the asynchronous path, only the publish operation is a prerequisite of the copy.
        kernels::PdlScope plain(false);
        cudaStream_t send=st;
        if(early==1) {
            check(cudaEventRecord(ready,st),"step ready");
            check(cudaStreamWaitEvent(edge,ready),"activation ready");
            send=edge;
        }
        if(early>=3 && !sent_in_step)throw std::runtime_error("NS_JOINT mirror missing");
        if(!sent_in_step)move_rows(q,x0,qbytes,qbytes,rows,send);
        check(cudaEventRecord(sent,send),"early send");
        {
            core::OnDevice on(helper);
            check(cudaStreamWaitEvent(compute,sent),"early activation");
            const int now=helper_rows(m.w,true,rows);
            launched_rows=now;
            const auto* suffix=far.at(m.w)+(size_t)(take-now)*rowbytes;
            if(grid_mode()==1 || grid_mode()==2)helper_grid(x1,dx,suffix,y1,now,rows,compute);
            else {move_rows(x1,dx,qbytes,qbytes,rows,compute);kernels::native_mxfp8_mmvq(suffix,dx,(float*)y1,K,now,rows,compute);}
            check(cudaEventRecord(computed,compute),"early result");
        }
    }
    void check_join() const {
        if(pending || sent_in_step)throw std::runtime_error("NS_JOINT unconsumed launch");
    }
    bool product(const Mx8& m,const void* q,float* y,int rows,cudaStream_t st,
                 const float* xa=nullptr,const uint16_t* ab_w=nullptr,float* ab=nullptr, const float** mapped_out=nullptr,int* mapped_n=nullptr) {
        if(rows<1 || rows>cap || m.rows!=N || m.K!=K || m.paired)return false;
        auto it=far.find(m.w);if(it==far.end())return false;
        const bool expert=routed.count(m.w)!=0;
        if(expert && rows>limit)return false;
        const int n=helper_rows(m.w,expert,rows);
        if(pending && launched_rows!=n)throw std::runtime_error("NS_WIDTH_PLAN unpaired split");
        if(width_seen[rows]++<32)std::fprintf(stderr,"NS_WIDTH_ITEM width=%d ordinal=%d rows=%d\n",rows,expert?routed.at(m.w):0,n);
        if(trace++<6)std::fprintf(stderr,"NS_ASYM projection rows=%d primary=%d helper=%d split=%d+%d\n",rows,primary,helper,N-n,n);
        ++products;
        const size_t a=rows*qbytes,b=rows*take*4;
        kernels::PdlScope plain(false);
        if (route) {
            // Event dependencies make all mapped writes visible before the destination reads.
            // Keep the entire K dimension of every row. The devices produce disjoint columns of Y.
            const bool ahead=pending!=nullptr;
            if(ahead && (m.w!=pending || !ab || !expert))throw std::runtime_error("NS_JOINT unmatched prelaunch");
            if(!ahead){
                if(!sent_in_step)move_rows(q,x0,qbytes,qbytes,rows,st);
                check(cudaEventRecord(sent,st),"send task");
            }
            if(ab){
                ++coefficients;
                check(cudaStreamWaitEvent(edge,sent),"wait activation");
                kernels::bf16_gemv_fp32_mmvf_multi(xa,K,ab_w,ab,96,K,96,rows,edge);
            }
            static const int narrow=[](){auto p=std::getenv("NS_FOUR");return p?std::atoi(p):0;}();
            if(narrow && rows>=1 && rows<=4 && K==3072 && (N-n)%16==0)
                four_grid(m.w,q,y,N-n,N,rows,st,narrow);
            else kernels::native_mxfp8_mmvq_strided(m.w,q,y,K,N-n,N,rows,st);
            if(expert)mark(3,st);
            if(!ahead){
                core::OnDevice on(helper);
                check(cudaStreamWaitEvent(compute,sent),"wait task");
                const auto* suffix=it->second+(size_t)(take-n)*rowbytes;
                if(grid_mode()==1 || grid_mode()==2)helper_grid(x1,dx,suffix,route==2?y1:dy,n,rows,compute);
                else {move_rows(x1,dx,qbytes,qbytes,rows,compute);kernels::native_mxfp8_mmvq(suffix,dx,(float*)(route==2?y1:dy),K,n,rows,compute);}
                if(route!=2)move_rows(dy,y1,n*4,n*4,rows,compute);
                check(cudaEventRecord(computed,compute),"send result");
                auto pre=next.find(m.w);
                if(hint && pre!=next.end())bring(pre->second,take*rowbytes,hint,compute);
            }
            // Decode windows give the router disjoint scratch. Prompt buffers never use this path.
            cudaStream_t receive=ab?edge:st;
            check(cudaStreamWaitEvent(receive,computed),"wait result");
            if(fold && (fold==1 || expert) && mapped_out && mapped_n && ab && route==2 &&
               n>=1536 && n<=4608 && n%128==0) {
                *mapped_out=(const float*)y0;
                *mapped_n=n;
                if(++folds[rows]<=32) std::fprintf(stderr,"NS_FOLD_BACK rows=%d n=%d expert=%d\n",rows,n,int(expert));
            } else if(back==1 || (back==3 && expert)) {
                // Both paths retain FP32. The compact pinned input has no inter-row padding.
                check(cudaMemcpy2DAsync(y+N-n,N*sizeof(float),hy,n*sizeof(float),n*sizeof(float),rows,
                                        cudaMemcpyHostToDevice,receive),"join by DMA");
            } else if(back==2) {
                for(int r=0;r<rows;++r)
                    check(cudaMemcpyAsync(y+(r+1)*N-n,static_cast<float*>(hy)+r*n,n*sizeof(float),
                                          cudaMemcpyHostToDevice,receive),"individual row DMA");
            } else {
                move_rows(y0,y+N-n,n*4,N*4,rows,receive);
            }
            if(expert)mark(4,receive);
            pending=nullptr;
            sent_in_step=false;
            if(ab){
                check(cudaEventRecord(joined,edge),"join result");
                check(cudaStreamWaitEvent(st,joined),"wait coefficients and result");
            }
            if(expert)mark(5,st);
            return true;
        }
        check(cudaEventRecord(ready,st),"input ready");
        check(cudaStreamWaitEvent(edge,ready),"edge wait");
        check(cudaMemcpyAsync(hx,q,a,cudaMemcpyDeviceToHost,edge),"D2H input");
        check(cudaEventRecord(sent,edge),"input sent");
        kernels::native_mxfp8_mmvq_strided(m.w,q,y,K,N-take,N,rows,st);
        {
            core::OnDevice on(helper);
            check(cudaStreamWaitEvent(compute,sent),"wait input");
            check(cudaMemcpyAsync(dx,hx,a,cudaMemcpyHostToDevice,compute),"H2D input");
            kernels::native_mxfp8_mmvq(it->second,dx,(float*)dy,K,take,rows,compute);
            check(cudaMemcpyAsync(hy,dy,b,cudaMemcpyDeviceToHost,compute),"D2H output");
            check(cudaEventRecord(computed,compute),"output ready");
        }
        check(cudaStreamWaitEvent(edge,computed),"wait helper");
        check(cudaMemcpy2DAsync(y+N-take,N*4,hy,take*4,take*4,rows,cudaMemcpyHostToDevice,edge),"H2D output");
        check(cudaEventRecord(joined,edge),"join record");
        check(cudaStreamWaitEvent(st,joined),"join wait");
        return true;
    }
};
inline std::unique_ptr<Stripe> stripe;
inline const Mistral5Model* owner=nullptr;
inline std::unordered_set<const void*> participants;
inline void release(const void* who){
    if (participants.erase(who) && participants.empty()) {
        stripe.reset();
        owner=nullptr;
    }
}
inline void prepare(Mistral5Model& m,const void* who) {
    const char* cfg=std::getenv("NS_ASYM");
    if(!cfg || !std::atoi(cfg))return;
    if (stripe) {
        if (owner != &m || participants.size() >= 4)
            throw std::runtime_error("NS_ASYM supports one model and four sessions");
        participants.insert(who);
        return;
    }
    auto temp=std::make_unique<Stripe>();
    temp->prepare(m,std::atoi(cfg),std::atoi(std::getenv("NS_ASYM_ROWS")?std::getenv("NS_ASYM_ROWS"):"4608"));
    stripe=std::move(temp);
    owner=&m;
    participants.insert(who);
}
}
}
