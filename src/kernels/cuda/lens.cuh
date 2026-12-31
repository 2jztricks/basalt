namespace basalt::kernels {
namespace {
template<int N, int B, int Unroll, bool Compact=false>
__device__ __forceinline__ void active_dot(const uint8_t* plane, const block_q8_1* x,
                                          const int* dst, float* out, float* partial, float* column=nullptr) {
    const int t=threadIdx.x, j=t>>4, r=t&15, start=j>>1, iq=2*(j&1);
    const int tile=blockIdx.x/B, band=blockIdx.x%B;
    const auto* powers=plane+tile*128*64*B+band*64+r;
    const auto* first=reinterpret_cast<const unsigned short*>(plane+98304)+tile*128*32*B*16+band*16+r;
    float sum[N][4]={};
#pragma unroll Unroll
    for(int i=0;i<8;i++){
        const int b=16*i+start;
        int accum[N][4]={};
#pragma unroll
        for(int g=0;g<4;g++){
            const int z=iq+(g&1)+(g&2)*2;
            int a[N], mask=0;
#pragma unroll
            for(int n=0;n<N;n++) {
                a[n]=reinterpret_cast<const int*>(x[n*128+b].qs)[z];
                mask|=a[n];
            }
            const auto* p=first+((b*32+4*z)*16*B);
            const unsigned h0=sector_load(p,mask&255), h1=sector_load(p+16*B,mask&65280);
            const unsigned h2=sector_load(p+32*B,mask&16711680), h3=sector_load(p+48*B,unsigned(mask)>>24);
            const unsigned lo=h0|(h1<<16), hi=h2|(h3<<16);
#pragma unroll
            for(int m=0;m<2;m++){
                const unsigned raw=__byte_perm(lo,hi,m?0x7531:0x6420);
                const int2 q=get_int_from_table_16(raw,kvalues_mxfp4);
#pragma unroll
                for(int n=0;n<N;n++) {
                    accum[n][2*m]=ggml_cuda_dp4a(q.x,a[n],accum[n][2*m]);
                    accum[n][2*m+1]=ggml_cuda_dp4a(q.y,a[n],accum[n][2*m+1]);
                }
            }
        }
#pragma unroll
        for(int o=0;o<4;o++){
            const float scale=sector_scale(powers[b*64*B+16*o]);
#pragma unroll
            for(int n=0;n<N;n++)sum[n][o]+=(__low2float(x[n*128+b].ds)*scale)*accum[n][o];
        }
    }
#pragma unroll
    for(int n=0;n<N;n++){
#pragma unroll
        for(int o=0;o<4;o++)partial[n*2048+o*512+(r<<5)+(j^(r<<1))]=sum[n][o];
    }
    __syncthreads();
    const int w=t>>5, lane=t&31;
#pragma unroll
    for(int n=0;n<N;n++){
#pragma unroll
        for(int o=0;o<4;o++){
            const float v=warp_sum(partial[n*2048+o*512+(w<<5)+(lane^(w<<1))]);
            if(!lane){
                if constexpr (Compact) column[n*64+w+o*16]=v;
                else out[dst[n]*768+blockIdx.x*64+w+o*16]=v;
            }
        }
    }
    if constexpr (Compact){
        // Reuse the now-dead input staging area after the barrier at the end of dot accumulation.
        __syncthreads();
        if(w<2*N)out[dst[w>>1]*768+blockIdx.x*64+32*(w&1)+lane]=column[w*32+lane];
    }
}
// Same grouped loop as the stock kernel. B controls adjacent output bands per coordinate.
template<int B, int U, int MinBlocks, bool Solo, bool Compact=false>
__global__ void __launch_bounds__(512,MinBlocks)
coord_down(const unsigned long long* groups,const int* start,const int* ng,const int* ent,
           const block_q8_1* hq,NativeExpertLayout l,float* out) {
    __shared__ float partial[2048*(Solo?1:3)];
    __shared__ alignas(16) uint8_t staged[4608*(Solo?1:3)];
    const auto* xs=reinterpret_cast<const block_q8_1*>(staged);
    pdl_wait();
    for(int g=blockIdx.y;g<*ng;g+=gridDim.y){
        const auto* base=reinterpret_cast<const uint8_t*>(groups[g])+l.down_off;
        const int end=start[g+1];
        for(int e=start[g];e<end;e+=(Solo?1:3)){
            if(e!=start[g] || g!=(int)blockIdx.y)__syncthreads();
            const int n=Solo?1:min(3,end-e);
            for(int r=threadIdx.x;r<n*288;r+=512)
                mxfp4_cp_async_ca_16(staged+16*r,reinterpret_cast<const uint8_t*>(hq+128*e)+16*r);
            mxfp4_cp_async_commit();
            mxfp4_cp_async_wait<0>();
            __syncthreads();
            if(n==1)active_dot<1,B,U,Compact>(base,xs,ent+e,out,partial,reinterpret_cast<float*>(staged));
            if constexpr (!Solo) {
                if(n==2)active_dot<2,B,U,Compact>(base,xs,ent+e,out,partial,reinterpret_cast<float*>(staged));
                if(n==3)active_dot<3,B,U,Compact>(base,xs,ent+e,out,partial,reinterpret_cast<float*>(staged));
            }
        }
    }
}
}
}
// Studio-built, diagnostic-only down-projection observer. All model outputs stay on the original path.
namespace basalt::kernels {
namespace {
constexpr int LensSlots=8192, LensMax=40, LensPlane=1671168;
struct EntryLens {
    unsigned long long tick[6];
    int groups, entries, compact, paired, width, maxdst, mismatches, active, charged, chunks, clip;
};
struct DeviceLens {
    unsigned idx;
    EntryLens rec[LensSlots];
    unsigned long long alt[LensMax];
    int dst[LensMax];
};
struct Lens {
    DeviceLens* data=nullptr;
    unsigned char* scratch=nullptr;
    unsigned* pressure=nullptr;
    unsigned pressure_words=0;
    float *out[2]={},*host[2]={};
};
static Lens lens[2];
static int orderLens=0, bandsLens=0;
static void checkLens(cudaError_t v){
    if(v!=cudaSuccess){basalt::log::error("lens","%s",cudaGetErrorString(v));std::abort();}
}
__global__ void lens_begin(DeviceLens* d,int cap,const int* ng,const int* start,const int* dst,int compact,int paired){
    if(threadIdx.x) return;
    unsigned i=d->idx++;
    EntryLens& e=d->rec[i%LensSlots];
    e={};e.compact=compact;e.paired=paired;e.width=cap;e.groups=*ng;
    e.entries=*ng?start[*ng]:0;
    if(*ng>LensMax||e.entries>LensMax||e.entries<0){asm volatile("trap;");return;}
    for(int t=0;t<e.entries;t++){
        int a=dst[t];
        e.maxdst=max(e.maxdst,a);
        if(unsigned(a)>=320){e.clip++;a=t;}
        d->dst[t]=a;
    }
}
// Each thread converts one pair of nibble bytes. Same power bytes, one aligned sector per input coordinate.
// Read the resident plane only. Neither CPU workers nor the promotion path can see the temporary plane.
template<int B>
__global__ void lens_pack(DeviceLens* d,unsigned char* scratch,const unsigned long long* groups,const int* ng){
    int g=blockIdx.y;
    if(g>=*ng)return;
    const auto* src=reinterpret_cast<const unsigned char*>(groups[g])+LensPlane;
    auto* out=scratch+g*LensPlane;
    const int t=blockIdx.x*256+threadIdx.x;
    if(t==0)d->alt[g]=reinterpret_cast<unsigned long long>(out);
    if(t<98304){
        const int row=t%64,tmp=t/64,band=tmp%B,b=(tmp/B)%128,tile=tmp/(128*B);
        out[t]=src[(tile*B+band)*139264+(b&1)*69632+(b>>1)*64+row];
    }
    if(t<786432){
        const int r=t&15,tmp=t>>4,band=tmp%B,k=(tmp/B)%32,b=(tmp/(B*32))%128,tile=tmp/(B*4096);
        const int off=(tile*B+band)*139264+(b&1)*69632+4096+(b>>1)*1024+
                      (k>>2)*64+((k&2)<<8)+(k&1)+(r&7)*4+(r>>3)*2;
        reinterpret_cast<unsigned short*>(out+98304)[t]=unsigned(src[off])|(unsigned(src[off+32])<<8);
    }
}
__global__ void lens_traffic(DeviceLens* d,const block_q8_1* x,const int* start,const int* ng){
    int g=blockIdx.x;if(g>=*ng)return;
    EntryLens& e=d->rec[(d->idx-1)%LensSlots];
    int live=0,charged=0;
    for(int i=start[g];i<start[g+1];i+=3){
        if(!threadIdx.x)atomicAdd(&e.chunks,1);
        for(int p=threadIdx.x;p<1024;p+=256){
            unsigned u=0;
            for(int j=i;j<min(i+3,start[g+1]);j++)u|=reinterpret_cast<const unsigned*>(x[j*128+p/8].qs)[p&7];
            live+=int((u&255)!=0)+int((u&65280)!=0)+int((u&16711680)!=0)+int((u>>24)!=0);
            charged+=2*int((u&65535)!=0)+2*int((u>>16)!=0);
        }
    }
    atomicAdd(&e.active,live);atomicAdd(&e.charged,charged);
}
__global__ void lens_evict(unsigned* p,unsigned n){
    for(unsigned i=blockDim.x*blockIdx.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x)
        p[i]=(p[i]+0x779095u)^i;
}
__global__ void lens_tick(DeviceLens* d,int pos){
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    d->rec[(d->idx-1)%LensSlots].tick[pos]=t;
}
__global__ void lens_verify(DeviceLens* d,const unsigned* a,const unsigned* b){
    auto& e=d->rec[(d->idx-1)%LensSlots];
    if(blockIdx.x>=e.entries)return;
    unsigned pos=d->dst[blockIdx.x]*768+threadIdx.x;
    for(int k=0;k<768;k+=256)if(a[pos+k]!=b[pos+k])atomicAdd(&e.mismatches,1);
}
template<int B,bool Compact>
static void lens_launch(Lens& o,int gy,cudaStream_t s,const unsigned long long* ptr,const int* start,
                        const int* ng,const int* ent,const block_q8_1* x,NativeExpertLayout l,int groups,int cap,bool paired){
    auto* d=o.data;
    lens_begin<<<1,1,0,s>>>(d,cap,ng,start,ent,Compact,paired);
    lens_pack<B><<<dim3(3072,groups),256,0,s>>>(d,o.scratch,ptr,ng);
    lens_traffic<<<groups,256,0,s>>>(d,x,start,ng);
    auto alt=l;alt.down_off=0;
    for(int pass=0;pass<2;pass++){
        int v=pass^orderLens;
        lens_evict<<<1024,256,0,s>>>(o.pressure,o.pressure_words);
        lens_tick<<<1,1,0,s>>>(d,3*pass);
        for(int repeat=0;repeat<2;repeat++){
            if(v)coord_down<B,2,2,false,Compact><<<dim3(12,gy),512,0,s>>>(d->alt,start,ng,d->dst,x,alt,o.out[1]);
            else if(paired)sector_down<true,Compact><<<dim3(24,gy),512,0,s>>>(ptr,start,ng,d->dst,x,l,o.out[0]);
            else sector_down<false,Compact><<<dim3(24,gy),512,0,s>>>(ptr,start,ng,d->dst,x,l,o.out[0]);
            lens_tick<<<1,1,0,s>>>(d,3*pass+repeat+1);
        }
    }
    lens_verify<<<cap,256,0,s>>>(d,reinterpret_cast<unsigned*>(o.out[0]),reinterpret_cast<unsigned*>(o.out[1]));
}
void lens_profile(bool compact,bool paired,int groups,int entries,int gy,cudaStream_t s,
                  const unsigned long long* ptr,const int* start,const int* ng,const int* dst,
                  const block_q8_1* x,const NativeExpertLayout& l){
    if(!bandsLens||!entries||groups>40||groups<1||entries>40||gy<=0)return;
    int device=0;checkLens(cudaGetDevice(&device));
    if(device<0||device>1||device!=int(compact))return;
    auto& a=lens[device];
    if(!a.data)return;
    #define PROF(B,C) lens_launch<B,C>(a,gy,s,ptr,start,ng,dst,x,l,groups,entries,paired)
    if(compact){if(bandsLens==4)PROF(4,true);else PROF(2,true);}
    else {if(bandsLens==4)PROF(4,false);else PROF(2,false);}
    #undef PROF
    checkLens(cudaPeekAtLastError());
}
} // namespace
void lens_session(bool setup){
    static int instances=0;
    int old=0;checkLens(cudaGetDevice(&old));
    if(setup){
        if(instances++)return;
        const char* mode=std::getenv("NS_LENS");
        if(!mode)return;
        bandsLens=std::atoi(mode)/10;orderLens=std::atoi(mode)%10;
        if((bandsLens!=2&&bandsLens!=4)||orderLens>1||orderLens<0)std::abort();
    }else{
        if(!instances||--instances||!bandsLens)return;
    }
    for(int k=0;k<2;k++){
        checkLens(cudaSetDevice(k));auto& a=lens[k];
        if(setup){
            int l2=0;checkLens(cudaDeviceGetAttribute(&l2,cudaDevAttrL2CacheSize,k));
            a.pressure_words=unsigned(l2/4)*2;
            checkLens(cudaMalloc(&a.data,sizeof(DeviceLens)));
            checkLens(cudaMemset(a.data,0,sizeof(DeviceLens)));
            checkLens(cudaMalloc(&a.scratch,size_t(LensPlane)*LensMax));
            checkLens(cudaMalloc(&a.pressure,a.pressure_words*4));
            checkLens(cudaMemset(a.pressure,0,a.pressure_words*4));
            for(int j=0;j<2;j++){
                if(k){checkLens(cudaHostAlloc(&a.host[j],320*768*4,cudaHostAllocMapped|cudaHostAllocPortable));
                    checkLens(cudaHostGetDevicePointer(&a.out[j],a.host[j],0));}
                else checkLens(cudaMalloc(&a.out[j],320*768*4));
            }
            basalt::log::info("lens","B %d order %d device %d L2 %d",bandsLens,orderLens,k,l2);
        }else{
            auto* p=new DeviceLens;
            checkLens(cudaMemcpy(p,a.data,sizeof(DeviceLens),cudaMemcpyDeviceToHost));
            basalt::log::info("lens","total %d %u",k,p->idx);
            for(unsigned i=0;i<p->idx&&i<LensSlots;i++){
                auto& e=p->rec[i];
                auto dur=[&](int v,int rep){int u=3*(v^orderLens)+rep;return e.tick[u+1]-e.tick[u];};
                std::fprintf(stderr,"LENS %d %u %d %d %d %d %d %d %d %d %d %d %d %llu %llu %llu %llu\n",
                        k,i,e.groups,e.entries,e.compact,e.paired,e.width,e.maxdst,e.mismatches,
                        e.active,e.charged,e.chunks,e.clip,dur(0,0),dur(1,0),dur(0,1),dur(1,1));
            }
            delete p;
            checkLens(cudaFree(a.data));checkLens(cudaFree(a.scratch));checkLens(cudaFree(a.pressure));
            for(int j=0;j<2;j++){if(k)checkLens(cudaFreeHost(a.host[j]));else checkLens(cudaFree(a.out[j]));}
            a={};
        }
    }
    checkLens(cudaSetDevice(old));
    if(!setup)bandsLens=0;
}
} // namespace basalt::kernels
