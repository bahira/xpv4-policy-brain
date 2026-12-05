#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <immintrin.h>
#include <omp.h>

#define D_DIM 64
#define CHUNK_SZ 16
#define PAGE_CHUNKS 16
#define PAGE_SZ 256

static inline double now_ms(void){ struct timespec ts; clock_gettime(CLOCK_MONOTONIC,&ts); return ts.tv_sec*1000.0+ts.tv_nsec*1e-6; }
static inline uint64_t splitmix64(uint64_t *x){ uint64_t z=(*x+=0x9e3779b97f4a7c15ULL); z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL; z=(z^(z>>27))*0x94d049bb133111ebULL; return z^(z>>31); }
static inline float rand_uniform(uint64_t *s){ return (float)((splitmix64(s)>>40)*(1.0/16777216.0)); }
static inline float rand_normal(uint64_t *s){ float u1=rand_uniform(s); if(u1<1e-7f)u1=1e-7f; return sqrtf(-2.0f*logf(u1))*cosf(6.283185307f*rand_uniform(s)); }
static void *aligned_alloc64(size_t b){ void *p=NULL; if(posix_memalign(&p,64,b)!=0)return NULL; memset(p,0,b); return p; }
static inline int8_t clamp_i8(int v){ return v<-127?-127:(v>127?127:(int8_t)v); }

static inline float avx2_hsum_ps(__m256 v){
    __m128 lo=_mm256_castps256_ps128(v), hi=_mm256_extractf128_ps(v,1);
    lo=_mm_add_ps(lo,hi); __m128 shuf=_mm_movehdup_ps(lo), sums=_mm_add_ps(lo,shuf);
    shuf=_mm_movehl_ps(shuf,sums); return _mm_cvtss_f32(_mm_add_ss(sums,shuf));
}
static inline int32_t avx2_hsum_epi32(__m256i v){
    __m128i lo=_mm256_castsi256_si128(v), hi=_mm256_extracti128_si256(v,1);
    lo=_mm_add_epi32(lo,hi); lo=_mm_add_epi32(lo,_mm_shuffle_epi32(lo,_MM_SHUFFLE(1,0,3,2)));
    lo=_mm_add_epi32(lo,_mm_shuffle_epi32(lo,_MM_SHUFFLE(2,3,0,1))); return _mm_cvtsi128_si32(lo);
}
static inline float dot64_fp32(const float *a, const float *b){
    __m256 a0=_mm256_setzero_ps(), a1=_mm256_setzero_ps();
    for(int d=0;d<64;d+=16){
        a0=_mm256_fmadd_ps(_mm256_loadu_ps(a+d),_mm256_loadu_ps(b+d),a0);
        a1=_mm256_fmadd_ps(_mm256_loadu_ps(a+d+8),_mm256_loadu_ps(b+d+8),a1);
    }
    return avx2_hsum_ps(_mm256_add_ps(a0,a1));
}
static inline int32_t avx2_box_ub_dot(const __m256i q0,const __m256i q1,const __m256i q2,const __m256i q3,const __m256i n0,const __m256i n1,const int8_t *L,const int8_t *U){
    __m256i l0=_mm256_load_si256((const __m256i*)L), u0=_mm256_load_si256((const __m256i*)U), b0=_mm256_blendv_epi8(u0,l0,n0);
    __m256i l1=_mm256_load_si256((const __m256i*)(L+32)), u1=_mm256_load_si256((const __m256i*)(U+32)), b1=_mm256_blendv_epi8(u1,l1,n1);
    __m256i acc=_mm256_madd_epi16(q0,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(b0)));
    acc=_mm256_add_epi32(acc,_mm256_madd_epi16(q1,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(b0,1))));
    acc=_mm256_add_epi32(acc,_mm256_madd_epi16(q2,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(b1))));
    acc=_mm256_add_epi32(acc,_mm256_madd_epi16(q3,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(b1,1))));
    return avx2_hsum_epi32(acc);
}
static inline int32_t avx2_i8_dot(const __m256i q0,const __m256i q1,const __m256i q2,const __m256i q3,const int8_t *k){
    __m256i k0=_mm256_loadu_si256((const __m256i*)k), k1=_mm256_loadu_si256((const __m256i*)(k+32));
    __m256i acc=_mm256_madd_epi16(q0,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k0)));
    acc=_mm256_add_epi32(acc,_mm256_madd_epi16(q1,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k0,1))));
    acc=_mm256_add_epi32(acc,_mm256_madd_epi16(q2,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k1))));
    acc=_mm256_add_epi32(acc,_mm256_madd_epi16(q3,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k1,1))));
    return avx2_hsum_epi32(acc);
}
static inline __m128i avx2_i8_dot4(const __m256i q0,const __m256i q1,const __m256i q2,const __m256i q3,const int8_t *k){
    __m256i a0,a1,a2,a3;
    { __m256i k0=_mm256_load_si256((const __m256i*)(k)), k1=_mm256_load_si256((const __m256i*)(k+32));
      a0=_mm256_madd_epi16(q0,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k0)));
      a0=_mm256_add_epi32(a0,_mm256_madd_epi16(q1,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k0,1))));
      a0=_mm256_add_epi32(a0,_mm256_madd_epi16(q2,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k1))));
      a0=_mm256_add_epi32(a0,_mm256_madd_epi16(q3,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k1,1)))); }
    { __m256i k0=_mm256_load_si256((const __m256i*)(k+64)), k1=_mm256_load_si256((const __m256i*)(k+96));
      a1=_mm256_madd_epi16(q0,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k0)));
      a1=_mm256_add_epi32(a1,_mm256_madd_epi16(q1,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k0,1))));
      a1=_mm256_add_epi32(a1,_mm256_madd_epi16(q2,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k1))));
      a1=_mm256_add_epi32(a1,_mm256_madd_epi16(q3,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k1,1)))); }
    { __m256i k0=_mm256_load_si256((const __m256i*)(k+128)), k1=_mm256_load_si256((const __m256i*)(k+160));
      a2=_mm256_madd_epi16(q0,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k0)));
      a2=_mm256_add_epi32(a2,_mm256_madd_epi16(q1,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k0,1))));
      a2=_mm256_add_epi32(a2,_mm256_madd_epi16(q2,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k1))));
      a2=_mm256_add_epi32(a2,_mm256_madd_epi16(q3,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k1,1)))); }
    { __m256i k0=_mm256_load_si256((const __m256i*)(k+192)), k1=_mm256_load_si256((const __m256i*)(k+224));
      a3=_mm256_madd_epi16(q0,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k0)));
      a3=_mm256_add_epi32(a3,_mm256_madd_epi16(q1,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k0,1))));
      a3=_mm256_add_epi32(a3,_mm256_madd_epi16(q2,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k1))));
      a3=_mm256_add_epi32(a3,_mm256_madd_epi16(q3,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k1,1)))); }
    __m256i h01=_mm256_hadd_epi32(a0,a1), h23=_mm256_hadd_epi32(a2,a3), h=_mm256_hadd_epi32(h01,h23);
    return _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h,1));
}
static inline __m256 fast_exp256_ps(__m256 x){
    x=_mm256_max_ps(x,_mm256_set1_ps(-87.0f));
    const __m256 log2e=_mm256_set1_ps(1.44269504088896341f), c1=_mm256_set1_ps(0.693359375f), c2=_mm256_set1_ps(-2.12194440e-4f);
    __m256 fx=_mm256_round_ps(_mm256_mul_ps(x,log2e),_MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC);
    x=_mm256_fnmadd_ps(fx,c2,_mm256_fnmadd_ps(fx,c1,x));
    __m256 y=_mm256_set1_ps(1.9875691500E-4f);
    y=_mm256_fmadd_ps(y,x,_mm256_set1_ps(1.3981999507E-3f));
    y=_mm256_fmadd_ps(y,x,_mm256_set1_ps(8.3334519073E-3f));
    y=_mm256_fmadd_ps(y,x,_mm256_set1_ps(4.1665795894E-2f));
    y=_mm256_fmadd_ps(y,x,_mm256_set1_ps(1.6666665459E-1f));
    y=_mm256_fmadd_ps(y,x,_mm256_set1_ps(5.0000001201E-1f));
    y=_mm256_fmadd_ps(y,_mm256_mul_ps(x,x),x);
    y=_mm256_add_ps(y,_mm256_set1_ps(1.0f));
    __m256i emm0=_mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(fx),_mm256_set1_epi32(127)),23);
    return _mm256_mul_ps(y,_mm256_castsi256_ps(emm0));
}
static inline void avx2_accum_i8(float *acc,const int8_t *v,float sw_f){
    __m256 sw=_mm256_set1_ps(sw_f);
    for(int d=0;d<64;d+=16){
        __m128i vi=_mm_loadu_si128((const __m128i*)(v+d));
        _mm256_storeu_ps(acc+d,  _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vi)),sw,_mm256_loadu_ps(acc+d)));
        _mm256_storeu_ps(acc+d+8,_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(vi,8))),sw,_mm256_loadu_ps(acc+d+8)));
    }
}
static inline void avx2_scale_accum_i8(float *acc,float al_f,const int8_t *v,float sw_f){
    __m256 al=_mm256_set1_ps(al_f), sw=_mm256_set1_ps(sw_f);
    for(int d=0;d<64;d+=16){
        __m128i vi=_mm_loadu_si128((const __m128i*)(v+d));
        _mm256_storeu_ps(acc+d,  _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vi)),sw,_mm256_mul_ps(_mm256_loadu_ps(acc+d),al)));
        _mm256_storeu_ps(acc+d+8,_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(vi,8))),sw,_mm256_mul_ps(_mm256_loadu_ps(acc+d+8),al)));
    }
}

typedef struct { int16_t q_i16[D_DIM]; float qs, q_l2, q_l1_err; __m256i q0,q1,q2,q3,neg_lo,neg_hi; } PreparedQ;
static void prepare_q(const float *Q, PreparedQ *pq){
    float amax=1e-12f, n2=0; for(int d=0;d<D_DIM;d++){float a=fabsf(Q[d]); if(a>amax)amax=a; n2+=Q[d]*Q[d];}
    pq->q_l2=sqrtf(n2); float qs=amax/32767.0f, inv=32767.0f/amax, l1=0; int8_t nb[64];
    for(int d=0;d<D_DIM;d++){int v=(int)lrintf(Q[d]*inv); if(v>32767)v=32767; if(v<-32767)v=-32767; pq->q_i16[d]=(int16_t)v; nb[d]=(v<0)?-1:0; l1+=fabsf(Q[d]-v*qs);}
    pq->qs=qs; pq->q_l1_err=l1;
    pq->q0=_mm256_loadu_si256((const __m256i*)pq->q_i16); pq->q1=_mm256_loadu_si256((const __m256i*)(pq->q_i16+16));
    pq->q2=_mm256_loadu_si256((const __m256i*)(pq->q_i16+32)); pq->q3=_mm256_loadu_si256((const __m256i*)(pq->q_i16+48));
    pq->neg_lo=_mm256_loadu_si256((const __m256i*)nb); pq->neg_hi=_mm256_loadu_si256((const __m256i*)(nb+32));
}


typedef struct __attribute__((aligned(64))) {
    int8_t L_q[64], U_q[64], k_mean_i8[64], v_mean_i8[64];
    float scale, k_sc, v_sc, radius;
} PolicyPage;

typedef struct {
    int N, M2, P;
    PolicyPage *pages;
    int8_t *C_L_q, *C_U_q, *k_l2_i8, *v_l2_i8, *k_i8, *v_i8;
    float *C_scale, *k_l2_sc, *v_l2_sc, *C_radius, *k_sc, *v_sc;
    float *K_fp, *V_fp;
} PolicyBrain;

/* 64D lifted key: K[0..62] = feature, K[63] = -0.5*||feat||^2 */
static void encode_state(float x, float vx, float y, float vy, float regime_id, float *out_k){
    float n2 = 0.0f;
    for(int d=0; d<48; d+=4){
        float w = 0.35f;
        out_k[d+0] = w * x;
        out_k[d+1] = w * vx;
        out_k[d+2] = w * y;
        out_k[d+3] = w * vy;
        n2 += w*w*(x*x + vx*vx + y*y + vy*vy);
    }
    for(int d=48; d<63; d++){
        float val = 0.45f * regime_id;
        out_k[d] = val;
        n2 += val * val;
    }
    out_k[63] = -0.5f * n2;
}

static void build_policy_brain(int N, PolicyBrain *pb){
    pb->N=N; pb->M2=N/16; pb->P=N/256;
    pb->K_fp = aligned_alloc64((size_t)N*64*4);
    pb->V_fp = aligned_alloc64((size_t)N*64*4);

    #pragma omp parallel
    {
        uint64_t rng = 123456ULL + (uint64_t)omp_get_thread_num()*0x9e3779b97f4a7c15ULL;
        #pragma omp for schedule(static)
        for(int g=0; g<pb->M2; g++){
            float cx = 1.4f * (rand_uniform(&rng) - 0.5f);
            float cvx = 1.4f * (rand_uniform(&rng) - 0.5f);
            float cy = 1.4f * (rand_uniform(&rng) - 0.5f);
            float cvy = 1.4f * (rand_uniform(&rng) - 0.5f);
            for(int i=0;i<16;i++){
                int t = g*16+i;
                float x = cx + 0.02f*rand_normal(&rng), vx = cvx + 0.02f*rand_normal(&rng);
                float y = cy + 0.02f*rand_normal(&rng), vy = cvy + 0.02f*rand_normal(&rng);
                encode_state(x, vx, y, vy, 0.0f, &pb->K_fp[t*64]);
                float ux = -4.5f * x - 2.8f * vx;
                float uy = -4.5f * y - 2.8f * vy;
                pb->V_fp[t*64+0] = ux; pb->V_fp[t*64+1] = uy;
            }
        }
    }

    pb->pages = aligned_alloc64((size_t)pb->P*sizeof(PolicyPage));
    pb->C_L_q=aligned_alloc64((size_t)pb->M2*64); pb->C_U_q=aligned_alloc64((size_t)pb->M2*64); pb->C_scale=aligned_alloc64((size_t)pb->M2*4);
    pb->k_l2_i8=aligned_alloc64((size_t)pb->M2*64); pb->v_l2_i8=aligned_alloc64((size_t)pb->M2*64);
    pb->k_l2_sc=aligned_alloc64((size_t)pb->M2*4); pb->v_l2_sc=aligned_alloc64((size_t)pb->M2*4); pb->C_radius=aligned_alloc64((size_t)pb->M2*4);
    pb->k_i8=aligned_alloc64((size_t)N*64); pb->v_i8=aligned_alloc64((size_t)N*64);
    pb->k_sc=aligned_alloc64((size_t)pb->M2*4); pb->v_sc=aligned_alloc64((size_t)pb->M2*4);

    #pragma omp parallel for schedule(static)
    for(int p=0;p<pb->P;p++){
        float pm[64],pM[64],pkm[64]={0},pvm[64]={0}; for(int d=0;d<64;d++){pm[d]=1e30f;pM[d]=-1e30f;}
        for(int pc=0;pc<16;pc++){
            int g=p*16+pc; float cm[64],cM[64],sk[64]={0},sv[64]={0},va=1e-12f;
            for(int d=0;d<64;d++){cm[d]=1e30f;cM[d]=-1e30f;}
            for(int i=0;i<16;i++){int t=g*16+i;for(int d=0;d<64;d++){float kv=pb->K_fp[t*64+d],vv=pb->V_fp[t*64+d];if(kv<cm[d])cm[d]=kv;if(kv>cM[d])cM[d]=kv;if(fabsf(vv)>va)va=fabsf(vv);sk[d]+=kv;sv[d]+=vv;}}
            float ca=1e-12f;for(int d=0;d<64;d++){if(cm[d]<pm[d])pm[d]=cm[d];if(cM[d]>pM[d])pM[d]=cM[d];float a=fabsf(cm[d])>fabsf(cM[d])?fabsf(cm[d]):fabsf(cM[d]);if(a>ca)ca=a;}
            float csc=ca/127.0f,ic=127.0f/ca,vsc=va/127.0f,iv=127.0f/va;
            pb->C_scale[g]=csc; pb->k_sc[g]=csc; pb->v_sc[g]=vsc;
            for(int d=0;d<64;d++){pb->C_L_q[g*64+d]=clamp_i8((int)floorf(cm[d]*ic));pb->C_U_q[g*64+d]=clamp_i8((int)ceilf(cM[d]*ic));}
            for(int i=0;i<16;i++){int t=g*16+i;for(int d=0;d<64;d++){pb->k_i8[t*64+d]=clamp_i8((int)lrintf(pb->K_fp[t*64+d]*ic));pb->v_i8[t*64+d]=clamp_i8((int)lrintf(pb->V_fp[t*64+d]*iv));}}
            float ka=1e-12f,va2=1e-12f;for(int d=0;d<64;d++){sk[d]*=0.0625f;sv[d]*=0.0625f;pkm[d]+=sk[d];pvm[d]+=sv[d];if(fabsf(sk[d])>ka)ka=fabsf(sk[d]);if(fabsf(sv[d])>va2)va2=fabsf(sv[d]);}
            float k2=ka/127.0f,v2=va2/127.0f,ik2=127.0f/ka,iv2=127.0f/va2,qm[64]; pb->k_l2_sc[g]=k2; pb->v_l2_sc[g]=v2;
            for(int d=0;d<64;d++){int8_t qv=clamp_i8((int)lrintf(sk[d]*ik2));pb->k_l2_i8[g*64+d]=qv;qm[d]=qv*k2;pb->v_l2_i8[g*64+d]=clamp_i8((int)lrintf(sv[d]*iv2));}
            float mr=0;for(int i=0;i<16;i++){int t=g*16+i;float r=0;for(int d=0;d<64;d++){float df=pb->K_fp[t*64+d]-qm[d];r+=df*df;}if(r>mr)mr=r;} pb->C_radius[g]=sqrtf(mr);
        }
        PolicyPage *sp=&pb->pages[p];
        float pa=1e-12f;for(int d=0;d<64;d++){float a=fabsf(pm[d])>fabsf(pM[d])?fabsf(pm[d]):fabsf(pM[d]);if(a>pa)pa=a;}
        float psc=pa/127.0f,ip=127.0f/pa; sp->scale=psc;
        for(int d=0;d<64;d++){sp->L_q[d]=clamp_i8((int)floorf(pm[d]*ip));sp->U_q[d]=clamp_i8((int)ceilf(pM[d]*ip));}
        float pka=1e-12f,pva=1e-12f;for(int d=0;d<64;d++){pkm[d]*=0.0625f;pvm[d]*=0.0625f;if(fabsf(pkm[d])>pka)pka=fabsf(pkm[d]);if(fabsf(pvm[d])>pva)pva=fabsf(pvm[d]);}
        float pksc=pka/127.0f,pvsc=pva/127.0f,ipk=127.0f/pka,ipv=127.0f/pva,pqm[64]; sp->k_sc=pksc; sp->v_sc=pvsc;
        for(int d=0;d<64;d++){int8_t qv=clamp_i8((int)lrintf(pkm[d]*ipk));sp->k_mean_i8[d]=qv;pqm[d]=qv*pksc;sp->v_mean_i8[d]=clamp_i8((int)lrintf(pvm[d]*ipv));}
        float mr=0;for(int i=0;i<256;i++){int t=p*256+i;float r=0;for(int d=0;d<64;d++){float df=pb->K_fp[t*64+d]-pqm[d];r+=df*df;}if(r>mr)mr=r;} sp->radius=sqrtf(mr);
    }
}

/* Surgical 1-chunk live patch: update 1 chunk + its parent SuperPage without rebuilding 1M entries */
static double live_patch_chunk(PolicyBrain *pb, int g, const float *new_K16, const float *new_V16){
    double t0 = now_ms();
    memcpy(&pb->K_fp[g*16*64], new_K16, 16*64*4);
    memcpy(&pb->V_fp[g*16*64], new_V16, 16*64*4);

    float cm[64], cM[64], sk[64]={0}, sv[64]={0}, va=1e-12f;
    for(int d=0;d<64;d++){cm[d]=1e30f; cM[d]=-1e30f;}
    for(int i=0;i<16;i++){
        int t=g*16+i;
        for(int d=0;d<64;d++){
            float kv=pb->K_fp[t*64+d], vv=pb->V_fp[t*64+d];
            if(kv<cm[d])cm[d]=kv; if(kv>cM[d])cM[d]=kv;
            if(fabsf(vv)>va)va=fabsf(vv); sk[d]+=kv; sv[d]+=vv;
        }
    }
    float ca=1e-12f; for(int d=0;d<64;d++){float a=fabsf(cm[d])>fabsf(cM[d])?fabsf(cm[d]):fabsf(cM[d]); if(a>ca)ca=a;}
    float csc=ca/127.0f, ic=127.0f/ca, vsc=va/127.0f, iv=127.0f/va;
    pb->C_scale[g]=csc; pb->k_sc[g]=csc; pb->v_sc[g]=vsc;
    for(int d=0;d<64;d++){pb->C_L_q[g*64+d]=clamp_i8((int)floorf(cm[d]*ic)); pb->C_U_q[g*64+d]=clamp_i8((int)ceilf(cM[d]*ic));}
    for(int i=0;i<16;i++){int t=g*16+i;for(int d=0;d<64;d++){pb->k_i8[t*64+d]=clamp_i8((int)lrintf(pb->K_fp[t*64+d]*ic)); pb->v_i8[t*64+d]=clamp_i8((int)lrintf(pb->V_fp[t*64+d]*iv));}}
    float ka=1e-12f, va2=1e-12f; for(int d=0;d<64;d++){sk[d]*=0.0625f;sv[d]*=0.0625f;if(fabsf(sk[d])>ka)ka=fabsf(sk[d]);if(fabsf(sv[d])>va2)va2=fabsf(sv[d]);}
    float k2=ka/127.0f,v2=va2/127.0f,ik2=127.0f/ka,iv2=127.0f/va2,qm[64]; pb->k_l2_sc[g]=k2; pb->v_l2_sc[g]=v2;
    for(int d=0;d<64;d++){int8_t qv=clamp_i8((int)lrintf(sk[d]*ik2));pb->k_l2_i8[g*64+d]=qv;qm[d]=qv*k2;pb->v_l2_i8[g*64+d]=clamp_i8((int)lrintf(sv[d]*iv2));}
    float mr=0;for(int i=0;i<16;i++){int t=g*16+i;float r=0;for(int d=0;d<64;d++){float df=pb->K_fp[t*64+d]-qm[d];r+=df*df;}if(r>mr)mr=r;} pb->C_radius[g]=sqrtf(mr);

    int p = g >> 4;
    PolicyPage *sp = &pb->pages[p];
    float pm[64], pM[64], pkm[64]={0}, pvm[64]={0}; for(int d=0;d<64;d++){pm[d]=1e30f; pM[d]=-1e30f;}
    for(int i=0;i<256;i++){
        int t = p*256+i;
        for(int d=0;d<64;d++){
            float kv=pb->K_fp[t*64+d], vv=pb->V_fp[t*64+d];
            if(kv<pm[d])pm[d]=kv; if(kv>pM[d])pM[d]=kv; pkm[d]+=kv; pvm[d]+=vv;
        }
    }
    float pa=1e-12f;for(int d=0;d<64;d++){float a=fabsf(pm[d])>fabsf(pM[d])?fabsf(pm[d]):fabsf(pM[d]);if(a>pa)pa=a;}
    float psc=pa/127.0f,ip=127.0f/pa; sp->scale=psc;
    for(int d=0;d<64;d++){sp->L_q[d]=clamp_i8((int)floorf(pm[d]*ip));sp->U_q[d]=clamp_i8((int)ceilf(pM[d]*ip));}
    float pka=1e-12f,pva=1e-12f;for(int d=0;d<64;d++){pkm[d]*=(1.0f/256.0f);pvm[d]*=(1.0f/256.0f);if(fabsf(pkm[d])>pka)pka=fabsf(pkm[d]);if(fabsf(pvm[d])>pva)pva=fabsf(pvm[d]);}
    float pksc=pka/127.0f,pvsc=pva/127.0f,ipk=127.0f/pka,ipv=127.0f/pva,pqm[64]; sp->k_sc=pksc; sp->v_sc=pvsc;
    for(int d=0;d<64;d++){int8_t qv=clamp_i8((int)lrintf(pkm[d]*ipk));sp->k_mean_i8[d]=qv;pqm[d]=qv*pksc;sp->v_mean_i8[d]=clamp_i8((int)lrintf(pvm[d]*ipv));}
    float mrp=0;for(int i=0;i<256;i++){int t=p*256+i;float r=0;for(int d=0;d<64;d++){float df=pb->K_fp[t*64+d]-pqm[d];r+=df*df;}if(r>mrp)mrp=r;} sp->radius=sqrtf(mrp);
    return now_ms() - t0;
}

static void query_policy_xpv4(const PolicyBrain *pb, const float *q_feat, float beta,
                              float *out_ux, float *out_uy, int *out_ck)
{
    float Q[64]; for(int d=0;d<63;d++) Q[d] = beta * 8.0f * q_feat[d];
    Q[63] = beta * 8.0f;
    PreparedQ pq; prepare_q(Q, &pq);
    const float base_mult = pq.qs * 0.125f, q_err_slack = pq.q_l1_err * 127.0f * 0.125f, q_ball_mult = pq.q_l2 * 0.125f;
    const float ln16 = 2.772588722f, ln256 = 5.545177444f, delta_cut = 5.0f;

    int P = pb->P, mt = omp_get_max_threads();
    float *page_ub = alloca((size_t)P*4), *page_l3 = alloca((size_t)P*4);
    int *tti = alloca((size_t)mt*8*4); float *ttv = alloca((size_t)mt*8*4);
    float *tm = alloca((size_t)mt*4); double *tl = alloca((size_t)mt*8);
    float *tacc = aligned_alloc64((size_t)mt*256);
    float m_best = -1e30f, thresh=0, thresh_l2=0, thresh_zero=0;
    int ck = 0;

    #pragma omp parallel reduction(+:ck)
    {
        int tid=omp_get_thread_num(), nthr=omp_get_num_threads();
        int *li=&tti[tid*8]; float *lv=&ttv[tid*8];
        for(int k=0;k<8;k++){li[k]=0;lv[k]=-1e30f;}
        #pragma omp for schedule(static) nowait
        for(int p=0;p<P;p++){
            const PolicyPage *sp=&pb->pages[p]; float psc=sp->scale;
            float ub_box=(float)avx2_box_ub_dot(pq.q0,pq.q1,pq.q2,pq.q3,pq.neg_lo,pq.neg_hi,sp->L_q,sp->U_q)*base_mult*psc+q_err_slack*psc;
            float l3_s=(float)avx2_i8_dot(pq.q0,pq.q1,pq.q2,pq.q3,sp->k_mean_i8)*base_mult*sp->k_sc;
            page_l3[p]=l3_s;
            float ub_ball=l3_s+q_err_slack*sp->k_sc+q_ball_mult*sp->radius;
            float ub=(ub_box<ub_ball)?ub_box:ub_ball; page_ub[p]=ub;
            if(ub>lv[7]){int pos=7;while(pos>0&&ub>lv[pos-1]){lv[pos]=lv[pos-1];li[pos]=li[pos-1];pos--;}lv[pos]=ub;li[pos]=p;}
        }
        #pragma omp barrier
        #pragma omp single
        {
            int t8[8]={0}; float v8[8]; for(int k=0;k<8;k++)v8[k]=-1e30f;
            for(int t=0;t<nthr;t++)for(int k=0;k<8;k++){float u=ttv[t*8+k];int id=tti[t*8+k];if(u>v8[7]){int pos=7;while(pos>0&&u>v8[pos-1]){v8[pos]=v8[pos-1];t8[pos]=t8[pos-1];pos--;}v8[pos]=u;t8[pos]=id;}}
            for(int i=0;i<8;i++){int p=t8[i];if(p>=P)continue;for(int pc=0;pc<16;pc++){int g=p*16+pc;float csc=pb->C_scale[g];
                float ub_box=(float)avx2_box_ub_dot(pq.q0,pq.q1,pq.q2,pq.q3,pq.neg_lo,pq.neg_hi,&pb->C_L_q[g*64],&pb->C_U_q[g*64])*base_mult*csc+q_err_slack*csc;
                float l2_s=(float)avx2_i8_dot(pq.q0,pq.q1,pq.q2,pq.q3,&pb->k_l2_i8[g*64])*base_mult*pb->k_l2_sc[g];
                if((ub_box<l2_s+q_err_slack*pb->k_l2_sc[g]+q_ball_mult*pb->C_radius[g]?ub_box:l2_s+q_err_slack*pb->k_l2_sc[g]+q_ball_mult*pb->C_radius[g])<m_best-delta_cut)continue;
                for(int j=0;j<16;j++){int t=g*16+j;float s=(float)avx2_i8_dot(pq.q0,pq.q1,pq.q2,pq.q3,&pb->k_i8[t*64])*base_mult*csc;if(s>m_best)m_best=s;}}}
            thresh=m_best-delta_cut; thresh_l2=m_best-(delta_cut+7.0f); thresh_zero=m_best-21.0f;
#ifdef XP_EXACT
            /* exact mode: coarse-grain/skip only where 256*exp(ub-m) < 2e-7 is provably negligible */
            thresh = thresh_l2 = thresh_zero = m_best - 21.0f;
#endif
        }
        float m=-1e30f; double l=0; float acc[64]={0};
        #pragma omp for schedule(dynamic,32) nowait
        for(int p=0;p<P;p++){
            float pub=page_ub[p]; if(pub<thresh_zero)continue;
            if(pub<thresh_l2){const PolicyPage *sp=&pb->pages[p]; float s=page_l3[p]+ln256;
                if(s>m){float al=(l==0)?0:expf(m-s);avx2_scale_accum_i8(acc,al,sp->v_mean_i8,sp->v_sc);l=l*al+1;m=s;}
                else{float w=expf(s-m);avx2_accum_i8(acc,sp->v_mean_i8,w*sp->v_sc);l+=w;}
                continue;
            }
            if(pub<thresh){
                for(int pc=0;pc<16;pc++){int g=p*16+pc;float s=(float)avx2_i8_dot(pq.q0,pq.q1,pq.q2,pq.q3,&pb->k_l2_i8[g*64])*base_mult*pb->k_l2_sc[g]+ln16;
                    if(s>m){float al=(l==0)?0:expf(m-s);avx2_scale_accum_i8(acc,al,&pb->v_l2_i8[g*64],pb->v_l2_sc[g]);l=l*al+1;m=s;}
                    else{float w=expf(s-m);avx2_accum_i8(acc,&pb->v_l2_i8[g*64],w*pb->v_l2_sc[g]);l+=w;}}
                continue;
            }
            for(int pc=0;pc<16;pc++){
                int g=p*16+pc; float csc=pb->C_scale[g];
                float ub_box=(float)avx2_box_ub_dot(pq.q0,pq.q1,pq.q2,pq.q3,pq.neg_lo,pq.neg_hi,&pb->C_L_q[g*64],&pb->C_U_q[g*64])*base_mult*csc+q_err_slack*csc;
                float l2_s=(float)avx2_i8_dot(pq.q0,pq.q1,pq.q2,pq.q3,&pb->k_l2_i8[g*64])*base_mult*pb->k_l2_sc[g];
                float ub_ball=l2_s+q_err_slack*pb->k_l2_sc[g]+q_ball_mult*pb->C_radius[g];
                if((ub_box<ub_ball?ub_box:ub_ball)<thresh){
                    float s=l2_s+ln16;
                    if(s>m){float al=(l==0)?0:expf(m-s);avx2_scale_accum_i8(acc,al,&pb->v_l2_i8[g*64],pb->v_l2_sc[g]);l=l*al+1;m=s;}
                    else{float w=expf(s-m);avx2_accum_i8(acc,&pb->v_l2_i8[g*64],w*pb->v_l2_sc[g]);l+=w;}
                } else {
                    ck++;
#ifdef XP_FP32_RERANK
                    int bt_ex = g*16;
                    for(int i=0;i<16;i++){
                        int t = bt_ex + i;
                        float s = dot64_fp32(Q, &pb->K_fp[t*64]) * 0.125f;
                        if(s>m){float al=(l==0)?0:expf(m-s); acc[0]*=al; acc[1]*=al; l*=al; m=s;}
                        float w = expf(s - m);
                        acc[0] += w * pb->V_fp[t*64+0];
                        acc[1] += w * pb->V_fp[t*64+1];
                        l += w;
                    }
#else
                    __m256 scale_v=_mm256_set1_ps(base_mult*csc); int bt=g*16; float vsc=pb->v_sc[g];
                    __m128i d0=avx2_i8_dot4(pq.q0,pq.q1,pq.q2,pq.q3,&pb->k_i8[(bt+0)*64]);
                    __m128i d1=avx2_i8_dot4(pq.q0,pq.q1,pq.q2,pq.q3,&pb->k_i8[(bt+4)*64]);
                    __m128i d2=avx2_i8_dot4(pq.q0,pq.q1,pq.q2,pq.q3,&pb->k_i8[(bt+8)*64]);
                    __m128i d3=avx2_i8_dot4(pq.q0,pq.q1,pq.q2,pq.q3,&pb->k_i8[(bt+12)*64]);
                    __m256 s0=_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_set_m128i(d1,d0)),scale_v);
                    __m256 s1=_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_set_m128i(d3,d2)),scale_v);
                    float sb[16] __attribute__((aligned(32))); _mm256_store_ps(sb,s0); _mm256_store_ps(sb+8,s1);
                    float cmax=-1e30f; for(int i=0;i<16;i++) if(sb[i]>cmax) cmax=sb[i];
                    float new_m=(cmax>m)?cmax:m; __m256 vm=_mm256_set1_ps(new_m);
                    __m256 w0=fast_exp256_ps(_mm256_sub_ps(s0,vm)), w1=fast_exp256_ps(_mm256_sub_ps(s1,vm));
                    float wb[16] __attribute__((aligned(32))); _mm256_store_ps(wb,w0); _mm256_store_ps(wb+8,w1);
                    if(cmax>m && l>0.0){float al=expf(m-new_m); __m256 val=_mm256_set1_ps(al); for(int d=0;d<64;d+=8)_mm256_storeu_ps(acc+d,_mm256_mul_ps(_mm256_loadu_ps(acc+d),val)); l*=al;}
                    m=new_m; l+=(double)avx2_hsum_ps(_mm256_add_ps(w0,w1));
                    for(int i=0;i<16;i++){
                        acc[0] += wb[i] * ((float)pb->v_i8[(bt+i)*64+0] * vsc);
                        acc[1] += wb[i] * ((float)pb->v_i8[(bt+i)*64+1] * vsc);
                    }
#endif
                }
            }
        }
        tm[tid]=m; tl[tid]=l; tacc[tid*64+0]=acc[0]; tacc[tid*64+1]=acc[1];
    }
    int nt=omp_get_max_threads(); float gm=-1e30f; for(int i=0;i<nt;i++) if(tl[i]>0&&tm[i]>gm)gm=tm[i];
    double gl=0, g0=0, g1=0;
    for(int i=0;i<nt;i++){if(tl[i]==0)continue;float w=expf(tm[i]-gm);gl+=tl[i]*w;g0+=w*tacc[i*64+0];g1+=w*tacc[i*64+1];}
    *out_ux = (float)(g0/gl); *out_uy = (float)(g1/gl); *out_ck = ck;
    free(tacc);
}

/* Brute-force softmax mean over ALL N experiences, same lifted RBF kernel */
static void query_policy_bf(const PolicyBrain *pb, const float *q_feat, float beta, float *out_ux, float *out_uy){
    float Q[64]; for(int d=0;d<63;d++) Q[d] = beta*8.0f*q_feat[d]; Q[63] = beta*8.0f;
    float mx=-1e30f;
    for(int t=0;t<pb->N;t++){ float s=dot64_fp32(Q,&pb->K_fp[t*64])*0.125f; if(s>mx)mx=s; }
    double sw=0, sx=0, sy=0;
    for(int t=0;t<pb->N;t++){ float s=dot64_fp32(Q,&pb->K_fp[t*64])*0.125f; double w=exp((double)(s-mx)); sw+=w; sx+=w*pb->V_fp[t*64+0]; sy+=w*pb->V_fp[t*64+1]; }
    *out_ux=(float)(sx/sw); *out_uy=(float)(sy/sw);
}

/* Brute force over the ENGINE'S OWN int8 representation (same q/k scales as the exact L0 path) */
static inline int32_t dot_i16_i8_64(const int16_t *q, const int8_t *k){
    return avx2_i8_dot(_mm256_loadu_si256((const __m256i*)q), _mm256_loadu_si256((const __m256i*)(q+16)),
                       _mm256_loadu_si256((const __m256i*)(q+32)), _mm256_loadu_si256((const __m256i*)(q+48)), k);
}
static void query_policy_bf_i8(const PolicyBrain *pb, const float *q_feat, float beta, float *out_ux, float *out_uy){
    float Q[64]; for(int d=0;d<63;d++) Q[d]=beta*8.0f*q_feat[d]; Q[63]=beta*8.0f;
    PreparedQ pq; prepare_q(Q,&pq);
    float base_mult = pq.qs*0.125f;
    float mx=-1e30f;
    for(int t=0;t<pb->N;t++){ int g=t>>4; float s=(float)dot_i16_i8_64(pq.q_i16,&pb->k_i8[t*64])*base_mult*pb->C_scale[g]; if(s>mx)mx=s; }
    double sw=0,sx=0,sy=0;
    for(int t=0;t<pb->N;t++){ int g=t>>4; float s=(float)dot_i16_i8_64(pq.q_i16,&pb->k_i8[t*64])*base_mult*pb->C_scale[g];
        double w=exp((double)(s-mx)); float vsc=pb->v_sc[g]; sw+=w; sx+=w*((float)pb->v_i8[t*64+0]*vsc); sy+=w*((float)pb->v_i8[t*64+1]*vsc); }
    *out_ux=(float)(sx/sw); *out_uy=(float)(sy/sw);
}

int main(int argc, char **argv){
    int smoke = (argc > 1 && strcmp(argv[1], "smoke") == 0);
    int N = smoke ? 8192 : 1048576;
    PolicyBrain pb; build_policy_brain(N, &pb);

    printf("=== 1M-EXPERIENCE WEIGHTLESS PHYSICS CONTROL BRAIN (N=%d) ===\n", N);

    float x = 0.60f, vx = 0.15f, y = -0.50f, vy = -0.10f;
    const float dt = 0.02f;
    double tot_ctrl_ms = 0, min_ctrl_ms = 1e9;
    int steps = smoke ? 20 : 120;
    float q_feat[64]; int ck = 0;

    for(int s=0; s<steps; s++){
        encode_state(x, vx, y, vy, 0.0f, q_feat);
        float ux, uy;
        double t0 = now_ms();
        query_policy_xpv4(&pb, q_feat, 16.0f, &ux, &uy, &ck);
        double cdt = now_ms() - t0;
        if(cdt < min_ctrl_ms) min_ctrl_ms = cdt;
        tot_ctrl_ms += cdt;

        float ax = 2.5f * x + ux;
        float ay = 2.5f * y + uy;
        vx += ax * dt; x += vx * dt;
        vy += ay * dt; y += vy * dt;
    }
    float err_normal = sqrtf(x*x + y*y);
    printf("Phase A (Normal Flight, %d steps): Initial_Err=0.7810 -> Final_Err=%.4f | Control Latency: min=%.3fms avg=%.3fms (%.0f Hz)\n",
           steps, err_normal, min_ctrl_ms, tot_ctrl_ms/steps, 1000.0/min_ctrl_ms);

    float new_K[16*64], new_V[16*64];
    int patch_chunk = smoke ? 250 : 46387;
    for(int i=0;i<16;i++){
        float px = 0.40f + 0.02f*(float)i;
        encode_state(px, 0.0f, -px, 0.0f, 3.5f, &new_K[i*64]);
        memset(&new_V[i*64], 0, 256);
        new_V[i*64+0] = +4.5f * px;
        new_V[i*64+1] = +4.5f * (-px);
    }
    double patch_ms = live_patch_chunk(&pb, patch_chunk, new_K, new_V);

    x = 0.55f; vx = 0.0f; y = -0.55f; vy = 0.0f;
    float ux_fix=0, uy_fix=0;
    encode_state(x, vx, y, vy, 3.5f, q_feat);
    query_policy_xpv4(&pb, q_feat, 16.0f, &ux_fix, &uy_fix, &ck);
    float bfx=0, bfy=0; query_policy_bf(&pb, q_feat, 16.0f, &bfx, &bfy);
    float bix=0, biy=0; query_policy_bf_i8(&pb, q_feat, 16.0f, &bix, &biy);

    encode_state(0.55f, 0.0f, -0.55f, 0.0f, 0.0f, q_feat);
    float ux_norm=0, uy_norm=0;
    query_policy_xpv4(&pb, q_feat, 16.0f, &ux_norm, &uy_norm, &ck);
    float bnx=0, bny=0; query_policy_bf(&pb, q_feat, 16.0f, &bnx, &bny);

    printf("Phase B (Unseen Reversed Actuator): Live 1-Chunk Patch Time = %.4f ms (%.1f us)\n", patch_ms, patch_ms*1000.0);
    printf("  Adapted Control (regime 3.5, x=+0.55, y=-0.55): XP ux=%+.3f uy=%+.3f | brute-force FP32 ux=%+.3f uy=%+.3f | brute-force INT8 ux=%+.3f uy=%+.3f\n", ux_fix, uy_fix, bfx, bfy, bix, biy);
    printf("  Zero-Forgetting (regime 0.0):                      XP ux=%+.3f uy=%+.3f | brute-force ux=%+.3f uy=%+.3f\n", ux_norm, uy_norm, bnx, bny);

    free(pb.K_fp); free(pb.V_fp); free(pb.pages); free(pb.C_L_q); free(pb.C_U_q);
    free(pb.k_l2_i8); free(pb.v_l2_i8); free(pb.k_i8); free(pb.v_i8);
    free(pb.C_scale); free(pb.k_l2_sc); free(pb.v_l2_sc); free(pb.C_radius); free(pb.k_sc); free(pb.v_sc);
    return 0;
}
