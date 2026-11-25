/* 珩速上下文算术编码器 —— C 版，与 上下文算术3.py / 算术解码.py bit-exact */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define HALF 0x80000000u
#define FQ   0x40000000u
#define TQ   0xC0000000u
#define NB 32
#define NCTX 250
#define NTOT (NCTX*NB)
static size_t g_last_bits = 0;
size_t hs_last_bits(void){ return g_last_bits; }

typedef struct {
    uint64_t low, high; uint32_t pending;
    uint8_t *buf; size_t pos, cap;
    uint8_t cur; int nbits;
} AE;

static void ae_init(AE *e, size_t cap){
    e->low=0; e->high=0xFFFFFFFFu; e->pending=0;
    e->pos=0; e->cap=cap; e->cur=0; e->nbits=0;
    e->buf=(uint8_t*)malloc(cap);
}
static void put_bit(AE *e, int b){
    e->cur=(uint8_t)((e->cur<<1)|(uint8_t)b); e->nbits++;
    if(e->nbits==8){ if(e->pos<e->cap) e->buf[e->pos++]=e->cur; e->cur=0; e->nbits=0; }
}
static void flush_byte(AE *e){
    if(e->nbits>0){ e->cur=(uint8_t)(e->cur<<(8-e->nbits)); if(e->pos<e->cap) e->buf[e->pos++]=e->cur; e->cur=0; e->nbits=0; }
}
static void out_bit(AE *e, int b){
    put_bit(e,b);
    int p=(int)e->pending;
    for(int i=0;i<p;i++) put_bit(e,1-b);
    e->pending=0;
}
static void ae_bit(AE *e, int p0, int b){
    uint64_t rng=e->high-e->low+1u;
    uint64_t bound=(rng*(uint64_t)p0)>>12;
    if(bound<1u) bound=1u;
    if(bound>=rng) bound=rng-1u;
    if(b==0) e->high=e->low+bound-1u;
    else e->low=e->low+bound;
    for(;;){
        if(e->high<HALF){ out_bit(e,0); }
        else if(e->low>=HALF){ out_bit(e,1); e->low-=HALF; e->high-=HALF; }
        else if(e->low>=FQ && e->high<TQ){ e->pending++; e->low-=FQ; e->high-=FQ; }
        else break;
        e->low=(e->low<<1)&0xFFFFFFFFu; e->high=((e->high<<1)|1u)&0xFFFFFFFFu;
    }
}
static int q5(int v){
    if(v<-6) return -2;
    if(v<-2) return -1;
    if(v<=2) return 0;
    if(v<=6) return 1;
    return 2;
}
static int enc_bin(AE *e, int32_t *N0, int32_t *N1, int idx, int bt){
    int32_t n0=N0[idx], n1=N1[idx];
    int p0=(int)(((int64_t)n0<<12)/(int64_t)(n0+n1));
    if(p0<1) p0=1; if(p0>4095) p0=4095;
    ae_bit(e,p0,bt);
    if(bt==0) N0[idx]=n0+1; else N1[idx]=n1+1;
    return 0;
}

/* 返回流字节数，out 需调用方分配 (n*n*5+64) */
size_t hs_encode(const uint8_t *g, int w, int h, int q, uint8_t *out){
    AE e; ae_init(&e, (size_t)w*h*5+64);
    int32_t *N0=(int32_t*)malloc(sizeof(int32_t)*NTOT);
    int32_t *N1=(int32_t*)malloc(sizeof(int32_t)*NTOT);
    for(int i=0;i<NTOT;i++){ N0[i]=1; N1[i]=1; }
    int16_t *rec=(int16_t*)malloc(sizeof(int16_t)*w*h);
    for(int y=0;y<h;y++){
        for(int x=0;x<w;x++){
            int pred;
            if(y==0) pred = (x>0)? rec[x-1] : 128;
            else if(x==0) pred = rec[(y-1)*w];
            else {
                int a=rec[y*w+x-1], b=rec[(y-1)*w+x], c=rec[(y-1)*w+x-1];
                pred = (c>=((a>b)?a:b)) ? ((a<b)?a:b) : ((c<=((a<b)?a:b)) ? ((a>b)?a:b) : a+b-c);
            }
            int ctx=0;
            if(y>0&&x>0){
                int d1=rec[(y-1)*w+x]-rec[(y-1)*w+x-1];
                int d2=rec[(y-1)*w+x-1]-rec[y*w+x-1];
                int d3=rec[y*w+x-1]-rec[(y-1)*w+x];
                int act=((abs(d1)+abs(d2)+abs(d3))>8)?1:0;
                ctx=(((q5(d1)+2)*5+(q5(d2)+2))*5+(q5(d3)+2))*2+act;
            }
            int val=(int)g[y*w+x];
            int rq=(int)nearbyint((double)(val-pred)/(double)q);
            int rv=pred+rq*q; if(rv<0) rv=0; if(rv>255) rv=255;
            rec[y*w+x]=(int16_t)rv;
            int k=0, t=rq<0?-rq:rq; while(t){ k++; t>>=1; }
            int kk=(k>12)?12:k;
            int base=ctx*NB;
            for(int i=0;i<=kk;i++){
                int idx=base+(i<12?i:12);
                int bt=(i<kk)?1:0;
                enc_bin(&e,N0,N1,idx,bt);
            }
            if(kk>1){
                for(int i=kk-2;i>=0;i--){
                    int idx=base+18+(i<7?i:7);
                    int bt=((rq<0?-rq:rq)>>i)&1;
                    enc_bin(&e,N0,N1,idx,bt);
                }
            }
            if(rq!=0){
                int idx=base+26;
                int bt=(rq<0)?1:0;
                enc_bin(&e,N0,N1,idx,bt);
            }
        }
    }
    e.pending++;
    if(e.low<FQ) out_bit(&e,0); else out_bit(&e,1);
    g_last_bits = e.pos*8 + e.nbits;
    flush_byte(&e);
    size_t len=e.pos;
    if(e.cap<len) len=e.cap;
    memcpy(out,e.buf,len);
    free(e.buf); free(N0); free(N1); free(rec);
    return len;
}

typedef struct {
    const uint8_t *buf; size_t pos; long bitpos;
} BD;
static int get_bit(BD *d){
    size_t byte=d->bitpos>>3; int off=7-(int)(d->bitpos&7);
    d->bitpos++;
    if(byte>=d->pos) return 0;
    return (d->buf[byte]>>off)&1;
}
static void ae_init_dec(uint64_t *low, uint64_t *high){
    *low=0; *high=0xFFFFFFFFu;
}
static int ae_bit_dec(BD *d, uint64_t *low, uint64_t *high, int p0, uint64_t *value){
    uint64_t rng=*high-*low+1u;
    uint64_t bound=(rng*(uint64_t)p0)>>12;
    if(bound<1u) bound=1u;
    if(bound>=rng) bound=rng-1u;
    int b;
    if(*value < *low+bound){ *high=*low+bound-1u; b=0; }
    else { *low=*low+bound; b=1; }
    for(;;){
        if(*high<HALF){ }
        else if(*low>=HALF){ *low-=HALF; *high-=HALF; *value-=HALF; }
        else if(*low>=FQ && *high<TQ){ *low-=FQ; *high-=FQ; *value-=FQ; }
        else break;
        *low=(*low<<1)&0xFFFFFFFFu; *high=((*high<<1)|1u)&0xFFFFFFFFu;
        *value=((*value<<1)|(uint64_t)get_bit(d))&0xFFFFFFFFu;
    }
    return b;
}
static int dec_bin(BD *d, uint64_t *low, uint64_t *high, uint64_t *value, int32_t *N0, int32_t *N1, int idx, int *bt){
    int32_t n0=N0[idx], n1=N1[idx];
    int p0=(int)(((int64_t)n0<<12)/(int64_t)(n0+n1));
    if(p0<1) p0=1; if(p0>4095) p0=4095;
    int b=ae_bit_dec(d,low,high,p0,value);
    if(b==0) N0[idx]=n0+1; else N1[idx]=n1+1;
    *bt=b;
    return 0;
}

void hs_decode(const uint8_t *stream, size_t len, int w, int h, int q, uint8_t *rec_out){
    BD d; d.buf=stream; d.pos=len; d.bitpos=0;
    uint64_t low, high, value=0;
    ae_init_dec(&low,&high);
    for(int i=0;i<32;i++) value=((value<<1)|(uint64_t)get_bit(&d))&0xFFFFFFFFu;
    int32_t *N0=(int32_t*)malloc(sizeof(int32_t)*NTOT);
    int32_t *N1=(int32_t*)malloc(sizeof(int32_t)*NTOT);
    for(int i=0;i<NTOT;i++){ N0[i]=1; N1[i]=1; }
    int16_t *rec=(int16_t*)malloc(sizeof(int16_t)*w*h);
    for(int y=0;y<h;y++){
        for(int x=0;x<w;x++){
            int pred;
            if(y==0) pred = (x>0)? rec[x-1] : 128;
            else if(x==0) pred = rec[(y-1)*w];
            else {
                int a=rec[y*w+x-1], b=rec[(y-1)*w+x], c=rec[(y-1)*w+x-1];
                pred = (c>=((a>b)?a:b)) ? ((a<b)?a:b) : ((c<=((a<b)?a:b)) ? ((a>b)?a:b) : a+b-c);
            }
            int ctx=0;
            if(y>0&&x>0){
                int d1=rec[(y-1)*w+x]-rec[(y-1)*w+x-1];
                int d2=rec[(y-1)*w+x-1]-rec[y*w+x-1];
                int d3=rec[y*w+x-1]-rec[(y-1)*w+x];
                int act=((abs(d1)+abs(d2)+abs(d3))>8)?1:0;
                ctx=(((q5(d1)+2)*5+(q5(d2)+2))*5+(q5(d3)+2))*2+act;
            }
            int base=ctx*NB, bt, kk=0, k=0;
            for(int i=0;i<=12;i++){
                int idx=base+(i<12?i:12);
                dec_bin(&d,&low,&high,&value,N0,N1,idx,&bt);
                if(bt==0){ kk=i; break; }
                kk=i+1;
            }
            if(kk>12) kk=12;
            int mag=0;
            if(kk>1){
                for(int i=kk-2;i>=0;i--){
                    int idx=base+18+(i<7?i:7);
                    dec_bin(&d,&low,&high,&value,N0,N1,idx,&bt);
                    mag=(mag<<1)|bt;
                }
                mag |= (1<<(kk-1));
            } else if(kk==1) mag=1;
            else mag=0;
            int rq=mag;
            if(kk>0||mag>0){
                int idx=base+26;
                dec_bin(&d,&low,&high,&value,N0,N1,idx,&bt);
                if(bt==1) rq=-rq;
            }
            int rv=pred+rq*q; if(rv<0) rv=0; if(rv>255) rv=255;
            rec[y*w+x]=(int16_t)rv;
            rec_out[y*w+x]=(uint8_t)rv;
        }
    }
    free(N0); free(N1); free(rec);
}
