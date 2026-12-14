#pragma once
#include <arm_neon.h>
#include <cmath>
#include <algorithm>
#include <cstdint>

namespace m7 {
using V = float32x4_t;
inline V lo(V a, V b) { return vminq_f32(a,b); }
inline V hi(V a, V b) { return vmaxq_f32(a,b); }
inline void order(V& a, V& b) {
  const V t = lo(a,b);
  b=hi(a,b);
  a=t;
}
inline V clamp(V x, V lower, V upper) {
  return hi(lower, lo(x,upper));
}

// Independent seven-input median net, Bert Dobbelaere N7L13D6.
inline V single(const float* p) {
  V a=vld1q_f32(p), b=vld1q_f32(p+1), c=vld1q_f32(p+2), d=vld1q_f32(p+3);
  V e=vld1q_f32(p+4), f=vld1q_f32(p+5), g=vld1q_f32(p+6);
  order(a,g); order(b,c); order(d,e);
  order(a,c); order(b,e); order(d,f);
  order(a,b); order(c,f); order(e,g);
  order(b,d); order(c,e);
  order(d,e); order(c,d);
  return d;
}

// Interior six central ranks from Bert Dobbelaere N6L10D4.
inline void core(V& a,V& b,V& c,V& d,V& e,V& f) {
  order(a,b); order(e,f);
  order(a,f); order(b,d); order(c,e);
  order(a,c); order(b,e); order(d,f);
  order(b,c); order(d,e);
}

// Three sorted pairs, upper two ranks on the left and lower two on the right.
// Sorting the first two values before admitting the third lets us use the
// AlphaDev swap shortcut for each extreme in one min or max.
template<bool shortcut>
inline void triple(V a, V b, V c, V d, V e, V f, V& lower, V& upper) {
  order(a,b); order(c,d); order(e,f);
  order(a,c); order(b,d);
  const V mid_lo=hi(a,lo(c,e));
  const V mid_hi=lo(d,hi(b,f));
  const V max_lo=shortcut?hi(c,e):hi(a,hi(c,e));
  const V min_hi=shortcut?lo(b,f):lo(d,lo(b,f));
  lower=hi(mid_lo,lo(max_lo,min_hi));
  upper=lo(mid_hi,hi(max_lo,min_hi));
}

template<int impl>
inline void dual(const float* p, float* out) {
  // Lanes process consecutive pairs of windows even though the points
  // within a vector are two samples apart.
  const auto u = vld2q_f32(p);
  const auto v = vld2q_f32(p+7);
  V a=u.val[1], b=vld2q_f32(p+2).val[0], c=vld2q_f32(p+2).val[1];
  const auto w=vld2q_f32(p+4);
  V d=w.val[0],e=w.val[1],f=vld2q_f32(p+6).val[0];
  V lower,upper;
  if constexpr (impl==1) { core(a,b,c,d,e,f); order(c,d); lower=c; upper=d; }
  else triple<impl==2>(a,b,c,d,e,f,lower,upper);
  const float32x4x2_t answer={{clamp(u.val[0],lower,upper),clamp(v.val[0],lower,upper)}};
  vst2q_f32(out,answer);
}

template<bool shortcut>
inline void shifted(const float* p,float* out) {
  // Blocks of adjacent pairs 1-2, 3-4 ... 13-14. Rotate the middle
  // pair lanes instead of re-reading and comparing them a second time.
  auto u=vld2q_f32(p+1),w=vld2q_f32(p+9);
  V right=vextq_f32(u.val[0],w.val[0],3);
  V left=vld2q_f32(p).val[0];
  order(u.val[0],u.val[1]); order(w.val[0],w.val[1]);
  V a=u.val[0], b=u.val[1];
  V c=vextq_f32(a,w.val[0],1),d=vextq_f32(b,w.val[1],1);
  V e=vextq_f32(a,w.val[0],2),f=vextq_f32(b,w.val[1],2);
  order(a,c); order(b,d);
  const V middle_lo=hi(a,lo(c,e));
  const V middle_hi=lo(d,hi(b,f));
  const V max_lo=shortcut?hi(c,e):hi(a,hi(c,e));
  const V min_hi=shortcut?lo(b,f):lo(d,lo(b,f));
  const V lower=hi(middle_lo,lo(max_lo,min_hi));
  const V upper=lo(middle_hi,hi(max_lo,min_hi));
  const float32x4x2_t answer={{clamp(left,lower,upper),clamp(right,lower,upper)}};
  vst2q_f32(out,answer);
}

template<bool shortcut>
inline int64_t rolling(const float* p,float* out,int64_t n) {
  int64_t j=4;
  auto raw=vld2q_f32(p+j-2);
  V a=lo(raw.val[0],raw.val[1]), b=hi(raw.val[0],raw.val[1]);
  V rawleft=vld2q_f32(p+j-3).val[0];
  for(;j+14<=n;j+=8) {
    const auto next=vld2q_f32(p+j+6);
    const V right=vextq_f32(raw.val[0],next.val[0],3);
    const V nx=lo(next.val[0],next.val[1]), ny=hi(next.val[0],next.val[1]);
    V c=vextq_f32(a,nx,1),d=vextq_f32(b,ny,1);
    V e=vextq_f32(a,nx,2),f=vextq_f32(b,ny,2);
    order(a,c); order(b,d);
    const V middle_lo=hi(a,lo(c,e));
    const V middle_hi=lo(d,hi(b,f));
    const V max_lo=shortcut?hi(c,e):hi(a,hi(c,e));
    const V min_hi=shortcut?lo(b,f):lo(d,lo(b,f));
    const V lower=hi(middle_lo,lo(max_lo,min_hi));
    const V upper=lo(middle_hi,hi(max_lo,min_hi));
    const float32x4x2_t answer={{clamp(rawleft,lower,upper),clamp(right,lower,upper)}};
    vst2q_f32(out+j,answer);
    rawleft=vextq_f32(raw.val[1],next.val[1],3);
    a=nx; b=ny; raw=next;
  }
  return j;
}

// Check exceptional values before doing any stores. Preserve upstream
// nth_element's NaN and negative zero behavior by declining these rows.
inline bool regular(const float* p, int64_t n) {
  uint32x4_t flag=vdupq_n_u32(0);
  const auto maxfinite=vdupq_n_u32(0x7f7fffffu);
  const auto negzero=vdupq_n_u32(0x80000000u);
  int64_t j=0;
  for (;j+4<=n;j+=4) {
    auto x=vreinterpretq_u32_f32(vld1q_f32(p+j));
    flag=vorrq_u32(flag,vorrq_u32(vceqq_u32(x,negzero),vcgtq_u32(vshlq_n_u32(x,1),vshlq_n_u32(maxfinite,1))));
  }
  if (vmaxvq_u32(flag))return false;
  for (;j<n;++j)if (!std::isfinite(p[j]) || (p[j]==0 && std::signbit(p[j])))return false;
  return true;
}
template<int impl> inline bool row(const float* in,float* out,int64_t n) {
  if (n<25 || !regular(in,n))return false;
  // Reflect the first and final seven outputs only.
  alignas(16) float left[14],right[14];
  for(int t=0;t<14;++t) {
    int64_t s=t+n-11;
    left[t]=in[std::abs(t-3)];
    right[t]=in[s<n ? s : 2*n-2-s];
  }
  vst1q_f32(out,single(left));
  vst1q_f32(out+n-4,single(right+4));
  int64_t j=4;
  if constexpr (impl>=6)
    j=rolling<impl==6>(in,out,n);
  else if constexpr (impl>=4)
    for(;j+14<=n;j+=8)shifted<impl==4>(in+j-3,out+j);
  else if constexpr (impl!=0)
    for(;j+12<=n;j+=8)dual<impl>(in+j-3,out+j);
  for(;j+8<=n;j+=4)vst1q_f32(out+j,single(in+j-3));
  if(j<n-4)vst1q_f32(out+n-8,single(in+n-11));
  return true;
}
}
