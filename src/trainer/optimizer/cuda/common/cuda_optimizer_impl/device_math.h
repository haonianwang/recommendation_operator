#pragma once
#include "helios/compat.h"
#include "helios/fp64.h"
namespace optimizer { namespace device_math {
DEVICE_QUALIFIER float div_rn(float a,float b) { return static_cast<float>(helios::SoftDouble(a)/helios::SoftDouble(b)); }
DEVICE_QUALIFIER uint64_t mod_u64(uint64_t n,uint64_t d) {
  uint64_t r=0;
  for(int bit=63;bit>=0;--bit) {
    bool high=(r>>63)!=0;
    r=(r<<1)|((n>>bit)&1);
    if(high||r>=d)r-=d;
  }
  return r;
}

DEVICE_QUALIFIER float sqrt(float x) { return ::sqrtf(x); }
DEVICE_QUALIFIER float abs(float x) { return ::fabsf(x); }
DEVICE_QUALIFIER float pow(float x,float y) { return ::powf(x,y); }
DEVICE_QUALIFIER bool isfinite(float x) { return ::isfinite(x); }
DEVICE_QUALIFIER bool isnan(float x) { return ::isnan(x); }
DEVICE_QUALIFIER bool isinf(float x) { return ::isinf(x); }
template<class T> DEVICE_QUALIFIER T max(T a,T b) { return a<b?b:a; }
}}
