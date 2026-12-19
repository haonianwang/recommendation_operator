#pragma once
#include "helios/compat.h"
#include "simt_api/device_functions.h"
namespace optimizer { namespace device_access {
template<class T> DEVICE_QUALIFIER T gm_load(const T* p,size_t i=0) {
  return asc_ldcg(const_cast<T*>(p)+i);
}
template<class T,class V> DEVICE_QUALIFIER void gm_store(T* p,size_t i,V v) {
  asc_stcg(p+i,static_cast<T>(v));
}
// Inlining this dispatch makes BiSheng specialize a UB pointer into the GM
// intrinsic branch and reject the address-space cast, or select an invalid GM
// load for a tagged UB state pointer. Keep one generic device call boundary.
template<class T> __aicore__ __attribute__((noinline)) T load(const T* p,size_t i=0) {
  if(__isUbuf(p)||__isLocal(p)) {
    return p[i];
  }
  return gm_load(p,i);
}
template<class T,class V> __aicore__ __attribute__((noinline)) void store(T* p,size_t i,V v) {
  if(__isUbuf(p)||__isLocal(p)) {
    p[i]=static_cast<T>(v);
  } else gm_store(p,i,v);
}
}}
