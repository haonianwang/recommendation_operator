#pragma once
#include <acl/acl.h>
#include <cstddef>

// Host helpers used by the archived kernels. Framework mode still needs the
// original SDK types and an Ascend device/stream provider.
using cudaError_t = aclError;
using cudaStream_t = aclrtStream;
constexpr cudaError_t cudaSuccess = ACL_SUCCESS;
constexpr unsigned cudaHostAllocDefault = 0;
enum cudaMemcpyKind {
    cudaMemcpyHostToHost = ACL_MEMCPY_HOST_TO_HOST,
    cudaMemcpyHostToDevice = ACL_MEMCPY_HOST_TO_DEVICE,
    cudaMemcpyDeviceToHost = ACL_MEMCPY_DEVICE_TO_HOST,
    cudaMemcpyDeviceToDevice = ACL_MEMCPY_DEVICE_TO_DEVICE
};

inline cudaError_t cudaMalloc(void** ptr, size_t size) {
    return aclrtMalloc(ptr, size, ACL_MEM_MALLOC_NORMAL_ONLY);
}
template <class T> inline cudaError_t cudaMalloc(T** ptr, size_t size) {
    return cudaMalloc(reinterpret_cast<void**>(ptr), size);
}
inline cudaError_t cudaFree(void* ptr) { return ptr ? aclrtFree(ptr) : ACL_SUCCESS; }
inline cudaError_t cudaMemcpy(void* dst, const void* src, size_t size, cudaMemcpyKind kind) {
    return aclrtMemcpy(dst, size, src, size, static_cast<aclrtMemcpyKind>(kind));
}
inline cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t size,
                                  cudaMemcpyKind kind, cudaStream_t stream) {
    return aclrtMemcpyAsync(dst, size, src, size, static_cast<aclrtMemcpyKind>(kind), stream);
}
inline cudaError_t cudaMemset(void* dst, int value, size_t size) {
    return aclrtMemset(dst, size, value, size);
}
inline cudaError_t cudaMemsetAsync(void* dst, int value, size_t size, cudaStream_t stream) {
    return aclrtMemsetAsync(dst, size, value, size, stream);
}
inline cudaError_t cudaStreamSynchronize(cudaStream_t stream) {
    return stream ? aclrtSynchronizeStream(stream) : aclrtSynchronizeDevice();
}
inline cudaError_t cudaDeviceSynchronize() { return aclrtSynchronizeDevice(); }
// CANN 9.3 has no matching stream-ordered allocator. Preserve lifetime/order
// with a stream fence; allocation calls are synchronous on this backend.
inline cudaError_t cudaMallocAsync(void** ptr, size_t size, cudaStream_t stream) {
    auto status = cudaStreamSynchronize(stream);
    return status == ACL_SUCCESS ? cudaMalloc(ptr, size) : status;
}
template <class T> inline cudaError_t cudaMallocAsync(T** ptr, size_t size, cudaStream_t stream) {
    return cudaMallocAsync(reinterpret_cast<void**>(ptr), size, stream);
}
inline cudaError_t cudaFreeAsync(void* ptr, cudaStream_t stream) {
    auto status = cudaStreamSynchronize(stream);
    return status == ACL_SUCCESS ? cudaFree(ptr) : status;
}
inline cudaError_t cudaHostAlloc(void** ptr, size_t size, unsigned flags) {
    if (flags != cudaHostAllocDefault) return ACL_ERROR_INVALID_PARAM;
    return aclrtMallocHost(ptr, size);
}
inline cudaError_t cudaFreeHost(void* ptr) { return aclrtFreeHost(ptr); }
inline cudaError_t cudaGetLastError() {
    return aclrtGetLastError(static_cast<aclrtLastErrLevel>(0));
}
inline const char* cudaGetErrorString(cudaError_t status) {
    if (status == ACL_SUCCESS) return "success";
    const char* message = aclGetRecentErrMsg();
    return message ? message : "Ascend runtime error";
}
// The owning framework must subscribe a callback processing thread to stream.
inline cudaError_t cudaLaunchHostFunc(cudaStream_t stream, void (*fn)(void*), void* data) {
    return aclrtLaunchCallback(fn, data, ACL_CALLBACK_BLOCK, stream);
}
