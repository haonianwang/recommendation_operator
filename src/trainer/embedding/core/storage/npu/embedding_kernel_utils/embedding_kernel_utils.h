#pragma once
#include "helios/compat.h"
#include "helios/curand_compat.h"
#if HELIOS_WITH_ERDOS

#include "erdos/trainer/embedding/core/framework/allocator.h"
#include "erdos/trainer/embedding/core/framework/stream_manager.h"

namespace embedding {

inline void* DeviceAllocate(size_t bytes) {
  auto ptr = GetAllocatorFactory()->GPUAllocator()->Allocate(bytes);
  return ptr;
}

inline void DeviceDeallocate(void* ptr) {
  if (!ptr) return;
  GetAllocatorFactory()->GPUAllocator()->Deallocate(ptr);
}

namespace helpers {

template <typename T>
class DevicePtr {
 public:
  DevicePtr() = default;

  // 不允许拷贝
  DevicePtr(const DevicePtr&) = delete;
  DevicePtr& operator=(const DevicePtr&) = delete;
  DevicePtr(std::size_t count);
  // 允许移动
  DevicePtr(DevicePtr&& other) noexcept { move_from(std::move(other)); }
  DevicePtr& operator=(DevicePtr&& other) noexcept {
    if (this != &other) {
      release();
      move_from(std::move(other));
    }
    return *this;
  }

  ~DevicePtr() { release(); }

  operator T*() noexcept { return device_; }
  operator const T*() const noexcept { return device_; }

  T* data() noexcept { return device_; }
  const T* data() const noexcept { return device_; }
  std::size_t size() const noexcept { return count_; }
  std::size_t bytes() const noexcept { return count_ * sizeof(T); }
  bool ok() const noexcept { return device_ != nullptr || count_ == 0; }

  T* release_ptr() noexcept {
    T* p = device_;
    device_ = nullptr;
    count_ = 0;
    return p;
  }

  void reset(T* p = nullptr, std::size_t count = 0) noexcept {
    release();
    device_ = p;
    count_ = count;
  }

 private:
  void move_from(DevicePtr&& other) noexcept {
    device_ = other.device_;
    count_ = other.count_;
    other.device_ = nullptr;
    other.count_ = 0;
  }

  void release() noexcept {
    if (device_) {
      embedding::DeviceDeallocate(static_cast<void*>(device_));
      device_ = nullptr;
      count_ = 0;
    }
  }

  T* device_ = nullptr;
  std::size_t count_ = 0;
};

}  // namespace helpers
}  // namespace embedding
#endif
