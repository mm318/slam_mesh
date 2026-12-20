#pragma once

#include <condition_variable>
#include <deque>
#include <mutex>
#include <optional>

namespace slam_mesh {

// FIFO for tracking; capacity-one overwrite mailbox for downstream workers.
template <class T>
class Queue {
 public:
  explicit Queue(size_t capacity, bool overwrite = false)
      : capacity_(capacity), overwrite_(overwrite) {}

  bool push(T value) {
    std::lock_guard lock(mutex_);
    if (closed_) return false;
    if (queue_.size() == capacity_) {
      if (!overwrite_) return false;
      queue_.pop_front();
    }

    queue_.push_back(std::move(value));
    ready_.notify_one();
    return true;
  }

  std::optional<T> pop() {
    std::unique_lock lock(mutex_);
    ready_.wait(lock, [&] { return closed_ || !queue_.empty(); });
    if (queue_.empty()) return {};
    T value = std::move(queue_.front());
    queue_.pop_front();
    return value;
  }

  void close() {
    std::lock_guard lock(mutex_);
    closed_ = true;
    ready_.notify_all();
  }

 private:
  size_t capacity_;
  bool overwrite_, closed_ = false;
  std::mutex mutex_;
  std::condition_variable ready_;
  std::deque<T> queue_;
};

}  // namespace slam_mesh
