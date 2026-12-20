#pragma once

#include <chrono>
#include <condition_variable>
#include <exception>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <string>
#include <syncstream>
#include <thread>
#include <utility>

namespace slam_mesh {

// Report blocking startup work even while the GUI event loop cannot run.
class StartupProgress {
 public:
  explicit StartupProgress(std::string stage) : stage_(std::move(stage)) {
    report("starting");
    worker_ = std::thread([this] {
      std::unique_lock lock(mutex_);
      while (!condition_.wait_for(lock, std::chrono::seconds(5),
                                 [this] { return done_; }))
        report("still working");
    });
  }

  ~StartupProgress() { finish(); }

  void finish() {
    {
      std::lock_guard lock(mutex_);
      if (done_) return;
      done_ = true;
    }
    condition_.notify_one();
    worker_.join();
    report(std::uncaught_exceptions() > exceptions_ ? "failed" : "done");
  }

 private:
  void report(const char* status) const {
    const double seconds = std::chrono::duration<double>(
                               std::chrono::steady_clock::now() - start_)
                               .count();
    std::osyncstream(std::cout)
        << "[startup] " << stage_ << ": " << status << " (" << std::fixed
        << std::setprecision(1) << seconds << " s elapsed)" << std::endl;
  }

  const std::string stage_;
  const std::chrono::steady_clock::time_point start_ =
      std::chrono::steady_clock::now();
  const int exceptions_ = std::uncaught_exceptions();
  std::mutex mutex_;
  std::condition_variable condition_;
  bool done_ = false;
  std::thread worker_;
};

}  // namespace slam_mesh
