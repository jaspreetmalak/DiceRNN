#pragma once

#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace dicernn {

/* Zero-allocation persistent worker threadpool for parallel row-partitioned GEMV.
 * Uses brief spin-wait before sleeping on CV so 200+ layer dispatches/token add <0.5ms! */
class ThreadPool {
public:
    explicit ThreadPool(int n_threads = 0) {
        int hw = (int)std::thread::hardware_concurrency();
        if (hw <= 0) hw = 4;
        if (n_threads <= 0) {
            /* Sweet spot on 8C/16T Zen 4 (Ryzen 7800X3D): 8 physical cores saturate DDR5 bandwidth! */
            n_threads = (hw >= 8) ? 8 : hw;
        }
        if (n_threads < 1) n_threads = 1;
        n_threads_ = n_threads;
        if (n_threads_ > 1) {
            workers_.reserve((size_t)(n_threads_ - 1));
            for (int t = 1; t < n_threads_; ++t) {
                workers_.emplace_back([this, t]() { worker_loop(t); });
            }
        }
    }

    ~ThreadPool() {
        stop_.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(mu_);
            gen_.fetch_add(1, std::memory_order_release);
        }
        cv_.notify_all();
        for (auto& th : workers_) {
            if (th.joinable()) th.join();
        }
    }

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    int num_threads() const { return n_threads_; }

    /* Partition [0, total_rows) across threads in 4-row-aligned chunks */
    template <typename Fn>
    void parallel_for_rows(int total_rows, Fn&& fn) {
        if (n_threads_ <= 1 || total_rows < 64) {
            fn(0, total_rows);
            return;
        }
        current_fn_ = [&](int tid, int nt) {
            int chunk = ((total_rows + nt - 1) / nt + 3) & ~3;
            int r0 = tid * chunk;
            int r1 = r0 + chunk;
            if (r0 >= total_rows) return;
            if (r1 > total_rows) r1 = total_rows;
            fn(r0, r1);
        };
        pending_.store(n_threads_ - 1, std::memory_order_release);
        gen_.fetch_add(1, std::memory_order_release);
        if (sleeping_.load(std::memory_order_acquire) > 0) {
            std::lock_guard<std::mutex> lk(mu_);
            cv_.notify_all();
        }
        /* Main thread executes slice 0 */
        current_fn_(0, n_threads_);
        /* Spin-wait for workers (each GEMV takes 50-500us) */
        while (pending_.load(std::memory_order_acquire) > 0) {
            std::this_thread::yield();
        }
    }

    /* General parallel range [0, count) across threads (used for training GEMMs & per-head BPTT) */
    template <typename Fn>
    void parallel_for(int count, Fn&& fn) {
        if (n_threads_ <= 1 || count <= 1) {
            fn(0, count);
            return;
        }
        current_fn_ = [&](int tid, int nt) {
            int r0 = (count * tid) / nt;
            int r1 = (count * (tid + 1)) / nt;
            if (r0 < r1) fn(r0, r1);
        };
        pending_.store(n_threads_ - 1, std::memory_order_release);
        gen_.fetch_add(1, std::memory_order_release);
        if (sleeping_.load(std::memory_order_acquire) > 0) {
            std::lock_guard<std::mutex> lk(mu_);
            cv_.notify_all();
        }
        current_fn_(0, n_threads_);
        while (pending_.load(std::memory_order_acquire) > 0) {
            std::this_thread::yield();
        }
    }

private:
    void worker_loop(int tid) {
        uint64_t seen = 0;
        while (true) {
            /* Brief spin to avoid OS sleep latency between consecutive layers */
            bool woke = false;
            for (int spin = 0; spin < 2000; ++spin) {
                uint64_t g = gen_.load(std::memory_order_acquire);
                if (g != seen) {
                    seen = g;
                    woke = true;
                    break;
                }
            }
            if (!woke) {
                std::unique_lock<std::mutex> lk(mu_);
                sleeping_.fetch_add(1, std::memory_order_relaxed);
                cv_.wait(lk, [&]() {
                    return gen_.load(std::memory_order_acquire) != seen || stop_.load(std::memory_order_acquire);
                });
                sleeping_.fetch_sub(1, std::memory_order_relaxed);
                seen = gen_.load(std::memory_order_acquire);
            }
            if (stop_.load(std::memory_order_acquire)) return;
            current_fn_(tid, n_threads_);
            pending_.fetch_sub(1, std::memory_order_release);
        }
    }

    int n_threads_ = 1;
    std::vector<std::thread> workers_;
    std::function<void(int, int)> current_fn_;
    std::atomic<uint64_t> gen_{0};
    std::atomic<int> pending_{0};
    std::atomic<int> sleeping_{0};
    std::atomic<bool> stop_{false};
    std::mutex mu_;
    std::condition_variable cv_;
};

} // namespace dicernn
