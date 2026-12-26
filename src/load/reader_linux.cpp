// reader_linux.cpp - the read queue on Linux: files opened with O_DIRECT and a pool of threads that pread, one
// request each. O_DIRECT because on the DGX Spark the page cache and the GPU's allocations come out of the same
// memory: 44 GiB read through the cache would stand in the way of the device block the same load is filling.
// Two ways back, both named in how(): a file system that refuses O_DIRECT is read through the cache and each block
// dropped from it at once (POSIX_FADV_DONTNEED); a destination whose pages the kernel cannot pin for direct I/O
// is filled through a bounce buffer.
#include "src/load/reader.h"

#include <fcntl.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <format>
#include <mutex>
#include <system_error>
#include <thread>

#include "src/gpu/gpu.h"
#include "src/sys/linux.h"

namespace fp4::load {

namespace {

constexpr size_t kAlign = 4096;

// A reader thread's own aligned buffer for the bounce path; allocated on first use, as large as the largest
// request (the loader's are all one size).
struct Bounce {
    uint8_t* p = nullptr;
    size_t size = 0;
    ~Bounce() { std::free(p); }
    bool fit(size_t bytes) {
        if (bytes <= size) return true;
        std::free(p);
        size = (bytes + kAlign - 1) & ~(kAlign - 1);
        p = static_cast<uint8_t*>(std::aligned_alloc(kAlign, size));
        if (p == nullptr) size = 0;
        return p != nullptr;
    }
};

}  // namespace

struct ReadQueue::State {
    struct File {
        int fd = -1;
        std::atomic<bool> direct{true};   // false: read through the page cache
    };
    struct Job {   // one per tag; written by submit(), read by the thread that takes the tag
        uint32_t file = 0, bytes = 0;
        uint64_t offset = 0;
        void* buffer = nullptr;
        bool busy = false;
    };

    std::unique_ptr<File[]> files;
    size_t file_count = 0;
    uint32_t capacity = 0;                // tags; also the size of both rings (a tag is in one of them at most once)
    std::unique_ptr<Job[]> jobs;
    std::unique_ptr<uint32_t[]> todo;     // tags waiting for a thread
    std::unique_ptr<Done[]> done;         // finished reads waiting for wait()
    uint32_t todo_head = 0, todo_count = 0, done_head = 0, done_count = 0;
    bool stop = false;
    std::mutex mutex;                     // guards the rings and stop
    std::condition_variable work, finished;
    std::vector<std::thread> threads;

    std::atomic<bool> bounce{false};      // direct I/O cannot fill the caller's buffers: go through a bounce buffer
    std::atomic<bool> refused_at_open{false}, refused_at_read{false};
    std::atomic<uint64_t> direct_bytes{0}, bounce_bytes{0}, buffered_bytes{0};
    std::atomic<uint32_t> memory_waits{0};   // reads repeated after ENOMEM

    void run();
    Done read(uint32_t tag, Bounce& staging);
};

// One request, on a reader thread. A read is repeated the other way when direct I/O is refused:
//   EFAULT - the kernel pins the destination's pages for direct I/O and cannot pin every mapping (memory a driver
//            mapped into the process is such a one, and pinned CUDA memory may be). From then on every thread reads
//            into its bounce buffer and copies.
//   EINVAL - the file system took O_DIRECT at open and refuses it now: the file goes on without it.
// ENOMEM is the kernel short of memory for the read itself at that moment, and is waited out: a full load under WSL,
// whose 30 GiB then hold 20 GiB of pinned tables, met it once in 8,000 reads from a Windows drive (9p wants 64 KiB
// in one piece for every message). Up to two seconds a request; then it is an error.
ReadQueue::Done ReadQueue::State::read(uint32_t tag, Bounce& staging) {
    const Job& j = jobs[tag];
    File& f = files[j.file];
    auto* dst = static_cast<uint8_t*>(j.buffer);
    uint32_t got = 0, error = 0;
    int no_memory = 0;
    while (got < j.bytes) {
        const bool direct = f.direct.load(std::memory_order_relaxed);
        const bool staged = direct && bounce.load(std::memory_order_relaxed);
        uint8_t* into = dst + got;
        if (staged) {
            if (!staging.fit(j.bytes)) {
                error = ENOMEM;
                break;
            }
            into = staging.p + got;
        }
        const ssize_t n = ::pread(f.fd, into, j.bytes - got, static_cast<off_t>(j.offset + got));
        if (n < 0) {
            const int e = errno;
            if (e == EINTR) continue;
            if (e == EFAULT && direct && !staged) {
                bounce.store(true, std::memory_order_relaxed);
                continue;
            }
            if (e == EINVAL && direct) {
                const int flags = ::fcntl(f.fd, F_GETFL);
                if (flags >= 0) ::fcntl(f.fd, F_SETFL, flags & ~O_DIRECT);
                f.direct.store(false, std::memory_order_relaxed);   // a second EINVAL is then an error, not a loop
                refused_at_read.store(true, std::memory_order_relaxed);
                continue;
            }
            if (e == ENOMEM && ++no_memory <= 100) {
                memory_waits.fetch_add(1, std::memory_order_relaxed);
                sys::sleep_ms(20);
                continue;
            }
            error = static_cast<uint32_t>(e);
            break;
        }
        if (n == 0) break;   // the end of the file: fewer bytes than asked for
        const auto count = static_cast<uint32_t>(n);
        if (staged) std::memcpy(dst + got, into, count);
        if (!direct) {
            // Out of the page cache again at once: the next block would otherwise push the GPU's memory aside.
            ::posix_fadvise(f.fd, static_cast<off_t>(j.offset + got), static_cast<off_t>(count), POSIX_FADV_DONTNEED);
            buffered_bytes.fetch_add(count, std::memory_order_relaxed);
        } else {
            (staged ? bounce_bytes : direct_bytes).fetch_add(count, std::memory_order_relaxed);
        }
        got += count;
        // A direct read comes short of a whole block only at the end of the file; asking for the rest would be a
        // read that is not aligned.
        if (direct && (count & (kAlign - 1)) != 0) break;
    }
    return Done{tag, got, error};
}

void ReadQueue::State::run() {
    sys::name_thread("nibbler-read");
    gpu::unpin_helper_thread();   // started by the launch thread: not on its one core (gpu.h)
    Bounce staging;
    std::unique_lock lock(mutex);
    for (;;) {
        work.wait(lock, [&] { return stop || todo_count > 0; });
        if (stop) return;   // requests not begun are dropped: the queue is going away
        const uint32_t tag = todo[todo_head];
        todo_head = (todo_head + 1) % capacity;
        --todo_count;
        lock.unlock();
        const Done d = read(tag, staging);
        lock.lock();
        done[(done_head + done_count) % capacity] = d;
        ++done_count;
        finished.notify_one();
    }
}

Result<std::unique_ptr<ReadQueue>> ReadQueue::open(std::span<const std::filesystem::path> files, uint32_t max_requests,
                                                   bool direct) {
    if (max_requests == 0) return fail("a read queue needs at least one request");
    std::unique_ptr<ReadQueue> q(new ReadQueue());
    q->state_ = std::make_unique<State>();
    State& s = *q->state_;
    s.files = std::make_unique<State::File[]>(files.size());
    for (size_t i = 0; i < files.size(); ++i) {
        int fd = direct ? ::open(files[i].c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC) : -1;
        if (!direct || (fd < 0 && errno == EINVAL)) {   // the file system has no direct I/O
            fd = ::open(files[i].c_str(), O_RDONLY | O_CLOEXEC);
            s.files[i].direct.store(false, std::memory_order_relaxed);
            s.refused_at_open.store(direct, std::memory_order_relaxed);
        }
        if (fd < 0) return fail("cannot open {} unbuffered ({})", files[i].string(), errno);
        s.files[i].fd = fd;
        s.file_count = i + 1;
    }
    s.capacity = max_requests;
    s.jobs = std::make_unique<State::Job[]>(max_requests);
    s.todo = std::make_unique<uint32_t[]>(max_requests);
    s.done = std::make_unique<Done[]>(max_requests);
    // A thread per request: a pread holds its thread until the bytes are there, so the reads in flight are the
    // threads at work. The caller decides how many it keeps in flight.
    try {
        s.threads.reserve(max_requests);
        for (uint32_t i = 0; i < max_requests; ++i) s.threads.emplace_back([&s] { s.run(); });
    } catch (const std::system_error& e) {
        return fail("cannot start the reader threads ({})", e.what());   // ~ReadQueue stops those that did start
    }
    return q;
}

ReadQueue::~ReadQueue() {
    if (!state_) return;
    State& s = *state_;
    {
        std::lock_guard lock(s.mutex);
        s.stop = true;
    }
    s.work.notify_all();
    for (std::thread& t : s.threads) t.join();   // a pread under way cannot be called back: it ends first
    for (size_t i = 0; i < s.file_count; ++i) {
        // Evict clean page-cache pages for every loaded shard (including any pre-existing OS cache on O_DIRECT files).
        (void)::posix_fadvise(s.files[i].fd, 0, 0, POSIX_FADV_DONTNEED);
        ::close(s.files[i].fd);
    }
}

Result<void> ReadQueue::submit(uint32_t file, uint64_t offset, uint32_t bytes, void* buffer, uint32_t tag) {
    State& s = *state_;
    if (tag >= s.capacity || s.jobs[tag].busy) return fail("read tag {} is not free", tag);
    if ((offset | bytes | reinterpret_cast<uintptr_t>(buffer)) & 4095)
        return fail("unbuffered read not aligned to 4096 (offset {}, {} bytes)", offset, bytes);
    if (file >= s.file_count) return fail("read of file {}, the queue has {}", file, s.file_count);
    s.jobs[tag] = State::Job{file, bytes, offset, buffer, true};
    {
        std::lock_guard lock(s.mutex);
        s.todo[(s.todo_head + s.todo_count) % s.capacity] = tag;
        ++s.todo_count;
    }
    s.work.notify_one();
    ++in_flight_;
    return {};
}

Result<size_t> ReadQueue::wait(std::span<Done> out) {
    State& s = *state_;
    if (in_flight_ == 0) return fail("waiting for a read with none in flight");
    size_t got = 0;
    {
        std::unique_lock lock(s.mutex);
        s.finished.wait(lock, [&] { return s.done_count > 0; });
        while (got < out.size() && s.done_count > 0) {
            out[got++] = s.done[s.done_head];
            s.done_head = (s.done_head + 1) % s.capacity;
            --s.done_count;
        }
    }
    for (size_t i = 0; i < got; ++i) s.jobs[out[i].tag].busy = false;
    in_flight_ -= static_cast<uint32_t>(got);
    return got;
}

std::string ReadQueue::how() const {
    const State& s = *state_;
    const uint64_t direct = s.direct_bytes.load(std::memory_order_relaxed);
    const uint64_t staged = s.bounce_bytes.load(std::memory_order_relaxed);
    const uint64_t cached = s.buffered_bytes.load(std::memory_order_relaxed);
    std::string text;
    auto add = [&](std::string part) { text += (text.empty() ? "" : "; ") + part; };
    if (direct > 0 || (staged == 0 && cached == 0)) add(std::format("O_DIRECT {:.2f} GB", direct / 1e9));
    if (staged > 0)
        add(std::format("O_DIRECT into a bounce buffer and copied {:.2f} GB (the kernel cannot pin the read buffers "
                        "for direct I/O)", staged / 1e9));
    if (cached > 0)
        add(std::format("through the page cache, each block dropped from it after the read, {:.2f} GB ({})", cached / 1e9,
                        s.refused_at_read.load(std::memory_order_relaxed)   ? "the file system refuses O_DIRECT when reading"
                        : s.refused_at_open.load(std::memory_order_relaxed) ? "the file system refuses O_DIRECT at open"
                                                                            : "asked for"));
    if (const uint32_t waits = s.memory_waits.load(std::memory_order_relaxed); waits > 0)
        add(std::format("{} reads repeated after the kernel had no memory for them", waits));
    return text + std::format("; {} reader threads", s.threads.size());
}

}  // namespace fp4::load
