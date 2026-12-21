// Only ggmlR.so owns the ring and wake descriptor. No R calls under the
// mutex, and no allocation, blocking lock or R API on the worker path.
#ifdef _WIN32
#include <winsock2.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif
#include <atomic>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <thread>
#define R_NO_REMAP
#include <Rinternals.h>
#include <R_ext/Print.h>
#include "r_ggml_log.h"
#include "ggml.h"

namespace {
constexpr size_t capacity = 256;
struct Entry {
    char text[4097];
    bool diagnostic;
};
Entry ring[capacity];
size_t head = 0, count = 0;
std::mutex gate;
std::atomic<unsigned> lost{0};
std::atomic<bool> pending{false};
std::atomic<bool> active{false};
thread_local bool mainThread = false;

// later_fd watches a nonblocking pipe on Unix and a loopback socket on
// Windows, where WSAPoll cannot watch ordinary file descriptors.
#ifdef _WIN32
SOCKET wake = INVALID_SOCKET;
int openWake() {
    WSADATA data;
    if (WSAStartup(MAKEWORD(2, 2), &data)) return -1;
    wake = socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    int n = sizeof(addr);
    u_long nonblocking = 1;
    auto *sa = reinterpret_cast<sockaddr *>(&addr);
    if (wake == INVALID_SOCKET || wake > INT_MAX ||
        bind(wake, sa, n) || getsockname(wake, sa, &n) ||
        connect(wake, sa, n) || ioctlsocket(wake, FIONBIO, &nonblocking)) {
        if (wake != INVALID_SOCKET) closesocket(wake);
        wake = INVALID_SOCKET;
        WSACleanup();
        return -1;
    }
    return static_cast<int>(wake);
}
void notify() { send(wake, "1", 1, 0); }
void consume() { char b; while (recv(wake, &b, 1, 0) > 0) {} }
void closeWake() { closesocket(wake); wake = INVALID_SOCKET; WSACleanup(); }
#else
int pipefd[2] = {-1, -1};
void closeWake() {
    for (int &fd : pipefd) {
        if (fd >= 0) close(fd);
        fd = -1;
    }
}
int openWake() {
    if (pipe(pipefd)) return -1;
    for (int fd : pipefd) {
        if (fcntl(fd, F_SETFL, O_NONBLOCK) < 0 ||
            fcntl(fd, F_SETFD, FD_CLOEXEC) < 0) {
            closeWake();
            return -1;
        }
    }
    return pipefd[0];
}
void notify() {
    while (write(pipefd[1], "1", 1) < 0 && errno == EINTR) {}
}
void consume() {
    char bytes[64];
    while (read(pipefd[0], bytes, sizeof(bytes)) > 0) {}
}
#endif

// Consume a bounded batch. If producers refill the ring, the next batch
// has its own wakeup. R console callbacks may themselves produce logs.
void drain() {
    if (!mainThread || (!pending.load() && !lost.load())) return;
    {
        // Consume only the current wake. A new producer must not have its
        // notification consumed while pending is still set for that batch.
        std::lock_guard<std::mutex> lock(gate);
        if (pending.exchange(false)) consume();
    }
    for (size_t i = 0; i < capacity; ++i) {
        Entry entry;
        {
            std::lock_guard<std::mutex> lock(gate);
            if (!count) break;
            entry = ring[head];
            head = (head + 1) % capacity;
            --count;
        }
        if (entry.diagnostic) REprintf("%s", entry.text);
        else Rprintf("%s", entry.text);
    }
    const unsigned dropped = lost.exchange(0);
    if (dropped) REprintf("ggmlR: dropped %u background log messages\n", dropped);
}

void output(int diagnostic, const char *fmt, va_list args) {
    if (!fmt || !active.load()) return;
    if (mainThread) {
        drain();
        if (diagnostic) REvprintf(fmt, args);
        else Rvprintf(fmt, args);
        return;
    }
    Entry entry{};
    entry.diagnostic = diagnostic != 0;
    int n = std::vsnprintf(entry.text, sizeof(entry.text), fmt, args);
    if (n < 0) return;
    if (static_cast<size_t>(n) >= sizeof(entry.text)) {
        constexpr char suffix[] = "... [truncated]\n";
        std::memcpy(entry.text + sizeof(entry.text) - sizeof(suffix), suffix, sizeof(suffix));
    }
    std::unique_lock<std::mutex> lock(gate, std::try_to_lock);
    if (!lock) {
        ++lost;
        return;
    }
    if (!active.load()) return;
    if (count == capacity) {
        head = (head + 1) % capacity;
        --count;
        ++lost;
    }
    ring[(head + count++) % capacity] = entry;
    if (!pending.exchange(true)) notify();
}

const ggmlR_log_api api = {GGMLR_LOG_ABI, sizeof(ggmlR_log_api), output, drain};
}

extern "C" const ggmlR_log_api *ggmlR_get_log_api_v1() {
    return active.load() ? &api : nullptr;
}

extern "C" SEXP R_ggml_log_open() {
    if (active.load()) Rf_error("ggmlR logging is already active");
    const int fd = openWake();
    if (fd < 0) Rf_error("ggmlR cannot create a nonblocking log wakeup");
    mainThread = true;
    active.store(true);
    r_ggml_bind_log(&api);
    return Rf_ScalarInteger(fd);
}

extern "C" SEXP R_ggml_log_drain() {
    drain();
    return R_NilValue;
}

extern "C" SEXP R_ggml_log_close() {
    if (!active.load()) return R_NilValue;
    ggml_log_set(nullptr, nullptr);
    ggml_set_abort_callback(nullptr);
    r_ggml_bind_log(nullptr);
    {
        std::lock_guard<std::mutex> lock(gate);
        active.store(false);
    }
    pending.store(true);
    drain();
    closeWake();
    return R_NilValue;
}

// Exercise the same static-library wrappers as CPU validation workers.
extern "C" SEXP R_ggml_log_probe(SEXP n_) {
    const int n = Rf_asInteger(n_);
    if (n < 1 || n > 1024) Rf_error("invalid log probe count");
    try {
        std::thread worker([n]() {
            for (int i = 1; i <= n; ++i) r_ggml_printf("worker %d\n", i);
        });
        worker.join();
        return R_NilValue;
    } catch (...) {
        // Leave the exception handler before R unwinds the native call.
    }
    Rf_error("ggmlR could not run the log probe");
}
