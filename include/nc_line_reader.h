#pragma once
// Reads one newline-terminated daemon request from a socket in linear time.
// Avoids rescanning from byte 0 on every read() chunk (quadratic on multi-MB 1M-token prompts)
// and retries interrupted reads on EINTR.

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <string>
#include <unistd.h>

namespace nc {

// Appends to `out` until a newline or EOF/error. `read_fn(buf, n)` behaves like read(2).
// Returns the total number of newly received bytes inspected for '\n'.
template <typename ReadFn>
size_t read_request_line(ReadFn&& read_fn, std::string& out, size_t chunk = 256 * 1024) {
    size_t searched = 0;
    for (;;) {
        const size_t old = out.size();
        if (out.capacity() - old < chunk) {
            out.reserve(std::max(out.capacity() * 2, old + chunk));
        }
        out.resize(old + chunk);
        ssize_t n;
        do {
            n = read_fn(&out[old], chunk);
        } while (n < 0 && errno == EINTR);
        out.resize(old + (n > 0 ? static_cast<size_t>(n) : 0));
        if (n <= 0) return searched;
        searched += static_cast<size_t>(n);
        if (std::memchr(out.data() + old, '\n', static_cast<size_t>(n)) != nullptr) return searched;
    }
}

} // namespace nc
