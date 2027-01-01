// Standalone CPU unit tests for linear-time daemon request line reading.
#include "nc_line_reader.h"

#include <cassert>
#include <cerrno>
#include <cstring>
#include <string>

namespace {

void test_eof_and_empty() {
    std::string out;
    size_t n = nc::read_request_line([](char*, size_t) -> ssize_t { return 0; }, out, 64);
    assert(n == 0);
    assert(out.empty());
}

void test_chunked_and_eintr() {
    const std::string payload = "{\"prompt_ids\":[1,2,3,4,5]}\n";
    size_t pos = 0;
    int calls = 0;
    std::string out;
    size_t searched = nc::read_request_line(
        [&](char* dst, size_t cap) -> ssize_t {
            ++calls;
            if (calls == 2) {
                errno = EINTR;
                return -1;
            }
            if (pos >= payload.size()) return 0;
            const size_t take = std::min<size_t>({cap, payload.size() - pos, 5});
            std::memcpy(dst, payload.data() + pos, take);
            pos += take;
            return static_cast<ssize_t>(take);
        },
        out, 8);
    assert(out == payload);
    assert(searched == payload.size());
}

void test_large_prompt_linear() {
    // Simulate a ~4 MiB 1M-token JSON request delivered in 8 KiB socket chunks.
    const size_t total = 4u * 1024u * 1024u;
    std::string payload(total, '7');
    payload.back() = '\n';
    size_t pos = 0;
    std::string out;
    size_t searched = nc::read_request_line(
        [&](char* dst, size_t cap) -> ssize_t {
            if (pos >= payload.size()) return 0;
            const size_t take = std::min<size_t>({cap, payload.size() - pos, 8192});
            std::memcpy(dst, payload.data() + pos, take);
            pos += take;
            return static_cast<ssize_t>(take);
        },
        out);
    assert(out.size() == total);
    assert(out == payload);
    assert(searched == total);
}

} // namespace

int main() {
    test_eof_and_empty();
    test_chunked_and_eintr();
    test_large_prompt_linear();
    return 0;
}
