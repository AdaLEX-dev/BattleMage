#include <battlemage/memory.h>
#include <cassert>
#include <cstring>
#include <iostream>

int main() {
    std::cout << "=== Test: Buffer ===\n";
    battlemage::Buffer buf(256);
    const char* msg = "hello battlemage";
    buf.host_to_device(msg, std::strlen(msg));
    char back[256] = {0};
    buf.device_to_host(back, std::strlen(msg));
    std::cout << "Round-trip: " << back << "\n";
    assert(std::strcmp(back, msg) == 0);

    std::cout << "\nAll buffer tests passed.\n";
    return 0;
}
