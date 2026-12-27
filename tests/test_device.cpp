#include <battlemage/device.h>
#include <battlemage/memory.h>
#include <cassert>
#include <iostream>

int main() {
    std::cout << "=== Test: Device enumeration ===\n";
    auto devs = battlemage::enumerate_devices();
    assert(!devs.empty());
    std::cout << "Found " << devs.size() << " device(s)\n";

    auto dev = battlemage::select_best_device();
    assert(dev != nullptr);
    std::cout << battlemage::device_info(*dev);

    std::cout << "=== Test: Memory / KVCache ===\n";
    battlemage::Buffer buf(4096);
    assert(buf.size() == 4096);
    std::cout << "Buffer allocated: " << buf.size() << " bytes\n";

    battlemage::KVCache cache(65536, 4096);
    assert(cache.num_pages() == 16);
    int idx = cache.allocate_page();
    assert(idx >= 0);
    assert(cache.free_pages() == 15);
    cache.free_page(idx);
    assert(cache.free_pages() == 16);
    std::cout << "KVCache OK: " << cache.num_pages() << " pages\n";

    std::cout << "\nAll tests passed.\n";
    return 0;
}
