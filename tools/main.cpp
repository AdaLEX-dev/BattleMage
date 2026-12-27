#include <battlemage/device.h>
#include <iostream>

int main() {
    std::cout << "Battlemage LLM Inference Engine v0.1.0\n";
    std::cout << "Target: Intel Battlemage (Xe HPG) GPU-only\n";
    std::cout << "----------------------------------------\n";

    auto dev = battlemage::select_best_device();
    if (dev) {
        std::cout << battlemage::device_info(*dev);
    } else {
        std::cerr << "No compute device available!\n";
        return 1;
    }

    std::cout << "\nEngine initialized. Ready for model loading.\n";
    return 0;
}
