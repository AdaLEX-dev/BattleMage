#pragma once

#include <battlemage/scheduler.h>
#include <battlemage/device.h>
#include <memory>
#include <string>

namespace battlemage {

class Runtime {
public:
    Runtime();
    ~Runtime();

    bool load_model(const std::string& path);
    InferenceResponse infer(const InferenceRequest& req);

private:
    std::unique_ptr<Device> device_;
    bool model_loaded_ = false;
};

} // namespace battlemage
