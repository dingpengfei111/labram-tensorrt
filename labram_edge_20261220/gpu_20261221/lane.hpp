#pragma once
#include <NvInferRuntime.h>
#include <cuda_profiler_api.h>
#include <cuda_runtime_api.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;
using namespace nvinfer1;
constexpr int width = 128*200;

struct Logger : ILogger {
    void log(Severity level, const char* message) noexcept override {
        if (level <= Severity::kWARNING) std::cerr << message << '\n';
    }
};

void require(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now()-start).count();
}

bool finite(const float* data, int count) {
    return std::all_of(data, data+count, [](float value){return std::isfinite(value);});
}

class Lane {
    std::unique_ptr<IExecutionContext> context;
    cudaStream_t stream{};
    cudaGraphExec_t graph{};
    std::array<cudaEvent_t,4> events{};
    float *input{}, *output{}, *deviceInput{}, *deviceOutput{};
    std::size_t inBytes{}, outBytes{};
    Clock::time_point start;
public:
    Lane() = default;
    Lane(const Lane&) = delete;
    Lane& operator=(const Lane&) = delete;
    ~Lane() {
        if (stream) cudaStreamSynchronize(stream);
        if (graph) cudaGraphExecDestroy(graph);
        context.reset();
        for (auto event : events) if (event) cudaEventDestroy(event);
        if (input) cudaFreeHost(input);
        if (output) cudaFreeHost(output);
        if (deviceInput) cudaFree(deviceInput);
        if (deviceOutput) cudaFree(deviceOutput);
        if (stream) cudaStreamDestroy(stream);
    }
    void setup(ICudaEngine& engine, int batch) {
        context.reset(engine.createExecutionContext());
        require(context != nullptr, "context creation failed");
        if (engine.getTensorShape("window").d[0] < 0)
            require(context->setInputShape("window", Dims3(batch,128,200)), "batch outside profile");
        auto shape = context->getTensorShape("window");
        auto scores = context->getTensorShape("logits");
        require(shape.nbDims==3 && shape.d[0]==batch && shape.d[1]==128 && shape.d[2]==200 &&
                scores.nbDims==2 && scores.d[0]==batch && scores.d[1]==4, "shape mismatch");
        inBytes = batch*width*sizeof(float);
        outBytes = batch*4*sizeof(float);
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        for (auto& event : events) check(cudaEventCreate(&event));
        check(cudaMallocHost(reinterpret_cast<void**>(&input),inBytes));
        check(cudaMallocHost(reinterpret_cast<void**>(&output),outBytes));
        check(cudaMalloc(reinterpret_cast<void**>(&deviceInput),inBytes));
        check(cudaMalloc(reinterpret_cast<void**>(&deviceOutput),outBytes));
        require(context->setTensorAddress("window",deviceInput) && context->setTensorAddress("logits",deviceOutput),"binding failed");
        check(cudaMemsetAsync(deviceInput,0,inBytes,stream));
        require(context->enqueueV3(stream),"warmup failed");
        check(cudaStreamSynchronize(stream));
    }
    void capture() {
        cudaGraph_t recorded{};
        check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
        bool success = context->enqueueV3(stream);
        check(cudaStreamEndCapture(stream,&recorded));
        require(success && recorded, "capture failed");
        auto status = cudaGraphInstantiate(&graph, recorded, 0);
        cudaGraphDestroy(recorded);
        check(status);
    }
    void submit(const float* data, bool replay, bool pageable, bool instrument) {
        start = Clock::now();
        if (!pageable) std::memcpy(input,data,inBytes);
        if (instrument) check(cudaEventRecord(events[0],stream));
        check(cudaMemcpyAsync(deviceInput,pageable ? data : input,inBytes,cudaMemcpyHostToDevice,stream));
        if (instrument) check(cudaEventRecord(events[1],stream));
        if (replay) check(cudaGraphLaunch(graph,stream));
        else require(context->enqueueV3(stream),"enqueue failed");
        if (instrument) check(cudaEventRecord(events[2],stream));
        check(cudaMemcpyAsync(output,deviceOutput,outBytes,cudaMemcpyDeviceToHost,stream));
        if (instrument) check(cudaEventRecord(events[3],stream));
    }
    double collect(float* target) {
        check(cudaStreamSynchronize(stream));
        std::memcpy(target,output,outBytes);
        return elapsed(start);
    }
    std::array<float,3> stages() {
        std::array<float,3> values{};
        for (int index=0; index<3; ++index)
            check(cudaEventElapsedTime(&values[index],events[index],events[index+1]));
        return values;
    }
};
