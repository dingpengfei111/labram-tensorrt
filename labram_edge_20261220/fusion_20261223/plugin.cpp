#include <NvInfer.h>
#include <cuda.h>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

using namespace nvinfer1;
extern "C" const unsigned char _binary_fused_cubin_start[];

namespace {
constexpr size_t matrixBytes = 3200 * 800;
constexpr size_t vectorBytes = 3200 * sizeof(float);
constexpr size_t payloadBytes = matrixBytes + 3 * vectorBytes;
constexpr char typeName[] = "LabramFc1Sm80";

struct DeviceData {
    CUmodule module{};
    CUfunction function{};
    CUdeviceptr weights{};
    ~DeviceData() {
        if (weights) cuMemFree(weights);
        if (module) cuModuleUnload(module);
    }
};

class Projection final : public IPluginV2DynamicExt {
    std::shared_ptr<std::vector<uint8_t>> parameters;
    std::shared_ptr<DeviceData> device;
public:
    explicit Projection(const uint8_t* bytes) : parameters(std::make_shared<std::vector<uint8_t>>(bytes, bytes + payloadBytes)) {}
    Projection* clone() const noexcept override {
        return new (std::nothrow) Projection(*this);
    }
    const char* getPluginType() const noexcept override { return typeName; }
    const char* getPluginVersion() const noexcept override { return "1"; }
    void setPluginNamespace(const char*) noexcept override {}
    const char* getPluginNamespace() const noexcept override { return ""; }
    int32_t getNbOutputs() const noexcept override { return 1; }
    DataType getOutputDataType(int32_t, const DataType*, int32_t) const noexcept override { return DataType::kINT8; }
    DimsExprs getOutputDimensions(int32_t, const DimsExprs* inputs, int32_t, IExprBuilder& builder) noexcept override {
        auto shape = inputs[0];
        shape.d[2] = builder.constant(3200);
        return shape;
    }
    bool supportsFormatCombination(int32_t pos, const PluginTensorDesc* desc, int32_t inputs, int32_t outputs) noexcept override {
        return inputs == 1 && outputs == 1 && desc[pos].format == TensorFormat::kLINEAR && desc[pos].type == DataType::kINT8;
    }
    void configurePlugin(const DynamicPluginTensorDesc*, int32_t, const DynamicPluginTensorDesc*, int32_t) noexcept override {}
    size_t getWorkspaceSize(const PluginTensorDesc*, int32_t, const PluginTensorDesc*, int32_t) const noexcept override { return 0; }
    int32_t initialize() noexcept override {
        if (device) return 0;
        try {
            auto data = std::make_shared<DeviceData>();
            CUdevice card{};
            int major{}, minor{};
            if (cuCtxGetDevice(&card) || cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, card)
                || cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, card) || major != 8 || minor != 0
                || cuModuleLoadData(&data->module, _binary_fused_cubin_start)
                || cuModuleGetFunction(&data->function, data->module, "specialized")
                || cuMemAlloc(&data->weights, payloadBytes)
                || cuMemcpyHtoD(data->weights, parameters->data(), payloadBytes)) return 1;
            device = std::move(data);
            return 0;
        } catch (...) { return 1; }
    }
    void terminate() noexcept override { device.reset(); }
    int32_t enqueue(const PluginTensorDesc* inputDesc, const PluginTensorDesc* outputDesc,
                    const void* const* inputs, void* const* outputs, void*, cudaStream_t stream) noexcept override {
        auto input = inputDesc[0].dims;
        auto output = outputDesc[0].dims;
        if (!device || input.nbDims != 3 || input.d[0] != 1 || input.d[1] != 129 || input.d[2] != 800
            || output.nbDims != 3 || output.d[0] != 1 || output.d[1] != 129 || output.d[2] != 3200) return 1;
        CUdeviceptr matrix = device->weights, deq = matrix + matrixBytes, bias = deq + vectorBytes, post = bias + vectorBytes;
        CUdeviceptr source = reinterpret_cast<CUdeviceptr>(inputs[0]), target = reinterpret_cast<CUdeviceptr>(outputs[0]);
        CUdeviceptr scratch = 0;
        void* args[] = {&source, &matrix, &deq, &bias, &post, &target, &scratch, &scratch};
        return cuLaunchKernel(device->function, 150, 1, 1, 128, 1, 1, 24576, stream, args, nullptr) == CUDA_SUCCESS ? 0 : 1;
    }
    size_t getSerializationSize() const noexcept override { return payloadBytes; }
    void serialize(void* destination) const noexcept override { std::memcpy(destination, parameters->data(), payloadBytes); }
    void destroy() noexcept override { delete this; }
};

class Creator final : public IPluginCreator {
    PluginField payload{"payload", nullptr, PluginFieldType::kINT8, static_cast<int32_t>(payloadBytes)};
    PluginFieldCollection collection{1, &payload};
public:
    const char* getPluginName() const noexcept override { return typeName; }
    const char* getPluginVersion() const noexcept override { return "1"; }
    void setPluginNamespace(const char*) noexcept override {}
    const char* getPluginNamespace() const noexcept override { return ""; }
    const PluginFieldCollection* getFieldNames() noexcept override { return &collection; }
    IPluginV2* createPlugin(const char* name, const PluginFieldCollection* fields) noexcept override {
        if (!fields || fields->nbFields != 1) return nullptr;
        auto field = fields->fields[0];
        if (std::strcmp(field.name, "payload") || field.type != PluginFieldType::kINT8) return nullptr;
        return deserializePlugin(name, field.data, field.length);
    }
    IPluginV2* deserializePlugin(const char*, const void* bytes, size_t size) noexcept override {
        if (!bytes || size != payloadBytes) return nullptr;
        try { return new Projection(static_cast<const uint8_t*>(bytes)); } catch (...) { return nullptr; }
    }
};
REGISTER_TENSORRT_PLUGIN(Creator);
}
