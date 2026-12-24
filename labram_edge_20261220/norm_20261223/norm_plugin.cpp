#include "../fusion_20261223/plugin.cpp"
#include "launch_config.hpp"

extern "C" const unsigned char _binary_norm_cubin_start[];

namespace {
constexpr size_t normBytes = (800 * 2 + 1) * sizeof(float);
constexpr size_t combinedBytes = payloadBytes + normBytes;
constexpr char combinedName[] = "LabramNormFc1Sm80";

class NormalizedProjection final : public IPluginV2DynamicExt {
    Projection fc1;
    std::vector<uint8_t> parameters;
    std::shared_ptr<DeviceData> device;
public:
    explicit NormalizedProjection(const uint8_t* bytes)
        : fc1(bytes), parameters(bytes + payloadBytes, bytes + combinedBytes) {}
    NormalizedProjection* clone() const noexcept override {
        try { return new NormalizedProjection(*this); } catch (...) { return nullptr; }
    }
    const char* getPluginType() const noexcept override { return combinedName; }
    const char* getPluginVersion() const noexcept override { return "1"; }
    void setPluginNamespace(const char*) noexcept override {}
    const char* getPluginNamespace() const noexcept override { return ""; }
    int32_t getNbOutputs() const noexcept override { return 1; }
    DataType getOutputDataType(int32_t index, const DataType*, int32_t) const noexcept override {
        return index == 0 ? DataType::kINT8 : DataType::kFLOAT;
    }
    DimsExprs getOutputDimensions(int32_t index, const DimsExprs* inputs, int32_t count, IExprBuilder& builder) noexcept override {
        return fc1.getOutputDimensions(index, inputs, count, builder);
    }
    bool supportsFormatCombination(int32_t pos, const PluginTensorDesc* desc, int32_t inputs, int32_t outputs) noexcept override {
        return inputs == 1 && outputs == 1 && desc[pos].format == TensorFormat::kLINEAR
            && desc[pos].type == (pos == 0 ? DataType::kFLOAT : DataType::kINT8);
    }
    void configurePlugin(const DynamicPluginTensorDesc*, int32_t, const DynamicPluginTensorDesc*, int32_t) noexcept override {}
    size_t getWorkspaceSize(const PluginTensorDesc*, int32_t, const PluginTensorDesc*, int32_t) const noexcept override {
        return 129 * 800;
    }
    int32_t initialize() noexcept override {
        if (device) return 0;
        if (fc1.initialize()) return 1;
        try {
            auto data = std::make_shared<DeviceData>();
            if (cuModuleLoadData(&data->module, _binary_norm_cubin_start)
                || cuModuleGetFunction(&data->function, data->module, "norm_quant")
                || cuMemAlloc(&data->weights, normBytes)
                || cuMemcpyHtoD(data->weights, parameters.data(), normBytes)) return 1;
            device = std::move(data);
            return 0;
        } catch (...) { return 1; }
    }
    void terminate() noexcept override { device.reset(); fc1.terminate(); }
    int32_t enqueue(const PluginTensorDesc* inputDesc, const PluginTensorDesc* outputDesc,
                    const void* const* inputs, void* const* outputs, void* workspace, cudaStream_t stream) noexcept override {
        const auto input = inputDesc[0].dims;
        if (!device || !workspace || input.nbDims != 3 || input.d[0] != 1 || input.d[1] != 129 || input.d[2] != 800
            || inputDesc[0].type != DataType::kFLOAT || outputDesc[0].type != DataType::kINT8) return 1;
        CUdeviceptr source = reinterpret_cast<CUdeviceptr>(inputs[0]), target = reinterpret_cast<CUdeviceptr>(workspace);
        CUdeviceptr scratch = 0;
        void* args[] = {&source, &device->weights, &target, &scratch, &scratch};
        if (cuLaunchKernel(device->function, 129, 1, 1, normThreads, 1, 1, normShared, stream, args, nullptr)) return 1;
        PluginTensorDesc quantized = inputDesc[0];
        quantized.type = DataType::kINT8;
        const void* packed[] = {workspace};
        return fc1.enqueue(&quantized, outputDesc, packed, outputs, nullptr, stream);
    }
    size_t getSerializationSize() const noexcept override { return combinedBytes; }
    void serialize(void* destination) const noexcept override {
        fc1.serialize(destination);
        std::memcpy(static_cast<uint8_t*>(destination) + payloadBytes, parameters.data(), normBytes);
    }
    void destroy() noexcept override { delete this; }
};

class NormCreator final : public IPluginCreator {
    PluginField payload{"payload", nullptr, PluginFieldType::kINT8, static_cast<int32_t>(combinedBytes)};
    PluginFieldCollection collection{1, &payload};
public:
    const char* getPluginName() const noexcept override { return combinedName; }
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
        if (!bytes || size != combinedBytes) return nullptr;
        try { return new NormalizedProjection(static_cast<const uint8_t*>(bytes)); } catch (...) { return nullptr; }
    }
};
REGISTER_TENSORRT_PLUGIN(NormCreator);
}
