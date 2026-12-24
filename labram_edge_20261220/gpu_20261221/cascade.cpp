#include "lane.hpp"

class Decoder {
    std::unique_ptr<ICudaEngine> engine;
    Lane lane;
public:
    Decoder(IRuntime& runtime, const char* path) {
        std::ifstream file(path,std::ios::binary|std::ios::ate);
        require(bool(file) && file.tellg()>0,"invalid plan");
        std::vector<char> bytes(file.tellg());
        file.seekg(0);
        require(bool(file.read(bytes.data(),bytes.size())),"short plan");
        engine.reset(runtime.deserializeCudaEngine(bytes.data(),bytes.size()));
        require(engine && engine->getNbIOTensors()==2 && engine->getTensorIOMode("window")==TensorIOMode::kINPUT &&
                engine->getTensorIOMode("logits")==TensorIOMode::kOUTPUT,"invalid model");
        for (auto name : {"window","logits"})
            require(engine->getTensorDataType(name)==DataType::kFLOAT && engine->getTensorFormat(name)==TensorFormat::kLINEAR,
                    "expected contiguous FP32 I/O");
        lane.setup(*engine,1);
        lane.capture();
    }
    void run(const float* frame, float* scores) {
        lane.submit(frame,true,false,false);
        lane.collect(scores);
        require(finite(scores,4),"nonfinite scores");
    }
};

int main(int argc, char** argv) try {
    require(argc==5,"cascade fast.plan reference.plan threshold [stream|audit]");
    float threshold=std::stof(argv[3]);
    require(std::isfinite(threshold) && threshold>=0,"invalid threshold");
    bool audit=std::string(argv[4])=="audit";
    require(audit || std::string(argv[4])=="stream","invalid mode");
    Logger logger;
    std::unique_ptr<IRuntime> runtime(createInferRuntime(logger));
    require(bool(runtime),"runtime unavailable");
    Decoder fast(*runtime,argv[1]), reference(*runtime,argv[2]);
    std::vector<float> frame(width);
    std::array<float,6> response{};
    while (std::cin.read(reinterpret_cast<char*>(frame.data()),width*sizeof(float))) {
        require(finite(frame.data(),width),"invalid frame");
        auto start=Clock::now();
        fast.run(frame.data(),response.data());
        auto ordered=response;
        std::sort(ordered.begin(),ordered.begin()+4);
        bool fallback=ordered[3]-ordered[2]<=threshold;
        if (fallback) reference.run(frame.data(),response.data());
        response[4]=fallback;
        response[5]=static_cast<float>(elapsed(start));
        std::cout.write(reinterpret_cast<char*>(response.data()),(audit ? 6 : 4)*sizeof(float)).flush();
        require(bool(std::cout),"write failed");
    }
    require(std::cin.gcount()==0 && std::cin.eof(),"truncated input");
    return 0;
} catch (const std::exception& error) {
    std::cerr<<error.what()<<'\n';
    return 1;
}
