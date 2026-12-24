#include "lane.hpp"

int main(int argc, char** argv) try {
    require(argc == 11, "repeat screen offset [plan gold] x 4");
    constexpr int count = 240;
    std::vector<float> frames(count * width);
    std::ifstream source(argv[1], std::ios::binary);
    source.seekg(std::stoll(argv[2]));
    require(bool(source.read(reinterpret_cast<char*>(frames.data()), frames.size()*sizeof(float))), "short input");
    require(finite(frames.data(), frames.size()), "invalid frame");
    Logger logger;
    std::unique_ptr<IRuntime> runtime(createInferRuntime(logger));
    require(bool(runtime), "runtime unavailable");
    std::array<std::unique_ptr<ICudaEngine>,4> engines;
    std::array<Lane,4> lanes;
    std::array<std::array<float,4*count>,4> gold;
    for (int index=0; index<4; ++index) {
        std::ifstream file(argv[3+2*index],std::ios::binary|std::ios::ate);
        require(bool(file) && file.tellg()>0, "missing plan");
        std::vector<char> bytes(file.tellg());
        file.seekg(0);
        require(bool(file.read(bytes.data(), bytes.size())), "truncated plan");
        engines[index].reset(runtime->deserializeCudaEngine(bytes.data(),bytes.size()));
        auto& engine = engines[index];
        require(engine && engine->getNbIOTensors()==2, "bad engine");
        for (auto name : {"window", "logits"}) {
            require(engine->getTensorDataType(name)==DataType::kFLOAT && engine->getTensorFormat(name)==TensorFormat::kLINEAR, "bad IO");
        }
        std::ifstream target(argv[4+2*index],std::ios::binary);
        require(bool(target.read(reinterpret_cast<char*>(gold[index].data()),count*4*sizeof(float))), "missing scores");
        lanes[index].setup(*engine,1);
        lanes[index].capture();
    }
    const int orders[5][4] = {{0,1,3,2},{1,2,0,3},{2,3,1,0},{3,0,2,1},{2,0,1,3}};
    std::ofstream report("repeat.csv");
    report << std::setprecision(10) << "round,position,engine,request,wall_ms\n";
    for (int round=0; round<5; ++round) {
        int requests = round==4 ? 2400 : count;
        for (int position=0; position<4; ++position) {
            int index = orders[round][position];
            auto& lane = lanes[index];
            std::vector<double> times(requests);
            std::array<float,4> output;
            for (int request=-20; request<requests; ++request) {
                int sample = std::max(request,0)%count;
                lane.submit(frames.data()+sample*width,true,false,false);
                double duration = lane.collect(output.data());
                require(std::equal(output.begin(),output.end(),gold[index].begin()+4*sample), "output mismatch");
                if (request>=0) times[request]=duration;
            }
            for (int request=0; request<requests; ++request) {
                report << round << ',' << position << ',' << index << ',' << request << ',' << times[request] << '\n';
            }
            report.flush();
            require(bool(report), "write error");
            std::cerr << "completed " << round << ' ' << index << '\n';
        }
    }
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
