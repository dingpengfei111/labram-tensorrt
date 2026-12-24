#include "lane.hpp"

void pipeFrames(Lane& lane) {
    std::vector<float> frame(width);
    std::array<float,4> scores{};
    while (std::cin.read(reinterpret_cast<char*>(frame.data()), width*sizeof(float))) {
        require(finite(frame.data(),width),"invalid frame");
        lane.submit(frame.data(),true,false,false);
        lane.collect(scores.data());
        require(finite(scores.data(),4),"invalid logits");
        std::cout.write(reinterpret_cast<char*>(scores.data()),sizeof(scores)).flush();
        require(bool(std::cout),"write error");
    }
    require(std::cin.gcount()==0 && std::cin.eof(),"truncated frame");
}

int main(int argc, char** argv) try {
    require(argc==8,"decoder plan mode batch source offset count prefix");
    std::string mode(argv[2]), prefix(argv[7]);
    int batch=std::stoi(argv[3]), count=std::stoi(argv[6]);
    require(batch>=1 && batch<=32 && count>0 && count<=11641,"invalid size");
    require(mode=="day" || mode=="bench" || mode=="profile" || mode=="stream", "bad mode");
    if (mode!="bench") require(batch==1,"only benchmarks allow batching");
    std::ifstream file(argv[1],std::ios::binary|std::ios::ate);
    require(bool(file) && file.tellg()>0,"invalid plan");
    std::vector<char> bytes(file.tellg());
    file.seekg(0);
    require(bool(file.read(bytes.data(),bytes.size())),"short plan");
    Logger logger;
    std::unique_ptr<IRuntime> runtime(createInferRuntime(logger));
    require(bool(runtime),"runtime unavailable");
    std::unique_ptr<ICudaEngine> engine(runtime->deserializeCudaEngine(bytes.data(),bytes.size()));
    require(engine && engine->getNbIOTensors()==2 && engine->getTensorIOMode("window")==TensorIOMode::kINPUT &&
        engine->getTensorIOMode("logits")==TensorIOMode::kOUTPUT,"invalid model");
    for (auto name : {"window","logits"})
        require(engine->getTensorDataType(name)==DataType::kFLOAT && engine->getTensorFormat(name)==TensorFormat::kLINEAR,
                "expected contiguous FP32 I/O");
    std::vector<char>().swap(bytes);
    std::array<Lane,2> lanes;
    lanes[0].setup(*engine,batch);
    auto captureStart = Clock::now();
    lanes[0].capture();
    std::cerr << "capture_ms " << elapsed(captureStart) << '\n';
    if (mode=="stream") {
        pipeFrames(lanes[0]);
        return 0;
    }
    std::ifstream source(argv[4],std::ios::binary);
    source.seekg(std::stoll(argv[5]));
    if (mode=="day") {
        std::vector<float> frame(width), scores(count*4);
        for (int index=0; index<count; ++index) {
            require(bool(source.read(reinterpret_cast<char*>(frame.data()),width*sizeof(float))) && finite(frame.data(),width),"invalid frame");
            lanes[0].submit(frame.data(),true,false,false);
            lanes[0].collect(scores.data()+index*4);
        }
        require(finite(scores.data(),count*4),"invalid logits");
        std::ofstream result(prefix+".bin",std::ios::binary);
        require(bool(result.write(reinterpret_cast<char*>(scores.data()),scores.size()*sizeof(float))),"output failed");
        return 0;
    }
    std::vector<float> data((count+batch)*width);
    require(count>=batch && bool(source.read(reinterpret_cast<char*>(data.data()),count*width*sizeof(float))) &&
            finite(data.data(),count*width),"bad data");
    std::copy_n(data.data(),batch*width,data.data()+count*width);
    if (batch==1) {
        lanes[1].setup(*engine,batch);
        lanes[1].capture();
    }
    std::ofstream stats(prefix+".csv");
    stats<<std::setprecision(10)<<"run,mode,request,wall_ms,total_ms,h2d_ms,device_ms,d2h_ms\n";
    std::vector<std::string> methods={"pageable","pinned","graph","dual","dual","graph","pinned","pageable"};
    if (batch>1) methods={"graph","graph"};
    if (mode=="profile") methods={"pinned","graph"};
    int requests=mode=="profile" ? 12 : count;
    std::vector<float> gold;
    if (mode=="profile") check(cudaProfilerStart());
    for (int run=0; run<int(methods.size()); ++run) {
        const auto& method=methods[run];
        int depth=method=="dual" ? 2 : 1;
        bool graph=method=="graph" || method=="dual";
        std::vector<float> scores(requests*batch*4);
        std::vector<double> times(requests);
        for (int index=0; index<20; ++index) {
            Lane& lane=lanes[index%depth];
            lane.submit(data.data(),graph,method=="pageable",false);
            lane.collect(scores.data());
        }
        auto begin=Clock::now();
        for (int index=0; index<requests+depth; ++index) {
            Lane& lane=lanes[index%depth];
            if (index>=depth) times[index-depth]=lane.collect(scores.data()+(index-depth)*batch*4);
            if (index<requests) lane.submit(data.data()+((index*batch)%count)*width,graph,method=="pageable",false);
        }
        double total=elapsed(begin);
        require(finite(scores.data(),scores.size()),"invalid results");
        if (gold.empty()) gold=scores;
        require(scores==gold,"replay outputs changed");
        for (int index=0; index<requests; ++index) {
            std::array<float,3> stages{};
            if (index<20 && depth==1 && mode!="profile") {
                lanes[0].submit(data.data(),graph,method=="pageable",true);
                lanes[0].collect(scores.data());
                stages=lanes[0].stages();
            }
            stats<<run<<','<<method<<','<<index<<','<<times[index]<<','<<total<<','<<stages[0]<<','<<stages[1]<<','<<stages[2]<<'\n';
        }
    }
    if (mode=="profile") check(cudaProfilerStop());
    std::ofstream output(prefix+".bin",std::ios::binary);
    require(bool(output.write(reinterpret_cast<char*>(gold.data()),gold.size()*sizeof(float))) && bool(stats),"write failed");
    return 0;
} catch (const std::exception& error) {
    std::cerr<<error.what()<<'\n';
    return 1;
}
