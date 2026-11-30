#include "AdaptiveEdgeDetection.h"
#include <chrono>
#include <cmath>
#include <cstdint>
#include <string>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <vector>
using namespace vision::processing;
int main(int argc, char** argv) {
    if (argc != 8) return 2;
    int w=std::stoi(argv[1]), h=std::stoi(argv[2]), warm=std::stoi(argv[6]), n=std::stoi(argv[7]);
    std::ifstream in(argv[3], std::ios::binary);
    std::vector<uint8_t> rgb((std::istreambuf_iterator<char>(in)), {});
    if (w<=0 || h<=0 || rgb.size()!=size_t(w)*h*3 || n<1) return 2;
    ImageView view{rgb.data(),w,h,w*3,PixelFormat::Rgb24};
    AdaptiveEdgeDetection engine;
    if (std::string(argv[5]).rfind("global",0)==0) engine.setSpatialAdaptation(false);
    if (std::string(argv[5]).find("_ridge")!=std::string::npos) engine.setRidgeDetection(true);
    auto validate=[&](BitImageView bit){
        if(!bit.data || bit.width!=w || bit.height!=h || bit.rowBytes!=(w+7)/8 || bit.totalBytes!=size_t(bit.rowBytes)*h) throw std::runtime_error("packed shape");
        const auto* flat=engine.getFlatEdgeMap();
        if(!flat) throw std::runtime_error("null flat map");
        std::vector<uint8_t> copy(flat,flat+size_t(w)*h);
        for(int y=0;y<h;y++) for(int x=0;x<w;x++) {
            auto v=copy[size_t(y)*w+x];
            if(v>1 || v!=((bit.data[size_t(y)*bit.rowBytes+x/8]>>(7-x%8))&1)) throw std::runtime_error("packed / flat mismatch");
            if(v && (!std::isfinite(engine.getSubPixelX(x,y)) || !std::isfinite(engine.getSubPixelY(x,y)))) throw std::runtime_error("subpixel");
        }
        return copy;
    };
    auto first=validate(engine.applyCanny(view));
    for(int i=0;i<warm;i++) engine.applyCanny(view);
    std::vector<double> ms;
    for(int i=0;i<n;i++) {
        auto t=std::chrono::steady_clock::now(); auto bit=engine.applyCanny(view);
        ms.push_back(std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count());
        if(validate(bit)!=first) throw std::runtime_error("non-deterministic output");
    }
    std::ofstream out(argv[4],std::ios::binary); out.write(reinterpret_cast<const char*>(first.data()),first.size());
    std::cout.precision(12);
    std::cout<<"{\"samples_ms\":[";
    for(size_t i=0;i<ms.size();++i) { if(i) std::cout<<","; std::cout<<ms[i]; }
    std::cout<<"],\"effective_sigma\":"<<engine.getLastEffectiveSigma()<<",\"noise_std\":"<<engine.getLastNoiseStd()<<"}\n";
}
