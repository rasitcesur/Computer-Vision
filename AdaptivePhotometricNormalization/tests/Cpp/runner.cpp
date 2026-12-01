#include "AdaptivePhotometricNormalization.hpp"
#include <chrono>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <filesystem>
#include <stdexcept>
#include <string>
using namespace zermind::apn;
namespace fs=std::filesystem;
template<class T> void write(const fs::path& p, const std::vector<T>& data) {
    std::ofstream f(p,std::ios::binary); f.write(reinterpret_cast<const char*>(data.data()),data.size()*sizeof(T)); if(!f) throw std::runtime_error("Output write failed");
}
int main(int argc,char** argv) { try {
    if(argc!=8) throw std::runtime_error("Expected input output width height channels warmup runs");
    int w=std::stoi(argv[3]),h=std::stoi(argv[4]),c=std::stoi(argv[5]),warm=std::stoi(argv[6]),runs=std::stoi(argv[7]);
    std::vector<uint8_t> input(static_cast<size_t>(w)*h*c); std::ifstream f(argv[1],std::ios::binary); f.read(reinterpret_cast<char*>(input.data()),input.size()); if(!f) throw std::runtime_error("Input read failed");
    fs::path out=argv[2]; fs::create_directories(out); AdaptivePhotometricNormalization engine; ApnResult r;
    std::ofstream t(out/"timings.txt"); t<<std::setprecision(15);
    for(int i=-warm;i<runs;++i) { r=ApnResult{}; auto a=std::chrono::steady_clock::now(); r=engine.normalizeWithDiagnostics(input.data(),w,h,c); auto b=std::chrono::steady_clock::now(); if(i>=0) t<<std::chrono::duration<double,std::milli>(b-a).count()<<'\n'; }
    write(out/"image.bin",r.normalized_image); write(out/"illumination_map.bin",r.illumination_map); write(out/"transmission_map.bin",r.transmission_map); write(out/"gain_map.bin",r.gain_map); write(out/"rollback_alpha_map.bin",r.rollback_alpha_map); write(out/"status_bitmask.bin",r.status_bitmask); write(out/"validity_class.bin",r.validity_class);
    std::ofstream d(out/"diagnostics.txt"); d<<std::setprecision(10)<<r.estimated_sigma<<'\n'; for(float x:r.estimated_illuminant)d<<x<<'\n'; for(float x:r.estimated_airlight)d<<x<<'\n'; d<<r.applied_polarizer_strength<<'\n'; return 0;
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;} }
