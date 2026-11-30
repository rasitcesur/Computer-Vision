#include "AdaptiveEdgeDetection.h"
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <utility>
#include <cmath>
#include <iostream>
#include <random>
#include <vector>
using namespace vision::processing;
int main() {
    AdaptiveEdgeDetection detector;
    std::mt19937 rng(12345);
    for (auto [w,h] : {std::pair<int,int>{1,1},{1,19},{19,1},{2,3},{7,9},{15,16},{16,16},{23,24},{24,24},{129,95},{53,37},{256,130},{3,2}}) {
        std::vector<uint8_t> rgb(size_t(w)*h*3); for(auto &v:rgb) v=uint8_t(rng());
        for (bool ridge : {false,true}) for(bool spatial : {false,true}) {
            detector.setRidgeDetection(ridge); detector.setSpatialAdaptation(spatial);
            auto out=detector.applyCanny({rgb.data(),w,h,w*3,PixelFormat::Rgb24});
            assert(out.width==w && out.height==h && out.rowBytes==(w+7)/8);
            std::vector<uint8_t> expected(detector.getFlatEdgeMap(),detector.getFlatEdgeMap()+size_t(w)*h);
            for(int y=0;y<h;++y) for(int x=0;x<w;++x) {
                auto val=expected[size_t(y)*w+x]; assert(val<=1 && val==((out.data[size_t(y)*out.rowBytes+x/8]>>(7-x%8))&1));
                assert(std::isfinite(detector.getSubPixelX(x,y))&&std::isfinite(detector.getSubPixelY(x,y)));
            }
            for(auto fmt:{PixelFormat::Bgr24,PixelFormat::Argb32,PixelFormat::Abgr32,PixelFormat::Rgba32,PixelFormat::Bgra32}) {
                int n=fmt==PixelFormat::Bgr24?3:4, stride=w*n+7;
                std::vector<uint8_t> buf(size_t(h)*stride,0x55);
                for(int y=0;y<h;++y) for(int x=0;x<w;++x) {
                    auto* src=&rgb[(size_t(y)*w+x)*3]; auto* dst=&buf[size_t(y)*stride+x*n];
                    switch(fmt){case PixelFormat::Bgr24: case PixelFormat::Bgra32: dst[0]=src[2];dst[1]=src[1];dst[2]=src[0];break;
                    case PixelFormat::Argb32:dst[1]=src[0];dst[2]=src[1];dst[3]=src[2];break;
                    case PixelFormat::Abgr32:dst[1]=src[2];dst[2]=src[1];dst[3]=src[0];break;
                    case PixelFormat::Rgba32:dst[0]=src[0];dst[1]=src[1];dst[2]=src[2];break;default:assert(false);}
                }
                out=detector.applyCanny({buf.data(),w,h,stride,fmt});
                assert(std::equal(expected.begin(),expected.end(),detector.getFlatEdgeMap()));
            }
        }
    }
    assert(!detector.applyCanny({}).data);
    uint8_t pixel[3]={0,0,0};
    assert(!detector.applyCanny({pixel,1,1,2,PixelFormat::Rgb24}).data);
    detector.setSigma(0.0f); bool caught=false;
    try { detector.applyCanny({pixel,1,1,3,PixelFormat::Rgb24}); } catch(const std::invalid_argument&) { caught=true; }
    assert(caught);
    std::cout<<"PASS: 312 format/mode/size executions, padding, packing, subpixel, invalid input/configuration\n";
}
