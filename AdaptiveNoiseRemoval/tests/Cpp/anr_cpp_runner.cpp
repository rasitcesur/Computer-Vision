
#include <algorithm>
#include <limits>
#include <cctype>
#include <stdexcept>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include "../../C++/AdaptiveNoiseRemoval.h"

struct ImageData { int width=0,height=0,channels=0; std::vector<std::uint8_t> data; };

static std::string readToken(std::istream& in) {
    std::string tok; char c;
    while (in.get(c)) {
        if (c == '#') { in.ignore(std::numeric_limits<std::streamsize>::max(), '\n'); continue; }
        if (!std::isspace(static_cast<unsigned char>(c))) { tok.push_back(c); break; }
    }
    while (in.get(c) && !std::isspace(static_cast<unsigned char>(c))) tok.push_back(c);
    return tok;
}

static ImageData readPnm(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open input file: " + path);
    const std::string magic = readToken(in);
    ImageData img; img.channels = (magic == "P6") ? 3 : 1;
    img.width = std::stoi(readToken(in));
    img.height = std::stoi(readToken(in));
    const int maxval = std::stoi(readToken(in));
    if (maxval != 255) throw std::runtime_error("Only 8-bit PPM/PGM is supported.");
    img.data.resize(static_cast<size_t>(img.width) * img.height * img.channels);
    in.read(reinterpret_cast<char*>(img.data.data()), static_cast<std::streamsize>(img.data.size()));
    if (!in) throw std::runtime_error("Truncated PNM image.");
    return img;
}

static void writePnm(const std::string& path, const anr::PlanarImage& img) {
    std::ofstream out(path, std::ios::binary);
    out << (img.channels == 1 ? "P5\n" : "P6\n") << img.width << " " << img.height << "\n255\n";
    std::vector<std::uint8_t> raw(static_cast<size_t>(img.width) * img.height * img.channels);
    const size_t n = static_cast<size_t>(img.width) * img.height;
    if (img.channels == 1) {
        const float* p = img.planes[0].data;
        for (size_t i=0;i<n;i++) raw[i] = static_cast<std::uint8_t>(std::clamp(std::lround(p[i] * 255.0f), 0l, 255l));
    } else {
        const float* r = img.planes[0].data; const float* g = img.planes[1].data; const float* b = img.planes[2].data;
        for (size_t i=0;i<n;i++) {
            raw[3*i]   = static_cast<std::uint8_t>(std::clamp(std::lround(r[i] * 255.0f), 0l, 255l));
            raw[3*i+1] = static_cast<std::uint8_t>(std::clamp(std::lround(g[i] * 255.0f), 0l, 255l));
            raw[3*i+2] = static_cast<std::uint8_t>(std::clamp(std::lround(b[i] * 255.0f), 0l, 255l));
        }
    }
    out.write(reinterpret_cast<const char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "Usage: anr_cpp_runner <input.pnm> <output.pnm> <metrics.json> [runs] [warmup]\n";
        return 2;
    }
    const int runs = (argc > 4) ? std::stoi(argv[4]) : 5;
    const int warmup = (argc > 5) ? std::stoi(argv[5]) : 1;
    if (runs < 1 || warmup < 0) throw std::invalid_argument("Invalid run counts.");
    auto img = readPnm(argv[1]);
    anr::AdaptiveNoiseRemoval engine;
    anr::ImageView<std::uint8_t> view{img.data.data(), img.width, img.height, img.channels, img.width * img.channels};
    std::vector<double> elapsed; elapsed.reserve(runs);
    anr::Result last;
    for (int i=0;i<warmup + runs;i++) {
        last = engine.process(view);
        if (i >= warmup) elapsed.push_back(last.diagnostics.elapsed_ms);
    }
    const auto raw_elapsed = elapsed;
    std::sort(elapsed.begin(), elapsed.end());
    const double median = elapsed[elapsed.size()/2];
    if (last.denoised.width != img.width || last.denoised.height != img.height || last.denoised.channels != img.channels)
        throw std::runtime_error("Unexpected output shape.");
    for (const auto& plane : last.denoised.planes) {
        for (size_t i = 0; i < plane.size; ++i) {
            if (!std::isfinite(plane.data[i])) throw std::runtime_error("Non-finite output value.");
        }
    }
    writePnm(argv[2], last.denoised);
    std::ofstream js(argv[3]);
    js.setf(std::ios::fixed); js.precision(6);
    js << "{\n  \"engine\": \"cpp\",\n  \"median_elapsed_ms\": " << median
       << ",\n  \"warmup\": " << warmup << ",\n  \"runs\": " << runs
       << ",\n  \"diagnostics\": {\n"
       << "    \"estimated_global_sigma\": " << last.diagnostics.estimated_global_sigma << ",\n"
       << "    \"poisson_a\": " << last.diagnostics.poisson_a << ",\n"
       << "    \"gaussian_b\": " << last.diagnostics.gaussian_b << ",\n"
       << "    \"baseline_autocorr_rho0\": " << last.diagnostics.baseline_autocorr_rho0 << ",\n"
       << "    \"impulse_pixel_ratio\": " << last.diagnostics.impulse_pixel_ratio << ",\n"
       << "    \"rollback_pixel_ratio\": " << last.diagnostics.rollback_pixel_ratio << ",\n"
       << "    \"iterations_executed\": " << last.diagnostics.iterations_executed << ",\n"
       << "    \"elapsed_ms_last\": " << last.diagnostics.elapsed_ms << "\n"
       << "  }\n}\n";
    std::ofstream samples(std::string(argv[3]) + ".samples.csv");
    samples.precision(12);
    samples << "run,elapsed_ms\n";
    for (size_t i = 0; i < raw_elapsed.size(); ++i) samples << i + 1 << ',' << raw_elapsed[i] << '\n';
    if (!js || !samples) throw std::runtime_error("Cannot write metrics.");
    return 0;
}
