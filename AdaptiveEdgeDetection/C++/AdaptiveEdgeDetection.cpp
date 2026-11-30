// Native C++17 reconstruction of the supplied Java reference pipeline.
// Preserves the public API and aligned reusable working buffers.
#include "AdaptiveEdgeDetection.h"
#include <limits>
#include <stdexcept>
namespace vision::processing {
namespace {
inline int javaRound(float x) { return static_cast<int>(std::floor(x + 0.5f)); }
inline int signum(int x) { return (x > 0) - (x < 0); }
inline int trailingZeros(uint64_t x) { int n=0; while ((x & 1u)==0) { ++n; x >>= 1; } return n; }
template<class T, class V> void fillRange(T* a, int lo, int hi, V v) { if (hi > lo) std::fill_n(a+lo,static_cast<size_t>(hi-lo),static_cast<T>(v)); }
}
BitImageView AdaptiveEdgeDetection::applyCanny(const ImageView& source) {
    if (!processImage(source)) return {};
    return packToZeroCopyBitImage();
}
AdaptiveEdgeDetection::IngestResult AdaptiveEdgeDetection::ingestImage(const ImageView& source) {
    int channels = source.format == PixelFormat::Gray8 ? 1 : (source.format == PixelFormat::Rgb24 || source.format == PixelFormat::Bgr24 ? 3 : 4);
    int colorMask=0; int stride=width_+1;
    std::fill_n(lumIntegralBuf_.data(),stride,int64_t{0});
    for (int y=0;y<height_;++y) {
        const uint8_t* row=source.data+size_t(y)*source.strideBytes;
        int64_t sum=0; int off=(y+1)*stride; lumIntegralBuf_[off]=0;
        for(int x=0;x<width_;++x) {
            const uint8_t* px=row+size_t(x)*channels; int r,g,b;
            switch(source.format) {
                case PixelFormat::Gray8: r=g=b=px[0]; break;
                case PixelFormat::Rgb24: case PixelFormat::Rgba32: r=px[0];g=px[1];b=px[2];break;
                case PixelFormat::Bgr24: case PixelFormat::Bgra32: b=px[0];g=px[1];r=px[2];break;
                case PixelFormat::Argb32: r=px[1];g=px[2];b=px[3];break;
                case PixelFormat::Abgr32: b=px[1];g=px[2];r=px[3];break;
                default: return {};
            }
            int i=y*width_+x; colorMask |= (r^g)|(g^b);
            fallbackPixelBuf_[i]=uint32_t((r<<16)|(g<<8)|b);
            int l=(r*77+g*150+b*29)>>8; lumBuf_[i]=l;
            sum+=l; lumIntegralBuf_[off+x+1]=lumIntegralBuf_[off-stride+x+1]+sum;
        }
    }
    return {fallbackPixelBuf_.data(),colorMask!=0};
}
BitImageView AdaptiveEdgeDetection::packToZeroCopyBitImage() {
    int rowBytes=(width_+7)/8; size_t n=size_t(rowBytes)*height_;
    std::fill_n(bitImageBuf_.data(),n,uint8_t{0});
    for(int y=0;y<height_;++y) for(int x=0;x<width_;++x)
        if(flatMapBuf_[size_t(y)*width_+x]) bitImageBuf_[size_t(y)*rowBytes+x/8] |= uint8_t(1u<<(7-x%8));
    return {bitImageBuf_.data(),width_,height_,rowBytes,n};
}

bool AdaptiveEdgeDetection::processImage(const ImageView& source) {
        if (!source.data || source.width <= 0 || source.height <= 0 || source.width > 65535 || source.height > 65535 || int64_t(source.width+1)*(source.height+1) > INT32_MAX/10-64 || static_cast<unsigned>(source.format)>static_cast<unsigned>(PixelFormat::Bgra32)) { width_=height_=picsize_=0; return false; }
        int channels=source.format==PixelFormat::Gray8?1:(source.format==PixelFormat::Rgb24||source.format==PixelFormat::Bgr24?3:4);
        if(source.strideBytes < source.width*channels) { width_=height_=picsize_=0; return false; }
        if(widGaussianKernel_<3||widGaussianKernel_>60||(!autoSigma_&&(!std::isfinite(sigma_)||sigma_<0.1f||sigma_>10.0f))) throw std::invalid_argument("invalid Gaussian configuration");
        width_=source.width; height_=source.height; picsize_=width_*height_; bitsetWords_=(picsize_+63)>>6;
        ensureCapacity(width_, height_);
        fillRange(flatMapBuf_.data(), 0, picsize_, (uint8_t) 0);
        fillRange(edgeBitsetBuf_.data(), 0, bitsetWords_, 0L);

        // Single-pass ingestion: extracts luminance, luminance integral, and branchless color flag
        IngestResult ingest = ingestImage(source);

        inferImageStatistics(lumBuf_.data());

        float effectiveSigma = autoSigma_ ? lastEffectiveSigma_ : sigma_;
        float effectivePercentile = autoHighPercentile_ ? lastEffectiveHighPercentile_ : highPercentile_;

        computeStepAndRidgeResponse(ingest.rgbPixels, ingest.isColor, effectiveSigma, widGaussianKernel_);

        float gradNoiseStd = std::max(0.5F, lastNoiseStd_) * lastFilterNoiseGain_;
        float rawNoiseFloor = std::max(3.4F, 3.3F * gradNoiseStd);
        float bgClipCap = rawNoiseFloor * 3.1F;
        float activeGate = rawNoiseFloor * 0.92F;

        buildAllGradientIntegrals(rawNoiseFloor * 0.45F, bgClipCap, activeGate);

        if (surroundSuppression_ && width_ >= 16 && height_ >= 16) {
            applyCoherenceGatedSurroundSuppression(effectiveSigma);
        }

        if (coarseMistySupport_ && width_ >= 24 && height_ >= 24) {
            fuseCoarseMistySpines(effectiveSigma, rawNoiseFloor);
        }

        if (phaseCongruencyFusion_ && width_ >= 16 && height_ >= 16) {
            computeMultiScalePhaseCongruency(gradNoiseStd);
        }

        int effectiveMinLen = 1;
        if (speckleFilter_) {
            effectiveMinLen = minEdgeLength_ > 0
                    ? minEdgeLength_
                    : std::max(6, javaRound(effectiveSigma * 5.2F));
        }

        if (spatialAdaptation_ && autoThreshold_ && width_ >= 16 && height_ >= 16) {
            lazySpatialActive_ = true;
            runOccupancyGatedAdaptivePipeline(effectiveSigma, rawNoiseFloor, effectivePercentile, effectiveMinLen);
        } else {
            lazySpatialActive_ = false;
            runGlobalPipeline(gradNoiseStd, rawNoiseFloor, effectivePercentile, effectiveMinLen);
        }
    
        return true;
}

void AdaptiveEdgeDetection::ensureCapacity(int32_t w, int32_t h) {
        int size = w * h;
        int words = (size + 63) >> 6;
        if (allocatedSize_ < size) {
            fallbackPixelBuf_.ensureCapacity(size);
            lumBuf_.ensureCapacity(size);
            channelBuf_.ensureCapacity(size);
            stackBuf_.ensureCapacity(size);
            compBuf_.ensureCapacity(size);
            flatMapBuf_.ensureCapacity(size);
            visitedBuf_.ensureCapacity(size);
            edgeBitsetBuf_.ensureCapacity(words);

            dirXBuf_.ensureCapacity(size);
            dirYBuf_.ensureCapacity(size);
            rawMagBuf_.ensureCapacity(size);
            nmsMagBuf_.ensureCapacity(size);
            subPixOffsetBuf_.ensureCapacity(size);
            workBufA_.ensureCapacity(size);
            workBufB_.ensureCapacity(size);
            phaseBuf_.ensureCapacity(size);

            int epCap = size / 3 + 32;
            endXBuf_.ensureCapacity(epCap);
            endYBuf_.ensureCapacity(epCap);
            backXBuf_.ensureCapacity(epCap);
            backYBuf_.ensureCapacity(epCap);
            endDirXBuf_.ensureCapacity(epCap);
            endDirYBuf_.ensureCapacity(epCap);
            bridgePixelsBuf_.ensureCapacity(size_t(epCap) * 10);

            allocatedSize_ = size;
            ridgeBuffersAllocated_ = false;
            coarseBuffersAllocated_ = false;
        }

        int rowBytes = (w + 7) >> 3;
        int requiredBitBytes = h * rowBytes + 8;
        if (allocatedBitImageBytes_ < requiredBitBytes) {
            bitImageBuf_.ensureCapacity(requiredBitBytes);
            allocatedBitImageBytes_ = requiredBitBytes;
        }

        int integralSize = (w + 1) * (h + 1);
        if (allocatedIntegralSize_ < integralSize) {
            lumIntegralBuf_.ensureCapacity(integralSize);
            energyIntegralA_.ensureCapacity(integralSize);
            energyIntegralClipped_.ensureCapacity(integralSize);
            energyIntegralB_.ensureCapacity(integralSize);
            energyIntegralC_.ensureCapacity(integralSize);
            activeCountIntegral_.ensureCapacity(integralSize);
            allocatedIntegralSize_ = integralSize;
        }

        if (coarseMistySupport_ && !coarseBuffersAllocated_) {
            coarseDirXBuf_.ensureCapacity(allocatedSize_);
            coarseDirYBuf_.ensureCapacity(allocatedSize_);
            coarseNmsBuf_.ensureCapacity(allocatedSize_);
            coarseBuffersAllocated_ = true;
        }

        if (ridgeDetection_ && !ridgeBuffersAllocated_) {
            ridgeSmoothBuf_.ensureCapacity(allocatedSize_);
            ridgeRxBuf_.ensureCapacity(allocatedSize_);
            ridgeRyBuf_.ensureCapacity(allocatedSize_);
            ridgeRxxBuf_.ensureCapacity(allocatedSize_);
            ridgeRyyBuf_.ensureCapacity(allocatedSize_);
            ridgeRxyBuf_.ensureCapacity(allocatedSize_);
            ridgeBuffersAllocated_ = true;
        }
    }

void AdaptiveEdgeDetection::inferImageStatistics(const int32_t* EDGE_RESTRICT lum) {
        const int w = width_;
        const int h = height_;
        if (w < 3 || h < 3) {
            lastNoiseStd_ = 0.5F;
            lastEdgeDensity_ = 0.05F;
            lastEffectiveSigma_ = sigma_;
            lastEffectiveHighPercentile_ = highPercentile_;
            return;
        }

        int step = std::max(1, std::min(w, h) / 256);
        auto* lapHist = lapHistBuf_.data();
        auto* gradHist = gradHistBuf_.data();
        std::fill_n(lapHist,2049,0);
        std::fill_n(gradHist,512,0);
        int sampleCount = 0;

        for (int y = 1; y < h - 1; y += step) {
            int rPrev = (y - 1) * w;
            int rCurr = y * w;
            int rNext = (y + 1) * w;

            for (int x = 1; x < w - 1; x += step) {
                int nw = lum[rPrev + x - 1];
                int n = lum[rPrev + x];
                int ne = lum[rPrev + x + 1];
                int west = lum[rCurr + x - 1];
                int c = lum[rCurr + x];
                int east = lum[rCurr + x + 1];
                int sw = lum[rNext + x - 1];
                int s = lum[rNext + x];
                int se = lum[rNext + x + 1];

                int lap = std::abs(nw + ne + sw + se + 4 * c - 2 * (n + s + west + east));
                lapHist[lap]++;

                int gx = east - west;
                int gy = s - n;
                int mag = (int) (std::sqrt(gx * gx + gy * gy) * 0.5);
                gradHist[mag < 511 ? mag : 511]++;
                sampleCount++;
            }
        }

        if (sampleCount == 0) {
            lastNoiseStd_ = 0.5F;
            lastEdgeDensity_ = 0.05F;
            lastEffectiveSigma_ = 1.0F;
            lastEffectiveHighPercentile_ = 0.85F;
            return;
        }

        int halfSamples = sampleCount >> 1;
        int cum = 0;
        int medianLap = 0;
        for (int i = 0; i < 2049; i++) {
            cum += lapHist[i];
            if (cum >= halfSamples) {
                medianLap = i;
                break;
            }
        }
        lastNoiseStd_ = medianLap / 4.04694F;

        double diagonal = std::sqrt((double) w * w + (double) h * h);
        float resSigma = (float) std::pow(diagonal / 1000.0, 0.42);
        resSigma = std::max(0.85F, std::min(2.00F, resSigma));
        float noiseBoost = lastNoiseStd_ > 2.0F ? (lastNoiseStd_ - 2.0F) * 0.14F : 0.0F;
        lastEffectiveSigma_ = std::max(0.85F, std::min(2.80F, resSigma + noiseBoost));

        int noiseGateBin = std::min(510, std::max(10, javaRound(lastNoiseStd_ * 4.5F)));
        int strongGradPixels = 0;
        for (int b = noiseGateBin + 1; b < 512; b++) {
            strongGradPixels += gradHist[b];
        }

        lastEdgeDensity_ = (float) strongGradPixels / sampleCount;
        float computedPct = 0.85F - (lastEdgeDensity_ * 0.62F);
        lastEffectiveHighPercentile_ = std::max(0.63F, std::min(0.87F, computedPct));
    }

void AdaptiveEdgeDetection::computeStepAndRidgeResponse(const uint32_t* EDGE_RESTRICT rgbPixels,
                                     bool isColor,
                                     float sigmaVal,
                                     int32_t maxKernelWidth) {
        float kernelGainOut=0.0f;
        const int kWidth = buildDerivativeKernels(sigmaVal, maxKernelWidth,
                gKernelBuf_.data(), d1KernelBuf_.data(), d2KernelBuf_.data(), kernelGainOut);
        lastFilterNoiseGain_ = kernelGainOut;
        const float earlyGate = std::max(0.4F, lastNoiseStd_ * lastFilterNoiseGain_ * 0.40F);
        const int size = picsize_;

        if (colorEdges_ && isColor && rgbPixels != nullptr) {
            auto* gxx = rawMagBuf_.data();
            auto* gyy = nmsMagBuf_.data();
            auto* gxy = phaseBuf_.data();
            auto* ch = channelBuf_.data();
            fillRange(gxx, 0, size, 0.0F);
            fillRange(gyy, 0, size, 0.0F);
            fillRange(gxy, 0, size, 0.0F);

            for (int s = 16; s >= 0; s -= 8) {
                for (int i = 0; i < size; i++) {
                    ch[i] = (rgbPixels[i] >> s) & 0xFF;
                }
                convolveVerticalIntToFloat(ch, workBufA_.data(), gKernelBuf_.data(), kWidth);
                convolveHorizontalIntToFloat(ch, workBufB_.data(), gKernelBuf_.data(), kWidth);
                accumulateTensorDerivativesTiled(workBufA_.data(), workBufB_.data(), gxx, gyy, gxy, d1KernelBuf_.data(), kWidth);
            }

            auto* dirX = dirXBuf_.data();
            auto* dirY = dirYBuf_.data();

            for (int i = 0; i < size; i++) {
                float xx = gxx[i];
                float yy = gyy[i];
                float xy = gxy[i];

                if (xx + yy <= EPSILON) {
                    gxx[i] = 0.0F;
                    dirX[i] = 0.0F;
                    dirY[i] = 0.0F;
                    continue;
                }

                float diff = xx - yy;
                float delta = (float) std::sqrt(diff * diff + 4.0F * xy * xy);
                float lambdaMax = 0.5F * (xx + yy + delta);
                gxx[i] = (float) std::sqrt(lambdaMax) * INV_SQRT3;

                float vx;
                float vy;
                if (diff >= 0.0F) {
                    vx = 0.5F * (diff + delta);
                    vy = xy;
                    if (vx == 0.0F && vy == 0.0F) {
                        vx = 1.0F;
                    }
                } else {
                    vx = xy;
                    vy = 0.5F * (-diff + delta);
                }

                float invNorm = 1.0F / (float) std::sqrt(vx * vx + vy * vy + EPSILON);
                dirX[i] = vx * invNorm;
                dirY[i] = vy * invNorm;
            }

            nonMaxSuppressionDevernay(dirX, dirY, rawMagBuf_.data(), nmsMagBuf_.data(), subPixOffsetBuf_.data(), earlyGate);

            if (ridgeDetection_ && width_ > 6 && height_ > 6) {
                convolveVerticalIntToFloat(lumBuf_.data(), workBufA_.data(), gKernelBuf_.data(), kWidth);
                fuseNonDestructiveStegerRidges(workBufA_.data(), gKernelBuf_.data(), d1KernelBuf_.data(), d2KernelBuf_.data(), kWidth, sigmaVal);
            }
        } else {
            convolveVerticalIntToFloat(lumBuf_.data(), workBufA_.data(), gKernelBuf_.data(), kWidth);
            convolveHorizontalIntToFloat(lumBuf_.data(), workBufB_.data(), gKernelBuf_.data(), kWidth);
            convolveHorizontalDiffFloat(workBufA_.data(), dirXBuf_.data(), d1KernelBuf_.data(), kWidth);
            convolveVerticalDiffFloat(workBufB_.data(), dirYBuf_.data(), d1KernelBuf_.data(), kWidth);

            auto* dirX = dirXBuf_.data();
            auto* dirY = dirYBuf_.data();
            auto* rawMag = rawMagBuf_.data();

            for (int i = 0; i < size; i++) {
                float gx = dirX[i];
                float gy = dirY[i];
                float magSq = gx * gx + gy * gy;
                if (magSq <= EPSILON) {
                    rawMag[i] = 0.0F;
                    dirX[i] = 0.0F;
                    dirY[i] = 0.0F;
                } else {
                    float mag = (float) std::sqrt(magSq);
                    float inv = 1.0F / mag;
                    rawMag[i] = mag;
                    dirX[i] = gx * inv;
                    dirY[i] = gy * inv;
                }
            }

            nonMaxSuppressionDevernay(dirX, dirY, rawMag, nmsMagBuf_.data(), subPixOffsetBuf_.data(), earlyGate);

            if (ridgeDetection_ && width_ > 6 && height_ > 6) {
                fuseNonDestructiveStegerRidges(workBufA_.data(), gKernelBuf_.data(), d1KernelBuf_.data(), d2KernelBuf_.data(), kWidth, sigmaVal);
            }
        }
    }

void AdaptiveEdgeDetection::buildAllGradientIntegrals(float orientGate, float bgClip, float activeGate) {
        const int w = width_;
        const int h = height_;
        const int stride = w + 1;
        auto* rawMag = rawMagBuf_.data();
        auto* dirX = dirXBuf_.data();
        auto* dirY = dirYBuf_.data();
        auto* intA = energyIntegralA_.data();
        auto* intClip = energyIntegralClipped_.data();
        auto* intB = energyIntegralB_.data();
        auto* intC = energyIntegralC_.data();
        auto* actInt = activeCountIntegral_.data();

        fillRange(intA, 0, stride, 0.0F);
        fillRange(intClip, 0, stride, 0.0F);
        fillRange(intB, 0, stride, 0.0F);
        fillRange(intC, 0, stride, 0.0F);
        fillRange(actInt, 0, stride, 0);

        for (int y = 0; y < h; y++) {
            float sumM = 0.0F;
            float sumClip = 0.0F;
            float sumC = 0.0F;
            float sumS = 0.0F;
            int sumAct = 0;

            int srcOff = y * w;
            int dstOff = (y + 1) * stride;
            int prevOff = y * stride;

            intA[dstOff] = 0.0F;
            intClip[dstOff] = 0.0F;
            intB[dstOff] = 0.0F;
            intC[dstOff] = 0.0F;
            actInt[dstOff] = 0;

            for (int x = 0; x < w; x++) {
                int idx = srcOff + x;
                float m = rawMag[idx];
                sumM += m;
                sumClip += (m < bgClip ? m : bgClip);
                if (m > activeGate) {
                    sumAct++;
                }
                if (m > orientGate) {
                    float dx = dirX[idx];
                    float dy = dirY[idx];
                    sumC += m * (dx * dx - dy * dy);
                    sumS += m * (2.0F * dx * dy);
                }
                int outIdx = dstOff + x + 1;
                int upIdx = prevOff + x + 1;
                intA[outIdx] = intA[upIdx] + sumM;
                intClip[outIdx] = intClip[upIdx] + sumClip;
                intB[outIdx] = intB[upIdx] + sumC;
                intC[outIdx] = intC[upIdx] + sumS;
                actInt[outIdx] = actInt[upIdx] + sumAct;
            }
        }
    }

void AdaptiveEdgeDetection::applyCoherenceGatedSurroundSuppression(float sigmaVal) {
        const int w = width_;
        const int h = height_;
        const int stride = w + 1;
        const int innerR = std::max(2, javaRound(sigmaVal * 1.6F));
        const int outerR = std::max(innerR + 3, javaRound(sigmaVal * 4.5F));
        auto* nmsMag = nmsMagBuf_.data();
        auto* intA = energyIntegralA_.data();
        auto* intB = energyIntegralB_.data();
        auto* intC = energyIntegralC_.data();
        auto* dirX = dirXBuf_.data();
        auto* dirY = dirYBuf_.data();
        const float strength = surroundStrength_;

        for (int y = 0; y < h; y++) {
            int rowOff = y * w;
            int oy0 = std::max(0, y - outerR);
            int oy1 = std::min(h, y + outerR + 1);
            int iy0 = std::max(0, y - innerR);
            int iy1 = std::min(h, y + innerR + 1);

            for (int x = 0; x < w; x++) {
                int idx = rowOff + x;
                float nms = nmsMag[idx];
                if (nms == 0.0F) {
                    continue;
                }

                int ox0 = std::max(0, x - outerR);
                int ox1 = std::min(w, x + outerR + 1);
                int ix0 = std::max(0, x - innerR);
                int ix1 = std::min(w, x + innerR + 1);

                int ringArea = std::max(1, (ox1 - ox0) * (oy1 - oy0) - (ix1 - ix0) * (iy1 - iy0));

                float ringM = rectSum(intA, stride, ox0, oy0, ox1, oy1)
                        - rectSum(intA, stride, ix0, iy0, ix1, iy1);
                if (ringM <= EPSILON) {
                    continue;
                }

                float ringC = rectSum(intB, stride, ox0, oy0, ox1, oy1)
                        - rectSum(intB, stride, ix0, iy0, ix1, iy1);
                float ringS = rectSum(intC, stride, ox0, oy0, ox1, oy1)
                        - rectSum(intC, stride, ix0, iy0, ix1, iy1);

                float coherence = (float) std::sqrt(ringC * ringC + ringS * ringS) / (ringM + EPSILON);
                float disorderWeight = 1.0F - coherence;

                if (disorderWeight > 0.38F) {
                    float dx = dirX[idx];
                    float dy = dirY[idx];
                    float cos2 = dx * dx - dy * dy;
                    float sin2 = 2.0F * dx * dy;

                    float nonCollinearMean = 0.5F * (ringM - cos2 * ringC - sin2 * ringS) / ringArea;
                    if (nonCollinearMean > 0.0F) {
                        float suppressed = nms - (strength * disorderWeight * nonCollinearMean);
                        float minRetained = nms * 0.58F;
                        nmsMag[idx] = suppressed > minRetained ? suppressed : minRetained;
                    }
                }
            }
        }
    }

void AdaptiveEdgeDetection::fuseCoarseMistySpines(float baseSigma, float rawNoiseFloor) {
        float kernelGainOut=0.0f;
        const int w = width_;
        const int h = height_;
        const int size = picsize_;
        float coarseSigma = std::min(4.0F, std::max(2.1F, baseSigma * 2.45F));
        int maxKw = std::min(widGaussianKernel_, 64);
        int ckWidth = buildDerivativeKernels(coarseSigma, maxKw,
                coarseGKernelBuf_.data(), coarseD1KernelBuf_.data(), coarseD2DummyBuf_.data(), kernelGainOut);
        float coarseNoiseStd = std::max(0.5F, lastNoiseStd_) * kernelGainOut;
        float coarseFloor = std::max(1.85F, 3.2F * coarseNoiseStd);

        convolveVerticalIntToFloat(lumBuf_.data(), workBufA_.data(), coarseGKernelBuf_.data(), ckWidth);
        convolveHorizontalIntToFloat(lumBuf_.data(), workBufB_.data(), coarseGKernelBuf_.data(), ckWidth);
        convolveHorizontalDiffFloat(workBufA_.data(), coarseDirXBuf_.data(), coarseD1KernelBuf_.data(), ckWidth);
        convolveVerticalDiffFloat(workBufB_.data(), coarseDirYBuf_.data(), coarseD1KernelBuf_.data(), ckWidth);

        auto* coarseRaw = workBufA_.data();
        auto* coarseSubPix = workBufB_.data();
        auto* cDirX = coarseDirXBuf_.data();
        auto* cDirY = coarseDirYBuf_.data();
        auto* cNmsArr = coarseNmsBuf_.data();

        for (int i = 0; i < size; i++) {
            float gx = cDirX[i];
            float gy = cDirY[i];
            float magSq = gx * gx + gy * gy;
            if (magSq <= EPSILON) {
                coarseRaw[i] = 0.0F;
                cDirX[i] = 0.0F;
                cDirY[i] = 0.0F;
            } else {
                float mag = (float) std::sqrt(magSq);
                float inv = 1.0F / mag;
                coarseRaw[i] = mag;
                cDirX[i] = gx * inv;
                cDirY[i] = gy * inv;
            }
        }

        nonMaxSuppressionDevernay(cDirX, cDirY, coarseRaw, cNmsArr, coarseSubPix, coarseFloor * 0.55F);

        auto* nmsMag = nmsMagBuf_.data();
        auto* rawMag = rawMagBuf_.data();
        auto* dirX = dirXBuf_.data();
        auto* dirY = dirYBuf_.data();
        auto* subPix = subPixOffsetBuf_.data();
        auto* intA = energyIntegralA_.data();
        auto* intClip = energyIntegralClipped_.data();

        const int stride = w + 1;
        const int checkR = 6;
        const int margin = 6;
        const float minCoarsePeak = coarseFloor * 1.75F;
        const float fineExclusionGate = rawNoiseFloor * 0.78F;

        for (int y = margin; y < h - margin; y++) {
            int rowOff = y * w;
            int ry0 = y - checkR;
            int ry1 = y + checkR + 1;

            for (int x = margin; x < w - margin; x++) {
                int idx = rowOff + x;
                float cNms = cNmsArr[idx];
                if (cNms < minCoarsePeak || nmsMag[idx] > 0.0F) {
                    continue;
                }

                float cdx = cDirX[idx];
                float cdy = cDirY[idx];

                // Branchless integer rounding replaces 10x javaRound calls per pixel
                int dx5 = fastRound(cdx * 5.0F);
                int dy5 = fastRound(cdy * 5.0F);
                float flankMean = 0.5F * (coarseRaw[(y + dy5) * w + (x + dx5)]
                        + coarseRaw[(y - dy5) * w + (x - dx5)]);
                if (cNms < flankMean * 1.30F) {
                    continue;
                }

                bool nearFineEdge = false;
                for (int r = -3; r <= 3; r++) {
                    int nx = x + fastRound(cdx * r);
                    int ny = y + fastRound(cdy * r);
                    if (nmsMag[ny * w + nx] >= fineExclusionGate) {
                        nearFineEdge = true;
                        break;
                    }
                }
                if (nearFineEdge) {
                    continue;
                }

                int rx0 = x - checkR;
                int rx1 = x + checkR + 1;
                float invArea = 1.0F / ((rx1 - rx0) * (ry1 - ry0));
                float unclipped = rectSum(intA, stride, rx0, ry0, rx1, ry1) * invArea;
                float clipped = rectSum(intClip, stride, rx0, ry0, rx1, ry1) * invArea;
                if (unclipped > clipped * 1.24F + rawNoiseFloor * 0.40F) {
                    continue;
                }

                float equivStrength = std::max(rawNoiseFloor * 1.38F, cNms * 1.08F);
                nmsMag[idx] = equivStrength;
                if (equivStrength > rawMag[idx]) {
                    rawMag[idx] = equivStrength;
                }
                dirX[idx] = cdx;
                dirY[idx] = cdy;
                subPix[idx] = coarseSubPix[idx];
            }
        }
    }

void AdaptiveEdgeDetection::computeMultiScalePhaseCongruency(float noiseFloor) {
        const int w = width_;
        const int h = height_;
        const int stride = w + 1;
        auto* lumInt = lumIntegralBuf_.data();
        auto* nmsMag = nmsMagBuf_.data();
        auto* phase = phaseBuf_.data();

        const int maxR = PC_RADII[4 - 1];
        const float pcNoiseThreshold = std::max(2.2F, noiseFloor * 1.25F) * 4;

        float invSideArea[4]{};
        float invCenterArea[4]{};
        for (int s = 0; s < 4; s++) {
            int r = PC_RADII[s];
            int hr = r >> 1;
            invSideArea[s] = 1.0F / (r * (2 * r + 1));
            invCenterArea[s] = 1.0F / ((2 * hr + 1) * (2 * hr + 1));
        }

        fillRange(phase, 0, picsize_, 0.0F);

        for (int y = 0; y < h; y++) {
            int rowOff = y * w;
            bool yInner = y >= maxR && y < h - maxR - 1;

            for (int x = 0; x < w; x++) {
                int idx = rowOff + x;
                if (nmsMag[idx] == 0.0F) {
                    continue;
                }

                bool safeInterior = yInner && x >= maxR && x < w - maxR - 1;
                float sumOddX = 0.0F;
                float sumOddY = 0.0F;
                float sumEven = 0.0F;
                float sumAmp = 0.0F;

                if (safeInterior) {
                    for (int s = 0; s < 4; s++) {
                        int r = PC_RADII[s];
                        int hr = r >> 1;
                        float invSide = invSideArea[s];

                        float leftMean = rectSum(lumInt, stride, x - r, y - r, x, y + r + 1) * invSide;
                        float rightMean = rectSum(lumInt, stride, x + 1, y - r, x + r + 1, y + r + 1) * invSide;
                        float topMean = rectSum(lumInt, stride, x - r, y - r, x + r + 1, y) * invSide;
                        float botMean = rectSum(lumInt, stride, x - r, y + 1, x + r + 1, y + r + 1) * invSide;
                        float centerMean = rectSum(lumInt, stride, x - hr, y - hr,
                                x + hr + 1, y + hr + 1) * invCenterArea[s];

                        float oddX = rightMean - leftMean;
                        float oddY = botMean - topMean;
                        float even = (centerMean - 0.25F * (leftMean + rightMean + topMean + botMean)) * 1.414F;

                        float amp = (float) std::sqrt(oddX * oddX + oddY * oddY + even * even);
                        sumOddX += oddX;
                        sumOddY += oddY;
                        sumEven += even;
                        sumAmp += amp;
                    }
                } else {
                    for (int s = 0; s < 4; s++) {
                        int r = PC_RADII[s];
                        int hr = r >> 1;
                        float leftMean = meanClampedLong(lumInt, stride, x - r, y - r, x, y + r + 1);
                        float rightMean = meanClampedLong(lumInt, stride, x + 1, y - r, x + r + 1, y + r + 1);
                        float topMean = meanClampedLong(lumInt, stride, x - r, y - r, x + r + 1, y);
                        float botMean = meanClampedLong(lumInt, stride, x - r, y + 1, x + r + 1, y + r + 1);
                        float centerMean = meanClampedLong(lumInt, stride, x - hr, y - hr, x + hr + 1, y + hr + 1);

                        float oddX = rightMean - leftMean;
                        float oddY = botMean - topMean;
                        float even = (centerMean - 0.25F * (leftMean + rightMean + topMean + botMean)) * 1.414F;

                        float amp = (float) std::sqrt(oddX * oddX + oddY * oddY + even * even);
                        sumOddX += oddX;
                        sumOddY += oddY;
                        sumEven += even;
                        sumAmp += amp;
                    }
                }

                float totalEnergy = (float) std::sqrt(sumOddX * sumOddX + sumOddY * sumOddY + sumEven * sumEven);
                float netEnergy = totalEnergy - pcNoiseThreshold;
                if (netEnergy > 0.0F && sumAmp > EPSILON) {
                    float pc = netEnergy / (sumAmp + 2.0F);
                    phase[idx] = pc > 1.0F ? 1.0F : pc;
                }
            }
        }
    }

void AdaptiveEdgeDetection::runOccupancyGatedAdaptivePipeline(float sigmaVal,
                                           float rawNoiseFloor,
                                           float effectivePct,
                                           int32_t minLen) {
        const int w = width_;
        const int h = height_;
        const int stride = w + 1;
        const int coreR = std::max(1, javaRound(sigmaVal * 1.3F));
        const int localR = std::max(coreR + 4, javaRound(sigmaVal * 6.2F));
        const int occR = std::max(8, javaRound(sigmaVal * 9.5F));
        const int sharpR = 3;

        lazyCoreR_ = coreR;
        lazyLocalR_ = localR;
        lazyOccR_ = occR;
        lazyNoiseFloorSq_ = rawNoiseFloor * rawNoiseFloor;

        auto* intA = energyIntegralA_.data();
        auto* intClip = energyIntegralClipped_.data();
        auto* actInt = activeCountIntegral_.data();
        auto* nmsMag = nmsMagBuf_.data();
        auto* phase = phaseBuf_.data();
        auto* snrNms = workBufA_.data();
        fillRange(snrNms, 0, picsize_, 0.0F);

        const float totalMeanGrad = intA[h * stride + w] / std::max(1, picsize_);
        const float globalRefL1 = std::max(rawNoiseFloor * 1.15F, totalMeanGrad * 1.2533F);
        const float noiseFloorSq = lazyNoiseFloorSq_;
        const float globalRefDenom = (float) std::sqrt(globalRefL1 * globalRefL1 + noiseFloorSq);
        const float minDetailRaw = std::max(5.0F, rawNoiseFloor * 1.42F);
        const bool usePhase = phaseCongruencyFusion_;
        const float phaseWeight = phaseBlendWeight_;

        float maxNorm = 0.0F;

        for (int y = 0; y < h; y++) {
            int rowOff = y * w;
            int ly0 = std::max(0, y - localR);
            int ly1 = std::min(h, y + localR + 1);
            int cy0 = std::max(0, y - coreR);
            int cy1 = std::min(h, y + coreR + 1);
            int oy0 = std::max(0, y - occR);
            int oy1 = std::min(h, y + occR + 1);
            int sy0 = std::max(0, y - sharpR);
            int sy1 = std::min(h, y + sharpR + 1);

            for (int x = 0; x < w; x++) {
                int idx = rowOff + x;
                float nVal = nmsMag[idx];
                // Lazy snrRaw optimization: skip ~90% of non-NMS pixels completely
                if (nVal == 0.0F) {
                    continue;
                }

                int lx0 = std::max(0, x - localR);
                int lx1 = std::min(w, x + localR + 1);
                int cx0 = std::max(0, x - coreR);
                int cx1 = std::min(w, x + coreR + 1);
                int ringArea = std::max(1, (lx1 - lx0) * (ly1 - ly0) - (cx1 - cx0) * (cy1 - cy0));
                float invRingArea = 1.2533F / ringArea;

                float unclippedL1 = (rectSum(intA, stride, lx0, ly0, lx1, ly1)
                        - rectSum(intA, stride, cx0, cy0, cx1, cy1)) * invRingArea;
                float clippedL1 = (rectSum(intClip, stride, lx0, ly0, lx1, ly1)
                        - rectSum(intClip, stride, cx0, cy0, cx1, cy1)) * invRingArea;

                int ox0 = std::max(0, x - occR);
                int ox1 = std::min(w, x + occR + 1);
                int occArea = std::max(1, (ox1 - ox0) * (oy1 - oy0));
                float occupancy = (float) rectSum(actInt, stride, ox0, oy0, ox1, oy1) / occArea;

                float clutterWeight = clamp((occupancy - 0.18F) / 0.22F, 0.0F, 1.0F);
                float blendedL1 = clippedL1 + clutterWeight * (unclippedL1 - clippedL1);
                float denom = (float) std::sqrt(blendedL1 * blendedL1 + noiseFloorSq);

                int sx0 = std::max(0, x - sharpR);
                int sx1 = std::min(w, x + sharpR + 1);
                float mean7x7 = rectSum(intA, stride, sx0, sy0, sx1, sy1)
                        / std::max(1, (sx1 - sx0) * (sy1 - sy0));
                float sharpness = nVal / (mean7x7 + EPSILON);

                float haloExcess = (unclippedL1 / (clippedL1 + rawNoiseFloor * 0.35F)) - 1.22F;
                float haloWeight = 1.0F;
                if (haloExcess > 0.0F && sharpness < 1.28F && nVal < unclippedL1 * 0.90F) {
                    float haloStrength = clamp(haloExcess / 0.85F, 0.0F, 1.0F);
                    float rampSoftness = clamp((1.28F - sharpness) / 0.35F, 0.0F, 1.0F);
                    haloWeight = 1.0F - 0.70F * haloStrength * rampSoftness;
                }

                float effectiveDenom = denom;
                float baseSnr = nVal / effectiveDenom;
                float interiorGain = 1.0F;

                if (nVal >= minDetailRaw && clutterWeight < 0.65F && sharpness > 1.60F) {
                    float sparsePurity = 1.0F - (clutterWeight / 0.65F);
                    float sharpPurity = clamp((sharpness - 1.60F) / 1.10F, 0.0F, 1.0F);
                    float motifConfidence = sparsePurity * sharpPurity;

                    if (effectiveDenom > globalRefDenom) {
                        effectiveDenom = effectiveDenom - motifConfidence * (effectiveDenom - globalRefDenom);
                        baseSnr = nVal / effectiveDenom;
                    }
                    if (baseSnr < 3.2F) {
                        float fade = (3.2F - baseSnr) / 3.2F;
                        interiorGain = 1.0F + 0.36F * motifConfidence * fade;
                    }
                }

                float snr = baseSnr * haloWeight * interiorGain;
                if (usePhase) {
                    snr += phase[idx] * 1.75F * phaseWeight * haloWeight;
                }

                snrNms[idx] = snr;
                if (snr > maxNorm) {
                    maxNorm = snr;
                }
            }
        }

        float snrFloor = 1.10F;
        if (maxNorm < snrFloor) {
            return;
        }

        float highSnr = computeUnifiedSnrThreshold(snrNms, maxNorm, effectivePct, snrFloor);
        float lowSnr = std::max(snrFloor * 0.64F, highSnr * lowToHighRatio_);

        hysteresisTrackerInitial(snrNms, highSnr, lowSnr, minLen > 1);

        if (gapLinking_ && maxGapLength_ > 0) {
            linkEndpointGapsAndJunctions(lowSnr * 0.44F, maxGapLength_);
        }

        if (minLen > 1) {
            pruneWeakShortComponents(snrNms, highSnr, lowSnr, minLen);
        }

        if (topologicalThinning_) {
            thinDiagonalStaircases(snrNms);
        }
    }

void AdaptiveEdgeDetection::runGlobalPipeline(float gradNoiseStd,
                           float noiseFloor,
                           float effectivePercentile,
                           int32_t effectiveMinLen) {
        auto* nmsMag = nmsMagBuf_.data();
        auto* phase = phaseBuf_.data();
        const int size = picsize_;
        float maxMag = 0.0F;

        for (int i = 0; i < size; i++) {
            float v = nmsMag[i];
            if (phaseCongruencyFusion_ && v > 0.0F) {
                v += phase[i] * noiseFloor * 1.65F * phaseBlendWeight_;
                nmsMag[i] = v;
            }
            if (v > maxMag) {
                maxMag = v;
            }
        }

        if (maxMag <= 0.0F || (autoThreshold_ && maxMag < noiseFloor)) {
            return;
        }

        float highThresh;
        float lowThresh;

        if (autoThreshold_) {
            highThresh = computeUnifiedSnrThreshold(nmsMag, maxMag, effectivePercentile, noiseFloor);
            lowThresh = std::max(noiseFloor * 0.55F, highThresh * lowToHighRatio_);
        } else {
            int low = std::min(threshold1_, threshold2_);
            int high = std::max(threshold1_, threshold2_);
            float scale = maxMag / 255.0F;
            highThresh = high * scale;
            lowThresh = low * scale;
        }

        hysteresisTrackerInitial(nmsMag, highThresh, lowThresh, effectiveMinLen > 1);

        if (gapLinking_ && maxGapLength_ > 0) {
            float bridgeMinGrad = std::min(lowThresh * 0.38F, gradNoiseStd * 1.5F);
            linkEndpointGapsAndJunctions(bridgeMinGrad, maxGapLength_);
        }

        if (effectiveMinLen > 1) {
            pruneWeakShortComponents(nmsMag, highThresh, lowThresh, effectiveMinLen);
        }

        if (topologicalThinning_) {
            thinDiagonalStaircases(nmsMag);
        }
    }

float AdaptiveEdgeDetection::computeUnifiedSnrThreshold(const float* EDGE_RESTRICT mag,
                                     float maxVal,
                                     float percentile,
                                     float floorVal) {
        auto* hist = otsuHist1024_.data();
        const int bins = 1024;
        std::fill_n(hist,bins,0);
        int total = 0;
        const float candidateGate = floorVal * 0.65F;
        const float scale = (bins - 1) / maxVal;
        const int size = picsize_;

        for (int i = 0; i < size; i++) {
            float m = mag[i];
            if (m >= candidateGate) {
                hist[std::clamp(static_cast<int>(m * scale), 0, bins - 1)]++;
                total++;
            }
        }

        if (total == 0) {
            return floorVal;
        }

        float pctHigh = percentileFromHistogram(hist, bins, total, scale, percentile);
        if (useOtsuThreshold_) {
            float otsuHigh = otsuFromHistogram(hist, bins, total, scale);
            return std::max(floorVal * 1.15F, 0.40F * otsuHigh + 0.60F * pctHigh);
        }
        return std::max(floorVal * 1.15F, pctHigh);
    }

void AdaptiveEdgeDetection::hysteresisTrackerInitial(float* EDGE_RESTRICT magnitude,
                                  float highThreshold,
                                  float lowThreshold,
                                  bool filterTinyDust) {
        const int w = width_;
        const int h = height_;
        auto* flatMap = flatMapBuf_.data();
        auto* stack = stackBuf_.data();
        auto* comp = compBuf_.data();
        auto* dirX = dirXBuf_.data();
        auto* dirY = dirYBuf_.data();
        const float midThresh = 0.5F * (lowThreshold + highThreshold);
        const bool useAng = angularHysteresis_;
        const float cosThresh = angularCosThreshold_;

        for (int y = 0; y < h; y++) {
            int rowOffset = y * w;
            for (int x = 0; x < w; x++) {
                int idx = rowOffset + x;
                if (magnitude[idx] < highThreshold || flatMap[idx] != 0) {
                    continue;
                }

                int stackTop = 0;
                int compSize = 0;
                int minBx = x;
                int maxBx = x;
                int minBy = y;
                int maxBy = y;

                setEdgePixel(idx);
                stack[stackTop++] = (static_cast<uint32_t>(y) << 16) | x;
                if (filterTinyDust) {
                    comp[compSize++] = idx;
                }

                while (stackTop > 0) {
                    int packed = stack[--stackTop];
                    int cx = packed & 0xFFFF;
                    int cy = (static_cast<uint32_t>(packed) >> 16);
                    int curr = cy * w + cx;
                    float gcx = dirX[curr];
                    float gcy = dirY[curr];

                    if (cx < minBx) minBx = cx;
                    if (cx > maxBx) maxBx = cx;
                    if (cy < minBy) minBy = cy;
                    if (cy > maxBy) maxBy = cy;

                    int ny0 = cy > 0 ? cy - 1 : 0;
                    int ny1 = cy < h - 1 ? cy + 1 : h - 1;
                    int nx0 = cx > 0 ? cx - 1 : 0;
                    int nx1 = cx < w - 1 ? cx + 1 : w - 1;

                    for (int ny = ny0; ny <= ny1; ny++) {
                        int nRowOffset = ny * w;
                        for (int nx = nx0; nx <= nx1; nx++) {
                            int nIdx = nRowOffset + nx;
                            if (flatMap[nIdx] == 0) {
                                float nVal = magnitude[nIdx];
                                if (nVal >= lowThreshold) {
                                    if (useAng && nVal < midThresh) {
                                        float dot = std::abs(gcx * dirX[nIdx] + gcy * dirY[nIdx]);
                                        if (dot < cosThresh) {
                                            continue;
                                        }
                                    }
                                    setEdgePixel(nIdx);
                                    stack[stackTop++] = (static_cast<uint32_t>(ny) << 16) | nx;
                                    if (filterTinyDust) {
                                        comp[compSize++] = nIdx;
                                    }
                                }
                            }
                        }
                    }
                }

                if (filterTinyDust) {
                    int maxSpan = std::max(maxBx - minBx + 1, maxBy - minBy + 1);
                    if (compSize < 4 || maxSpan < 3) {
                        for (int k = 0; k < compSize; k++) {
                            int cIdx = comp[k];
                            clearEdgePixel(cIdx);
                            magnitude[cIdx] = 0.0F;
                        }
                    }
                }
            }
        }
    }

void AdaptiveEdgeDetection::linkEndpointGapsAndJunctions(float minBridgeVal, int32_t maxGap) {
        const int w = width_;
        const int h = height_;
        if (w < 5 || h < 5) {
            return;
        }

        auto* flatMap = flatMapBuf_.data();
        auto* bitset = edgeBitsetBuf_.data();
        auto* dirX = dirXBuf_.data();
        auto* dirY = dirYBuf_.data();
        const int words = bitsetWords_;
        int endpointCount = 0;

        for (int wordIdx = 0; wordIdx < words; wordIdx++) {
            uint64_t word = bitset[wordIdx];
            if (word == 0L) {
                continue;
            }
            int baseIdx = wordIdx << 6;
            while (word != 0L) {
                int bit = trailingZeros(word);
                word &= (word - 1L);
                int idx = baseIdx + bit;
                if (idx < w || idx >= picsize_ - w || flatMap[idx] == 0) {
                    continue;
                }
                int y = idx / w;
                int x = idx - y * w;
                if (x == 0 || x == w - 1) {
                    continue;
                }

                int nCount = 0;
                int sumNx = 0;
                int sumNy = 0;

                for (int dy = -1; dy <= 1; dy++) {
                    int rOff = (y + dy) * w;
                    for (int dx = -1; dx <= 1; dx++) {
                        if (dx == 0 && dy == 0) {
                            continue;
                        }
                        if (flatMap[rOff + x + dx] != 0) {
                            nCount++;
                            sumNx += dx;
                            sumNy += dy;
                        }
                    }
                }

                bool isEndpoint = (nCount == 1)
                        || (nCount == 2 && (std::abs(sumNx) + std::abs(sumNy) >= 3));
                if (!isEndpoint) {
                    continue;
                }

                int immediateBackX = x + (nCount == 1 ? sumNx : signum(sumNx));
                int immediateBackY = y + (nCount == 1 ? sumNy : signum(sumNy));
                int prevX = x;
                int prevY = y;
                int currBackX = immediateBackX;
                int currBackY = immediateBackY;

                for (int step = 0; step < 3; step++) {
                    int nextBx = -1;
                    int nextBy = -1;
                    for (int dy = -1; dy <= 1; dy++) {
                        int ny = currBackY + dy;
                        if (ny < 0 || ny >= h) {
                            continue;
                        }
                        int nyOff = ny * w;
                        for (int dx = -1; dx <= 1; dx++) {
                            int nx = currBackX + dx;
                            if (nx < 0 || nx >= w) {
                                continue;
                            }
                            if ((nx == currBackX && ny == currBackY) || (nx == prevX && ny == prevY)) {
                                continue;
                            }
                            if (flatMap[nyOff + nx] != 0) {
                                nextBx = nx;
                                nextBy = ny;
                                break;
                            }
                        }
                        if (nextBx != -1) {
                            break;
                        }
                    }
                    if (nextBx != -1) {
                        prevX = currBackX;
                        prevY = currBackY;
                        currBackX = nextBx;
                        currBackY = nextBy;
                    } else {
                        break;
                    }
                }

                int vx = x - currBackX;
                int vy = y - currBackY;
                if (vx == 0 && vy == 0) {
                    continue;
                }

                if (endpointCount >= static_cast<int>(endXBuf_.capacity())) {
                    int newCap = static_cast<int>(endXBuf_.capacity()) * 2;
                    endXBuf_.growPreserve(newCap, endpointCount);
                    endYBuf_.growPreserve(newCap, endpointCount);
                    backXBuf_.growPreserve(newCap, endpointCount);
                    backYBuf_.growPreserve(newCap, endpointCount);
                    endDirXBuf_.growPreserve(newCap, endpointCount);
                    endDirYBuf_.growPreserve(newCap, endpointCount);
                    bridgePixelsBuf_.growPreserve(size_t(newCap) * 10, 0);
                }

                endXBuf_[endpointCount] = x;
                endYBuf_[endpointCount] = y;
                backXBuf_[endpointCount] = immediateBackX;
                backYBuf_[endpointCount] = immediateBackY;
                endDirXBuf_[endpointCount] = vx;
                endDirYBuf_[endpointCount] = vy;
                endpointCount++;
            }
        }

        if (endpointCount == 0) {
            return;
        }

        int bridgeCount = 0;
        const int baseSearchRadius = maxGap + 1;
        const int maxSearchRadius = tJunctionSnapping_ ? maxGap + 2 : baseSearchRadius;

        for (int i = 0; i < endpointCount; i++) {
            int ex = endXBuf_[i];
            int ey = endYBuf_[i];
            int bx = backXBuf_[i];
            int by = backYBuf_[i];
            float vx = endDirXBuf_[i];
            float vy = endDirYBuf_[i];
            float invNorm = 1.0F / (float) std::sqrt(vx * vx + vy * vy);
            vx *= invNorm;
            vy *= invNorm;

            int bestTx = -1;
            int bestTy = -1;
            float bestScore = -1.0F;

            int minY = std::max(0, ey - maxSearchRadius);
            int maxY = std::min(h - 1, ey + maxSearchRadius);
            int minX = std::max(0, ex - maxSearchRadius);
            int maxX = std::min(w - 1, ex + maxSearchRadius);

            for (int ty = minY; ty <= maxY; ty++) {
                int tyOff = ty * w;
                for (int tx = minX; tx <= maxX; tx++) {
                    if (flatMap[tyOff + tx] == 0) {
                        continue;
                    }

                    int dx = tx - ex;
                    int dy = ty - ey;
                    int chebyshevDist = std::max(std::abs(dx), std::abs(dy));
                    if (chebyshevDist < 2 || chebyshevDist > maxSearchRadius) {
                        continue;
                    }

                    float dist = (float) std::sqrt(dx * dx + dy * dy);
                    float cosAngle = (dx * vx + dy * vy) / dist;

                    int tIdx = tyOff + tx;
                    float wallNormalAlign = std::abs(vx * dirX[tIdx] + vy * dirY[tIdx]);
                    bool isTJunctionCandidate = tJunctionSnapping_
                            && cosAngle >= 0.78F
                            && wallNormalAlign >= 0.65F;

                    if (chebyshevDist > baseSearchRadius && !isTJunctionCandidate) {
                        continue;
                    }
                    if (cosAngle < 0.35F) {
                        continue;
                    }

                    if (!isValidBridge(ex, ey, bx, by, tx, ty, minBridgeVal, isTJunctionCandidate)) {
                        continue;
                    }

                    float midVal = evaluateLazyRawSnr((ex + tx) >> 1, (ey + ty) >> 1);
                    float junctionBonus = isTJunctionCandidate ? 0.35F * wallNormalAlign : 0.0F;
                    float score = (cosAngle * 2.0F + junctionBonus) / dist + (midVal * 0.08F);
                    if (score > bestScore) {
                        bestScore = score;
                        bestTx = tx;
                        bestTy = ty;
                    }
                }
            }

            if (bestTx != -1) {
                bridgeCount = collectBresenhamInnerPixels(ex, ey, bestTx, bestTy, bridgePixelsBuf_.data(), bridgeCount);
            }
        }

        for (int i = 0; i < bridgeCount; i++) {
            setEdgePixel(bridgePixelsBuf_[i]);
        }
    }

bool AdaptiveEdgeDetection::isValidBridge(int32_t x0, int32_t y0,
                       int32_t backX, int32_t backY,
                       int32_t x1, int32_t y1,
                       float minVal,
                       bool isTJunction) const {
        const int w = width_;
        const int h = height_;
        auto* flatMap = flatMapBuf_.data();

        int dx = std::abs(x1 - x0);
        int dy = std::abs(y1 - y0);
        int sx = x0 < x1 ? 1 : -1;
        int sy = y0 < y1 ? 1 : -1;
        int err = dx - dy;

        int cx = x0;
        int cy = y0;
        int innerCount = 0;
        float valSum = 0.0F;

        while (true) {
            int e2 = 2 * err;
            if (e2 > -dy) {
                err -= dy;
                cx += sx;
            }
            if (e2 < dx) {
                err += dx;
                cy += sy;
            }
            if (cx == x1 && cy == y1) {
                break;
            }
            int cIdx = cy * w + cx;
            if (flatMap[cIdx] != 0) {
                return false;
            }
            if (innerCount == 0 && std::abs(cx - backX) <= 1 && std::abs(cy - backY) <= 1) {
                return false;
            }

            bool nearTarget = std::abs(cx - x1) <= 1 && std::abs(cy - y1) <= 1;
            if (!nearTarget) {
                if ((cx > 0 && flatMap[cIdx - 1] != 0 && !(cx - 1 == x0 && cy == y0))
                        || (cx < w - 1 && flatMap[cIdx + 1] != 0 && !(cx + 1 == x0 && cy == y0))
                        || (cy > 0 && flatMap[cIdx - w] != 0 && !(cx == x0 && cy - 1 == y0))
                        || (cy < h - 1 && flatMap[cIdx + w] != 0 && !(cx == x0 && cy + 1 == y0))) {
                    return false;
                }
            }

            valSum += evaluateLazyRawSnr(cx, cy);
            innerCount++;
        }

        if (innerCount == 0) {
            return false;
        }
        float requiredMean = isTJunction ? (minVal * 0.52F) : minVal;
        return (valSum / innerCount) >= requiredMean;
    }

int32_t AdaptiveEdgeDetection::collectBresenhamInnerPixels(int32_t x0, int32_t y0,
                                        int32_t x1, int32_t y1,
                                        int32_t* EDGE_RESTRICT outBuffer,
                                        int32_t count) const noexcept {
        const int w = width_;
        int dx = std::abs(x1 - x0);
        int dy = std::abs(y1 - y0);
        int sx = x0 < x1 ? 1 : -1;
        int sy = y0 < y1 ? 1 : -1;
        int err = dx - dy;

        int cx = x0;
        int cy = y0;

        while (true) {
            int e2 = 2 * err;
            if (e2 > -dy) {
                err -= dy;
                cx += sx;
            }
            if (e2 < dx) {
                err += dx;
                cy += sy;
            }
            if (cx == x1 && cy == y1) {
                break;
            }
            if (count < static_cast<int>(bridgePixelsBuf_.capacity())) {
                outBuffer[count++] = cy * w + cx;
            }
        }
        return count;
    }

void AdaptiveEdgeDetection::pruneWeakShortComponents(const float* EDGE_RESTRICT snrField,
                                  float highThreshold,
                                  float lowThreshold,
                                  int32_t minLen) {
        const int w = width_;
        const int h = height_;
        auto* flatMap = flatMapBuf_.data();
        auto* visited = visitedBuf_.data();
        auto* bitset = edgeBitsetBuf_.data();
        auto* stack = stackBuf_.data();
        auto* comp = compBuf_.data();

        fillRange(visited, 0, picsize_, (uint8_t) 0);
        const float strongMotifSnr = highThreshold * 1.18F;
        const int words = bitsetWords_;

        for (int wordIdx = 0; wordIdx < words; wordIdx++) {
            uint64_t word = bitset[wordIdx];
            if (word == 0L) {
                continue;
            }
            int baseIdx = wordIdx << 6;
            while (word != 0L) {
                int bit = trailingZeros(word);
                word &= (word - 1L);
                int startIdx = baseIdx + bit;
                if (startIdx >= picsize_ || visited[startIdx] != 0 || flatMap[startIdx] == 0) {
                    continue;
                }

                int sy = startIdx / w;
                int sx = startIdx - sy * w;

                int stackTop = 0;
                int compSize = 0;
                int minBx = sx;
                int maxBx = sx;
                int minBy = sy;
                int maxBy = sy;
                float peakSnr = 0.0F;
                float sumSnr = 0.0F;

                visited[startIdx] = 1;
                stack[stackTop++] = (static_cast<uint32_t>(sy) << 16) | sx;
                comp[compSize++] = startIdx;

                while (stackTop > 0) {
                    int packed = stack[--stackTop];
                    int cx = packed & 0xFFFF;
                    int cy = (static_cast<uint32_t>(packed) >> 16);
                    int curr = cy * w + cx;

                    float sVal = snrField[curr];
                    sumSnr += sVal;
                    if (sVal > peakSnr) {
                        peakSnr = sVal;
                    }
                    if (cx < minBx) minBx = cx;
                    if (cx > maxBx) maxBx = cx;
                    if (cy < minBy) minBy = cy;
                    if (cy > maxBy) maxBy = cy;

                    int ny0 = cy > 0 ? cy - 1 : 0;
                    int ny1 = cy < h - 1 ? cy + 1 : h - 1;
                    int nx0 = cx > 0 ? cx - 1 : 0;
                    int nx1 = cx < w - 1 ? cx + 1 : w - 1;

                    for (int ny = ny0; ny <= ny1; ny++) {
                        int nRowOff = ny * w;
                        for (int nx = nx0; nx <= nx1; nx++) {
                            int nIdx = nRowOff + nx;
                            if (flatMap[nIdx] != 0 && visited[nIdx] == 0) {
                                visited[nIdx] = 1;
                                stack[stackTop++] = (static_cast<uint32_t>(ny) << 16) | nx;
                                comp[compSize++] = nIdx;
                            }
                        }
                    }
                }

                if (compSize >= minLen) {
                    continue;
                }

                int spanX = maxBx - minBx + 1;
                int spanY = maxBy - minBy + 1;
                int maxSpan = std::max(spanX, spanY);

                bool keepComponent = false;
                if (compSize >= 4 && maxSpan >= 3) {
                    int freeEnds = countComponentEndpoints(comp, compSize);
                    bool isClosedLoop = (freeEnds == 0 && spanX >= 3 && spanY >= 3);
                    bool isCrispSymbolStroke = (peakSnr >= strongMotifSnr && maxSpan >= 4);
                    float meanSnr = sumSnr / compSize;
                    bool isElongatedArc = (maxSpan >= 4 && maxSpan >= compSize * 0.72F
                            && meanSnr >= lowThreshold * 1.18F);
                    keepComponent = isClosedLoop || isCrispSymbolStroke || isElongatedArc;
                }

                if (!keepComponent) {
                    for (int k = 0; k < compSize; k++) {
                        clearEdgePixel(comp[k]);
                    }
                }
            }
        }
    }

void AdaptiveEdgeDetection::thinDiagonalStaircases(const float* EDGE_RESTRICT snrField) {
        const int w = width_;
        const int h = height_;
        if (w < 3 || h < 3) {
            return;
        }
        auto* flatMap = flatMapBuf_.data();
        auto* bitset = edgeBitsetBuf_.data();
        auto* dirX = dirXBuf_.data();
        auto* dirY = dirYBuf_.data();
        const int words = bitsetWords_;

        for (int pass = 0; pass < 2; pass++) {
            bool preferStrongCheck = (pass == 0);
            for (int wordIdx = 0; wordIdx < words; wordIdx++) {
                uint64_t word = bitset[wordIdx];
                if (word == 0L) {
                    continue;
                }
                int baseIdx = wordIdx << 6;
                while (word != 0L) {
                    int bit = trailingZeros(word);
                    word &= (word - 1L);
                    int idx = baseIdx + bit;
                    if (idx < w || idx >= picsize_ - w || flatMap[idx] == 0) {
                        continue;
                    }
                    int x = idx % w;
                    if (x == 0 || x == w - 1) {
                        continue;
                    }

                    bool n = flatMap[idx - w] != 0;
                    bool s = flatMap[idx + w] != 0;
                    bool west = flatMap[idx - 1] != 0;
                    bool east = flatMap[idx + 1] != 0;

                    int orthoIdxA = -1;
                    int orthoIdxB = -1;
                    int twinDiagIdx = -1;

                    if (n && east && !s && !west && flatMap[idx + w - 1] == 0) {
                        orthoIdxA = idx - w;
                        orthoIdxB = idx + 1;
                        if (flatMap[idx - w + 1] != 0) {
                            twinDiagIdx = idx - w + 1;
                        }
                    } else if (east && s && !west && !n && flatMap[idx - w - 1] == 0) {
                        orthoIdxA = idx + 1;
                        orthoIdxB = idx + w;
                        if (flatMap[idx + w + 1] != 0) {
                            twinDiagIdx = idx + w + 1;
                        }
                    } else if (s && west && !n && !east && flatMap[idx - w + 1] == 0) {
                        orthoIdxA = idx + w;
                        orthoIdxB = idx - 1;
                        if (flatMap[idx + w - 1] != 0) {
                            twinDiagIdx = idx + w - 1;
                        }
                    } else if (west && n && !east && !s && flatMap[idx + w + 1] == 0) {
                        orthoIdxA = idx - 1;
                        orthoIdxB = idx - w;
                        if (flatMap[idx - w - 1] != 0) {
                            twinDiagIdx = idx - w - 1;
                        }
                    }

                    if (orthoIdxA == -1) {
                        continue;
                    }

                    float normalDot = std::abs(dirX[orthoIdxA] * dirX[orthoIdxB]
                            + dirY[orthoIdxA] * dirY[orthoIdxB]);
                    if (normalDot < 0.52F) {
                        continue;
                    }

                    if (preferStrongCheck && twinDiagIdx != -1 && snrField[idx] > snrField[twinDiagIdx]) {
                        continue;
                    }

                    clearEdgePixel(idx);
                }
            }
        }
    }

int32_t AdaptiveEdgeDetection::countComponentEndpoints(const int32_t* EDGE_RESTRICT compIndices,
                                    int32_t compSize) const noexcept {
        const int w = width_;
        const int h = height_;
        auto* flatMap = flatMapBuf_.data();
        int endpoints = 0;

        for (int k = 0; k < compSize; k++) {
            int idx = compIndices[k];
            int cy = idx / w;
            int cx = idx - cy * w;
            int neighbors = 0;

            int ny0 = cy > 0 ? cy - 1 : 0;
            int ny1 = cy < h - 1 ? cy + 1 : h - 1;
            int nx0 = cx > 0 ? cx - 1 : 0;
            int nx1 = cx < w - 1 ? cx + 1 : w - 1;

            for (int ny = ny0; ny <= ny1; ny++) {
                int rowOff = ny * w;
                for (int nx = nx0; nx <= nx1; nx++) {
                    if ((nx != cx || ny != cy) && flatMap[rowOff + nx] != 0) {
                        neighbors++;
                    }
                }
            }
            if (neighbors <= 1) {
                endpoints++;
            }
        }
        return endpoints;
    }

float AdaptiveEdgeDetection::evaluateLazyRawSnr(int32_t x, int32_t y) const noexcept {
        int idx = y * width_ + x;
        float rVal = rawMagBuf_[idx];
        if (!lazySpatialActive_ || rVal == 0.0F) {
            return rVal;
        }

        const int stride = width_ + 1;
        const int lx0 = std::max(0, x - lazyLocalR_);
        const int lx1 = std::min(width_, x + lazyLocalR_ + 1);
        const int ly0 = std::max(0, y - lazyLocalR_);
        const int ly1 = std::min(height_, y + lazyLocalR_ + 1);
        const int cx0 = std::max(0, x - lazyCoreR_);
        const int cx1 = std::min(width_, x + lazyCoreR_ + 1);
        const int cy0 = std::max(0, y - lazyCoreR_);
        const int cy1 = std::min(height_, y + lazyCoreR_ + 1);

        int ringArea = std::max(1, (lx1 - lx0) * (ly1 - ly0) - (cx1 - cx0) * (cy1 - cy0));
        float invRingArea = 1.2533F / ringArea;

        float unclippedL1 = (rectSum(energyIntegralA_.data(), stride, lx0, ly0, lx1, ly1)
                - rectSum(energyIntegralA_.data(), stride, cx0, cy0, cx1, cy1)) * invRingArea;
        float clippedL1 = (rectSum(energyIntegralClipped_.data(), stride, lx0, ly0, lx1, ly1)
                - rectSum(energyIntegralClipped_.data(), stride, cx0, cy0, cx1, cy1)) * invRingArea;

        int ox0 = std::max(0, x - lazyOccR_);
        int ox1 = std::min(width_, x + lazyOccR_ + 1);
        int oy0 = std::max(0, y - lazyOccR_);
        int oy1 = std::min(height_, y + lazyOccR_ + 1);
        int occArea = std::max(1, (ox1 - ox0) * (oy1 - oy0));
        float occupancy = (float) rectSum(activeCountIntegral_.data(), stride, ox0, oy0, ox1, oy1) / occArea;

        float clutterWeight = clamp((occupancy - 0.18F) / 0.22F, 0.0F, 1.0F);
        float blendedL1 = clippedL1 + clutterWeight * (unclippedL1 - clippedL1);
        float denom = (float) std::sqrt(blendedL1 * blendedL1 + lazyNoiseFloorSq_);
        return rVal / denom;
    }

void AdaptiveEdgeDetection::fuseNonDestructiveStegerRidges(const float* EDGE_RESTRICT verticalSmoothLum,
                                        const float* EDGE_RESTRICT gKernel,
                                        const float* EDGE_RESTRICT d1Kernel,
                                        const float* EDGE_RESTRICT d2Kernel,
                                        int32_t kWidth,
                                        float sigmaVal) {
        convolveHorizontalFloat(verticalSmoothLum, ridgeSmoothBuf_.data(), gKernel, kWidth);
        convolveHorizontalDiffFloat(ridgeSmoothBuf_.data(), ridgeRxBuf_.data(), d1Kernel, kWidth);
        convolveVerticalDiffFloat(ridgeSmoothBuf_.data(), ridgeRyBuf_.data(), d1Kernel, kWidth);
        convolveHorizontalSecondDiffFloat(ridgeSmoothBuf_.data(), ridgeRxxBuf_.data(), d2Kernel, kWidth);
        convolveVerticalSecondDiffFloat(ridgeSmoothBuf_.data(), ridgeRyyBuf_.data(), d2Kernel, kWidth);
        convolveVerticalDiffFloat(ridgeRxBuf_.data(), ridgeRxyBuf_.data(), d1Kernel, kWidth);

        const int w = width_;
        const int h = height_;
        auto* nmsMag = nmsMagBuf_.data();
        auto* rawMag = rawMagBuf_.data();
        auto* dirX = dirXBuf_.data();
        auto* dirY = dirYBuf_.data();
        auto* subPix = subPixOffsetBuf_.data();
        const float ridgeScale = 0.55F * sigmaVal;

        for (int y = 2; y < h - 2; y++) {
            int rowOff = y * w;
            for (int x = 2; x < w - 2; x++) {
                int idx = rowOff + x;
                if (nmsMag[idx] > 0.0F) {
                    continue;
                }

                float hxx = ridgeRxxBuf_[idx];
                float hyy = ridgeRyyBuf_[idx];
                float hxy = ridgeRxyBuf_[idx];

                if (std::abs(hxx) + std::abs(hyy) + 2.0F * std::abs(hxy) < 6.0F) {
                    continue;
                }

                if (nmsMag[idx - 1] > 0.0F || nmsMag[idx + 1] > 0.0F
                        || nmsMag[idx - w] > 0.0F || nmsMag[idx + w] > 0.0F) {
                    continue;
                }

                float diff = hxx - hyy;
                float delta = (float) std::sqrt(diff * diff + 4.0F * hxy * hxy);
                float eig1 = 0.5F * (hxx + hyy + delta);
                float eig2 = 0.5F * (hxx + hyy - delta);

                float domEig = std::abs(eig1) >= std::abs(eig2) ? eig1 : eig2;
                float orthoEig = std::abs(eig1) >= std::abs(eig2) ? eig2 : eig1;
                float absDom = std::abs(domEig);

                if (absDom < 4.5F || std::abs(orthoEig) > absDom * 0.40F) {
                    continue;
                }

                float nx;
                float ny;
                if (std::abs(eig1) >= std::abs(eig2)) {
                    if (diff >= 0.0F) {
                        nx = 0.5F * (diff + delta);
                        ny = hxy;
                    } else {
                        nx = hxy;
                        ny = 0.5F * (-diff + delta);
                    }
                } else {
                    if (diff >= 0.0F) {
                        nx = -hxy;
                        ny = 0.5F * (diff + delta);
                    } else {
                        nx = 0.5F * (-diff + delta);
                        ny = -hxy;
                    }
                }

                float invNorm = 1.0F / (float) std::sqrt(nx * nx + ny * ny + EPSILON);
                nx *= invNorm;
                ny *= invNorm;

                float t = -(ridgeRxBuf_[idx] * nx + ridgeRyBuf_[idx] * ny) / domEig;
                if (std::abs(t * nx) <= 0.52F && std::abs(t * ny) <= 0.52F) {
                    float strength = absDom * ridgeScale;
                    if (strength > rawMag[idx]) {
                        nmsMag[idx] = strength;
                        rawMag[idx] = strength;
                        dirX[idx] = nx;
                        dirY[idx] = ny;
                        subPix[idx] = t;
                    }
                }
            }
        }
    }

void AdaptiveEdgeDetection::nonMaxSuppressionDevernay(const float* EDGE_RESTRICT dirX,
                                   const float* EDGE_RESTRICT dirY,
                                   const float* EDGE_RESTRICT rawMag,
                                   float* EDGE_RESTRICT nmsMag,
                                   float* EDGE_RESTRICT subPixOffset,
                                   float earlyGate) {
        const int w = width_;
        const int h = height_;
        fillRange(nmsMag, 0, picsize_, 0.0F);
        if (subPixOffset != nullptr) {
            fillRange(subPixOffset, 0, picsize_, 0.0F);
        }

        for (int y = 0; y < h; y++) {
            int yOffset = y * w;
            int northOffset = (y > 0 ? y - 1 : (h > 1 ? 1 : 0)) * w;
            int southOffset = (y < h - 1 ? y + 1 : (h > 1 ? h - 2 : 0)) * w;

            for (int x = 0; x < w; x++) {
                int idx = yOffset + x;
                float m00 = rawMag[idx];
                if (m00 <= earlyGate) {
                    continue;
                }

                float gx = dirX[idx];
                float gy = dirY[idx];
                float ax = std::abs(gx);
                float ay = std::abs(gy);

                int westX = x > 0 ? x - 1 : (w > 1 ? 1 : 0);
                int eastX = x < w - 1 ? x + 1 : (w > 1 ? w - 2 : 0);

                int stepX = gx >= 0.0F ? eastX : westX;
                int backX = gx >= 0.0F ? westX : eastX;
                int stepYOff = gy >= 0.0F ? southOffset : northOffset;
                int backYOff = gy >= 0.0F ? northOffset : southOffset;

                float mDiagFwd = rawMag[stepYOff + stepX];
                float mDiagBwd = rawMag[backYOff + backX];

                float wMajor;
                float wMinor;
                float mCardFwd;
                float mCardBwd;

                if (ax >= ay) {
                    wMajor = ax;
                    wMinor = ay;
                    mCardFwd = rawMag[yOffset + stepX];
                    mCardBwd = rawMag[yOffset + backX];
                } else {
                    wMajor = ay;
                    wMinor = ax;
                    mCardFwd = rawMag[stepYOff + x];
                    mCardBwd = rawMag[backYOff + x];
                }

                if (wMajor <= EPSILON) {
                    continue;
                }

                float lhs = wMajor * m00;
                float interpFwd = wMinor * mDiagFwd + (wMajor - wMinor) * mCardFwd;
                float interpBwd = wMinor * mDiagBwd + (wMajor - wMinor) * mCardBwd;

                if (lhs >= interpFwd && lhs > interpBwd) {
                    float invMajor = 1.0F / wMajor;
                    float mPlus = interpFwd * invMajor;
                    float mMinus = interpBwd * invMajor;
                    float quadDenom = 2.0F * (mMinus - 2.0F * m00 + mPlus);

                    float eta = 0.0F;
                    float peakMag = m00;
                    if (std::abs(quadDenom) > EPSILON) {
                        eta = clamp((mMinus - mPlus) / quadDenom, -0.5F, 0.5F);
                        float refined = m00 - 0.25F * (mMinus - mPlus) * eta;
                        if (refined > m00) {
                            peakMag = refined;
                        }
                    }

                    nmsMag[idx] = peakMag;
                    if (subPixOffset != nullptr) {
                        subPixOffset[idx] = eta * invMajor;
                    }
                }
            }
        }
    }

int32_t AdaptiveEdgeDetection::buildDerivativeKernels(float sigmaVal,
                                   int32_t maxKernelWidth,
                                   float* EDGE_RESTRICT gKernel,
                                   float* EDGE_RESTRICT d1Kernel,
                                   float* EDGE_RESTRICT d2Kernel,
                                   float& outNoiseGain) const noexcept {
        int kWidth = 0;
        float invSigmaSq = 1.0F / (sigmaVal * sigmaVal);

        while (kWidth < maxKernelWidth) {
            float g1 = gaussian(kWidth, sigmaVal);
            if (g1 <= 0.001F && kWidth >= 2) {
                break;
            }
            float g2 = gaussian(kWidth - 0.5F, sigmaVal);
            float g3 = gaussian(kWidth + 0.5F, sigmaVal);
            gKernel[kWidth] = (g1 + g2 + g3) / 3.0F;
            d1Kernel[kWidth] = g3 - g2;
            d2Kernel[kWidth] = ((kWidth * kWidth * invSigmaSq) - 1.0F) * invSigmaSq * g1;
            kWidth++;
        }

        float gSum = gKernel[0];
        float d1AbsSum = 0.0F;
        float d2Mean = d2Kernel[0];
        for (int k = 1; k < kWidth; k++) {
            gSum += 2.0F * gKernel[k];
            d1AbsSum += std::abs(d1Kernel[k]);
            d2Mean += 2.0F * d2Kernel[k];
        }

        if (gSum > 0.0F) {
            float d2ZeroShift = d2Mean / (2 * kWidth - 1);
            for (int k = 0; k < kWidth; k++) {
                gKernel[k] /= gSum;
                d2Kernel[k] = (d2Kernel[k] - d2ZeroShift) / gSum;
            }
        }
        if (d1AbsSum > 0.0F) {
            for (int k = 1; k < kWidth; k++) {
                d1Kernel[k] /= d1AbsSum;
            }
        }

        float gNormSq = gKernel[0] * gKernel[0];
        float dNormSq = 0.0F;
        for (int k = 1; k < kWidth; k++) {
            gNormSq += 2.0F * gKernel[k] * gKernel[k];
            dNormSq += 2.0F * d1Kernel[k] * d1Kernel[k];
        }
        outNoiseGain = (float) std::sqrt(gNormSq * dNormSq);
        return kWidth;
    }

void AdaptiveEdgeDetection::convolveVerticalIntToFloat(const int32_t* EDGE_RESTRICT src,
                                    float* EDGE_RESTRICT dst,
                                    const float* EDGE_RESTRICT gKernel,
                                    int32_t kWidth) const noexcept {
        const int w = width_;
        const int h = height_;
        const float g0 = gKernel[0];
        for (int y = 0; y < h; y++) {
            int rowOff = y * w;
            for (int x = 0; x < w; x++) {
                dst[rowOff + x] = src[rowOff + x] * g0;
            }
            for (int k = 1; k < kWidth; k++) {
                float weight = gKernel[k];
                int topOff = mirrorIndex(y - k, h) * w;
                int botOff = mirrorIndex(y + k, h) * w;
                for (int x = 0; x < w; x++) {
                    dst[rowOff + x] += weight * (src[topOff + x] + src[botOff + x]);
                }
            }
        }
    }

void AdaptiveEdgeDetection::convolveHorizontalIntToFloat(const int32_t* EDGE_RESTRICT src,
                                      float* EDGE_RESTRICT dst,
                                      const float* EDGE_RESTRICT gKernel,
                                      int32_t kWidth) const noexcept {
        const int w = width_;
        const int h = height_;
        const float g0 = gKernel[0];
        const bool wideEnough = w > 2 * kWidth;
        const int rightStart = w - kWidth;

        for (int y = 0; y < h; y++) {
            int rowOff = y * w;
            if (wideEnough) {
                for (int x = 0; x < kWidth; x++) {
                    float sum = src[rowOff + x] * g0;
                    for (int k = 1; k < kWidth; k++) {
                        sum += gKernel[k] * (src[rowOff + mirrorIndex(x - k, w)] + src[rowOff + x + k]);
                    }
                    dst[rowOff + x] = sum;
                }
                for (int x = kWidth; x < rightStart; x++) {
                    dst[rowOff + x] = src[rowOff + x] * g0;
                }
                for (int k = 1; k < kWidth; k++) {
                    float weight = gKernel[k];
                    for (int x = kWidth; x < rightStart; x++) {
                        int idx = rowOff + x;
                        dst[idx] += weight * (src[idx - k] + src[idx + k]);
                    }
                }
                for (int x = rightStart; x < w; x++) {
                    float sum = src[rowOff + x] * g0;
                    for (int k = 1; k < kWidth; k++) {
                        sum += gKernel[k] * (src[rowOff + x - k] + src[rowOff + mirrorIndex(x + k, w)]);
                    }
                    dst[rowOff + x] = sum;
                }
            } else {
                for (int x = 0; x < w; x++) {
                    float sum = src[rowOff + x] * g0;
                    for (int k = 1; k < kWidth; k++) {
                        sum += gKernel[k] * (src[rowOff + mirrorIndex(x - k, w)]
                                + src[rowOff + mirrorIndex(x + k, w)]);
                    }
                    dst[rowOff + x] = sum;
                }
            }
        }
    }

void AdaptiveEdgeDetection::accumulateTensorDerivativesTiled(const float* EDGE_RESTRICT smoothY,
                                          const float* EDGE_RESTRICT smoothX,
                                          float* EDGE_RESTRICT gxx,
                                          float* EDGE_RESTRICT gyy,
                                          float* EDGE_RESTRICT gxy,
                                          const float* EDGE_RESTRICT dKernel,
                                          int32_t kWidth) noexcept {
        const int w = width_;
        const int h = height_;
        const bool wideEnough = w > 2 * kWidth;
        const int rightStart = w - kWidth;
        auto* rowDx = dirXBuf_.data();
        auto* rowDy = dirYBuf_.data();

        for (int tileY = 0; tileY < h; tileY += TILE_ROWS) {
            int tileEnd = std::min(h, tileY + TILE_ROWS);
            for (int y = tileY; y < tileEnd; y++) {
                int rowOff = y * w;

                if (wideEnough) {
                    for (int x = 0; x < kWidth; x++) {
                        float dx = 0.0F;
                        for (int k = 1; k < kWidth; k++) {
                            dx += dKernel[k] * (smoothY[rowOff + mirrorIndex(x - k, w)] - smoothY[rowOff + x + k]);
                        }
                        rowDx[x] = dx;
                    }
                    fillRange(rowDx, kWidth, rightStart, 0.0F);
                    for (int k = 1; k < kWidth; k++) {
                        float dk = dKernel[k];
                        for (int x = kWidth; x < rightStart; x++) {
                            int idx = rowOff + x;
                            rowDx[x] += dk * (smoothY[idx - k] - smoothY[idx + k]);
                        }
                    }
                    for (int x = rightStart; x < w; x++) {
                        float dx = 0.0F;
                        for (int k = 1; k < kWidth; k++) {
                            dx += dKernel[k] * (smoothY[rowOff + x - k] - smoothY[rowOff + mirrorIndex(x + k, w)]);
                        }
                        rowDx[x] = dx;
                    }
                } else {
                    for (int x = 0; x < w; x++) {
                        float dx = 0.0F;
                        for (int k = 1; k < kWidth; k++) {
                            dx += dKernel[k] * (smoothY[rowOff + mirrorIndex(x - k, w)]
                                    - smoothY[rowOff + mirrorIndex(x + k, w)]);
                        }
                        rowDx[x] = dx;
                    }
                }

                fillRange(rowDy, 0, w, 0.0F);
                for (int k = 1; k < kWidth; k++) {
                    float dk = dKernel[k];
                    int topOff = mirrorIndex(y - k, h) * w;
                    int botOff = mirrorIndex(y + k, h) * w;
                    for (int x = 0; x < w; x++) {
                        rowDy[x] += dk * (smoothX[topOff + x] - smoothX[botOff + x]);
                    }
                }

                for (int x = 0; x < w; x++) {
                    int idx = rowOff + x;
                    float dx = rowDx[x];
                    float dy = rowDy[x];
                    gxx[idx] += dx * dx;
                    gyy[idx] += dy * dy;
                    gxy[idx] += dx * dy;
                }
            }
        }
    }

void AdaptiveEdgeDetection::convolveHorizontalFloat(const float* EDGE_RESTRICT src,
                                 float* EDGE_RESTRICT dst,
                                 const float* EDGE_RESTRICT gKernel,
                                 int32_t kWidth) const noexcept {
        const int w = width_;
        const int h = height_;
        const float g0 = gKernel[0];
        const bool wideEnough = w > 2 * kWidth;
        const int rightStart = w - kWidth;

        for (int y = 0; y < h; y++) {
            int yOff = y * w;
            if (wideEnough) {
                for (int x = 0; x < kWidth; x++) {
                    float sum = src[yOff + x] * g0;
                    for (int k = 1; k < kWidth; k++) {
                        sum += gKernel[k] * (src[yOff + mirrorIndex(x - k, w)] + src[yOff + x + k]);
                    }
                    dst[yOff + x] = sum;
                }
                for (int x = kWidth; x < rightStart; x++) {
                    dst[yOff + x] = src[yOff + x] * g0;
                }
                for (int k = 1; k < kWidth; k++) {
                    float weight = gKernel[k];
                    for (int x = kWidth; x < rightStart; x++) {
                        int idx = yOff + x;
                        dst[idx] += weight * (src[idx - k] + src[idx + k]);
                    }
                }
                for (int x = rightStart; x < w; x++) {
                    float sum = src[yOff + x] * g0;
                    for (int k = 1; k < kWidth; k++) {
                        sum += gKernel[k] * (src[yOff + x - k] + src[yOff + mirrorIndex(x + k, w)]);
                    }
                    dst[yOff + x] = sum;
                }
            } else {
                for (int x = 0; x < w; x++) {
                    float sum = src[yOff + x] * g0;
                    for (int k = 1; k < kWidth; k++) {
                        sum += gKernel[k] * (src[yOff + mirrorIndex(x - k, w)]
                                + src[yOff + mirrorIndex(x + k, w)]);
                    }
                    dst[yOff + x] = sum;
                }
            }
        }
    }

void AdaptiveEdgeDetection::convolveHorizontalDiffFloat(const float* EDGE_RESTRICT src,
                                     float* EDGE_RESTRICT dst,
                                     const float* EDGE_RESTRICT d1Kernel,
                                     int32_t kWidth) const noexcept {
        const int w = width_;
        const int h = height_;
        const bool wideEnough = w > 2 * kWidth;
        const int rightStart = w - kWidth;

        for (int y = 0; y < h; y++) {
            int yOff = y * w;
            if (wideEnough) {
                for (int x = 0; x < kWidth; x++) {
                    float sum = 0.0F;
                    for (int k = 1; k < kWidth; k++) {
                        sum += d1Kernel[k] * (src[yOff + mirrorIndex(x - k, w)] - src[yOff + x + k]);
                    }
                    dst[yOff + x] = sum;
                }
                fillRange(dst, yOff + kWidth, yOff + rightStart, 0.0F);
                for (int k = 1; k < kWidth; k++) {
                    float dk = d1Kernel[k];
                    for (int x = kWidth; x < rightStart; x++) {
                        int idx = yOff + x;
                        dst[idx] += dk * (src[idx - k] - src[idx + k]);
                    }
                }
                for (int x = rightStart; x < w; x++) {
                    float sum = 0.0F;
                    for (int k = 1; k < kWidth; k++) {
                        sum += d1Kernel[k] * (src[yOff + x - k] - src[yOff + mirrorIndex(x + k, w)]);
                    }
                    dst[yOff + x] = sum;
                }
            } else {
                for (int x = 0; x < w; x++) {
                    float sum = 0.0F;
                    for (int k = 1; k < kWidth; k++) {
                        sum += d1Kernel[k] * (src[yOff + mirrorIndex(x - k, w)]
                                - src[yOff + mirrorIndex(x + k, w)]);
                    }
                    dst[yOff + x] = sum;
                }
            }
        }
    }

void AdaptiveEdgeDetection::convolveVerticalDiffFloat(const float* EDGE_RESTRICT src,
                                   float* EDGE_RESTRICT dst,
                                   const float* EDGE_RESTRICT d1Kernel,
                                   int32_t kWidth) const noexcept {
        const int w = width_;
        const int h = height_;
        for (int y = 0; y < h; y++) {
            int yOff = y * w;
            fillRange(dst, yOff, yOff + w, 0.0F);
            for (int k = 1; k < kWidth; k++) {
                float dk = d1Kernel[k];
                int topOff = mirrorIndex(y - k, h) * w;
                int botOff = mirrorIndex(y + k, h) * w;
                for (int x = 0; x < w; x++) {
                    dst[yOff + x] += dk * (src[topOff + x] - src[botOff + x]);
                }
            }
        }
    }

void AdaptiveEdgeDetection::convolveHorizontalSecondDiffFloat(const float* EDGE_RESTRICT src,
                                           float* EDGE_RESTRICT dst,
                                           const float* EDGE_RESTRICT d2Kernel,
                                           int32_t kWidth) const noexcept {
        convolveHorizontalFloat(src, dst, d2Kernel, kWidth);
    }

void AdaptiveEdgeDetection::convolveVerticalSecondDiffFloat(const float* EDGE_RESTRICT src,
                                         float* EDGE_RESTRICT dst,
                                         const float* EDGE_RESTRICT d2Kernel,
                                         int32_t kWidth) const noexcept {
        const int w = width_;
        const int h = height_;
        const float d0 = d2Kernel[0];
        for (int y = 0; y < h; y++) {
            int yOff = y * w;
            for (int x = 0; x < w; x++) {
                dst[yOff + x] = src[yOff + x] * d0;
            }
            for (int k = 1; k < kWidth; k++) {
                float dk = d2Kernel[k];
                int topOff = mirrorIndex(y - k, h) * w;
                int botOff = mirrorIndex(y + k, h) * w;
                for (int x = 0; x < w; x++) {
                    dst[yOff + x] += dk * (src[topOff + x] + src[botOff + x]);
                }
            }
        }
    }

float AdaptiveEdgeDetection::otsuFromHistogram(const int32_t* EDGE_RESTRICT hist,
                                   int32_t bins,
                                   int32_t total,
                                   float scale) noexcept {
        /* bins supplied */
        double sumAll = 0.0;
        for (int b = 0; b < bins; b++) {
            sumAll += (double) b * hist[b];
        }

        double sumBg = 0.0;
        int weightBg = 0;
        double maxVariance = -1.0;
        int bestStart = 0;
        int bestEnd = 0;

        for (int b = 0; b < bins; b++) {
            weightBg += hist[b];
            if (weightBg == 0) {
                continue;
            }
            int weightFg = total - weightBg;
            if (weightFg == 0) {
                break;
            }

            sumBg += (double) b * hist[b];
            double diff = ((sumAll - sumBg) / weightFg) - (sumBg / weightBg);
            double betweenVar = (double) weightBg * weightFg * diff * diff;

            if (betweenVar > maxVariance + 1e-9) {
                maxVariance = betweenVar;
                bestStart = b;
                bestEnd = b;
            } else if (std::abs(betweenVar - maxVariance) <= 1e-9) {
                bestEnd = b;
            }
        }
        return (0.5F * (bestStart + bestEnd)) / scale;
    }

float AdaptiveEdgeDetection::percentileFromHistogram(const int32_t* EDGE_RESTRICT hist,
                                         int32_t bins,
                                         int32_t total,
                                         float scale,
                                         float percentile) noexcept {
        int target = (int) (total * percentile);
        int cum = 0;
        for (int b = 0; b < bins; b++) {
            cum += hist[b];
            if (cum >= target) {
                return b / scale;
            }
        }
        return (bins - 1) / scale;
    }

} // namespace vision::processing
