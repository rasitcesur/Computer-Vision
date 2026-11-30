// SPDX-License-Identifier: Apache-2.0
// Managed C# port of the canonical AED Java implementation (v1.0.0).
// Algorithmic operation ordering and floating-point constants are preserved.
using System;
using System.Buffers.Binary;
using System.Numerics;

namespace Aed;

public sealed class AdaptiveEdgeDetection {

    private const float INV_SQRT3 = 0.57735026F;
    private const float EPSILON = 1e-6F;
    private static readonly int[] PC_RADII = {1, 2, 4, 7};
    private const int TILE_ROWS = 64;

    private int height;
    private int width;
    private int picsize;
    private int bitsetWords;

    private int threshold1 = 50;
    private int threshold2 = 230;
    private int threshold = 128;
    private int widGaussianKernel = 31;
    private float sigma = 1.0F;

    private bool autoSigma = true;
    private bool autoThreshold = true;
    private bool autoHighPercentile = true;
    private bool useOtsuThreshold = true;
    private bool spatialAdaptation = true;
    private bool colorEdges = true;
    private bool speckleFilter = true;
    private bool gapLinking = true;

    private bool tJunctionSnapping = true;
    private bool topologicalThinning = true;
    private bool coarseMistySupport = true;
    private bool ridgeDetection = false;
    private bool angularHysteresis = true;
    private bool phaseCongruencyFusion = true;
    private bool surroundSuppression = true;

    private float angularCosThreshold = 0.45F;
    private float surroundStrength = 0.24F;
    private float phaseBlendWeight = 0.28F;

    private int maxGapLength = 3;
    private int minEdgeLength = 0;
    private float highPercentile = 0.85F;
    private float lowToHighRatio = 0.36F;

    private float lastNoiseStd;
    private float lastEdgeDensity;
    private float lastEffectiveSigma;
    private float lastEffectiveHighPercentile;
    private float lastFilterNoiseGain = 0.5F;

    // Lazy adaptive SNR state for on-demand bridge evaluation
    private int lazyCoreR;
    private int lazyLocalR;
    private int lazyOccR;
    private float lazyNoiseFloorSq;
    private bool lazySpatialActive;

    private int allocatedSize = 0;
    private int allocatedIntegralSize = 0;
    private int allocatedBitImageBytes = 0;
    private bool ridgeBuffersAllocated = false;
    private bool coarseBuffersAllocated = false;

    private int[] fallbackPixelBuf;
    private int[] lumBuf;
    private int[] channelBuf;
    private int[] stackBuf;
    private int[] compBuf;
    private byte[] flatMapBuf;
    private byte[] visitedBuf;
    private long[] edgeBitsetBuf;
    private byte[] bitImageBuf;

    private float[] dirXBuf;
    private float[] dirYBuf;
    private float[] rawMagBuf;
    private float[] nmsMagBuf;
    private float[] subPixOffsetBuf;
    private float[] workBufA;
    private float[] workBufB;
    private float[] phaseBuf;

    private float[] coarseDirXBuf;
    private float[] coarseDirYBuf;
    private float[] coarseNmsBuf;

    private float[] ridgeSmoothBuf;
    private float[] ridgeRxBuf;
    private float[] ridgeRyBuf;
    private float[] ridgeRxxBuf;
    private float[] ridgeRyyBuf;
    private float[] ridgeRxyBuf;

    private long[] lumIntegralBuf;
    private float[] energyIntegralA;
    private float[] energyIntegralClipped;
    private float[] energyIntegralB;
    private float[] energyIntegralC;
    private int[] activeCountIntegral;

    private readonly float[] gKernelBuf = new float[64];
    private readonly float[] d1KernelBuf = new float[64];
    private readonly float[] d2KernelBuf = new float[64];

    private readonly float[] coarseGKernelBuf = new float[64];
    private readonly float[] coarseD1KernelBuf = new float[64];
    private readonly float[] coarseD2DummyBuf = new float[64];
    private readonly float[] kernelGainOut = new float[1];

    private readonly int[] lapHistBuf = new int[2049];
    private readonly int[] gradHistBuf = new int[512];
    private readonly int[] otsuHist1024 = new int[1024];

    private int[] endXBuf;
    private int[] endYBuf;
    private int[] backXBuf;
    private int[] backYBuf;
    private int[] endDirXBuf;
    private int[] endDirYBuf;
    private int[] bridgePixelsBuf;

    // The returned spans borrow reusable buffers; copy before the next invocation.
    // One detector instance must not be used concurrently.
    public ReadOnlySpan<byte> ApplyCanny(int[] rgbPixels, int w, int h)
    {
        ValidateDimensions(w, h);
        if (rgbPixels == null || rgbPixels.Length < w * h)
            throw new ArgumentException("Expected at least width*height packed RGB pixels.", nameof(rgbPixels));
        processBitmap(rgbPixels, w, h);
        packToBitImage();
        return GetPackedEdgeMap();
    }

    // RGB24, tightly packed or with positive row padding. No platform bitmap dependency.
    public ReadOnlySpan<byte> ApplyRgb24(ReadOnlySpan<byte> rgb, int w, int h, int stride = 0)
    {
        ValidateDimensions(w, h);
        int row = checked(w * 3);
        if (stride == 0) stride = row;
        if (stride < row || (long)(h - 1) * stride + row > rgb.Length)
            throw new ArgumentException("Invalid RGB24 buffer or stride.");
        ensureCapacity(w, h);
        for (int y = 0; y < h; y++)
        {
            int s = y * stride, d = y * w;
            for (int x = 0; x < w; x++, s += 3)
                fallbackPixelBuf[d + x] = (rgb[s] << 16) | (rgb[s+1] << 8) | rgb[s+2];
        }
        return ApplyCanny(fallbackPixelBuf, w, h);
    }

    public ReadOnlySpan<byte> GetPackedEdgeMap() => bitImageBuf.AsSpan(0, height * PackedRowBytes);
    public ReadOnlySpan<byte> GetFlatEdgeMap() => flatMapBuf.AsSpan(0, picsize);
    public int PackedRowBytes => (width + 7) >>> 3;
    public int Width => width;
    public int Height => height;

    private static void ValidateDimensions(int w, int h)
    {
        // The canonical hysteresis stack stores 16-bit x/y coordinates.
        if (w <= 0 || h <= 0 || w > 65535 || h > 65535)
            throw new ArgumentOutOfRangeException(nameof(w), "Dimensions must be in [1,65535].");
        checked { _ = w * h + 63; _ = (w + 1) * (h + 1); _ = (w * h / 3 + 32) * 10; }
    }

    private void processBitmap(int[] sourcePixels, int w, int h) {
        if (widGaussianKernel < 3 || widGaussianKernel > 60) {
            throw new Exception("The value of the widGaussianKernel is out of its valid range.");
        }
        if (!autoSigma && (sigma < 0.1F || sigma > 10.0F)) {
            throw new Exception("The value of sigma is out of its valid range (0.1 - 10.0).");
        }

        width = w;
        height = h;
        picsize = width * height;
        bitsetWords = (picsize + 63) >>> 6;

        ensureCapacity(width, height);
        Arrays.fill(flatMapBuf, 0, picsize, (byte) 0);
        Arrays.fill(edgeBitsetBuf, 0, bitsetWords, 0L);

        // Single-pass zero-copy ingestion: extracts luminance, luminance integral, and branchless color flag
        bool isColor = ingestPackedRgb(sourcePixels);

        inferImageStatistics(lumBuf);

        float effectiveSigma = autoSigma ? lastEffectiveSigma : sigma;
        float effectivePercentile = autoHighPercentile ? lastEffectiveHighPercentile : highPercentile;

        computeStepAndRidgeResponse(sourcePixels, isColor, effectiveSigma, widGaussianKernel);

        float gradNoiseStd = Math.Max(0.5F, lastNoiseStd) * lastFilterNoiseGain;
        float rawNoiseFloor = Math.Max(3.4F, 3.3F * gradNoiseStd);
        float bgClipCap = rawNoiseFloor * 3.1F;
        float activeGate = rawNoiseFloor * 0.92F;

        buildAllGradientIntegrals(rawNoiseFloor * 0.45F, bgClipCap, activeGate);

        if (surroundSuppression && width >= 16 && height >= 16) {
            applyCoherenceGatedSurroundSuppression(effectiveSigma);
        }

        if (coarseMistySupport && width >= 24 && height >= 24) {
            fuseCoarseMistySpines(effectiveSigma, rawNoiseFloor);
        }

        if (phaseCongruencyFusion && width >= 16 && height >= 16) {
            computeMultiScalePhaseCongruency(gradNoiseStd);
        }

        int effectiveMinLen = 1;
        if (speckleFilter) {
            effectiveMinLen = minEdgeLength > 0
                    ? minEdgeLength
                    : Math.Max(6, javaRound(effectiveSigma * 5.2F));
        }

        if (spatialAdaptation && autoThreshold && width >= 16 && height >= 16) {
            lazySpatialActive = true;
            runOccupancyGatedAdaptivePipeline(effectiveSigma, rawNoiseFloor, effectivePercentile, effectiveMinLen);
        } else {
            lazySpatialActive = false;
            runGlobalPipeline(gradNoiseStd, rawNoiseFloor, effectivePercentile, effectiveMinLen);
        }
    }

    private bool ingestPackedRgb(int[] pixels)
    {
        int w = width, h = height, stride = w + 1;
        int[] lum = lumBuf;
        long[] lumInt = lumIntegralBuf;
        Arrays.fill(lumInt, 0, stride, 0L);
        int colorMask = 0;
        for (int y = 0; y < h; y++)
        {
            long rowSum = 0L;
            int srcOff = y * w, dstOff = (y + 1) * stride, prevOff = y * stride;
            lumInt[dstOff] = 0L;
            for (int x = 0; x < w; x++)
            {
                int p = pixels[srcOff + x];
                int r = (p >>> 16) & 0xFF, g = (p >>> 8) & 0xFF, b = p & 0xFF;
                colorMask |= (r ^ g) | (g ^ b);
                int l = (r * 77 + g * 150 + b * 29) >>> 8;
                lum[srcOff + x] = l;
                rowSum += l;
                lumInt[dstOff + x + 1] = lumInt[prevOff + x + 1] + rowSum;
            }
        }
        return colorMask != 0;
    }

    private void packToBitImage() {
        int w = this.width;
        int h = this.height;
        int rowBytes = (w + 7) >>> 3;
        int totalBytes = h * rowBytes;
        byte[] outBytes = this.bitImageBuf;
        byte[] flatMap = this.flatMapBuf;

        Arrays.fill(outBytes, 0, totalBytes, (byte) 0);

        int fullLongsPerRow = w >>> 6;
        int tailStartX = fullLongsPerRow << 6;

        for (int y = 0; y < h; y++) {
            int srcRowOff = y * w;
            int dstRowByteOff = y * rowBytes;

            // 64-bit bus-aligned word packing (8 bytes = 64 pixels per big-endian word write)
            for (int lw = 0; lw < fullLongsPerRow; lw++) {
                int baseX = srcRowOff + (lw << 6);
                long packed = 0L;
                for (int b = 0; b < 64; b++) {
                    packed = (packed << 1) | (flatMap[baseX + b] & 1L);
                }
                BinaryPrimitives.WriteInt64BigEndian(outBytes.AsSpan(dstRowByteOff + (lw << 3), 8), packed);
            }

            // Remaining tail pixels (< 64)
            int x = tailStartX;
            int byteCursor = dstRowByteOff + (fullLongsPerRow << 3);
            while (x < w) {
                int bVal = 0;
                int limit = Math.Min(8, w - x);
                for (int bit = 0; bit < limit; bit++) {
                    bVal |= (flatMap[srcRowOff + x + bit] & 1) << (7 - bit);
                }
                outBytes[byteCursor++] = (byte) bVal;
                x += 8;
            }
        }

    }

    private void ensureCapacity(int w, int h) {
        int size = w * h;
        int words = (size + 63) >>> 6;
        if (allocatedSize < size) {
            fallbackPixelBuf = new int[size];
            lumBuf = new int[size];
            channelBuf = new int[size];
            stackBuf = new int[size];
            compBuf = new int[size];
            flatMapBuf = new byte[size];
            visitedBuf = new byte[size];
            edgeBitsetBuf = new long[words];

            dirXBuf = new float[size];
            dirYBuf = new float[size];
            rawMagBuf = new float[size];
            nmsMagBuf = new float[size];
            subPixOffsetBuf = new float[size];
            workBufA = new float[size];
            workBufB = new float[size];
            phaseBuf = new float[size];

            int epCap = size / 3 + 32;
            endXBuf = new int[epCap];
            endYBuf = new int[epCap];
            backXBuf = new int[epCap];
            backYBuf = new int[epCap];
            endDirXBuf = new int[epCap];
            endDirYBuf = new int[epCap];
            bridgePixelsBuf = new int[epCap * 10];

            allocatedSize = size;
            ridgeBuffersAllocated = false;
            coarseBuffersAllocated = false;
        }

        int rowBytes = (w + 7) >>> 3;
        int requiredBitBytes = h * rowBytes + 8;
        if (allocatedBitImageBytes < requiredBitBytes) {
            bitImageBuf = new byte[requiredBitBytes];
            allocatedBitImageBytes = requiredBitBytes;
        }

        int integralSize = (w + 1) * (h + 1);
        if (allocatedIntegralSize < integralSize) {
            lumIntegralBuf = new long[integralSize];
            energyIntegralA = new float[integralSize];
            energyIntegralClipped = new float[integralSize];
            energyIntegralB = new float[integralSize];
            energyIntegralC = new float[integralSize];
            activeCountIntegral = new int[integralSize];
            allocatedIntegralSize = integralSize;
        }

        if (coarseMistySupport && !coarseBuffersAllocated) {
            coarseDirXBuf = new float[allocatedSize];
            coarseDirYBuf = new float[allocatedSize];
            coarseNmsBuf = new float[allocatedSize];
            coarseBuffersAllocated = true;
        }

        if (ridgeDetection && !ridgeBuffersAllocated) {
            ridgeSmoothBuf = new float[allocatedSize];
            ridgeRxBuf = new float[allocatedSize];
            ridgeRyBuf = new float[allocatedSize];
            ridgeRxxBuf = new float[allocatedSize];
            ridgeRyyBuf = new float[allocatedSize];
            ridgeRxyBuf = new float[allocatedSize];
            ridgeBuffersAllocated = true;
        }
    }

    private void setEdgePixel(int idx) {
        flatMapBuf[idx] = 1;
        edgeBitsetBuf[idx >>> 6] |= (1L << (idx & 63));
    }

    private void clearEdgePixel(int idx) {
        flatMapBuf[idx] = 0;
        edgeBitsetBuf[idx >>> 6] &= ~(1L << (idx & 63));
    }

    private static int fastRound(float v) {
        return (int) (v + 16384.5F) - 16384;
    }

    /**
     * On-demand lazy SNR computation for bridge pixels only, eliminating ~90% of adaptive loop work.
     */
    private float evaluateLazyRawSnr(int x, int y) {
        int idx = y * width + x;
        float rVal = rawMagBuf[idx];
        if (!lazySpatialActive || rVal == 0.0F) {
            return rVal;
        }

        int stride = width + 1;
        int lx0 = Math.Max(0, x - lazyLocalR);
        int lx1 = Math.Min(width, x + lazyLocalR + 1);
        int ly0 = Math.Max(0, y - lazyLocalR);
        int ly1 = Math.Min(height, y + lazyLocalR + 1);
        int cx0 = Math.Max(0, x - lazyCoreR);
        int cx1 = Math.Min(width, x + lazyCoreR + 1);
        int cy0 = Math.Max(0, y - lazyCoreR);
        int cy1 = Math.Min(height, y + lazyCoreR + 1);

        int ringArea = Math.Max(1, (lx1 - lx0) * (ly1 - ly0) - (cx1 - cx0) * (cy1 - cy0));
        float invRingArea = 1.2533F / ringArea;

        float unclippedL1 = (rectSumFloat(energyIntegralA, stride, lx0, ly0, lx1, ly1)
                - rectSumFloat(energyIntegralA, stride, cx0, cy0, cx1, cy1)) * invRingArea;
        float clippedL1 = (rectSumFloat(energyIntegralClipped, stride, lx0, ly0, lx1, ly1)
                - rectSumFloat(energyIntegralClipped, stride, cx0, cy0, cx1, cy1)) * invRingArea;

        int ox0 = Math.Max(0, x - lazyOccR);
        int ox1 = Math.Min(width, x + lazyOccR + 1);
        int oy0 = Math.Max(0, y - lazyOccR);
        int oy1 = Math.Min(height, y + lazyOccR + 1);
        int occArea = Math.Max(1, (ox1 - ox0) * (oy1 - oy0));
        float occupancy = (float) rectSumInt(activeCountIntegral, stride, ox0, oy0, ox1, oy1) / occArea;

        float clutterWeight = clamp((occupancy - 0.18F) / 0.22F, 0.0F, 1.0F);
        float blendedL1 = clippedL1 + clutterWeight * (unclippedL1 - clippedL1);
        float denom = (float) Math.Sqrt(blendedL1 * blendedL1 + lazyNoiseFloorSq);
        return rVal / denom;
    }

    private void fuseCoarseMistySpines(float baseSigma, float rawNoiseFloor) {
        int w = this.width;
        int h = this.height;
        int size = this.picsize;
        float coarseSigma = Math.Min(4.0F, Math.Max(2.1F, baseSigma * 2.45F));
        int maxKw = Math.Min(widGaussianKernel, coarseGKernelBuf.Length);
        int ckWidth = buildDerivativeKernels(coarseSigma, maxKw,
                coarseGKernelBuf, coarseD1KernelBuf, coarseD2DummyBuf, kernelGainOut);
        float coarseNoiseStd = Math.Max(0.5F, lastNoiseStd) * kernelGainOut[0];
        float coarseFloor = Math.Max(1.85F, 3.2F * coarseNoiseStd);

        convolveVerticalIntToFloat(lumBuf, workBufA, coarseGKernelBuf, ckWidth);
        convolveHorizontalIntToFloat(lumBuf, workBufB, coarseGKernelBuf, ckWidth);
        convolveHorizontalDiffFloat(workBufA, coarseDirXBuf, coarseD1KernelBuf, ckWidth);
        convolveVerticalDiffFloat(workBufB, coarseDirYBuf, coarseD1KernelBuf, ckWidth);

        float[] coarseRaw = this.workBufA;
        float[] coarseSubPix = this.workBufB;
        float[] cDirX = this.coarseDirXBuf;
        float[] cDirY = this.coarseDirYBuf;
        float[] cNmsArr = this.coarseNmsBuf;

        for (int i = 0; i < size; i++) {
            float gx = cDirX[i];
            float gy = cDirY[i];
            float magSq = gx * gx + gy * gy;
            if (magSq <= EPSILON) {
                coarseRaw[i] = 0.0F;
                cDirX[i] = 0.0F;
                cDirY[i] = 0.0F;
            } else {
                float mag = (float) Math.Sqrt(magSq);
                float inv = 1.0F / mag;
                coarseRaw[i] = mag;
                cDirX[i] = gx * inv;
                cDirY[i] = gy * inv;
            }
        }

        nonMaxSuppressionDevernay(cDirX, cDirY, coarseRaw, cNmsArr, coarseSubPix, coarseFloor * 0.55F);

        float[] nmsMag = this.nmsMagBuf;
        float[] rawMag = this.rawMagBuf;
        float[] dirX = this.dirXBuf;
        float[] dirY = this.dirYBuf;
        float[] subPix = this.subPixOffsetBuf;
        float[] intA = this.energyIntegralA;
        float[] intClip = this.energyIntegralClipped;

        int stride = w + 1;
        int checkR = 6;
        int margin = 6;
        float minCoarsePeak = coarseFloor * 1.75F;
        float fineExclusionGate = rawNoiseFloor * 0.78F;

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
                float unclipped = rectSumFloat(intA, stride, rx0, ry0, rx1, ry1) * invArea;
                float clipped = rectSumFloat(intClip, stride, rx0, ry0, rx1, ry1) * invArea;
                if (unclipped > clipped * 1.24F + rawNoiseFloor * 0.40F) {
                    continue;
                }

                float equivStrength = Math.Max(rawNoiseFloor * 1.38F, cNms * 1.08F);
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

    private void buildAllGradientIntegrals(float orientGate, float bgClip, float activeGate) {
        int w = this.width;
        int h = this.height;
        int stride = w + 1;
        float[] rawMag = this.rawMagBuf;
        float[] dirX = this.dirXBuf;
        float[] dirY = this.dirYBuf;
        float[] intA = this.energyIntegralA;
        float[] intClip = this.energyIntegralClipped;
        float[] intB = this.energyIntegralB;
        float[] intC = this.energyIntegralC;
        int[] actInt = this.activeCountIntegral;

        Arrays.fill(intA, 0, stride, 0.0F);
        Arrays.fill(intClip, 0, stride, 0.0F);
        Arrays.fill(intB, 0, stride, 0.0F);
        Arrays.fill(intC, 0, stride, 0.0F);
        Arrays.fill(actInt, 0, stride, 0);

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

    private void runOccupancyGatedAdaptivePipeline(float sigmaVal, float rawNoiseFloor,
                                                   float effectivePct, int minLen) {
        int w = this.width;
        int h = this.height;
        int stride = w + 1;
        int coreR = Math.Max(1, javaRound(sigmaVal * 1.3F));
        int localR = Math.Max(coreR + 4, javaRound(sigmaVal * 6.2F));
        int occR = Math.Max(8, javaRound(sigmaVal * 9.5F));
        int sharpR = 3;

        lazyCoreR = coreR;
        lazyLocalR = localR;
        lazyOccR = occR;
        lazyNoiseFloorSq = rawNoiseFloor * rawNoiseFloor;

        float[] intA = this.energyIntegralA;
        float[] intClip = this.energyIntegralClipped;
        int[] actInt = this.activeCountIntegral;
        float[] nmsMag = this.nmsMagBuf;
        float[] phase = this.phaseBuf;
        float[] snrNms = this.workBufA;
        Arrays.fill(snrNms, 0, picsize, 0.0F);

        float totalMeanGrad = intA[h * stride + w] / Math.Max(1, picsize);
        float globalRefL1 = Math.Max(rawNoiseFloor * 1.15F, totalMeanGrad * 1.2533F);
        float noiseFloorSq = lazyNoiseFloorSq;
        float globalRefDenom = (float) Math.Sqrt(globalRefL1 * globalRefL1 + noiseFloorSq);
        float minDetailRaw = Math.Max(5.0F, rawNoiseFloor * 1.42F);
        bool usePhase = this.phaseCongruencyFusion;
        float phaseWeight = this.phaseBlendWeight;

        float maxNorm = 0.0F;

        for (int y = 0; y < h; y++) {
            int rowOff = y * w;
            int ly0 = Math.Max(0, y - localR);
            int ly1 = Math.Min(h, y + localR + 1);
            int cy0 = Math.Max(0, y - coreR);
            int cy1 = Math.Min(h, y + coreR + 1);
            int oy0 = Math.Max(0, y - occR);
            int oy1 = Math.Min(h, y + occR + 1);
            int sy0 = Math.Max(0, y - sharpR);
            int sy1 = Math.Min(h, y + sharpR + 1);

            for (int x = 0; x < w; x++) {
                int idx = rowOff + x;
                float nVal = nmsMag[idx];
                // Lazy snrRaw optimization: skip ~90% of non-NMS pixels completely
                if (nVal == 0.0F) {
                    continue;
                }

                int lx0 = Math.Max(0, x - localR);
                int lx1 = Math.Min(w, x + localR + 1);
                int cx0 = Math.Max(0, x - coreR);
                int cx1 = Math.Min(w, x + coreR + 1);
                int ringArea = Math.Max(1, (lx1 - lx0) * (ly1 - ly0) - (cx1 - cx0) * (cy1 - cy0));
                float invRingArea = 1.2533F / ringArea;

                float unclippedL1 = (rectSumFloat(intA, stride, lx0, ly0, lx1, ly1)
                        - rectSumFloat(intA, stride, cx0, cy0, cx1, cy1)) * invRingArea;
                float clippedL1 = (rectSumFloat(intClip, stride, lx0, ly0, lx1, ly1)
                        - rectSumFloat(intClip, stride, cx0, cy0, cx1, cy1)) * invRingArea;

                int ox0 = Math.Max(0, x - occR);
                int ox1 = Math.Min(w, x + occR + 1);
                int occArea = Math.Max(1, (ox1 - ox0) * (oy1 - oy0));
                float occupancy = (float) rectSumInt(actInt, stride, ox0, oy0, ox1, oy1) / occArea;

                float clutterWeight = clamp((occupancy - 0.18F) / 0.22F, 0.0F, 1.0F);
                float blendedL1 = clippedL1 + clutterWeight * (unclippedL1 - clippedL1);
                float denom = (float) Math.Sqrt(blendedL1 * blendedL1 + noiseFloorSq);

                int sx0 = Math.Max(0, x - sharpR);
                int sx1 = Math.Min(w, x + sharpR + 1);
                float mean7x7 = rectSumFloat(intA, stride, sx0, sy0, sx1, sy1)
                        / Math.Max(1, (sx1 - sx0) * (sy1 - sy0));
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
        float lowSnr = Math.Max(snrFloor * 0.64F, highSnr * lowToHighRatio);

        hysteresisTrackerInitial(snrNms, highSnr, lowSnr, minLen > 1);

        if (gapLinking && maxGapLength > 0) {
            linkEndpointGapsAndJunctions(lowSnr * 0.44F, maxGapLength);
        }

        if (minLen > 1) {
            pruneWeakShortComponents(snrNms, highSnr, lowSnr, minLen);
        }

        if (topologicalThinning) {
            thinDiagonalStaircases(snrNms);
        }
    }

    private void runGlobalPipeline(float gradNoiseStd, float noiseFloor,
                                   float effectivePercentile, int effectiveMinLen) {
        float[] nmsMag = this.nmsMagBuf;
        float[] phase = this.phaseBuf;
        int size = this.picsize;
        float maxMag = 0.0F;

        for (int i = 0; i < size; i++) {
            float v = nmsMag[i];
            if (phaseCongruencyFusion && v > 0.0F) {
                v += phase[i] * noiseFloor * 1.65F * phaseBlendWeight;
                nmsMag[i] = v;
            }
            if (v > maxMag) {
                maxMag = v;
            }
        }

        if (maxMag <= 0.0F || (autoThreshold && maxMag < noiseFloor)) {
            return;
        }

        float highThresh;
        float lowThresh;

        if (autoThreshold) {
            highThresh = computeUnifiedSnrThreshold(nmsMag, maxMag, effectivePercentile, noiseFloor);
            lowThresh = Math.Max(noiseFloor * 0.55F, highThresh * lowToHighRatio);
        } else {
            int low = Math.Min(threshold1, threshold2);
            int high = Math.Max(threshold1, threshold2);
            float scale = maxMag / 255.0F;
            highThresh = high * scale;
            lowThresh = low * scale;
        }

        hysteresisTrackerInitial(nmsMag, highThresh, lowThresh, effectiveMinLen > 1);

        if (gapLinking && maxGapLength > 0) {
            float bridgeMinGrad = Math.Min(lowThresh * 0.38F, gradNoiseStd * 1.5F);
            linkEndpointGapsAndJunctions(bridgeMinGrad, maxGapLength);
        }

        if (effectiveMinLen > 1) {
            pruneWeakShortComponents(nmsMag, highThresh, lowThresh, effectiveMinLen);
        }

        if (topologicalThinning) {
            thinDiagonalStaircases(nmsMag);
        }
    }

    private float computeUnifiedSnrThreshold(float[] mag, float maxVal, float percentile, float floorVal) {
        int[] hist = this.otsuHist1024;
        int bins = hist.Length;
        Arrays.fill(hist, 0);
        int total = 0;
        float candidateGate = floorVal * 0.65F;
        float scale = (bins - 1) / maxVal;
        int size = this.picsize;

        for (int i = 0; i < size; i++) {
            float m = mag[i];
            if (m >= candidateGate) {
                hist[(int) (m * scale)]++;
                total++;
            }
        }

        if (total == 0) {
            return floorVal;
        }

        float pctHigh = percentileFromHistogram(hist, total, scale, percentile);
        if (useOtsuThreshold) {
            float otsuHigh = otsuFromHistogram(hist, total, scale);
            return Math.Max(floorVal * 1.15F, 0.40F * otsuHigh + 0.60F * pctHigh);
        }
        return Math.Max(floorVal * 1.15F, pctHigh);
    }

    /**
     * 1D flat-array hysteresis using bit-packed (y << 16) | x stack entries to eliminate IDIV instructions.
     */
    private void hysteresisTrackerInitial(float[] magnitude, float highThreshold,
                                          float lowThreshold, bool filterTinyDust) {
        int w = this.width;
        int h = this.height;
        byte[] flatMap = this.flatMapBuf;
        int[] stack = this.stackBuf;
        int[] comp = this.compBuf;
        float[] dirX = this.dirXBuf;
        float[] dirY = this.dirYBuf;
        float midThresh = 0.5F * (lowThreshold + highThreshold);
        bool useAng = this.angularHysteresis;
        float cosThresh = this.angularCosThreshold;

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
                stack[stackTop++] = (y << 16) | x;
                if (filterTinyDust) {
                    comp[compSize++] = idx;
                }

                while (stackTop > 0) {
                    int packed = stack[--stackTop];
                    int cx = packed & 0xFFFF;
                    int cy = packed >>> 16;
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
                                        float dot = Math.Abs(gcx * dirX[nIdx] + gcy * dirY[nIdx]);
                                        if (dot < cosThresh) {
                                            continue;
                                        }
                                    }
                                    setEdgePixel(nIdx);
                                    stack[stackTop++] = (ny << 16) | nx;
                                    if (filterTinyDust) {
                                        comp[compSize++] = nIdx;
                                    }
                                }
                            }
                        }
                    }
                }

                if (filterTinyDust) {
                    int maxSpan = Math.Max(maxBx - minBx + 1, maxBy - minBy + 1);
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

    /**
     * Sparse 64-bit bitset-accelerated post-link pruning with bit-packed stack coordinates.
     */
    private void pruneWeakShortComponents(float[] snrField, float highThreshold,
                                          float lowThreshold, int minLen) {
        int w = this.width;
        int h = this.height;
        byte[] flatMap = this.flatMapBuf;
        byte[] visited = this.visitedBuf;
        long[] bitset = this.edgeBitsetBuf;
        int[] stack = this.stackBuf;
        int[] comp = this.compBuf;

        Arrays.fill(visited, 0, picsize, (byte) 0);
        float strongMotifSnr = highThreshold * 1.18F;
        int words = this.bitsetWords;

        for (int wordIdx = 0; wordIdx < words; wordIdx++) {
            long word = bitset[wordIdx];
            if (word == 0L) {
                continue;
            }
            int baseIdx = wordIdx << 6;
            while (word != 0L) {
                int bit = trailingZeros(word);
                word &= (word - 1L);
                int startIdx = baseIdx + bit;
                if (startIdx >= picsize || visited[startIdx] != 0 || flatMap[startIdx] == 0) {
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
                stack[stackTop++] = (sy << 16) | sx;
                comp[compSize++] = startIdx;

                while (stackTop > 0) {
                    int packed = stack[--stackTop];
                    int cx = packed & 0xFFFF;
                    int cy = packed >>> 16;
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
                                stack[stackTop++] = (ny << 16) | nx;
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
                int maxSpan = Math.Max(spanX, spanY);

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

    /**
     * Sparse 64-bit bitset-accelerated m-connectivity diagonal staircase thinning on 1D flatMap.
     */
    private void thinDiagonalStaircases(float[] snrField) {
        int w = this.width;
        int h = this.height;
        if (w < 3 || h < 3) {
            return;
        }
        byte[] flatMap = this.flatMapBuf;
        long[] bitset = this.edgeBitsetBuf;
        float[] dirX = this.dirXBuf;
        float[] dirY = this.dirYBuf;
        int words = this.bitsetWords;

        for (int pass = 0; pass < 2; pass++) {
            bool preferStrongCheck = (pass == 0);
            for (int wordIdx = 0; wordIdx < words; wordIdx++) {
                long word = bitset[wordIdx];
                if (word == 0L) {
                    continue;
                }
                int baseIdx = wordIdx << 6;
                while (word != 0L) {
                    int bit = trailingZeros(word);
                    word &= (word - 1L);
                    int idx = baseIdx + bit;
                    if (idx < w || idx >= picsize - w || flatMap[idx] == 0) {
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

                    float normalDot = Math.Abs(dirX[orthoIdxA] * dirX[orthoIdxB]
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

    private int countComponentEndpoints(int[] compIndices, int compSize) {
        int w = this.width;
        int h = this.height;
        byte[] flatMap = this.flatMapBuf;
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

    private void applyCoherenceGatedSurroundSuppression(float sigmaVal) {
        int w = this.width;
        int h = this.height;
        int stride = w + 1;
        int innerR = Math.Max(2, javaRound(sigmaVal * 1.6F));
        int outerR = Math.Max(innerR + 3, javaRound(sigmaVal * 4.5F));
        float[] nmsMag = this.nmsMagBuf;
        float[] intA = this.energyIntegralA;
        float[] intB = this.energyIntegralB;
        float[] intC = this.energyIntegralC;
        float[] dirX = this.dirXBuf;
        float[] dirY = this.dirYBuf;
        float strength = this.surroundStrength;

        for (int y = 0; y < h; y++) {
            int rowOff = y * w;
            int oy0 = Math.Max(0, y - outerR);
            int oy1 = Math.Min(h, y + outerR + 1);
            int iy0 = Math.Max(0, y - innerR);
            int iy1 = Math.Min(h, y + innerR + 1);

            for (int x = 0; x < w; x++) {
                int idx = rowOff + x;
                float nms = nmsMag[idx];
                if (nms == 0.0F) {
                    continue;
                }

                int ox0 = Math.Max(0, x - outerR);
                int ox1 = Math.Min(w, x + outerR + 1);
                int ix0 = Math.Max(0, x - innerR);
                int ix1 = Math.Min(w, x + innerR + 1);

                int ringArea = Math.Max(1, (ox1 - ox0) * (oy1 - oy0) - (ix1 - ix0) * (iy1 - iy0));

                float ringM = rectSumFloat(intA, stride, ox0, oy0, ox1, oy1)
                        - rectSumFloat(intA, stride, ix0, iy0, ix1, iy1);
                if (ringM <= EPSILON) {
                    continue;
                }

                float ringC = rectSumFloat(intB, stride, ox0, oy0, ox1, oy1)
                        - rectSumFloat(intB, stride, ix0, iy0, ix1, iy1);
                float ringS = rectSumFloat(intC, stride, ox0, oy0, ox1, oy1)
                        - rectSumFloat(intC, stride, ix0, iy0, ix1, iy1);

                float coherence = (float) Math.Sqrt(ringC * ringC + ringS * ringS) / (ringM + EPSILON);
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

    private void computeStepAndRidgeResponse(int[] rgbPixels, bool isColor, float sigmaVal, int maxKernelWidth) {
        int kWidth = buildDerivativeKernels(sigmaVal, maxKernelWidth,
                gKernelBuf, d1KernelBuf, d2KernelBuf, kernelGainOut);
        lastFilterNoiseGain = kernelGainOut[0];
        float earlyGate = Math.Max(0.4F, lastNoiseStd * lastFilterNoiseGain * 0.40F);
        int size = this.picsize;

        if (colorEdges && isColor && rgbPixels != null) {
            float[] gxx = this.rawMagBuf;
            float[] gyy = this.nmsMagBuf;
            float[] gxy = this.phaseBuf;
            int[] ch = this.channelBuf;
            Arrays.fill(gxx, 0, size, 0.0F);
            Arrays.fill(gyy, 0, size, 0.0F);
            Arrays.fill(gxy, 0, size, 0.0F);

            for (int s = 16; s >= 0; s -= 8) {
                for (int i = 0; i < size; i++) {
                    ch[i] = (rgbPixels[i] >>> s) & 0xFF;
                }
                convolveVerticalIntToFloat(ch, workBufA, gKernelBuf, kWidth);
                convolveHorizontalIntToFloat(ch, workBufB, gKernelBuf, kWidth);
                accumulateTensorDerivativesTiled(workBufA, workBufB, gxx, gyy, gxy, d1KernelBuf, kWidth);
            }

            float[] dirX = this.dirXBuf;
            float[] dirY = this.dirYBuf;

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
                float delta = (float) Math.Sqrt(diff * diff + 4.0F * xy * xy);
                float lambdaMax = 0.5F * (xx + yy + delta);
                gxx[i] = (float) Math.Sqrt(lambdaMax) * INV_SQRT3;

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

                float invNorm = 1.0F / (float) Math.Sqrt(vx * vx + vy * vy + EPSILON);
                dirX[i] = vx * invNorm;
                dirY[i] = vy * invNorm;
            }

            nonMaxSuppressionDevernay(dirX, dirY, rawMagBuf, nmsMagBuf, subPixOffsetBuf, earlyGate);

            if (ridgeDetection && width > 6 && height > 6) {
                convolveVerticalIntToFloat(lumBuf, workBufA, gKernelBuf, kWidth);
                fuseNonDestructiveStegerRidges(workBufA, gKernelBuf, d1KernelBuf, d2KernelBuf, kWidth, sigmaVal);
            }
        } else {
            convolveVerticalIntToFloat(lumBuf, workBufA, gKernelBuf, kWidth);
            convolveHorizontalIntToFloat(lumBuf, workBufB, gKernelBuf, kWidth);
            convolveHorizontalDiffFloat(workBufA, dirXBuf, d1KernelBuf, kWidth);
            convolveVerticalDiffFloat(workBufB, dirYBuf, d1KernelBuf, kWidth);

            float[] dirX = this.dirXBuf;
            float[] dirY = this.dirYBuf;
            float[] rawMag = this.rawMagBuf;

            for (int i = 0; i < size; i++) {
                float gx = dirX[i];
                float gy = dirY[i];
                float magSq = gx * gx + gy * gy;
                if (magSq <= EPSILON) {
                    rawMag[i] = 0.0F;
                    dirX[i] = 0.0F;
                    dirY[i] = 0.0F;
                } else {
                    float mag = (float) Math.Sqrt(magSq);
                    float inv = 1.0F / mag;
                    rawMag[i] = mag;
                    dirX[i] = gx * inv;
                    dirY[i] = gy * inv;
                }
            }

            nonMaxSuppressionDevernay(dirX, dirY, rawMag, nmsMagBuf, subPixOffsetBuf, earlyGate);

            if (ridgeDetection && width > 6 && height > 6) {
                fuseNonDestructiveStegerRidges(workBufA, gKernelBuf, d1KernelBuf, d2KernelBuf, kWidth, sigmaVal);
            }
        }
    }

    private void fuseNonDestructiveStegerRidges(float[] verticalSmoothLum, float[] gKernel,
                                                float[] d1Kernel, float[] d2Kernel,
                                                int kWidth, float sigmaVal) {
        convolveHorizontalFloat(verticalSmoothLum, ridgeSmoothBuf, gKernel, kWidth);
        convolveHorizontalDiffFloat(ridgeSmoothBuf, ridgeRxBuf, d1Kernel, kWidth);
        convolveVerticalDiffFloat(ridgeSmoothBuf, ridgeRyBuf, d1Kernel, kWidth);
        convolveHorizontalSecondDiffFloat(ridgeSmoothBuf, ridgeRxxBuf, d2Kernel, kWidth);
        convolveVerticalSecondDiffFloat(ridgeSmoothBuf, ridgeRyyBuf, d2Kernel, kWidth);
        convolveVerticalDiffFloat(ridgeRxBuf, ridgeRxyBuf, d1Kernel, kWidth);

        int w = this.width;
        int h = this.height;
        float[] nmsMag = this.nmsMagBuf;
        float[] rawMag = this.rawMagBuf;
        float[] dirX = this.dirXBuf;
        float[] dirY = this.dirYBuf;
        float[] subPix = this.subPixOffsetBuf;
        float ridgeScale = 0.55F * sigmaVal;

        for (int y = 2; y < h - 2; y++) {
            int rowOff = y * w;
            for (int x = 2; x < w - 2; x++) {
                int idx = rowOff + x;
                if (nmsMag[idx] > 0.0F) {
                    continue;
                }

                float hxx = ridgeRxxBuf[idx];
                float hyy = ridgeRyyBuf[idx];
                float hxy = ridgeRxyBuf[idx];

                if (Math.Abs(hxx) + Math.Abs(hyy) + 2.0F * Math.Abs(hxy) < 6.0F) {
                    continue;
                }

                if (nmsMag[idx - 1] > 0.0F || nmsMag[idx + 1] > 0.0F
                        || nmsMag[idx - w] > 0.0F || nmsMag[idx + w] > 0.0F) {
                    continue;
                }

                float diff = hxx - hyy;
                float delta = (float) Math.Sqrt(diff * diff + 4.0F * hxy * hxy);
                float eig1 = 0.5F * (hxx + hyy + delta);
                float eig2 = 0.5F * (hxx + hyy - delta);

                float domEig = Math.Abs(eig1) >= Math.Abs(eig2) ? eig1 : eig2;
                float orthoEig = Math.Abs(eig1) >= Math.Abs(eig2) ? eig2 : eig1;
                float absDom = Math.Abs(domEig);

                if (absDom < 4.5F || Math.Abs(orthoEig) > absDom * 0.40F) {
                    continue;
                }

                float nx;
                float ny;
                if (Math.Abs(eig1) >= Math.Abs(eig2)) {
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

                float invNorm = 1.0F / (float) Math.Sqrt(nx * nx + ny * ny + EPSILON);
                nx *= invNorm;
                ny *= invNorm;

                float t = -(ridgeRxBuf[idx] * nx + ridgeRyBuf[idx] * ny) / domEig;
                if (Math.Abs(t * nx) <= 0.52F && Math.Abs(t * ny) <= 0.52F) {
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

    /**
     * Reuses lumIntegralBuf already populated during single-pass ingestion.
     */
    private void computeMultiScalePhaseCongruency(float noiseFloor) {
        int w = this.width;
        int h = this.height;
        int stride = w + 1;
        long[] lumInt = this.lumIntegralBuf;
        float[] nmsMag = this.nmsMagBuf;
        float[] phase = this.phaseBuf;

        int maxR = PC_RADII[PC_RADII.Length - 1];
        float pcNoiseThreshold = Math.Max(2.2F, noiseFloor * 1.25F) * PC_RADII.Length;

        float[] invSideArea = new float[PC_RADII.Length];
        float[] invCenterArea = new float[PC_RADII.Length];
        for (int s = 0; s < PC_RADII.Length; s++) {
            int r = PC_RADII[s];
            int hr = r >> 1;
            invSideArea[s] = 1.0F / (r * (2 * r + 1));
            invCenterArea[s] = 1.0F / ((2 * hr + 1) * (2 * hr + 1));
        }

        Arrays.fill(phase, 0, picsize, 0.0F);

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
                    for (int s = 0; s < PC_RADII.Length; s++) {
                        int r = PC_RADII[s];
                        int hr = r >> 1;
                        float invSide = invSideArea[s];

                        float leftMean = rectSumLong(lumInt, stride, x - r, y - r, x, y + r + 1) * invSide;
                        float rightMean = rectSumLong(lumInt, stride, x + 1, y - r, x + r + 1, y + r + 1) * invSide;
                        float topMean = rectSumLong(lumInt, stride, x - r, y - r, x + r + 1, y) * invSide;
                        float botMean = rectSumLong(lumInt, stride, x - r, y + 1, x + r + 1, y + r + 1) * invSide;
                        float centerMean = rectSumLong(lumInt, stride, x - hr, y - hr,
                                x + hr + 1, y + hr + 1) * invCenterArea[s];

                        float oddX = rightMean - leftMean;
                        float oddY = botMean - topMean;
                        float even = (centerMean - 0.25F * (leftMean + rightMean + topMean + botMean)) * 1.414F;

                        float amp = (float) Math.Sqrt(oddX * oddX + oddY * oddY + even * even);
                        sumOddX += oddX;
                        sumOddY += oddY;
                        sumEven += even;
                        sumAmp += amp;
                    }
                } else {
                    for (int s = 0; s < PC_RADII.Length; s++) {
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

                        float amp = (float) Math.Sqrt(oddX * oddX + oddY * oddY + even * even);
                        sumOddX += oddX;
                        sumOddY += oddY;
                        sumEven += even;
                        sumAmp += amp;
                    }
                }

                float totalEnergy = (float) Math.Sqrt(sumOddX * sumOddX + sumOddY * sumOddY + sumEven * sumEven);
                float netEnergy = totalEnergy - pcNoiseThreshold;
                if (netEnergy > 0.0F && sumAmp > EPSILON) {
                    float pc = netEnergy / (sumAmp + 2.0F);
                    phase[idx] = pc > 1.0F ? 1.0F : pc;
                }
            }
        }
    }

    private void convolveVerticalIntToFloat(int[] src, float[] dst, float[] gKernel, int kWidth) {
        int w = this.width;
        int h = this.height;
        float g0 = gKernel[0];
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

    private void convolveHorizontalIntToFloat(int[] src, float[] dst, float[] gKernel, int kWidth) {
        int w = this.width;
        int h = this.height;
        float g0 = gKernel[0];
        bool wideEnough = w > 2 * kWidth;
        int rightStart = w - kWidth;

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

    /**
     * L1/L2 cache-tiled (64-row strips) tensor derivative accumulation.
     */
    private void accumulateTensorDerivativesTiled(float[] smoothY, float[] smoothX,
                                                  float[] gxx, float[] gyy, float[] gxy,
                                                  float[] dKernel, int kWidth) {
        int w = this.width;
        int h = this.height;
        bool wideEnough = w > 2 * kWidth;
        int rightStart = w - kWidth;
        float[] rowDx = this.dirXBuf;
        float[] rowDy = this.dirYBuf;

        for (int tileY = 0; tileY < h; tileY += TILE_ROWS) {
            int tileEnd = Math.Min(h, tileY + TILE_ROWS);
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
                    Arrays.fill(rowDx, kWidth, rightStart, 0.0F);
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

                Arrays.fill(rowDy, 0, w, 0.0F);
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

    private void convolveHorizontalFloat(float[] src, float[] dst, float[] gKernel, int kWidth) {
        int w = this.width;
        int h = this.height;
        float g0 = gKernel[0];
        bool wideEnough = w > 2 * kWidth;
        int rightStart = w - kWidth;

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

    private void convolveHorizontalDiffFloat(float[] src, float[] dst, float[] d1Kernel, int kWidth) {
        int w = this.width;
        int h = this.height;
        bool wideEnough = w > 2 * kWidth;
        int rightStart = w - kWidth;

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
                Arrays.fill(dst, yOff + kWidth, yOff + rightStart, 0.0F);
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

    private void convolveVerticalDiffFloat(float[] src, float[] dst, float[] d1Kernel, int kWidth) {
        int w = this.width;
        int h = this.height;
        for (int y = 0; y < h; y++) {
            int yOff = y * w;
            Arrays.fill(dst, yOff, yOff + w, 0.0F);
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

    private void convolveHorizontalSecondDiffFloat(float[] src, float[] dst, float[] d2Kernel, int kWidth) {
        convolveHorizontalFloat(src, dst, d2Kernel, kWidth);
    }

    private void convolveVerticalSecondDiffFloat(float[] src, float[] dst, float[] d2Kernel, int kWidth) {
        int w = this.width;
        int h = this.height;
        float d0 = d2Kernel[0];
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

    private int buildDerivativeKernels(float sigmaVal, int maxKernelWidth,
                                       float[] gKernel, float[] d1Kernel, float[] d2Kernel,
                                       float[] outNoiseGain) {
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
            d1AbsSum += Math.Abs(d1Kernel[k]);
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
        outNoiseGain[0] = (float) Math.Sqrt(gNormSq * dNormSq);
        return kWidth;
    }

    private void nonMaxSuppressionDevernay(float[] dirX, float[] dirY, float[] rawMag,
                                           float[] nmsMag, float[] subPixOffset, float earlyGate) {
        int w = this.width;
        int h = this.height;
        Arrays.fill(nmsMag, 0, picsize, 0.0F);
        if (subPixOffset != null) {
            Arrays.fill(subPixOffset, 0, picsize, 0.0F);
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
                float ax = Math.Abs(gx);
                float ay = Math.Abs(gy);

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
                    if (Math.Abs(quadDenom) > EPSILON) {
                        eta = clamp((mMinus - mPlus) / quadDenom, -0.5F, 0.5F);
                        float refined = m00 - 0.25F * (mMinus - mPlus) * eta;
                        if (refined > m00) {
                            peakMag = refined;
                        }
                    }

                    nmsMag[idx] = peakMag;
                    if (subPixOffset != null) {
                        subPixOffset[idx] = eta * invMajor;
                    }
                }
            }
        }
    }

    private static float otsuFromHistogram(int[] hist, int total, float scale) {
        int bins = hist.Length;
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
            } else if (Math.Abs(betweenVar - maxVariance) <= 1e-9) {
                bestEnd = b;
            }
        }
        return (0.5F * (bestStart + bestEnd)) / scale;
    }

    private static float percentileFromHistogram(int[] hist, int total, float scale, float percentile) {
        int target = (int) (total * percentile);
        int cum = 0;
        for (int b = 0; b < hist.Length; b++) {
            cum += hist[b];
            if (cum >= target) {
                return b / scale;
            }
        }
        return (hist.Length - 1) / scale;
    }

    private void inferImageStatistics(int[] lum) {
        int w = this.width;
        int h = this.height;
        if (w < 3 || h < 3) {
            lastNoiseStd = 0.5F;
            lastEdgeDensity = 0.05F;
            lastEffectiveSigma = sigma;
            lastEffectiveHighPercentile = highPercentile;
            return;
        }

        int step = Math.Max(1, Math.Min(w, h) / 256);
        int[] lapHist = this.lapHistBuf;
        int[] gradHist = this.gradHistBuf;
        Arrays.fill(lapHist, 0);
        Arrays.fill(gradHist, 0);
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

                int lap = Math.Abs(nw + ne + sw + se + 4 * c - 2 * (n + s + west + east));
                lapHist[lap]++;

                int gx = east - west;
                int gy = s - n;
                int mag = (int) (Math.Sqrt(gx * gx + gy * gy) * 0.5);
                gradHist[mag < 511 ? mag : 511]++;
                sampleCount++;
            }
        }

        if (sampleCount == 0) {
            lastNoiseStd = 0.5F;
            lastEdgeDensity = 0.05F;
            lastEffectiveSigma = 1.0F;
            lastEffectiveHighPercentile = 0.85F;
            return;
        }

        int halfSamples = sampleCount >> 1;
        int cum = 0;
        int medianLap = 0;
        for (int i = 0; i < lapHist.Length; i++) {
            cum += lapHist[i];
            if (cum >= halfSamples) {
                medianLap = i;
                break;
            }
        }
        lastNoiseStd = medianLap / 4.04694F;

        double diagonal = Math.Sqrt((double) w * w + (double) h * h);
        float resSigma = (float) Math.Pow(diagonal / 1000.0, 0.42);
        resSigma = Math.Max(0.85F, Math.Min(2.00F, resSigma));
        float noiseBoost = lastNoiseStd > 2.0F ? (lastNoiseStd - 2.0F) * 0.14F : 0.0F;
        lastEffectiveSigma = Math.Max(0.85F, Math.Min(2.80F, resSigma + noiseBoost));

        int noiseGateBin = Math.Min(510, Math.Max(10, javaRound(lastNoiseStd * 4.5F)));
        int strongGradPixels = 0;
        for (int b = noiseGateBin + 1; b < gradHist.Length; b++) {
            strongGradPixels += gradHist[b];
        }

        lastEdgeDensity = (float) strongGradPixels / sampleCount;
        float computedPct = 0.85F - (lastEdgeDensity * 0.62F);
        lastEffectiveHighPercentile = Math.Max(0.63F, Math.Min(0.87F, computedPct));
    }

    /**
     * Sparse 64-bit bitset endpoint discovery with lazy on-demand SNR bridge validation.
     */
    private void linkEndpointGapsAndJunctions(float minBridgeVal, int maxGap) {
        int w = this.width;
        int h = this.height;
        if (w < 5 || h < 5) {
            return;
        }

        byte[] flatMap = this.flatMapBuf;
        long[] bitset = this.edgeBitsetBuf;
        float[] dirX = this.dirXBuf;
        float[] dirY = this.dirYBuf;
        int words = this.bitsetWords;
        int endpointCount = 0;

        for (int wordIdx = 0; wordIdx < words; wordIdx++) {
            long word = bitset[wordIdx];
            if (word == 0L) {
                continue;
            }
            int baseIdx = wordIdx << 6;
            while (word != 0L) {
                int bit = trailingZeros(word);
                word &= (word - 1L);
                int idx = baseIdx + bit;
                if (idx < w || idx >= picsize - w || flatMap[idx] == 0) {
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
                        || (nCount == 2 && (Math.Abs(sumNx) + Math.Abs(sumNy) >= 3));
                if (!isEndpoint) {
                    continue;
                }

                int immediateBackX = x + (nCount == 1 ? sumNx : Math.Sign(sumNx));
                int immediateBackY = y + (nCount == 1 ? sumNy : Math.Sign(sumNy));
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

                if (endpointCount >= endXBuf.Length) {
                    int newCap = endXBuf.Length * 2;
                    endXBuf = Arrays.copyOf(endXBuf, newCap);
                    endYBuf = Arrays.copyOf(endYBuf, newCap);
                    backXBuf = Arrays.copyOf(backXBuf, newCap);
                    backYBuf = Arrays.copyOf(backYBuf, newCap);
                    endDirXBuf = Arrays.copyOf(endDirXBuf, newCap);
                    endDirYBuf = Arrays.copyOf(endDirYBuf, newCap);
                    bridgePixelsBuf = Arrays.copyOf(bridgePixelsBuf, newCap * 10);
                }

                endXBuf[endpointCount] = x;
                endYBuf[endpointCount] = y;
                backXBuf[endpointCount] = immediateBackX;
                backYBuf[endpointCount] = immediateBackY;
                endDirXBuf[endpointCount] = vx;
                endDirYBuf[endpointCount] = vy;
                endpointCount++;
            }
        }

        if (endpointCount == 0) {
            return;
        }

        int bridgeCount = 0;
        int baseSearchRadius = maxGap + 1;
        int maxSearchRadius = tJunctionSnapping ? maxGap + 2 : baseSearchRadius;

        for (int i = 0; i < endpointCount; i++) {
            int ex = endXBuf[i];
            int ey = endYBuf[i];
            int bx = backXBuf[i];
            int by = backYBuf[i];
            float vx = endDirXBuf[i];
            float vy = endDirYBuf[i];
            float invNorm = 1.0F / (float) Math.Sqrt(vx * vx + vy * vy);
            vx *= invNorm;
            vy *= invNorm;

            int bestTx = -1;
            int bestTy = -1;
            float bestScore = -1.0F;

            int minY = Math.Max(0, ey - maxSearchRadius);
            int maxY = Math.Min(h - 1, ey + maxSearchRadius);
            int minX = Math.Max(0, ex - maxSearchRadius);
            int maxX = Math.Min(w - 1, ex + maxSearchRadius);

            for (int ty = minY; ty <= maxY; ty++) {
                int tyOff = ty * w;
                for (int tx = minX; tx <= maxX; tx++) {
                    if (flatMap[tyOff + tx] == 0) {
                        continue;
                    }

                    int dx = tx - ex;
                    int dy = ty - ey;
                    int chebyshevDist = Math.Max(Math.Abs(dx), Math.Abs(dy));
                    if (chebyshevDist < 2 || chebyshevDist > maxSearchRadius) {
                        continue;
                    }

                    float dist = (float) Math.Sqrt(dx * dx + dy * dy);
                    float cosAngle = (dx * vx + dy * vy) / dist;

                    int tIdx = tyOff + tx;
                    float wallNormalAlign = Math.Abs(vx * dirX[tIdx] + vy * dirY[tIdx]);
                    bool isTJunctionCandidate = tJunctionSnapping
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
                bridgeCount = collectBresenhamInnerPixels(ex, ey, bestTx, bestTy, bridgePixelsBuf, bridgeCount);
            }
        }

        for (int i = 0; i < bridgeCount; i++) {
            setEdgePixel(bridgePixelsBuf[i]);
        }
    }

    private bool isValidBridge(int x0, int y0, int backX, int backY, int x1, int y1,
                                  float minVal, bool isTJunction) {
        int w = this.width;
        int h = this.height;
        byte[] flatMap = this.flatMapBuf;

        int dx = Math.Abs(x1 - x0);
        int dy = Math.Abs(y1 - y0);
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
            if (innerCount == 0 && Math.Abs(cx - backX) <= 1 && Math.Abs(cy - backY) <= 1) {
                return false;
            }

            bool nearTarget = Math.Abs(cx - x1) <= 1 && Math.Abs(cy - y1) <= 1;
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

    private int collectBresenhamInnerPixels(int x0, int y0, int x1, int y1, int[] outBuffer, int count) {
        int w = this.width;
        int dx = Math.Abs(x1 - x0);
        int dy = Math.Abs(y1 - y0);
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
            if (count < outBuffer.Length) {
                outBuffer[count++] = cy * w + cx;
            }
        }
        return count;
    }

    private static float rectSumFloat(float[] integral, int stride, int x0, int y0, int x1, int y1) {
        return integral[y1 * stride + x1]
                - integral[y0 * stride + x1]
                - integral[y1 * stride + x0]
                + integral[y0 * stride + x0];
    }

    private static int rectSumInt(int[] integral, int stride, int x0, int y0, int x1, int y1) {
        return integral[y1 * stride + x1]
                - integral[y0 * stride + x1]
                - integral[y1 * stride + x0]
                + integral[y0 * stride + x0];
    }

    private static long rectSumLong(long[] integral, int stride, int x0, int y0, int x1, int y1) {
        return integral[y1 * stride + x1]
                - integral[y0 * stride + x1]
                - integral[y1 * stride + x0]
                + integral[y0 * stride + x0];
    }

    private float meanClampedLong(long[] integral, int stride, int x0, int y0, int x1, int y1) {
        int cx0 = Math.Max(0, Math.Min(width - 1, x0));
        int cy0 = Math.Max(0, Math.Min(height - 1, y0));
        int cx1 = Math.Max(cx0 + 1, Math.Min(width, x1));
        int cy1 = Math.Max(cy0 + 1, Math.Min(height, y1));
        long sum = rectSumLong(integral, stride, cx0, cy0, cx1, cy1);
        return (float) sum / ((cx1 - cx0) * (cy1 - cy0));
    }

    private static float clamp(float val, float min, float max) {
        return val < min ? min : (val > max ? max : val);
    }

    private static int mirrorIndex(int idx, int length) {
        if (idx < 0) {
            int reflected = -idx;
            return reflected < length ? reflected : length - 1;
        }
        if (idx >= length) {
            int reflected = (2 * length - 2) - idx;
            return reflected >= 0 ? reflected : 0;
        }
        return idx;
    }

    private static float gaussian(float x, float sigmaVal) {
        return (float) Math.Exp(-(x * x) / (2.0F * sigmaVal * sigmaVal));
    }

    /**
     * Returns the Devernay sub-pixel refined X coordinate for a detected edge pixel.
     */
    public float getSubPixelX(int x, int y) {
        if (x < 0 || x >= width || y < 0 || y >= height || subPixOffsetBuf == null) {
            return x;
        }
        int idx = y * width + x;
        return x + subPixOffsetBuf[idx] * dirXBuf[idx];
    }

    /**
     * Returns the Devernay sub-pixel refined Y coordinate for a detected edge pixel.
     */
    public float getSubPixelY(int x, int y) {
        if (x < 0 || x >= width || y < 0 || y >= height || subPixOffsetBuf == null) {
            return y;
        }
        int idx = y * width + x;
        return y + subPixOffsetBuf[idx] * dirYBuf[idx];
    }

    /**
     * Exposes the reusable 1D flat edge map (0 or 1 per pixel) for zero-copy downstream consumers.
     */
    public ReadOnlySpan<byte> getFlatEdgeMap() {
        return GetFlatEdgeMap();
    }

    public void setThreshold(int i) {
        threshold = i;
    }

    public int getThreshold() {
        return threshold;
    }

    public void setWidGaussianKernel(int i) {
        widGaussianKernel = i;
    }

    public int getWidGaussianKernel() {
        return widGaussianKernel;
    }

    public int getThreshold1() {
        return threshold1;
    }

    public void setThreshold1(int threshold1) {
        this.threshold1 = threshold1;
        this.autoThreshold = false;
    }

    public int getThreshold2() {
        return threshold2;
    }

    public void setThreshold2(int threshold2) {
        this.threshold2 = threshold2;
        this.autoThreshold = false;
    }

    public float getSigma() {
        return sigma;
    }

    public void setSigma(float sigma) {
        this.sigma = sigma;
        this.autoSigma = false;
    }

    public bool isAutoSigma() {
        return autoSigma;
    }

    public void setAutoSigma(bool autoSigma) {
        this.autoSigma = autoSigma;
    }

    public bool isAutoThreshold() {
        return autoThreshold;
    }

    public void setAutoThreshold(bool autoThreshold) {
        this.autoThreshold = autoThreshold;
    }

    public bool isAutoHighPercentile() {
        return autoHighPercentile;
    }

    public void setAutoHighPercentile(bool autoHighPercentile) {
        this.autoHighPercentile = autoHighPercentile;
    }

    public bool isUseOtsuThreshold() {
        return useOtsuThreshold;
    }

    public void setUseOtsuThreshold(bool useOtsuThreshold) {
        this.useOtsuThreshold = useOtsuThreshold;
    }

    public bool isSpatialAdaptation() {
        return spatialAdaptation;
    }

    public void setSpatialAdaptation(bool spatialAdaptation) {
        this.spatialAdaptation = spatialAdaptation;
    }

    public bool isColorEdges() {
        return colorEdges;
    }

    public void setColorEdges(bool colorEdges) {
        this.colorEdges = colorEdges;
    }

    public bool isSpeckleFilter() {
        return speckleFilter;
    }

    public void setSpeckleFilter(bool speckleFilter) {
        this.speckleFilter = speckleFilter;
    }

    public bool isGapLinking() {
        return gapLinking;
    }

    public void setGapLinking(bool gapLinking) {
        this.gapLinking = gapLinking;
    }

    public bool isTJunctionSnapping() {
        return tJunctionSnapping;
    }

    public void setTJunctionSnapping(bool tJunctionSnapping) {
        this.tJunctionSnapping = tJunctionSnapping;
    }

    public bool isTopologicalThinning() {
        return topologicalThinning;
    }

    public void setTopologicalThinning(bool topologicalThinning) {
        this.topologicalThinning = topologicalThinning;
    }

    public bool isCoarseMistySupport() {
        return coarseMistySupport;
    }

    public void setCoarseMistySupport(bool coarseMistySupport) {
        this.coarseMistySupport = coarseMistySupport;
    }

    public bool isRidgeDetection() {
        return ridgeDetection;
    }

    public void setRidgeDetection(bool ridgeDetection) {
        this.ridgeDetection = ridgeDetection;
    }

    public bool isAngularHysteresis() {
        return angularHysteresis;
    }

    public void setAngularHysteresis(bool angularHysteresis) {
        this.angularHysteresis = angularHysteresis;
    }

    public bool isPhaseCongruencyFusion() {
        return phaseCongruencyFusion;
    }

    public void setPhaseCongruencyFusion(bool phaseCongruencyFusion) {
        this.phaseCongruencyFusion = phaseCongruencyFusion;
    }

    public bool isSurroundSuppression() {
        return surroundSuppression;
    }

    public void setSurroundSuppression(bool surroundSuppression) {
        this.surroundSuppression = surroundSuppression;
    }

    public float getAngularCosThreshold() {
        return angularCosThreshold;
    }

    public void setAngularCosThreshold(float angularCosThreshold) {
        this.angularCosThreshold = Math.Max(0.0F, Math.Min(0.99F, angularCosThreshold));
    }

    public float getSurroundStrength() {
        return surroundStrength;
    }

    public void setSurroundStrength(float surroundStrength) {
        this.surroundStrength = Math.Max(0.0F, Math.Min(1.5F, surroundStrength));
    }

    public float getPhaseBlendWeight() {
        return phaseBlendWeight;
    }

    public void setPhaseBlendWeight(float phaseBlendWeight) {
        this.phaseBlendWeight = Math.Max(0.0F, Math.Min(1.0F, phaseBlendWeight));
    }

    public int getMaxGapLength() {
        return maxGapLength;
    }

    public void setMaxGapLength(int maxGapLength) {
        this.maxGapLength = Math.Max(0, Math.Min(6, maxGapLength));
    }

    public int getMinEdgeLength() {
        return minEdgeLength;
    }

    public void setMinEdgeLength(int minEdgeLength) {
        this.minEdgeLength = Math.Max(0, minEdgeLength);
    }

    public float getHighPercentile() {
        return highPercentile;
    }

    public void setHighPercentile(float highPercentile) {
        this.highPercentile = Math.Max(0.05F, Math.Min(0.99F, highPercentile));
        this.autoHighPercentile = false;
    }

    public float getLowToHighRatio() {
        return lowToHighRatio;
    }

    public void setLowToHighRatio(float lowToHighRatio) {
        this.lowToHighRatio = Math.Max(0.05F, Math.Min(0.95F, lowToHighRatio));
    }

    public float getLastNoiseStd() {
        return lastNoiseStd;
    }

    public float getLastEdgeDensity() {
        return lastEdgeDensity;
    }

    public float getLastEffectiveSigma() {
        return lastEffectiveSigma;
    }

    public float getLastEffectiveHighPercentile() {
        return lastEffectiveHighPercentile;
    }

    private static int javaRound(float v) => (int)Math.Floor((double)v + 0.5);
    private static int trailingZeros(long v) => BitOperations.TrailingZeroCount(unchecked((ulong)v));

    private static class Arrays
    {
        public static void fill<T>(T[] a, int first, int end, T value) => Array.Fill(a, value, first, end - first);
        public static void fill<T>(T[] a, T value) => Array.Fill(a, value);
        public static T[] copyOf<T>(T[] a, int size)
        {
            var result = new T[size];
            Array.Copy(a, result, Math.Min(a.Length, size));
            return result;
        }
    }
}
